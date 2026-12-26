"""
Protocol v13-Seq — Wave 2: First Real Language Model (`WikiText-2` Raw UTF-8 Bytes, V=256)
(`experiments/run_v13_wave2_lm.py`).

7 Model Groups (19 runs total, ALL matched HybridMuonAdamW & identical byte token budget!):
  1. V13_LM_SU2_Pure          (414,088p = 92.0% pure SU(2) physics, 312.0 KiB state, 7.52 MFLOPs/B) — 3 seeds
  2. V13_LM_SU2_AltTime       (414,088p, Wave-1 runner-up time geometry on English)                  — 1 seed (42)
  3. V13_LM_SU2_NoPrecess_Fair(414,088p, fair omega_raw, c_p === 0, identical damping ceiling)       — 3 seeds
  4. V13_LM_GPT_RoPE_1Pass    (467,200p, d=96, ff=256, L=4, K_loop=1, 1.33 MFLOPs/B, weight-tied)    — 3 seeds
  5. V13_LM_GPT_RoPE_Loop6    (467,200p, d=96, ff=256, L=4, K_loop=6, 7.73 MFLOPs/B Equal-FLOP!)     — 3 seeds
  6. V13_LM_GPT_ALiBi_1Pass   (467,200p, K_loop=1, 1.33 MFLOPs/B)                                    — 3 seeds
  7. V13_LM_GPT_ALiBi_Loop6   (467,200p, K_loop=6, 7.73 MFLOPs/B Equal-FLOP!)                        — 3 seeds

Mandatory Diagnostics:
  - Test bpb at T_eval in {256, 1024, 2048} AND position-binned bpb across [0..255], [256..1023], [1024..2047]
  - Matched-312 KB sliding-window GPT eval (W_kv = 208) alongside full 3.0 MB KV cache
  - True fake-quantized W8A8 Delta-bpb (symmetric per-channel INT8 weights AND dynamic per-token INT8 activations — NOT W8A32!)
  - Physics telemetry on English (T=2048): lambda_L + geodesic kick recovery %, activation outlier ratio S_act,
    R_+ epistemic surprise AUROC (top-20% next-byte NLL), and Two-Photon Born event sparsity % vs Delta-bpb!
  - Post-training 11-gate float64 1e-12 verification on trained SU(2) checkpoints!
  - Publication-grade Fig 17 (`results/figures/fig17_v13_pure_su2_and_language.png`, supports `--plot-only`)!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from experiments.run_v9_seq import CausalTransformerBlock
from lab.core.gates_v13 import run_v13_all_11_gates
from lab.core.optim_muon import HybridMuonAdamW
from lab.core.su2_waveguide import (
    SU2SequenceModelV13,
    apply_u2_to_spinor,
    bloch_vector,
    exp_minus_i_pauli,
    norm_spinor_safe,
)
from lab.infra.gpu_queue import atomic_json_save, atomic_torch_save, configure_runtime, query_gpu_telemetry, run_gpu_queue
from models import count_params


RES_DIR = Path("results/v13_seq")
CKPT_DIR = Path("checkpoints/v13_seq")
LOG_DIR = Path("logs/v13_seq")
FIG_DIR = Path("results/figures")
for _d in (RES_DIR, CKPT_DIR, LOG_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEEDS_LM = [42, 43, 44]
DATA_WT2 = Path("data/wikitext2_bytes.pt")
LN2 = math.log(2.0)

LM_GROUPS = {
    "V13_LM_SU2_Pure":           dict(kind="su2",  seeds=[42, 43, 44], disable_precess=False, alt_time=False, vram_gb=6.0),
    "V13_LM_SU2_AltTime":        dict(kind="su2",  seeds=[42],         disable_precess=False, alt_time=True,  vram_gb=6.0),
    "V13_LM_SU2_NoPrecess_Fair": dict(kind="su2",  seeds=[42, 43, 44], disable_precess=True,  alt_time=False, vram_gb=6.0),
    "V13_LM_GPT_RoPE_1Pass":     dict(kind="gpt",  seeds=[42, 43, 44], pos_type="rope",  K_loop=1, vram_gb=2.5),
    "V13_LM_GPT_RoPE_Loop6":     dict(kind="gpt",  seeds=[42, 43, 44], pos_type="rope",  K_loop=6, vram_gb=5.0),
    "V13_LM_GPT_ALiBi_1Pass":    dict(kind="gpt",  seeds=[42, 43, 44], pos_type="alibi", K_loop=1, vram_gb=2.5),
    "V13_LM_GPT_ALiBi_Loop6":    dict(kind="gpt",  seeds=[42, 43, 44], pos_type="alibi", K_loop=6, vram_gb=5.0),
}


# ============================================================
# 1. Weight-Tied Fair Muon GPT Baseline (`467,200p`, `W_kv=208` == 312.0 KiB!)
# ============================================================

class MuonCausalLM(nn.Module):
    """
    Weight-tied Causal Transformer LM (RoPE or ALiBi, K_loop=1 or K_loop=6 Equal-FLOP!):
      d_model=96, n_heads=4, ff_dim=256, n_layers=4 -> EXACTLY 467,200 params!
      fp16 KV cache = 4 * 2 * 96 * 2 = 1,536 B/tok -> W_kv=208 == 319,488 B == 312.00 KiB EXACT!
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 96,
        n_heads: int = 4,
        ff_dim: int = 256,
        n_layers: int = 4,
        K_loop: int = 1,
        pos_type: str = "rope",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.ff_dim = ff_dim
        self.n_layers = n_layers
        self.K_loop = K_loop
        self.pos_type = pos_type

        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(d_model, n_heads, ff_dim, pos_type=pos_type)
            for _ in range(n_layers)
        ])
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))

    def kv_bytes_per_token(self) -> int:
        return self.n_layers * 2 * self.d_model * 2  # fp16 K,V -> 1,536 B/tok

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)

    def forward(self, x: torch.Tensor, kv_window: int | None = None, return_s_act: bool = False):
        h = self.emb(x)
        max_s_act = 0.0
        for _ in range(self.K_loop):
            for blk in self.blocks:
                h = blk(h, kv_window=kv_window)
                if return_s_act:
                    rms = float(torch.sqrt((h.float() ** 2).mean()).clamp_min(1e-12).item())
                    mx = float(h.float().abs().max().item())
                    max_s_act = max(max_s_act, mx / rms)
        h_n = self._rms(h)
        logits = F.linear(h_n, self.emb.weight, self.out_bias)
        if return_s_act:
            return logits, max_s_act
        return logits


def get_wave1_time_mode() -> tuple[str, str]:
    w1_p = RES_DIR / "wave1_summary.json"
    if w1_p.exists():
        w1 = json.loads(w1_p.read_text())
        return w1.get("wave1_time_winner", "ProperTime_DC"), w1.get("wave1_time_runnerup", "CoordTime_DC")
    return "ProperTime_DC", "CoordTime_DC"


def build_lm_model(group: str, dev: torch.device, winner_time: str, runner_time: str) -> nn.Module:
    sp = LM_GROUPS[group]
    if sp["kind"] == "su2":
        tmode = runner_time if sp["alt_time"] else winner_time
        return SU2SequenceModelV13(
            vocab_size=256, n_classes=256,
            C=176, C_priv=32, C_emb=32, n_layers=4, n_heads=4,
            m_k=6, m_v=8, m_g=4, K=3, dt=0.14, spin_iters=2, chunk_size=64,
            proper_time=(tmode == "ProperTime_DC"),
            quad_born_slow=False, real_only=False,
            disable_precess=sp["disable_precess"],
            boltz_local_w=0, tie_readout=True, separate_out_proj=True,
        ).to(dev)
    return MuonCausalLM(
        vocab_size=256, d_model=96, n_heads=4, ff_dim=256, n_layers=4,
        K_loop=sp["K_loop"], pos_type=sp["pos_type"],
    ).to(dev)


# ============================================================
# 2. True Fake-Quantized W8A8 Evaluator (Per-Channel INT8 W AND Dynamic Per-Token INT8 A!)
# ============================================================

def _q_int8_per_token(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token symmetric INT8 activation fake-quantization [-127, 127]."""
    sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    return torch.clamp(torch.round(x / sc), -127.0, 127.0) * sc


def _q_int8_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 weight fake-quantization [-127, 127]."""
    sc = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    return torch.clamp(torch.round(w / sc), -127.0, 127.0) * sc


def _w8a8_linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    return F.linear(_q_int8_per_token(x), _q_int8_per_channel(w), b)


class _W8A8LinearWrapper(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.lin = lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _w8a8_linear(x, self.lin.weight, self.lin.bias)


def make_w8a8_gpt(model: MuonCausalLM) -> nn.Module:
    """Strict W8A8 clone of MuonCausalLM: INT8 per-channel W & INT8 per-token A on ALL linear projections + lm_head!"""
    m = copy.deepcopy(model).eval()
    for blk in m.blocks:
        blk.qkv = _W8A8LinearWrapper(blk.qkv)
        blk.o_proj = _W8A8LinearWrapper(blk.o_proj)
        blk.w1 = _W8A8LinearWrapper(blk.w1)
        blk.w2 = _W8A8LinearWrapper(blk.w2)
        blk.w3 = _W8A8LinearWrapper(blk.w3)

    orig_fwd = m.forward

    def _fwd_w8a8(x: torch.Tensor, kv_window: int | None = None):
        h = m.emb(x)
        for _ in range(m.K_loop):
            for blk in m.blocks:
                h = blk(h, kv_window=kv_window)
        h_n = m._rms(h)
        return _w8a8_linear(h_n, m.emb.weight, m.out_bias)

    m.forward = _fwd_w8a8
    return m


def _covariant_mix_w8a8(psi: torch.Tensor, W_re: torch.Tensor, W_im: torch.Tensor) -> torch.Tensor:
    B, T, Cin, _ = psi.shape
    rt = psi.real.dtype
    Wr = _q_int8_per_channel(W_re.to(dtype=rt)).T
    Wi = _q_int8_per_channel(W_im.to(dtype=rt)).T
    pr = _q_int8_per_token(psi.real.permute(0, 1, 3, 2).reshape(B * T * 2, Cin))
    pi = _q_int8_per_token(psi.imag.permute(0, 1, 3, 2).reshape(B * T * 2, Cin))
    or_ = torch.matmul(pr, Wr) - torch.matmul(pi, Wi)
    oi_ = torch.matmul(pr, Wi) + torch.matmul(pi, Wr)
    Cout = W_re.shape[0]
    return torch.complex(or_, oi_).view(B, T, 2, Cout).permute(0, 1, 3, 2).contiguous()


@torch.no_grad()
def forward_su2_w8a8(model: SU2SequenceModelV13, x: torch.Tensor) -> torch.Tensor:
    """
    Strict W8A8 forward for SU2SequenceModelV13:
      Symmetric per-channel INT8 weights AND dynamic per-token INT8 activations across EVERY
      channel-mixing matrix (E_lift, CK/CQ/CV/CO/CO_slow/Cwf/Cuf/Cws/Cus), Heisenberg/DMI (J, D), and readout!
    """
    import lab.core.su2_waveguide as sw
    orig_mix = sw.covariant_channel_mix
    orig_get_J = []
    orig_get_D = []
    orig_c_b = []

    def _make_q_get(fn):
        def _q(dt):
            return _q_int8_per_channel(fn(dt))
        return _q

    def _make_q_c_b(att):
        fn0 = att.compute_B_and_energy
        def _q(m, m0_hat, M0, tau_b, B_bragg, J, D, need_energy=False):
            # Quantize m activations per-token across channels before J, D matmuls!
            mq = _q_int8_per_token(m.transpose(-2, -1)).transpose(-2, -1)
            return fn0(mq, m0_hat, M0, tau_b, B_bragg, J, D, need_energy=need_energy)
        return _q

    try:
        sw.covariant_channel_mix = _covariant_mix_w8a8
        for cav in model.cavities:
            att = cav.attractor
            orig_get_J.append((att, att.get_J))
            orig_get_D.append((att, att.get_D))
            att.get_J = _make_q_get(att.get_J)
            att.get_D = _make_q_get(att.get_D)
            att._w8a8_quant_m = True

        ex = model(x, return_extras=True)
        psi_out = ex["psi_out"]
        rt = psi_out.real.dtype
        protos = model.get_readout_protos(rt)
        w = model.w_out.to(dtype=rt).view(1, 1, model.C_emb, 1)
        pw = psi_out * w
        B, T = psi_out.shape[0], psi_out.shape[1]
        p_fr = _q_int8_per_token(pw.real.reshape(B * T, model.C_emb * 2))
        p_fi = _q_int8_per_token(pw.imag.reshape(B * T, model.C_emb * 2))
        pr_r = _q_int8_per_channel(protos.real.reshape(model.n_classes, model.C_emb * 2))
        pr_i = _q_int8_per_channel(protos.imag.reshape(model.n_classes, model.C_emb * 2))
        logits = (torch.matmul(p_fr, pr_r.T) + torch.matmul(p_fi, pr_i.T)).view(B, T, model.n_classes)
        logits = logits + model.out_bias.to(dtype=rt).view(1, 1, model.n_classes)
        return logits
    finally:
        sw.covariant_channel_mix = orig_mix
        for att, fn in orig_get_J:
            att.get_J = fn
            att._w8a8_quant_m = False
        for att, fn in orig_get_D:
            att.get_D = fn


# ============================================================
# 3. Evaluation, Position-Binned bpb, AUROC & English Physics Telemetry
# ============================================================

def _make_eval_chunks(stream: torch.Tensor, T: int, max_seqs: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    n_seq = (stream.numel() - 1) // T
    if max_seqs is not None:
        n_seq = min(n_seq, max_seqs)
    tot = n_seq * T
    x = stream[:tot].view(n_seq, T)
    y = stream[1:tot + 1].view(n_seq, T)
    return x, y


def _roc_auc_binary(scores: np.ndarray, labels01: np.ndarray) -> float:
    """Exact rank-sum ROC-AUC (zero external sklearn dependency!)."""
    pos = labels01.astype(bool)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


@torch.no_grad()
def eval_lm_bpb(
    model: nn.Module,
    stream: torch.Tensor,
    T: int,
    dev: torch.device,
    bs: int = 32,
    kv_window: int | None = None,
    max_seqs: int | None = None,
    w8a8: bool = False,
    tau_spike: float = 0.0,
) -> dict:
    model.eval()
    is_su2 = isinstance(model, SU2SequenceModelV13)
    x_all, y_all = _make_eval_chunks(stream, T, max_seqs=max_seqs)
    N_seq = x_all.shape[0]
    m_eval = make_w8a8_gpt(model).to(dev) if (w8a8 and not is_su2) else model

    pos_nll_sum = torch.zeros(T, device=dev, dtype=torch.float64)
    tot_nll = 0.0
    tot_tok = 0
    skip_cnt = 0
    tot_gate = 0

    for i in range(0, N_seq, bs):
        xb = x_all[i:i + bs].to(dev, dtype=torch.long)
        yb = y_all[i:i + bs].to(dev, dtype=torch.long)
        if is_su2:
            if w8a8:
                lg = forward_su2_w8a8(model, xb)
            elif tau_spike > 0.0:
                ex = model(xb, tau_spike=tau_spike, return_extras=True)
                lg = ex["logits"]
                for g in ex["gates"]:
                    skip_cnt += int((g["beta_slow"] == 0.0).sum().item())
                    tot_gate += g["beta_slow"].numel()
            else:
                lg, _ = model(xb)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda" and not w8a8)):
                lg = m_eval(xb, kv_window=kv_window)
            lg = lg.float()

        nll = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1), reduction="none").view(xb.shape[0], T)
        pos_nll_sum += nll.double().sum(dim=0)
        tot_nll += float(nll.double().sum().item())
        tot_tok += int(nll.numel())

    pos_bpb = (pos_nll_sum / float(N_seq) / LN2).cpu().numpy()
    res = {
        "T": T, "n_seqs": N_seq,
        "bpb": round(float(tot_nll / max(1, tot_tok) / LN2), 4),
    }
    if T >= 2048:
        res["bins"] = {
            "0_255":     round(float(pos_bpb[0:256].mean()), 4),
            "256_1023":  round(float(pos_bpb[256:1024].mean()), 4),
            "1024_2047": round(float(pos_bpb[1024:2048].mean()), 4),
        }
    elif T >= 1024:
        res["bins"] = {
            "0_255":    round(float(pos_bpb[0:256].mean()), 4),
            "256_1023": round(float(pos_bpb[256:1024].mean()), 4),
        }
    if tau_spike > 0.0:
        res["pct_tokens_skipped"] = round(100.0 * skip_cnt / max(1, tot_gate), 2)
    return res


@torch.no_grad()
def compute_english_telemetry(model: nn.Module, test_stream: torch.Tensor, dev: torch.device) -> dict:
    """
    Mandatory Wave-2 English Telemetry (T=2048):
      - Activation outlier ratio S_act = max|x| / rms(x) on ALL models (SU2 & GPT!)
      - For SU2 models:
          * lambda_L attractor contraction + geodesic kick recovery % (delta_0 = 0.25 rad, K_kick = 6)
          * R_+ epistemic surprise AUROC predicting top-20% highest next-byte NLL + Pearson r
          * Two-Photon Born event sparsity sweep (tau_spike in {0, 1e-4, 1e-3, 1e-2, 5e-2}) at T=2048!
    """
    model.eval()
    is_su2 = isinstance(model, SU2SequenceModelV13)
    x_all, y_all = _make_eval_chunks(test_stream, 2048, max_seqs=32)

    if not is_su2:
        s_acts = []
        for i in range(0, x_all.shape[0], 8):
            xb = x_all[i:i + 8].to(dev, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                _, sa = model(xb, kv_window=None, return_s_act=True)
            s_acts.append(sa)
        return {"S_act_resid_max": round(float(max(s_acts)), 3), "S_act_resid_mean": round(float(np.mean(s_acts)), 3)}

    # --- SU2 Telemetry ---
    s_act_cav_list, s_act_out_list = [], []
    rp_all, nll_all = [], []
    for i in range(0, x_all.shape[0], 4):
        xb = x_all[i:i + 4].to(dev, dtype=torch.long)
        yb = y_all[i:i + 4].to(dev, dtype=torch.long)
        ex = model(xb, return_extras=True)
        pf = ex["psi_final"]
        po = ex["psi_out"]
        # Cavity unit spinors [Re, Im]
        pf_r = torch.cat([pf.real, pf.imag], dim=-1)
        s_act_cav_list.append(float(pf_r.abs().max().item() / torch.sqrt((pf_r ** 2).mean()).clamp_min(1e-12).item()))
        # Pre-readout adjoint-projected spinors
        po_r = torch.cat([po.real, po.imag], dim=-1)
        s_act_out_list.append(float(po_r.abs().max().item() / torch.sqrt((po_r ** 2).mean()).clamp_min(1e-12).item()))

        nll = F.cross_entropy(ex["logits"].reshape(-1, 256), yb.reshape(-1), reduction="none")
        rp_all.append(ex["r_plus_tok"].reshape(-1).cpu().numpy())
        nll_all.append(nll.cpu().numpy())

    rp_vec = np.concatenate(rp_all)
    nll_vec = np.concatenate(nll_all)
    thr20 = np.quantile(nll_vec, 0.80)
    top20_lbl = (nll_vec >= thr20).astype(np.int64)
    auroc = _roc_auc_binary(rp_vec, top20_lbl)
    r_pear = float(np.corrcoef(rp_vec, nll_vec)[0, 1]) if (rp_vec.std() > 1e-12 and nll_vec.std() > 1e-12) else 0.0

    # Geodesic kick recovery & Lyapunov contraction lambda_L on final cavity's S3LarmorAttractor!
    xb_k = x_all[:2, :512].to(dev, dtype=torch.long)  # 1,024 English token states
    rt = model.emb.weight.dtype
    psi = model.get_unit_embeddings(rt)[xb_k]
    if model.E_lift_re is not None:
        from lab.core.su2_waveguide import covariant_channel_mix
        psi = norm_spinor_safe(covariant_channel_mix(psi, model.E_lift_re, model.E_lift_im), eps=1e-6)
    for cav in model.cavities[:-1]:
        psi = cav(psi)["psi"]
    last_cav = model.cavities[-1]
    _, p0_h, M0 = last_cav.peierls(psi)
    Phi = last_cav.memory(p0_h[:, :, :last_cav.C_pub])
    att = last_cav.attractor
    base_fin = att.rollout(p0_h, p0_h, M0, Phi, K=last_cav.K)["psi"]

    # Inject exact geodesic kick of angle delta_0 = 0.25 rad on S^3 orthogonal to base_fin!
    delta_0 = 0.25
    rnd = torch.complex(torch.randn_like(base_fin.real), torch.randn_like(base_fin.imag))
    # Orthogonal component in R^4 = C^2: v_perp = rnd - Re<base_fin|rnd> * base_fin
    dot_r = (base_fin.real * rnd.real + base_fin.imag * rnd.imag).sum(dim=-1, keepdim=True)
    v_perp = rnd - dot_r * base_fin
    v_hat = norm_spinor_safe(v_perp, eps=1e-8)
    psi_kicked = math.cos(delta_0) * base_fin + math.sin(delta_0) * v_hat

    K_kick = 6
    ref_after = att.rollout(base_fin, p0_h, M0, Phi, K=K_kick)["psi"]
    kick_after = att.rollout(psi_kicked, p0_h, M0, Phi, K=K_kick)["psi"]
    # Geodesic angle on S^3: arccos(|Re<ref | kick>|) or on Bloch S^2: arccos(m_ref . m_kick)
    m_ref = bloch_vector(ref_after)
    m_kck = bloch_vector(kick_after)
    m0_ref = bloch_vector(base_fin)
    m0_kck = bloch_vector(psi_kicked)
    ang0 = torch.acos((m0_ref * m0_kck).sum(dim=-1).clamp(-1.0, 1.0)).clamp_min(1e-6)
    angK = torch.acos((m_ref * m_kck).sum(dim=-1).clamp(-1.0, 1.0)).clamp_min(1e-7)
    lam_L = float((torch.log(angK / ang0) / float(K_kick)).mean().item())
    recov_pct = float((angK < 0.5 * ang0).float().mean().item() * 100.0)

    # Two-Photon Born event sparsity sweep on T=2048 English (64 seqs = 131K bytes for fast exact sweep!)
    sparsity_rows = []
    base_bpb = None
    for tau in (0.0, 1e-4, 1e-3, 1e-2, 5e-2):
        r_t = eval_lm_bpb(model, test_stream, T=2048, dev=dev, bs=8, max_seqs=64, tau_spike=tau)
        if base_bpb is None:
            base_bpb = r_t["bpb"]
        sparsity_rows.append({
            "tau_spike": tau,
            "pct_tokens_skipped": r_t.get("pct_tokens_skipped", 0.0),
            "bpb_2048": r_t["bpb"],
            "delta_bpb": round(r_t["bpb"] - base_bpb, 4),
        })

    return {
        "S_act_cavity_spinor": round(float(max(s_act_cav_list)), 3),
        "S_act_psi_out": round(float(max(s_act_out_list)), 3),
        "lambda_L": round(lam_L, 4),
        "kick_recovery_pct": round(recov_pct, 2),
        "r_plus_surprise_auroc": round(auroc, 4),
        "r_plus_nll_pearson_r": round(r_pear, 4),
        "born_sparsity_2048": sparsity_rows,
    }


# ============================================================
# 4. Pre-Flight 15s Profiler + Identical-Budget Training Worker
# ============================================================

def run_preflight_profile(dev: torch.device) -> dict:
    """Benchmark ms/step & peak VRAM on RTX 4090 for V13_LM_SU2_Pure vs GPT_RoPE_Loop6 to lock budget cleanly."""
    wt2 = torch.load(DATA_WT2, map_location="cpu", weights_only=True)
    tr = wt2["train"]
    T = 256
    win_t, run_t = get_wave1_time_mode()
    print("=== WAVE 2 PRE-FLIGHT GPU PROFILER (WikiText-2 T=256) ===", flush=True)
    prof = {}
    for grp, bs in [("V13_LM_SU2_Pure", 32), ("V13_LM_SU2_Pure", 64), ("V13_LM_GPT_RoPE_Loop6", 64), ("V13_LM_GPT_RoPE_1Pass", 64)]:
        torch.cuda.empty_cache()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        m = build_lm_model(grp, dev, win_t, run_t)
        opt = HybridMuonAdamW(m, lr_muon=0.015, lr_adam=4e-3, weight_decay=1e-4)
        is_su2 = isinstance(m, SU2SequenceModelV13)
        for st_i in range(12):
            if st_i == 4:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            off = torch.randint(0, tr.numel() - T - 1, (bs,))
            idx = off[:, None] + torch.arange(T + 1)[None, :]
            chunk = tr[idx].to(dev, dtype=torch.long)
            xb, yb = chunk[:, :-1], chunk[:, 1:]
            opt.zero_grad(set_to_none=True)
            if is_su2:
                lg, rp = m(xb)
                loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1)) + 0.005 * rp
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    lg = m(xb)
                    loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 8.0
        pk = (torch.cuda.max_memory_reserved() / 1e9) if dev.type == "cuda" else 0.0
        key = f"{grp}_bs{bs}"
        prof[key] = {"ms_step": round(ms, 2), "tok_per_sec": round((bs * T) / (ms / 1000.0), 0), "peak_vram_gb": round(pk, 2), "params": count_params(m)}
        print(f"  {key:<32} | p={count_params(m):7d} | {ms:6.1f} ms/step | {prof[key]['tok_per_sec']:8.0f} B/s | PeakVRAM={pk:.2f}GB", flush=True)
        del m, opt
    return prof


def worker_lm(group: str, seed: int, total_bytes: int = 24_576_000, bs: int = 64, force: bool = False):
    """Train ONE WikiText-2 Raw-Byte LM run on exact byte budget (e.g. 24.576M bytes = 1,500 steps @ bs=64, T=256)."""
    jid = f"{group}__s{seed}"
    done_p = RES_DIR / f"{jid}.done.json"
    ckpt_p = CKPT_DIR / f"{jid}_best.pt"
    if done_p.exists() and ckpt_p.exists() and not force:
        print(f"  [SKIP DONE] {jid}", flush=True)
        return

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    wt2 = torch.load(DATA_WT2, map_location="cpu", weights_only=True)
    tr_stream = wt2["train"]
    va_stream = wt2["val"]
    te_stream = wt2["test"]

    win_t, run_t = get_wave1_time_mode()
    model = build_lm_model(group, dev, win_t, run_t)
    is_su2 = isinstance(model, SU2SequenceModelV13)
    n_params = count_params(model)

    # Pre-training 11-gate float64 check on seed 42 SU(2) models!
    pre_gates_pass = True
    if is_su2 and seed == 42:
        pg = run_v13_all_11_gates(model, tag=f"{jid}_pre", n_adv=128, include_so5=False)
        pre_gates_pass = pg["PASS"]
        assert pre_gates_pass, f"LM PRE-GATE FAILED for {jid}: {pg}"

    T = 256
    # Use identical byte token budget across ALL 19 runs!
    total_steps = max(200, int(round(total_bytes / float(bs * T))))
    # Same fair Muon + AdamW-1D recipe across ALL models!
    opt = HybridMuonAdamW(model, lr_muon=0.016, momentum=0.95, lr_adam=4e-3, weight_decay=1e-4)
    opt.init_lr_tracking()

    t0 = time.perf_counter()
    print(
        f"=== [WAVE2 LM {jid}] p={n_params} steps={total_steps} bs={bs} T={T} bytes={total_steps*bs*T/1e6:.2f}M "
        f"time_mode={(run_t if LM_GROUPS[group].get('alt_time') else win_t) if is_su2 else LM_GROUPS[group]['pos_type']} PreGates={pre_gates_pass} ===",
        flush=True,
    )

    tr_len = tr_stream.numel()
    rng_g = torch.Generator().manual_seed(seed * 997 + 13)
    ar_T1 = torch.arange(T + 1)

    best_va_bpb, best_sd = 1e9, None
    eval_every = max(100, total_steps // 6)
    warm = max(20, int(0.05 * total_steps))

    for step in range(1, total_steps + 1):
        model.train()
        if step <= warm:
            lr_sc = 0.1 + 0.9 * (step / warm)
        else:
            prog = (step - warm) / max(1, total_steps - warm)
            lr_sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_scale(lr_sc)

        off = torch.randint(0, tr_len - T - 1, (bs,), generator=rng_g)
        chunk = tr_stream[off[:, None] + ar_T1[None, :]].to(dev, dtype=torch.long)
        xb, yb = chunk[:, :-1], chunk[:, 1:]

        opt.zero_grad(set_to_none=True)
        if is_su2:
            lg, rp = model(xb)
            loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1)) + 0.005 * rp
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        if (step % eval_every == 0) or (step == total_steps):
            va_r = eval_lm_bpb(model, va_stream, T=256, dev=dev, bs=64, max_seqs=256)
            print(f"  [{jid}] step={step:4d}/{total_steps} ({time.perf_counter()-t0:5.1f}s) | tr_bpb={loss.item()/LN2:.4f} | val256_bpb={va_r['bpb']:.4f}", flush=True)
            if va_r["bpb"] < best_va_bpb:
                best_va_bpb = va_r["bpb"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    model.eval()
    atomic_torch_save(best_sd, ckpt_p)

    # Full Test Evaluation across T in {256, 1024, 2048} (full 1.29M-byte test set!)
    # Plus Matched-312 KB Sliding Window (W_kv = 208) for GPT models!
    eval_full = {}
    eval_matched_312kb = {}
    for T_e, bs_e in ((256, 64), (1024, 16), (2048, 8)):
        r_f = eval_lm_bpb(model, te_stream, T=T_e, dev=dev, bs=bs_e, kv_window=None)
        eval_full[str(T_e)] = r_f
        if not is_su2 and T_e > 208:
            r_m = eval_lm_bpb(model, te_stream, T=T_e, dev=dev, bs=bs_e, kv_window=208)
            eval_matched_312kb[str(T_e)] = r_m
        else:
            eval_matched_312kb[str(T_e)] = r_f

    # True Fake-Quantized W8A8 Delta-bpb (on T=256 and T=2048, 64 seqs = 131K bytes for exact paired FP32 vs W8A8!)
    fp32_256 = eval_lm_bpb(model, te_stream, T=256, dev=dev, bs=64, max_seqs=256, w8a8=False)["bpb"]
    w8a8_256 = eval_lm_bpb(model, te_stream, T=256, dev=dev, bs=64, max_seqs=256, w8a8=True)["bpb"]
    fp32_2k = eval_lm_bpb(model, te_stream, T=2048, dev=dev, bs=8, max_seqs=64, w8a8=False)["bpb"]
    w8a8_2k = eval_lm_bpb(model, te_stream, T=2048, dev=dev, bs=8, max_seqs=64, w8a8=True)["bpb"]
    w8a8_diag = {
        "fp32_256_bpb": fp32_256, "w8a8_256_bpb": w8a8_256, "delta_256_bpb": round(w8a8_256 - fp32_256, 4),
        "fp32_2048_bpb": fp32_2k, "w8a8_2048_bpb": w8a8_2k, "delta_2048_bpb": round(w8a8_2k - fp32_2k, 4),
    }

    # English Physics Telemetry (on all seeds for S_act / lambda_L / AUROC / sparsity!)
    telem = compute_english_telemetry(model, te_stream, dev)

    # Post-training 11-gate float64 verification on SU(2) seed 42 checkpoints!
    post_gates = None
    if is_su2 and seed == 42:
        post_gates = run_v13_all_11_gates(model, tag=f"{jid}_post", n_adv=250, include_so5=False)

    doc = {
        "name": jid, "group": group, "seed": seed, "params": n_params,
        "phys_frac": model.physics_param_fraction() if is_su2 else {"total": n_params, "physics": 0, "io": n_params, "physics_frac": 0.0},
        "state_bytes": model.state_bytes()["total_bytes"] if is_su2 else (model.kv_bytes_per_token() * 2048),
        "matched_w_kv": None if is_su2 else 208,
        "time_mode": (run_t if LM_GROUPS[group].get("alt_time") else win_t) if is_su2 else LM_GROUPS[group]["pos_type"],
        "total_bytes_trained": total_steps * bs * T,
        "train_sec": round(train_sec, 1),
        "best_val_256_bpb": best_va_bpb,
        "test_full": eval_full,
        "test_matched_312kb": eval_matched_312kb,
        "w8a8_quant": w8a8_diag,
        "telemetry": telem,
        "pre_gates_pass": pre_gates_pass,
        "post_gates": post_gates,
    }
    atomic_json_save(doc, done_p)
    print(
        f"[DONE LM {jid:<30}] p={n_params:6d} ({train_sec:5.1f}s) | "
        f"T256={eval_full['256']['bpb']:.4f} T1K={eval_full['1024']['bpb']:.4f} T2K={eval_full['2048']['bpb']:.4f} "
        f"(Matched312KB_2K={eval_matched_312kb['2048']['bpb']:.4f}) | W8A8 Δ2K={w8a8_diag['delta_2048_bpb']:+.4f}",
        flush=True,
    )


# ============================================================
# 5. Master Summary Assembler & Publication-Grade Figure 17 Renderer (`--plot-only`!)
# ============================================================

def _ms(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4)}


def render_fig17(full: dict) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(20.0, 13.0), dpi=165)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)
    fig.suptitle(
        "Fig 17 · Protocol v13-Seq — SO(5) Exact S₅ Extrapolation, 100%-Pure SU(2) Sequence Engine & First WikiText-2 Raw-Byte LM",
        fontsize=13.8, fontweight="bold", y=0.985,
    )

    w1 = full.get("wave1", {})
    w2 = full.get("wave2_lm", {})

    # ------------------------------------------------------------------
    # Panel A: 13A Exact Order-120 S_5 Representation Ladder (L=12 -> 128)
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    Ls = [12, 16, 32, 64, 128]
    s5_v10 = w1.get("v10_anchors", {}).get("10a_s5", {})
    so5 = w1.get("bench_13a_so5", {})
    if so5 and "extrap_final_acc" in so5:
        ys = [so5["extrap_final_acc"][str(L)] * 100.0 for L in Ls]
        axA.plot(Ls, ys, "-o", color="#80ed99", lw=2.8, ms=6.5, label="v13 SO(5) (det=+1, H=8)")
    for k, lbl, col, fmt in [
        ("B10A_S5_Gauge_DiracU4",     "v10 Dirac U(4)",   "#ffd166", "--*"),
        ("B10A_S5_Gauge_DiracSU4",    "v10 Dirac SU(4)",  "#f77f00", "-.^"),
        ("B10A_S5_Gauge_SU2",         "v10 Pauli SU(2)",  "#4cc9f0", "--s"),
        ("B10A_S5_Gauge_SO3",         "v10 Real SO(3)",   "#adb5bd", ":x"),
        ("B10A_S5_LoopedTrans_RoPE",  "v10 Trans RoPE",   "#c77dff", "-.d"),
        ("B10A_S5_LoopedTrans_ALiBi", "v10 Trans ALiBi",  "#ff595e", ":v"),
    ]:
        if k in s5_v10:
            ys = [s5_v10[k]["extrap_final_acc"][str(L)] * 100.0 for L in Ls]
            axA.plot(Ls, ys, fmt, color=col, lw=1.9, label=lbl)
    axA.axhline(100.0 / 60.0, color="#4cc9f0", ls=":", lw=1.0, alpha=0.6)
    axA.set_xscale("log", base=2); axA.set_xticks(Ls); axA.set_xticklabels([str(L) for L in Ls])
    axA.set_ylim(-3, 108)
    axA.set_xlabel("Sequence Length L (Symmetric Group S₅, |S₅| = 120)")
    axA.set_ylabel("Final-Token Exact Acc (%)")
    axA.set_title("A. 13A Exact Peierls Gauge Transport: SO(5) on S₅ (L = 12 → 128)", fontweight="bold", fontsize=10.5)
    axA.grid(alpha=0.2); axA.legend(fontsize=7.6, ncol=2, loc="center right", framealpha=0.86)

    # ------------------------------------------------------------------
    # Panel B: 13B Anchored Comparison (Luma/Neri Prefix-Swap & MQAR T=8K <= 48 KB)
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    ln13 = w1.get("bench_13b_luma_neri", {})
    mq13 = w1.get("bench_13b_mqar", {})
    ln10 = w1.get("v10_anchors", {}).get("10b_luma_neri", {})
    mq10 = w1.get("v10_anchors", {}).get("10b_mqar", {})

    b_items = [
        ("v13\nCoordDC",    ln13.get("V13_SU2_Pure_CoordDC", {}).get("prefix_swap_acc", 0)*100,       mq13.get("V13_SU2_Pure_CoordDC", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
        ("v13\nProperDC",   ln13.get("V13_SU2_Pure_ProperTime_DC", {}).get("prefix_swap_acc", 0)*100, mq13.get("V13_SU2_Pure_ProperTime_DC", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
        ("v13\nRealDC",     ln13.get("V13_SU2_Real_DC", {}).get("prefix_swap_acc", 0)*100,            mq13.get("V13_SU2_Real_DC", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
        ("v13\nNoLarmor",   ln13.get("V13_SU2_NoLarmor_Fair", {}).get("prefix_swap_acc", 0)*100,      mq13.get("V13_SU2_NoLarmor_Fair", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
        ("v13\nBoltzLoc",   ln13.get("V13_SU2_BoltzLocal_Control", {}).get("prefix_swap_acc", 0)*100, mq13.get("V13_SU2_BoltzLocal_Control", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
        ("v10\nRealDelta",  ln10.get("B10B_LN_Real_Delta", {}).get("prefix_swap_acc", 0)*100,         mq10.get("B10B_MQ_Real_Delta", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
        ("v10\nAdd1D",      ln10.get("B10B_LN_Additive_1DShift", {}).get("prefix_swap_acc", 0)*100,   mq10.get("B10B_MQ_Additive_1DShift", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
        ("v10\nRoPE",       ln10.get("B10B_LN_Trans_RoPE_Muon", {}).get("prefix_swap_acc", 0)*100,    mq10.get("B10B_MQ_Trans_RoPE_Muon", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0)*100),
    ]
    xb = np.arange(len(b_items))
    v_ln = [it[1] for it in b_items]
    v_mq = [it[2] for it in b_items]
    axB.bar(xb - 0.19, v_ln, width=0.36, color="#80ed99", alpha=0.90, label="Luma/Neri Prefix-Swap (%)")
    axB.bar(xb + 0.19, v_mq, width=0.36, color="#4cc9f0", alpha=0.88, label="MQAR T=8,192 All (%, ≤48 KB)")
    for xi, a1, a2 in zip(xb, v_ln, v_mq):
        axB.text(xi - 0.19, a1 + 1.2, f"{a1:.0f}", ha="center", fontsize=7.2, fontweight="bold")
        axB.text(xi + 0.19, a2 + 1.2, f"{a2:.0f}", ha="center", fontsize=7.2)
    axB.axvline(4.5, color="#ffd166", ls="--", lw=1.2, alpha=0.75)
    axB.set_xticks(xb); axB.set_xticklabels([it[0] for it in b_items], fontsize=7.7)
    axB.set_ylim(0, 112); axB.set_ylabel("Exact Accuracy (%)")
    axB.set_title("B. 13B Pure SU(2) (≤41.25 KiB) Anchored Directly Against v10 Winners & RoPE", fontweight="bold", fontsize=10.5)
    axB.grid(axis="y", alpha=0.2); axB.legend(fontsize=8.0, loc="upper right", framealpha=0.86)

    # ------------------------------------------------------------------
    # Panel C: Wave 2 WikiText-2 Position-Binned bpb (Full 3MB KV vs Matched 312KB!)
    # ------------------------------------------------------------------
    axC = fig.add_subplot(gs[1, 0])
    grps = w2.get("groups", {})
    bins_k = ["0_255", "256_1023", "1024_2047"]
    bins_lbl = ["[0..255]\n(In-Dist)", "[256..1023]\n(4× Extrap)", "[1024..2047]\n(8× Extrap)"]
    xc = np.arange(3)
    c_specs = [
        ("V13_LM_SU2_Pure",           "test_full",          "SU(2) Pure (414K, 312 KB)",        "#80ed99", "-o",  2.6),
        ("V13_LM_SU2_NoPrecess_Fair", "test_full",          "SU(2) NoPrecess Fair (312 KB)",    "#ffd166", "--s", 2.0),
        ("V13_LM_GPT_RoPE_Loop6",     "test_full",          "GPT RoPE Loop6 (Full 3.0 MB KV)",  "#c77dff", "-.^", 2.1),
        ("V13_LM_GPT_RoPE_Loop6",     "test_matched_312kb", "GPT RoPE Loop6 (312 KB W=208)",    "#c77dff", ":^",  1.8),
        ("V13_LM_GPT_ALiBi_Loop6",    "test_full",          "GPT ALiBi Loop6 (Full 3.0 MB KV)", "#4cc9f0", "-.D", 2.1),
        ("V13_LM_GPT_ALiBi_Loop6",    "test_matched_312kb", "GPT ALiBi Loop6 (312 KB W=208)",   "#4cc9f0", ":D",  1.8),
        ("V13_LM_GPT_ALiBi_1Pass",    "test_full",          "GPT ALiBi 1-Pass (Full KV)",       "#ff595e", ":x",  1.7),
    ]
    for gname, fkey, lbl, col, fmt, lw in c_specs:
        if gname in grps and fkey in grps[gname]:
            b2k = grps[gname][fkey].get("2048_bins", {})
            if all(bk in b2k for bk in bins_k):
                ys = [b2k[bk]["mean"] for bk in bins_k]
                es = [b2k[bk]["std"] for bk in bins_k]
                axC.errorbar(xc, ys, yerr=es, fmt=fmt, color=col, lw=lw, capsize=3, ms=5.5, label=lbl)
    axC.set_xticks(xc); axC.set_xticklabels(bins_lbl, fontsize=9.0)
    axC.set_ylabel("Bits per Byte (bpb ↓ better, 3-seed mean ± SD)")
    axC.set_title("C. WikiText-2 Raw-Byte LM: Zero-Shot Extrapolation by Position Bin (T=256 → 2048)", fontweight="bold", fontsize=10.5)
    axC.grid(alpha=0.2); axC.legend(fontsize=7.4, loc="upper left", framealpha=0.86)

    # ------------------------------------------------------------------
    # Panel D (split cleanly into D1: S_act Outliers & True W8A8 + D2: 2-Photon Born Event Sparsity — ZERO overlap!)
    # ------------------------------------------------------------------
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.34)
    axD1 = fig.add_subplot(gs_d[0, 0])
    d_order = [
        ("V13_LM_SU2_Pure",           "SU(2)\nPure"),
        ("V13_LM_SU2_NoPrecess_Fair", "SU(2)\nNoPrec"),
        ("V13_LM_GPT_RoPE_1Pass",     "RoPE\n1Pass"),
        ("V13_LM_GPT_RoPE_Loop6",     "RoPE\nLoop6"),
        ("V13_LM_GPT_ALiBi_1Pass",    "ALiBi\n1Pass"),
        ("V13_LM_GPT_ALiBi_Loop6",    "ALiBi\nLoop6"),
    ]
    d_pres = [(k, lbl) for k, lbl in d_order if k in grps]
    if d_pres:
        xd = np.arange(len(d_pres))
        sa = [grps[k]["S_act"]["mean"] for k, _ in d_pres]
        sa_sd = [grps[k]["S_act"]["std"] for k, _ in d_pres]
        dw256 = [grps[k]["w8a8_delta_256_bpb"]["mean"] for k, _ in d_pres]
        dw2k = [grps[k]["w8a8_delta_2048_bpb"]["mean"] for k, _ in d_pres]
        cols_s = ["#80ed99" if "SU2" in k else "#ffd166" for k, _ in d_pres]
        bars = axD1.bar(xd, sa, width=0.58, yerr=sa_sd, capsize=3, color=cols_s, alpha=0.88)
        for xi, sv, d256, d2 in zip(xd, sa, dw256, dw2k):
            axD1.text(xi, sv + 0.35, f"{sv:.1f}×", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#ffffff")
            axD1.text(xi, 0.35, f"Δ256\n{d256:+.4f}", ha="center", va="bottom", fontsize=5.8, color="#0b0f14", fontweight="bold")
        axD1.set_xticks(xd); axD1.set_xticklabels([l for _, l in d_pres], fontsize=7.6)
        axD1.set_ylim(0, max(sa) * 1.24)
        axD1.set_ylabel("Activation Outlier S_act = max|x|/rms (↓)")
        axD1.set_title("D1. S_act Outliers & W8A8 Δ256", fontweight="bold", fontsize=10.0)
        axD1.grid(axis="y", alpha=0.2)

    axD2 = fig.add_subplot(gs_d[0, 1])
    s42 = grps.get("V13_LM_SU2_Pure", {}).get("seeds", {}).get("42", {})
    sp_rows = s42.get("telemetry", {}).get("born_sparsity_2048", [])
    if sp_rows:
        px = [r["pct_tokens_skipped"] for r in sp_rows]
        py = [r["delta_bpb"] * 1000.0 for r in sp_rows]  # millibits per byte!
        axD2.axhline(0.0, color="#888888", ls="--", lw=0.9)
        axD2.plot(px, py, "-o", color="#80ed99", lw=2.3, ms=5.5, label="SU(2) Pure (T=2048)")
        for x0, y0, r in zip(px, py, sp_rows):
            tau_v = r.get("tau_spike", r.get("tau", 0.0))
            if tau_v in (0.0, 0.001, 0.01, 0.05):
                axD2.annotate(f"τ={tau_v:g}\n({y0:+.1f}mb)", (x0, y0), textcoords="offset points", xytext=(0, -20 if y0 >= -1.0 else 8), ha="center", fontsize=6.5, color="#e6edf3")
        axD2.set_xlabel("% Slow-Memory Updates Skipped")
        axD2.set_ylabel("Δbpb (millibits/byte, ↓ better)")
        axD2.set_title("D2. 2-Photon Born Event Sparsity", fontweight="bold", fontsize=10.0)
        axD2.set_xlim(-5, max(px) + 10)
        axD2.set_ylim(min(py) - 1.5, max(py) + 1.5)
        axD2.grid(alpha=0.2); axD2.legend(fontsize=7.3, loc="lower left", framealpha=0.86)

    out_p = FIG_DIR / "fig17_v13_pure_su2_and_language.png"
    fig.savefig(out_p, bbox_inches="tight", dpi=165)
    plt.close(fig)
    return str(out_p)


def finalize_wave2():
    """Aggregate all 19 Wave-2 runs + Wave 1 summary -> results/v13_seq/v13_seq_results.json + Fig 17 + DONE_V13_ALL!"""
    w1 = json.loads((RES_DIR / "wave1_summary.json").read_text()) if (RES_DIR / "wave1_summary.json").exists() else {}
    groups_agg = {}
    for grp, sp in LM_GROUPS.items():
        runs = []
        for s in sp["seeds"]:
            p = RES_DIR / f"{grp}__s{s}.done.json"
            if p.exists():
                runs.append(json.loads(p.read_text()))
        if not runs:
            continue

        def _agg_eval(eval_key: str) -> dict:
            out = {}
            for T_s in ("256", "1024", "2048"):
                out[T_s] = _ms([r[eval_key][T_s]["bpb"] for r in runs])
            out["2048_bins"] = {
                bk: _ms([r[eval_key]["2048"]["bins"][bk] for r in runs])
                for bk in ("0_255", "256_1023", "1024_2047")
            }
            return out

        is_su2 = (sp["kind"] == "su2")
        s_act_vals = [
            r["telemetry"]["S_act_cavity_spinor"] if is_su2 else r["telemetry"]["S_act_resid_max"]
            for r in runs
        ]
        g_doc = {
            "n_seeds": len(runs),
            "params": runs[0]["params"],
            "phys_frac": runs[0]["phys_frac"],
            "state_bytes": runs[0]["state_bytes"],
            "time_mode": runs[0]["time_mode"],
            "total_bytes_trained": runs[0]["total_bytes_trained"],
            "test_full": _agg_eval("test_full"),
            "test_matched_312kb": _agg_eval("test_matched_312kb"),
            "w8a8_delta_256_bpb": _ms([r["w8a8_quant"]["delta_256_bpb"] for r in runs]),
            "w8a8_delta_2048_bpb": _ms([r["w8a8_quant"]["delta_2048_bpb"] for r in runs]),
            "S_act": _ms(s_act_vals),
            "seeds": {str(r["seed"]): r for r in runs},
        }
        if is_su2:
            g_doc["S_act_psi_out"] = _ms([r["telemetry"]["S_act_psi_out"] for r in runs])
            g_doc["lambda_L"] = _ms([r["telemetry"]["lambda_L"] for r in runs])
            g_doc["kick_recovery_pct"] = _ms([r["telemetry"]["kick_recovery_pct"] for r in runs])
            g_doc["r_plus_surprise_auroc"] = _ms([r["telemetry"]["r_plus_surprise_auroc"] for r in runs])
            g_doc["r_plus_nll_pearson_r"] = _ms([r["telemetry"]["r_plus_nll_pearson_r"] for r in runs])
        groups_agg[grp] = g_doc

    full = {
        "hardware": query_gpu_telemetry(),
        "wave1": w1,
        "wave2_lm": {"groups": groups_agg},
    }
    fig_p = render_fig17(full)
    full["fig17_path"] = fig_p
    atomic_json_save(full, RES_DIR / "v13_seq_results.json")
    Path("DONE_V13_ALL").write_text(f"DONE_V13_ALL {time.ctime()}\n")
    print(f"=== WAVE 2 COMPLETE -> {RES_DIR / 'v13_seq_results.json'} + {fig_p} + DONE_V13_ALL ===", flush=True)


def launch_wave2(total_bytes: int = 0, force: bool = False):
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    prof = run_preflight_profile(dev)
    atomic_json_save(prof, RES_DIR / "wave2_preflight_profile.json")

    # Auto-pick optimal batch_size & identical byte budget so ALL 19 runs finish cleanly in ~28-35 min!
    bs = 64 if prof["V13_LM_SU2_Pure_bs64"]["peak_vram_gb"] < 8.5 else 32
    ms_su2 = prof[f"V13_LM_SU2_Pure_bs{bs}"]["ms_step"]
    if total_bytes <= 0:
        # Target ~160-190s per SU2 job (7 SU2 jobs at 2-3 wide -> ~10-12 min, 12 GPT jobs at 3-4 wide -> ~8-12 min -> ~22-28 min total!)
        target_steps = int(round(170_000.0 / max(15.0, ms_su2)))
        target_steps = max(800, min(2000, (target_steps // 100) * 100))
        total_bytes = target_steps * bs * 256
    print(f"=== WAVE 2 BUDGET LOCKED: bs={bs}, steps={total_bytes // (bs * 256)}, total_bytes={total_bytes/1e6:.2f}M (IDENTICAL across all 19 runs!) ===", flush=True)

    # Queue SU2 jobs (7 runs, packed 2-3 wide depending on VRAM) then GPT jobs (12 runs, packed 3-4 wide!)
    vram_su2 = max(5.5, prof[f"V13_LM_SU2_Pure_bs{bs}"]["peak_vram_gb"] + 1.2)
    mw_su2 = max(1, min(3, int(22.0 // vram_su2)))
    jobs_su2 = [
        {
            "name": f"{grp}__s{s}",
            "cmd": f"PYTHONPATH=.:src python3 -u experiments/run_v13_wave2_lm.py --worker {grp} --seed {s} --total-bytes {total_bytes} --bs {bs}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"{grp}__s{s}.done.json"),
        }
        for grp in ("V13_LM_SU2_Pure", "V13_LM_SU2_AltTime", "V13_LM_SU2_NoPrecess_Fair")
        for s in LM_GROUPS[grp]["seeds"]
    ]
    run_gpu_queue(
        jobs_su2, vram_per_job_gb=vram_su2, max_workers=mw_su2, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )

    jobs_gpt = [
        {
            "name": f"{grp}__s{s}",
            "cmd": f"PYTHONPATH=.:src python3 -u experiments/run_v13_wave2_lm.py --worker {grp} --seed {s} --total-bytes {total_bytes} --bs {bs}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"{grp}__s{s}.done.json"),
        }
        for grp in ("V13_LM_GPT_RoPE_1Pass", "V13_LM_GPT_RoPE_Loop6", "V13_LM_GPT_ALiBi_1Pass", "V13_LM_GPT_ALiBi_Loop6")
        for s in LM_GROUPS[grp]["seeds"]
    ]
    run_gpu_queue(
        jobs_gpt, vram_per_job_gb=5.0, max_workers=4, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )

    finalize_wave2()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total-bytes", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        d = json.loads((RES_DIR / "v13_seq_results.json").read_text())
        print("Rendered:", render_fig17(d))
    elif args.finalize:
        finalize_wave2()
    elif args.profile:
        dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
        run_preflight_profile(dev)
    elif args.launch:
        launch_wave2(total_bytes=args.total_bytes, force=args.force)
    elif args.worker:
        worker_lm(args.worker, seed=args.seed, total_bytes=args.total_bytes or 24_576_000, bs=args.bs, force=args.force)
