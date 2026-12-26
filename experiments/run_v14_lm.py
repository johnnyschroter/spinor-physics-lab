"""
Protocol v14-LM — Track 1 Unified Runner (`experiments/run_v14_lm.py`):
  - Wave 0: float64 1e-12 Constitutional Gate Suite (pre- and post-training on ALL arms!)
  - Wave 1 (`14A`): S_5 (L=12->128), Luma/Neri (3 seeds), MQAR (512->8,192, 3 seeds) + 3 Surgical Ablations
    (`NoLocalKerr`, `NoGN`, `Beta01_Only`), <= 20.25 KiB state, anchored directly to v10 & v13!
  - Wave 2 (`14B`): WikiText-2 Raw UTF-8 Bytes (V=256), 3 epochs (33.18M bytes = 4,050 steps @ bs=32)
    WITH exact 1-epoch checkpoint eval (11.06M bytes = 1,350 steps) for exact v13 continuity!
    Arms: V14B_SU2_Full (3 seeds), V14B_GPT_ALiBi_Loop6 (3 seeds), V14B_SU2_NoGN, V14B_SU2_NoLocalKerr, V14B_SU2_NoPrecess_Fair.
  - Full Telemetry: W8A8 + Q4_0 (group-32) Delta-bpb, S_act, lambda_L, kick recovery %, R_+ AUROC,
    beta_t in [0, 2] histogram, W_loc vs M_slow energy share, slow-memory torque-skip curve, wall-clock s/ep & kB/s!
  - Publication-grade Fig 18 (`results/figures/fig18_v14_gross_neveu_and_english.png`, supports `--plot-only`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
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

from experiments.run_v13_wave2_lm import (
    DATA_WT2,
    LN2,
    MuonCausalLM,
    _make_eval_chunks,
    _q_int8_per_channel,
    _q_int8_per_token,
    _roc_auc_binary,
    make_w8a8_gpt,
)
from lab.core.gates_v14 import run_v14_wave0_gates
from lab.core.optim_muon import HybridMuonAdamW
from lab.core.su2_waveguide import bloch_vector, norm_spinor_safe
from lab.core.su2_waveguide_v14 import SU2SequenceModelV14, covariant_channel_mix_v14, enable_atomic_triton_compile
from lab.infra.gpu_queue import atomic_json_save, atomic_torch_save, configure_runtime, query_gpu_telemetry
from lab.tasks.seq_groups_v10 import get_v10_group_dataset
from lab.tasks.seq_luma_mqar import get_luma_neri_dataset, get_mqar_dataset
from models import count_params


RES_DIR = Path("results/v14_lm")
CKPT_DIR = Path("checkpoints/v14_lm")
LOG_DIR = Path("logs/v14_lm")
FIG_DIR = Path("results/figures")
for _d in (RES_DIR, CKPT_DIR, LOG_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 0. Exact WikiText-2 Loader (Bitwise-Identical to v13: 10951562 / 1148007 / 1292013 B)
# ============================================================

def ensure_wikitext2_bytes() -> dict[str, torch.Tensor]:
    if DATA_WT2.exists():
        d = torch.load(DATA_WT2, map_location="cpu", weights_only=False)
        assert (len(d["train"]), len(d["val"]), len(d["test"])) == (10951562, 1148007, 1292013), (
            f"WT2 byte mismatch: {(len(d['train']), len(d['val']), len(d['test']))}"
        )
        return d

    DATA_WT2.parent.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    out = {}
    for split_dst, split_src in (("train", "train"), ("val", "validation"), ("test", "test")):
        raw = "\n".join(ds[split_src]["text"]).encode("utf-8")
        out[split_dst] = torch.tensor(list(raw), dtype=torch.uint8)
    assert (len(out["train"]), len(out["val"]), len(out["test"])) == (10951562, 1148007, 1292013), (
        f"Downloaded WT2 byte mismatch: {(len(out['train']), len(out['val']), len(out['test']))}"
    )
    atomic_torch_save(out, DATA_WT2)
    return out


# ============================================================
# 1. Exact W8A8 AND 4-Bit Group-32 (Q4_0) Fake Quantization (Both SU2 & GPT!)
# ============================================================

def _q4_0_group32(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """
    Symmetric 4-bit group-32 (Q4_0) weight quantization along last dim:
      scale = max|w_g| / 7.0,  q = clamp(round(w_g / scale), -8, 7) * scale
    """
    orig_shape = w.shape
    d_last = orig_shape[-1]
    flat = w.reshape(-1, d_last)
    pad = (group_size - (d_last % group_size)) % group_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    g = flat.reshape(-1, flat.shape[-1] // group_size, group_size)
    scale = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    gq = torch.clamp(torch.round(g / scale), -8.0, 7.0) * scale
    out = gq.reshape(-1, flat.shape[-1])
    if pad > 0:
        out = out[:, :d_last]
    return out.reshape(orig_shape)


def make_q4_0_gpt(model: MuonCausalLM) -> MuonCausalLM:
    """Return a cloned MuonCausalLM with all linear & tied-embedding weights quantized to Q4_0 group-32."""
    m = copy.deepcopy(model).eval()
    with torch.no_grad():
        m.emb.weight.copy_(_q4_0_group32(m.emb.weight))
        for blk in m.blocks:
            for lin in (blk.qkv, blk.o_proj, blk.w1, blk.w2, blk.w3):
                lin.weight.copy_(_q4_0_group32(lin.weight))
    return m


def _covariant_mix_w8a8_v14_ri(pr_in: torch.Tensor, pi_in: torch.Tensor, W_re: torch.Tensor, W_im: torch.Tensor, use_bf16_gemm: bool = False):
    B, T, Cin, _ = pr_in.shape
    rt = pr_in.dtype
    Wr = _q_int8_per_channel(W_re.to(dtype=rt)).T
    Wi = _q_int8_per_channel(W_im.to(dtype=rt)).T
    pr = _q_int8_per_token(pr_in.permute(0, 1, 3, 2).reshape(B * T * 2, Cin))
    pi = _q_int8_per_token(pi_in.permute(0, 1, 3, 2).reshape(B * T * 2, Cin))
    or_ = torch.matmul(pr, Wr) - torch.matmul(pi, Wi)
    oi_ = torch.matmul(pr, Wi) + torch.matmul(pi, Wr)
    Cout = W_re.shape[0]
    return (
        or_.view(B, T, 2, Cout).permute(0, 1, 3, 2).contiguous(),
        oi_.view(B, T, 2, Cout).permute(0, 1, 3, 2).contiguous(),
    )


def _covariant_mix_q4_v14_ri(pr_in: torch.Tensor, pi_in: torch.Tensor, W_re: torch.Tensor, W_im: torch.Tensor, use_bf16_gemm: bool = False):
    B, T, Cin, _ = pr_in.shape
    rt = pr_in.dtype
    Wr = _q4_0_group32(W_re.to(dtype=rt)).T
    Wi = _q4_0_group32(W_im.to(dtype=rt)).T
    pr = pr_in.permute(0, 1, 3, 2).reshape(B * T * 2, Cin)
    pi = pi_in.permute(0, 1, 3, 2).reshape(B * T * 2, Cin)
    or_ = torch.matmul(pr, Wr) - torch.matmul(pi, Wi)
    oi_ = torch.matmul(pr, Wi) + torch.matmul(pi, Wr)
    Cout = W_re.shape[0]
    return (
        or_.view(B, T, 2, Cout).permute(0, 1, 3, 2).contiguous(),
        oi_.view(B, T, 2, Cout).permute(0, 1, 3, 2).contiguous(),
    )


@torch.no_grad()
def forward_su2_v14_quant(model: SU2SequenceModelV14, x: torch.Tensor, mode: str = "w8a8") -> torch.Tensor:
    """
    Strict fake-quantized forward for SU2SequenceModelV14:
      mode == 'w8a8': per-channel INT8 weights + dynamic per-token INT8 activations across EVERY GEMM, J, D, GN(P,Q), readout!
      mode == 'q4_0': symmetric 4-bit group-32 weights across EVERY GEMM, J, D, GN(P,Q), embedding/readout!
    """
    import lab.core.su2_waveguide_v14 as sw14
    orig_mix = sw14.covariant_channel_mix_v14_ri
    orig_get_J, orig_get_D = [], []
    orig_bf = model.use_bf16_gemm
    qfn_w = _q_int8_per_channel if mode == "w8a8" else _q4_0_group32

    def _make_q_get(fn):
        def _q(dt):
            return qfn_w(fn(dt))
        return _q

    try:
        model.set_bf16_gemm(False)
        sw14.covariant_channel_mix_v14_ri = _covariant_mix_w8a8_v14_ri if mode == "w8a8" else _covariant_mix_q4_v14_ri
        for cav in model.cavities:
            att = cav.attractor
            orig_get_J.append((att, att.get_J))
            orig_get_D.append((att, att.get_D))
            att.get_J = _make_q_get(att.get_J)
            att.get_D = _make_q_get(att.get_D)
            att._quant_fn_gn = qfn_w
            att._w8a8_quant_m = (mode == "w8a8")

        if mode == "q4_0":
            rt = model.emb.weight.dtype
            emb_q = _q4_0_group32(model.emb.weight.to(dtype=rt)).view(model.vocab_size, model.C_emb, 2, 2)
            emb_u = norm_spinor_safe(torch.complex(emb_q[..., 0], emb_q[..., 1]), eps=1e-8)
            ex = model.forward_from_embeddings(emb_u[x], return_extras=True)
            protos = emb_u if model.tie_readout else model.get_readout_protos(rt)
            psi_out = ex["psi_out"]
            scale_int = model.beta_temp.to(dtype=rt) / float(model.C_emb)
            w = (scale_int * model.w_out.to(dtype=rt)).view(1, 1, model.C_emb, 1)
            pw = psi_out * w
            B, T = psi_out.shape[0], psi_out.shape[1]
            p_fr = pw.real.reshape(B * T, model.C_emb * 2)
            p_fi = pw.imag.reshape(B * T, model.C_emb * 2)
            pr_r = protos.real.reshape(model.n_classes, model.C_emb * 2)
            pr_i = protos.imag.reshape(model.n_classes, model.C_emb * 2)
            logits = (torch.matmul(p_fr, pr_r.T) + torch.matmul(p_fi, pr_i.T)).view(B, T, model.n_classes)
            return logits + model.out_bias.to(dtype=rt).view(1, 1, model.n_classes)
        else:
            ex = model(x, return_extras=True)
            psi_out = ex["psi_out"]
            rt = psi_out.real.dtype
            protos = model.get_readout_protos(rt)
            scale_int = model.beta_temp.to(dtype=rt) / float(model.C_emb)
            w = (scale_int * model.w_out.to(dtype=rt)).view(1, 1, model.C_emb, 1)
            pw = psi_out * w
            B, T = psi_out.shape[0], psi_out.shape[1]
            p_fr = _q_int8_per_token(pw.real.reshape(B * T, model.C_emb * 2))
            p_fi = _q_int8_per_token(pw.imag.reshape(B * T, model.C_emb * 2))
            pr_r = _q_int8_per_channel(protos.real.reshape(model.n_classes, model.C_emb * 2))
            pr_i = _q_int8_per_channel(protos.imag.reshape(model.n_classes, model.C_emb * 2))
            logits = (torch.matmul(p_fr, pr_r.T) + torch.matmul(p_fi, pr_i.T)).view(B, T, model.n_classes)
            return logits + model.out_bias.to(dtype=rt).view(1, 1, model.n_classes)
    finally:
        sw14.covariant_channel_mix_v14_ri = orig_mix
        model.set_bf16_gemm(orig_bf)
        for att, fn in orig_get_J:
            att.get_J = fn
            att._w8a8_quant_m = False
            att._quant_fn_gn = None
        for att, fn in orig_get_D:
            att.get_D = fn


# ============================================================
# 2. Model Builders for Wave 1 (14A) & Wave 2 (14B)
# ============================================================

ARMS_14A = {
    "V14A_Full":        dict(R_GN=8, W_loc=32, beta_01_only=False),
    "V14A_NoLocalKerr": dict(R_GN=8, W_loc=0,  beta_01_only=False),
    "V14A_NoGN":        dict(R_GN=0, W_loc=32, beta_01_only=False),
    "V14A_Beta01_Only": dict(R_GN=8, W_loc=32, beta_01_only=True),
}


def build_14a_model(arm: str, vocab_size: int, n_classes: int, dev: torch.device, use_bf16: bool = False, chunk_size: int = 32) -> SU2SequenceModelV14:
    sp = ARMS_14A[arm]
    return SU2SequenceModelV14(
        vocab_size=vocab_size, n_classes=n_classes,
        C=16, C_priv=4, C_emb=None, n_layers=2, n_heads=2,
        m_k=4, m_v=5, m_g=4, R_GN=sp["R_GN"], W_loc=sp["W_loc"], m_loc=2,
        K=3, dt=0.14, spin_iters=2, chunk_size=chunk_size,
        beta_01_only=sp["beta_01_only"], disable_precess=False,
        tie_readout=False, beta_temp_init=8.0, use_bf16_gemm=use_bf16,
    ).to(dev)


GROUPS_14B = {
    "V14B_SU2_Full":           dict(kind="su2", seeds=[42, 43, 44], R_GN=24, W_loc=32, disable_precess=False),
    "V14B_GPT_ALiBi_Loop6":    dict(kind="gpt", seeds=[42, 43, 44], pos_type="alibi", K_loop=6),
    "V14B_SU2_NoGN":           dict(kind="su2", seeds=[42],         R_GN=0,  W_loc=32, disable_precess=False),
    "V14B_SU2_NoLocalKerr":    dict(kind="su2", seeds=[42],         R_GN=24, W_loc=0,  disable_precess=False),
    "V14B_SU2_NoPrecess_Fair": dict(kind="su2", seeds=[42],         R_GN=24, W_loc=32, disable_precess=True),
}


def build_14b_model(grp: str, dev: torch.device, use_bf16: bool = True) -> nn.Module:
    sp = GROUPS_14B[grp]
    if sp["kind"] == "gpt":
        return MuonCausalLM(
            vocab_size=256, d_model=96, n_heads=4, ff_dim=256, n_layers=4,
            pos_type=sp["pos_type"], K_loop=sp["K_loop"],
        ).to(dev)
    return SU2SequenceModelV14(
        vocab_size=256, n_classes=256,
        C_emb=48, C=126, C_priv=22, n_layers=4, n_heads=4,
        m_k=5, m_v=7, m_g=4, R_GN=sp["R_GN"], W_loc=sp["W_loc"], m_loc=4,
        K=3, dt=0.14, spin_iters=2, chunk_size=64,
        beta_01_only=False, disable_precess=sp["disable_precess"],
        tie_readout=True, beta_temp_init=12.0, use_bf16_gemm=use_bf16,
    ).to(dev)


def enable_cavity_submodule_compile(
    model: nn.Module, enable_compile: bool, dev: torch.device, tag: str, att_only: bool = False,
) -> tuple[bool, list]:
    """
    Compile each cavity's submodules via torch.compile(mode='default'):
      - att_only=False (14B T=256): compiles waveguide + memory + attractor (4.7x-8.5x fused speedup!)
      - att_only=True  (14A MQAR T=256/512): compiles ONLY attractor.rollout_ri (same N_tok=65536 across both shapes,
        compiles in ~15s with ZERO 9-level Blelloch / 16-chunk WY unroll hang!).
    """
    enable_atomic_triton_compile(False)
    if (not enable_compile) or dev.type != "cuda" or os.environ.get("TORCH_COMPILE_DISABLE", "0") == "1":
        return False, []
    if not isinstance(model, SU2SequenceModelV14):
        return False, []
    torch.set_float32_matmul_precision("high")
    restore = []
    try:
        for cav in model.cavities:
            orig_wg = cav.waveguide.forward_ri
            orig_mem = cav.memory.forward_ri
            orig_att = cav.attractor.rollout_ri
            restore.append((cav, orig_wg, orig_mem, orig_att))
            if not att_only:
                cav.waveguide.forward_ri = torch.compile(orig_wg, mode="default")
                cav.memory.forward_ri = torch.compile(orig_mem, mode="default")
            cav.attractor.rollout_ri = torch.compile(orig_att, mode="default")
        mode_s = "ATT-ONLY" if att_only else "FULL-3-SUBMOD"
        print(f"  [SUBMODULE TRITON COMPILE ARMED ({mode_s}) {tag}]", flush=True)
        return True, restore
    except Exception as e:
        for cav, ow, om, oa in restore:
            cav.waveguide.forward_ri = ow
            cav.memory.forward_ri = om
            cav.attractor.rollout_ri = oa
        print(f"  [COMPILE FALLBACK {tag}] {type(e).__name__}: {str(e)[:140]} -> eager", flush=True)
        return False, []


def restore_eager_cavities(restore: list) -> None:
    for cav, ow, om, oa in restore:
        cav.waveguide.forward_ri = ow
        cav.memory.forward_ri = om
        cav.attractor.rollout_ri = oa


def rearm_compiled_cavities(restore: list, compiled_refs: list) -> None:
    for (cav, _, _, _), (cw, cm, ca) in zip(restore, compiled_refs):
        cav.waveguide.forward_ri = cw
        cav.memory.forward_ri = cm
        cav.attractor.rollout_ri = ca


def maybe_compile_model(model: nn.Module, enable_compile: bool, dev: torch.device, tag: str) -> tuple[nn.Module, bool]:
    """Compatibility wrapper used by --profile."""
    ok, _ = enable_cavity_submodule_compile(model, enable_compile, dev, tag)
    return model, ok


# ============================================================
# 3. Pre-Flight Speed & Parity Profiler (`--profile`)
# ============================================================

def run_preflight_profile(dev: torch.device, enable_compile: bool = True) -> dict:
    wt2 = ensure_wikitext2_bytes()
    tr = wt2["train"]
    T = 256
    print("=== PROTOCOL v14-LM PRE-FLIGHT GPU PROFILER (Parity + Speed + VRAM) ===", flush=True)
    out = {"hardware": query_gpu_telemetry()}

    # 1. Exact bf16-GEMM vs fp32 eager parity check on 14B_SU2_Full
    torch.manual_seed(42)
    m_fp32 = build_14b_model("V14B_SU2_Full", dev, use_bf16=False).eval()
    m_bf16 = copy.deepcopy(m_fp32)
    m_bf16.set_bf16_gemm(True)
    x_p = tr[:2 * T].view(2, T).to(dev, dtype=torch.long)
    with torch.no_grad():
        l32, _ = m_fp32(x_p)
        lbf, _ = m_bf16(x_p)
        bf_diff = float((l32 - lbf).abs().max().item())
        bf_rel = float((l32 - lbf).abs().mean().item() / l32.abs().mean().clamp_min(1e-8).item())
    print(f"  [bf16-GEMM Parity] max_abs={bf_diff:.4e} mean_rel={bf_rel:.4e}", flush=True)
    out["bf16_parity"] = {"max_abs": round(bf_diff, 6), "mean_rel": round(bf_rel, 6)}
    del m_fp32, m_bf16

    # 2. Benchmark ms/step, s/ep (1350 steps @ bs=32), kB/s, peak VRAM for eager vs compiled!
    for label, grp, bs, use_bf, do_comp in [
        ("SU2_Full_bs32_eager_bf16", "V14B_SU2_Full", 32, True, False),
        ("SU2_Full_bs32_comp_bf16",  "V14B_SU2_Full", 32, True, enable_compile),
        ("GPT_ALiBi_Loop6_bs32",     "V14B_GPT_ALiBi_Loop6", 32, True, False),
    ]:
        torch.cuda.empty_cache()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        m = build_14b_model(grp, dev, use_bf16=use_bf)
        is_su2 = isinstance(m, SU2SequenceModelV14)
        m_run, compiled = maybe_compile_model(m, do_comp, dev, label) if do_comp else (m, False)
        opt = HybridMuonAdamW(m, lr_muon=0.015, lr_adam=4e-3, weight_decay=1e-4,
                              post_step_hook=(m.project_constraints_ if is_su2 else None))

        n_warm = 5 if compiled else 3
        n_meas = 12
        t0 = None
        for it in range(n_warm + n_meas):
            if it == n_warm:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            off = it * bs * T
            xb = tr[off:off + bs * T].view(bs, T).to(dev, dtype=torch.long)
            yb = tr[off + 1:off + bs * T + 1].view(bs, T).to(dev, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            if is_su2:
                lg, _ = m_run(xb)
                loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    lg = m_run(xb)
                    loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_meas
        ep_sec = dt_ms * 1350.0 / 1000.0
        kbs = (bs * T) / (dt_ms / 1000.0) / 1024.0
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if dev.type == "cuda" else 0.0
        out[label] = {
            "compiled": compiled, "ms_step": round(dt_ms, 2),
            "est_ep_sec": round(ep_sec, 1), "kB_per_sec": round(kbs, 1),
            "peak_vram_gb": round(peak_gb, 2),
        }
        print(
            f"  [{label:<26}] compiled={str(compiled):<5} | {dt_ms:6.1f} ms/step | "
            f"~{ep_sec:5.1f} s/ep | {kbs:6.1f} kB/s | PeakVRAM={peak_gb:5.2f} GB",
            flush=True,
        )
        del m, m_run, opt
        torch.cuda.empty_cache()

    atomic_json_save(out, RES_DIR / "preflight_profile.json")
    return out


# ============================================================
# 4. Wave 1 Worker (`14A`: S_5, Luma/Neri, MQAR 512->8,192)
# ============================================================

def worker_14a(task: str, arm: str, seed: int = 42, enable_compile: bool = False, force: bool = False) -> dict:
    tag = f"B14A_{task.upper()}_{arm}__s{seed}"
    done_p = RES_DIR / f"{tag}.done.json"
    ckpt_p = CKPT_DIR / f"{tag}_best.pt"
    if done_p.exists() and ckpt_p.exists() and not force:
        print(f"  [SKIP DONE] {tag}", flush=True)
        return json.loads(done_p.read_text())

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if task == "s5":
        ds = get_v10_group_dataset("s5", device=dev)
        epochs, bs, lr_m, lr_a = 45, 256, 0.020, 8e-3
    elif task == "ln":
        ds = get_luma_neri_dataset(device=dev)
        epochs, bs, lr_m, lr_a = 40, 128, 0.020, 8e-3
    elif task == "mq":
        ds = get_mqar_dataset(device=dev)
        epochs, bs, lr_m, lr_a = 36, 64, 0.018, 6e-3
    else:
        raise ValueError(f"Unknown 14A task: {task}")

    model = build_14a_model(arm, ds["vocab_size"], ds["n_classes"], dev, use_bf16=False, chunk_size=(64 if task == "mq" else 32))
    n_params = count_params(model)
    pf = model.physics_param_fraction()
    st_bytes = model.persistent_state_bytes()

    pre_gates = run_v14_wave0_gates(model, tag=f"{tag}_pre", verbose=False)
    assert pre_gates["PASS"], f"PRE-GATES FAILED for {tag}: {pre_gates}"

    compiled, restore_comp = enable_cavity_submodule_compile(model, enable_compile, dev, tag, att_only=(task == "mq"))
    comp_refs = [(cav.waveguide.forward_ri, cav.memory.forward_ri, cav.attractor.rollout_ri) for cav, _, _, _ in restore_comp]
    m_run = model
    opt = HybridMuonAdamW(
        model, lr_muon=lr_m, momentum=0.95, lr_adam=lr_a, weight_decay=1e-4,
        post_step_hook=model.project_constraints_,
    )
    opt.init_lr_tracking()
    assert len(opt.muon_scalar_violations()) == 0, f"Muon scalar leak: {opt.muon_scalar_violations()}"

    t0 = time.perf_counter()
    print(
        f"=== [{tag}] p={n_params} phys={pf['physics_frac']*100:.1f}% state={st_bytes/1024:.2f}KiB "
        f"compiled={compiled} PreGates=PASS ===",
        flush=True,
    )

    best_va, best_sd = -1.0, None

    if task == "s5":
        x_tr, y_tr = ds["train"]
        x_va, y_va = ds["val"]
        M = x_tr.shape[0]
        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            perm = torch.randperm(M, device=dev)
            for i in range(0, M, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                lg, _ = m_run(x_tr[idx])
                loss = F.cross_entropy(lg.reshape(-1, ds["n_classes"]), y_tr[idx].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            if ep in (5, 10, 15, 20, 30, 38, epochs):
                restore_eager_cavities(restore_comp)
                model.eval()
                with torch.no_grad():
                    lv, _ = model(x_va)
                    acc_last = float((lv[:, -1].argmax(-1) == y_va[:, -1]).float().mean().item())
                    acc_all = float((lv.argmax(-1) == y_va).float().mean().item())
                print(f"  [{tag}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val_L12={acc_last*100:5.2f}% all={acc_all*100:5.2f}%", flush=True)
                if acc_last > best_va:
                    best_va = acc_last
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ep < epochs:
                    rearm_compiled_cavities(restore_comp, comp_refs)

        restore_eager_cavities(restore_comp)
        train_sec = round(time.perf_counter() - t0, 1)
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        atomic_torch_save(best_sd, ckpt_p)
        model.eval()
        extrap_last, extrap_all = {}, {}
        beta_vals = []
        with torch.no_grad():
            for L_s, (xt, yt) in ds["tests"].items():
                ex = model(xt, return_extras=True)
                lg = ex["logits"]
                extrap_last[str(L_s)] = round(float((lg[:, -1].argmax(-1) == yt[:, -1]).float().mean().item()), 4)
                extrap_all[str(L_s)] = round(float((lg.argmax(-1) == yt).float().mean().item()), 4)
                if str(L_s) == "128":
                    for mt in ex["mem_telem"]:
                        beta_vals.append(mt["beta"].reshape(-1).cpu().numpy())
        bv = np.concatenate(beta_vals) if beta_vals else np.zeros(1)
        post_gates = run_v14_wave0_gates(model, tag=f"{tag}_post", verbose=False)
        res = {
            "name": tag, "task": task, "arm": arm, "seed": seed,
            "params": n_params, "phys_frac": pf, "state_bytes": st_bytes,
            "train_sec": train_sec, "best_val_L12": round(best_va, 4),
            "extrap_final_acc": extrap_last, "extrap_all_acc": extrap_all,
            "beta_gt1_pct": round(float((bv > 1.0).mean() * 100.0), 2),
            "beta_mean": round(float(bv.mean()), 4),
            "pre_gates_pass": pre_gates["PASS"], "post_gates": post_gates,
        }
        print(
            f"[DONE {tag:<34}] p={n_params} ({train_sec:.1f}s) | "
            f"L12={extrap_last['12']*100:5.1f}% L32={extrap_last['32']*100:5.1f}% L64={extrap_last['64']*100:5.1f}% L128={extrap_last['128']*100:5.1f}% "
            f"| beta>1={res['beta_gt1_pct']:.1f}% | PostGates={post_gates['PASS']}",
            flush=True,
        )

    elif task == "ln":
        x_tr, y_tr, _ = ds["train"]
        x_va, y_va, _ = ds["val"]
        M = x_tr.shape[0]
        bs = 256
        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            perm = torch.randperm(M, device=dev)
            for i in range(0, M, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                lg, rp = m_run(x_tr[idx])
                loss = F.cross_entropy(lg[:, -1], y_tr[idx]) + 0.005 * rp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            if ep in (4, 8, 12, 16, 20, 28, 34, epochs):
                restore_eager_cavities(restore_comp)
                model.eval()
                ok = 0
                with torch.no_grad():
                    for j in range(0, x_va.shape[0], 256):
                        lv, _ = model(x_va[j:j + 256])
                        ok += int((lv[:, -1].argmax(-1) == y_va[j:j + 256]).sum().item())
                acc_v = ok / max(1, x_va.shape[0])
                print(f"  [{tag}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val={acc_v*100:5.2f}%", flush=True)
                if acc_v > best_va:
                    best_va = acc_v
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ep < epochs:
                    rearm_compiled_cavities(restore_comp, comp_refs)

        restore_eager_cavities(restore_comp)
        train_sec = round(time.perf_counter() - t0, 1)
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        atomic_torch_save(best_sd, ckpt_p)
        model.eval()
        with torch.no_grad():
            xp, yp, _ = ds["test_prefix_swap"]
            xs, ys, _ = ds["test_suffix_only"]
            ok_p = 0
            bv_list, loc_sh_all = [], [[] for _ in range(model.n_layers)]
            for j in range(0, xp.shape[0], 256):
                ex_p = model(xp[j:j + 256], return_extras=True)
                ok_p += int((ex_p["logits"][:, -1].argmax(-1) == yp[j:j + 256]).sum().item())
                if j == 0:
                    bv_list.extend([mt["beta"].reshape(-1).cpu().numpy() for mt in ex_p["mem_telem"]])
                for li, mt in enumerate(ex_p["mem_telem"]):
                    loc_sh_all[li].append(mt["loc_share"])
            acc_pref = ok_p / max(1, xp.shape[0])
            ok_s = 0
            for j in range(0, xs.shape[0], 256):
                ls, _ = model(xs[j:j + 256])
                ok_s += int((ls[:, -1].argmax(-1) == ys[j:j + 256]).sum().item())
            acc_suff = ok_s / max(1, xs.shape[0])
            bv = np.concatenate(bv_list) if bv_list else np.zeros(1)
            loc_sh = [round(float(np.mean(ls)), 4) for ls in loc_sh_all]
        post_gates = run_v14_wave0_gates(model, tag=f"{tag}_post", verbose=False)
        res = {
            "name": tag, "task": task, "arm": arm, "seed": seed,
            "params": n_params, "phys_frac": pf, "state_bytes": st_bytes,
            "train_sec": train_sec, "best_val_acc": round(best_va, 4),
            "prefix_swap_acc": round(acc_pref, 4), "suffix_only_acc": round(acc_suff, 4),
            "beta_gt1_pct": round(float((bv > 1.0).mean() * 100.0), 2),
            "loc_energy_share": loc_sh,
            "pre_gates_pass": pre_gates["PASS"], "post_gates": post_gates,
        }
        print(
            f"[DONE {tag:<34}] p={n_params} ({train_sec:.1f}s) | "
            f"PrefixSwap={acc_pref*100:5.2f}% SuffixOnly={acc_suff*100:5.2f}% | "
            f"beta>1={res['beta_gt1_pct']:.1f}% | PostGates={post_gates['PASS']}",
            flush=True,
        )

    else:  # MQAR (exact apples-to-apples v13/v10 schema: train_256 + train_512 -> tests 256..8192!)
        tr256, tr512, va512 = ds["train_256"], ds["train_512"], ds["val_512"]

        def _eval_mq_split(sp_d: dict, eval_bs: int = 128):
            restore_eager_cavities(restore_comp)
            model.eval()
            x, qp, qt, ql = sp_d["x"], sp_d["q_pos"], sp_d["q_tgt"], sp_d["q_is_long"]
            n_tot = n_ok = l_tot = l_ok = s_tot = s_ok = 0
            with torch.no_grad():
                for j in range(0, x.shape[0], eval_bs):
                    xb, qpb, qtb, qlb = x[j:j + eval_bs], qp[j:j + eval_bs], qt[j:j + eval_bs], ql[j:j + eval_bs]
                    lg, _ = model(xb)
                    q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
                    hit = (q_lg.argmax(dim=-1) == qtb)
                    n_ok += int(hit.sum().item()); n_tot += hit.numel()
                    if qlb.any():
                        l_ok += int(hit[qlb].sum().item()); l_tot += int(qlb.sum().item())
                    if (~qlb).any():
                        s_ok += int(hit[~qlb].sum().item()); s_tot += int((~qlb).sum().item())
            return {
                "all": round(n_ok / max(1, n_tot), 4),
                "long_gt64": round(l_ok / max(1, l_tot), 4),
                "local_le64": round(s_ok / max(1, s_tot), 4),
            }

        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            for tr_d, bs_t in ((tr256, 256), (tr512, 128)):
                M_t = tr_d["x"].shape[0]
                perm = torch.randperm(M_t, device=dev)
                for i in range(0, M_t, bs_t):
                    idx = perm[i:i + bs_t]
                    xb, qpb, qtb = tr_d["x"][idx], tr_d["q_pos"][idx], tr_d["q_tgt"][idx]
                    opt.zero_grad(set_to_none=True)
                    lg, rp = m_run(xb)
                    q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
                    loss = F.cross_entropy(q_lg.reshape(-1, 64), qtb.reshape(-1)) + 0.005 * rp
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()
            if ep in (3, 6, 9, 12, 16, 20, 24, 28, 32, epochs):
                ev = _eval_mq_split(va512, eval_bs=128)
                print(f"  [{tag}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val512={ev['all']*100:5.2f}% (long={ev['long_gt64']*100:5.2f}%)", flush=True)
                if ev["all"] > best_va:
                    best_va = ev["all"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ep < epochs:
                    rearm_compiled_cavities(restore_comp, comp_refs)

        restore_eager_cavities(restore_comp)

        train_sec = round(time.perf_counter() - t0, 1)
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        atomic_torch_save(best_sd, ckpt_p)
        model.eval()
        mq_res = {}
        for T_s, sp_t in ds["tests"].items():
            eb = 64 if int(T_s) <= 1024 else (32 if int(T_s) <= 2048 else (16 if int(T_s) <= 4096 else 8))
            mq_res[str(T_s)] = _eval_mq_split(sp_t, eval_bs=eb)
        # Collect beta & loc_share telemetry on val_512
        with torch.no_grad():
            ex_v = model(va512["x"][:16], return_extras=True)
            bv = np.concatenate([mt["beta"].reshape(-1).cpu().numpy() for mt in ex_v["mem_telem"]])
            loc_sh = [round(mt["loc_share"], 4) for mt in ex_v["mem_telem"]]
        post_gates = run_v14_wave0_gates(model, tag=f"{tag}_post", verbose=False)
        res = {
            "name": tag, "task": task, "arm": arm, "seed": seed,
            "params": n_params, "phys_frac": pf, "state_bytes": st_bytes,
            "train_sec": train_sec, "best_val_512": round(best_va, 4),
            "mqar_matched_bytes": mq_res,
            "beta_gt1_pct": round(float((bv > 1.0).mean() * 100.0), 2),
            "loc_energy_share": loc_sh,
            "pre_gates_pass": pre_gates["PASS"], "post_gates": post_gates,
        }
        print(
            f"[DONE {tag:<34}] p={n_params} ({train_sec:.1f}s) | "
            f"T512={mq_res['512']['all']*100:5.1f}% T2K={mq_res['2048']['all']*100:5.1f}% "
            f"T8K={mq_res['8192']['all']*100:5.1f}% (Long8K={mq_res['8192']['long_gt64']*100:5.1f}%) | "
            f"PostGates={post_gates['PASS']}",
            flush=True,
        )

    atomic_json_save(res, done_p)
    return res


# ============================================================
# 5. Wave 2 Evaluation & Telemetry (14B WikiText-2 Raw UTF-8 Bytes)
# ============================================================

@torch.no_grad()
def eval_14b_bpb(
    model: nn.Module,
    stream: torch.Tensor,
    T: int,
    dev: torch.device,
    bs: int = 16,
    kv_window: int | None = None,
    max_seqs: int | None = None,
    quant_mode: str | None = None,  # None | 'w8a8' | 'q4_0'
    tau_spike: float = 0.0,
) -> dict:
    model.eval()
    is_su2 = isinstance(model, SU2SequenceModelV14)
    x_all, y_all = _make_eval_chunks(stream, T, max_seqs=max_seqs)
    N_seq = x_all.shape[0]
    if quant_mode == "w8a8" and not is_su2:
        m_eval = make_w8a8_gpt(model).to(dev)
    elif quant_mode == "q4_0" and not is_su2:
        m_eval = make_q4_0_gpt(model).to(dev)
    else:
        m_eval = model

    pos_nll_sum = torch.zeros(T, device=dev, dtype=torch.float64)
    tot_nll = 0.0
    tot_tok = 0
    skip_cnt = 0
    tot_gate = 0

    for i in range(0, N_seq, bs):
        xb = x_all[i:i + bs].to(dev, dtype=torch.long)
        yb = y_all[i:i + bs].to(dev, dtype=torch.long)
        if is_su2:
            if quant_mode in ("w8a8", "q4_0"):
                lg = forward_su2_v14_quant(model, xb, mode=quant_mode)
            elif tau_spike > 0.0:
                ex = model(xb, tau_spike=tau_spike, return_extras=True)
                lg = ex["logits"]
                for mt in ex["mem_telem"]:
                    skip_cnt += int((mt["beta_erase"] == 0.0).sum().item())
                    tot_gate += mt["beta_erase"].numel()
            else:
                lg, _ = model(xb)
        else:
            use_amp = (dev.type == "cuda") and (quant_mode is None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg = m_eval(xb, kv_window=kv_window)
            lg = lg.float()

        nll = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1), reduction="none").view(xb.shape[0], T)
        pos_nll_sum += nll.double().sum(dim=0)
        tot_nll += float(nll.double().sum().item())
        tot_tok += int(nll.numel())

    pos_bpb = (pos_nll_sum / float(N_seq) / LN2).cpu().numpy()
    res = {"T": T, "n_seqs": N_seq, "bpb": round(float(tot_nll / max(1, tot_tok) / LN2), 4)}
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
def eval_14b_suite(model: nn.Module, test_stream: torch.Tensor, dev: torch.device) -> dict:
    """Evaluate T in {256, 1024, 2048} Full KV, matched 176 KB (W_kv=117), and matched 312 KB (W_kv=208) + W8A8 & Q4_0!"""
    is_su2 = isinstance(model, SU2SequenceModelV14)
    full = {}
    m176 = {}
    m312 = {}
    for T_e, eb in ((256, 64), (1024, 16), (2048, 8)):
        r_f = eval_14b_bpb(model, test_stream, T=T_e, dev=dev, bs=eb)
        full[str(T_e)] = r_f
        if is_su2:
            m176[str(T_e)] = r_f
            m312[str(T_e)] = r_f
        else:
            m176[str(T_e)] = eval_14b_bpb(model, test_stream, T=T_e, dev=dev, bs=eb, kv_window=117)
            m312[str(T_e)] = eval_14b_bpb(model, test_stream, T=T_e, dev=dev, bs=eb, kv_window=208)

    # W8A8 AND Q4_0 (group-32) quantization at T=256 and T=2048 (full test set at 256, 128 seqs = 262K B at 2048!)
    b256_base = eval_14b_bpb(model, test_stream, T=256, dev=dev, bs=64, max_seqs=256)["bpb"]
    b2k_base = eval_14b_bpb(model, test_stream, T=2048, dev=dev, bs=8, max_seqs=128)["bpb"]
    w8_256 = eval_14b_bpb(model, test_stream, T=256, dev=dev, bs=64, max_seqs=256, quant_mode="w8a8")["bpb"]
    w8_2k = eval_14b_bpb(model, test_stream, T=2048, dev=dev, bs=8, max_seqs=128, quant_mode="w8a8")["bpb"]
    q4_256 = eval_14b_bpb(model, test_stream, T=256, dev=dev, bs=64, max_seqs=256, quant_mode="q4_0")["bpb"]
    q4_2k = eval_14b_bpb(model, test_stream, T=2048, dev=dev, bs=8, max_seqs=128, quant_mode="q4_0")["bpb"]

    return {
        "test_full": full,
        "test_matched_176kb": m176,
        "test_matched_312kb": m312,
        "quant": {
            "base_256": b256_base, "base_2048": b2k_base,
            "w8a8_256": w8_256, "w8a8_delta_256": round(w8_256 - b256_base, 4),
            "w8a8_2048": w8_2k, "w8a8_delta_2048": round(w8_2k - b2k_base, 4),
            "q4_0_256": q4_256, "q4_0_delta_256": round(q4_256 - b256_base, 4),
            "q4_0_2048": q4_2k, "q4_0_delta_2048": round(q4_2k - b2k_base, 4),
        },
    }


@torch.no_grad()
def compute_14b_telemetry(model: nn.Module, test_stream: torch.Tensor, dev: torch.device) -> dict:
    """
    Full Protocol v14-LM English Telemetry (T=2048):
      - S_act outlier ratio (exact 2.00x S^3 spinor vs GPT resid)
      - Learned beta_t in [0, 2] histogram (10 bins across [0, 2], quantiles, % > 1.0 reflection regime!)
      - W_loc vs M_slow energy share per layer & mean
      - Slow-memory torque-skip / Born event sparsity sweep on T=2048 English
      - lambda_L attractor contraction + geodesic kick recovery % + R_+ surprise AUROC & Pearson r!
    """
    model.eval()
    is_su2 = isinstance(model, SU2SequenceModelV14)
    x_all, y_all = _make_eval_chunks(test_stream, 2048, max_seqs=32)

    if not is_su2:
        s_acts = []
        for i in range(0, x_all.shape[0], 8):
            xb = x_all[i:i + 8].to(dev, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                _, sa = model(xb, kv_window=None, return_s_act=True)
            s_acts.append(sa)
        return {"S_act_resid_max": round(float(max(s_acts)), 3), "S_act_resid_mean": round(float(np.mean(s_acts)), 3)}

    s_act_cav_list, s_act_out_list = [], []
    rp_all, nll_all, beta_all = [], [], []
    loc_shares = [[] for _ in range(model.n_layers)]
    for i in range(0, x_all.shape[0], 4):
        xb = x_all[i:i + 4].to(dev, dtype=torch.long)
        yb = y_all[i:i + 4].to(dev, dtype=torch.long)
        ex = model(xb, return_extras=True)
        pf, po = ex["psi_final"], ex["psi_out"]
        pf_r = torch.cat([pf.real, pf.imag], dim=-1)
        po_r = torch.cat([po.real, po.imag], dim=-1)
        s_act_cav_list.append(float(pf_r.abs().max().item() / torch.sqrt((pf_r ** 2).mean()).clamp_min(1e-12).item()))
        s_act_out_list.append(float(po_r.abs().max().item() / torch.sqrt((po_r ** 2).mean()).clamp_min(1e-12).item()))
        nll = F.cross_entropy(ex["logits"].reshape(-1, 256), yb.reshape(-1), reduction="none")
        rp_all.append(ex["r_plus_tok"].reshape(-1).cpu().numpy())
        nll_all.append(nll.cpu().numpy())
        for li, mt in enumerate(ex["mem_telem"]):
            loc_shares[li].append(mt["loc_share"])
            if i == 0:
                beta_all.append(mt["beta"].reshape(-1).cpu().numpy())

    rp_vec = np.concatenate(rp_all)
    nll_vec = np.concatenate(nll_all)
    bv = np.concatenate(beta_all)
    thr20 = np.quantile(nll_vec, 0.80)
    auroc = _roc_auc_binary(rp_vec, (nll_vec >= thr20).astype(np.int64))
    r_pear = float(np.corrcoef(rp_vec, nll_vec)[0, 1]) if (rp_vec.std() > 1e-12 and nll_vec.std() > 1e-12) else 0.0

    # Learned beta_t in [0, 2] histogram (10 uniform bins on [0.0, 2.0])
    hist_cnts, hist_edges = np.histogram(bv, bins=10, range=(0.0, 2.0))
    hist_frac = [round(float(c) / max(1, len(bv)), 4) for c in hist_cnts]

    # Geodesic kick recovery & lambda_L on final cavity's S3CayleyAttractorV14
    xb_k = x_all[:2, :512].to(dev, dtype=torch.long)
    rt = model.emb.weight.dtype
    psi = model.get_unit_embeddings(rt)[xb_k]
    if model.E_lift_re is not None:
        psi = norm_spinor_safe(covariant_channel_mix_v14(psi, model.E_lift_re, model.E_lift_im), eps=1e-6)
    for cav in model.cavities[:-1]:
        psi = cav(psi)["psi"]
    last_cav = model.cavities[-1]
    _, p0_h = last_cav.waveguide(psi)
    Phi = last_cav.memory(p0_h[:, :, :last_cav.C_pub])
    att = last_cav.attractor
    base_fin = att.rollout(p0_h, p0_h, Phi, K=last_cav.K)["psi"]

    delta_0 = 0.25
    rnd = torch.complex(torch.randn_like(base_fin.real), torch.randn_like(base_fin.imag))
    dot_r = (base_fin.real * rnd.real + base_fin.imag * rnd.imag).sum(dim=-1, keepdim=True)
    v_hat = norm_spinor_safe(rnd - dot_r * base_fin, eps=1e-8)
    psi_kicked = math.cos(delta_0) * base_fin + math.sin(delta_0) * v_hat

    K_kick = 6
    ref_after = att.rollout(base_fin, p0_h, Phi, K=K_kick)["psi"]
    kick_after = att.rollout(psi_kicked, p0_h, Phi, K=K_kick)["psi"]
    ang0 = torch.acos((bloch_vector(base_fin) * bloch_vector(psi_kicked)).sum(dim=-1).clamp(-1.0, 1.0)).clamp_min(1e-6)
    angK = torch.acos((bloch_vector(ref_after) * bloch_vector(kick_after)).sum(dim=-1).clamp(-1.0, 1.0)).clamp_min(1e-7)
    lam_L = float((torch.log(angK / ang0) / float(K_kick)).mean().item())
    recov_pct = float((angK < 0.5 * ang0).float().mean().item() * 100.0)

    # Slow-memory torque-skip / Born event sparsity sweep on T=2048 English (64 seqs)
    sparsity_rows = []
    base_bpb = None
    for tau in (0.0, 1e-4, 1e-3, 1e-2, 5e-2, 0.1):
        r_t = eval_14b_bpb(model, test_stream, T=2048, dev=dev, bs=8, max_seqs=64, tau_spike=tau)
        if base_bpb is None:
            base_bpb = r_t["bpb"]
        sparsity_rows.append({
            "tau_spike": tau,
            "pct_tokens_skipped": r_t.get("pct_tokens_skipped", 0.0),
            "bpb_2048": r_t["bpb"],
            "delta_bpb": round(r_t["bpb"] - base_bpb, 4),
        })

    layer_loc = [round(float(np.mean(ls)), 4) for ls in loc_shares]
    return {
        "S_act_cavity_spinor": round(float(max(s_act_cav_list)), 3),
        "S_act_psi_out": round(float(max(s_act_out_list)), 3),
        "lambda_L": round(lam_L, 4),
        "kick_recovery_pct": round(recov_pct, 2),
        "r_plus_surprise_auroc": round(auroc, 4),
        "r_plus_nll_pearson_r": round(r_pear, 4),
        "beta_hist_edges": [round(float(e), 2) for e in hist_edges],
        "beta_hist_frac": hist_frac,
        "beta_mean": round(float(bv.mean()), 4),
        "beta_std": round(float(bv.std()), 4),
        "beta_gt1_pct": round(float((bv > 1.0).mean() * 100.0), 2),
        "beta_q50_q90_q99": [round(float(q), 4) for q in np.quantile(bv, [0.5, 0.9, 0.99])],
        "w_loc_energy_share_per_layer": layer_loc,
        "w_loc_energy_share_mean": round(float(np.mean(layer_loc)), 4),
        "m_slow_energy_share_mean": round(1.0 - float(np.mean(layer_loc)), 4),
        "born_sparsity_2048": sparsity_rows,
    }


# ============================================================
# 6. Wave 2 Worker (`14B`: 3 Epochs = 33.18M Bytes + Exact 1-Ep Eval!)
# ============================================================

def worker_14b(
    grp: str,
    seed: int = 42,
    epochs: int = 3,
    bs: int = 32,
    enable_compile: bool = True,
    force: bool = False,
) -> dict:
    tag = f"{grp}__s{seed}"
    done_p = RES_DIR / f"{tag}.done.json"
    ckpt_ep1 = CKPT_DIR / f"{tag}_ep1.pt"
    ckpt_best = CKPT_DIR / f"{tag}_best.pt"
    if done_p.exists() and ckpt_best.exists() and not force:
        print(f"  [SKIP DONE] {tag}", flush=True)
        return json.loads(done_p.read_text())

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    wt2 = ensure_wikitext2_bytes()
    tr_stream, va_stream, te_stream = wt2["train"], wt2["val"], wt2["test"]
    T = 256
    # Locked identical byte budget per epoch = 11,059,200 bytes (= 1,350 steps @ bs=32, IDENTICAL to v13!)
    steps_per_ep = 11_059_200 // (bs * T)
    total_steps = steps_per_ep * epochs
    total_bytes = total_steps * bs * T

    model = build_14b_model(grp, dev, use_bf16=True)
    is_su2 = isinstance(model, SU2SequenceModelV14)
    n_params = count_params(model)
    pf = model.physics_param_fraction() if is_su2 else {"total": n_params, "physics": 0, "io": n_params, "physics_frac": 0.0}
    st_bytes = model.persistent_state_bytes() if is_su2 else (2048 * 4 * 2 * 96 * 2)

    pre_pass = True
    if is_su2:
        pre_g = run_v14_wave0_gates(model, tag=f"{tag}_pre", verbose=False)
        pre_pass = pre_g["PASS"]
        assert pre_pass, f"PRE-GATES FAILED for {tag}: {pre_g}"

    # Compile SU2 cavity submodules individually for training ONLY (4.7x-8.5x faster, 0 eval recompile!)
    compiled, restore_comp = enable_cavity_submodule_compile(model, enable_compile and is_su2, dev, tag)
    comp_refs = [(cav.waveguide.forward_ri, cav.memory.forward_ri, cav.attractor.rollout_ri) for cav, _, _, _ in restore_comp]
    m_run = model
    opt = HybridMuonAdamW(
        model, lr_muon=0.015, momentum=0.95, lr_adam=4e-3, weight_decay=1e-4,
        post_step_hook=(model.project_constraints_ if is_su2 else None),
    )
    opt.init_lr_tracking()
    if is_su2:
        assert len(opt.muon_scalar_violations()) == 0, f"Muon scalar leak: {opt.muon_scalar_violations()}"

    # Deterministic stream shuffler per epoch (seed-controlled, identical across SU2 and GPT!)
    rng = np.random.default_rng(seed * 1009 + 14)
    max_start = len(tr_stream) - T - 1

    print(
        f"=== [WAVE2 14B {tag}] p={n_params} phys={pf['physics_frac']*100:.2f}% st={st_bytes/1024:.1f}KiB "
        f"steps={total_steps} ({epochs}ep x {steps_per_ep}, {total_bytes/1e6:.2f}M B) compiled={compiled} PreGates={pre_pass} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    ep1_eval = None
    best_va = 1e9
    best_sd = None
    ep_times = []
    t_ep_start = t0
    gpu_utils = []
    warmup_steps = min(150, total_steps // 10)
    log_every = max(1, steps_per_ep // 4)

    for step in range(1, total_steps + 1):
        model.train()
        if step <= warmup_steps:
            scale = float(step) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.set_lr_scale(scale)

        starts = rng.integers(0, max_start, size=bs)
        idx = torch.from_numpy(starts[:, None] + np.arange(T + 1)[None, :])
        chunk = tr_stream[idx].to(dev, dtype=torch.long)
        xb, yb = chunk[:, :-1], chunk[:, 1:]

        opt.zero_grad(set_to_none=True)
        if is_su2:
            lg, _ = m_run(xb)
            loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = m_run(xb)
                loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 and compiled:
            # Exclude one-time Inductor compile warmup from pure per-epoch wall-clock measurement!
            t_ep_start = time.perf_counter()

        if step % log_every == 0 or step == steps_per_ep or step == total_steps:
            restore_eager_cavities(restore_comp)
            va_r = eval_14b_bpb(model, va_stream, T=256, dev=dev, bs=64, max_seqs=256)
            tr_bpb = float(loss.item()) / LN2
            tel_g = query_gpu_telemetry()
            if isinstance(tel_g, dict) and tel_g.get("util_pct") is not None:
                gpu_utils.append(float(tel_g["util_pct"]))
            print(
                f"  [{tag}] step={step:4d}/{total_steps} ({time.perf_counter()-t0:6.1f}s) | "
                f"tr_bpb={tr_bpb:.4f} | val256_bpb={va_r['bpb']:.4f}",
                flush=True,
            )
            if va_r["bpb"] < best_va:
                best_va = va_r["bpb"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step < total_steps and (step % steps_per_ep != 0 or step // steps_per_ep != 1):
                rearm_compiled_cavities(restore_comp, comp_refs)

        if step % steps_per_ep == 0:
            ep_idx = step // steps_per_ep
            ep_dt = time.perf_counter() - t_ep_start
            ep_times.append(round(ep_dt, 1))
            if ep_idx == 1:
                restore_eager_cavities(restore_comp)
                sd_ep1 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_torch_save(sd_ep1, ckpt_ep1)
                ep1_eval = eval_14b_suite(model, te_stream, dev)
                print(
                    f"  [EP1 SNAPSHOT {tag}] ({ep_dt:.1f}s) | "
                    f"T256={ep1_eval['test_full']['256']['bpb']:.4f} "
                    f"T1K={ep1_eval['test_full']['1024']['bpb']:.4f} "
                    f"T2K={ep1_eval['test_full']['2048']['bpb']:.4f} "
                    f"(176KB={ep1_eval['test_matched_176kb']['2048']['bpb']:.4f})",
                    flush=True,
                )
                if step < total_steps:
                    rearm_compiled_cavities(restore_comp, comp_refs)
            t_ep_start = time.perf_counter()

    restore_eager_cavities(restore_comp)

    train_sec = round(sum(ep_times), 1)
    sec_per_ep = round(float(np.mean(ep_times)), 1)
    kb_per_sec = round((11_059_200.0 / 1024.0) / max(1e-3, sec_per_ep), 1)

    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    atomic_torch_save(best_sd, ckpt_best)

    ep3_eval = eval_14b_suite(model, te_stream, dev)
    telem = compute_14b_telemetry(model, te_stream, dev)
    post_gates = None
    if is_su2 and seed == 42:
        post_gates = run_v14_wave0_gates(model, tag=f"{tag}_post", verbose=False)

    res = {
        "name": tag, "group": grp, "seed": seed,
        "params": n_params, "phys_frac": pf, "state_bytes": st_bytes,
        "epochs": epochs, "steps_per_ep": steps_per_ep, "total_bytes_trained": total_bytes,
        "compiled": compiled, "train_sec": train_sec,
        "sec_per_ep": sec_per_ep, "ep_times_sec": ep_times,
        "kB_per_sec": kb_per_sec,
        "mean_gpu_util_pct": round(float(np.mean(gpu_utils)), 1) if gpu_utils else None,
        "best_val_256_bpb": round(best_va, 4),
        "ep1_eval": ep1_eval,
        "ep3_eval": ep3_eval,
        "telemetry": telem,
        "pre_gates_pass": pre_pass,
        "post_gates": post_gates,
    }
    atomic_json_save(res, done_p)
    q = ep3_eval["quant"]
    print(
        f"[DONE 14B {tag:<28}] p={n_params} ({sec_per_ep:.1f}s/ep, {kb_per_sec:.1f} kB/s) | "
        f"EP3 T256={ep3_eval['test_full']['256']['bpb']:.4f} T1K={ep3_eval['test_full']['1024']['bpb']:.4f} "
        f"T2K={ep3_eval['test_full']['2048']['bpb']:.4f} (176KB={ep3_eval['test_matched_176kb']['2048']['bpb']:.4f}) | "
        f"W8A8 Δ2K={q['w8a8_delta_2048']:+.4f} Q4_0 Δ2K={q['q4_0_delta_2048']:+.4f}",
        flush=True,
    )
    return res


# ============================================================
# 7. Finalizer & Museum-Grade Fig 18 (`fig18_v14_gross_neveu_and_english.png`)
# ============================================================

def _ms(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4)}


def render_fig18(full: dict) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(17.5, 11.2), dpi=165)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.26)
    fig.suptitle(
        "Fig 18 · Protocol v14-LM — Gross-Neveu + 3-Tap SL(2,C) + Reflection-Overwrite (14A) & 3-Ep WikiText-2 (14B)",
        fontsize=13.5, fontweight="bold", y=0.975,
    )

    w1 = full.get("wave1_14a", {})
    w2 = full.get("wave2_14b", {})
    w2b = full.get("wave2b_mp2s_wsd", {})
    anc = full.get("anchors", {})

    # ------------------------------------------------------------------
    # Panel A: 14A Diagnostic Proof (Luma/Neri Prefix-Swap & MQAR 512 / 8K vs v10 & v13!)
    # ------------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    ln_g = w1.get("luma_neri", {})
    mq_g = w1.get("mqar", {})
    a_bars = []
    if "B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42" in w2b:
        r_m = w2b["B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42"]["mqar_matched_bytes"]
        a_bars.append(("v14 MP2S\n+WSD", 0.0, r_m["512"]["all"] * 100.0, r_m["8192"]["all"] * 100.0))
    if "V14A_Full" in ln_g:
        a_bars.append(("v14 Full\n(3-seed)", ln_g["V14A_Full"]["prefix_swap_acc"]["mean"] * 100.0,
                        mq_g.get("V14A_Full", {}).get("T512", {}).get("mean", 0.0) * 100.0,
                        mq_g.get("V14A_Full", {}).get("T8K", {}).get("mean", 0.0) * 100.0))
    if "V14A_NoLocalKerr" in ln_g or "V14A_NoLocalKerr" in mq_g:
        a_bars.append(("v14 NoLoc\n(12KB)", ln_g.get("V14A_NoLocalKerr", {}).get("prefix_swap_acc", {}).get("mean", 0.0) * 100.0,
                        mq_g.get("V14A_NoLocalKerr", {}).get("T512", {}).get("mean", 0.0) * 100.0,
                        mq_g.get("V14A_NoLocalKerr", {}).get("T8K", {}).get("mean", 0.0) * 100.0))
    if "V14A_NoGN" in mq_g:
        a_bars.append(("v14 NoGN", 0.0, mq_g["V14A_NoGN"]["T512"]["mean"] * 100.0, mq_g["V14A_NoGN"]["T8K"]["mean"] * 100.0))
    if "V14A_Beta01_Only" in mq_g:
        a_bars.append(("v14 β≤1", 0.0, mq_g["V14A_Beta01_Only"]["T512"]["mean"] * 100.0, mq_g["V14A_Beta01_Only"]["T8K"]["mean"] * 100.0))
    # Prior anchors
    a_bars.extend([
        ("v13 Pure\n(Prior)", 50.85, 1.39, 2.25),
        ("v13 Boltz\n(Prior)", 78.65, 9.69, 9.08),
        ("v10 RealΔ\n(Prior)", 60.00, 87.08, 37.16),
        ("v10 RoPE\n(Prior)", 45.70, 40.60, 41.31),
    ])
    xa = np.arange(len(a_bars))
    w_b = 0.26
    y_ln = [r[1] for r in a_bars]
    y_m5 = [r[2] for r in a_bars]
    y_m8 = [r[3] for r in a_bars]
    b1 = axA.bar(xa - w_b, y_ln, width=w_b, color="#80ed99", alpha=0.92, label="Luma/Neri Prefix-Swap (%)")
    b2 = axA.bar(xa,       y_m5, width=w_b, color="#4cc9f0", alpha=0.90, label="MQAR T=512 All (%)")
    b3 = axA.bar(xa + w_b, y_m8, width=w_b, color="#c77dff", alpha=0.90, label="MQAR T=8,192 ZS (%)")
    for bi, bars in enumerate((b1, b2, b3)):
        dx = (-0.02 if bi == 1 else (0.02 if bi == 2 else 0.0))
        for b in bars:
            h = b.get_height()
            if h >= 0.5:
                lbl_s = f"{h:.1f}" if (h > 99.0 and h < 99.95) else f"{h:.0f}"
                axA.text(b.get_x() + b.get_width() / 2 + dx, h + 1.2, lbl_s, ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    axA.axvline(len(a_bars) - 4.5, color="#ffd166", ls="--", lw=1.1, alpha=0.7)
    axA.set_xticks(xa); axA.set_xticklabels([r[0] for r in a_bars], fontsize=7.5)
    axA.set_ylim(0, 112); axA.set_ylabel("Exact Accuracy (%)")
    axA.set_title("A. 14A Pure SU(2) (≤20.25 KiB) vs Prior v10/v13 Champions", fontweight="bold", fontsize=10.5)
    axA.grid(axis="y", alpha=0.2); axA.legend(fontsize=7.6, loc="upper right", framealpha=0.86)

    # ------------------------------------------------------------------
    # Panel B: 14B WikiText-2 Position-Binned bpb (3-Ep & 1-Ep + v13 Continuity!)
    # ------------------------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    grps = w2.get("groups", {})
    bins_k = ["0_255", "256_1023", "1024_2047"]
    bins_lbl = ["[0..255]\n(In-Dist)", "[256..1023]\n(4× Extrap)", "[1024..2047]\n(8× Extrap)"]
    xb = np.arange(3)
    specs_b = [
        ("V14B_SU2_Full",           "ep3_full",        "v14 SU(2) Full 3-ep (464K, 176 KB)",   "#80ed99", "-o",  2.6),
        ("V14B_SU2_Full",           "ep1_full",        "v14 SU(2) Full 1-ep (v13 budget)",     "#80ed99", "--o", 1.8),
        ("V14B_SU2_NoGN",           "ep3_full",        "v14 SU(2) NoGN 3-ep",                  "#f4a261", "-.^", 1.8),
        ("V14B_SU2_NoLocalKerr",    "ep3_full",        "v14 SU(2) NoLocalKerr 3-ep",           "#e76f51", ":^",  1.8),
        ("V14B_SU2_NoPrecess_Fair", "ep3_full",        "v14 SU(2) NoPrecess Fair 3-ep",        "#ffd166", "--s", 1.9),
        ("V14B_GPT_ALiBi_Loop6",    "ep3_full",        "GPT ALiBi Loop6 3-ep (Full 3 MB KV)",  "#4cc9f0", "-D",  2.2),
        ("V14B_GPT_ALiBi_Loop6",    "ep3_matched_176", "GPT ALiBi Loop6 3-ep (176 KB W=117)",  "#4cc9f0", ":D",  1.8),
    ]
    for gname, fkey, lbl, col, fmt, lw in specs_b:
        if gname in grps and fkey in grps[gname]:
            b2k = grps[gname][fkey].get("2048_bins", {})
            if all(bk in b2k for bk in bins_k):
                ys = [b2k[bk]["mean"] for bk in bins_k]
                es = [b2k[bk]["std"] for bk in bins_k]
                axB.errorbar(xb, ys, yerr=es, fmt=fmt, color=col, lw=lw, capsize=3, ms=5.0, label=lbl)
    # Add Wave-2b MP-2S + WSD bonus curves
    if "V14B_SU2_Full_ComplexMP2S_WSD__s42" in w2b:
        b2k = w2b["V14B_SU2_Full_ComplexMP2S_WSD__s42"]["ep3_eval"]["test_full"]["2048"]["bins"]
        axB.plot(xb, [b2k[bk] for bk in bins_k], "-*", color="#06d6a0", lw=2.4, ms=7.0, label="v14 SU(2) ComplexMP2S+WSD (176 KB)")
    if "V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42" in w2b:
        b2k = w2b["V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42"]["ep3_eval"]["test_matched_176kb"]["2048"]["bins"]
        axB.plot(xb, [b2k[bk] for bk in bins_k], "--d", color="#00b4d8", lw=1.8, ms=5.0, label="GPT ALiBi MP2S+WSD (176 KB)")
    # Add v13 SU(2) Pure 1-ep anchor line
    axB.plot(xb, [2.6874, 2.6722, 2.7204], ":x", color="#aaaaaa", lw=1.6, ms=5.5, label="v13 SU(2) Pure 1-ep (Prior)")
    axB.set_xticks(xb); axB.set_xticklabels(bins_lbl, fontsize=8.8)
    axB.set_ylabel("Bits per Byte (bpb ↓ better)")
    axB.set_title("B. 14B WikiText-2 Raw-Byte LM: Zero-Shot Extrapolation (T=256 → 2048)", fontweight="bold", fontsize=10.5)
    axB.grid(alpha=0.2); axB.legend(fontsize=6.7, loc="upper right", framealpha=0.88, ncol=1)

    # ------------------------------------------------------------------
    # Panel C: True Quantization (W8A8 & Q4_0 Group-32) + S_act Outliers & Speedup!
    # ------------------------------------------------------------------
    gs_c = gs[1, 0].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.34)
    axC1 = fig.add_subplot(gs_c[0, 0])
    c_rows = []
    for k, l in [
        ("V14B_SU2_Full", "SU2\nMuon"),
        ("V14B_SU2_NoGN", "SU2\nNoGN"),
        ("V14B_GPT_ALiBi_Loop6", "GPT\nMuon"),
    ]:
        if k in grps:
            c_rows.append((l, grps[k]["quant"]["w8a8_delta_2048"]["mean"] * 1000.0, grps[k]["quant"]["q4_0_delta_2048"]["mean"] * 1000.0,
                           grps[k]["S_act"]["mean"], grps[k]["sec_per_ep"]["mean"], "SU2" in k))
    if "V14B_SU2_Full_ComplexMP2S_WSD__s42" in w2b:
        r = w2b["V14B_SU2_Full_ComplexMP2S_WSD__s42"]
        c_rows.append(("SU2\nMP2S", r["ep3_eval"]["quant"]["w8a8_delta_2048"] * 1000.0, r["ep3_eval"]["quant"]["q4_0_delta_2048"] * 1000.0,
                       r["telemetry"]["S_act_cavity_spinor"], r["sec_per_ep"], True))
    if "V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42" in w2b:
        r = w2b["V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42"]
        c_rows.append(("GPT\nMP2S", r["ep3_eval"]["quant"]["w8a8_delta_2048"] * 1000.0, r["ep3_eval"]["quant"]["q4_0_delta_2048"] * 1000.0,
                       r["telemetry"]["S_act_resid_max"], r["sec_per_ep"], False))
    if c_rows:
        xc = np.arange(len(c_rows))
        dw8 = [r[1] for r in c_rows]
        dq4 = [r[2] for r in c_rows]
        axC1.bar(xc - 0.18, dw8, width=0.34, color="#80ed99", alpha=0.90, label="W8A8 Δ2K (mbpb)")
        axC1.bar(xc + 0.18, dq4, width=0.34, color="#ff595e", alpha=0.88, label="Q4_0 (g32) Δ2K (mbpb)")
        for xi, v8, v4 in zip(xc, dw8, dq4):
            axC1.text(xi - 0.18, max(0.0, v8) + 10.0, f"{v8:+.1f}", ha="center", va="bottom", fontsize=6.4, color="#80ed99", fontweight="bold")
            axC1.text(xi + 0.18, max(0.0, v4) + 10.0, f"{v4:+.0f}", ha="center", va="bottom", fontsize=6.6, color="#ff595e", fontweight="bold")
        axC1.set_xticks(xc); axC1.set_xticklabels([r[0] for r in c_rows], fontsize=7.4)
        axC1.set_ylim(0, max(dq4) * 1.18)
        axC1.set_ylabel("Δbpb @ T=2048 (millibits/B ↓)")
        axC1.set_title("C1. W8A8 & Q4_0 Quant Δbpb", fontweight="bold", fontsize=9.8)
        axC1.grid(axis="y", alpha=0.2); axC1.legend(fontsize=7.0, loc="upper left", framealpha=0.86)

    axC2 = fig.add_subplot(gs_c[0, 1])
    if c_rows:
        sa_v = [r[3] for r in c_rows]
        sec_v = [r[4] for r in c_rows]
        cols_c2 = ["#80ed99" if r[5] else "#ffd166" for r in c_rows]
        axC2.bar(xc, sa_v, width=0.55, color=cols_c2, alpha=0.88)
        for xi, sv, tv in zip(xc, sa_v, sec_v):
            axC2.text(xi, sv + 0.35, f"{sv:.1f}×", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
            axC2.text(xi, 0.35, f"{tv:.0f}s", ha="center", va="bottom", fontsize=6.2, color="#0b0f14", fontweight="bold")
        axC2.set_xticks(xc); axC2.set_xticklabels([r[0] for r in c_rows], fontsize=7.4)
        axC2.set_ylim(0, max(sa_v) * 1.25)
        axC2.set_ylabel("S_act Outlier Ratio (↓)")
        axC2.set_title("C2. S_act & s/ep (v13: 642s)", fontweight="bold", fontsize=9.8)
        axC2.grid(axis="y", alpha=0.2)

    # ------------------------------------------------------------------
    # Panel D: Physics Telemetry (D1: Learned beta_t in [0, 2] Histogram + D2: Born Torque-Skip Curve!)
    # ------------------------------------------------------------------
    gs_d = gs[1, 1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.34)
    axD1 = fig.add_subplot(gs_d[0, 0])
    s42 = grps.get("V14B_SU2_Full", {}).get("seeds", {}).get("42", {})
    tel42 = s42.get("telemetry", {})
    if tel42.get("beta_hist_frac"):
        edges = tel42["beta_hist_edges"]
        centers = [0.5 * (edges[i] + edges[i + 1]) for i in range(len(edges) - 1)]
        fracs = [f * 100.0 for f in tel42["beta_hist_frac"]]
        cols_h = ["#4cc9f0" if c < 1.0 else "#c77dff" for c in centers]
        axD1.bar(centers, fracs, width=0.17, color=cols_h, alpha=0.90)
        axD1.axvline(1.0, color="#ffd166", ls="--", lw=1.2, label=f"β>1 Reflect: {tel42.get('beta_gt1_pct', 0):.1f}%")
        axD1.set_xlabel("Learned β_t ∈ [0, 2] (Test 16)")
        axD1.set_ylabel("% of Tokens")
        axD1.set_title("D1. Learned β_t Histogram (14B)", fontweight="bold", fontsize=9.8)
        axD1.grid(axis="y", alpha=0.2); axD1.legend(fontsize=7.2, loc="upper right", framealpha=0.86)

    axD2 = fig.add_subplot(gs_d[0, 1])
    sp_rows = tel42.get("born_sparsity_2048", [])
    if sp_rows:
        px = [r["pct_tokens_skipped"] for r in sp_rows]
        py = [r["delta_bpb"] * 1000.0 for r in sp_rows]
        axD2.axhline(0.0, color="#888888", ls="--", lw=0.9)
        axD2.plot(px, py, "-o", color="#80ed99", lw=2.2, ms=5.0, label=f"W_loc share={tel42.get('w_loc_energy_share_mean', 0)*100:.0f}%")
        offsets_d2 = {0.0: (-4, 10), 0.01: (10, 10), 0.05: (0, 12), 0.1: (-8, 8)}
        for x0, y0, r in zip(px, py, sp_rows):
            if r["tau_spike"] in offsets_d2:
                ox, oy = offsets_d2[r["tau_spike"]]
                axD2.annotate(f"τ={r['tau_spike']:g}\n({y0:+.1f}mb)", (x0, y0), textcoords="offset points",
                              xytext=(ox, oy), ha="center", fontsize=6.2)
        axD2.set_xlabel("% Slow-Memory Updates Skipped")
        axD2.set_ylabel("Δbpb @ T=2048 (millibits/B ↓)")
        axD2.set_title("D2. M_slow Torque-Skip Sparsity", fontweight="bold", fontsize=9.8)
        axD2.set_xlim(-3.5, max(px) + 5.5)
        axD2.set_ylim(-0.15, 0.17)
        axD2.grid(alpha=0.2); axD2.legend(fontsize=7.2, loc="upper left", framealpha=0.88)

    out_p = FIG_DIR / "fig18_v14_gross_neveu_and_english.png"
    fig.savefig(out_p, bbox_inches="tight", dpi=165)
    plt.close(fig)
    return str(out_p)


def finalize_v14() -> dict:
    # 1. Aggregate Wave 1 (14A)
    w1_s5, w1_ln, w1_mq = {}, {}, {}
    for arm in ARMS_14A:
        # S5
        s5_runs = [json.loads(p.read_text()) for p in sorted(RES_DIR.glob(f"B14A_S5_{arm}__s*.done.json"))]
        if s5_runs:
            w1_s5[arm] = {
                "n_seeds": len(s5_runs), "params": s5_runs[0]["params"], "state_bytes": s5_runs[0]["state_bytes"],
                "extrap_final": {L: _ms([r["extrap_final_acc"][L] for r in s5_runs]) for L in ("12", "16", "32", "64", "128")},
                "beta_gt1_pct": _ms([r["beta_gt1_pct"] for r in s5_runs]),
                "all_post_gates_pass": all(r["post_gates"]["PASS"] for r in s5_runs),
                "seeds": {str(r["seed"]): r for r in s5_runs},
            }
        # LN
        ln_runs = [json.loads(p.read_text()) for p in sorted(RES_DIR.glob(f"B14A_LN_{arm}__s*.done.json"))]
        if ln_runs:
            w1_ln[arm] = {
                "n_seeds": len(ln_runs), "params": ln_runs[0]["params"], "state_bytes": ln_runs[0]["state_bytes"],
                "prefix_swap_acc": _ms([r["prefix_swap_acc"] for r in ln_runs]),
                "suffix_only_acc": _ms([r["suffix_only_acc"] for r in ln_runs]),
                "beta_gt1_pct": _ms([r["beta_gt1_pct"] for r in ln_runs]),
                "all_post_gates_pass": all(r["post_gates"]["PASS"] for r in ln_runs),
                "seeds": {str(r["seed"]): r for r in ln_runs},
            }
        # MQAR
        mq_runs = [json.loads(p.read_text()) for p in sorted(RES_DIR.glob(f"B14A_MQ_{arm}__s*.done.json"))]
        if mq_runs:
            w1_mq[arm] = {
                "n_seeds": len(mq_runs), "params": mq_runs[0]["params"], "state_bytes": mq_runs[0]["state_bytes"],
                "T512": _ms([r["mqar_matched_bytes"]["512"]["all"] for r in mq_runs]),
                "T2K": _ms([r["mqar_matched_bytes"]["2048"]["all"] for r in mq_runs]),
                "T8K": _ms([r["mqar_matched_bytes"]["8192"]["all"] for r in mq_runs]),
                "Long8K": _ms([r["mqar_matched_bytes"]["8192"]["long_gt64"] for r in mq_runs]),
                "beta_gt1_pct": _ms([r["beta_gt1_pct"] for r in mq_runs]),
                "all_post_gates_pass": all(r["post_gates"]["PASS"] for r in mq_runs),
                "seeds": {str(r["seed"]): r for r in mq_runs},
            }

    # 2. Aggregate Wave 2 (14B)
    groups_agg = {}
    for grp, sp in GROUPS_14B.items():
        runs = [json.loads((RES_DIR / f"{grp}__s{s}.done.json").read_text())
                for s in sp["seeds"] if (RES_DIR / f"{grp}__s{s}.done.json").exists()]
        if not runs:
            continue

        def _agg_ev(ep_key: str, kv_key: str) -> dict:
            out = {}
            for T_s in ("256", "1024", "2048"):
                out[T_s] = _ms([r[ep_key][kv_key][T_s]["bpb"] for r in runs])
            out["2048_bins"] = {
                bk: _ms([r[ep_key][kv_key]["2048"]["bins"][bk] for r in runs])
                for bk in ("0_255", "256_1023", "1024_2047")
            }
            return out

        is_su2 = (sp["kind"] == "su2")
        s_act_vals = [r["telemetry"]["S_act_cavity_spinor"] if is_su2 else r["telemetry"]["S_act_resid_max"] for r in runs]
        g_doc = {
            "n_seeds": len(runs), "params": runs[0]["params"],
            "phys_frac": runs[0]["phys_frac"], "state_bytes": runs[0]["state_bytes"],
            "sec_per_ep": _ms([r["sec_per_ep"] for r in runs]),
            "kB_per_sec": _ms([r["kB_per_sec"] for r in runs]),
            "ep1_full": _agg_ev("ep1_eval", "test_full"),
            "ep1_matched_176": _agg_ev("ep1_eval", "test_matched_176kb"),
            "ep3_full": _agg_ev("ep3_eval", "test_full"),
            "ep3_matched_176": _agg_ev("ep3_eval", "test_matched_176kb"),
            "ep3_matched_312": _agg_ev("ep3_eval", "test_matched_312kb"),
            "quant": {
                k: _ms([r["ep3_eval"]["quant"][k] for r in runs])
                for k in ("w8a8_delta_256", "w8a8_delta_2048", "q4_0_delta_256", "q4_0_delta_2048")
            },
            "S_act": _ms(s_act_vals),
            "seeds": {str(r["seed"]): r for r in runs},
        }
        if is_su2:
            g_doc["S_act_psi_out"] = _ms([r["telemetry"]["S_act_psi_out"] for r in runs])
            g_doc["lambda_L"] = _ms([r["telemetry"]["lambda_L"] for r in runs])
            g_doc["kick_recovery_pct"] = _ms([r["telemetry"]["kick_recovery_pct"] for r in runs])
            g_doc["r_plus_surprise_auroc"] = _ms([r["telemetry"]["r_plus_surprise_auroc"] for r in runs])
            g_doc["r_plus_nll_pearson_r"] = _ms([r["telemetry"]["r_plus_nll_pearson_r"] for r in runs])
            g_doc["beta_gt1_pct"] = _ms([r["telemetry"]["beta_gt1_pct"] for r in runs])
            g_doc["w_loc_energy_share_mean"] = _ms([r["telemetry"]["w_loc_energy_share_mean"] for r in runs])
            g_doc["post_gates_s42_pass"] = runs[0]["post_gates"]["PASS"] if runs[0].get("post_gates") else None
        groups_agg[grp] = g_doc

    # 3. Load v10 & v13 anchors cleanly if present
    anchors = {}
    if Path("results/v13_seq/v13_seq_results.json").exists():
        v13 = json.loads(Path("results/v13_seq/v13_seq_results.json").read_text())
        anchors["v13_wave2_lm"] = {
            g: {
                "params": d["params"], "state_bytes": d["state_bytes"],
                "T256": d["test_full"]["256"], "T1K": d["test_full"]["1024"], "T2K": d["test_full"]["2048"],
                "w8a8_delta_2K": d["w8a8_delta_2048_bpb"], "S_act": d["S_act"],
            }
            for g, d in v13.get("wave2_lm", {}).get("groups", {}).items()
        }
        anchors["v10_wave1"] = v13.get("wave1", {}).get("v10_anchors", {})

    # 4. Include Wave-2b MP-2S + WSD Bonus Runs + Zero-Cost Seed-Crystal Baseline!
    w2b = {}
    for tag in (
        "B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42",
        "V14B_SU2_Full_ComplexMP2S_WSD__s42",
        "V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42",
    ):
        p = RES_DIR / f"{tag}.done.json"
        if p.exists():
            w2b[tag] = json.loads(p.read_text())
    sc_p = RES_DIR / "wave2b_seed_crystal_baseline.json"
    seed_crystal = json.loads(sc_p.read_text()) if sc_p.exists() else {}

    full = {
        "wave1_14a": {"s5": w1_s5, "luma_neri": w1_ln, "mqar": w1_mq},
        "wave2_14b": {"groups": groups_agg},
        "wave2b_mp2s_wsd": w2b,
        "wave2b_seed_crystal_baseline": seed_crystal,
        "anchors": anchors,
    }
    fig_p = render_fig18(full)
    full["fig18_path"] = fig_p
    atomic_json_save(full, RES_DIR / "v14_lm_results.json")
    print(f"=== PROTOCOL v14-LM FINALIZED -> {RES_DIR / 'v14_lm_results.json'} + {fig_p} ===", flush=True)
    return full


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--worker-14a", nargs=2, metavar=("TASK", "ARM"), default=None)
    ap.add_argument("--worker-14b", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        d = json.loads((RES_DIR / "v14_lm_results.json").read_text())
        print("Rendered:", render_fig18(d))
    elif args.finalize:
        finalize_v14()
    elif args.profile:
        dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
        run_preflight_profile(dev, enable_compile=(not args.no_compile))
    elif args.worker_14a:
        worker_14a(args.worker_14a[0], args.worker_14a[1], seed=args.seed, enable_compile=(not args.no_compile), force=args.force)
    elif args.worker_14b:
        worker_14b(args.worker_14b, seed=args.seed, epochs=args.epochs, bs=args.bs, enable_compile=(not args.no_compile), force=args.force)
