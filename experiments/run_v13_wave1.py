"""
Protocol v13-Seq — Wave 1 (`experiments/run_v13_wave1.py`):
  - Benchmark 13A: Exact SO(5) Peierls Gauge Transport on S_5 (L=12 -> 128), anchored to v10 10A!
  - Benchmark 13B: 100%-Pure-Physics SU(2) Sequence Engine (6 arms x {Luma/Neri, MQAR 512->8,192}, <= 41.25 KiB!),
                   anchored directly to synced v10 Real_Delta, Additive_1DShift & Muon RoPE/ALiBi!
  - Benchmark 13C: Pulsed-NMR Hard-Threshold Event Sparsity Sweep on trained MQAR 8K (CoordDC vs ProperTime_DC)
                   + Synthetic Pulsed-NMR Phase-Timing / 720-deg Spin-Echo Micro-Test (Restored vs NoLarmor_Fair vs v9 F_hor-Amputated)!

All 11 Carbon float64 1e-12 gates verified pre- and post-training!
Writes results/v13_seq/wave1_summary.json + DONE_V13_W1!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.core.gates_v13 import run_v13_all_11_gates
from lab.core.optim_muon import HybridMuonAdamW
from lab.core.peierls_gauge import PeierlsGaugeModel
from lab.core.su2_waveguide import SU2SequenceModelV13, bloch_vector
from lab.infra.gpu_queue import atomic_json_save, atomic_torch_save, configure_runtime, query_gpu_telemetry, run_gpu_queue
from lab.tasks.seq_groups_v10 import get_v10_group_dataset
from lab.tasks.seq_luma_mqar import get_luma_neri_dataset, get_mqar_dataset
from models import count_params


RES_DIR = Path("results/v13_seq")
CKPT_DIR = Path("checkpoints/v13_seq")
LOG_DIR = Path("logs/v13_seq")
for _d in (RES_DIR, CKPT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. Exact 13B Arm Definitions (ALL <= 48.0 KiB State!)
# ============================================================

ARMS_13B = {
    "V13_SU2_Pure_CoordDC":       dict(proper_time=False, real_only=False, quad_born_slow=False, disable_precess=False, boltz_local_w=0),
    "V13_SU2_Pure_ProperTime_DC": dict(proper_time=True,  real_only=False, quad_born_slow=False, disable_precess=False, boltz_local_w=0),
    "V13_SU2_Real_DC":            dict(proper_time=False, real_only=True,  quad_born_slow=False, disable_precess=False, boltz_local_w=0),
    "V13_SU2_QuadBorn_Slow":      dict(proper_time=True,  real_only=False, quad_born_slow=True,  disable_precess=False, boltz_local_w=0),
    "V13_SU2_NoLarmor_Fair":      dict(proper_time=True,  real_only=False, quad_born_slow=False, disable_precess=True,  boltz_local_w=0),
    "V13_SU2_BoltzLocal_Control": dict(proper_time=True,  real_only=False, quad_born_slow=False, disable_precess=False, boltz_local_w=32),
}


def build_13b_model(arm: str, vocab_size: int, n_classes: int, dev: torch.device) -> SU2SequenceModelV13:
    sp = ARMS_13B[arm]
    return SU2SequenceModelV13(
        vocab_size=vocab_size, n_classes=n_classes,
        C=16, C_priv=4, C_emb=None, n_layers=2, n_heads=2,
        m_k=5, m_v=6, m_g=4, K=3, dt=0.14, spin_iters=2, chunk_size=64,
        proper_time=sp["proper_time"],
        quad_born_slow=sp["quad_born_slow"],
        real_only=sp["real_only"],
        disable_precess=sp["disable_precess"],
        boltz_local_w=sp["boltz_local_w"],
        tie_readout=False, separate_out_proj=False,
    ).to(dev)


# ============================================================
# 2. Benchmark 13A — Exact SO(5) Peierls Gauge Transport on S_5 (L=12 -> 128)
# ============================================================

def run_13a_so5(dev: torch.device, force: bool = False) -> dict:
    done_p = RES_DIR / "B13A_S5_Gauge_SO5.done.json"
    ckpt_p = CKPT_DIR / "B13A_S5_Gauge_SO5_best.pt"
    if done_p.exists() and ckpt_p.exists() and not force:
        print(f"  [SKIP DONE] B13A_S5_Gauge_SO5", flush=True)
        return json.loads(done_p.read_text())

    torch.manual_seed(42); np.random.seed(42)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(42)

    ds = get_v10_group_dataset("s5", device=dev)
    model = PeierlsGaugeModel(ds["vocab_size"], ds["n_classes"], group="so5").to(dev)
    n_params = count_params(model)
    opt = HybridMuonAdamW(model, lr_muon=0.025, momentum=0.95, lr_adam=0.012, weight_decay=1e-4)
    opt.init_lr_tracking()

    x_tr, y_tr = ds["train"]
    x_va, y_va = ds["val"]
    M = x_tr.shape[0]
    epochs, batch_size = 45, 256
    best_va, best_sd = -1.0, None
    t0 = time.perf_counter()

    print(f"=== [13A B13A_S5_Gauge_SO5] params={n_params} H=8 (5x5 real orthogonal det=+1) ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
        opt.set_lr_scale(0.03 + 0.97 * frac)
        perm = torch.randperm(M, device=dev)
        for i in range(0, M, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(x_tr[idx])
            loss = F.cross_entropy(logits.reshape(-1, 120), y_tr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

        if ep in (5, 10, 15, 20, 30, 38, epochs):
            model.eval()
            with torch.no_grad():
                lv = model(x_va)
                acc_last = float((lv[:, -1].argmax(dim=-1) == y_va[:, -1]).float().mean().item())
                acc_all = float((lv.argmax(dim=-1) == y_va).float().mean().item())
            print(f"  [13A SO(5)] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val_L12={acc_last*100:5.2f}% all={acc_all*100:5.2f}%", flush=True)
            if acc_last > best_va:
                best_va = acc_last
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if acc_last >= 0.9999 and acc_all >= 0.9999 and ep >= 15:
                break

    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    model.eval()
    atomic_torch_save(best_sd, ckpt_p)

    extrap_final, extrap_all = {}, {}
    with torch.no_grad():
        for L, (xt, yt) in ds["tests"].items():
            p_fin, p_all = [], []
            for i in range(0, xt.shape[0], 256):
                lg = model(xt[i:i + 256]).argmax(dim=-1)
                p_fin.append((lg[:, -1] == yt[i:i + 256, -1]).float())
                p_all.append((lg == yt[i:i + 256]).float().mean(dim=-1))
            extrap_final[str(L)] = round(float(torch.cat(p_fin).mean().item()), 4)
            extrap_all[str(L)] = round(float(torch.cat(p_all).mean().item()), 4)

    # Post-training float64 SO(5) orthogonality + determinant gate (< 1e-14)!
    m64 = PeierlsGaugeModel(ds["vocab_size"], ds["n_classes"], group="so5").double().eval()
    m64.load_state_dict({k: v.double() for k, v in best_sd.items()})
    with torch.no_grad():
        xchk = ds["tests"][128][0][:4].cpu()
        R = m64.get_group_elements(xchk)
        eye5 = torch.eye(5, dtype=torch.float64).expand_as(R)
        ortho_err = float((torch.matmul(R.transpose(-2, -1), R) - eye5).abs().max().item())
        det_err = float((torch.linalg.det(R) - 1.0).abs().max().item())
        post_gate = {"ortho_err": ortho_err, "det_err": det_err, "PASS": (ortho_err < 1e-14) and (det_err < 1e-14)}

    res = {
        "name": "B13A_S5_Gauge_SO5", "params": n_params, "train_sec": round(train_sec, 1),
        "best_val_L12": round(best_va, 4),
        "extrap_final_acc": extrap_final, "extrap_all_acc": extrap_all,
        "post_gate": post_gate,
    }
    atomic_json_save(res, done_p)
    print(
        f"[DONE 13A SO(5)] p={n_params} ({train_sec:.1f}s) | "
        f"L12={extrap_final['12']*100:.2f}% L16={extrap_final['16']*100:.2f}% L32={extrap_final['32']*100:.2f}% "
        f"L64={extrap_final['64']*100:.2f}% L128={extrap_final['128']*100:.2f}% | ortho={ortho_err:.2e} det={det_err:.2e} PASS={post_gate['PASS']}",
        flush=True,
    )
    return res


# ============================================================
# 3. Benchmark 13B Workers — Luma/Neri & MQAR 512 -> 8,192 (41.25 KiB <= 48 KiB!)
# ============================================================

def worker_13b(task: str, arm: str, force: bool = False):
    assert task in ("ln", "mq")
    jid = f"B13B_{task.upper()}_{arm}"
    done_p = RES_DIR / f"{jid}.done.json"
    ckpt_p = CKPT_DIR / f"{jid}_best.pt"
    if done_p.exists() and ckpt_p.exists() and not force:
        print(f"  [SKIP DONE] {jid}", flush=True)
        return

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(42); np.random.seed(42)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(42)

    if task == "ln":
        ds = get_luma_neri_dataset(device=dev)
        model = build_13b_model(arm, ds["vocab_size"], ds["n_classes"], dev)
        sb = model.state_bytes()["total_bytes"]
        assert sb <= 49_152, f"State bytes {sb} > 48 KiB for {jid}!"
        pre_g = run_v13_all_11_gates(model, tag=f"{jid}_pre", n_adv=250, include_so5=False)
        assert pre_g["PASS"], f"PRE-GATE FAILED for {jid}: {pre_g}"

        opt = HybridMuonAdamW(model, lr_muon=0.015, momentum=0.95, lr_adam=6e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

        x_tr, y_tr, _ = ds["train"]
        x_va, y_va, _ = ds["val"]
        M = x_tr.shape[0]
        epochs, bs = 40, 256
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()
        print(f"=== [{jid}] p={count_params(model)} phys={100*model.physics_param_fraction()['physics_frac']:.1f}% state={sb/1024:.2f}KiB PreGates=PASS ===", flush=True)

        @torch.no_grad()
        def eval_ln(xt, yt, bs_e=256):
            ok = 0
            for j in range(0, xt.shape[0], bs_e):
                lg, _ = model(xt[j:j + bs_e])
                ok += int((lg[:, -1].argmax(dim=-1) == yt[j:j + bs_e]).sum().item())
            return ok / max(1, xt.shape[0])

        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            perm = torch.randperm(M, device=dev)
            for i in range(0, M, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                lg, rp = model(x_tr[idx])
                loss = F.cross_entropy(lg[:, -1], y_tr[idx]) + 0.005 * rp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

            if ep in (4, 8, 12, 16, 20, 24, 28, 32, 36, epochs):
                model.eval()
                acc = eval_ln(x_va, y_va, bs_e=256)
                print(f"  [{jid}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val={acc*100:5.2f}%", flush=True)
                if acc > best_va:
                    best_va = acc
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        xs, ys, _ = ds["test_prefix_swap"]
        xf, yf, _ = ds["test_suffix_only"]
        acc_swap = eval_ln(xs, ys, bs_e=256)
        acc_suff = eval_ln(xf, yf, bs_e=256)
        post_g = run_v13_all_11_gates(model, tag=f"{jid}_post", n_adv=500, include_so5=False)

        doc = {
            "name": jid, "arm": arm, "task": "luma_neri",
            "params": count_params(model), "phys_frac": model.physics_param_fraction(),
            "state_bytes": sb, "train_sec": round(train_sec, 1),
            "best_val_acc": round(best_va, 4),
            "prefix_swap_acc": round(acc_swap, 4), "suffix_only_acc": round(acc_suff, 4),
            "pre_gates_pass": pre_g["PASS"], "post_gates": post_g,
        }
        atomic_json_save(doc, done_p)
        print(
            f"[DONE {jid:<35}] p={doc['params']:5d} st={sb/1024:5.2f}KiB ({train_sec:5.1f}s) | "
            f"PrefixSwap={acc_swap*100:5.2f}% | SuffixOnly={acc_suff*100:5.2f}% | PostGates={post_g['PASS']}",
            flush=True,
        )

    else:  # MQAR 512 -> 8,192
        ds = get_mqar_dataset(device=dev)
        model = build_13b_model(arm, ds["vocab_size"], ds["n_classes"], dev)
        sb = model.state_bytes()["total_bytes"]
        assert sb <= 49_152, f"State bytes {sb} > 48 KiB for {jid}!"
        pre_g = run_v13_all_11_gates(model, tag=f"{jid}_pre", n_adv=250, include_so5=False)
        assert pre_g["PASS"], f"PRE-GATE FAILED for {jid}: {pre_g}"

        opt = HybridMuonAdamW(model, lr_muon=0.015, momentum=0.95, lr_adam=6e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

        tr256, tr512, va512 = ds["train_256"], ds["train_512"], ds["val_512"]
        epochs = 36
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()
        print(f"=== [{jid}] p={count_params(model)} phys={100*model.physics_param_fraction()['physics_frac']:.1f}% state={sb/1024:.2f}KiB PreGates=PASS ===", flush=True)

        @torch.no_grad()
        def eval_mq(sp_d: dict, bs_e: int = 128, tau_spike: float = 0.0) -> dict:
            x, qp, qt, ql = sp_d["x"], sp_d["q_pos"], sp_d["q_tgt"], sp_d["q_is_long"]
            n_tot = n_ok = l_tot = l_ok = s_tot = s_ok = 0
            for i in range(0, x.shape[0], bs_e):
                xb, qpb, qtb, qlb = x[i:i + bs_e], qp[i:i + bs_e], qt[i:i + bs_e], ql[i:i + bs_e]
                lg, _ = model(xb, tau_spike=tau_spike)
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
            for tr_d, bs in ((tr256, 256), (tr512, 128)):
                M = tr_d["x"].shape[0]
                perm = torch.randperm(M, device=dev)
                for i in range(0, M, bs):
                    idx = perm[i:i + bs]
                    opt.zero_grad(set_to_none=True)
                    xb, qpb, qtb = tr_d["x"][idx], tr_d["q_pos"][idx], tr_d["q_tgt"][idx]
                    lg, rp = model(xb)
                    q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
                    loss = F.cross_entropy(q_lg.reshape(-1, 64), qtb.reshape(-1)) + 0.005 * rp
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()

            if ep in (3, 6, 9, 12, 16, 20, 24, 28, 32, epochs):
                model.eval()
                vr = eval_mq(va512, bs_e=128)
                print(f"  [{jid}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val512={vr['all']*100:5.2f}% (long={vr['long_gt64']*100:5.2f}%)", flush=True)
                if vr["all"] > best_va:
                    best_va = vr["all"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        mq_res = {}
        for T, sp_t in ds["tests"].items():
            bs_e = 64 if T <= 1024 else (32 if T <= 2048 else (16 if T == 4096 else 8))
            mq_res[str(T)] = eval_mq(sp_t, bs_e=bs_e)

        # Born gate diagnostics (beta_fast & beta_slow on KV vs filler vs query!)
        with torch.no_grad():
            x256 = ds["tests"][256]["x"][:32]
            ex = model(x256, return_extras=True)
            is_kv = (x256 < 128)
            is_fill = (x256 >= 128) & (x256 < 160)
            is_q = (x256 == 160)
            born_diag = {}
            for li, g in enumerate(ex["gates"]):
                for gk in ("beta_fast", "beta_slow"):
                    bm = g[gk].mean(dim=-1)
                    born_diag[f"L{li}_{gk}_kv"] = round(float(bm[is_kv].mean().item()), 4)
                    born_diag[f"L{li}_{gk}_filler"] = round(float(bm[is_fill].mean().item()), 4)
                    born_diag[f"L{li}_{gk}_query"] = round(float(bm[is_q].mean().item()), 4)

        post_g = run_v13_all_11_gates(model, tag=f"{jid}_post", n_adv=500, include_so5=False)
        doc = {
            "name": jid, "arm": arm, "task": "mqar",
            "params": count_params(model), "phys_frac": model.physics_param_fraction(),
            "state_bytes": sb, "train_sec": round(train_sec, 1),
            "best_val_512": round(best_va, 4),
            "mqar_matched_bytes": mq_res,
            "born_gate_diag": born_diag,
            "pre_gates_pass": pre_g["PASS"], "post_gates": post_g,
        }
        atomic_json_save(doc, done_p)
        print(
            f"[DONE {jid:<35}] p={doc['params']:5d} st={sb/1024:5.2f}KiB ({train_sec:5.1f}s) | "
            f"T512={mq_res['512']['all']*100:5.1f}% T2K={mq_res['2048']['all']*100:5.1f}% "
            f"T8K={mq_res['8192']['all']*100:5.1f}% (Long8K={mq_res['8192']['long_gt64']*100:5.1f}%) | PostGates={post_g['PASS']}",
            flush=True,
        )


# ============================================================
# 4. Benchmark 13C — Pulsed-NMR Hard Sparsity Sweep + Synthetic Phase-Timing Micro-Test
# ============================================================

def _hopf_strip_phase_v13(psi: torch.Tensor) -> torch.Tensor:
    """Exact v9 F_hor-amputated S^3 -> S^2 Hopf-shadow projection (destroys 720-deg spinor sign, keeps m in S^2!)."""
    m = bloch_vector(psi)
    mx, my, mz = m[..., 0], m[..., 1], m[..., 2]
    north = (mz >= 0.0)
    rn = torch.sqrt((0.5 * (1.0 + mz)).clamp_min(1e-12))
    p0n = torch.complex(rn, torch.zeros_like(rn))
    p1n = torch.complex(mx / (2.0 * rn), my / (2.0 * rn))
    rs = torch.sqrt((0.5 * (1.0 - mz)).clamp_min(1e-12))
    p0s = torch.complex(mx / (2.0 * rs), -my / (2.0 * rs))
    p1s = torch.complex(rs, torch.zeros_like(rs))
    return torch.stack([torch.where(north, p0n, p0s), torch.where(north, p1n, p1s)], dim=-1)


class _FHorAmputatedWrapper(nn.Module):
    """Identical SU2SequenceModelV13 whose attractor output is stripped to v9's zero-phase S^2 Hopf shadow!"""

    def __init__(self, base: SU2SequenceModelV13):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor):
        rt = self.base.emb.weight.dtype
        psi = self.base.get_unit_embeddings(rt)[x]
        rp_sum = torch.zeros((), device=x.device, dtype=rt)
        for cav in self.base.cavities:
            # Strip spinor phase after Peierls and after Larmor -> exact v9 F_hor-amputated S^2 shadow!
            _, p0, M0 = cav.peierls(psi)
            p0 = _hopf_strip_phase_v13(p0)
            Phi = cav.memory(p0[:, :, :cav.C_pub])
            att = cav.attractor.rollout(p0, p0, M0, Phi, K=cav.K)
            psi = _hopf_strip_phase_v13(att["psi"])
            rp_sum = rp_sum + att["r_plus"]
        protos = self.base.get_readout_protos(rt)
        w = self.base.w_out.to(dtype=rt).view(1, 1, self.base.C_emb, 1)
        pw = psi * w
        B, T = psi.shape[0], psi.shape[1]
        logits = (
            torch.matmul(pw.real.reshape(B * T, -1), protos.real.reshape(self.base.n_classes, -1).T)
            + torch.matmul(pw.imag.reshape(B * T, -1), protos.imag.reshape(self.base.n_classes, -1).T)
        ).view(B, T, self.base.n_classes) + self.base.out_bias.to(dtype=rt).view(1, 1, -1)
        return logits, rp_sum / float(self.base.n_layers)


def _build_pulsed_nmr_dataset(dev: torch.device, seed: int = 13130):
    """
    Synthetic Pulsed-NMR Phase-Timing & Spin-Echo Interference Benchmark:
      - Vocab V=10:
          0     = silent carrier tick (free Larmor precession!)
          1..4  = RF pulse symbols (A, B, C, D) that trigger target echo ONLY when arriving in-phase (t % 4 == 0)
                  vs distractor RF pulses arriving off-phase (t % 4 == 2), PLUS a 720-deg parity flip token (5)
                  where an odd count of 2pi pulses flips the final echo sign (class_id = 4*parity + in_phase_payload)!
          6..9  = broadband noise tokens
      - Train T=24 (8,000 seqs), Val T=24 (1,000 seqs), Test T=24 & Zero-Shot Extrap T=48 (2,000 seqs each).
      - 8 classes (chance = 12.5%): requires BOTH phase-locked timing discrimination AND spinor 720-deg sign parity!
    """
    rng = np.random.default_rng(seed)

    def _gen(N: int, T: int):
        X = np.zeros((N, T), dtype=np.int64)
        Y = np.zeros((N,), dtype=np.int64)
        for i in range(N):
            # Place 1 target payload pulse at a random in-phase slot (t % 4 == 0, t < T - 4)
            in_slots = np.arange(0, T - 4, 4)
            off_slots = np.arange(2, T - 4, 4)
            tgt_slot = int(rng.choice(in_slots))
            payload = int(rng.integers(0, 4))  # 0..3 -> token 1..4
            X[i, tgt_slot] = 1 + payload
            # Place 2-3 distractor RF pulses at off-phase slots (identical tokens 1..4, different carrier phase!)
            n_dist = int(rng.integers(2, min(4, len(off_slots)) + 1))
            for ds_t in rng.choice(off_slots, size=n_dist, replace=False):
                X[i, int(ds_t)] = int(rng.integers(1, 5))
            # Place 1-3 2pi phase-flip pulses (token 5) at random odd ticks -> parity = count % 2!
            odd_slots = np.arange(1, T - 2, 2)
            n_flips = int(rng.integers(0, 5))
            if n_flips > 0:
                for fs_t in rng.choice(odd_slots, size=min(n_flips, len(odd_slots)), replace=False):
                    X[i, int(fs_t)] = 5
            parity = n_flips % 2
            # Sparse background noise on remaining odd slots
            for t in range(T - 1):
                if X[i, t] == 0 and (t % 2 == 1) and rng.random() < 0.25:
                    X[i, t] = int(rng.integers(6, 10))
            X[i, T - 1] = 0  # readout echo tick
            Y[i] = 4 * parity + payload
        return torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)

    return {
        "vocab_size": 10, "n_classes": 8,
        "train": _gen(8000, 24),
        "val":   _gen(1000, 24),
        "test_24": _gen(2000, 24),
        "test_48": _gen(2000, 48),
    }


def run_13c_spiking_and_nmr(dev: torch.device) -> dict:
    print("=== [13C] PULSED-NMR HARD SPARSITY SWEEP (MQAR 8K) & PHASE-TIMING MICRO-TEST ===", flush=True)
    ds_mq = get_mqar_dataset(device=dev)
    sp_8k = ds_mq["tests"][8192]
    taus = [0.0, 1e-4, 1e-3, 1e-2, 5e-2]
    sparsity_sweep = {}

    for arm in ("V13_SU2_Pure_CoordDC", "V13_SU2_Pure_ProperTime_DC"):
        ck_p = CKPT_DIR / f"B13B_MQ_{arm}_best.pt"
        if not ck_p.exists():
            continue
        model = build_13b_model(arm, ds_mq["vocab_size"], ds_mq["n_classes"], dev)
        model.load_state_dict(torch.load(ck_p, map_location=dev, weights_only=True))
        model.eval()
        rows = []
        base_all = None
        for tau in taus:
            x, qp, qt, ql = sp_8k["x"], sp_8k["q_pos"], sp_8k["q_tgt"], sp_8k["q_is_long"]
            n_tot = n_ok = l_tot = l_ok = s_tot = s_ok = 0
            skip_cnt = tot_gate_cnt = 0
            with torch.no_grad():
                for i in range(0, x.shape[0], 8):
                    xb, qpb, qtb, qlb = x[i:i + 8], qp[i:i + 8], qt[i:i + 8], ql[i:i + 8]
                    ex = model(xb, tau_spike=tau, return_extras=True)
                    lg = ex["logits"]
                    for g in ex["gates"]:
                        bs = g["beta_slow"]
                        skip_cnt += int((bs == 0.0).sum().item()) if tau > 0 else 0
                        tot_gate_cnt += bs.numel()
                    q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
                    hit = (q_lg.argmax(dim=-1) == qtb)
                    n_ok += int(hit.sum().item()); n_tot += hit.numel()
                    if qlb.any():
                        l_ok += int(hit[qlb].sum().item()); l_tot += int(qlb.sum().item())
                    if (~qlb).any():
                        s_ok += int(hit[~qlb].sum().item()); s_tot += int((~qlb).sum().item())
            acc_all = n_ok / max(1, n_tot)
            if base_all is None:
                base_all = acc_all
            row = {
                "tau_spike": tau,
                "pct_tokens_skipped": round(100.0 * skip_cnt / max(1, tot_gate_cnt), 2),
                "all_8k": round(acc_all, 4),
                "long_8k": round(l_ok / max(1, l_tot), 4),
                "local_8k": round(s_ok / max(1, s_tot), 4),
                "delta_all_8k": round(acc_all - base_all, 4),
            }
            rows.append(row)
            print(
                f"  [13C-1 {arm:<27}] tau={tau:<6g} | skipped={row['pct_tokens_skipped']:6.2f}% | "
                f"All8K={row['all_8k']*100:5.2f}% (Δ={row['delta_all_8k']*100:+5.2f}pp) Long8K={row['long_8k']*100:5.2f}%",
                flush=True,
            )
        sparsity_sweep[arm] = rows

    # Part 13C-2: Synthetic Pulsed-NMR Phase-Timing & 720-deg Spin-Echo Micro-Test
    ds_nmr = _build_pulsed_nmr_dataset(dev)
    nmr_res = {}
    for variant, dis_p, amp_fhor in [
        ("Restored_720_Larmor", False, False),
        ("NoLarmor_Fair",       True,  False),
        ("F_hor_Amputated_v9",  False, True),
    ]:
        torch.manual_seed(42); np.random.seed(42)
        base_m = SU2SequenceModelV13(
            vocab_size=ds_nmr["vocab_size"], n_classes=ds_nmr["n_classes"],
            C=16, C_priv=4, n_layers=1, n_heads=2, m_k=4, m_v=4, m_g=4,
            K=3, dt=0.14, spin_iters=2, proper_time=True, disable_precess=dis_p,
        ).to(dev)
        model_nmr = _FHorAmputatedWrapper(base_m).to(dev) if amp_fhor else base_m
        opt = HybridMuonAdamW(model_nmr, lr_muon=0.020, momentum=0.95, lr_adam=8e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

        x_tr, y_tr = ds_nmr["train"]
        x_va, y_va = ds_nmr["val"]
        M = x_tr.shape[0]
        epochs, bs = 35, 256
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model_nmr.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.05 + 0.95 * frac)
            perm = torch.randperm(M, device=dev)
            for i in range(0, M, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                lg, rp = model_nmr(x_tr[idx])
                loss = F.cross_entropy(lg[:, -1], y_tr[idx]) + 0.005 * rp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_nmr.parameters(), 1.5)
                opt.step()
            if ep in (7, 14, 21, 28, epochs):
                model_nmr.eval()
                with torch.no_grad():
                    lv, _ = model_nmr(x_va)
                    acc_v = float((lv[:, -1].argmax(-1) == y_va).float().mean().item())
                if acc_v > best_va:
                    best_va = acc_v
                    best_sd = {k: v.detach().cpu().clone() for k, v in model_nmr.state_dict().items()}
        model_nmr.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        model_nmr.eval()
        with torch.no_grad():
            l24, _ = model_nmr(ds_nmr["test_24"][0])
            p24 = l24[:, -1].argmax(-1)
            y24 = ds_nmr["test_24"][1]
            acc24 = float((p24 == y24).float().mean().item())
            pay24 = float(((p24 % 4) == (y24 % 4)).float().mean().item())
            par24 = float(((p24 // 4) == (y24 // 4)).float().mean().item())

            l48, _ = model_nmr(ds_nmr["test_48"][0])
            p48 = l48[:, -1].argmax(-1)
            y48 = ds_nmr["test_48"][1]
            acc48 = float((p48 == y48).float().mean().item())
            pay48 = float(((p48 % 4) == (y48 % 4)).float().mean().item())
            par48 = float(((p48 // 4) == (y48 // 4)).float().mean().item())

        nmr_res[variant] = {
            "params": count_params(model_nmr), "train_sec": round(time.perf_counter() - t0, 1),
            "test_T24_exact": round(acc24, 4), "test_T24_payload": round(pay24, 4), "test_T24_parity": round(par24, 4),
            "zs_T48_exact": round(acc48, 4), "zs_T48_payload": round(pay48, 4), "zs_T48_parity": round(par48, 4),
        }
        print(
            f"  [13C-2 NMR {variant:<20}] p={nmr_res[variant]['params']} ({nmr_res[variant]['train_sec']:.1f}s) | "
            f"T24 Exact={acc24*100:5.1f}% (Pay={pay24*100:5.1f}% Par={par24*100:5.1f}%) | "
            f"T48 ZS Exact={acc48*100:5.1f}% (Pay={pay48*100:5.1f}% Par={par48*100:5.1f}%)",
            flush=True,
        )

    out = {"sparsity_sweep_8k": sparsity_sweep, "pulsed_nmr_phase_timing": nmr_res}
    atomic_json_save(out, RES_DIR / "bench_13c.done.json")
    return out


# ============================================================
# 5. Wave 1 Orchestrator (13A -> 13B Packed GPU Queue -> 13C -> Anchored Summary!)
# ============================================================

def launch_wave1(force: bool = False):
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)

    # Pre-warm datasets on CPU/GPU once so workers have zero race conditions
    get_v10_group_dataset("s5", device=torch.device("cpu"))
    get_luma_neri_dataset(device=torch.device("cpu"))
    get_mqar_dataset(device=torch.device("cpu"))

    # 1. Benchmark 13A (~30s)
    r_13a = run_13a_so5(dev, force=force)

    # 2. Benchmark 13B: Luma/Neri (6 jobs packed 4-wide) + MQAR (6 jobs packed 3-wide)
    print("=== WAVE 1 (13B-LN): 6 PURE-SU(2) ARMS ON LUMA/NERI (4-wide) ===", flush=True)
    jobs_ln = [
        {
            "name": f"B13B_LN_{arm}",
            "cmd": f"PYTHONPATH=.:src python3 -u experiments/run_v13_wave1.py --worker-13b ln {arm}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"B13B_LN_{arm}.done.json"),
        }
        for arm in ARMS_13B
    ]
    run_gpu_queue(
        jobs_ln, vram_per_job_gb=4.0, max_workers=4, omp_threads=4, compile_threads=4,
        max_job_sec=1800.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )

    print("=== WAVE 1 (13B-MQAR): 6 PURE-SU(2) ARMS ON MQAR 512->8,192 (1-wide @ 100% GPU, ~13GB VRAM/job!) ===", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    jobs_mq = [
        {
            "name": f"B13B_MQ_{arm}",
            "cmd": f"PYTHONPATH=.:src python3 -u experiments/run_v13_wave1.py --worker-13b mq {arm}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"B13B_MQ_{arm}.done.json"),
        }
        for arm in ARMS_13B
    ]
    run_gpu_queue(
        jobs_mq, vram_per_job_gb=14.5, max_workers=1, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )

    # Verify all 12 13B jobs completed before running 13C and marking DONE_V13_W1!
    missing = [f"B13B_LN_{a}" for a in ARMS_13B if not (RES_DIR / f"B13B_LN_{a}.done.json").exists()] + \
              [f"B13B_MQ_{a}" for a in ARMS_13B if not (RES_DIR / f"B13B_MQ_{a}.done.json").exists()]
    if missing:
        raise RuntimeError(f"Wave 1 incomplete — missing jobs: {missing}")

    # 3. Benchmark 13C (~90s)
    r_13c = run_13c_spiking_and_nmr(dev)

    # 4. Assemble Wave 1 summary + synced v10 anchors + Wave-1 time-geometry winner for Wave 2!
    r_ln = {arm: json.loads((RES_DIR / f"B13B_LN_{arm}.done.json").read_text()) for arm in ARMS_13B if (RES_DIR / f"B13B_LN_{arm}.done.json").exists()}
    r_mq = {arm: json.loads((RES_DIR / f"B13B_MQ_{arm}.done.json").read_text()) for arm in ARMS_13B if (RES_DIR / f"B13B_MQ_{arm}.done.json").exists()}

    # Select Wave-1 winner between CoordDC and ProperTime_DC cleanly on combined (Luma/Neri PrefixSwap + MQAR T8K All)!
    sc_coord = (r_ln.get("V13_SU2_Pure_CoordDC", {}).get("prefix_swap_acc", 0.0)
                + r_mq.get("V13_SU2_Pure_CoordDC", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0.0))
    sc_prop = (r_ln.get("V13_SU2_Pure_ProperTime_DC", {}).get("prefix_swap_acc", 0.0)
               + r_mq.get("V13_SU2_Pure_ProperTime_DC", {}).get("mqar_matched_bytes", {}).get("8192", {}).get("all", 0.0))
    winner_time = "ProperTime_DC" if sc_prop >= sc_coord else "CoordTime_DC"
    runner_time = "CoordTime_DC" if winner_time == "ProperTime_DC" else "ProperTime_DC"

    # Load synced v10 anchors directly!
    v10_anchors = {}
    v10_p = Path("results/v10/v10_results.json")
    if v10_p.exists():
        v10 = json.loads(v10_p.read_text())
        v10_anchors = {
            "10a_s5": {k: v for k, v in v10.get("bench_10a", {}).items() if "S5" in k},
            "10b_luma_neri": v10.get("bench_10b_luma_neri", {}),
            "10b_mqar": v10.get("bench_10b_mqar", {}),
        }

    summary = {
        "hardware": query_gpu_telemetry(),
        "bench_13a_so5": r_13a,
        "bench_13b_luma_neri": r_ln,
        "bench_13b_mqar": r_mq,
        "bench_13c": r_13c,
        "v10_anchors": v10_anchors,
        "wave1_time_winner": winner_time,
        "wave1_time_runnerup": runner_time,
        "wave1_scores": {"CoordTime_DC": round(sc_coord, 4), "ProperTime_DC": round(sc_prop, 4)},
    }
    atomic_json_save(summary, RES_DIR / "wave1_summary.json")
    Path("DONE_V13_W1").write_text(f"DONE_V13_W1 {time.ctime()}\n")
    print(f"=== WAVE 1 COMPLETE -> winner={winner_time} (Coord={sc_coord:.4f}, Proper={sc_prop:.4f}) + DONE_V13_W1 ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--worker-13b", nargs=2, metavar=("TASK", "ARM"), default=None)
    ap.add_argument("--only-13a", action="store_true")
    ap.add_argument("--only-13c", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.launch:
        launch_wave1(force=args.force)
    elif args.worker_13b:
        worker_13b(args.worker_13b[0], args.worker_13b[1], force=args.force)
    elif args.only_13a:
        dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
        run_13a_so5(dev, force=args.force)
    elif args.only_13c:
        dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
        run_13c_spiking_and_nmr(dev)
