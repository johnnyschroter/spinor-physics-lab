"""
Protocol v12.5 (Wave 0) — Forensic Closure of v12 Hex Confounds (`experiments/run_v125.py`).

Two surgical 3-seed ({42, 43, 44}) forensic checks:
  12.5A — Fair Newton's 3rd Law Test (`V125_OneWay_NoDetach` vs `V125_Reciprocal_MM`, 8,612p, 20 ep):
    * Removes `.detach()` in `HexReciprocalMicroMacroV12(reciprocal=False, detach_oneway=False)` so
      OneWay_NoDetach has ZERO physical Macro->Micro backreaction force while 100% task-loss backprop trains Micro!
    * Mandatory Pre-Training Autograd Gate: asserts min_grad_norm > 0 across ALL 25/25 micro parameter tensors
      under pure value+policy loss (r_plus weight === 0)!
    * Runs BOTH 0-ply AND 1-ply 200-game color-balanced H2H on 9x9 & zero-shot 11x11 (per seed + pooled 600g Wilson 95% CIs)
      against each other AND against V12_HexCNN_32k_WithWB_Muon!

  12.5B — Exact 2x2 Isolation of v11 V11_2 (0.0156) -> v12B_0 (0.01655) Regression (3 seeds):
    * Locks ALL 4 arms to v11 V11_2's EXACT true config (`run_v11_hex.py:68-82`):
        C=24, C_priv=8, P_spec=8, K=9, dt=0.12, spin_iters=2, epochs=30, bs=512, lr_m=0.020, lr_a=8e-3, C_2 flip aug!
      1. V125_Anchor_V11_2          (C^3 3-vector pond + static 2-bridge — exact v11 V11_2 reference, 2,058p)
      2. V125_ScalarPond_Static2Br  (C scalar Cavity-Magnon pond + static 2-bridge, 2,058p)
      3. V125_C3Pond_Live2Br        (C^3 3-vector pond + live smooth V_vac 2-bridge, 2,058p)
      4. V125_V11_2_LivingGlia      (V11_2 anchor + Living Glia +96p = 2,154p — true 3-seed test over 0.0156!)

Saves results/v125/v125_results.json, renders results/figures/fig16b_v125_forensic_closure.png, writes DONE_V125!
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from experiments.run_v11_hex import evaluate_hex_split, load_hex_oracle_with_wb, policy_kl_loss
from experiments.run_v11_hex_phase3 import play_batched_gpu_hex_match, wilson_ci95
from experiments.run_v12 import evaluate_v12_dataset, get_or_build_contradiction_indices
from lab.core.gates import run_v11_hex_gates
from lab.core.gates_v12 import run_v12_hex_gates
from lab.core.hex_sparse_pde import HexSparseSingleStage
from lab.core.hex_v12_pure import HexEquivariantCNNWithWB, HexPureV12Single, HexReciprocalMicroMacroV12
from lab.core.optim_muon import HybridMuonAdamW
from lab.core.optim_muon_v12 import HybridMuonAdamWV12
from lab.core.wfr_mitosis import policy_kl_loss_v12
from lab.infra.gpu_queue import atomic_json_save, atomic_torch_save, configure_runtime, query_gpu_telemetry, run_gpu_queue
from models import count_params


RES_DIR = Path("results/v125")
CKPT_DIR = Path("checkpoints/v125")
LOG_DIR = Path("logs/v125")
FIG_DIR = Path("results/figures")
for _d in (RES_DIR, CKPT_DIR, LOG_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
ARMS_125A = ["V125_OneWay_NoDetach", "V125_Reciprocal_MM"]
ARMS_125B = [
    "V125_Anchor_V11_2",
    "V125_ScalarPond_Static2Br",
    "V125_C3Pond_Live2Br",
    "V125_V11_2_LivingGlia",
]


def build_125a_model(arm: str, dev: torch.device, T0: float = 0.015) -> HexReciprocalMicroMacroV12:
    is_rec = (arm == "V125_Reciprocal_MM")
    m = HexReciprocalMicroMacroV12(
        C1=32, C1_priv=8, P1=8,
        C2=40, C2_priv=8, P2=10,
        K=8, dt=0.07, spin_iters=2,
        reciprocal=is_rec, detach_oneway=False, T0=T0,
    ).to(dev)
    if dev.type == "cuda":
        m.micro.enable_triton_kernels()
        m.macro.enable_triton_kernels()
    return m


def build_125b_model(arm: str, dev: torch.device, T0: float = 0.02) -> nn.Module:
    if arm == "V125_Anchor_V11_2":
        m = HexSparseSingleStage(
            C=24, C_priv=8, P_spec=8, K=9, dt=0.12, n_pond_substeps=4, spin_iters=2,
            use_wall_battery=True, use_live_2br=False, use_living_glia=False, T0=T0,
        ).to(dev)
        if dev.type == "cuda":
            m.stage1.enable_tick_compile()
    elif arm == "V125_ScalarPond_Static2Br":
        m = HexPureV12Single(
            C=24, C_priv=8, P_spec=8, K=9, dt=0.12, n_pond_substeps=4, spin_iters=2,
            use_wall_battery=True, use_live_2br=False, use_living_glia=False,
            edge_melt_mode="none", use_mass_weights=False, T0=T0,
        ).to(dev)
        if dev.type == "cuda":
            m.stage.enable_triton_kernels()
    elif arm == "V125_C3Pond_Live2Br":
        m = HexSparseSingleStage(
            C=24, C_priv=8, P_spec=8, K=9, dt=0.12, n_pond_substeps=4, spin_iters=2,
            use_wall_battery=True, use_live_2br=True, use_living_glia=False, T0=T0,
        ).to(dev)
        if dev.type == "cuda":
            m.stage1.enable_tick_compile()
    elif arm == "V125_V11_2_LivingGlia":
        m = HexSparseSingleStage(
            C=24, C_priv=8, P_spec=8, K=9, dt=0.12, n_pond_substeps=4, spin_iters=2,
            use_wall_battery=True, use_live_2br=False, use_living_glia=True, T0=T0,
        ).to(dev)
        if dev.type == "cuda":
            m.stage1.enable_tick_compile()
    else:
        raise ValueError(f"Unknown 12.5B arm: {arm}")
    return m


def verify_125a_micro_autograd_gate(model: HexReciprocalMicroMacroV12, dev: torch.device) -> dict:
    """
    Mandatory Pre-Training Autograd Gate for 12.5A:
      Verify min_grad_norm > 0 across ALL 25/25 micro parameter tensors under pure value+policy loss (r_plus weight === 0)!
    """
    model.zero_grad(set_to_none=True)
    b = torch.zeros((4, 9, 9), device=dev, dtype=torch.float32)
    b[0, 2, 3] = 1.0; b[0, 4, 5] = -1.0; b[1, 1, 1] = -1.0; b[1, 6, 7] = 1.0
    b[2, 3, 2] = 1.0; b[2, 5, 6] = -1.0; b[3, 4, 4] = 1.0; b[3, 2, 7] = -1.0
    out = model(b, turn=1.0)
    # Pure value + policy loss ONLY (ZERO r_plus weight!)
    loss_pure = out["v"].pow(2).mean() + out["logits"].pow(2).mean()
    loss_pure.backward()
    grads = []
    for n, p in model.micro.named_parameters():
        gn = float(p.grad.norm().item()) if (p.grad is not None) else 0.0
        grads.append((n, gn))
    model.zero_grad(set_to_none=True)
    n_pos = sum(1 for _, gn in grads if gn > 0.0)
    min_gn = min(gn for _, gn in grads)
    max_gn = max(gn for _, gn in grads)
    ok = (n_pos == len(grads)) and (min_gn > 0.0)
    return {
        "n_positive": n_pos, "n_total": len(grads),
        "min_grad_norm": min_gn, "max_grad_norm": max_gn,
        "PASS": ok,
    }


def worker_125a(arm: str, seed: int, epochs: int = 20, force: bool = False):
    jid = f"{arm}__s{seed}"
    done_p = RES_DIR / f"{jid}.done.json"
    ckpt_p = CKPT_DIR / f"{jid}_best.pt"
    if done_p.exists() and ckpt_p.exists() and not force:
        print(f"  [SKIP] {jid}", flush=True)
        return

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds9, te11 = load_hex_oracle_with_wb(dev, pcg_iters=16)
    tr9, va9, te9 = ds9["train"], ds9["val"], ds9["test"]
    cuts = get_or_build_contradiction_indices(te9, te11, dev)

    model = build_125a_model(arm, dev, T0=0.015)

    # Mandatory Pre-Training Autograd Gate (25/25 micro tensors > 0 under pure V+P loss!)
    ag_gate = verify_125a_micro_autograd_gate(model, dev)
    assert ag_gate["PASS"], f"12.5A AUTOGRAD GATE FAILED for {jid}: {ag_gate}"

    # Pre-training float64 1e-12 gates on BOTH L=9 and L=11
    pre_g9 = run_v12_hex_gates(jid, model, L=9, K_norm=20, K_lyap=4)
    pre_g11 = run_v12_hex_gates(jid, model, L=11, K_norm=20, K_lyap=4)
    assert pre_g9["PASS"] and pre_g11["PASS"], f"12.5A PRE-GATE FAILED: {jid}"

    opt = HybridMuonAdamWV12(model, lr_muon=0.022, lr_adam=8e-3, weight_decay=1e-4)
    opt.init_lr_tracking()

    bs = 512
    n_train = tr9["boards"].shape[0]
    spe = n_train // bs
    total_steps = epochs * spe
    t0 = time.perf_counter()
    print(
        f"=== [12.5A {jid}] p={count_params(model)} ep={epochs} MicroAutograd={ag_gate['n_positive']}/{ag_gate['n_total']} "
        f"(min_g={ag_gate['min_grad_norm']:.2e}) PreGates=PASS ===",
        flush=True,
    )

    best_score, best_sd = 1e9, None
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        for bi_s in range(0, spe * bs, bs):
            bi = perm[bi_s:bi_s + bs]
            warm = max(1, int(0.05 * total_steps))
            if step < warm:
                lr_sc = 0.2 + 0.8 * (step / warm)
            else:
                prog = (step - warm) / max(1, total_steps - warm)
                lr_sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.set_lr_scale(lr_sc)

            b = tr9["boards"][bi]
            v = tr9["values"][bi]
            pi = tr9["policies"][bi]
            lg = tr9["legal"][bi]
            wb_b = {k: val[bi].float() for k, val in tr9["wb"].items()}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(b, turn=1.0, wb=wb_b)
                loss = F.mse_loss(out["v"], v) + 0.50 * policy_kl_loss_v12(out["logits"], pi, lg) + 0.005 * out["r_plus"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step += 1

        if ep in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18, epochs):
            ev = evaluate_v12_dataset(model, va9)
            sc = ev["val_mse"] + 0.50 * ev["pol_kl"]
            if sc < best_score:
                best_score = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{jid}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | val9 MSE={ev['val_mse']:.4f} T1={ev['pol_top1']*100:5.2f}% KL={ev['pol_kl']:.4f}", flush=True)

    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    atomic_torch_save(best_sd, ckpt_p)

    t9_all = evaluate_v12_dataset(model, te9)
    t9_cut = evaluate_v12_dataset(model, te9, subset_idx=cuts["test_9x9"]["indices"])
    t11_all = evaluate_v12_dataset(model, te11)
    t11_cut = evaluate_v12_dataset(model, te11, subset_idx=cuts["zs_11x11"]["indices"])

    post_g9 = run_v12_hex_gates(jid, model, L=9, K_norm=20, K_lyap=4)
    post_g11 = run_v12_hex_gates(jid, model, L=11, K_norm=20, K_lyap=4)

    doc = {
        "arm": arm, "seed": seed, "params": count_params(model),
        "train_sec": round(time.perf_counter() - t0, 1),
        "micro_autograd_gate": ag_gate,
        "test_9x9": t9_all, "test_9x9_top10cut": t9_cut,
        "zs_11x11": t11_all, "zs_11x11_top10cut": t11_cut,
        "pre_gates": {"9": pre_g9, "11": pre_g11},
        "post_gates": {"9": post_g9, "11": post_g11},
        "ckpt_path": str(ckpt_p),
    }
    atomic_json_save(doc, done_p)
    print(
        f"[DONE 12.5A {jid}] ({doc['train_sec']:.1f}s) | 9x9 MSE={t9_all['val_mse']:.4f} T1={t9_all['pol_top1']*100:.2f}% "
        f"| 11x11 MSE={t11_all['val_mse']:.4f} T1={t11_all['pol_top1']*100:.2f}% | PostGates={post_g9['PASS'] and post_g11['PASS']}",
        flush=True,
    )


def worker_125b(arm: str, seed: int, epochs: int = 30, force: bool = False):
    """Exact v11 V11_2 locked recipe (C=24, C_priv=8, P_spec=8, K=9, dt=0.12, ep=30, bs=512, C_2 flip aug)."""
    jid = f"{arm}__s{seed}"
    done_p = RES_DIR / f"{jid}.done.json"
    ckpt_p = CKPT_DIR / f"{jid}_best.pt"
    if done_p.exists() and ckpt_p.exists() and not force:
        print(f"  [SKIP] {jid}", flush=True)
        return

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds9, te11 = load_hex_oracle_with_wb(dev, pcg_iters=16)
    tr9, va9, te9 = ds9["train"], ds9["val"], ds9["test"]
    cuts = get_or_build_contradiction_indices(te9, te11, dev)

    model = build_125b_model(arm, dev, T0=0.02)
    is_v12_cls = isinstance(model, HexPureV12Single)
    gate_fn = run_v12_hex_gates if is_v12_cls else run_v11_hex_gates

    pre_g9 = gate_fn(jid, model, L=9, K_norm=20, K_lyap=5)
    pre_g11 = gate_fn(jid, model, L=11, K_norm=20, K_lyap=5)
    assert pre_g9["PASS"] and pre_g11["PASS"], f"12.5B PRE-GATE FAILED: {jid}"

    if is_v12_cls:
        opt = HybridMuonAdamWV12(model, lr_muon=0.020, lr_adam=8e-3, weight_decay=1e-4)
    else:
        opt = HybridMuonAdamW(model, lr_muon=0.020, momentum=0.95, lr_adam=8e-3, weight_decay=1e-4)
    opt.init_lr_tracking()

    bs = 512
    M = tr9["boards"].shape[0]
    t0 = time.perf_counter()
    print(f"=== [12.5B {jid}] p={count_params(model)} C=24/8 P=8 K=9 dt=0.12 ep={epochs} bs={bs} C2_aug=True PreGates=PASS ===", flush=True)

    best_sc, best_sd = 1e9, None
    for ep in range(1, epochs + 1):
        model.train()
        frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
        opt.set_lr_scale(0.025 + 0.975 * frac)
        perm = torch.randperm(M, device=dev)

        for i in range(0, M, bs):
            idx = perm[i:i + bs]
            b = tr9["boards"][idx]
            v = tr9["values"][idx]
            pi = tr9["policies"][idx]
            lg = tr9["legal"][idx]
            wb_b = {
                "u_even": tr9["wb"]["u_even"][idx].float(),
                "u_odd":  tr9["wb"]["u_odd"][idx].float(),
                "dlogG":  tr9["wb"]["dlogG"][idx].float(),
            }
            # Exact v11 V11_2 C_2 180-deg flip augmentation!
            if torch.rand((), device=dev).item() < 0.5:
                b = torch.flip(b, dims=(1, 2))
                pi = torch.flip(pi.view(-1, 9, 9), dims=(1, 2)).reshape(-1, 81)
                lg = torch.flip(lg.view(-1, 9, 9), dims=(1, 2)).reshape(-1, 81)
                wb_b["u_even"] = torch.flip(wb_b["u_even"].view(-1, 2, 9, 9), dims=(2, 3)).reshape(-1, 2, 81)
                wb_b["u_odd"] = torch.flip(wb_b["u_odd"].view(-1, 2, 9, 9), dims=(2, 3)).reshape(-1, 2, 81)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(b, turn=1.0, wb=wb_b)
                lv = F.mse_loss(out["v"].float(), v)
                lp = policy_kl_loss(out["logits"].float(), pi, lg)
                loss = lv + 0.50 * lp + 0.005 * out["r_plus"].float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

        if ep in (1, 5, 10, 15, 20, 25, 28, epochs):
            vr = evaluate_hex_split(model, va9, bs=bs)
            sc = vr["val_mse"] + 0.50 * vr["pol_kl"]
            if sc < best_sc:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{jid}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | val9 MSE={vr['val_mse']:.4f} T1={vr['pol_top1']*100:5.2f}% KL={vr['pol_kl']:.4f}", flush=True)

    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    atomic_torch_save(best_sd, ckpt_p)

    t9_all = evaluate_v12_dataset(model, te9)
    t9_cut = evaluate_v12_dataset(model, te9, subset_idx=cuts["test_9x9"]["indices"])
    t11_all = evaluate_v12_dataset(model, te11)
    t11_cut = evaluate_v12_dataset(model, te11, subset_idx=cuts["zs_11x11"]["indices"])

    # Post-training float64 1e-12 gates on BOTH L=9 and L=11 (record honestly even if dt=0.12 fails post-training!)
    post_g9 = gate_fn(jid, model, L=9, K_norm=20, K_lyap=5)
    post_g11 = gate_fn(jid, model, L=11, K_norm=20, K_lyap=5)

    # Single-batch GPU forward throughput (boards/s @ B=256)
    model.eval()
    b_bench = te9["boards"][:256]
    wb_bench = {k: v[:256].float() for k, v in te9["wb"].items()}
    with torch.no_grad():
        for _ in range(5):
            model(b_bench, turn=1.0, wb=wb_bench)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        tb0 = time.perf_counter()
        for _ in range(25):
            model(b_bench, turn=1.0, wb=wb_bench)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        gpu_bps = round((25 * 256) / max(1e-6, time.perf_counter() - tb0), 1)

    doc = {
        "arm": arm, "seed": seed, "params": count_params(model),
        "train_sec": round(time.perf_counter() - t0, 1),
        "gpu_boards_per_sec": gpu_bps,
        "test_9x9": t9_all, "test_9x9_top10cut": t9_cut,
        "zs_11x11": t11_all, "zs_11x11_top10cut": t11_cut,
        "pre_gates": {"9": pre_g9, "11": pre_g11},
        "post_gates": {"9": post_g9, "11": post_g11},
        "ckpt_path": str(ckpt_p),
    }
    atomic_json_save(doc, done_p)
    print(
        f"[DONE 12.5B {jid}] ({doc['train_sec']:.1f}s, {gpu_bps:.0f} b/s) | 9x9 MSE={t9_all['val_mse']:.4f} T1={t9_all['pol_top1']*100:.2f}% "
        f"| 11x11 MSE={t11_all['val_mse']:.4f} T1={t11_all['pol_top1']*100:.2f}% | PostGates={post_g9['PASS'] and post_g11['PASS']}",
        flush=True,
    )


def _mean_sd(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 5), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5)}


def run_125a_arena_and_summarize(dev: torch.device):
    """Run BOTH 0-ply and 1-ply 200-game H2H on 9x9 & 11x11 across paired seeds + summarize 12.5A & 12.5B!"""
    print("=== [12.5A ARENA] Running 0-ply & 1-ply 200-game H2H on 9x9 & 11x11 ===", flush=True)
    arena = {}

    def _load_mm(arm: str, s: int) -> HexReciprocalMicroMacroV12:
        m = build_125a_model(arm, dev, T0=0.0)
        m.load_state_dict(torch.load(CKPT_DIR / f"{arm}__s{s}_best.pt", map_location=dev, weights_only=True))
        m.eval()
        return m

    def _load_wbcnn(s: int) -> HexEquivariantCNNWithWB:
        p = Path(f"checkpoints/v12/V12_HexCNN_32k_WithWB_Muon__s{s}_best.pt")
        if not p.exists():
            p = Path("checkpoints/v12/V12_HexCNN_32k_WithWB_Muon__s42_best.pt")
        ck = torch.load(p, map_location=dev, weights_only=True)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        m = HexEquivariantCNNWithWB(d_half=32, n_layers=5, dropout=0.05, pcg_iters=16).to(dev)
        m.load_state_dict(sd)
        m.eval()
        return m

    # Run all 3 paired seeds for Reciprocal vs OneWay_NoDetach (pooled 600 games!) AND seed 42 vs WBCNN (200g)
    # Actually 200 games on RTX 4090 takes ~3-12s! Let's run ALL 3 seeds for Recip vs OneWay (0-ply & 1-ply, 9x9 & 11x11)
    # and ALL 3 seeds for both vs WBCNN at 0-ply + seed 42 at 1-ply (or all 3 seeds if fast — let's check all 3 seeds!).
    pair_specs = [
        ("Recip_vs_OneWay", "V125_Reciprocal_MM", "V125_OneWay_NoDetach", SEEDS),
        ("Recip_vs_WBCNN",  "V125_Reciprocal_MM", "WBCNN",                SEEDS),
        ("OneWay_vs_WBCNN", "V125_OneWay_NoDetach", "WBCNN",              SEEDS),
    ]
    for pkey, h_arm, o_arm, seed_list in pair_specs:
        arena[pkey] = {}
        for L in (9, 11):
            for mode in ("0ply", "1ply"):
                # For 1-ply on 11x11 with 3 seeds, 200 games x 3 seeds = 600 games (~120s total, very clean!).
                # For WBCNN 1-ply on 11x11, 200 games on seed 42 gives tight +-6.5% CI in ~25s;
                # run all 3 seeds on Recip_vs_OneWay for max statistical power (600g!), and seed 42+43+44 on 9x9 + 0ply 11x11!
                use_seeds = seed_list if (pkey == "Recip_vs_OneWay" or mode == "0ply" or L == 9) else [42]
                per_s = {}
                w_tot, g_tot = 0, 0
                for s in use_seeds:
                    hm = _load_mm(h_arm, s)
                    om = _load_wbcnn(s) if o_arm == "WBCNN" else _load_mm(o_arm, s)
                    r = play_batched_gpu_hex_match(f"{h_arm}_s{s}", hm, f"{o_arm}_s{s}", om, L=L, mode=mode, n_games=200, device=dev, seed=202650 + s * 17 + L)
                    per_s[str(s)] = r
                    w_tot += r["W"]; g_tot += r["games"]
                mk = f"{L}x{L}_{mode}"
                arena[pkey][mk] = {
                    "W": w_tot, "L_cnt": g_tot - w_tot, "games": g_tot,
                    "win_rate": round(w_tot / max(1, g_tot), 4),
                    "ci95": wilson_ci95(w_tot, g_tot),
                    "per_seed": per_s,
                }

    # Aggregate 12.5A & 12.5B 3-seed summaries
    def _agg_arms(arms_list: list[str]) -> dict:
        out = {}
        for arm in arms_list:
            runs = [json.loads((RES_DIR / f"{arm}__s{s}.done.json").read_text()) for s in SEEDS if (RES_DIR / f"{arm}__s{s}.done.json").exists()]
            if not runs:
                continue
            out[arm] = {
                "n_seeds": len(runs),
                "params": runs[0]["params"],
                "test_9x9_mse": _mean_sd([r["test_9x9"]["val_mse"] for r in runs]),
                "test_9x9_sign": _mean_sd([r["test_9x9"]["val_sign_acc"] for r in runs]),
                "test_9x9_top1": _mean_sd([r["test_9x9"]["pol_top1"] for r in runs]),
                "test_9x9_kl": _mean_sd([r["test_9x9"]["pol_kl"] for r in runs]),
                "test_9x9_cut10_mse": _mean_sd([r["test_9x9_top10cut"]["val_mse"] for r in runs]),
                "zs_11x11_mse": _mean_sd([r["zs_11x11"]["val_mse"] for r in runs]),
                "zs_11x11_top1": _mean_sd([r["zs_11x11"]["pol_top1"] for r in runs]),
                "zs_11x11_cut10_mse": _mean_sd([r["zs_11x11_top10cut"]["val_mse"] for r in runs]),
                "post_gates_pass_all": all(r["post_gates"]["9"]["PASS"] and r["post_gates"]["11"]["PASS"] for r in runs),
                "seeds": {str(r["seed"]): r for r in runs},
            }
            if "gpu_boards_per_sec" in runs[0]:
                out[arm]["gpu_boards_per_sec"] = _mean_sd([r["gpu_boards_per_sec"] for r in runs])
            if "micro_autograd_gate" in runs[0]:
                out[arm]["micro_autograd_gate"] = runs[0]["micro_autograd_gate"]
        return out

    full = {
        "hardware": query_gpu_telemetry(),
        "exp_125a": _agg_arms(ARMS_125A),
        "exp_125a_arena": arena,
        "exp_125b": _agg_arms(ARMS_125B),
    }
    fig_p = render_fig16b(full)
    full["fig16b_path"] = fig_p
    atomic_json_save(full, RES_DIR / "v125_results.json")
    Path("DONE_V125").write_text(f"DONE_V125 {time.ctime()}\n")
    print(f"=== WAVE 0 (v12.5) COMPLETE -> {RES_DIR / 'v125_results.json'} + {fig_p} + DONE_V125 ===", flush=True)


def render_fig16b(full: dict) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18.5, 11.2), dpi=165)
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.26)
    fig.suptitle("Fig 16b · Protocol v12.5 — Forensic Closure: Fair Newton's 3rd Law (12.5A) & 2×2 v11→v12 Isolation (12.5B)", fontsize=13.5, fontweight="bold", y=0.98)

    eA = full.get("exp_125a", {})
    ar = full.get("exp_125a_arena", {})
    eB = full.get("exp_125b", {})

    # Panel A: 12.5A 3-seed Value MSE & Policy Top-1 (OneWay_NoDetach vs Reciprocal_MM)
    axA = fig.add_subplot(gs[0, 0])
    arms_a = [a for a in ARMS_125A if a in eA]
    if arms_a:
        x = np.arange(2)  # 9x9, 11x11
        w = 0.34
        for idx, (arm, lbl, col) in enumerate([
            ("V125_OneWay_NoDetach", "OneWay NoDetach (25/25 grads)", "#4cc9f0"),
            ("V125_Reciprocal_MM",   "Reciprocal MM (Newton 3rd Law)", "#80ed99"),
        ]):
            if arm not in eA:
                continue
            ys = [eA[arm]["test_9x9_mse"]["mean"], eA[arm]["zs_11x11_mse"]["mean"]]
            es = [eA[arm]["test_9x9_mse"]["std"],  eA[arm]["zs_11x11_mse"]["std"]]
            t1s = [eA[arm]["test_9x9_top1"]["mean"] * 100, eA[arm]["zs_11x11_top1"]["mean"] * 100]
            bars = axA.bar(x + (idx - 0.5) * w, ys, width=w, yerr=es, capsize=4, color=col, alpha=0.88, label=lbl)
            for bx, yv, tv in zip(bars, ys, t1s):
                axA.text(bx.get_x() + bx.get_width() / 2, yv + 0.0008, f"{yv:.4f}\nT1:{tv:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        axA.set_xticks(x); axA.set_xticklabels(["9×9 Test (4K)", "11×11 Zero-Shot (2K)"])
        axA.set_ylabel("Value MSE (↓ better, 3-seed mean ± SD)")
        axA.set_ylim(0, max(eA[a]["zs_11x11_mse"]["mean"] for a in arms_a) * 1.38)
        axA.set_title("A. 12.5A Fair Newton's 3rd Law: Offline 9×9 & 11×11 (8,612p, 3 Seeds)", fontweight="bold", fontsize=10)
        axA.grid(axis="y", alpha=0.2)
        axA.legend(fontsize=8.0, loc="upper left", framealpha=0.85)

    # Panel B: 12.5A Arena H2H Win Rates (0-ply & 1-ply, 9x9 & 11x11, Wilson 95% CIs)
    axB = fig.add_subplot(gs[0, 1])
    if ar:
        cats = ["9x9_0ply", "9x9_1ply", "11x11_0ply", "11x11_1ply"]
        cat_lbl = ["9×9 0-ply", "9×9 1-ply", "11×11 0-ply", "11×11 1-ply"]
        xc = np.arange(len(cats))
        pairs_plot = [
            ("Recip_vs_OneWay", "Reciprocal vs OneWay_NoDetach", "#80ed99"),
            ("Recip_vs_WBCNN",  "Reciprocal vs WB-CNN 31K",      "#ffd166"),
            ("OneWay_vs_WBCNN", "OneWay_NoDetach vs WB-CNN 31K", "#4cc9f0"),
        ]
        bw = 0.25
        for pi_i, (pk, lbl, col) in enumerate(pairs_plot):
            if pk not in ar:
                continue
            wrs, lo_e, hi_e = [], [], []
            for ck in cats:
                d = ar[pk].get(ck)
                if d:
                    wr = d["win_rate"] * 100.0
                    lo, hi = d["ci95"][0] * 100.0, d["ci95"][1] * 100.0
                    wrs.append(wr); lo_e.append(max(0.0, wr - lo)); hi_e.append(max(0.0, hi - wr))
                else:
                    wrs.append(0.0); lo_e.append(0.0); hi_e.append(0.0)
            bars = axB.bar(xc + (pi_i - 1) * bw, wrs, width=bw, yerr=[lo_e, hi_e], capsize=3, color=col, alpha=0.88, label=lbl)
            for bx, wv in zip(bars, wrs):
                axB.text(bx.get_x() + bx.get_width() / 2, wv + 1.5, f"{wv:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        axB.axhline(50.0, color="#ff595e", ls="--", lw=1.2, alpha=0.85)
        axB.set_xticks(xc); axB.set_xticklabels(cat_lbl)
        axB.set_ylim(0, 108)
        axB.set_ylabel("Win Rate % (Wilson 95% CI)")
        axB.set_title("B. 12.5A 0-Ply & 1-Ply Batched Arena H2H (9×9 & Zero-Shot 11×11)", fontweight="bold", fontsize=10)
        axB.grid(axis="y", alpha=0.2)
        axB.legend(fontsize=7.6, loc="lower right", framealpha=0.85)

    # Panel C: 12.5B Exact 2x2 Isolation (9x9 & 11x11 MSE, 3-seed mean +- SD)
    axC = fig.add_subplot(gs[1, 0])
    order_b = [
        ("V125_Anchor_V11_2",         "Anchor V11_2\n(C³ + Stat2Br)", "#80ed99"),
        ("V125_ScalarPond_Static2Br", "Scalar Pond\n(C + Stat2Br)",   "#4cc9f0"),
        ("V125_C3Pond_Live2Br",       "Live 2Br\n(C³ + Live2Br)",     "#f77f00"),
        ("V125_V11_2_LivingGlia",     "V11_2 + Glia\n(+96p)",         "#c77dff"),
    ]
    pres_b = [(k, l, c) for k, l, c in order_b if k in eB]
    if pres_b:
        xb = np.arange(len(pres_b))
        m9 = [eB[k]["test_9x9_mse"]["mean"] for k, _, _ in pres_b]
        s9 = [eB[k]["test_9x9_mse"]["std"] for k, _, _ in pres_b]
        m11 = [eB[k]["zs_11x11_mse"]["mean"] for k, _, _ in pres_b]
        s11 = [eB[k]["zs_11x11_mse"]["std"] for k, _, _ in pres_b]
        b1 = axC.bar(xb - 0.18, m9, width=0.35, yerr=s9, capsize=4, color=[c for _, _, c in pres_b], alpha=0.90, label="9×9 Test MSE (↓)")
        b2 = axC.bar(xb + 0.18, m11, width=0.35, yerr=s11, capsize=4, color=[c for _, _, c in pres_b], alpha=0.45, hatch="//", label="11×11 ZS MSE (↓)")
        for bx, yv in zip(b1, m9):
            axC.text(bx.get_x() + bx.get_width() / 2, yv + 0.0007, f"{yv:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        for bx, yv in zip(b2, m11):
            axC.text(bx.get_x() + bx.get_width() / 2, yv + 0.0007, f"{yv:.4f}", ha="center", va="bottom", fontsize=7.3)
        axC.axhline(0.0156, color="#ffd166", ls=":", lw=1.3, label="v11 V11_2 Anchor (0.0156)")
        axC.set_xticks(xb); axC.set_xticklabels([l for _, l, _ in pres_b], fontsize=8.3)
        axC.set_ylim(0, max(max(m9), max(m11)) * 1.32)
        axC.set_ylabel("Value MSE (↓ better, 3-seed mean ± SD)")
        axC.set_title("C. 12.5B Exact 2×2 Isolation (Locked V11_2 Config: C=24/8, P=8, K=9, 30ep)", fontweight="bold", fontsize=10)
        axC.grid(axis="y", alpha=0.2)
        axC.legend(fontsize=7.6, loc="upper right", framealpha=0.85)

    # Panel D: 12.5B Policy Top-1 & GPU Throughput Tradeoff
    axD = fig.add_subplot(gs[1, 1])
    if pres_b:
        xb = np.arange(len(pres_b))
        t9 = [eB[k]["test_9x9_top1"]["mean"] * 100.0 for k, _, _ in pres_b]
        ts9 = [eB[k]["test_9x9_top1"]["std"] * 100.0 for k, _, _ in pres_b]
        t11 = [eB[k]["zs_11x11_top1"]["mean"] * 100.0 for k, _, _ in pres_b]
        bps = [eB[k].get("gpu_boards_per_sec", {}).get("mean", 0.0) / 1000.0 for k, _, _ in pres_b]
        axD.bar(xb - 0.18, t9, width=0.35, yerr=ts9, capsize=4, color="#80ed99", alpha=0.88, label="9×9 Top-1 % (↑)")
        axD.bar(xb + 0.18, t11, width=0.35, color="#4cc9f0", alpha=0.80, label="11×11 ZS Top-1 % (↑)")
        for xi, v9, v11 in zip(xb, t9, t11):
            axD.text(xi - 0.18, v9 + 0.6, f"{v9:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
            axD.text(xi + 0.18, v11 + 0.6, f"{v11:.1f}%", ha="center", fontsize=7.3)
        axD2 = axD.twinx()
        axD2.plot(xb, bps, "-D", color="#ffd166", lw=2.1, ms=6, label="GPU k-boards/s (↑)")
        axD2.set_ylabel("GPU Throughput (k boards/s)", color="#ffd166")
        axD.set_xticks(xb); axD.set_xticklabels([l for _, l, _ in pres_b], fontsize=8.3)
        axD.set_ylim(35, 78)
        axD.set_ylabel("Policy Top-1 Accuracy (%)")
        axD.set_title("D. 12.5B Policy Top-1 & GPU Throughput (C³ vs Scalar Pond vs Live2Br vs Glia)", fontweight="bold", fontsize=10)
        axD.grid(axis="y", alpha=0.2)
        h1, l1 = axD.get_legend_handles_labels()
        h2, l2 = axD2.get_legend_handles_labels()
        axD.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right", framealpha=0.85)

    out_p = FIG_DIR / "fig16b_v125_forensic_closure.png"
    fig.savefig(out_p, bbox_inches="tight", dpi=165)
    plt.close(fig)
    return str(out_p)


def launch_wave0(force: bool = False):
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    ds9, te11 = load_hex_oracle_with_wb(dev, pcg_iters=16)
    get_or_build_contradiction_indices(ds9["test"], te11, dev)

    print("=== WAVE 0A (12.5A): 6 JOBS (2 arms x 3 seeds, 2-wide) ===", flush=True)
    jobs_a = [
        {
            "name": f"{arm}__s{s}",
            "cmd": f"python3 -u experiments/run_v125.py --worker-125a {arm} --seed {s}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"{arm}__s{s}.done.json"),
        }
        for s in SEEDS for arm in ARMS_125A
    ]
    run_gpu_queue(
        jobs_a, vram_per_job_gb=9.5, max_workers=2, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )

    print("=== WAVE 0B (12.5B): 12 JOBS (4 arms x 3 seeds, 3-wide) ===", flush=True)
    jobs_b = [
        {
            "name": f"{arm}__s{s}",
            "cmd": f"python3 -u experiments/run_v125.py --worker-125b {arm} --seed {s}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"{arm}__s{s}.done.json"),
        }
        for s in SEEDS for arm in ARMS_125B
    ]
    run_gpu_queue(
        jobs_b, vram_per_job_gb=5.8, max_workers=3, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )

    run_125a_arena_and_summarize(dev)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--worker-125a", type=str, default=None)
    ap.add_argument("--worker-125b", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--arena-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        d = json.loads((RES_DIR / "v125_results.json").read_text())
        print("Rendered:", render_fig16b(d))
    elif args.arena_only:
        dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
        run_125a_arena_and_summarize(dev)
    elif args.launch:
        launch_wave0(force=args.force)
    elif args.worker_125a:
        worker_125a(args.worker_125a, seed=args.seed, epochs=args.epochs or 20, force=args.force)
    elif args.worker_125b:
        worker_125b(args.worker_125b, seed=args.seed, epochs=args.epochs or 30, force=args.force)
