"""
Protocol v8.5 Experiment Runner — Paper Field Physics Lock-In + Fair Muon CNNs + Probes A & B + Fig 12.

Usage:
  python3 -u experiments/run_v85.py --profile
  python3 -u experiments/run_v85.py --worker <JOB_NAME>
  python3 -u experiments/run_v85.py --launch-all [--force]
  python3 -u experiments/run_v85.py --finalize
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from lab.infra.gpu_queue import atomic_json_save, atomic_torch_save, configure_runtime, run_gpu_queue, query_gpu_telemetry
from lab.infra.profiler import benchmark_callable, benchmark_complex_wave_solvers, save_profile_section
from lab.core.optim_muon import HybridMuonAdamW
from lab.core.pond_fields import PurePhysicsBoardV85
from lab.core.gates import run_v85_board_gates
from lab.tasks.othello import (
    D4LoopedCNNMuon,
    eval_othello_full,
    eval_othello_stratified_v85,
    load_othello_gpu,
    play_othello_worldtube_match,
)
from lab.tasks.hex import (
    HexLoopedCNNMuon,
    play_hex_worldtube_match,
)

# Existing verified C++/GPU utilities & loaders
from models import count_params
from models_v5 import ContinuumSpinorV5
from fast_physics_accel import FastPurePhysicsOthelloV7
from models_hex_v7 import HexLoopedCNN
from run_e7 import OthelloEngine
from run_v7_stage2_hex import load_hex_perc_bin, slice_perc, eval_e19a, HexEngine, HexRandomPlayer
from run_v8_hex import load_hex_full_bin, slice_hex_full, eval_hex_full
from batched_arena import BatchedOthelloAgent, BatchedHexAgent, play_othello_match_batched, play_hex_match_batched
from train_eval import masked_policy_kl_loss


RES_DIR = Path("results/v85")
CKPT_DIR = Path("checkpoints/v85")
FIG_DIR = Path("results/figures")
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _get_complex_solver() -> str:
    p = Path("results/gpu_profile.json")
    if p.exists():
        try:
            d = json.loads(p.read_text())
            w = d.get("complex_wave_solver", {}).get("winner")
            if w in ("real_schur_chol", "complex_solve"):
                return w
        except Exception:
            pass
    return "real_schur_chol"


# ============================================================
# 1. Exact Protocol v8.5 Job Manifest (19 Models: 7 Othello + 12 Hex)
# ============================================================

V85_JOBS = {
    # --- Othello (6x6 -> 8x8, Domain-Blind 0 WG, K in {4,6,8,10}, 40 ep, Muon2D+AdamW1D) ---
    "Oth_V85_0_CleanFix":       dict(task="othello", arch="phys", domain="othello", pond_mode="spin_cond",     disable_precess=False, thermal_mode="linear", T0=0.03),
    "Oth_V85_0_NoTherm":        dict(task="othello", arch="phys", domain="othello", pond_mode="spin_cond",     disable_precess=False, thermal_mode="none",   T0=0.0),
    "Oth_V85_0_NoPrecess":      dict(task="othello", arch="phys", domain="othello", pond_mode="spin_cond",     disable_precess=True,  thermal_mode="none",   T0=0.0),
    "Oth_V85_1_MeissnerPair":   dict(task="othello", arch="phys", domain="othello", pond_mode="meissner_pair", disable_precess=False, thermal_mode="linear", T0=0.03),
    "Oth_V85_2_WK_Nonlocal":    dict(task="othello", arch="phys", domain="othello", pond_mode="wk_nonlocal",   disable_precess=False, thermal_mode="linear", T0=0.03),
    "Oth_V85_3_ComplexWave":    dict(task="othello", arch="phys", domain="othello", pond_mode="complex_wave",  disable_precess=False, thermal_mode="linear", T0=0.03),
    "Oth_D4CNN_30k_Muon":       dict(task="othello", arch="cnn",  domain="othello", d_half=44, ff_half=78, dropout=0.1),

    # --- Hex E19a Percolation & Bridges (5x5 -> 7x7 -> 9x9, K in {4,6,8,10}, 35 ep, Muon2D+AdamW1D) ---
    "HexE19a_V85_0_CleanFix":     dict(task="hex_e19a", arch="phys", domain="hex", pond_mode="spin_cond",     disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19a_V85_0_NoPrecess":    dict(task="hex_e19a", arch="phys", domain="hex", pond_mode="spin_cond",     disable_precess=True,  thermal_mode="none",   T0=0.0),
    "HexE19a_V85_1_MeissnerPair": dict(task="hex_e19a", arch="phys", domain="hex", pond_mode="meissner_pair", disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19a_V85_2_WK_Nonlocal":  dict(task="hex_e19a", arch="phys", domain="hex", pond_mode="wk_nonlocal",   disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19a_V85_3_ComplexWave":  dict(task="hex_e19a", arch="phys", domain="hex", pond_mode="complex_wave",  disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19a_CNN_30k_Muon":       dict(task="hex_e19a", arch="cnn",  domain="hex", d_half=46, ff_half=82, dropout=0.1),

    # --- Hex E19b Full-Range (5x5 24k -> 7x7 2.5k, K in {4,6,8,10}, 40 ep, Muon2D+AdamW1D) ---
    "HexE19b_V85_0_CleanFix":     dict(task="hex_e19b", arch="phys", domain="hex", pond_mode="spin_cond",     disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19b_V85_0_NoPrecess":    dict(task="hex_e19b", arch="phys", domain="hex", pond_mode="spin_cond",     disable_precess=True,  thermal_mode="none",   T0=0.0),
    "HexE19b_V85_1_MeissnerPair": dict(task="hex_e19b", arch="phys", domain="hex", pond_mode="meissner_pair", disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19b_V85_2_WK_Nonlocal":  dict(task="hex_e19b", arch="phys", domain="hex", pond_mode="wk_nonlocal",   disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19b_V85_3_ComplexWave":  dict(task="hex_e19b", arch="phys", domain="hex", pond_mode="complex_wave",  disable_precess=False, thermal_mode="linear", T0=0.03),
    "HexE19b_CNN_30k_Muon":       dict(task="hex_e19b", arch="cnn",  domain="hex", d_half=46, ff_half=82, dropout=0.1),
}


def build_v85_model(name: str, device: torch.device, compile_cuda: bool = True):
    sp = V85_JOBS[name]
    if sp["arch"] == "phys":
        m = PurePhysicsBoardV85(
            domain=sp["domain"], pond_mode=sp["pond_mode"],
            C=16, C_priv=4, P_spec=8, dt=0.12, spin_iters=4,
            disable_precess=sp["disable_precess"], use_battery=True, use_bb=True,
            thermal_mode=sp["thermal_mode"], T0=sp["T0"],
            complex_solver=_get_complex_solver(),
        ).to(device)
        if compile_cuda and device.type == "cuda":
            m.enable_compile(mode="default")
        return m, sp
    if sp["domain"] == "othello":
        m = D4LoopedCNNMuon(d_half=sp["d_half"], ff_half=sp["ff_half"], dropout=sp["dropout"]).to(device)
        return m, sp
    m = HexLoopedCNNMuon(d_half=sp["d_half"], ff_half=sp["ff_half"], dropout=sp["dropout"]).to(device)
    return m, sp


def run_cnn_sym_gate(name: str, model: torch.nn.Module, domain: str, L: int) -> dict:
    m64 = copy.deepcopy(model).cpu().double().eval()
    g = torch.Generator().manual_seed(123 + L)
    b = torch.randint(-1, 2, (3, L, L), generator=g, dtype=torch.float64)
    with torch.no_grad():
        v0, lg0 = m64(b, K=6, turn=1.0)
        lg0_2d = lg0.view(3, L, L)
        if domain == "othello":
            d4 = 0.0
            for k in range(4):
                for fl in (False, True):
                    bt = torch.rot90(b, k=k, dims=(1, 2))
                    if fl: bt = torch.flip(bt, dims=(2,))
                    vt, lgt = m64(bt, K=6, turn=1.0)
                    lgi = lgt.view(3, L, L)
                    if fl: lgi = torch.flip(lgi, dims=(2,))
                    lgi = torch.rot90(lgi, k=-k, dims=(1, 2))
                    d4 = max(d4, float((vt - v0).abs().max()), float((lgi - lg0_2d).abs().max()))
            vz, lgz = m64(-b, K=6, turn=-1.0)
            z2 = max(float((vz + v0).abs().max()), float((lgz - lg0).abs().max()))
            return {"model": name, "L": L, "d4_max": d4, "z2_max": z2, "PASS": (d4 < 1e-12 and z2 < 1e-12)}
        vc, lgc = m64(torch.rot90(b, 2, (1, 2)), K=6, turn=1.0)
        c2 = max(float((vc - v0).abs().max()), float((torch.rot90(lgc.view(3, L, L), 2, (1, 2)) - lg0_2d).abs().max()))
        vz, lgz = m64(-b.transpose(1, 2), K=6, turn=-1.0)
        z2t = max(float((vz + v0).abs().max()), float((lgz.view(3, L, L).transpose(1, 2) - lg0_2d).abs().max()))
        return {"model": name, "L": L, "c2_max": c2, "z2t_max": z2t, "PASS": (c2 < 1e-12 and z2t < 1e-12)}


# ============================================================
# 2. Pre-Flight Hardware & Solver Micro-Benchmark
# ============================================================

def run_v85_preflight(device: torch.device):
    print("=== PROTOCOL v8.5 PRE-FLIGHT GPU PROFILER ===", flush=True)
    cw = benchmark_complex_wave_solvers(device, P=8, B=512, N=36)
    print(f"  [ComplexWave Solver] complex_solve={cw['complex_solve']['ms_per_step']}ms vs real_schur_chol={cw['real_schur_chol']['ms_per_step']}ms | diff={cw['max_parity_diff']:.2e} | winner={cw['winner']}", flush=True)
    save_profile_section("complex_wave_solver", cw)

    prof = {}
    for nm in ("Oth_V85_0_CleanFix", "Oth_V85_1_MeissnerPair", "Oth_V85_3_ComplexWave"):
        torch.manual_seed(0)
        m, _ = build_v85_model(nm, device, compile_cuda=False)
        b = torch.randint(-1, 2, (512, 6, 6), device=device, dtype=torch.float32)

        def step():
            outs, _, _ = m.forward_trajectory(b, K_max=10, K_readouts=(4, 6, 8, 10), turn=1.0)
            loss = sum((r["v"] ** 2).mean() + (r["logits"] ** 2).mean() for r in outs.values())
            loss.backward()
            m.zero_grad(set_to_none=True)

        e_res = benchmark_callable(step, warmup=2, iters=4)
        m.enable_compile(mode="default")
        c_res = benchmark_callable(step, warmup=1, iters=4)
        prof[nm] = {
            "eager_ms": e_res["ms_per_step"],
            "compiled_ms": c_res["ms_per_step"],
            "warmup_sec": c_res["warmup_sec"],
            "boards_per_sec": round(512.0 / (c_res["ms_per_step"] / 1000.0), 1),
            "peak_vram_gb": c_res["peak_vram_gb"],
            "gpu_util_pct": c_res["gpu_util_pct"],
        }
        print(f"  [{nm:<24}] eager={e_res['ms_per_step']:.1f}ms -> compiled={c_res['ms_per_step']:.1f}ms ({prof[nm]['boards_per_sec']:.0f} b/s) | VRAM={c_res['peak_vram_gb']:.2f}GB | GPU={c_res['gpu_util_pct']}%", flush=True)
        del m
        torch.cuda.empty_cache()
    save_profile_section("v85_models", prof)


# ============================================================
# 3. Single-Model Training Worker (Atomic Checkpointing + Resume!)
# ============================================================

def train_worker(name: str, device: torch.device, force: bool = False):
    done_p = RES_DIR / f"{name}.done.json"
    ckpt_p = CKPT_DIR / f"{name}_best.pt"
    if (not force) and done_p.exists() and ckpt_p.exists():
        print(f"  [SKIP DONE] {name}", flush=True)
        return

    sp = V85_JOBS[name]
    task = sp["task"]
    is_phys = (sp["arch"] == "phys")
    torch.manual_seed(42); np.random.seed(42)
    model, _ = build_v85_model(name, device, compile_cuda=is_phys)
    n_params = count_params(model)
    init_phys = model.physical_constants_report() if is_phys else {}

    k_train = (4, 6, 8, 10)
    K_max = max(k_train)
    if is_phys:
        opt = HybridMuonAdamW(model, lr_muon=0.02, momentum=0.95, lr_adam=8e-3, weight_decay=1e-4)
    else:
        opt = HybridMuonAdamW(model, lr_muon=0.015, momentum=0.95, lr_adam=3e-3, weight_decay=1e-4)
    opt.init_lr_tracking()

    if task == "othello":
        epochs = 40
        tr, va, t6, t8 = load_othello_gpu(device)
        M = tr["boards"].shape[0]
        best_val, best_ep, best_sd = 1e9, 0, None
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.025 + 0.975 * frac)
            perm = torch.randperm(M, device=device)
            for i in range(0, M, 512):
                idx = perm[i:i + 512]
                opt.zero_grad(set_to_none=True)
                outs, _, _ = model.forward_trajectory(tr["boards"][idx], K_max=K_max, K_readouts=k_train, turn=1.0)
                loss = 0.0
                for k in k_train:
                    r = outs[k]
                    loss = loss + F.mse_loss(r["v"], tr["values"][idx]) + 0.15 * masked_policy_kl_loss(r["logits"], tr["move_vals"][idx], tr["legal"][idx])
                loss = loss / float(len(k_train))
                if is_phys:
                    loss = loss + 0.01 * (outs[K_max]["res_norm"] ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            if ep in (10, 20, 28, 34, 38, epochs):
                vc = eval_othello_full(model, va, ks=k_train)
                eb = min(vc[str(k)]["mse"] for k in k_train)
                if eb < best_val:
                    best_val, best_ep = eb, ep
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        # STRICT K_eval = K_val locking!
        val_c = eval_othello_full(model, va, ks=k_train)
        K_val = min(k_train, key=lambda k: val_c[str(k)]["mse"])
        eval_ks = (1, 2, 4, 6, 8, 10, 12, 20, 60)
        c6 = eval_othello_full(model, t6, ks=eval_ks)
        c8 = eval_othello_full(model, t8, ks=eval_ks)
        s6 = eval_othello_stratified_v85(model, t6, K=K_val)
        s8 = eval_othello_stratified_v85(model, t8, K=K_val)

        cpu_m, _ = build_v85_model(name, torch.device("cpu"), compile_cuda=False)
        cpu_m.load_state_dict(best_sd)
        if is_phys:
            gates = {str(L): run_v85_board_gates(name, cpu_m, L=L) for L in (6, 8)}
            phys = model.physical_constants_report()
        else:
            gates = {str(L): run_cnn_sym_gate(name, cpu_m, "othello", L) for L in (6, 8)}
            phys = {}

        res = {
            "name": name, "spec": sp, "params": n_params, "train_sec": round(train_sec, 1),
            "best_epoch": best_ep, "best_val_mse": round(best_val, 5), "K_val": K_val,
            "val_curve": val_c, "curve6": c6, "curve8": c8,
            "strat6": s6, "strat8": s8,
            "init_phys": init_phys, "phys": phys, "post_gates": gates,
        }
        atomic_json_save(res, done_p)
        gok = all(g["PASS"] for g in gates.values())
        k_s = str(K_val)
        print(
            f"[{name:<24}] p={n_params:5d} ({train_sec:5.1f}s) K_val={K_val:2d} | "
            f"6x6={c6[k_s]['mse']:.4f} T1={c6[k_s]['top1_acc']*100:5.2f}% K20={c6['20']['mse']:.4f} K60={c6['60']['mse']:.4f} | "
            f"8x8@Kval={c8[k_s]['mse']:.4f} Sgn={c8[k_s]['sign_acc']*100:5.2f}% T1={c8[k_s]['top1_acc']*100:5.2f}% Early={s8['early_occ_le24']['mse']:.4f} | G={'PASS' if gok else 'FAIL'}",
            flush=True,
        )

    elif task == "hex_e19a":
        epochs = 35
        d5 = load_hex_perc_bin("data/hex_perc_5x5.bin", device)
        d7 = load_hex_perc_bin("data/hex_perc_7x7.bin", device)
        d9 = load_hex_perc_bin("data/hex_perc_9x9.bin", device)
        tr5, va5, te5 = slice_perc(d5, slice(0, 18000)), slice_perc(d5, slice(18000, 21000)), slice_perc(d5, slice(21000, 24000))
        Mc = tr5["b_conn"].shape[0]
        pw = torch.tensor(3.0, device=device)
        best_sc, best_sd = -1.0, None
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.025 + 0.975 * frac)
            pc, pb = torch.randperm(Mc, device=device), torch.randperm(Mc, device=device)
            for i in range(0, Mc, 512):
                ic, ib = pc[i:i + 512], pb[i:i + 512]
                opt.zero_grad(set_to_none=True)
                oc, _, _ = model.forward_trajectory(tr5["b_conn"][ic], K_max=K_max, K_readouts=k_train, turn=0.0)
                lc = sum(F.mse_loss(oc[k]["v"], tr5["y_conn"][ic]) for k in k_train) / len(k_train)
                ob, _, _ = model.forward_trajectory(tr5["b_br"][ib], K_max=K_max, K_readouts=k_train, turn=0.0)
                em, yb, yw = tr5["emp_br"][ib], tr5["y_B"][ib], tr5["y_W"][ib]
                lb = sum(
                    0.5 * (
                        F.binary_cross_entropy_with_logits(ob[k]["logit_B"][em], yb[em], pos_weight=pw)
                        + F.binary_cross_entropy_with_logits(ob[k]["logit_W"][em], yw[em], pos_weight=pw)
                    )
                    for k in k_train
                ) / len(k_train)
                loss = lc + 0.6 * lb + (0.01 * (oc[K_max]["res_norm"] ** 2) if is_phys else 0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            if ep in (15, 25, 30, epochs):
                vr = eval_e19a(model, va5, ks=k_train)
                sc = max(0.5 * (vr[str(k)]["conn_acc"] + vr[str(k)]["bridge_f1"]) for k in k_train)
                if sc > best_sc:
                    best_sc = sc
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        vr = eval_e19a(model, va5, ks=k_train)
        K_val = max(k_train, key=lambda k: 0.5 * (vr[str(k)]["conn_acc"] + vr[str(k)]["bridge_f1"]))
        r5 = eval_e19a(model, te5, ks=(4, 6, 8, 10, 12))
        r7 = eval_e19a(model, d7, ks=(4, 6, 8, 10, 12, 16))
        r9 = eval_e19a(model, d9, ks=(4, 6, 8, 10, 12, 16))

        cpu_m, _ = build_v85_model(name, torch.device("cpu"), compile_cuda=False)
        cpu_m.load_state_dict(best_sd)
        gates = {str(L): (run_v85_board_gates(name, cpu_m, L) if is_phys else run_cnn_sym_gate(name, cpu_m, "hex", L)) for L in (5, 7, 9)}
        phys = model.physical_constants_report() if is_phys else {}
        res = {
            "name": name, "spec": sp, "params": n_params, "train_sec": round(train_sec, 1),
            "K_val": K_val, "val5": vr, "test5": r5, "test7": r7, "test9": r9,
            "init_phys": init_phys, "phys": phys, "post_gates": gates,
        }
        atomic_json_save(res, done_p)
        k_s = str(K_val)
        gok = all(g["PASS"] for g in gates.values())
        print(
            f"[{name:<26}] p={n_params:5d} ({train_sec:5.1f}s) K_val={K_val:2d} | "
            f"5x5={r5[k_s]['conn_acc']*100:5.2f}%/F1={r5[k_s]['bridge_f1']*100:5.2f}% | "
            f"7x7@Kv={r7[k_s]['conn_acc']*100:5.2f}%/F1={r7[k_s]['bridge_f1']*100:5.2f}% | "
            f"9x9@Kv={r9[k_s]['conn_acc']*100:5.2f}%/F1={r9[k_s]['bridge_f1']*100:5.2f}% | G={'PASS' if gok else 'FAIL'}",
            flush=True,
        )

    elif task == "hex_e19b":
        epochs = 40
        d5 = load_hex_full_bin("data/hex_full_5x5.bin", device)
        d7 = load_hex_full_bin("data/hex_full_7x7.bin", device)
        tr5 = slice_hex_full(d5, slice(0, 17000))
        va5 = slice_hex_full(d5, slice(17000, 20500))
        te5 = slice_hex_full(d5, slice(20500, 24000))
        M = tr5["boards"].shape[0]
        best_val, best_sd = 1e9, None
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.025 + 0.975 * frac)
            perm = torch.randperm(M, device=device)
            for i in range(0, M, 512):
                idx = perm[i:i + 512]
                opt.zero_grad(set_to_none=True)
                o, _, _ = model.forward_trajectory(tr5["boards"][idx], K_max=K_max, K_readouts=k_train, turn=1.0)
                loss = sum(
                    F.mse_loss(o[k]["v"], tr5["values"][idx]) + 0.20 * masked_policy_kl_loss(o[k]["logits"], tr5["mvals"][idx], tr5["legal"][idx])
                    for k in k_train
                ) / float(len(k_train))
                if is_phys:
                    loss = loss + 0.01 * (o[K_max]["res_norm"] ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            if ep in (15, 25, 32, 37, epochs):
                vr = eval_hex_full(model, va5, ks=k_train)
                eb = min(vr[str(k)]["val_mse"] for k in k_train)
                if eb < best_val:
                    best_val = eb
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        vr = eval_hex_full(model, va5, ks=k_train)
        K_val = min(k_train, key=lambda k: vr[str(k)]["val_mse"])
        t5 = eval_hex_full(model, te5, ks=(4, 6, 8, 10, 12, 20))
        t7 = eval_hex_full(model, d7, ks=(4, 6, 8, 10, 12, 20))

        cpu_m, _ = build_v85_model(name, torch.device("cpu"), compile_cuda=False)
        cpu_m.load_state_dict(best_sd)
        gates = {str(L): (run_v85_board_gates(name, cpu_m, L) if is_phys else run_cnn_sym_gate(name, cpu_m, "hex", L)) for L in (5, 7, 9)}
        phys = model.physical_constants_report() if is_phys else {}
        res = {
            "name": name, "spec": sp, "params": n_params, "train_sec": round(train_sec, 1),
            "best_val_mse": round(best_val, 5), "K_val": K_val,
            "val5": vr, "test5": t5, "test7": t7,
            "init_phys": init_phys, "phys": phys, "post_gates": gates,
        }
        atomic_json_save(res, done_p)
        k_s = str(K_val)
        gok = all(g["PASS"] for g in gates.values())
        print(
            f"[{name:<26}] p={n_params:5d} ({train_sec:5.1f}s) K_val={K_val:2d} | "
            f"5x5@Kv={t5[k_s]['val_acc']*100:5.2f}% MSE={t5[k_s]['val_mse']:.4f} T1={t5[k_s]['top1_acc']*100:5.2f}% | "
            f"7x7@Kv={t7[k_s]['val_acc']*100:5.2f}% MSE={t7[k_s]['val_mse']:.4f} T1={t7[k_s]['top1_acc']*100:5.2f}% | G={'PASS' if gok else 'FAIL'}",
            flush=True,
        )


# ============================================================
# 4. Attractor Diagnostics, Probe A (Phi_coh + Worldtube), Probe B (Schwinger Adjoint), Boss Fights & Fig 12
# ============================================================

@torch.no_grad()
def eval_attractor_and_probe_a1(model: PurePhysicsBoardV85, sp6: dict, sp8: dict, eps: float = 1e-3, n_boards: int = 256) -> dict:
    """Measure E(k) for k=1..60, kick-recovery lambda (4->10, 6->16, 10->20), AND Probe A1 Phi_coh vs sin_theta on 8x8!"""
    model.eval()
    out = {}
    for tag, sp in (("6x6", sp6), ("8x8", sp8)):
        sub = sp["boards"][:n_boards]
        vals = sp["values"][:n_boards]
        o60, _, _ = model.forward_trajectory(sub, K_max=60, K_readouts=(6, 10, 20, 60), turn=1.0, return_diagnostics=True)
        E_tr = o60["energy"].mean(dim=0).cpu().numpy()  # (60,)
        sin_tr = o60["sin_theta"][:, :12]  # (B, 12)
        phi_tr = o60["phi_coh"][:, :12]    # (B, 12)

        # Kick-and-recovery from k_kick -> k_end
        kr = {}
        for k_kick, k_end in ((4, 10), (6, 16), (10, 20)):
            ok0, st0, _ = model.forward_trajectory(sub, K_max=k_kick, K_readouts=(k_kick,), turn=1.0, return_fields=True)
            A_k = ok0[k_kick]["A_state"]
            g = torch.Generator(device=sub.device).manual_seed(999 + k_kick)
            noise = torch.randn(st0.shape, generator=g, device=sub.device, dtype=st0.dtype)
            # Project noise tangent to S^2
            dot = (noise * st0).sum(dim=2, keepdim=True)
            tan = noise - dot * st0
            tan = tan / tan.norm(dim=2, keepdim=True).clamp_min(1e-8)
            st_p = F.normalize(st0 + eps * tan, dim=2)
            d0 = (st_p - st0).norm(dim=2).mean().item()

            # Roll both forward cleanly from k_kick to k_end
            steps = k_end - k_kick
            _, st_a, _ = model.forward_trajectory(sub, K_max=steps, K_readouts=(steps,), turn=1.0, init_state=st0, init_pond=A_k)
            _, st_b, _ = model.forward_trajectory(sub, K_max=steps, K_readouts=(steps,), turn=1.0, init_state=st_p, init_pond=A_k)
            d1_per = (st_b - st_a).norm(dim=2).mean(dim=(1, 2, 3))
            d0_per = (st_p - st0).norm(dim=2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
            ratio = (d1_per / d0_per).cpu().numpy()
            lam = float(np.log(np.clip(ratio.mean(), 1e-12, 1e12)) / float(steps))
            rec_pct = float((ratio < 1.0).mean() * 100.0)
            kr[f"k{k_kick}_to_{k_end}"] = {"lambda": round(lam, 4), "ratio_mean": round(float(ratio.mean()), 4), "recovery_pct": round(rec_pct, 1)}

        # Probe A1: Phi_coh(k) vs sin_theta(k) halting correlation with |v*| (Easy |v*|>0.5 vs Hard |v*|<0.25)
        av = vals.abs().cpu().numpy()
        easy_m, hard_m = av > 0.5, av < 0.25
        s8_k = sin_tr[:, 7].cpu().numpy()
        p8_k = phi_tr[:, 7].cpu().numpy()
        corr_sin = float(np.corrcoef(s8_k, av)[0, 1]) if np.std(s8_k) > 1e-8 else 0.0
        corr_phi = float(np.corrcoef(p8_k, av)[0, 1]) if np.std(p8_k) > 1e-8 else 0.0
        # Threshold halting at median Phi_coh(k=6): first tick where Phi_coh >= thr (higher coherence = settled!)
        p_np = phi_tr.cpu().numpy()
        s_np = sin_tr.cpu().numpy()
        thr_p = float(np.median(p_np[:, 5]))
        thr_s = float(np.median(s_np[:, 5]))
        halt_p = np.array([next((k + 1 for k in range(12) if p_np[i, k] >= thr_p), 12) for i in range(len(av))], dtype=float)
        halt_s = np.array([next((k + 1 for k in range(12) if s_np[i, k] <= thr_s), 12) for i in range(len(av))], dtype=float)
        out[tag] = {
            "E_curve_1_60": [round(float(x), 3) for x in E_tr],
            "E_k6_k10_k20_k60": [round(float(E_tr[5]), 3), round(float(E_tr[9]), 3), round(float(E_tr[19]), 3), round(float(E_tr[59]), 3)],
            "kick_recovery": kr,
            "probe_a1": {
                "corr_sin8_abs_v": round(corr_sin, 4),
                "corr_phi8_abs_v": round(corr_phi, 4),
                "phi_easy_k8": round(float(p8_k[easy_m].mean()), 4) if easy_m.any() else None,
                "phi_hard_k8": round(float(p8_k[hard_m].mean()), 4) if hard_m.any() else None,
                "sin_hard_minus_easy_dK": round(float(halt_s[hard_m].mean() - halt_s[easy_m].mean()), 3) if (easy_m.any() and hard_m.any()) else None,
                "phi_hard_minus_easy_dK": round(float(halt_p[hard_m].mean() - halt_p[easy_m].mean()), 3) if (easy_m.any() and hard_m.any()) else None,
            },
        }
    return out


def probe_b_schwinger_adjoint_board(model: PurePhysicsBoardV85, board_batch: torch.Tensor, K_eq: int = 12) -> dict:
    """
    Probe B: 1-batch float64 O(1) Schwinger Equilibrium Adjoint vs Full BPTT gradient parity check!
    Tests implicit differentiation through the 1-step map F(x, theta) at x* = rollout(K_eq):
      BPTT grad: dL/dtheta via full unrolled graph (K_eq steps)
      Schwinger O(1) grad: solve (I - J_x^T) lam = dL/dx* via Neumann iteration (M=12 VJPs on 1-step map),
                           then grad_theta = dL/dtheta|_direct + lam^T (dF/dtheta)!
    """
    m64 = copy.deepcopy(model).cpu().double().eval()
    m64._compiled_spin_fn = None
    m64._geom_cache = {}
    b = board_batch[:4].cpu().double()
    L = b.shape[1]

    # 1. Exact BPTT gradient wrt model parameters on L = 0.5 * sum(v^2)
    m64.zero_grad(set_to_none=True)
    v_bptt, _ = m64(b, K=K_eq, turn=1.0)
    loss_bptt = 0.5 * (v_bptt ** 2).sum()
    loss_bptt.backward()
    g_bptt = torch.cat([p.grad.detach().reshape(-1) for p in m64.parameters() if p.requires_grad and p.grad is not None])
    names_used = [n for n, p in m64.named_parameters() if p.requires_grad and p.grad is not None]
    params_used = [p for n, p in m64.named_parameters() if p.requires_grad and p.grad is not None]

    # 2. Compute fixed-point state (m*, A*) with no_grad
    with torch.no_grad():
        outs_star, m_star, _ = m64.forward_trajectory(b, K_max=K_eq, K_readouts=(K_eq,), turn=1.0, return_fields=True)
        A_star = outs_star[K_eq]["A_state"].detach()
        m_star = m_star.detach()

    # 3. Direct readout gradient + dL/d(m*, A*) on 1-step map (ZERO K_eq-step BPTT tape!)
    m_in = m_star.clone().requires_grad_(True)
    A_in = A_star.clone().requires_grad_(True)
    o1, m_out, _ = m64.forward_trajectory(b, K_max=1, K_readouts=(1,), turn=1.0, return_fields=True, init_state=m_in, init_pond=A_in)
    A_out = o1[1]["A_state"]
    loss_1 = 0.5 * (o1[1]["v"] ** 2).sum()

    # Check fixed-point residual ||x_out - x_in||
    fp_res = float((m_out - m_in).norm().item() / m_in.norm().clamp_min(1e-12).item())

    # Direct partial wrt (m_out, A_out) via loss_1 wrt (m_in, A_in) -> actually split readout vs 1-step map cleanly:
    g_m_dir, g_A_dir = torch.autograd.grad(loss_1, (m_in, A_in), retain_graph=True)
    g_p_dir = torch.autograd.grad(loss_1, params_used, retain_graph=True, allow_unused=True)
    g_p_dir_vec = torch.cat([torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1) for p, g in zip(params_used, g_p_dir)])

    # Neumann / damped Richardson fixed-point adjoint: lam_{r+1} = g_dir + J_F^T lam_r (12 O(1)-memory VJPs!)
    lam_m, lam_A = g_m_dir.detach().clone(), g_A_dir.detach().clone()
    acc_m, acc_A = lam_m.clone(), lam_A.clone()
    div_flag = False
    for _ in range(10):
        # 1-step VJP through (m_out, A_out) wrt (m_in, A_in)
        vm, vA = torch.autograd.grad((m_out, A_out), (m_in, A_in), (lam_m, lam_A), retain_graph=True)
        # Damp by 0.5 to detect contraction cleanly
        lam_m, lam_A = vm.detach(), vA.detach()
        if lam_m.norm().item() > 1e4 * g_m_dir.norm().item():
            div_flag = True
            break
        acc_m = acc_m + lam_m
        acc_A = acc_A + lam_A

    g_p_impl = torch.autograd.grad((m_out, A_out), params_used, (acc_m, acc_A), allow_unused=True)
    g_p_impl_vec = torch.cat([torch.zeros_like(p).reshape(-1) if g is None else g.detach().reshape(-1) for p, g in zip(params_used, g_p_impl)])
    g_schw = g_p_dir_vec + g_p_impl_vec

    rel_err = float((g_schw - g_bptt).norm().item() / g_bptt.norm().clamp_min(1e-12).item())
    cos_sim = float(F.cosine_similarity(g_schw.unsqueeze(0), g_bptt.unsqueeze(0)).item())
    return {
        "K_eq": K_eq, "fp_residual": round(fp_res, 5),
        "neumann_diverged": div_flag,
        "rel_grad_err": round(rel_err, 5),
        "grad_cosine": round(cos_sim, 5),
        "n_params_checked": len(names_used),
    }


def make_fig12_v85(oth_res: dict, hex_e19a: dict, hex_e19b: dict, diag_oth: dict, oth_matches: list, hex_matches: list, best_oth: str, best_hex_e19a: str, device: torch.device) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 12), dpi=160)
    gs = GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.28)
    fig.suptitle("Fig 12 · Protocol v8.5 — Paper Field Physics Lock-In (Meissner Pair, Nonlocal WK, ComplexWave) & Fair Muon Controls", fontsize=14, fontweight="bold", y=0.98)

    # Panel A: Attractor E(k) over k=1..60 + K=1..60 MSE stability
    axA = fig.add_subplot(gs[0, 0])
    colors = {"Oth_V85_0_CleanFix": "#4cc9f0", "Oth_V85_1_MeissnerPair": "#80ed99", "Oth_V85_2_WK_Nonlocal": "#f77f00", "Oth_V85_3_ComplexWave": "#c77dff"}
    for nm, col in colors.items():
        if nm in diag_oth:
            E_c = np.array(diag_oth[nm]["6x6"]["E_curve_1_60"])
            E_norm = (E_c - E_c[-1]) / max(1e-6, abs(E_c[0] - E_c[-1]))
            l6 = diag_oth[nm]["6x6"]["kick_recovery"]["k6_to_16"]["lambda"]
            axA.plot(np.arange(1, 61), E_norm, lw=2.0, color=col, label=f"{nm.replace('Oth_V85_', 'V85_')} (λ={l6:+.3f})")
    axA.axvline(10, color="#ff595e", ls="--", lw=1.2, alpha=0.8, label="K_train max (10)")
    axA.set_title("A. Normalized Free Energy E(k) Descent (k=1..60)", fontweight="bold")
    axA.set_xlabel("Physics Tick k"); axA.set_ylabel("(E(k) - E(60)) / |E(1) - E(60)|")
    axA.grid(alpha=0.2); axA.legend(fontsize=8)

    # Panel B: Othello 8x8 Early/Midgame (occ <= 24) & Overall MSE @ K_val
    axB = fig.add_subplot(gs[0, 1])
    o_names = [nm for nm in ("Oth_V85_0_CleanFix", "Oth_V85_0_NoPrecess", "Oth_V85_1_MeissnerPair", "Oth_V85_2_WK_Nonlocal", "Oth_V85_3_ComplexWave", "Oth_D4CNN_30k_Muon") if nm in oth_res]
    x = np.arange(len(o_names))
    all_mse = [oth_res[n]["curve8"][str(oth_res[n]["K_val"])]["mse"] for n in o_names]
    early_mse = [oth_res[n]["strat8"]["early_occ_le24"]["mse"] for n in o_names]
    axB.bar(x - 0.18, all_mse, width=0.35, color="#4cc9f0", label="8×8 All @ K_val")
    axB.bar(x + 0.18, early_mse, width=0.35, color="#f77f00", label="8×8 Early (occ≤24)")
    axB.axhline(0.0753, color="#80ed99", ls="--", lw=1.2, label="V7_3_WG static-WG ref (0.0753)")
    axB.set_xticks(x)
    short_o = {
        "Oth_V85_0_CleanFix": "CleanFix\n(882p)",
        "Oth_V85_0_NoPrecess": "NoPrecess\n(866p)",
        "Oth_V85_1_MeissnerPair": "Meissner\n(838p)",
        "Oth_V85_2_WK_Nonlocal": "WK\n(882p)",
        "Oth_V85_3_ComplexWave": "Complex\nWave",
        "Oth_D4CNN_30k_Muon": "D4CNN\n30k",
    }
    axB.set_xticklabels([short_o.get(n, n) for n in o_names], fontsize=7.5)
    axB.set_ylabel("Zero-Shot 8×8 Value MSE (lower = better)")
    axB.set_title("B. Zero-Shot 8×8 Overall vs Early/Midgame MSE", fontweight="bold")
    axB.grid(axis="y", alpha=0.2); axB.legend(fontsize=8)

    # Panel C: Othello 8x8 Boss Fights (Best v8.5 vs V7_3_WG & D4CNN_30k_Muon)
    axC = fig.add_subplot(gs[0, 2])
    m_sub = [m for m in oth_matches if m["group"] == best_oth and m["L"] == 8]
    labels, wrs, cols = [], [], []
    for m in m_sub:
        if any(k in m["opponent"] for k in ("V7_3_WG", "D4CNN_30k_Muon", "AB_Depth2", "AB_Depth3")):
            ply = "0p" if "0ply" in m["hero"] else ("1p" if "1ply" in m["hero"] else "2p")
            opp_short = (
                m["opponent"]
                .replace("_8_0ply", "").replace("_8_1ply", "")
                .replace("_0ply", "").replace("_1ply", "")
                .replace("D4CNN_30k_Muon", "D4CNN\n30k Muon")
                .replace("V7_3_WG", "V7_3\nWG")
                .replace("AB_Depth", "AB\nDepth")
            )
            labels.append(f"{ply}\n{opp_short}")
            wrs.append(m["win_rate"] * 100.0)
            cols.append("#80ed99" if m["win_rate"] >= 0.5 else "#ff595e")
    if labels:
        xb = np.arange(len(labels))
        axC.bar(xb, wrs, color=cols, alpha=0.9)
        axC.axhline(50, color="white", ls="--", lw=1.0)
        for xi, wv in zip(xb, wrs):
            axC.text(xi, wv + 1.5, f"{wv:.0f}%", ha="center", fontsize=8, fontweight="bold")
        axC.set_xticks(xb); axC.set_xticklabels(labels, fontsize=7.5)
    axC.set_ylim(0, 105); axC.set_ylabel("Win Rate (%)")
    axC.set_title(f"C. {best_oth.replace('Oth_','')} Zero-Shot 8×8 Boss Fights", fontweight="bold")
    axC.grid(axis="y", alpha=0.2)

    # Panel D: Hex 9x9 Global Percolation AND Bridge F1 @ K_val
    axD = fig.add_subplot(gs[1, 0])
    h_names = [nm for nm in ("HexE19a_V85_0_CleanFix", "HexE19a_V85_0_NoPrecess", "HexE19a_V85_1_MeissnerPair", "HexE19a_V85_2_WK_Nonlocal", "HexE19a_V85_3_ComplexWave", "HexE19a_CNN_30k_Muon") if nm in hex_e19a]
    xh = np.arange(len(h_names))
    c9 = [hex_e19a[n]["test9"][str(hex_e19a[n]["K_val"])]["conn_acc"] * 100.0 for n in h_names]
    f9 = [hex_e19a[n]["test9"][str(hex_e19a[n]["K_val"])]["bridge_f1"] * 100.0 for n in h_names]
    axD.bar(xh - 0.18, c9, width=0.35, color="#4cc9f0", label="9×9 Conn Acc @ K_val")
    axD.bar(xh + 0.18, f9, width=0.35, color="#c77dff", label="9×9 Bridge F1 @ K_val")
    short_h = {
        "HexE19a_V85_0_CleanFix": "CleanFix\n(842p)",
        "HexE19a_V85_0_NoPrecess": "NoPrecess\n(826p)",
        "HexE19a_V85_1_MeissnerPair": "Meissner\n(822p)",
        "HexE19a_V85_2_WK_Nonlocal": "WK\n(842p)",
        "HexE19a_V85_3_ComplexWave": "Complex\nWave",
        "HexE19a_CNN_30k_Muon": "CNN 30k\nMuon",
    }
    axD.set_xticks(xh); axD.set_xticklabels([short_h.get(n, n) for n in h_names], fontsize=7.5)
    axD.set_ylim(0, 100); axD.set_ylabel("Zero-Shot 9×9 Score (%)")
    axD.set_title("D. Hex Zero-Shot 9×9 Percolation & Bridge F1", fontweight="bold")
    axD.grid(axis="y", alpha=0.2); axD.legend(fontsize=8)

    # Panel E & F: Live 9x9 ComplexWave Re(Psi_z) & Im(Psi_z) (or Meissner A+ / A-) Phase Snapshot!
    viz_nm = "HexE19a_V85_3_ComplexWave" if (CKPT_DIR / "HexE19a_V85_3_ComplexWave_best.pt").exists() else best_hex_e19a
    vm, _ = build_v85_model(viz_nm, device, compile_cuda=False)
    vm.load_state_dict(torch.load(CKPT_DIR / f"{viz_nm}_best.pt", map_location=device, weights_only=True))
    vm.eval()
    d9 = load_hex_perc_bin("data/hex_perc_9x9.bin", device)
    b9 = d9["b_br"][12:13]
    with torch.no_grad():
        _, _, dg = vm(b9, K=8, turn=0.0, return_diag=True)
        As = dg["A_state"]  # (2, 3, P, 1, 81) for complex_wave / meissner_pair
    b_np = b9[0].cpu().numpy()
    if As.ndim == 5:
        f0 = As[0, 2].mean(dim=0)[0].view(9, 9).cpu().numpy()
        f1 = As[1, 2].mean(dim=0)[0].view(9, 9).cpu().numpy()
        t0_s = "E. ComplexWave Re(Ψ_z) on 9×9 Hex" if vm.pond_mode == "complex_wave" else "E. Meissner A⁺_z on 9×9 Hex"
        t1_s = "F. ComplexWave Im(Ψ_z) Quadrature Phase" if vm.pond_mode == "complex_wave" else "F. Meissner A⁻_z Conjugate Phase"
    else:
        f0 = As[2].mean(dim=0)[0].view(9, 9).cpu().numpy()
        f1 = dg["H_field"][0, :, 2].mean(dim=0).cpu().numpy()
        t0_s, t1_s = "E. Pond A_z on 9×9 Hex", "F. Effective Field H_z on 9×9 Hex"

    for ax, fld, ttl in ((fig.add_subplot(gs[1, 1]), f0, t0_s), (fig.add_subplot(gs[1, 2]), f1, t1_s)):
        vmax = max(1e-4, float(np.abs(fld).max()))
        im = ax.imshow(fld, cmap="PuOr", vmin=-vmax, vmax=vmax)
        for r in range(9):
            for c in range(9):
                if b_np[r, c] > 0.5:
                    ax.scatter(c, r, s=45, c="black", edgecolors="white", lw=0.8)
                elif b_np[r, c] < -0.5:
                    ax.scatter(c, r, s=45, c="white", edgecolors="black", lw=0.8)
        ax.set_title(ttl, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out_p = str(FIG_DIR / "fig12_v85_paper_physics.png")
    fig.savefig(out_p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {out_p}", flush=True)
    return out_p


def finalize_v85(device: torch.device):
    print("\n=== FINALIZING PROTOCOL v8.5 (DIAGNOSTICS + PROBES A/B + C++/GPU BOSS FIGHTS + FIG 12) ===", flush=True)
    oth_res, hex_e19a, hex_e19b = {}, {}, {}
    for nm, sp in V85_JOBS.items():
        p = RES_DIR / f"{nm}.done.json"
        if not p.exists():
            print(f"  [MISSING] {nm} — skipping", flush=True)
            continue
        r = json.loads(p.read_text())
        if sp["task"] == "othello":
            oth_res[nm] = r
        elif sp["task"] == "hex_e19a":
            hex_e19a[nm] = r
        else:
            hex_e19b[nm] = r

    # Strict Val winner selection!
    phys_oth = [nm for nm in oth_res if V85_JOBS[nm]["arch"] == "phys" and not V85_JOBS[nm]["disable_precess"]]
    best_oth = min(phys_oth, key=lambda n: oth_res[n]["best_val_mse"])
    phys_e19a = [nm for nm in hex_e19a if V85_JOBS[nm]["arch"] == "phys" and not V85_JOBS[nm]["disable_precess"]]
    best_e19a = max(phys_e19a, key=lambda n: 0.5 * (hex_e19a[n]["val5"][str(hex_e19a[n]["K_val"])]["conn_acc"] + hex_e19a[n]["val5"][str(hex_e19a[n]["K_val"])]["bridge_f1"]))
    phys_e19b = [nm for nm in hex_e19b if V85_JOBS[nm]["arch"] == "phys" and not V85_JOBS[nm]["disable_precess"]]
    best_e19b = min(phys_e19b, key=lambda n: hex_e19b[n]["best_val_mse"])
    print(f"  Winners (strict Val): Othello={best_oth} | Hex E19a={best_e19a} | Hex E19b={best_e19b}", flush=True)

    # 1. Attractor E(k), Kick-Recovery, Probe A1 (Phi_coh vs sin_theta) & Probe B (Schwinger Adjoint)
    _, _, t6, t8 = load_othello_gpu(device)
    diag_oth = {}
    oth_models = {}
    for nm in oth_res:
        m, _ = build_v85_model(nm, device, compile_cuda=False)
        m.load_state_dict(torch.load(CKPT_DIR / f"{nm}_best.pt", map_location=device, weights_only=True))
        m.eval()
        oth_models[nm] = m
        if V85_JOBS[nm]["arch"] == "phys":
            diag_oth[nm] = eval_attractor_and_probe_a1(m, t6, t8)
            d6 = diag_oth[nm]["6x6"]["kick_recovery"]
            pa = diag_oth[nm]["8x8"]["probe_a1"]
            print(
                f"  [DIAG {nm:<22}] λ4-10={d6['k4_to_10']['lambda']:+.3f}({d6['k4_to_10']['recovery_pct']:4.1f}%) "
                f"λ6-16={d6['k6_to_16']['lambda']:+.3f}({d6['k6_to_16']['recovery_pct']:4.1f}%) | "
                f"ProbeA1 8x8 corr(sin)={pa['corr_sin8_abs_v']:+.3f} corr(Phi_coh)={pa['corr_phi8_abs_v']:+.3f} "
                f"dK_sin={pa['sin_hard_minus_easy_dK']} dK_phi={pa['phi_hard_minus_easy_dK']}",
                flush=True,
            )

    # Probe B: Schwinger O(1) Adjoint Parity on best_oth (float64)
    probe_b = probe_b_schwinger_adjoint_board(oth_models[best_oth], t6["boards"], K_eq=12)
    print(f"  [PROBE B Schwinger O(1) Adjoint ({best_oth})]: {probe_b}", flush=True)

    # 2. Othello 200-Game Boss Fights (Best v8.5 + CleanFix vs V7_3_WG, B7, D4CNN_30k_Muon, AB_D1/D2/D3!)
    v73_spec = dict(field_mode="glia_1st", use_wg=True, use_bb=False, use_dmi_anis=True, underdamped_init=True, use_cooling=True, C=16, C_priv=4, n_rays=2)
    v73_m = FastPurePhysicsOthelloV7(**v73_spec).to(device).eval()
    v73_m.load_state_dict(torch.load("results/v7_checkpoints/V7_3_GliaMicro_WG_C16.pt", map_location=device, weights_only=True))
    b7_m = ContinuumSpinorV5(use_clover=True, use_res_helm=True, C=22).to(device).eval()
    b7_m.load_state_dict(torch.load("results/v5_checkpoints/V5_3_B7_FullWave.pt", map_location=device, weights_only=True))
    cnn_m = oth_models["Oth_D4CNN_30k_Muon"]
    cnn_k = oth_res["Oth_D4CNN_30k_Muon"]["K_val"]

    eng6, eng8 = OthelloEngine(6), OthelloEngine(8)
    op6, op8 = eng6.generate_openings(100, 4, 2026), eng8.generate_openings(100, 4, 2026)
    heroes_oth = list(dict.fromkeys(["Oth_V85_0_CleanFix", best_oth]))
    oth_matches = []
    sd = 8500
    for hnm in heroes_oth:
        hm, hk = oth_models[hnm], oth_res[hnm]["K_val"]  # STRICT K_val on BOTH 6x6 and 8x8!
        for L, eng, ops in ((6, eng6, op6), (8, eng8, op8)):
            h0 = BatchedOthelloAgent(f"{hnm}_{L}_0ply", "0ply_policy", hm, hk, device)
            h1 = BatchedOthelloAgent(f"{hnm}_{L}_1ply", "1ply_value", hm, hk, device)
            for ha, opps in [
                (h0, [
                    BatchedOthelloAgent("V7_3_WG_0ply", "0ply_policy", v73_m, 6, device),
                    BatchedOthelloAgent("B7_2.4k_0ply", "0ply_policy", b7_m, 5 if L == 6 else 3, device),
                    BatchedOthelloAgent("D4CNN_30k_Muon_0ply", "0ply_policy", cnn_m, cnn_k, device),
                    BatchedOthelloAgent("AB_Depth1", "cpp_ab", ab_depth=1),
                ]),
                (h1, [
                    BatchedOthelloAgent("V7_3_WG_1ply", "1ply_value", v73_m, 6, device),
                    BatchedOthelloAgent("D4CNN_30k_Muon_1ply", "1ply_value", cnn_m, cnn_k, device),
                    BatchedOthelloAgent("AB_Depth1", "cpp_ab", ab_depth=1),
                    BatchedOthelloAgent("AB_Depth2", "cpp_ab", ab_depth=2),
                ]),
            ]:
                for oa in opps:
                    sd += 1
                    r = play_othello_match_batched(eng, ha, oa, ops, seed=sd)
                    r["group"] = hnm
                    oth_matches.append(r)
                    print(f"  [OTH {L}x{L}] {r['hero']:<30} vs {r['opponent']:<20} | {r['W']:3d}W-{r['D']:2d}D-{r['L_cnt']:3d}L | {r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['sec']:.2f}s)", flush=True)
            if L == 8:
                h2 = BatchedOthelloAgent(f"{hnm}_8_2ply", "2ply_search", hm, hk, device)
                for oa in (BatchedOthelloAgent("AB_Depth2", "cpp_ab", ab_depth=2), BatchedOthelloAgent("AB_Depth3", "cpp_ab", ab_depth=3)):
                    sd += 1
                    r = play_othello_match_batched(eng8, h2, oa, op8, seed=sd)
                    r["group"] = hnm
                    oth_matches.append(r)
                    print(f"  [OTH 8x8] {r['hero']:<30} vs {r['opponent']:<20} | {r['W']:3d}W-{r['D']:2d}D-{r['L_cnt']:3d}L | {r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['sec']:.2f}s)", flush=True)

    # 3. Hex 200-Game Boss Fights (Best E19b v8.5 vs HexCNN_Matched_V8, HexCNN_30k_Muon, NoPrecess, HexAB_D1/D2!)
    hex_models = {}
    for nm in hex_e19b:
        m, _ = build_v85_model(nm, device, compile_cuda=False)
        m.load_state_dict(torch.load(CKPT_DIR / f"{nm}_best.pt", map_location=device, weights_only=True))
        m.eval()
        hex_models[nm] = m
    hcnn_1k = HexLoopedCNN(d_half=8, ff_half=12).to(device).eval()
    hcnn_1k.load_state_dict(torch.load("results/v8_hex_checkpoints/E19b_HexCNN_Matched_V8.pt", map_location=device, weights_only=True))

    eng5, eng7 = HexEngine(5), HexEngine(7)
    op5, op7 = eng5.generate_openings(100, seed=2031), eng7.generate_openings(100, seed=2033)
    hex_matches = []
    hk_best = hex_e19b[best_e19b]["K_val"]
    hk_cnn = hex_e19b["HexE19b_CNN_30k_Muon"]["K_val"]
    hk_np = hex_e19b["HexE19b_V85_0_NoPrecess"]["K_val"]
    for L, eng, ops in ((5, eng5, op5), (7, eng7, op7)):
        for mode in ("0ply", "1ply"):
            ha = BatchedHexAgent(f"{best_e19b}_{mode}", mode, hex_models[best_e19b], hk_best, device)
            opps = [
                BatchedHexAgent(f"HexV85_NoPrecess_{mode}", mode, hex_models["HexE19b_V85_0_NoPrecess"], hk_np, device),
                BatchedHexAgent(f"HexCNN_Matched_{mode}", mode, hcnn_1k, 6, device),
                BatchedHexAgent(f"HexCNN_30k_Muon_{mode}", mode, hex_models["HexE19b_CNN_30k_Muon"], hk_cnn, device),
                BatchedHexAgent("HexAB_D1", "cpp_ab", ab_depth=1),
                BatchedHexAgent("HexAB_D2", "cpp_ab", ab_depth=2),
            ]
            for oa in opps:
                sd += 1
                r = play_hex_match_batched(eng, ha, oa, ops, seed=sd)
                r["group"] = f"{best_e19b}_{L}x{L}_{mode}"
                hex_matches.append(r)
                print(f"  [HEX {L}x{L}] {r['hero']:<30} vs {r['opponent']:<22} | {r['W']:3d}W-{r['L_cnt']:3d}L | {r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['sec']:.2f}s)", flush=True)

    # 4. Probe A2 — Persistent Worldtube Warm-Start Arena Test (Othello 8x8 & Hex 7x7!)
    print("\n=== PROBE A2: PERSISTENT WORLDTUBE WARM-START ARENA (COLD vs β∈{0.5,1.0} @ K=2,3,4) ===", flush=True)
    probe_a2 = {"othello_8x8": [], "hex_7x7": []}
    opp_o_ab2 = BatchedOthelloAgent("AB_Depth2", "cpp_ab", ab_depth=2)
    opp_o_cnn = BatchedOthelloAgent("D4CNN_30k_Muon_0ply", "0ply_policy", cnn_m, cnn_k, device)
    for opp_o in (opp_o_ab2, opp_o_cnn):
        for K_wt, beta in [(oth_res[best_oth]["K_val"], 0.0), (2, 0.0), (2, 0.5), (2, 1.0), (3, 0.5), (3, 1.0), (4, 0.5), (4, 1.0)]:
            sd += 1
            r = play_othello_worldtube_match(eng8, oth_models[best_oth], opp_o, op8, K_wt, beta, device, seed=sd)
            probe_a2["othello_8x8"].append(r)
            print(f"  [WT OTH 8x8 vs {opp_o.name:<19}] K={K_wt} β={beta:.1f} -> {r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['boards_per_sec']:.0f} b/s)", flush=True)

    opp_h_ab2 = BatchedHexAgent("HexAB_D2", "cpp_ab", ab_depth=2)
    opp_h_cnn = BatchedHexAgent("HexCNN_30k_Muon_0ply", "0ply", hex_models["HexE19b_CNN_30k_Muon"], hk_cnn, device)
    for opp_h in (opp_h_ab2, opp_h_cnn):
        for K_wt, beta in [(hk_best, 0.0), (2, 0.0), (2, 0.5), (2, 1.0), (3, 0.5), (4, 0.5)]:
            sd += 1
            r = play_hex_worldtube_match(eng7, hex_models[best_e19b], opp_h, op7, K_wt, beta, device, seed=sd)
            probe_a2["hex_7x7"].append(r)
            print(f"  [WT HEX 7x7 vs {opp_h.name:<20}] K={K_wt} β={beta:.1f} -> {r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['boards_per_sec']:.0f} b/s)", flush=True)

    fig12_p = make_fig12_v85(oth_res, hex_e19a, hex_e19b, diag_oth, oth_matches, hex_matches, best_oth, best_e19a, device)
    out = {
        "hardware": query_gpu_telemetry(),
        "winners": {"othello": best_oth, "hex_e19a": best_e19a, "hex_e19b": best_e19b},
        "othello": oth_res,
        "hex_e19a": hex_e19a,
        "hex_e19b": hex_e19b,
        "othello_diagnostics": diag_oth,
        "probe_a2_worldtube": probe_a2,
        "probe_b_schwinger": probe_b,
        "othello_matches": oth_matches,
        "hex_matches": hex_matches,
        "fig12_path": fig12_p,
    }
    atomic_json_save(out, "results/v85_results.json")
    Path("DONE_V85").write_text(f"DONE {time.ctime()}\n")
    print("\n=== PROTOCOL v8.5 COMPLETE (results/v85_results.json + DONE_V85) ===", flush=True)


def launch_all_v85(force: bool = False):
    # Wave A: Othello (7 models, packed 3 concurrent workers on 24GB RTX 4090)
    oth_jobs = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v85.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V85_JOBS.items() if sp["task"] == "othello"
    ]
    run_gpu_queue(oth_jobs, vram_per_job_gb=6.0, max_workers=3, omp_threads=4, compile_threads=4, log_dir="logs/v85", force=force)

    # Wave B1: Hex E19a (2 forward graphs per step: b_conn + b_br -> ~7.5GB each -> pack 2 concurrent workers safely!)
    e19a_jobs = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v85.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V85_JOBS.items() if sp["task"] == "hex_e19a"
    ]
    run_gpu_queue(e19a_jobs, vram_per_job_gb=8.0, max_workers=2, omp_threads=4, compile_threads=4, log_dir="logs/v85", force=force)

    # Wave B2: Hex E19b (1 forward graph per step -> ~4.5GB each -> pack 3 concurrent workers!)
    e19b_jobs = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v85.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V85_JOBS.items() if sp["task"] == "hex_e19b"
    ]
    run_gpu_queue(e19b_jobs, vram_per_job_gb=5.8, max_workers=3, omp_threads=4, compile_threads=4, log_dir="logs/v85", force=force)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--launch-all", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    if args.profile:
        run_v85_preflight(dev)
    elif args.worker:
        train_worker(args.worker, dev, force=args.force)
    elif args.launch_all:
        run_v85_preflight(dev)
        launch_all_v85(force=args.force)
        finalize_v85(dev)
    elif args.finalize:
        finalize_v85(dev)
    else:
        ap.print_help()
