"""
Protocol v10 — Exact Peierls Group Ladder (2I vs S_5), Collapse-Free Kerr + Complex Delta-Rule Overwrite (48 KB)
& Wave-0 v8.5 Tail Closure.

Waves (designed for immediate wave-by-wave `sync_back.sh`!):
  --gates   : Run all float64 1e-12 Protocol v10 pre-training gates (Wave 1 + Wave 2)
  --wave0   : Complete Wave-0 Hex v8.5 arena (vs HexCNN_Matched + beta=1.0 & MeissnerPair quench) & merge local supplement -> results/v10/wave0_tail.json + DONE_V10_W0
  --wave1   : Benchmark 10A — 2I & S_5 (12 jobs packed 4-wide, bs=256, ~5,625 Muon steps, L=12->128) -> DONE_V10_W1
  --wave2   : Benchmark 10B — Luma/Neri (6 jobs 3-wide) + MQAR 512->8,192 (6 jobs 2-wide, exact 48.0 KB state!) -> DONE_V10_W2
  --worker  : Run a single named 10A or 10B job
  --finalize: Assemble results/v10/v10_results.json + render Fig 14 + DONE_V10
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

from lab.infra.gpu_queue import (
    atomic_json_save, atomic_torch_save, configure_runtime, query_gpu_telemetry, run_gpu_queue,
)
from lab.core.optim_muon import HybridMuonAdamW
from lab.core.peierls_gauge import PeierlsGaugeModel
from lab.core.braket_delta import V10StackedDeltaSpinor
from lab.core.gates import run_v10_gauge_and_delta_gates
from lab.tasks.seq_groups_v10 import get_v10_group_dataset
from lab.tasks.seq_luma_mqar import get_luma_neri_dataset, get_mqar_dataset
from experiments.run_v9_seq import MuonCausalTransformer
from models import count_params


RES_DIR = Path("results/v10")
CKPT_DIR = Path("checkpoints/v10")
FIG_DIR = Path("results/figures")
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. Complete Protocol v10 Job Manifest (10A: 12 jobs; 10B: 12 jobs)
# ============================================================

V10_JOBS = {
    # --- Wave 1: Benchmark 10A-1 — Binary Icosahedral Group 2I (|2I|=120, 6 generators) ---
    "B10A_2I_Gauge_U1":          dict(wave=1, bench="10a", task="2i", arch="u1"),
    "B10A_2I_Gauge_SO3":         dict(wave=1, bench="10a", task="2i", arch="so3"),
    "B10A_2I_Gauge_SU2":         dict(wave=1, bench="10a", task="2i", arch="su2"),
    "B10A_2I_Gauge_DiracU4":     dict(wave=1, bench="10a", task="2i", arch="dirac_u4"),
    "B10A_2I_Gauge_DiracSU4":    dict(wave=1, bench="10a", task="2i", arch="dirac_su4"),
    "B10A_2I_LoopedTrans_RoPE":  dict(wave=1, bench="10a", task="2i", arch="trans_rope"),
    "B10A_2I_LoopedTrans_ALiBi": dict(wave=1, bench="10a", task="2i", arch="trans_alibi"),

    # --- Wave 1: Benchmark 10A-2 — Symmetric Group S_5 (|S_5|=120, 12 generators) ---
    "B10A_S5_Gauge_U1":          dict(wave=1, bench="10a", task="s5", arch="u1"),
    "B10A_S5_Gauge_SO3":         dict(wave=1, bench="10a", task="s5", arch="so3"),
    "B10A_S5_Gauge_SU2":         dict(wave=1, bench="10a", task="s5", arch="su2"),
    "B10A_S5_Gauge_DiracU4":     dict(wave=1, bench="10a", task="s5", arch="dirac_u4"),
    "B10A_S5_Gauge_DiracSU4":    dict(wave=1, bench="10a", task="s5", arch="dirac_su4"),
    "B10A_S5_LoopedTrans_RoPE":  dict(wave=1, bench="10a", task="s5", arch="trans_rope"),
    "B10A_S5_LoopedTrans_ALiBi": dict(wave=1, bench="10a", task="s5", arch="trans_alibi"),

    # --- Wave 2: Benchmark 10B-1 — Luma/Neri Relational Binding (Prefix-Swap vs Suffix-Only) ---
    "B10B_LN_Kerr_Delta":        dict(wave=2, bench="10b_ln", arch="kerr_delta"),
    "B10B_LN_Boltzmann_Delta":   dict(wave=2, bench="10b_ln", arch="boltzmann_delta"),
    "B10B_LN_Real_Delta":        dict(wave=2, bench="10b_ln", arch="real_delta"),
    "B10B_LN_Additive_1DShift":  dict(wave=2, bench="10b_ln", arch="additive_1dshift"),
    "B10B_LN_Trans_RoPE_Muon":   dict(wave=2, bench="10b_ln", arch="trans_rope"),
    "B10B_LN_Trans_ALiBi_Muon":  dict(wave=2, bench="10b_ln", arch="trans_alibi"),

    # --- Wave 2: Benchmark 10B-2 — MQAR 512 -> 8,192 (Exact <= 48.0 KB Matched State Bytes!) ---
    "B10B_MQ_Kerr_Delta":        dict(wave=2, bench="10b_mq", arch="kerr_delta"),
    "B10B_MQ_Boltzmann_Delta":   dict(wave=2, bench="10b_mq", arch="boltzmann_delta"),
    "B10B_MQ_Real_Delta":        dict(wave=2, bench="10b_mq", arch="real_delta"),
    "B10B_MQ_Additive_1DShift":  dict(wave=2, bench="10b_mq", arch="additive_1dshift"),
    "B10B_MQ_Trans_RoPE_Muon":   dict(wave=2, bench="10b_mq", arch="trans_rope"),
    "B10B_MQ_Trans_ALiBi_Muon":  dict(wave=2, bench="10b_mq", arch="trans_alibi"),
}


def build_v10_model(name: str, vocab_size: int, n_classes: int, device: torch.device) -> nn.Module:
    sp = V10_JOBS[name]
    bench, arch = sp["bench"], sp["arch"]
    if bench == "10a":
        if arch in ("u1", "so3", "su2", "dirac_u4", "dirac_su4"):
            return PeierlsGaugeModel(vocab_size, n_classes, group=arch).to(device)
        pos = "rope" if arch == "trans_rope" else "alibi"
        return MuonCausalTransformer(vocab_size, n_classes, d_model=40, n_heads=4, ff_dim=72, n_layers=1, K_loop=6, pos_type=pos).to(device)

    # Wave 2 (10B1 Luma/Neri & 10B2 MQAR): Exact 48.0 KB state (<= 51.0 KB)!
    if arch in ("kerr_delta", "boltzmann_delta", "real_delta", "additive_1dshift"):
        return V10StackedDeltaSpinor(vocab_size, n_classes, C=16, C_priv=4, K=4, n_layers=2, variant=arch).to(device)
    pos = "rope" if arch == "trans_rope" else "alibi"
    # 2 layers, d_model=48, ff_dim=96 -> 768 B/tok -> W_kv=64 == EXACTLY 49,152 B == 48.0 KB (param- & byte-matched to Kerr_Delta!)
    return MuonCausalTransformer(vocab_size, n_classes, d_model=48, n_heads=4, ff_dim=96, n_layers=2, K_loop=1, pos_type=pos).to(device)


# ============================================================
# 2. Wave 0 — v8.5 Hex Arena & Probe C Tail Closure (~45s on 4090!)
# ============================================================

def run_wave0(device: torch.device):
    from experiments.run_v85 import build_v85_model, CKPT_DIR as V85_CKPT
    from lab.tasks.hex import play_hex_worldtube_match
    from run_v7_stage2_hex import HexEngine
    from run_v8_hex import HexLoopedCNN
    from batched_arena import BatchedHexAgent, play_hex_match_batched

    t0 = time.perf_counter()
    print("=== WAVE 0: v8.5 HEX 7x7 ARENA SUPPLEMENT + CHANGE-QUENCHED WORLDTUBE + PROBE C ===", flush=True)

    v85 = json.loads(Path("results/v85_results.json").read_text())
    hex_e19b = v85["hex_e19b"]
    supp = json.loads(Path("results/v85_hex_supplement.json").read_text()) if Path("results/v85_hex_supplement.json").exists() else {}
    probe_c = json.loads(Path("results/v9/probe_9c_topology.json").read_text()) if Path("results/v9/probe_9c_topology.json").exists() else {}

    models = {}
    k_vals = {}
    for nm in ("HexE19b_V85_0_CleanFix", "HexE19b_V85_1_MeissnerPair", "HexE19b_V85_3_ComplexWave", "HexE19b_CNN_30k_Muon"):
        m, _ = build_v85_model(nm, device, compile_cuda=False)
        m.load_state_dict(torch.load(V85_CKPT / f"{nm}_best.pt", map_location=device, weights_only=True))
        m.eval()
        models[nm] = m
        k_vals[nm] = int(hex_e19b[nm]["K_val"])

    hcnn_1k = HexLoopedCNN(d_half=8, ff_half=12).to(device).eval()
    hcnn_1k.load_state_dict(torch.load("results/v8_hex_checkpoints/E19b_HexCNN_Matched_V8.pt", map_location=device, weights_only=True))

    eng7 = HexEngine(7)
    op7 = eng7.generate_openings(100, seed=2033)

    # 1. Missing HexCNN_Matched rows for MeissnerPair & ComplexWave (merge with local CNN_30k & AB_D2!)
    arena_extra = []
    sd = 10010
    for hero_nm in ("HexE19b_V85_1_MeissnerPair", "HexE19b_V85_3_ComplexWave"):
        hk = k_vals[hero_nm]
        for mode in ("0ply", "1ply"):
            ha = BatchedHexAgent(f"{hero_nm}_{mode}", mode, models[hero_nm], hk, device)
            oa = BatchedHexAgent(f"HexCNN_Matched_{mode}", mode, hcnn_1k, 6, device)
            sd += 1
            r = play_hex_match_batched(eng7, ha, oa, op7, seed=sd)
            r["hero_model"] = hero_nm; r["mode"] = mode; r["K_val"] = hk
            arena_extra.append(r)
            print(f"  [W0 HEX 7x7] {r['hero']:<34} vs {r['opponent']:<22} | {r['W']:3d}W-{r['L_cnt']:3d}L | {r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['sec']:.1f}s)", flush=True)

    # 2. Missing Change-Quenched Worldtube rows: CleanFix (beta=1.0) + MeissnerPair (beta=0.5, 1.0) at K=3, 4 vs HexAB_D2!
    opp_ab2 = BatchedHexAgent("HexAB_D2", "cpp_ab", ab_depth=2)
    wt_extra = []
    wt_cfgs = [
        ("HexE19b_V85_0_CleanFix", 3, 1.0, False),
        ("HexE19b_V85_0_CleanFix", 3, 1.0, True),
        ("HexE19b_V85_0_CleanFix", 4, 1.0, False),
        ("HexE19b_V85_0_CleanFix", 4, 1.0, True),
        ("HexE19b_V85_1_MeissnerPair", 8, 0.0, False),
        ("HexE19b_V85_1_MeissnerPair", 3, 0.0, False),
        ("HexE19b_V85_1_MeissnerPair", 3, 0.5, False),
        ("HexE19b_V85_1_MeissnerPair", 3, 0.5, True),
        ("HexE19b_V85_1_MeissnerPair", 3, 1.0, True),
        ("HexE19b_V85_1_MeissnerPair", 4, 0.0, False),
        ("HexE19b_V85_1_MeissnerPair", 4, 0.5, False),
        ("HexE19b_V85_1_MeissnerPair", 4, 0.5, True),
        ("HexE19b_V85_1_MeissnerPair", 4, 1.0, True),
    ]
    for hero_nm, K_wt, beta, qflg in wt_cfgs:
        sd += 1
        r = play_hex_worldtube_match(eng7, models[hero_nm], opp_ab2, op7, K_wt, beta, device, seed=sd, quench_blockade=qflg)
        r["hero_model"] = hero_nm
        wt_extra.append(r)
        tag = "COLD" if beta == 0.0 else ("WARM_QUENCH" if qflg else "WARM_RAW   ")
        print(f"  [W0 WT {hero_nm:<26}] {tag} K={K_wt} β={beta:.1f} -> {r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['boards_per_sec']:.0f} b/s)", flush=True)

    out = {
        "sec": round(time.perf_counter() - t0, 2),
        "hex_7x7_arena_all": supp.get("part_a1_hex_7x7_arena", []) + arena_extra,
        "hex_7x7_worldtube_quench_all": supp.get("part_a2_hex_blockade_quench", []) + wt_extra,
        "probe_c_topology": probe_c,
    }
    atomic_json_save(out, RES_DIR / "wave0_tail.json")
    Path("DONE_V10_W0").write_text(f"DONE_V10_W0 {time.ctime()}\n")
    print(f"=== WAVE 0 COMPLETE in {out['sec']}s -> results/v10/wave0_tail.json + DONE_V10_W0 ===", flush=True)


# ============================================================
# 3. Single-Model Worker for Wave 1 (10A) and Wave 2 (10B)
# ============================================================

def train_v10_worker(name: str, device: torch.device, force: bool = False):
    done_p = RES_DIR / f"{name}.done.json"
    ckpt_p = CKPT_DIR / f"{name}_best.pt"
    if (not force) and done_p.exists() and ckpt_p.exists():
        print(f"  [SKIP DONE] {name}", flush=True)
        return

    sp = V10_JOBS[name]
    bench = sp["bench"]
    torch.manual_seed(42); np.random.seed(42)

    if bench == "10a":
        ds = get_v10_group_dataset(sp["task"], device=device)
        model = build_v10_model(name, ds["vocab_size"], ds["n_classes"], device)
        n_params = count_params(model)
        is_gauge = isinstance(model, PeierlsGaugeModel)

        # Fix v9's 720-step starvation: batch_size=256 x 45 epochs = 5,625 Muon optimizer steps!
        lr_m = 0.025 if is_gauge else 0.015
        lr_a = 0.012 if is_gauge else 0.006
        opt = HybridMuonAdamW(model, lr_muon=lr_m, momentum=0.95, lr_adam=lr_a, weight_decay=1e-4)
        opt.init_lr_tracking()

        x_tr, y_tr = ds["train"]
        x_va, y_va = ds["val"]
        M = x_tr.shape[0]
        epochs = 45
        batch_size = 256
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            perm = torch.randperm(M, device=device)
            for i in range(0, M, batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model(x_tr[idx])
                loss = F.cross_entropy(logits.reshape(-1, 120), y_tr[idx].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

            if ep in (5, 10, 20, 30, 38, epochs):
                model.eval()
                with torch.no_grad():
                    lv = model(x_va)
                    acc_last = float((lv[:, -1].argmax(dim=-1) == y_va[:, -1]).float().mean().item())
                    acc_all = float((lv.argmax(dim=-1) == y_va).float().mean().item())
                print(f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val_L12={acc_last*100:5.2f}% all={acc_all*100:5.2f}%", flush=True)
                if acc_last > best_va:
                    best_va = acc_last
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                # Early exit if already 100.00% exact on val!
                if acc_last >= 0.9999 and acc_all >= 0.9999 and ep >= 15:
                    break

        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        # Evaluate BOTH final-token AND all-position exact accuracy across L = 12, 16, 32, 64, 128!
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

        # Post-training float64 unitarity check for gauge models
        post_gate = None
        if is_gauge:
            m64 = build_v10_model(name, ds["vocab_size"], ds["n_classes"], torch.device("cpu")).double().eval()
            m64.load_state_dict({k: v.double() for k, v in best_sd.items()})
            with torch.no_grad():
                xchk = ds["tests"][128][0][:2].cpu()
                U = m64.get_group_elements(xchk)
                d = U.shape[-1]
                eye = torch.eye(d, dtype=U.dtype).expand_as(U)
                Uh = U.conj().transpose(-2, -1) if torch.is_complex(U) else U.transpose(-2, -1)
                u_err = float((torch.matmul(Uh, U) - eye).abs().max().item())
                post_gate = {"unitarity_err": u_err, "PASS": u_err < 1e-13}

        res = {
            "name": name, "spec": sp, "params": n_params, "train_sec": round(train_sec, 1),
            "best_val_L12": round(best_va, 4),
            "extrap_final_acc": extrap_final, "extrap_all_acc": extrap_all,
            "post_gate": post_gate,
        }
        atomic_json_save(res, done_p)
        print(
            f"[{name:<26}] p={n_params:5d} ({train_sec:5.1f}s) | "
            f"Final: L12={extrap_final['12']*100:5.1f}% L16={extrap_final['16']*100:5.1f}% "
            f"L32={extrap_final['32']*100:5.1f}% L64={extrap_final['64']*100:5.1f}% L128={extrap_final['128']*100:5.1f}%",
            flush=True,
        )

    elif bench == "10b_ln":
        ds = get_luma_neri_dataset(device=device)
        model = build_v10_model(name, ds["vocab_size"], ds["n_classes"], device)
        n_params = count_params(model)
        is_trans = isinstance(model, MuonCausalTransformer)
        opt = HybridMuonAdamW(model, lr_muon=0.015, momentum=0.95, lr_adam=6e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

        x_tr, y_tr, _ = ds["train"]
        x_va, y_va, _ = ds["val"]
        M = x_tr.shape[0]
        epochs = 40
        batch_size = 256
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()

        def eval_ln(xt: torch.Tensor, yt: torch.Tensor, bs_e: int = 256) -> float:
            ok = 0
            for j in range(0, xt.shape[0], bs_e):
                ok += int((model(xt[j:j + bs_e])[:, -1].argmax(dim=-1) == yt[j:j + bs_e]).sum().item())
            return ok / max(1, xt.shape[0])

        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            perm = torch.randperm(M, device=device)
            for i in range(0, M, batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model(x_tr[idx])[:, -1]
                loss = F.cross_entropy(logits, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

            if ep in (4, 8, 12, 16, 20, 24, 28, 32, 36, epochs):
                model.eval()
                with torch.no_grad():
                    acc = eval_ln(x_va, y_va, bs_e=128)
                print(f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val={acc*100:5.2f}%", flush=True)
                if acc > best_va:
                    best_va = acc
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        with torch.no_grad():
            xs, ys, _ = ds["test_prefix_swap"]
            xf, yf, _ = ds["test_suffix_only"]
            acc_swap = eval_ln(xs, ys, bs_e=128)
            acc_suff = eval_ln(xf, yf, bs_e=128)

        sb = model.state_bytes()["total_bytes"] if hasattr(model, "state_bytes") else model.kv_bytes_per_token() * ds["T"]
        assert sb <= 51_200, f"State bytes exceeded 50 KB for {name}: {sb}"
        res = {
            "name": name, "spec": sp, "params": n_params, "state_bytes": sb,
            "train_sec": round(train_sec, 1), "best_val_acc": round(best_va, 4),
            "prefix_swap_acc": round(acc_swap, 4), "suffix_only_acc": round(acc_suff, 4),
        }
        atomic_json_save(res, done_p)
        print(
            f"[{name:<26}] p={n_params:5d} st={sb/1024:5.1f}KB ({train_sec:5.1f}s) | "
            f"Val={best_va*100:5.2f}% | PrefixSwap={acc_swap*100:5.2f}% | SuffixOnly={acc_suff*100:5.2f}%",
            flush=True,
        )

    elif bench == "10b_mq":
        ds = get_mqar_dataset(device=device)
        model = build_v10_model(name, ds["vocab_size"], ds["n_classes"], device)
        n_params = count_params(model)
        is_trans = isinstance(model, MuonCausalTransformer)
        # Exact 48.0 KB (49,152 B) matched state bytes -> 49152 // 512 = 96 KV tokens!
        matched_w_kv = (49152 // model.kv_bytes_per_token()) if is_trans else None

        opt = HybridMuonAdamW(model, lr_muon=0.015, momentum=0.95, lr_adam=6e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

        tr256, tr512, va512 = ds["train_256"], ds["train_512"], ds["val_512"]
        epochs = 36
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()

        def eval_mqar_split(sp_d: dict, kv_win: int | None = None, bs: int = 128) -> dict:
            x, qp, qt, ql = sp_d["x"], sp_d["q_pos"], sp_d["q_tgt"], sp_d["q_is_long"]
            n_tot = n_ok = l_tot = l_ok = s_tot = s_ok = 0
            for i in range(0, x.shape[0], bs):
                xb, qpb, qtb, qlb = x[i:i + bs], qp[i:i + bs], qt[i:i + bs], ql[i:i + bs]
                lg = model(xb, kv_window=kv_win) if is_trans else model(xb)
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
                perm = torch.randperm(M, device=device)
                for i in range(0, M, bs):
                    idx = perm[i:i + bs]
                    opt.zero_grad(set_to_none=True)
                    xb, qpb, qtb = tr_d["x"][idx], tr_d["q_pos"][idx], tr_d["q_tgt"][idx]
                    lg = model(xb, kv_window=None) if is_trans else model(xb)
                    q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
                    loss = F.cross_entropy(q_lg.reshape(-1, 64), qtb.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()

            if ep in (3, 6, 9, 12, 16, 20, 24, 28, 32, epochs):
                model.eval()
                with torch.no_grad():
                    vr = eval_mqar_split(va512, kv_win=None, bs=128)
                print(f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val512={vr['all']*100:5.2f}% (long={vr['long_gt64']*100:5.2f}%)", flush=True)
                if vr["all"] > best_va:
                    best_va = vr["all"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        mq_matched, mq_full = {}, {}
        with torch.no_grad():
            for T, sp_t in ds["tests"].items():
                bs_e = 64 if T <= 1024 else (32 if T <= 2048 else (16 if T == 4096 else 8))
                if is_trans:
                    mq_matched[str(T)] = eval_mqar_split(sp_t, kv_win=matched_w_kv, bs=bs_e)
                    mq_full[str(T)] = eval_mqar_split(sp_t, kv_win=None, bs=bs_e)
                else:
                    r_t = eval_mqar_split(sp_t, kv_win=None, bs=bs_e)
                    mq_matched[str(T)] = r_t
                    mq_full[str(T)] = r_t

        # Capture Born write-gate beta_t summary on MQAR T=256 test sample (KV write tokens vs filler vs query!)
        born_diag = None
        if isinstance(model, V10StackedDeltaSpinor):
            with torch.no_grad():
                x256 = ds["tests"][256]["x"][:16]
                _, betas = model(x256, return_betas=True)
                # In MQAR vocab (seq_luma_mqar.py): 0..63 keys, 64..127 values, 128..159 filler, 160=[Q]
                b0 = betas[0].mean(dim=-1)  # (16, 256) Layer 0 Born gate mean across heads
                b1 = betas[1].mean(dim=-1)
                is_kv = (x256 < 128)
                is_fill = (x256 >= 128) & (x256 < 160)
                is_q = (x256 == 160)
                born_diag = {
                    "L0_kv_mean": round(float(b0[is_kv].mean().item()), 4),
                    "L0_filler_mean": round(float(b0[is_fill].mean().item()), 4),
                    "L0_query_mean": round(float(b0[is_q].mean().item()), 4),
                    "L1_kv_mean": round(float(b1[is_kv].mean().item()), 4),
                    "L1_filler_mean": round(float(b1[is_fill].mean().item()), 4),
                    "sample0_tokens": x256[0, :96].cpu().tolist(),
                    "sample0_beta_L0": [round(float(z), 4) for z in b0[0, :96].cpu().tolist()],
                }

        sb = model.state_bytes()["total_bytes"] if hasattr(model, "state_bytes") else (model.kv_bytes_per_token() * matched_w_kv)
        assert sb <= 51_200, f"State bytes exceeded 50 KB for {name}: {sb}"
        res = {
            "name": name, "spec": sp, "params": n_params,
            "matched_state_bytes": sb, "matched_w_kv": matched_w_kv,
            "train_sec": round(train_sec, 1), "best_val_512": round(best_va, 4),
            "mqar_matched_bytes": mq_matched, "mqar_full_kv": mq_full,
            "born_gate_diag": born_diag,
        }
        atomic_json_save(res, done_p)
        print(
            f"[{name:<26}] p={n_params:5d} st={sb/1024:5.1f}KB ({train_sec:5.1f}s) | "
            f"Matched: T512={mq_matched['512']['all']*100:5.1f}% T2K={mq_matched['2048']['all']*100:5.1f}% T8K={mq_matched['8192']['all']*100:5.1f}% "
            f"(Long8K={mq_matched['8192']['long_gt64']*100:5.1f}%) | FullKV8K={mq_full['8192']['all']*100:5.1f}%",
            flush=True,
        )


# ============================================================
# 4. Figure 14 & Finalize
# ============================================================

def make_fig14_v10(res_10a: dict, res_10b_ln: dict, res_10b_mq: dict) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18.5, 12.0), dpi=160)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)
    fig.suptitle("Fig 14 · Protocol v10 — Exact Peierls Group Ladder (2I vs S₅) & Collapse-Free Kerr + Complex Delta-Rule (48 KB)", fontsize=14, fontweight="bold", y=0.98)

    Ls = [12, 16, 32, 64, 128]
    g_styles = [
        ("Gauge_DiracSU4",    "Dirac SU(4) (det=1)", "#80ed99", "-o",  2.6),
        ("Gauge_DiracU4",     "Dirac U(4) (tr≠0)",   "#ffd166", "--*", 2.0),
        ("Gauge_SU2",         "Pauli SU(2)",         "#4cc9f0", "--s", 2.3),
        ("Gauge_SO3",         "Real SO(3)",          "#f77f00", "-.^", 2.2),
        ("Gauge_U1",          "Abelian U(1)",        "#adb5bd", ":x",  1.8),
        ("LoopedTrans_RoPE",  "Trans RoPE K=6",      "#c77dff", "-.d", 1.8),
        ("LoopedTrans_ALiBi", "Trans ALiBi K=6",     "#ff595e", ":v",  1.8),
    ]

    # Panel A: 2I Representation Ladder (L = 12 -> 128)
    axA = fig.add_subplot(gs[0, 0])
    for suf, lbl, col, st, lw in g_styles:
        k = f"B10A_2I_{suf}"
        if k in res_10a:
            ys = [res_10a[k]["extrap_final_acc"][str(L)] * 100.0 for L in Ls]
            axA.plot(Ls, ys, st, color=col, lw=lw, label=lbl)
    axA.axhline(50.0, color="#f77f00", ls=":", lw=1.0, alpha=0.6, label="SO(3) ceiling (50%)")
    axA.set_xscale("log", base=2); axA.set_xticks(Ls); axA.set_xticklabels([str(L) for L in Ls])
    axA.set_ylim(-3, 106); axA.set_xlabel("Sequence Length L (Binary Icosahedral 2I, |2I|=120)")
    axA.set_ylabel("Final-Token Exact Acc (%)")
    axA.set_title("A. Order-120 Group 2I (⊂ SU(2)): U(1) vs SO(3) ≤50% vs SU(2)/U(4) 100%", fontweight="bold")
    axA.grid(alpha=0.2); axA.legend(fontsize=8, ncol=2, loc="center right")

    # Panel B: S_5 Representation Ladder (L = 12 -> 128)
    axB = fig.add_subplot(gs[0, 1])
    for suf, lbl, col, st, lw in g_styles:
        k = f"B10A_S5_{suf}"
        if k in res_10a:
            ys = [res_10a[k]["extrap_final_acc"][str(L)] * 100.0 for L in Ls]
            axB.plot(Ls, ys, st, color=col, lw=lw, label=lbl)
    axB.axhline(100.0 / 60.0, color="#4cc9f0", ls=":", lw=1.0, alpha=0.6, label="SU(2)/SO(3) ceiling (1.67%)")
    axB.set_xscale("log", base=2); axB.set_xticks(Ls); axB.set_xticklabels([str(L) for L in Ls])
    axB.set_ylim(-3, 106); axB.set_xlabel("Sequence Length L (Symmetric Group S₅, |S₅|=120)")
    axB.set_ylabel("Final-Token Exact Acc (%)")
    axB.set_title("B. Order-120 Group S₅: U(1)/SO(3)/SU(2) ≤1.7% vs Dirac U(4) 100%", fontweight="bold")
    axB.grid(alpha=0.2); axB.legend(fontsize=8, ncol=2, loc="center right")

    # Panel C: Luma/Neri Prefix-Swap vs Suffix-Only
    axC = fig.add_subplot(gs[1, 0])
    ln_spec = [
        ("B10B_LN_Kerr_Delta",       "Kerr\nDelta"),
        ("B10B_LN_Boltzmann_Delta",  "Boltz\nDelta"),
        ("B10B_LN_Real_Delta",       "Real\nDelta"),
        ("B10B_LN_Additive_1DShift", "Additive\n1DShift"),
        ("B10B_LN_Trans_RoPE_Muon",  "Trans\nRoPE"),
        ("B10B_LN_Trans_ALiBi_Muon", "Trans\nALiBi"),
    ]
    ln_present = [(k, lbl) for k, lbl in ln_spec if k in res_10b_ln]
    x = np.arange(len(ln_present))
    sw = [res_10b_ln[k]["prefix_swap_acc"] * 100.0 for k, _ in ln_present]
    sf = [res_10b_ln[k]["suffix_only_acc"] * 100.0 for k, _ in ln_present]
    axC.bar(x - 0.18, sw, width=0.35, color="#80ed99", label="Prefix-Swap (early SWAP)")
    axC.bar(x + 0.18, sf, width=0.35, color="#4cc9f0", label="Suffix-Only (control)")
    axC.axhline(12.5, color="white", ls="--", lw=1.0, alpha=0.5, label="Chance (12.5%)")
    for xi, v1, v2 in zip(x, sw, sf):
        axC.text(xi - 0.18, v1 + 1.5, f"{v1:.1f}%", ha="center", fontsize=8, fontweight="bold")
        axC.text(xi + 0.18, v2 + 1.5, f"{v2:.1f}%", ha="center", fontsize=8)
    axC.set_xticks(x); axC.set_xticklabels([lbl for _, lbl in ln_present], fontsize=8.5)
    axC.set_ylim(0, 114); axC.set_ylabel("Exact Accuracy (%)")
    axC.set_title("C. Luma/Neri Binding (≤48 KB): Kerr vs Boltzmann vs Real vs Additive", fontweight="bold")
    axC.grid(axis="y", alpha=0.2); axC.legend(fontsize=8, loc="upper left")

    # Panel D: MQAR 512 -> 8,192 Total & Long8K (>64) at Matched 48.0 KB + Born Gate Inset!
    axD = fig.add_subplot(gs[1, 1])
    Ts_mq = [512, 1024, 2048, 4096, 8192]
    mq_styles = [
        ("B10B_MQ_Kerr_Delta",       "Kerr+Delta (48KB)",     "#80ed99", "-o",  2.4),
        ("B10B_MQ_Boltzmann_Delta",  "Boltz+Delta (48KB)",    "#4cc9f0", "--s", 2.2),
        ("B10B_MQ_Real_Delta",       "Real+Delta (24KB)",     "#f77f00", "-.^", 2.0),
        ("B10B_MQ_Additive_1DShift", "Additive+1D (48KB)",    "#adb5bd", ":x",  1.8),
        ("B10B_MQ_Trans_RoPE_Muon",  "Trans RoPE (48KB W64)", "#c77dff", "-.d", 1.8),
        ("B10B_MQ_Trans_ALiBi_Muon", "Trans ALiBi (48KB W64)","#ff595e", ":v",  1.8),
    ]
    for k, lbl, col, st, lw in mq_styles:
        if k in res_10b_mq:
            mm = res_10b_mq[k]["mqar_matched_bytes"]
            ys = [mm[str(T)]["long_gt64"] * 100.0 for T in Ts_mq]
            t8_all = mm["8192"]["all"] * 100.0
            axD.plot(Ts_mq, ys, st, color=col, lw=lw, label=f"{lbl} [All8K={t8_all:.1f}%]")
    axD.axhline(100.0 / 64.0, color="white", ls="--", lw=1.0, alpha=0.5, label="Chance (1.56%)")
    axD.set_xscale("log", base=2); axD.set_xticks(Ts_mq); axD.set_xticklabels([str(T) for T in Ts_mq])
    axD.set_ylim(-2, 106); axD.set_xlabel("Sequence Length T (Matched ≤ 48.0 KB State Bytes)")
    axD.set_ylabel("Long-Range (>64) MQAR Recall (%)")
    axD.set_title("D. MQAR Long-Range (>64) Recall (512→8K) & Born Write-Gate β_t", fontweight="bold")
    axD.grid(alpha=0.2); axD.legend(fontsize=7.5, loc="upper right")

    # Inset: Born-Rule Write Gate beta_t heatmap (KV vs Filler transparency) on Kerr_Delta!
    kd = res_10b_mq.get("B10B_MQ_Kerr_Delta", {}).get("born_gate_diag")
    if kd and "sample0_beta_L0" in kd:
        ax_in = axD.inset_axes([0.08, 0.14, 0.42, 0.34])
        toks = np.array(kd["sample0_tokens"])
        bs = np.array(kd["sample0_beta_L0"])
        cols_b = ["#80ed99" if t < 128 else ("#ff595e" if t == 160 else "#495057") for t in toks]
        ax_in.bar(np.arange(len(bs)), bs, color=cols_b, width=1.0)
        ax_in.set_ylim(0, 1.05); ax_in.set_xlim(0, len(bs))
        ax_in.set_title(f"Born β_t (KV={kd['L0_kv_mean']:.2f} vs Fill={kd['L0_filler_mean']:.2f})", fontsize=7.5, fontweight="bold")
        ax_in.tick_params(labelsize=6.5)

    out_p = str(FIG_DIR / "fig14_v10_gauge_and_delta_bragg.png")
    fig.savefig(out_p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {out_p}", flush=True)
    return out_p


def finalize_v10(device: torch.device):
    print("\n=== FINALIZING PROTOCOL v10 (RESULTS JSON + FIG 14 + DONE_V10) ===", flush=True)
    g10 = run_v10_gauge_and_delta_gates()
    res_10a, res_10b_ln, res_10b_mq = {}, {}, {}
    for nm, sp in V10_JOBS.items():
        p = RES_DIR / f"{nm}.done.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if sp["bench"] == "10a":
            res_10a[nm] = r
        elif sp["bench"] == "10b_ln":
            res_10b_ln[nm] = r
        else:
            res_10b_mq[nm] = r

    fig14_p = make_fig14_v10(res_10a, res_10b_ln, res_10b_mq)
    w0 = json.loads((RES_DIR / "wave0_tail.json").read_text()) if (RES_DIR / "wave0_tail.json").exists() else {}
    out = {
        "hardware": query_gpu_telemetry(),
        "v10_gates": g10,
        "wave0_tail": w0,
        "bench_10a": res_10a,
        "bench_10b_luma_neri": res_10b_ln,
        "bench_10b_mqar": res_10b_mq,
        "fig14_path": fig14_p,
    }
    atomic_json_save(out, RES_DIR / "v10_results.json")
    Path("DONE_V10").write_text(f"DONE_V10 {time.ctime()}\n")
    print("\n=== PROTOCOL v10 COMPLETE (results/v10/v10_results.json + DONE_V10) ===", flush=True)


def launch_wave1(force: bool = False):
    dev_cpu = torch.device("cpu")
    get_v10_group_dataset("2i", device=dev_cpu)
    get_v10_group_dataset("s5", device=dev_cpu)
    jobs = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v10.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V10_JOBS.items() if sp["wave"] == 1
    ]
    run_gpu_queue(
        jobs, vram_per_job_gb=3.0, max_workers=4, omp_threads=4, compile_threads=4,
        max_job_sec=900.0, max_log_stall_sec=180.0, log_dir="logs/v10", force=force,
    )
    Path("DONE_V10_W1").write_text(f"DONE_V10_W1 {time.ctime()}\n")
    print("=== WAVE 1 (BENCHMARK 10A) COMPLETE -> DONE_V10_W1 ===", flush=True)


def launch_wave2(force: bool = False):
    dev_cpu = torch.device("cpu")
    get_luma_neri_dataset(device=dev_cpu)
    get_mqar_dataset(device=dev_cpu)
    j_ln = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v10.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V10_JOBS.items() if sp["bench"] == "10b_ln"
    ]
    run_gpu_queue(
        j_ln, vram_per_job_gb=3.0, max_workers=6, omp_threads=4, compile_threads=4,
        max_job_sec=1200.0, max_log_stall_sec=240.0, log_dir="logs/v10", force=force,
    )
    j_mq = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v10.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V10_JOBS.items() if sp["bench"] == "10b_mq"
    ]
    run_gpu_queue(
        j_mq, vram_per_job_gb=9.0, max_workers=2, omp_threads=4, compile_threads=4,
        max_job_sec=1800.0, max_log_stall_sec=300.0, log_dir="logs/v10", force=force,
    )
    Path("DONE_V10_W2").write_text(f"DONE_V10_W2 {time.ctime()}\n")
    print("=== WAVE 2 (BENCHMARK 10B) COMPLETE -> DONE_V10_W2 ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--wave0", action="store_true")
    ap.add_argument("--wave1", action="store_true")
    ap.add_argument("--wave2", action="store_true")
    ap.add_argument("--launch-all", action="store_true")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    if args.gates:
        g10 = run_v10_gauge_and_delta_gates()
        print(json.dumps(g10, indent=2), flush=True)
        assert g10["PASS"], "Protocol v10 float64 1e-12 gates FAILED!"
    elif args.wave0:
        run_wave0(dev)
    elif args.wave1:
        launch_wave1(force=args.force)
    elif args.wave2:
        launch_wave2(force=args.force)
    elif args.worker:
        train_v10_worker(args.worker, dev, force=args.force)
    elif args.finalize:
        finalize_v10(dev)
    elif args.launch_all:
        g10 = run_v10_gauge_and_delta_gates()
        print(f"[v10 Float64 1e-12 Gates] PASS={g10['PASS']}", flush=True)
        assert g10["PASS"], f"Gates failed: {g10}"
        run_wave0(dev)
        launch_wave1(force=args.force)
        launch_wave2(force=args.force)
        finalize_v10(dev)
    else:
        ap.print_help()
