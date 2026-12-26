"""
Protocol v11-Hex — Phase 3 Fused C++20 SIMD Parity, Speed Audit, Equal-Sim Physics Showdown,
Korobochka Equal-Clock Gauntlet (5 / 20 / 50 ms) & Figure 15 Renderer.

Runs cleanly after DONE_V11_P2 on the pod (using native `bin_hex9_spinor` + GPU batched arena vs HexCNN_32k_Muon),
saves `results/v11_hex/v11_hex_results.json`, renders `results/figures/fig15_v11_hex9_korobochka_climb.png`,
and writes `DONE_V11_ALL` upon completion of all benchmark waves.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from experiments.run_v11_hex import (
    CKPT_DIR,
    RES_DIR,
    V11_HEX_MODELS,
    build_v11_hex_model,
    load_hex_oracle_with_wb,
)
from lab.core.hex_wall_battery import compute_hex_wall_battery
from lab.infra.gpu_queue import atomic_json_save, configure_runtime, query_gpu_telemetry


FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
BIN_SPINOR = "./native/bin_hex9_spinor"


def run_cpp_json(args: list[str], tag: str) -> dict:
    cmd = [BIN_SPINOR] + args
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line = res.stdout.strip().splitlines()[-1]
    d = json.loads(line)
    print(f"  [{tag}] ({time.perf_counter()-t0:5.1f}s) {line}", flush=True)
    return d


def wilson_ci95(w: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = float(w) / float(n)
    z = 1.959963984540054
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / den
    return [round(max(0.0, cen - half), 4), round(min(1.0, cen + half), 4)]


# ============================================================
# 1. GPU Batched Head-to-Head vs PyTorch V11_4_HexCNN_32k_Muon (9x9 & 11x11!)
# ============================================================

def _check_hex_winner_np(board: np.ndarray) -> int:
    L = board.shape[0]
    # Red (+1) top (r=0) -> bottom (r=L-1)
    vis = np.zeros((L, L), dtype=np.bool_)
    stk = []
    for c in range(L):
        if board[0, c] == 1:
            vis[0, c] = True; stk.append((0, c))
    while stk:
        r, c = stk.pop()
        if r == L - 1:
            return 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < L and 0 <= nc < L and (not vis[nr, nc]) and board[nr, nc] == 1:
                if nr == L - 1:
                    return 1
                vis[nr, nc] = True; stk.append((nr, nc))
    # Blue (-1) left (c=0) -> right (c=L-1)
    vis.fill(False)
    for r in range(L):
        if board[r, 0] == -1:
            vis[r, 0] = True; stk.append((r, 0))
    while stk:
        r, c = stk.pop()
        if c == L - 1:
            return -1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < L and 0 <= nc < L and (not vis[nr, nc]) and board[nr, nc] == -1:
                if nc == L - 1:
                    return -1
                vis[nr, nc] = True; stk.append((nr, nc))
    return 0


@torch.no_grad()
def play_batched_gpu_hex_match(
    hero_name: str, hero_m: torch.nn.Module,
    opp_name: str, opp_m: torch.nn.Module,
    L: int, mode: str, n_games: int, device: torch.device, seed: int = 202631,
) -> dict:
    """Fast GPU-batched 200-game color-balanced 0-ply or 1-ply match (specifically for vs PyTorch HexCNN_32k_Muon!)."""
    hero_m.eval(); opp_m.eval()
    N = L * L
    n_pairs = n_games // 2
    total = n_pairs * 2
    rng = np.random.default_rng(seed)

    boards = np.zeros((total, L, L), dtype=np.int8)
    hero_col = np.zeros(total, dtype=np.int8)
    for p in range(n_pairs):
        m1, m2 = rng.choice(N, size=2, replace=False)
        for j, hc in enumerate((1, -1)):
            g = 2 * p + j
            boards[g, m1 // L, m1 % L] = 1
            boards[g, m2 // L, m2 % L] = -1
            hero_col[g] = hc

    alive = np.ones(total, dtype=np.bool_)
    winners = np.zeros(total, dtype=np.int8)
    turn = 1
    t0 = time.perf_counter()

    def _pick_moves(m: torch.nn.Module, idxs: np.ndarray, t_col: int) -> np.ndarray:
        sub = boards[idxs]  # (K, L, L)
        K_b = sub.shape[0]
        # Canonicalize to Red-to-move (+1) via exact Z_2 x Transpose when t_col == -1!
        if t_col == 1:
            b_can = sub.astype(np.float32)
        else:
            b_can = (-sub.transpose(0, 2, 1)).astype(np.float32)

        chosen = np.full(K_b, -1, dtype=np.int32)
        # Immediate 1-ply win check first (fair across both models!)
        need = []
        for li in range(K_b):
            b0 = sub[li]
            found = -1
            emp_rc = np.argwhere(b0 == 0)
            for r, c in emp_rc:
                b0[r, c] = t_col
                if _check_hex_winner_np(b0) == t_col:
                    found = int(r * L + c)
                    b0[r, c] = 0
                    break
                b0[r, c] = 0
            if found >= 0:
                chosen[li] = found
            else:
                need.append(li)
        if not need:
            return chosen

        if mode == "0ply":
            bt = torch.from_numpy(b_can[need]).to(device)
            out = m(bt, turn=1.0)
            lg = out["logits"]
            leg = (bt.reshape(len(need), N).abs() < 0.5)
            lg = lg.masked_fill(~leg, -1e9)
            mvs_can = lg.argmax(dim=-1).cpu().numpy()
            for q, li in enumerate(need):
                mc = int(mvs_can[q])
                if t_col == 1:
                    chosen[li] = mc
                else:
                    r_c, c_c = mc // L, mc % L
                    chosen[li] = c_c * L + r_c
        else:
            # 1-ply: evaluate top-12 policy candidates (or all legal if <= 12) via exact child value!
            # Wait: full legal 1-ply is exact! Batch children cleanly in chunks of 512 on RTX 4090!
            bt = torch.from_numpy(b_can[need]).to(device)
            all_ch, map_info = [], []
            for q, li in enumerate(need):
                bc = b_can[li]
                emps = np.flatnonzero(bc.reshape(-1) == 0)
                for mv_c in emps:
                    nxt = bc.copy()
                    nxt[mv_c // L, mv_c % L] = 1.0
                    # Next player is opponent -> Z_2 x Transpose canonicalize to Red-to-move!
                    all_ch.append((-nxt.T).astype(np.float32))
                    map_info.append((li, int(mv_c)))
            ch_arr = np.stack(all_ch, axis=0)
            opp_vs = []
            for i in range(0, ch_arr.shape[0], 512):
                ct = torch.from_numpy(ch_arr[i:i + 512]).to(device)
                opp_vs.append(m(ct, turn=1.0)["v"].cpu().numpy())
            opp_v = np.concatenate(opp_vs, axis=0)
            best_v = {li: -1e9 for li in need}
            best_mc = {}
            for (li, mv_c), ov in zip(map_info, opp_v):
                my_v = -float(ov)
                if my_v > best_v[li]:
                    best_v[li] = my_v
                    best_mc[li] = mv_c
            for li in need:
                mc = best_mc[li]
                if t_col == 1:
                    chosen[li] = mc
                else:
                    chosen[li] = (mc % L) * L + (mc // L)
        return chosen

    while alive.any():
        idx_h = np.where(alive & (hero_col == turn))[0]
        idx_o = np.where(alive & (hero_col != turn))[0]
        if len(idx_h) > 0:
            mvs = _pick_moves(hero_m, idx_h, turn)
            for g, mv in zip(idx_h, mvs):
                boards[g, mv // L, mv % L] = turn
                w = _check_hex_winner_np(boards[g])
                if w != 0:
                    winners[g] = w; alive[g] = False
        if len(idx_o) > 0:
            mvs = _pick_moves(opp_m, idx_o, turn)
            for g, mv in zip(idx_o, mvs):
                boards[g, mv // L, mv % L] = turn
                w = _check_hex_winner_np(boards[g])
                if w != 0:
                    winners[g] = w; alive[g] = False
        turn = -turn

    wins = int((winners == hero_col).sum())
    sec = time.perf_counter() - t0
    res = {
        "hero": hero_name, "opp": opp_name, "L": L, "mode": mode,
        "W": wins, "L_cnt": total - wins, "games": total,
        "win_rate": round(wins / total, 4), "ci95": wilson_ci95(wins, total), "sec": round(sec, 1),
    }
    print(f"  [GPU H2H {L}x{L} {mode}] {hero_name} vs {opp_name} | {wins}W-{total-wins}L = {res['win_rate']*100:.1f}% {res['ci95']} ({sec:.1f}s)", flush=True)
    return res


# ============================================================
# 2. Figure 15 Renderer (`fig15_v11_hex9_korobochka_climb.png`)
# ============================================================

def render_fig15(full_res: dict, sample_board: torch.Tensor) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(19.0, 12.6), dpi=165)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)
    fig.suptitle("Fig 15 · Protocol v11-Hex — O(E) Wall-Battery + ComplexWave (≤32 KiB INT8) & Korobochka 9×9 Equal-Clock Climb", fontsize=14, fontweight="bold", y=0.98)

    p2 = full_res["phase2_models"]

    # --- Panel A: Phase 2 Scaling & 9x9 -> 11x11 Zero-Shot Transfer ---
    axA = fig.add_subplot(gs[0, 0])
    order = [
        ("V11_0_WallBatt_1KB",          "WB-1KB\n(0.6K)"),
        ("V11_1_SparseCW_2KB",          "CW-2KB\n(no WB)"),
        ("V11_2_SparseCW_WallBatt_2KB", "CW+WB\n(2.4K)"),
        ("V11_3_NoPrecess",             "MM-32K\n(γ≡0)"),
        ("V11_3_MicroMacro_32KB",       "MM-32K\n(Full)"),
        ("V11_4_HexCNN_32k_Muon",       "HexCNN\n(31K)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in p2]
    x = np.arange(len(present))
    m9 = [p2[k]["test_9x9"]["val_mse"] for k, _ in present]
    m11 = [p2[k]["zs_11x11"]["val_mse"] for k, _ in present]
    t9 = [p2[k]["test_9x9"]["pol_top1"] * 100.0 for k, _ in present]
    axA.bar(x - 0.18, m9, width=0.35, color="#80ed99", label="9×9 Test Value MSE (↓)")
    axA.bar(x + 0.18, m11, width=0.35, color="#4cc9f0", label="11×11 Zero-Shot MSE (↓)")
    for xi, v9, v11 in zip(x, m9, m11):
        axA.text(xi - 0.18, v9 + 0.002, f"{v9:.3f}", ha="center", fontsize=7.5, fontweight="bold")
        axA.text(xi + 0.18, v11 + 0.002, f"{v11:.3f}", ha="center", fontsize=7.5)
    axA2 = axA.twinx()
    axA2.plot(x, t9, "-o", color="#ffd166", lw=2.2, label="9×9 Policy Top-1 % (↑)")
    axA2.set_ylabel("9×9 Policy Top-1 (%)", color="#ffd166")
    axA2.set_ylim(25, 75)
    axA.set_xticks(x); axA.set_xticklabels([lbl for _, lbl in present], fontsize=8.0)
    axA.set_ylim(0, max(max(m9), max(m11)) * 1.28)
    axA.set_ylabel("Value MSE (↓ better)")
    axA.set_title("A. Phase-2 Ladder & Zero-Shot 9×9 → 11×11 Transfer", fontweight="bold")
    axA.grid(axis="y", alpha=0.2)
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", framealpha=0.85)

    # --- Panel B: Anshelevich Wall-Battery 1-Hop vs 2-Bridge Thomson Energy X-Ray on Tactical 9x9 Board ---
    axB = fig.add_subplot(gs[0, 1])
    wb = compute_hex_wall_battery(sample_board.unsqueeze(0).float(), n_iters=16)
    u_1h = wb["u_even"][0, 0].view(9, 9).cpu().numpy()
    u_2b = wb["u_even"][0, 1].view(9, 9).cpu().numpy()
    diff_2b = u_2b - u_1h  # highlights 2-bridge virtual carrier hotspots!
    b_np = sample_board.cpu().numpy()
    im = axB.imshow(u_2b, cmap="magma", interpolation="nearest")
    for r in range(9):
        for c in range(9):
            if b_np[r, c] == 1:
                axB.scatter([c], [r], s=150, color="#ff595e", edgecolors="white", linewidths=1.2, zorder=4)
            elif b_np[r, c] == -1:
                axB.scatter([c], [r], s=150, color="#4cc9f0", edgecolors="white", linewidths=1.2, zorder=4)
            elif diff_2b[r, c] > 0.35:
                axB.text(c, r, "★", ha="center", va="center", color="#80ed99", fontsize=11, fontweight="bold", zorder=5)
    cb = fig.colorbar(im, ax=axB, fraction=0.046, pad=0.04)
    cb.set_label("u_even (2-Bridge Thomson Energy)", fontsize=8)
    axB.set_title("B. 0-Param Wall-Battery X-Ray (★ = 2-Bridge Carrier Hotspots, Red=N↔S, Blue=W↔E)", fontweight="bold", fontsize=9.5)
    axB.set_xticks(range(9)); axB.set_yticks(range(9))

    # --- Panel C: Pure-CPU Single-Core Throughput (FP32 vs Gauss-Markov INT8) & Parity ---
    axC = fig.add_subplot(gs[1, 0])
    benches = full_res["phase3_bench"]
    b_items = [
        ("V11_0_fp32_warm", "WB-1KB\n(0.6K)"),
        ("V11_2_fp32_warm", "CW+WB 2KB\nFP32"),
        ("V11_2_int8_warm", "CW+WB 2KB\nINT8"),
        ("V11_3_fp32_warm", "MM-32KB\nFP32"),
        ("V11_3_int8_warm", "MM-32KB\nINT8"),
    ]
    b_pres = [(k, lbl) for k, lbl in b_items if k in benches]
    xb = np.arange(len(b_pres))
    bps_1t = [benches[k]["boards_per_sec_1t"] for k, _ in b_pres]
    bps_mt = [benches[k]["boards_per_sec_mt"] for k, _ in b_pres]
    axC.bar(xb - 0.18, bps_1t, width=0.35, color="#4cc9f0", label="1-Core CPU boards/s (warm PCG)")
    nt_lbl = benches[b_pres[0][0]].get("threads", 8) if b_pres else 8
    axC.bar(xb + 0.18, bps_mt, width=0.35, color="#80ed99", label=f"{nt_lbl}-Core CPU boards/s (warm PCG)")
    axC.axhline(8896.0, color="#ffd166", ls="--", lw=1.6, label="@cirnosad ref (8,896 boards/s)")
    axC.set_yscale("log")
    for xi, v1, vm in zip(xb, bps_1t, bps_mt):
        axC.text(xi - 0.18, v1 * 1.15, f"{v1:.0f}", ha="center", fontsize=7.5, fontweight="bold")
        axC.text(xi + 0.18, vm * 1.15, f"{vm:.0f}", ha="center", fontsize=7.5)
    axC.set_xticks(xb); axC.set_xticklabels([lbl for _, lbl in b_pres], fontsize=8.0)
    axC.set_ylabel("CPU Throughput (boards/s, log scale)")
    par_i8 = full_res["phase3_parity"].get("V11_3_MicroMacro_32KB_int8", {})
    par_f3 = full_res["phase3_parity"].get("V11_3_MicroMacro_32KB_fp32", {})
    axC.set_title(
        f"C. Fused C++20 SIMD CPU Speed | MM-32K Parity: FP32={par_f3.get('max_v_diff',0):.1e}, INT8={par_i8.get('max_v_diff',0):.2e}",
        fontweight="bold", fontsize=9.5,
    )
    axC.grid(axis="y", alpha=0.2); axC.legend(fontsize=7.5, loc="upper right", framealpha=0.85)

    # --- Panel D: Korobochka Equal-Clock Gauntlet (5 / 20 / 50 ms) vs Vanilla & Save-Bridge RAVE ---
    axD = fig.add_subplot(gs[1, 1])
    ms_pts = [5, 20, 50]
    eq = full_res["phase3_equal_clock"]
    series = [
        ("V11_3_int8_vs_Vanilla",    "MM-32KB INT8 vs Vanilla-RAVE",    "#80ed99", "-o",  2.5),
        ("V11_3_int8_vs_SaveBridge", "MM-32KB INT8 vs SaveBridge-RAVE", "#4cc9f0", "--s", 2.4),
        ("V11_2_int8_vs_Vanilla",    "CW+WB 2KB INT8 vs Vanilla-RAVE",  "#c77dff", "-.^", 2.1),
        ("V11_2_int8_vs_SaveBridge", "CW+WB 2KB INT8 vs SaveBridge-RAVE","#f77f00", ":v",  2.0),
    ]
    for pref, lbl, col, st, lw in series:
        ys, los, his = [], [], []
        ok = True
        for ms in ms_pts:
            k = f"{pref}_{ms}ms"
            if k not in eq:
                ok = False; break
            r = eq[k]
            ys.append(r["win_rate"] * 100.0)
            los.append((r["win_rate"] - r["ci95"][0]) * 100.0)
            his.append((r["ci95"][1] - r["win_rate"]) * 100.0)
        if ok:
            axD.errorbar(ms_pts, ys, yerr=[los, his], fmt=st, color=col, lw=lw, capsize=4, label=lbl)
    # Korobochka reference line: 78.1% / 65.6% / 68.8%
    axD.plot(ms_pts, [78.1, 65.6, 68.8], "*--", color="#ffd166", lw=2.0, ms=9, label="@cirnosad ref (78.1 / 65.6 / 68.8%)")
    axD.axhline(50.0, color="white", ls=":", lw=1.0, alpha=0.5)
    axD.set_xticks(ms_pts); axD.set_xticklabels(["5 ms", "20 ms", "50 ms"])
    axD.set_ylim(0, 105); axD.set_xlabel("Equal CPU Wall-Clock Time Budget per Move (1 Core)")
    axD.set_ylabel("Win Rate vs Calibrated C++ RAVE (%, 200g ± 95% CI)")
    axD.set_title("D. Korobochka Equal-Clock 9×9 Gauntlet (Unified PUCT-MCTS + FPU)", fontweight="bold")
    axD.grid(alpha=0.2); axD.legend(fontsize=7.3, loc="lower left", framealpha=0.85)

    out_p = str(FIG_DIR / "fig15_v11_hex9_korobochka_climb.png")
    fig.savefig(out_p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {out_p}", flush=True)
    return out_p


def main():
    t0_all = time.perf_counter()
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    print("=== PROTOCOL v11-HEX PHASE 3: FUSED C++20 SIMD PARITY, SPEED & EQUAL-CLOCK GAUNTLET ===", flush=True)

    # Load Phase 1 & Phase 2 summaries
    p1_cal = json.loads((RES_DIR / "phase1_calibration.json").read_text()) if (RES_DIR / "phase1_calibration.json").exists() else {}
    p2_models = {}
    for nm in V11_HEX_MODELS:
        p = RES_DIR / f"{nm}.done.json"
        if p.exists():
            p2_models[nm] = json.loads(p.read_text())

    # ------------------------------------------------------------------
    # 3.1 Exact Parity Verification (FP32 < 1e-5, Gauss-Markov INT8 < 1e-2)
    # ------------------------------------------------------------------
    print("\n--- [3.1] C++20 SIMD vs PyTorch Parity Gates ---", flush=True)
    parity_res = {}
    for nm, tags in [
        ("V11_0_WallBatt_1KB",          ["fp32"]),
        ("V11_1_SparseCW_2KB",          ["fp32", "int8"]),
        ("V11_2_SparseCW_WallBatt_2KB", ["fp32", "int8"]),
        ("V11_3_MicroMacro_32KB",       ["fp32", "int8"]),
        ("V11_3_NoPrecess",             ["fp32", "int8"]),
    ]:
        ref_p = str(CKPT_DIR / f"{nm}_parity_ref.bin")
        for tag in tags:
            bp = str(CKPT_DIR / f"{nm}_{tag}.bin")
            if Path(bp).exists() and Path(ref_p).exists():
                parity_res[f"{nm}_{tag}"] = run_cpp_json(["parity", bp, ref_p], f"PARITY {nm}_{tag}")

    # ------------------------------------------------------------------
    # 3.2 Pure-CPU Single-Thread & 16-Thread Throughput Audit
    # ------------------------------------------------------------------
    print("\n--- [3.2] Pure-CPU Throughput Audit (1-Core & 16-Core, Cold vs Warm PCG) ---", flush=True)
    bench_res = {}
    bench_specs = [
        ("V11_0_fp32_cold", "V11_0_WallBatt_1KB_fp32.bin",          9, 3000, 0),
        ("V11_0_fp32_warm", "V11_0_WallBatt_1KB_fp32.bin",          9, 3000, 1),
        ("V11_1_int8_cold", "V11_1_SparseCW_2KB_int8.bin",          9, 1000, 0),
        ("V11_2_fp32_cold", "V11_2_SparseCW_WallBatt_2KB_fp32.bin", 9, 1000, 0),
        ("V11_2_fp32_warm", "V11_2_SparseCW_WallBatt_2KB_fp32.bin", 9, 1000, 1),
        ("V11_2_int8_cold", "V11_2_SparseCW_WallBatt_2KB_int8.bin", 9, 1000, 0),
        ("V11_2_int8_warm", "V11_2_SparseCW_WallBatt_2KB_int8.bin", 9, 1000, 1),
        ("V11_3_fp32_cold", "V11_3_MicroMacro_32KB_fp32.bin",       9,  300, 0),
        ("V11_3_fp32_warm", "V11_3_MicroMacro_32KB_fp32.bin",       9,  300, 1),
        ("V11_3_int8_cold", "V11_3_MicroMacro_32KB_int8.bin",       9,  300, 0),
        ("V11_3_int8_warm", "V11_3_MicroMacro_32KB_int8.bin",       9,  300, 1),
    ]
    for key, fname, L, ne, wp in bench_specs:
        bp = str(CKPT_DIR / fname)
        if Path(bp).exists():
            bench_res[key] = run_cpp_json(["bench", bp, str(L), str(ne), str(wp)], f"BENCH {key}")

    # ------------------------------------------------------------------
    # 3.3 Secondary Zero-Search Check (@shaunr80): 0-ply vs 250 / 750 / 2,000-sim RAVE!
    # ------------------------------------------------------------------
    print("\n--- [3.3] Zero-Search 0-Ply vs 250 / 750 / 2,000-Sim RAVE (@shaunr80 Check) ---", flush=True)
    zero_search = {}
    for mkey, fname in [
        ("V11_0_WB1KB",   "V11_0_WallBatt_1KB_fp32.bin"),
        ("V11_2_2KB_i8",  "V11_2_SparseCW_WallBatt_2KB_int8.bin"),
        ("V11_3_32KB_i8", "V11_3_MicroMacro_32KB_int8.bin"),
    ]:
        bp = str(CKPT_DIR / fname)
        for rmode in ("vanilla", "savebridge"):
            for rsims in (250, 750, 2000):
                k = f"{mkey}_0ply_vs_{rmode}_{rsims}"
                zero_search[k] = run_cpp_json(
                    ["match_rave", bp, rmode, "0ply", "0", str(rsims), "200", "9", "10"],
                    f"0PLY {k}",
                )

    # ------------------------------------------------------------------
    # 3.4 Equal-Simulation Physics Showdown (9x9 & Zero-Shot 11x11, 200 games each!)
    # ------------------------------------------------------------------
    print("\n--- [3.4] Equal-Simulation Physics Showdown (9x9 & Zero-Shot 11x11) ---", flush=True)
    eq_sim = {}
    b_mm32_i8 = str(CKPT_DIR / "V11_3_MicroMacro_32KB_int8.bin")
    b_mm32_f3 = str(CKPT_DIR / "V11_3_MicroMacro_32KB_fp32.bin")
    b_noprec  = str(CKPT_DIR / "V11_3_NoPrecess_int8.bin")
    b_cw2_i8  = str(CKPT_DIR / "V11_2_SparseCW_WallBatt_2KB_int8.bin")
    b_wb1     = str(CKPT_DIR / "V11_0_WallBatt_1KB_fp32.bin")

    # C++ H2H physics ablations (9x9 & 11x11)
    h2h_specs = [
        ("V11_3_i8_vs_f3_9x9_0ply",       b_mm32_i8, b_mm32_f3, "0ply", 0,  200, 9),
        ("V11_3_i8_vs_NoPrec_9x9_0ply",   b_mm32_i8, b_noprec,  "0ply", 0,  200, 9),
        ("V11_3_i8_vs_NoPrec_9x9_50sim",  b_mm32_i8, b_noprec,  "sims", 50, 200, 9),
        ("V11_3_i8_vs_NoPrec_11x11_0ply", b_mm32_i8, b_noprec,  "0ply", 0,  200, 11),
        ("V11_3_i8_vs_V11_2_9x9_0ply",    b_mm32_i8, b_cw2_i8,  "0ply", 0,  200, 9),
        ("V11_3_i8_vs_V11_2_9x9_50sim",   b_mm32_i8, b_cw2_i8,  "sims", 50, 200, 9),
        ("V11_3_i8_vs_WB1KB_9x9_0ply",    b_mm32_i8, b_wb1,     "0ply", 0,  200, 9),
    ]
    for k, a, b, md, bud, ng, L in h2h_specs:
        eq_sim[k] = run_cpp_json(["match_models", a, b, md, str(bud), str(ng), str(L), "10"], f"H2H {k}")

    # Equal-sim vs SaveBridge-RAVE & Vanilla-RAVE (50 sims & 200 sims on 9x9, plus 50 sims zero-shot 11x11!)
    for k, bp, rm, md, hb, ob, ng, L in [
        ("V11_3_i8_50s_vs_SB_50s_9x9",    b_mm32_i8, "savebridge", "sims", 50,  50,  200, 9),
        ("V11_3_i8_200s_vs_SB_200s_9x9",  b_mm32_i8, "savebridge", "sims", 200, 200, 200, 9),
        ("V11_3_i8_50s_vs_SB_50s_11x11",  b_mm32_i8, "savebridge", "sims", 50,  50,  200, 11),
        ("V11_2_i8_50s_vs_SB_50s_9x9",    b_cw2_i8,  "savebridge", "sims", 50,  50,  200, 9),
    ]:
        eq_sim[k] = run_cpp_json(["match_rave", bp, rm, md, str(hb), str(ob), str(ng), str(L), "10"], f"EQSIM {k}")

    # GPU Batched H2H vs PyTorch V11_4_HexCNN_32k_Muon (0-ply & 1-ply on BOTH 9x9 & zero-shot 11x11!)
    m_mm32 = build_v11_hex_model(
        "V11_3_MicroMacro_32KB", dev,
        dt=float(p2_models["V11_3_MicroMacro_32KB"]["dt"]),
        spin_iters=int(p2_models["V11_3_MicroMacro_32KB"]["spin_iters"]),
    )
    m_mm32.load_state_dict(torch.load(CKPT_DIR / "V11_3_MicroMacro_32KB_best.pt", map_location=dev, weights_only=True))
    m_cw2 = build_v11_hex_model(
        "V11_2_SparseCW_WallBatt_2KB", dev,
        dt=float(p2_models["V11_2_SparseCW_WallBatt_2KB"]["dt"]),
        spin_iters=int(p2_models["V11_2_SparseCW_WallBatt_2KB"]["spin_iters"]),
    )
    m_cw2.load_state_dict(torch.load(CKPT_DIR / "V11_2_SparseCW_WallBatt_2KB_best.pt", map_location=dev, weights_only=True))
    m_cnn = build_v11_hex_model("V11_4_HexCNN_32k_Muon", dev)
    m_cnn.load_state_dict(torch.load(CKPT_DIR / "V11_4_HexCNN_32k_Muon_best.pt", map_location=dev, weights_only=True))

    eq_sim["V11_3_vs_HexCNN32k_9x9_0ply"]   = play_batched_gpu_hex_match("V11_3_MicroMacro_32KB", m_mm32, "V11_4_HexCNN_32k_Muon", m_cnn, 9,  "0ply", 200, dev, seed=1131)
    eq_sim["V11_3_vs_HexCNN32k_9x9_1ply"]   = play_batched_gpu_hex_match("V11_3_MicroMacro_32KB", m_mm32, "V11_4_HexCNN_32k_Muon", m_cnn, 9,  "1ply", 200, dev, seed=1132)
    eq_sim["V11_3_vs_HexCNN32k_11x11_0ply"] = play_batched_gpu_hex_match("V11_3_MicroMacro_32KB", m_mm32, "V11_4_HexCNN_32k_Muon", m_cnn, 11, "0ply", 200, dev, seed=1133)
    eq_sim["V11_2_vs_HexCNN32k_9x9_0ply"]   = play_batched_gpu_hex_match("V11_2_SparseCW_WB_2KB", m_cw2,  "V11_4_HexCNN_32k_Muon", m_cnn, 9,  "0ply", 200, dev, seed=1134)
    eq_sim["V11_2_vs_HexCNN32k_11x11_0ply"] = play_batched_gpu_hex_match("V11_2_SparseCW_WB_2KB", m_cw2,  "V11_4_HexCNN_32k_Muon", m_cnn, 11, "0ply", 200, dev, seed=1135)

    # ------------------------------------------------------------------
    # 3.5 The Korobochka Equal-Clock Gauntlet (5 ms, 20 ms, 50 ms — 8 uncontended cores < 10.2 vCPU cgroup!)
    # ------------------------------------------------------------------
    print("\n--- [3.5] THE KOROBOCHKA EQUAL-CLOCK 9x9 GAUNTLET (5 / 20 / 50 ms, 200g each!) ---", flush=True)
    eq_clock = {}
    for pref, bp in [
        ("V11_3_int8", b_mm32_i8),
        ("V11_2_int8", b_cw2_i8),
    ]:
        for rmode, rlbl in (("vanilla", "Vanilla"), ("savebridge", "SaveBridge")):
            for ms in (5, 20, 50):
                k = f"{pref}_vs_{rlbl}_{ms}ms"
                # Use 8 threads strictly below 10.2 vCPU cgroup quota -> ZERO CFS throttling, exact equal-clock timing!
                eq_clock[k] = run_cpp_json(
                    ["match_rave", bp, rmode, "ms", str(ms), str(ms), "200", "9", "8"],
                    f"EQCLK {k}",
                )

    # Assemble full results JSON + render Figure 15!
    d9_raw = torch.load("data/hex9_oracle_80k.pt", map_location="cpu", weights_only=True)
    # Pick an interesting midgame 9x9 board (ply ~ 18..24) for Panel B Wall-Battery X-ray
    plies = d9_raw["plies"]
    mid_idx = int(torch.where((plies >= 18) & (plies <= 24))[0][0].item())
    sample_b = d9_raw["boards"][mid_idx]

    full_res = {
        "hardware": query_gpu_telemetry(),
        "phase1_calibration": p1_cal,
        "phase2_models": p2_models,
        "phase3_parity": parity_res,
        "phase3_bench": bench_res,
        "phase3_zero_search_shaunr80": zero_search,
        "phase3_equal_sim": eq_sim,
        "phase3_equal_clock": eq_clock,
        "phase3_sec": round(time.perf_counter() - t0_all, 1),
    }
    fig15_p = render_fig15(full_res, sample_b)
    full_res["fig15_path"] = fig15_p
    atomic_json_save(full_res, RES_DIR / "v11_hex_results.json")
    Path("DONE_V11_ALL").write_text(f"DONE_V11_ALL {time.ctime()}\n")
    print(f"\n=== PROTOCOL v11-HEX PHASE 3 COMPLETE in {full_res['phase3_sec']}s -> results/v11_hex/v11_hex_results.json + DONE_V11_ALL ===", flush=True)


if __name__ == "__main__":
    main()
