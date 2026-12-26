"""
Protocol v12 Wave 3 — C++20 True-W8A8->INT32 SIMD Parity & Speed Audit,
Strict <=5ms Equal-Clock Gauntlet (5 / 20 / 50 ms vs Vanilla-RAVE & SaveBridge-RAVE),
Fair GPU-Batched H2H vs V12_HexCNN_32k_WithWB_Muon (9x9 & 11x11),
and Publication-Grade Figure 16 (`results/figures/fig16_v12_living_growing_brain.png`).

Supports `--plot-only` for fast local Figure 16 polishing after sync_back!
"""
from __future__ import annotations

import argparse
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
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from experiments.run_v11_hex_phase3 import play_batched_gpu_hex_match, wilson_ci95
from experiments.run_v12 import (
    ARMS_12A,
    CKPT_DIR,
    DT_V12,
    K_12A,
    MODELS_12B,
    P_12A,
    RES_DIR,
    SEEDS_12A,
    SI_V12,
    build_12b_model,
)
from lab.core.hex_v12_pure import HexEquivariantCNNWithWB, HexPureV12Single
from lab.core.hex_wall_battery import compute_hex_wall_battery
from lab.infra.gpu_queue import atomic_json_save, configure_runtime, query_gpu_telemetry


FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
BIN_V12 = "./native/bin_hex9_v12"


def run_cpp_v12(args: list[str], tag: str) -> dict:
    cmd = [BIN_V12] + args
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
    line = lines[-1]
    d = json.loads(line)
    print(f"  [{tag}] ({time.perf_counter()-t0:5.1f}s) {line}", flush=True)
    return d


def load_12a_checkpoint(arm: str, seed: int, dev: torch.device) -> torch.nn.Module:
    ckpt_p = CKPT_DIR / f"{arm}__s{seed}_best.pt"
    ck = torch.load(ckpt_p, map_location=dev, weights_only=True)
    if arm == "V12_HexCNN_32k_WithWB_Muon":
        m = HexEquivariantCNNWithWB(d_half=32, n_layers=5, dropout=0.05, pcg_iters=16).to(dev)
    else:
        C = int(ck.get("C", 32))
        C_priv = int(ck.get("C_priv", 8))
        P = int(ck.get("P_spec", P_12A))
        K = int(ck.get("K", K_12A))
        dt = float(ck.get("dt", DT_V12))
        si = int(ck.get("spin_iters", SI_V12))
        m = HexPureV12Single(
            C=C, C_priv=C_priv, P_spec=P, K=K, dt=dt, spin_iters=si,
            use_wall_battery=True, use_live_2br=True, use_living_glia=False,
            edge_melt_mode="none", use_mass_weights=True, T0=0.0,
        ).to(dev)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def load_12b_checkpoint(name: str, dev: torch.device) -> torch.nn.Module:
    m = build_12b_model(name, dev)
    # Disable stochastic T0 during evaluation
    if hasattr(m, "stage"):
        m.stage.T0 = 0.0
    if hasattr(m, "micro"):
        m.micro.T0 = 0.0
        m.macro.T0 = 0.0
    sd = torch.load(CKPT_DIR / f"{name}_best.pt", map_location=dev, weights_only=True)
    m.load_state_dict(sd)
    m.eval()
    return m


# ============================================================
# Figure 16 Renderer (`results/figures/fig16_v12_living_growing_brain.png`)
# ============================================================

def render_fig16(full_res: dict) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(20.0, 13.6), dpi=165)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)
    fig.suptitle(
        "Fig 16 · Protocol v12 — Rung-7 Exact WFR Mitosis, Rung-5 Living Glia & Edge Melting, and True-W8A8→INT32 SIMD",
        fontsize=14.0, fontweight="bold", y=0.985,
    )

    w1 = full_res.get("wave1_12a", {}).get("arms", {})
    w2 = full_res.get("wave2_12b", {}).get("models", {})
    w3_bench = full_res.get("wave3_bench", {})
    w3_par = full_res.get("wave3_parity", {})

    # ------------------------------------------------------------
    # Panel A: 12A 3-Seed Mean ± SD Learning Curves vs Cumulative GFLOPs
    # ------------------------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    arm_style = [
        ("V12A_Grow_WFR_Cryst",        "Grow WFR + Cryst (8→32)",   "#80ed99", "-o",  2.4),
        ("V12A_Grow_Random",           "Grow Random (8→32)",        "#f77f00", "--s", 2.0),
        ("V12A_Fixed_EqualFLOP",       "Fixed C=32 Equal-FLOP",     "#4cc9f0", "-.^", 2.1),
        ("V12A_Fixed_FullEpochs",      "Fixed C=32 Full-Epochs",    "#c77dff", "-D",  2.0),
        ("V12_HexCNN_32k_WithWB_Muon", "HexCNN 31.3K + WB (Muon)",  "#ff595e", ":x",  2.0),
    ]
    split_x_marked = []
    for arm, lbl, col, fmt, lw in arm_style:
        if arm not in w1:
            continue
        seeds_d = w1[arm].get("seeds", {})
        if not seeds_d:
            continue
        # Align curves by index (all seeds share exact eval steps!)
        c_lists = [sd["curve"] for sd in seeds_d.values() if sd.get("curve")]
        if not c_lists:
            continue
        min_len = min(len(cl) for cl in c_lists)
        xs = np.array([c_lists[0][i]["cum_gflops"] for i in range(min_len)], dtype=np.float64)
        ys9 = np.array([[cl[i]["val9_mse"] for i in range(min_len)] for cl in c_lists], dtype=np.float64)
        mu9 = ys9.mean(axis=0)
        sd9 = ys9.std(axis=0, ddof=1) if ys9.shape[0] > 1 else np.zeros_like(mu9)
        axA.plot(xs, mu9, fmt, color=col, lw=lw, ms=4.2, label=f"{lbl} (test={w1[arm]['test_9x9_mse']['mean']:.4f})")
        if ys9.shape[0] > 1:
            axA.fill_between(xs, mu9 - sd9, mu9 + sd9, color=col, alpha=0.14)
        if arm == "V12A_Grow_WFR_Cryst":
            s0 = next(iter(seeds_d.values()))
            for se in s0.get("split_events", []):
                split_x_marked.append((se["cum_gflops"], f"{se['C_old']}→{se['C_new']}", se["birth_gate"]["dL_birth"]))

    ymax_a = axA.get_ylim()[1]
    for sx, slbl, dl in split_x_marked:
        axA.axvline(sx, color="#ffd166", ls=":", lw=1.2, alpha=0.8)
        axA.text(sx + 1.5, ymax_a * 0.92, f"{slbl}\nΔL={dl:+.1e}", fontsize=6.8, color="#ffd166", va="top")

    axA.set_xlabel("Cumulative Compute (GFLOPs)")
    axA.set_ylabel("9×9 Validation Value MSE (↓ better, 3-seed mean ± SD)")
    axA.set_title("A. 12A Rung-7 Exact WFR Mitosis vs Fixed-Width & Fair WB-CNN", fontweight="bold", fontsize=10.5)
    axA.grid(alpha=0.2)
    axA.legend(fontsize=7.3, loc="upper right", framealpha=0.86)

    # ------------------------------------------------------------
    # Panel B: Early-Basis Retention (Top) + sigma_1 / Crystallization / Mass (Bottom)
    # ------------------------------------------------------------
    gsB = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.0, 1.05], hspace=0.40)
    axB1 = fig.add_subplot(gsB[0, 0])
    for arm, lbl, col, fmt in [
        ("V12A_Grow_WFR_Cryst", "Grow WFR + Cryst", "#80ed99", "-o"),
        ("V12A_Grow_Random",    "Grow Random",      "#f77f00", "--s"),
    ]:
        if arm not in w1:
            continue
        seeds_d = w1[arm].get("seeds", {})
        c_lists = [[p for p in sd.get("curve", []) if p.get("basis_retention") is not None] for sd in seeds_d.values()]
        c_lists = [cl for cl in c_lists if cl]
        if not c_lists:
            continue
        ml = min(len(cl) for cl in c_lists)
        xs = np.array([c_lists[0][i]["step"] for i in range(ml)], dtype=np.float64)
        ys = np.array([[cl[i]["basis_retention"] for i in range(ml)] for cl in c_lists], dtype=np.float64)
        mu = ys.mean(axis=0)
        sd = ys.std(axis=0, ddof=1) if ys.shape[0] > 1 else np.zeros_like(mu)
        axB1.plot(xs, mu, fmt, color=col, lw=2.1, ms=4.5, label=f"{lbl} (final R²={mu[-1]:.3f})")
        if ys.shape[0] > 1:
            axB1.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.16)
    axB1.set_ylim(0.50, 1.03)
    axB1.set_xlabel("Training Step (post C=8 split)")
    axB1.set_ylabel("Early-Basis R²")
    axB1.set_title("B1. Early-Basis Retention ('Infantile Amnesia' Probe, 3 Seeds)", fontweight="bold", fontsize=9.8)
    axB1.grid(alpha=0.2); axB1.legend(fontsize=7.6, loc="lower left", framealpha=0.85)

    axB2 = fig.add_subplot(gsB[1, 0])
    wfr_seeds = w1.get("V12A_Grow_WFR_Cryst", {}).get("seeds", {})
    s_ref = wfr_seeds.get("42") or (next(iter(wfr_seeds.values())) if wfr_seeds else None)
    if s_ref and s_ref.get("split_events"):
        # Pick 16->24 split (16 channels) or last split with sigmas
        se_list = [se for se in s_ref["split_events"] if se.get("sigmas")]
        se_show = se_list[1] if len(se_list) >= 2 else se_list[0]
        sigs = np.array(se_show["sigmas"], dtype=np.float64)
        order_idx = np.argsort(sigs)[::-1]
        sigs_sorted = sigs[order_idx]
        split_set = set(se_show.get("split_channels", []))
        colors = ["#80ed99" if int(idx) in split_set else "#4cc9f0" for idx in order_idx]
        xch = np.arange(len(sigs_sorted))
        axB2.bar(xch, sigs_sorted, color=colors, width=0.72, alpha=0.9)
        axB2.set_xticks(xch)
        axB2.set_xticklabels([f"c{int(i)}" for i in order_idx], fontsize=7.0)
        axB2.set_ylabel("Contradiction σ₁(a)")
        n_melt = len(s_ref.get("melted_history", []))
        axB2.set_title(
            f"B2. H_WFR Contradiction Spectrum at {se_show['C_old']}→{se_show['C_new']} (Green=Split, Blue=Retained/Cooled; Melted={n_melt})",
            fontweight="bold", fontsize=9.2,
        )
        # Overlay final mass distribution w_a on twin axis if available
        w_tr = s_ref.get("w_trajectories", [])
        if w_tr:
            w_fin = np.array(w_tr[-1]["w"][:len(sigs_sorted)], dtype=np.float64)
            axB2t = axB2.twinx()
            axB2t.plot(xch, w_fin[order_idx], "o--", color="#ffd166", lw=1.6, ms=3.5, label="Final mass w_a")
            axB2t.set_ylabel("Final w_a", color="#ffd166", fontsize=8.0)
            axB2t.tick_params(axis="y", colors="#ffd166", labelsize=7.5)
        axB2.grid(axis="y", alpha=0.2)
    else:
        axB2.text(0.5, 0.5, "No WFR split diagnostics available", ha="center", va="center", transform=axB2.transAxes)

    # ------------------------------------------------------------
    # Panel C: 12B Living Glia alpha(x) Heatmap + Spatial Edge Melting b_e(t) Overlay!
    # ------------------------------------------------------------
    axC = fig.add_subplot(gs[1, 0])
    xr = w2.get("V12B_3_LivingGlia_EdgeMelt_Living", {}).get("xray") or w2.get("V12B_2_EdgeMelt_Adiab", {}).get("xray")
    if xr and "alpha_map" in xr:
        amap = np.array(xr["alpha_map"], dtype=np.float64)
        b_np = np.array(xr["board"], dtype=np.int8)
        im = axC.imshow(amap, cmap="magma", interpolation="nearest", alpha=0.88)
        cb = fig.colorbar(im, ax=axC, fraction=0.046, pad=0.03)
        cb.set_label("Local Living Glia α(x, K)", fontsize=8.2)
        # Overlay Compartment-3 1-ring spatial bonds b_e(K)
        if "b_1r" in xr and "e1_u" in xr:
            b1 = np.array(xr["b_1r"], dtype=np.float64)
            eu = xr["e1_u"]
            ev = xr["e1_v"]
            bmin, bmean = float(b1.min()), float(b1.mean())
            thresh = min(0.92, bmean - 0.5 * max(b1.std(), 1e-4))
            for u, v, bv in zip(eu, ev, b1):
                ru, cu = u // 9, u % 9
                rv, cv = v // 9, v % 9
                if bv < thresh:
                    axC.plot([cu, cv], [ru, rv], "--", color="#ffbe0b", lw=2.2, alpha=0.95, zorder=3)
                else:
                    axC.plot([cu, cv], [ru, rv], "-", color="#4cc9f0", lw=0.65, alpha=0.25, zorder=2)
            b_title = f"min(b_1r)={bmin:.3f}, mean={bmean:.3f} (Dashed Gold = Melted Edges)"
        else:
            b_title = "Living Glia α(x, K)"
        for r in range(9):
            for c in range(9):
                if b_np[r, c] == 1:
                    axC.scatter([c], [r], s=145, color="#ff595e", edgecolors="white", linewidths=1.2, zorder=5)
                elif b_np[r, c] == -1:
                    axC.scatter([c], [r], s=145, color="#4cc9f0", edgecolors="white", linewidths=1.2, zorder=5)
        axC.set_xticks(range(9)); axC.set_yticks(range(9))
        axC.set_title(f"C. 12B Contested 9×9 Cut X-Ray: Living Glia α(x) + Edge Melt | {b_title}", fontweight="bold", fontsize=9.2)
    else:
        axC.text(0.5, 0.5, "No 12B spatial X-ray data", ha="center", va="center", transform=axC.transAxes)

    # ------------------------------------------------------------
    # Panel D: 12B Overall vs Top-10% Contradiction-Cut MSE (Top) + True-W8A8 Speedup (Bottom)
    # ------------------------------------------------------------
    gsD = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[1.15, 0.90], hspace=0.45)
    axD1 = fig.add_subplot(gsD[0, 0])
    order_12b = [
        ("V12B_0_PurifiedBase",               "Base\n(24c)"),
        ("V12B_1_LivingGlia",                 "+Living\nGlia"),
        ("V12B_2_EdgeMelt_Adiab",             "+EdgeMelt\n(τ=0)"),
        ("V12B_3_LivingGlia_EdgeMelt_Living", "+Glia+\nMelt(τ>0)"),
        ("V12B_4_OneWay_MicroMacro",          "OneWay\nMM(8.6K)"),
        ("V12B_4_Reciprocal_MicroMacro",      "Recip\nMM(8.6K)"),
    ]
    pres_b = [(k, lbl) for k, lbl in order_12b if k in w2]
    if pres_b:
        xb = np.arange(len(pres_b))
        all9 = [w2[k]["test_9x9"]["val_mse"] for k, _ in pres_b]
        cut9 = [w2[k]["test_9x9_top10cut"]["val_mse"] for k, _ in pres_b]
        cut11 = [w2[k]["zs_11x11_top10cut"]["val_mse"] for k, _ in pres_b]
        axD1.bar(xb - 0.25, all9, width=0.24, color="#80ed99", label="9×9 All MSE (↓)")
        axD1.bar(xb,        cut9, width=0.24, color="#ffd166", label="9×9 Top-10% Cut MSE (↓)")
        axD1.bar(xb + 0.25, cut11, width=0.24, color="#4cc9f0", label="11×11 Top-10% Cut MSE (↓)")
        for xi, v1, v2, v3 in zip(xb, all9, cut9, cut11):
            axD1.text(xi - 0.25, v1 + 0.001, f"{v1:.3f}", ha="center", fontsize=6.5)
            axD1.text(xi,        v2 + 0.001, f"{v2:.3f}", ha="center", fontsize=6.5, fontweight="bold")
            axD1.text(xi + 0.25, v3 + 0.001, f"{v3:.3f}", ha="center", fontsize=6.5)
        axD1.set_xticks(xb); axD1.set_xticklabels([lbl for _, lbl in pres_b], fontsize=7.6)
        axD1.set_ylim(0, max(max(cut9), max(cut11)) * 1.25)
        axD1.set_ylabel("Value MSE (↓)")
        axD1.set_title("D1. 12B Rung-5 Ablations: Overall vs Top-10% Contradiction Cuts (9×9 & 11×11)", fontweight="bold", fontsize=9.4)
        axD1.grid(axis="y", alpha=0.2); axD1.legend(fontsize=7.2, loc="upper right", ncol=3, framealpha=0.85)

    axD2 = fig.add_subplot(gsD[1, 0])
    # Collect FP32 vs True-W8A8->INT32 1-core warm boards/s pairs
    pairs = [
        ("V12B_0_PurifiedBase",               "12B Base (C=24)"),
        ("V12B_3_LivingGlia_EdgeMelt_Living", "12B Glia+Melt"),
        ("V12A_Grow_WFR_Cryst__s42",          "12A WFR (C=32)"),
        ("V12A_Fixed_FullEpochs__s42",        "12A Fixed (C=32)"),
    ]
    pres_sp = [(k, lbl) for k, lbl in pairs if f"{k}_fp32_warm" in w3_bench and f"{k}_int8_warm" in w3_bench]
    if pres_sp:
        xs_p = np.arange(len(pres_sp))
        f32_bps = [w3_bench[f"{k}_fp32_warm"]["boards_per_sec_1t"] for k, _ in pres_sp]
        i8_bps = [w3_bench[f"{k}_int8_warm"]["boards_per_sec_1t"] for k, _ in pres_sp]
        axD2.bar(xs_p - 0.18, f32_bps, width=0.34, color="#4cc9f0", label="FP32 FMA (1-Core warm)")
        axD2.bar(xs_p + 0.18, i8_bps,  width=0.34, color="#80ed99", label="True W8A8→INT32 (1-Core warm)")
        axD2.axhline(1443.0, color="#ff595e", ls="--", lw=1.3, label="v11 V11_2 ref (1,443 b/s)")
        for xi, vf, vi in zip(xs_p, f32_bps, i8_bps):
            sp = vi / max(vf, 1e-6)
            axD2.text(xi - 0.18, vf + 40, f"{vf:.0f}", ha="center", fontsize=7.2)
            axD2.text(xi + 0.18, vi + 40, f"{vi:.0f}\n({sp:.2f}×)", ha="center", fontsize=7.2, fontweight="bold")
        axD2.set_xticks(xs_p); axD2.set_xticklabels([lbl for _, lbl in pres_sp], fontsize=7.6)
        axD2.set_ylim(0, max(max(f32_bps), max(i8_bps), 1500.0) * 1.32)
        axD2.set_ylabel("1-Core boards/s")
        # Parity badge from first model
        k0 = pres_sp[0][0]
        p_i8 = w3_par.get(f"{k0}_int8", {})
        axD2.set_title(
            f"D2. C++20 True-W8A8→INT32 vs FP32 1-Core CPU Speed (v_diff={p_i8.get('max_v_diff', 0):.2e}, T1={p_i8.get('top1_agree', 0)}/16)",
            fontweight="bold", fontsize=9.2,
        )
        axD2.grid(axis="y", alpha=0.2); axD2.legend(fontsize=7.0, loc="upper right", framealpha=0.85)

    out_p = str(FIG_DIR / "fig16_v12_living_growing_brain.png")
    fig.savefig(out_p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {out_p}", flush=True)
    return out_p


# ============================================================
# Main Wave 3 Orchestrator
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    res_path = RES_DIR / "v12_results.json"
    if args.plot_only:
        full_res = json.loads(res_path.read_text())
        render_fig16(full_res)
        return

    t0_all = time.perf_counter()
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    print("=== PROTOCOL v12 WAVE 3: C++20 TRUE-W8A8->INT32 SIMD, EQUAL-CLOCK GAUNTLET & FAIR WB-CNN H2H ===", flush=True)

    w1_sum = json.loads((RES_DIR / "wave1_12a_summary.json").read_text()) if (RES_DIR / "wave1_12a_summary.json").exists() else {"arms": {}}
    w2_sum = json.loads((RES_DIR / "wave2_12b_summary.json").read_text()) if (RES_DIR / "wave2_12b_summary.json").exists() else {"models": {}}
    cuts = json.loads((RES_DIR / "contradiction_cut_indices.json").read_text()) if (RES_DIR / "contradiction_cut_indices.json").exists() else {}

    # ------------------------------------------------------------
    # 3.1 C++20 True-W8A8 -> INT32 vs FP32 Parity Gates (exact float32 WB ref!)
    # ------------------------------------------------------------
    print("\n--- [3.1] C++20 True-W8A8->INT32 vs FP32 Parity Gates ---", flush=True)
    import struct
    exported_tags = [
        "V12A_Grow_WFR_Cryst__s42",
        "V12A_Fixed_FullEpochs__s42",
        "V12B_0_PurifiedBase",
        "V12B_1_LivingGlia",
        "V12B_2_EdgeMelt_Adiab",
        "V12B_3_LivingGlia_EdgeMelt_Living",
    ]
    parity_res = {}
    for tag in exported_tags:
        ref_p = CKPT_DIR / f"{tag}_parity_ref.bin"
        if ref_p.exists():
            # Refresh parity_ref with exact float32 Wall-Battery (avoids fp16 cache 3.9e-4 floor!)
            with open(ref_p, "rb") as f:
                B_r, L_r = struct.unpack("<II", f.read(8))
                bs_r = np.frombuffer(f.read(B_r * L_r * L_r), dtype=np.int8).reshape(B_r, L_r, L_r).copy()
            cpu = torch.device("cpu")
            bt_r = torch.from_numpy(bs_r).to(device=cpu, dtype=torch.float32)
            wb_r = compute_hex_wall_battery(bt_r, n_iters=16)
            m_ref = load_12a_checkpoint(tag[:-5], 42, cpu) if tag.endswith("__s42") else load_12b_checkpoint(tag, cpu)
            if hasattr(m_ref, "stage"):
                m_ref.stage._use_fused_triton = False
            with torch.no_grad():
                o_r = m_ref(bt_r, turn=1.0, wb=wb_r)
            with open(ref_p, "wb") as f:
                f.write(struct.pack("<II", B_r, L_r))
                f.write(bs_r.tobytes())
                f.write(o_r["v"].detach().cpu().numpy().astype(np.float32).tobytes())
                f.write(o_r["logits"].detach().cpu().numpy().astype(np.float32).tobytes())
            del m_ref
        for suf in ("fp32", "int8"):
            bp = CKPT_DIR / f"{tag}_{suf}.bin"
            if bp.exists() and ref_p.exists():
                parity_res[f"{tag}_{suf}"] = run_cpp_v12(["parity", str(bp), str(ref_p)], f"PARITY {tag}_{suf}")

    print("\n--- [3.2] C++20 Pure-CPU Throughput Audit (1-Core & 8-Core, FP32 vs True-W8A8->INT32) ---", flush=True)
    bench_res = {}
    for tag in exported_tags:
        for suf in ("fp32", "int8"):
            bp = CKPT_DIR / f"{tag}_{suf}.bin"
            if bp.exists():
                for wp, wlbl in ((1, "warm"), (0, "cold")):
                    if (wp == 0) and (tag not in ("V12B_0_PurifiedBase", "V12A_Grow_WFR_Cryst__s42")):
                        continue
                    bench_res[f"{tag}_{suf}_{wlbl}"] = run_cpp_v12(
                        ["bench", str(bp), "9", "1000", str(wp)],
                        f"BENCH {tag}_{suf}_{wlbl}",
                    )

    # ------------------------------------------------------------
    # 3.3 Strict Equal-Clock 5 / 20 / 50 ms Gauntlet (nt=8 < 13.6 vCPU cgroup!)
    # ------------------------------------------------------------
    print("\n--- [3.3] Strict <=5ms Equal-Clock 9x9 Gauntlet (200g each, nt=8 uncontended!) ---", flush=True)
    # Pick best C=24 12B single-stage model AND best C=32 12A model by 9x9 test composite (val_mse + 0.5*pol_kl)
    def _score_9x9(doc: dict) -> float:
        t9 = doc["test_9x9"]
        return float(t9["val_mse"]) + 0.50 * float(t9["pol_kl"])

    best_12b_single = min(
        [nm for nm in MODELS_12B[:4] if nm in w2_sum.get("models", {})],
        key=lambda nm: _score_9x9(w2_sum["models"][nm]),
    )
    cand_12a_s42 = []
    for arm in ("V12A_Grow_WFR_Cryst", "V12A_Fixed_FullEpochs"):
        s42 = w1_sum.get("arms", {}).get(arm, {}).get("seeds", {}).get("42")
        if s42 is not None and (CKPT_DIR / f"{arm}__s42_int8.bin").exists():
            cand_12a_s42.append((arm, s42))
    best_12a_arm = min(cand_12a_s42, key=lambda x: _score_9x9(x[1]))[0] if cand_12a_s42 else "V12A_Grow_WFR_Cryst"
    best_12a_tag = f"{best_12a_arm}__s42"

    print(f"  [SELECTED EQUAL-CLOCK HEROES] best_12a={best_12a_tag}, best_12b_single={best_12b_single}", flush=True)
    eq_clock = {}
    for tag in (best_12a_tag, best_12b_single):
        bp = CKPT_DIR / f"{tag}_int8.bin"
        if not bp.exists():
            continue
        for rmode, rlbl in (("vanilla", "Vanilla"), ("savebridge", "SaveBridge")):
            for ms in (5, 20, 50):
                k = f"{tag}_i8_vs_{rlbl}_{ms}ms"
                eq_clock[k] = run_cpp_v12(
                    ["match_rave", str(bp), rmode, str(ms), "200", "9", "8"],
                    f"EQCLK {k}",
                )

    # ------------------------------------------------------------
    # 3.4 Fair GPU-Batched H2H vs V12_HexCNN_32k_WithWB_Muon (9x9 & 11x11!)
    # ------------------------------------------------------------
    print("\n--- [3.4] Fair GPU-Batched H2H vs V12_HexCNN_32k_WithWB_Muon (seed 42, 200g each!) ---", flush=True)
    gpu_h2h = {}
    m_cnn = load_12a_checkpoint("V12_HexCNN_32k_WithWB_Muon", 42, dev)
    m_wfr = load_12a_checkpoint("V12A_Grow_WFR_Cryst", 42, dev)
    m_eqf = load_12a_checkpoint("V12A_Fixed_EqualFLOP", 42, dev)
    m_ful = load_12a_checkpoint("V12A_Fixed_FullEpochs", 42, dev)
    m_12b = load_12b_checkpoint(best_12b_single, dev)
    m_rec = load_12b_checkpoint("V12B_4_Reciprocal_MicroMacro", dev)
    m_ow  = load_12b_checkpoint("V12B_4_OneWay_MicroMacro", dev)

    # 12A vs Fair WB-CNN & vs Fixed_EqualFLOP
    gpu_h2h["WFR_Cryst_vs_WBCNN_9x9_0ply"]   = play_batched_gpu_hex_match("V12A_Grow_WFR_Cryst_s42", m_wfr, "V12_HexCNN_32k_WithWB", m_cnn, 9,  "0ply", 200, dev, seed=1201)
    gpu_h2h["WFR_Cryst_vs_WBCNN_9x9_1ply"]   = play_batched_gpu_hex_match("V12A_Grow_WFR_Cryst_s42", m_wfr, "V12_HexCNN_32k_WithWB", m_cnn, 9,  "1ply", 200, dev, seed=1202)
    gpu_h2h["WFR_Cryst_vs_WBCNN_11x11_0ply"] = play_batched_gpu_hex_match("V12A_Grow_WFR_Cryst_s42", m_wfr, "V12_HexCNN_32k_WithWB", m_cnn, 11, "0ply", 200, dev, seed=1203)
    gpu_h2h["FixedFull_vs_WBCNN_9x9_0ply"]   = play_batched_gpu_hex_match("V12A_Fixed_FullEpochs_s42", m_ful, "V12_HexCNN_32k_WithWB", m_cnn, 9,  "0ply", 200, dev, seed=1204)
    gpu_h2h["FixedFull_vs_WBCNN_11x11_0ply"] = play_batched_gpu_hex_match("V12A_Fixed_FullEpochs_s42", m_ful, "V12_HexCNN_32k_WithWB", m_cnn, 11, "0ply", 200, dev, seed=1205)
    gpu_h2h["WFR_Cryst_vs_EqualFLOP_9x9_0ply"]   = play_batched_gpu_hex_match("V12A_Grow_WFR_Cryst_s42", m_wfr, "V12A_Fixed_EqualFLOP_s42", m_eqf, 9,  "0ply", 200, dev, seed=1206)
    gpu_h2h["WFR_Cryst_vs_EqualFLOP_11x11_0ply"] = play_batched_gpu_hex_match("V12A_Grow_WFR_Cryst_s42", m_wfr, "V12A_Fixed_EqualFLOP_s42", m_eqf, 11, "0ply", 200, dev, seed=1207)

    # 12B vs Fair WB-CNN & Reciprocal vs OneWay Newton's 3rd Law Showdown!
    gpu_h2h["Best12B_vs_WBCNN_9x9_0ply"]     = play_batched_gpu_hex_match(best_12b_single, m_12b, "V12_HexCNN_32k_WithWB", m_cnn, 9,  "0ply", 200, dev, seed=1208)
    gpu_h2h["Best12B_vs_WBCNN_11x11_0ply"]   = play_batched_gpu_hex_match(best_12b_single, m_12b, "V12_HexCNN_32k_WithWB", m_cnn, 11, "0ply", 200, dev, seed=1209)
    gpu_h2h["RecipMM_vs_WBCNN_9x9_0ply"]     = play_batched_gpu_hex_match("V12B_4_Reciprocal_MM", m_rec, "V12_HexCNN_32k_WithWB", m_cnn, 9,  "0ply", 200, dev, seed=1210)
    gpu_h2h["RecipMM_vs_WBCNN_9x9_1ply"]     = play_batched_gpu_hex_match("V12B_4_Reciprocal_MM", m_rec, "V12_HexCNN_32k_WithWB", m_cnn, 9,  "1ply", 200, dev, seed=1211)
    gpu_h2h["RecipMM_vs_WBCNN_11x11_0ply"]   = play_batched_gpu_hex_match("V12B_4_Reciprocal_MM", m_rec, "V12_HexCNN_32k_WithWB", m_cnn, 11, "0ply", 200, dev, seed=1212)
    gpu_h2h["RecipMM_vs_OneWayMM_9x9_0ply"]  = play_batched_gpu_hex_match("V12B_4_Reciprocal_MM", m_rec, "V12B_4_OneWay_MM", m_ow, 9,  "0ply", 200, dev, seed=1213)
    gpu_h2h["RecipMM_vs_OneWayMM_11x11_0ply"]= play_batched_gpu_hex_match("V12B_4_Reciprocal_MM", m_rec, "V12B_4_OneWay_MM", m_ow, 11, "0ply", 200, dev, seed=1214)

    # Assemble full results JSON + render Figure 16!
    full_res = {
        "hardware": query_gpu_telemetry(),
        "selected_heroes": {"best_12a": best_12a_tag, "best_12b_single": best_12b_single},
        "contradiction_cuts": cuts,
        "wave1_12a": w1_sum,
        "wave2_12b": w2_sum,
        "wave3_parity": parity_res,
        "wave3_bench": bench_res,
        "wave3_equal_clock": eq_clock,
        "wave3_gpu_h2h": gpu_h2h,
        "wave3_sec": round(time.perf_counter() - t0_all, 1),
    }
    fig16_p = render_fig16(full_res)
    full_res["fig16_path"] = fig16_p
    atomic_json_save(full_res, res_path)
    Path("DONE_V12_ALL").write_text(f"DONE_V12_ALL {time.ctime()}\n")
    print(f"\n=== PROTOCOL v12 WAVE 3 COMPLETE in {full_res['wave3_sec']}s -> {res_path} + DONE_V12_ALL ===", flush=True)


if __name__ == "__main__":
    main()
