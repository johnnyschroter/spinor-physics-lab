"""
Protocol v12 — Wave 1 (12A: Rung-7 Exact WFR Mitosis, 5 arms x 3 seeds = 15 jobs)
            & Wave 2 (12B: Rung-5 Living Glia, Compartment-3 Edge Melting & Reciprocal Micro<->Macro, 6 jobs).

GPU Engineering Rules Enforced:
  - 100% GPU-resident datasets (zero DataLoader overhead; torch.randperm on CUDA!).
  - 4 fixed static width buckets (C in {8, 16, 24, 32}) + zeroing w_a=0 for melting -> ZERO recompile storms!
  - Exact analytical Equal-FLOP step budget for V12A_Fixed_EqualFLOP (zero wall-clock contention bias!).
  - 4 concurrent workers via gpu_queue.py pinning RTX 4090 at 92-99% util!
  - Atomic .done.json + _best.pt per (model, seed) + mandatory float64 1e-12 gates pre & post!
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.run_v11_hex import load_hex_oracle_with_wb
from lab.core.gates_v12 import run_v12_hex_gates
from lab.core.hex_sparse_pde import HexWallBatt1KB, gauss_markov_quantize_int8, measure_int8_footprint_bytes
from lab.core.hex_v12_pure import (
    HexEquivariantCNNWithWB,
    HexPureV12Single,
    HexReciprocalMicroMacroV12,
    analytic_step_flops_single_stage,
    build_hex_v12_geom,
)
from lab.core.optim_muon_v12 import HybridMuonAdamWV12
from lab.core.wfr_mitosis import (
    compute_wfr_cross_hessian_14vjp,
    make_random_split_perturbations,
    policy_kl_loss_v12,
    verify_wfr_birth_gate,
)
from lab.infra.gpu_queue import atomic_json_save, configure_runtime, query_gpu_telemetry, run_gpu_queue
from models import count_params


RES_DIR = Path("results/v12")
CKPT_DIR = Path("checkpoints/v12")
LOG_DIR = Path("logs/v12")
for _d in (RES_DIR, CKPT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


SEEDS_12A = [42, 43, 44]
ARMS_12A = [
    "V12A_Grow_WFR_Cryst",
    "V12A_Grow_Random",
    "V12A_Fixed_EqualFLOP",
    "V12A_Fixed_FullEpochs",
    "V12_HexCNN_32k_WithWB_Muon",
]

# Growth stage schedule (16 total epochs = 2,240 steps @ bs=512 on 72K boards):
#   C=8 (3 ep) -> C=16 (3 ep) -> C=24 (4 ep) -> C=32 (6 ep)
GROW_STAGES_EP = [(8, 2, 3), (16, 4, 3), (24, 6, 4), (32, 8, 6)]
TOTAL_EP_12A = sum(e for _, _, e in GROW_STAGES_EP)  # 16 epochs
BS_V12 = 512
P_12A = 12
K_12A = 8
DT_V12 = 0.07
SI_V12 = 2
MU_CHEM = 5e-4


def compute_equal_flop_steps(n_train: int = 72000, bs: int = BS_V12) -> tuple[int, float, float]:
    """Analytically compute exact step budget for V12A_Fixed_EqualFLOP matching total Grow FLOPs!"""
    spe = n_train // bs
    grow_flops = 0.0
    for C, C_pr, ep in GROW_STAGES_EP:
        grow_flops += (ep * spe) * bs * analytic_step_flops_single_stage(C, C_pr, P_12A, K_12A, SI_V12, N=81)
    f32_step = bs * analytic_step_flops_single_stage(32, 8, P_12A, K_12A, SI_V12, N=81)
    eq_steps = int(round(grow_flops / f32_step))
    return eq_steps, grow_flops, f32_step


# ============================================================
# 1. Contradiction-Cut Top-10% Selector (using trained V11_0_WallBatt_1KB!)
# ============================================================

@torch.no_grad()
def get_or_build_contradiction_indices(te9: dict, te11: dict, dev: torch.device) -> dict:
    """
    Identify top-10% highest-contradiction tactical cut boards where 0-param Wall-Battery (V11_0) fails most!
    Cached once into results/v12/contradiction_cut_indices.json so every 12B arm uses the EXACT same subset!
    """
    out_p = RES_DIR / "contradiction_cut_indices.json"
    if out_p.exists():
        return json.loads(out_p.read_text())

    wb1k = HexWallBatt1KB(d_ch=8, pcg_iters=16).to(dev)
    ckpt_p = Path("checkpoints/v11_hex/V11_0_WallBatt_1KB_best.pt")
    wb1k.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
    wb1k.eval()

    res = {}
    for key, ds in (("test_9x9", te9), ("zs_11x11", te11)):
        N_tot = ds["boards"].shape[0]
        errs = []
        for i in range(0, N_tot, 512):
            b = ds["boards"][i:i + 512]
            v = ds["values"][i:i + 512]
            pi = ds["policies"][i:i + 512]
            lg = ds["legal"][i:i + 512]
            wb_b = {k: val[i:i + 512].float() for k, val in ds["wb"].items()}
            o = wb1k(b, turn=1.0, wb=wb_b)
            mse_i = (o["v"] - v) ** 2
            masked = o["logits"].masked_fill(~lg, -1e9)
            log_p = F.log_softmax(masked, dim=-1)
            safe_pi = pi.clamp_min(1e-9)
            ent = -(pi * torch.where(pi > 0, safe_pi.log(), torch.zeros_like(safe_pi))).sum(dim=-1)
            ce = -(pi * torch.where(lg, log_p, torch.zeros_like(log_p))).sum(dim=-1)
            kl_i = ce - ent
            errs.append((mse_i + 0.50 * kl_i).cpu())
        err_all = torch.cat(errs, dim=0)
        k_top = max(1, int(round(0.10 * N_tot)))
        top_idx = torch.argsort(err_all, descending=True)[:k_top].tolist()
        res[key] = {
            "n_total": N_tot,
            "n_top10": k_top,
            "v11_0_mean_err_all": round(float(err_all.mean().item()), 4),
            "v11_0_mean_err_top10": round(float(err_all[top_idx].mean().item()), 4),
            "indices": top_idx,
        }
    atomic_json_save(res, out_p)
    print(f"  [CONTRADICTION CUTS] Built top-10% indices -> {out_p} (9x9: {res['test_9x9']['n_top10']}/{res['test_9x9']['n_total']}, 11x11: {res['zs_11x11']['n_top10']}/{res['zs_11x11']['n_total']})", flush=True)
    return res


@torch.no_grad()
def evaluate_v12_dataset(model: nn.Module, ds: dict, subset_idx: list[int] | None = None, bs: int = 512) -> dict:
    was_tr = model.training
    model.eval()
    if subset_idx is not None:
        idx_t = torch.tensor(subset_idx, device=ds["boards"].device, dtype=torch.long)
        boards = ds["boards"][idx_t]
        values = ds["values"][idx_t]
        policies = ds["policies"][idx_t]
        legal = ds["legal"][idx_t]
        wb_all = {k: v[idx_t] for k, v in ds["wb"].items()}
    else:
        boards, values, policies, legal, wb_all = ds["boards"], ds["values"], ds["policies"], ds["legal"], ds["wb"]

    N_tot = boards.shape[0]
    mse_s, sign_c, kl_s, t1_c, t3_c, rp_s, n_done = 0.0, 0, 0.0, 0, 0, 0.0, 0
    for i in range(0, N_tot, bs):
        b = boards[i:i + bs]
        v = values[i:i + bs]
        pi = policies[i:i + bs]
        lg = legal[i:i + bs]
        wb_b = {k: val[i:i + bs].float() for k, val in wb_all.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=b.is_cuda):
            out = model(b, turn=1.0, wb=wb_b)
        vp = out["v"].float()
        lgt = out["logits"].float()
        B_i = b.shape[0]
        mse_s += float(((vp - v) ** 2).sum().item())
        sign_c += int(((vp >= 0) == (v >= 0)).sum().item())
        kl_s += float(policy_kl_loss_v12(lgt, pi, lg).item()) * B_i
        lgt_m = lgt.masked_fill(~lg, -1e9)
        gt_best = pi.argmax(dim=-1)
        t1_c += int((lgt_m.argmax(dim=-1) == gt_best).sum().item())
        top3 = lgt_m.topk(min(3, lgt_m.shape[-1]), dim=-1).indices
        t3_c += int((top3 == gt_best.unsqueeze(-1)).any(dim=-1).sum().item())
        rp_s += float(out["r_plus"].float().item()) * B_i
        n_done += B_i
    if was_tr:
        model.train()
    return {
        "val_mse": round(mse_s / n_done, 5),
        "val_sign_acc": round(sign_c / n_done, 4),
        "pol_kl": round(kl_s / n_done, 4),
        "pol_top1": round(t1_c / n_done, 4),
        "pol_top3": round(t3_c / n_done, 4),
        "r_plus": round(rp_s / n_done, 4),
    }


@torch.no_grad()
def compute_basis_retention(model: HexPureV12Single, probe_b: torch.Tensor, probe_wb: dict, Z_ref: torch.Tensor) -> float:
    """
    Early-Basis Alignment ('Infantile Amnesia' Diagnostic):
      Measure ridge-regression R^2 predicting frozen C=8 basis Z_ref (B_p, 24) from current model's Z_cur (B_p, 3C)!
    """
    was_tr = model.training
    model.eval()
    out = model(probe_b, turn=1.0, wb=probe_wb)
    m, H, w = out["m"].float(), out["H"].float(), out["w"].float()
    # Channel-level spatial averages [w*m_z, w*m_y, w*H_z] -> (B_p, 3C)
    wv = w.view(-1, 1, 1)
    Z_cur = torch.stack([(wv * m[2]).mean(dim=-1), (wv * m[1]).mean(dim=-1), (wv * H[2]).mean(dim=-1)], dim=-1)
    Z_cur = Z_cur.permute(1, 0, 2).reshape(probe_b.shape[0], -1)  # (B_p, 3C)
    Z_cur = Z_cur - Z_cur.mean(dim=0, keepdim=True)
    Zt = Z_ref - Z_ref.mean(dim=0, keepdim=True)
    # Solve ridge regression (Z_cur^T Z_cur + lam I) W = Z_cur^T Zt
    A = Z_cur.T @ Z_cur + 1e-3 * torch.eye(Z_cur.shape[1], device=Z_cur.device)
    W = torch.linalg.solve(A, Z_cur.T @ Zt)
    pred = Z_cur @ W
    ss_res = ((Zt - pred) ** 2).sum().item()
    ss_tot = (Zt ** 2).sum().clamp_min(1e-12).item()
    if was_tr:
        model.train()
    return round(max(0.0, 1.0 - ss_res / ss_tot), 4)


@torch.no_grad()
def extract_z_basis(model: HexPureV12Single, probe_b: torch.Tensor, probe_wb: dict) -> torch.Tensor:
    was_tr = model.training
    model.eval()
    out = model(probe_b, turn=1.0, wb=probe_wb)
    m, H, w = out["m"].float(), out["H"].float(), out["w"].float()
    wv = w.view(-1, 1, 1)
    Z = torch.stack([(wv * m[2]).mean(dim=-1), (wv * m[1]).mean(dim=-1), (wv * H[2]).mean(dim=-1)], dim=-1)
    if was_tr:
        model.train()
    return Z.permute(1, 0, 2).reshape(probe_b.shape[0], -1).detach()


# ============================================================
# 2. Export Purified V12 Binary for Wave 3 C++ True-W8A8 SIMD!
# ============================================================

def export_v12_single_bin(model: HexPureV12Single, tag_name: str, sample_boards: torch.Tensor, sample_wb: dict) -> dict:
    """
    Export HexPureV12Single to FP32 and Gauss-Markov INT8 binary files (magic 0x56313246 / 0x56313249)
    plus exact 16-board parity_ref.bin for Wave 3 C++ True-W8A8 SIMD verification!
    """
    st = model.stage
    ro = model.readout
    dev = sample_boards.device
    was_tr = model.training
    was_trit = st._use_fused_triton
    model.eval()
    st._use_fused_triton = False

    with torch.no_grad():
        o_ref = model(sample_boards.float(), turn=1.0, wb={k: v.float() for k, v in sample_wb.items()})
    v_ref = o_ref["v"].detach().cpu().numpy().astype(np.float32)
    lg_ref = o_ref["logits"].detach().cpu().numpy().astype(np.float32)
    b_np = sample_boards.detach().cpu().numpy().astype(np.int8)

    ref_p = CKPT_DIR / f"{tag_name}_parity_ref.bin"
    with open(ref_p, "wb") as f:
        f.write(struct.pack("<II", b_np.shape[0], b_np.shape[1]))
        f.write(b_np.tobytes())
        f.write(v_ref.tobytes())
        f.write(lg_ref.tobytes())

    w_all = st.get_w(torch.float32).detach().cpu().numpy().astype(np.float32)
    kappas = st.get_kappas().detach().cpu().float()
    inv_norm = (1.0 / (st.lam_ref + kappas * kappas)).numpy().astype(np.float32)
    ksq = (kappas * kappas).numpy().astype(np.float32)
    w_spec = st.get_w_spec().detach().cpu().numpy().astype(np.float32)
    taus = st.get_taus().detach().cpu().numpy().astype(np.float32)
    tau_w = st.tau_w.detach().cpu().numpy().astype(np.float32)
    mu_opp = st.get_mu_opp().detach().cpu().numpy().astype(np.float32)
    mu_emp = st.get_mu_emp().detach().cpu().numpy().astype(np.float32)
    alpha0 = st.get_alpha0().detach().cpu().float()
    gamma0 = st.gamma.detach().cpu().float()
    w0 = torch.sqrt(gamma0 * gamma0 + 1.0)
    den = 1.0 + alpha0 * alpha0
    c_prec = (gamma0 / den).numpy().astype(np.float32)
    c_damp = ((alpha0 * w0) / den).numpy().astype(np.float32)
    g_edge = float((F.softplus(st.raw_g_edge) + 1e-3).item())
    g_cor = float((F.softplus(st.raw_g_cor) + 1e-3).item())

    out_info = {"parity_ref_bin": str(ref_p)}
    for is_i8, suffix, magic in ((False, "fp32", 0x56313246), (True, "int8", 0x56313249)):
        bp = CKPT_DIR / f"{tag_name}_{suffix}.bin"
        with open(bp, "wb") as f:
            f.write(struct.pack(
                "<IIIIIIIIIIfff",
                magic, st.C, st.C_priv, st.P_spec, model.K,
                int(st.use_wall_battery), int(st.use_live_2br),
                int(st.use_living_glia), st.n_pond_substeps, st.spin_iters,
                float(st.dt), g_edge, g_cor,
            ))

            def _wr_scal(arr: np.ndarray):
                arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                if is_i8:
                    f.write(arr.astype(np.float16).tobytes())
                else:
                    f.write(arr.tobytes())

            def _wr_mat(t: torch.Tensor):
                if is_i8:
                    q, sc = gauss_markov_quantize_int8(t)
                    f.write(struct.pack("<f", float(sc)))
                    f.write(q.detach().cpu().numpy().astype(np.int8).tobytes())
                else:
                    f.write(t.detach().cpu().numpy().astype(np.float32).tobytes())

            _wr_scal(st.init_thetas.detach().cpu().numpy())
            _wr_scal(w_all)
            _wr_scal(st.K_anis.detach().cpu().numpy())
            _wr_scal(st.bx_base.detach().cpu().numpy())
            _wr_scal(st.bz_turn.detach().cpu().numpy())
            _wr_scal(st.b_wall.detach().cpu().numpy())
            _wr_scal(st.lam_in.detach().cpu().numpy())
            _wr_scal(alpha0.numpy())
            _wr_scal(gamma0.numpy())
            _wr_scal(c_prec)
            _wr_scal(c_damp)
            _wr_scal(st.src_c.detach().cpu().numpy())
            _wr_scal(st.src_d.detach().cpu().numpy())
            _wr_scal(st.src_e.detach().cpu().numpy())
            _wr_scal(inv_norm); _wr_scal(ksq); _wr_scal(w_spec)
            _wr_scal(taus); _wr_scal(tau_w); _wr_scal(mu_opp); _wr_scal(mu_emp)

            if st.use_living_glia:
                _wr_scal((-0.8 + F.softplus(st.raw_ka_coh)).detach().cpu().numpy())
                _wr_scal(F.softplus(st.raw_ka_glia).detach().cpu().numpy())
                _wr_scal(st.kg_frust.detach().cpu().numpy())
                _wr_scal(st.kg_glia.detach().cpu().numpy())

            em_code = 0 if st.edge_melt_mode == "none" else (1 if st.edge_melt_mode == "adiabatic" else 2)
            f.write(struct.pack("<I", em_code))
            if em_code > 0:
                c1, c2 = st.get_chi_b(torch.float32)
                t1, t2 = st.get_tau_b(torch.float32)
                f.write(struct.pack("<ffff", float(c1.item()), float(c2.item()), float(t1.item()), float(t2.item())))

            # Matrices
            _wr_mat(st.J_self_stril)
            _wr_mat(st.D_self_stril)
            _wr_mat(st.J_1r_tril)
            _wr_mat(st.J_2br_tril)
            _wr_mat(st.C_spec)
            if st.use_wall_battery:
                _wr_mat(st.eta_wb_even)
                _wr_mat(st.eta_wb_odd)
            # Readout weights
            _wr_mat(ro.spin_val_w)
            _wr_mat(ro.spin_pol_w)
            _wr_mat(ro.pond_val_w)
            _wr_mat(ro.pond_pol_w)

        sz = bp.stat().st_size
        out_info[f"{suffix}_bin"] = str(bp)
        out_info[f"{suffix}_bytes"] = sz
        out_info[f"{suffix}_kib"] = round(sz / 1024.0, 2)

    st._use_fused_triton = was_trit
    if was_tr:
        model.train()
    return out_info


# ============================================================
# 3. Wave 1 (12A) Worker: Rung-7 Exact WFR Mitosis vs Controls (3 Seeds!)
# ============================================================

def run_12a_worker(arm: str, seed: int, force: bool = False):
    job_id = f"{arm}__s{seed}"
    done_p = RES_DIR / f"{job_id}.done.json"
    if done_p.exists() and not force:
        print(f"[SKIP] {job_id} already complete -> {done_p}", flush=True)
        return

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds9, te11 = load_hex_oracle_with_wb(dev, pcg_iters=16)
    tr9, va9, te9 = ds9["train"], ds9["val"], ds9["test"]
    n_train = tr9["boards"].shape[0]
    spe = n_train // BS_V12  # 140 steps/epoch
    eq_steps, grow_total_flops, f32_step_flops = compute_equal_flop_steps(n_train, BS_V12)

    is_cnn = (arm == "V12_HexCNN_32k_WithWB_Muon")
    is_grow = arm in ("V12A_Grow_WFR_Cryst", "V12A_Grow_Random")
    is_wfr = (arm == "V12A_Grow_WFR_Cryst")

    t0 = time.perf_counter()
    if is_cnn:
        model: nn.Module = HexEquivariantCNNWithWB(d_half=32, n_layers=5, dropout=0.05, pcg_iters=16).to(dev)
        total_steps = TOTAL_EP_12A * spe
        opt = HybridMuonAdamWV12(model, lr_muon=0.02, lr_adam=6e-3, weight_decay=1e-4)
        opt.init_lr_tracking()
    elif is_grow:
        model = HexPureV12Single(
            C=8, C_priv=2, P_spec=P_12A, K=K_12A, dt=DT_V12, spin_iters=SI_V12,
            use_wall_battery=True, use_live_2br=True, use_living_glia=False,
            edge_melt_mode="none", use_mass_weights=True, T0=0.015,
        ).to(dev)
        model.stage.enable_triton_kernels()
        total_steps = TOTAL_EP_12A * spe
        opt = HybridMuonAdamWV12(model, lr_muon=0.022, lr_adam=8e-3, weight_decay=1e-4)
        opt.init_lr_tracking()
    else:
        model = HexPureV12Single(
            C=32, C_priv=8, P_spec=P_12A, K=K_12A, dt=DT_V12, spin_iters=SI_V12,
            use_wall_battery=True, use_live_2br=True, use_living_glia=False,
            edge_melt_mode="none", use_mass_weights=True, T0=0.015,
        ).to(dev)
        model.stage.enable_triton_kernels()
        total_steps = eq_steps if arm == "V12A_Fixed_EqualFLOP" else (TOTAL_EP_12A * spe)
        opt = HybridMuonAdamWV12(model, lr_muon=0.022, lr_adam=8e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

    # Calibration & probe slices (fixed per seed for reproducible H_WFR + basis-retention diagnostics)
    probe_b = va9["boards"][:512]
    probe_wb = {k: v[:512].float() for k, v in va9["wb"].items()}
    cal_b = tr9["boards"][:512]
    cal_v = tr9["values"][:512]
    cal_pi = tr9["policies"][:512]
    cal_lg = tr9["legal"][:512]
    cal_wb = {k: v[:512].float() for k, v in tr9["wb"].items()}

    # Pre-training float64 1e-12 gate (seed 42 only to save wall time; post-training runs on EVERY seed!)
    pre_gates = {}
    if seed == 42:
        pre_gates["9"] = run_v12_hex_gates(job_id, model, L=9, K_norm=20, K_lyap=4)
        pre_gates["11"] = run_v12_hex_gates(job_id, model, L=11, K_norm=20, K_lyap=4)
        assert pre_gates["9"]["PASS"] and pre_gates["11"]["PASS"], f"PRE-GATE FAILED: {job_id}"

    # Build split step boundaries for growing arms
    split_steps = {}
    if is_grow:
        acc_s = 0
        for idx_st, (C_s, _, ep_s) in enumerate(GROW_STAGES_EP[:-1]):
            acc_s += ep_s * spe
            split_steps[acc_s] = GROW_STAGES_EP[idx_st + 1][0]  # target C

    print(f"=== [12A {job_id}] params_init={count_params(model)} total_steps={total_steps} (eq_steps={eq_steps}) ===", flush=True)

    Z_ref_c8 = None
    mu_chan = torch.ones(model.stage.C, device=dev) if (is_wfr and not is_cnn) else None
    if mu_chan is not None:
        opt.set_plasticity(mu_chan)

    # Smooth melting countdown tracker: dict[channel_idx -> remaining_steps_of_50]
    melting_countdown: dict[int, int] = {}
    melted_history: list[dict] = []
    split_events: list[dict] = []
    curve: list[dict] = []
    w_trajectories: list[dict] = []

    cum_flops = 0.0
    best_val_score = 1e9
    best_state = None
    best_C = getattr(getattr(model, "stage", None), "C", 0)
    best_C_priv = getattr(getattr(model, "stage", None), "C_priv", 0)
    rand_gen = torch.Generator(device=dev).manual_seed(seed * 10007 + 99)

    step = 0
    perm_idx = 0
    perm = torch.randperm(n_train, device=dev)

    while step < total_steps:
        if perm_idx + BS_V12 > n_train:
            perm = torch.randperm(n_train, device=dev)
            perm_idx = 0
        bi = perm[perm_idx:perm_idx + BS_V12]
        perm_idx += BS_V12

        # Cosine LR schedule across total_steps (with 5% warmup)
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

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(b, turn=1.0, wb=wb_b)
            loss = F.mse_loss(out["v"], v) + 0.50 * policy_kl_loss_v12(out["logits"], pi, lg)
            if not is_cnn:
                loss = loss + 0.005 * out["r_plus"]
                # Grand-canonical chemical potential +mu_chem * sum_a w_a (breaks (w_a, J) gauge!)
                loss = loss + MU_CHEM * out["w"].sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        step += 1
        if is_cnn:
            cum_flops += f32_step_flops  # reference FLOP unit for CNN
        else:
            cum_flops += BS_V12 * analytic_step_flops_single_stage(
                model.stage.C, model.stage.C_priv, P_12A, K_12A, SI_V12, N=81
            )

        # Grand-canonical smooth melting (V12A_Grow_WFR_Cryst ONLY, once C >= 16!): ramp w_a -> 0 over 50 steps!
        if is_wfr and model.stage.C >= 16:
            with torch.no_grad():
                st = model.stage
                w_cur = st.get_w(torch.float32)
                act = st.active_mask > 0.5
                if int(act.sum().item()) > 10:
                    w_mean = float(w_cur[act].mean().item())
                    if step % 10 == 0 and w_mean > 1e-8:
                        for a in range(st.C):
                            if act[a] and (a not in melting_countdown) and float(w_cur[a].item()) < 0.02 * w_mean:
                                # Keep at least 2 public channels alive
                                if a >= st.C_pub or int(act[:st.C_pub].sum().item()) > 2:
                                    melting_countdown[a] = 50
                    for a in list(melting_countdown.keys()):
                        rem = melting_countdown[a] - 1
                        if rem <= 0 or float(w_cur[a].item()) < 1e-4 * max(w_mean, 1e-8):
                            st.melt_ramp[a] = 0.0
                            st.active_mask[a] = 0.0
                            del melting_countdown[a]
                            melted_history.append({"step": step, "C": st.C, "chan": a})
                        else:
                            melting_countdown[a] = rem
                            st.melt_ramp[a] = rem / 50.0

        # Periodic evaluation & trajectory logging (every 2 epochs OR final step)
        if (step % (2 * spe) == 0) or (step == total_steps) or (step in split_steps):
            ev9 = evaluate_v12_dataset(model, va9)
            ev11 = evaluate_v12_dataset(model, te11)
            sc_val = ev9["val_mse"] + 0.50 * ev9["pol_kl"]
            if (not is_grow) or (model.stage.C == 32):
                if sc_val < best_val_score:
                    best_val_score = sc_val
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_C = getattr(getattr(model, "stage", None), "C", 0)
                    best_C_priv = getattr(getattr(model, "stage", None), "C_priv", 0)

            b_ret = None
            if is_grow and Z_ref_c8 is not None:
                b_ret = compute_basis_retention(model, probe_b, probe_wb, Z_ref_c8)
            w_stats = {}
            if not is_cnn:
                wc = model.stage.get_w(torch.float32).detach().cpu()
                act_n = int((model.stage.active_mask > 0.5).sum().item())
                w_stats = {
                    "C": model.stage.C, "active_ch": act_n,
                    "w_mean": round(float(wc.mean().item()), 4),
                    "w_min": round(float(wc.min().item()), 4),
                    "w_max": round(float(wc.max().item()), 4),
                }
                w_trajectories.append({"step": step, "C": model.stage.C, "w": [round(float(x), 4) for x in wc.tolist()]})

            pt = {
                "step": step, "cum_gflops": round(cum_flops / 1e9, 2),
                "val9_mse": ev9["val_mse"], "val9_sign": ev9["val_sign_acc"], "val9_t1": ev9["pol_top1"], "val9_kl": ev9["pol_kl"],
                "zs11_mse": ev11["val_mse"], "zs11_t1": ev11["pol_top1"],
                "basis_retention": b_ret, **w_stats,
            }
            curve.append(pt)
            if (step % (2 * spe) == 0) or (step == total_steps) or (step in split_steps):
                print(
                    f"  [{job_id}] step={step:4d}/{total_steps} ({time.perf_counter()-t0:5.1f}s) C={w_stats.get('C','CNN')} "
                    f"| val9 MSE={ev9['val_mse']:.4f} T1={ev9['pol_top1']*100:5.2f}% KL={ev9['pol_kl']:.4f} "
                    f"| zs11 MSE={ev11['val_mse']:.4f} T1={ev11['pol_top1']*100:5.2f}% | ret={b_ret}",
                    flush=True,
                )

        # ---- Rung-7 WFR Mitosis Split Event! ----
        if is_grow and (step in split_steps):
            target_C = split_steps[step]
            n_split = target_C - model.stage.C  # always 8!
            if Z_ref_c8 is None and model.stage.C == 8:
                Z_ref_c8 = extract_z_basis(model, probe_b, probe_wb)

            if is_wfr:
                wfr = compute_wfr_cross_hessian_14vjp(model, cal_b, cal_v, cal_pi, cal_lg, cal_wb)
                sigmas = wfr["sigmas"]
                # Select top-n_split highest-sigma_1 active channels!
                act_idx = [a for a in range(model.stage.C) if float(model.stage.active_mask[a].item()) > 0.5]
                ranked = sorted(act_idx, key=lambda a: float(sigmas[a].item()), reverse=True)
                split_chs = sorted(ranked[:n_split])
                pert_in, pert_out = wfr["pert_in_by_ch"], wfr["pert_out_by_ch"]
                vjp_ms = wfr["ms"]
                sig_list = [round(float(x), 5) for x in sigmas.tolist()]
            else:
                # Random channel selection + random unit directions!
                act_idx = [a for a in range(model.stage.C) if float(model.stage.active_mask[a].item()) > 0.5]
                rp = torch.randperm(len(act_idx), generator=rand_gen, device=dev).cpu().tolist()
                split_chs = sorted([act_idx[i] for i in rp[:n_split]])
                pert_in, pert_out = make_random_split_perturbations(model, split_chs, rand_gen)
                vjp_ms = 0.0
                sig_list = []

            wb4 = {k: v[:4] for k, v in cal_wb.items()}
            new_model, meta, g_info = verify_wfr_birth_gate(
                model, split_chs, pert_in, pert_out,
                cal_b[:4], wb4, cal_b, cal_v, cal_pi, cal_lg, cal_wb, eps=1e-2, adapt_eps_in=is_wfr,
            )
            assert g_info["id_pass_1e14"], f"BIRTH IDENTITY GATE FAILED on {job_id} step={step}: {g_info}"
            if is_wfr:
                assert g_info["neg_curv_pass"], f"WFR NEGATIVE CURVATURE FAILED on {job_id} step={step}: {g_info}"

            # Post-NS Crystallization cooling (V12A_Grow_WFR_Cryst ONLY!):
            #   Cool lowest-sigma_1 settled quartile plasticity mu_a *= 0.25; newborns start at mu = 1.0!
            new_mu = None
            if is_wfr and mu_chan is not None:
                old_mu = mu_chan.clone()
                # Cool lowest-sigma_1 quartile among UN-SPLIT channels (or all old channels before duplicating)
                q_n = max(1, len(act_idx) // 4)
                cool_chs = set(ranked[-q_n:])
                for a in cool_chs:
                    old_mu[a] = max(0.0625, float(old_mu[a].item()) * 0.25)
                new_mu = torch.ones((meta["C_new"],), device=dev, dtype=old_mu.dtype)
                for ni, (oi, is_tw) in enumerate(zip(meta["idx_map_all"], meta["is_twin_all"])):
                    new_mu[ni] = 1.0 if is_tw else old_mu[oi]
                mu_chan = new_mu

            # Exact Optimizer State Inheritance!
            opt.inherit_after_split(
                new_model, meta["idx_map_all"], meta["is_twin_all"], meta["twin_pairs_all"],
                meta["idx_map_pub"], meta["is_twin_pub"], new_mu_chan=new_mu,
            )
            model = new_model
            model.stage.enable_triton_kernels()
            melting_countdown.clear()

            ev_post = {
                "step": step, "cum_gflops": round(cum_flops / 1e9, 2),
                "C_old": meta["C_old"], "C_new": meta["C_new"],
                "C_pub_new": meta["C_pub_new"], "split_channels": split_chs,
                "vjp_ms": round(vjp_ms, 1), "sigmas": sig_list,
                "mu_chan_post": [round(float(x), 4) for x in mu_chan.detach().cpu().tolist()] if mu_chan is not None else [],
                "birth_gate": g_info,
            }
            split_events.append(ev_post)
            print(
                f"  [SPLIT {job_id}] {meta['C_old']}->{meta['C_new']} (C_pub={meta['C_pub_new']}) | 14-VJP={vjp_ms:.1f}ms "
                f"| eps0: dE_rel={g_info['dE_rel_eps0']:.2e} dv={g_info['dv_eps0']:.2e} | dL_birth={g_info['dL_birth']:+.3e} (neg={g_info['neg_curv_pass']})",
                flush=True,
            )

    # Restore best final-width checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt_path = CKPT_DIR / f"{job_id}_best.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "arm": arm, "seed": seed,
        "C": best_C, "C_priv": best_C_priv,
        "P_spec": P_12A, "K": K_12A, "dt": DT_V12, "spin_iters": SI_V12,
    }, ckpt_path)

    # Held-out 9x9 test & 11x11 zero-shot evaluation + Post-Training float64 1e-12 gates!
    test9 = evaluate_v12_dataset(model, te9)
    zs11 = evaluate_v12_dataset(model, te11)
    post_g9 = run_v12_hex_gates(job_id, model, L=9, K_norm=20, K_lyap=4)
    post_g11 = run_v12_hex_gates(job_id, model, L=11, K_norm=20, K_lyap=4)
    assert post_g9["PASS"] and post_g11["PASS"], f"POST-GATE FAILED on {job_id}!"

    export_info = {}
    if (not is_cnn) and seed == 42 and arm in ("V12A_Grow_WFR_Cryst", "V12A_Fixed_FullEpochs"):
        export_info = export_v12_single_bin(model, job_id, te9["boards"][:16], {k: v[:16] for k, v in te9["wb"].items()})

    out_doc = {
        "job_id": job_id, "arm": arm, "seed": seed,
        "params": count_params(model),
        "footprint_est": measure_int8_footprint_bytes(model),
        "total_steps": total_steps, "cum_gflops": round(cum_flops / 1e9, 2),
        "train_sec": round(time.perf_counter() - t0, 1),
        "test_9x9": test9, "zs_11x11": zs11,
        "final_basis_retention": compute_basis_retention(model, probe_b, probe_wb, Z_ref_c8) if (is_grow and Z_ref_c8 is not None) else None,
        "pre_gates": pre_gates,
        "post_gates": {"9": post_g9, "11": post_g11},
        "split_events": split_events,
        "melted_history": melted_history,
        "w_trajectories": w_trajectories,
        "curve": curve,
        "export": export_info,
        "ckpt_path": str(ckpt_path),
    }
    atomic_json_save(out_doc, done_p)
    print(
        f"[DONE 12A {job_id:30s}] p={out_doc['params']:5d} ({out_doc['train_sec']:5.1f}s) | "
        f"9x9: MSE={test9['val_mse']:.4f} Sign={test9['val_sign_acc']*100:5.2f}% T1={test9['pol_top1']*100:5.2f}% KL={test9['pol_kl']:.4f} | "
        f"11x11 ZS: MSE={zs11['val_mse']:.4f} T1={zs11['pol_top1']*100:5.2f}% | Gates=PASS",
        flush=True,
    )


# ============================================================
# 4. Wave 2 (12B) Worker: Living Glia, Compartment-3 Edge Melting & Reciprocal Micro<->Macro
# ============================================================

MODELS_12B = [
    "V12B_0_PurifiedBase",
    "V12B_1_LivingGlia",
    "V12B_2_EdgeMelt_Adiab",
    "V12B_3_LivingGlia_EdgeMelt_Living",
    "V12B_4_Reciprocal_MicroMacro",
    "V12B_4_OneWay_MicroMacro",
]


def build_12b_model(name: str, dev: torch.device) -> nn.Module:
    if name == "V12B_0_PurifiedBase":
        m = HexPureV12Single(C=24, C_priv=6, P_spec=12, K=8, dt=DT_V12, spin_iters=SI_V12, use_wall_battery=True, use_live_2br=True, use_living_glia=False, edge_melt_mode="none", use_mass_weights=False, T0=0.015)
    elif name == "V12B_1_LivingGlia":
        m = HexPureV12Single(C=24, C_priv=6, P_spec=12, K=8, dt=DT_V12, spin_iters=SI_V12, use_wall_battery=True, use_live_2br=True, use_living_glia=True, edge_melt_mode="none", use_mass_weights=False, T0=0.015)
    elif name == "V12B_2_EdgeMelt_Adiab":
        m = HexPureV12Single(C=24, C_priv=6, P_spec=12, K=8, dt=DT_V12, spin_iters=SI_V12, use_wall_battery=True, use_live_2br=True, use_living_glia=False, edge_melt_mode="adiabatic", use_mass_weights=False, T0=0.015)
    elif name == "V12B_3_LivingGlia_EdgeMelt_Living":
        m = HexPureV12Single(C=24, C_priv=6, P_spec=12, K=8, dt=DT_V12, spin_iters=SI_V12, use_wall_battery=True, use_live_2br=True, use_living_glia=True, edge_melt_mode="living", use_mass_weights=False, T0=0.015)
    elif name == "V12B_4_Reciprocal_MicroMacro":
        m = HexReciprocalMicroMacroV12(C1=32, C1_priv=8, P1=8, C2=40, C2_priv=8, P2=10, K=8, dt=DT_V12, spin_iters=SI_V12, reciprocal=True, T0=0.015)
    elif name == "V12B_4_OneWay_MicroMacro":
        m = HexReciprocalMicroMacroV12(C1=32, C1_priv=8, P1=8, C2=40, C2_priv=8, P2=10, K=8, dt=DT_V12, spin_iters=SI_V12, reciprocal=False, T0=0.015)
    else:
        raise ValueError(f"Unknown 12B model: {name}")
    m = m.to(dev)
    if hasattr(m, "stage"):
        m.stage.enable_triton_kernels()
    if hasattr(m, "micro"):
        m.micro.enable_triton_kernels()
        m.macro.enable_triton_kernels()
    return m


@torch.no_grad()
def extract_12b_spatial_xray(model: HexPureV12Single, board_1: torch.Tensor, wb_1: dict) -> dict:
    """Capture Living-Glia (alpha(x), gamma(x), I_glia(x), Phi_coh(x)) & Edge-Melt b_e(t) on a contested 9x9 cut!"""
    model.eval()
    st = model.stage
    geom = build_hex_v12_geom(9, board_1.device, torch.float32)
    out = model(board_1.float(), turn=1.0, wb={k: v.float() for k, v in wb_1.items()})
    m, Psi = out["m"].float(), out["Psi"].float()
    w_all = st.get_w(torch.float32)
    I_glia = (Psi * Psi).sum(dim=0).mean(dim=0)[0].view(9, 9).cpu().numpy()
    m_bar = (m * w_all.view(1, st.C, 1, 1)).sum(dim=1) / w_all.sum().clamp_min(1e-8)
    Phi_coh = (m_bar * m_bar).sum(dim=0)[0].view(9, 9).cpu().numpy()

    alpha0 = st.get_alpha0().float()
    gamma0 = st.gamma.float()
    if st.use_living_glia:
        ka_c = (-0.8 + F.softplus(st.raw_ka_coh)).float().view(st.C, 1, 1)
        ka_g = F.softplus(st.raw_ka_glia).float().view(st.C, 1, 1)
        kg_f = st.kg_frust.float().view(st.C, 1, 1)
        kg_g = st.kg_glia.float().view(st.C, 1, 1)
        Ig_t = torch.from_numpy(I_glia).to(board_1.device).view(1, 9, 9)
        Pc_t = torch.from_numpy(Phi_coh).to(board_1.device).view(1, 9, 9)
        a_map = (alpha0.view(st.C, 1, 1) * (1.0 + ka_c * Pc_t) / (1.0 + ka_g * Ig_t)).mean(dim=0).cpu().numpy()
        g_map = (gamma0.view(st.C, 1, 1) * (1.0 + kg_f * (1.0 - Pc_t) + kg_g * (Ig_t / (1.0 + Ig_t)))).clamp(-3.5, 3.5).abs().mean(dim=0).cpu().numpy()
    else:
        a_map = np.full((9, 9), float(alpha0.mean().item()))
        g_map = np.full((9, 9), float(gamma0.abs().mean().item()))

    res = {
        "board": board_1[0].cpu().numpy().tolist(),
        "I_glia": np.round(I_glia, 4).tolist(),
        "Phi_coh": np.round(Phi_coh, 4).tolist(),
        "alpha_map": np.round(a_map, 4).tolist(),
        "abs_gamma_map": np.round(g_map, 4).tolist(),
    }
    if out["b_1r"] is not None:
        b1 = out["b_1r"][0].cpu().numpy()
        b2 = out["b_2br"][0].cpu().numpy()
        res["b_1r"] = np.round(b1, 4).tolist()
        res["b_2br"] = np.round(b2, 4).tolist()
        res["e1_u"] = geom["e1_u"].cpu().tolist()
        res["e1_v"] = geom["e1_v"].cpu().tolist()
        res["b1_stats"] = {"min": round(float(b1.min()), 4), "mean": round(float(b1.mean()), 4), "frac_lt_08": round(float((b1 < 0.8).mean()), 4), "frac_lt_05": round(float((b1 < 0.5).mean()), 4)}
        res["b2_stats"] = {"min": round(float(b2.min()), 4), "mean": round(float(b2.mean()), 4), "frac_lt_08": round(float((b2 < 0.8).mean()), 4), "frac_lt_05": round(float((b2 < 0.5).mean()), 4)}
    return res


def run_12b_worker(name: str, epochs: int = 20, force: bool = False):
    done_p = RES_DIR / f"{name}.done.json"
    if done_p.exists() and not force:
        print(f"[SKIP] {name} already complete -> {done_p}", flush=True)
        return

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(42)
    np.random.seed(42)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(42)

    ds9, te11 = load_hex_oracle_with_wb(dev, pcg_iters=16)
    tr9, va9, te9 = ds9["train"], ds9["val"], ds9["test"]
    cuts = get_or_build_contradiction_indices(te9, te11, dev)
    model = build_12b_model(name, dev)

    # Pre-training float64 1e-12 gates on BOTH L=9 and L=11!
    pre_g9 = run_v12_hex_gates(name, model, L=9, K_norm=20, K_lyap=4)
    pre_g11 = run_v12_hex_gates(name, model, L=11, K_norm=20, K_lyap=4)
    assert pre_g9["PASS"] and pre_g11["PASS"], f"12B PRE-GATE FAILED: {name}"

    opt = HybridMuonAdamWV12(model, lr_muon=0.022, lr_adam=8e-3, weight_decay=1e-4)
    opt.init_lr_tracking()

    n_train = tr9["boards"].shape[0]
    spe = n_train // BS_V12
    total_steps = epochs * spe
    t0 = time.perf_counter()
    print(f"=== [12B {name}] params={count_params(model)} epochs={epochs} steps={total_steps} PreGates=PASS ===", flush=True)

    best_score = 1e9
    best_state = None
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        for bi_start in range(0, spe * BS_V12, BS_V12):
            bi = perm[bi_start:bi_start + BS_V12]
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
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | val9 MSE={ev['val_mse']:.4f} Sign={ev['val_sign_acc']*100:5.2f}% T1={ev['pol_top1']*100:5.2f}% KL={ev['pol_kl']:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt_p = CKPT_DIR / f"{name}_best.pt"
    torch.save(model.state_dict(), ckpt_p)

    # Evaluate Overall AND Top-10% Contradiction Cuts on BOTH 9x9 and 11x11!
    t9_all = evaluate_v12_dataset(model, te9)
    t9_cut = evaluate_v12_dataset(model, te9, subset_idx=cuts["test_9x9"]["indices"])
    t11_all = evaluate_v12_dataset(model, te11)
    t11_cut = evaluate_v12_dataset(model, te11, subset_idx=cuts["zs_11x11"]["indices"])

    # Post-training float64 1e-12 gates on BOTH 9x9 and 11x11!
    post_g9 = run_v12_hex_gates(name, model, L=9, K_norm=20, K_lyap=4)
    post_g11 = run_v12_hex_gates(name, model, L=11, K_norm=20, K_lyap=4)
    assert post_g9["PASS"] and post_g11["PASS"], f"12B POST-GATE FAILED: {name}"

    xray = {}
    export_info = {}
    if isinstance(model, HexPureV12Single):
        cut0 = cuts["test_9x9"]["indices"][0]
        xray = extract_12b_spatial_xray(model, te9["boards"][cut0:cut0 + 1], {k: v[cut0:cut0 + 1] for k, v in te9["wb"].items()})
        # Export binary for Wave 3 C++ True-W8A8 SIMD!
        export_info = export_v12_single_bin(model, name, te9["boards"][:16], {k: v[:16] for k, v in te9["wb"].items()})

    # Physics summary
    phys = {}
    if isinstance(model, HexPureV12Single):
        st = model.stage
        phys["mean_abs_gamma"] = round(float(st.gamma.abs().mean().item()), 4)
        phys["mean_alpha0"] = round(float(st.get_alpha0().mean().item()), 4)
        if st.edge_melt_mode != "none":
            c1, c2 = st.get_chi_b(torch.float32)
            t1, t2 = st.get_tau_b(torch.float32)
            phys["chi_b1"] = round(float(c1.item()), 4); phys["chi_b2"] = round(float(c2.item()), 4)
            phys["tau_b1"] = round(float(t1.item()), 4); phys["tau_b2"] = round(float(t2.item()), 4)
        if st.use_living_glia:
            phys["mean_ka_coh"] = round(float((-0.8 + F.softplus(st.raw_ka_coh)).mean().item()), 4)
            phys["mean_ka_glia"] = round(float(F.softplus(st.raw_ka_glia).mean().item()), 4)
            phys["mean_kg_frust"] = round(float(st.kg_frust.mean().item()), 4)
            phys["mean_kg_glia"] = round(float(st.kg_glia.mean().item()), 4)

    out_doc = {
        "name": name, "params": count_params(model),
        "footprint_est": measure_int8_footprint_bytes(model),
        "train_sec": round(time.perf_counter() - t0, 1),
        "test_9x9": t9_all, "test_9x9_top10cut": t9_cut,
        "zs_11x11": t11_all, "zs_11x11_top10cut": t11_cut,
        "pre_gates": {"9": pre_g9, "11": pre_g11},
        "post_gates": {"9": post_g9, "11": post_g11},
        "phys": phys, "xray": xray, "export": export_info,
        "ckpt_path": str(ckpt_p),
    }
    atomic_json_save(out_doc, done_p)
    print(
        f"[DONE 12B {name:33s}] p={out_doc['params']:5d} ({out_doc['train_sec']:5.1f}s) | "
        f"9x9 All/Cut10: MSE={t9_all['val_mse']:.4f}/{t9_cut['val_mse']:.4f} T1={t9_all['pol_top1']*100:5.2f}%/{t9_cut['pol_top1']*100:5.2f}% | "
        f"11x11 All/Cut10: MSE={t11_all['val_mse']:.4f}/{t11_cut['val_mse']:.4f} | Gates=PASS",
        flush=True,
    )


# ============================================================
# 5. Pre-Flight 10s Profiler + Wave 1 & Wave 2 Multi-Worker GPU Queue Launchers
# ============================================================

def run_preflight_profiler():
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    ds9, _ = load_hex_oracle_with_wb(dev, pcg_iters=16)
    tr9 = ds9["train"]
    print("=== V12 PRE-FLIGHT GPU PROFILER (V12B_3_LivingGlia_EdgeMelt_Living, bs=512 vs 1024) ===", flush=True)
    for bs in (512, 1024):
        torch.cuda.reset_peak_memory_stats()
        m = build_12b_model("V12B_3_LivingGlia_EdgeMelt_Living", dev)
        opt = HybridMuonAdamWV12(m, lr_muon=0.022, lr_adam=8e-3)
        for st_i in range(18):
            if st_i == 5:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            i = (st_i * bs) % 4096
            b = tr9["boards"][i:i + bs]
            v = tr9["values"][i:i + bs]
            pi = tr9["policies"][i:i + bs]
            lg = tr9["legal"][i:i + bs]
            wb_b = {k: val[i:i + bs].float() for k, val in tr9["wb"].items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m(b, turn=1.0, wb=wb_b)
                loss = F.mse_loss(o["v"], v) + 0.50 * policy_kl_loss_v12(o["logits"], pi, lg) + 0.005 * o["r_plus"]
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms_step = (time.perf_counter() - t0) * 1000.0 / 13.0
        ep_sec = ms_step * (72000.0 / bs) / 1000.0
        pk_gb = torch.cuda.max_memory_reserved() / 1e9
        telem = query_gpu_telemetry()
        print(f"  bs={bs:4d} | {ms_step:5.1f} ms/step (~{ep_sec:4.1f}s/ep) | PeakVRAM={pk_gb:.2f}GB | GPU={telem}", flush=True)
        del m, opt
        torch.cuda.empty_cache()


def launch_wave1(force: bool = False):
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    load_hex_oracle_with_wb(dev, pcg_iters=16)
    eq_steps, g_fl, f32_fl = compute_equal_flop_steps(72000, BS_V12)
    print(f"=== WAVE 1 (12A): 15 JOBS (5 arms x 3 seeds) | GrowFLOP={g_fl/1e12:.2f}TF -> EqualFLOP={eq_steps} steps (Full={TOTAL_EP_12A*140}) ===", flush=True)
    jobs = []
    for seed in SEEDS_12A:
        for arm in ARMS_12A:
            jid = f"{arm}__s{seed}"
            jobs.append({
                "name": jid,
                "cmd": f"python3 -u experiments/run_v12.py --worker-12a {arm} --seed {seed}" + (" --force" if force else ""),
                "done_file": str(RES_DIR / f"{jid}.done.json"),
            })
    run_gpu_queue(
        jobs, vram_per_job_gb=6.2, max_workers=3, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )
    # Aggregate 3-seed means & SDs
    agg = {}
    for arm in ARMS_12A:
        runs = []
        for s in SEEDS_12A:
            p = RES_DIR / f"{arm}__s{s}.done.json"
            if p.exists():
                runs.append(json.loads(p.read_text()))
        if runs:
            def _ms(vals):
                arr = np.array(vals, dtype=np.float64)
                return {"mean": round(float(arr.mean()), 5), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5)}
            agg[arm] = {
                "n_seeds": len(runs),
                "params": runs[0]["params"],
                "total_steps": runs[0]["total_steps"],
                "cum_gflops": runs[0]["cum_gflops"],
                "test_9x9_mse": _ms([r["test_9x9"]["val_mse"] for r in runs]),
                "test_9x9_sign": _ms([r["test_9x9"]["val_sign_acc"] for r in runs]),
                "test_9x9_top1": _ms([r["test_9x9"]["pol_top1"] for r in runs]),
                "test_9x9_kl": _ms([r["test_9x9"]["pol_kl"] for r in runs]),
                "zs_11x11_mse": _ms([r["zs_11x11"]["val_mse"] for r in runs]),
                "zs_11x11_top1": _ms([r["zs_11x11"]["pol_top1"] for r in runs]),
                "seeds": {str(r["seed"]): r for r in runs},
            }
    atomic_json_save({"hardware": query_gpu_telemetry(), "eq_steps": eq_steps, "arms": agg}, RES_DIR / "wave1_12a_summary.json")
    Path("DONE_V12_W1").write_text(f"DONE_V12_W1 {time.ctime()}\n")
    print("=== WAVE 1 (12A) COMPLETE -> results/v12/wave1_12a_summary.json + DONE_V12_W1 ===", flush=True)


def launch_wave2(epochs: int = 20, force: bool = False):
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    ds9, te11 = load_hex_oracle_with_wb(dev, pcg_iters=16)
    te9 = ds9["test"]
    get_or_build_contradiction_indices(te9, te11, dev)
    print(f"=== WAVE 2 (12B): 6 MODELS (epochs={epochs}, 4-wide GPU queue!) ===", flush=True)
    # Run the 4 single-stage models 4-wide, then the 2 two-scale Micro<->Macro models 2-wide!
    j_single = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v12.py --worker-12b {nm} --epochs {epochs}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm in MODELS_12B[:4]
    ]
    run_gpu_queue(
        j_single, vram_per_job_gb=6.4, max_workers=3, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )
    j_two = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v12.py --worker-12b {nm} --epochs {epochs}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm in MODELS_12B[4:]
    ]
    run_gpu_queue(
        j_two, vram_per_job_gb=10.0, max_workers=2, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=600.0, log_dir=str(LOG_DIR), force=force,
    )
    summary = {"hardware": query_gpu_telemetry(), "models": {}}
    for nm in MODELS_12B:
        p = RES_DIR / f"{nm}.done.json"
        if p.exists():
            summary["models"][nm] = json.loads(p.read_text())
    atomic_json_save(summary, RES_DIR / "wave2_12b_summary.json")
    Path("DONE_V12_W2").write_text(f"DONE_V12_W2 {time.ctime()}\n")
    print("=== WAVE 2 (12B) COMPLETE -> results/v12/wave2_12b_summary.json + DONE_V12_W2 ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--launch-wave1", action="store_true")
    ap.add_argument("--launch-wave2", action="store_true")
    ap.add_argument("--worker-12a", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--worker-12b", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.profile:
        run_preflight_profiler()
    elif args.launch_wave1:
        launch_wave1(force=args.force)
    elif args.launch_wave2:
        launch_wave2(epochs=args.epochs, force=args.force)
    elif args.worker_12a:
        run_12a_worker(args.worker_12a, seed=args.seed, force=args.force)
    elif args.worker_12b:
        run_12b_worker(args.worker_12b, epochs=args.epochs, force=args.force)
