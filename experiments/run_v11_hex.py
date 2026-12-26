"""
Protocol v11-Hex — Phase 2 GPU Training, float64 1e-12 Gates & Gauss-Markov INT8 Binary Export.

Six-Model Phase-2 Surgical Ladder (trained on 72K 9x9 Save-Bridge-RAVE oracle, tested on 4K 9x9 + 2K zero-shot 11x11):
  1. V11_0_WallBatt_1KB          (<= 1.0 KiB INT8, @shaunr80 replication)
  2. V11_1_SparseCW_2KB          (~2.3 KiB INT8, 1-Stage O(E) ComplexWave+MeissnerPair, NO Wall-Battery)
  3. V11_2_SparseCW_WallBatt_2KB (~2.4 KiB INT8, 1-Stage O(E) + Wall-Battery strictly in E_wb, NO logit bypass)
  4. V11_3_MicroMacro_32KB       (31.6 KiB INT8 <= 32.20 KiB, 2-Stage Micro K=9 -> Top Open Macro K=4, 0% buried MLP)
  5. V11_3_NoPrecess             (31.4 KiB INT8, gamma === 0 ablation on V11_3)
  6. V11_4_HexCNN_32k_Muon       (~31.2K params, exact C_2 & Z_2 x T Muon + Dropout CNN fair referee control)

Usage:
  python3 -u experiments/run_v11_hex.py --gates
  python3 -u experiments/run_v11_hex.py --probe
  python3 -u experiments/run_v11_hex.py --launch-phase2 [--spin-iters 2] [--dt 0.12]
  python3 -u experiments/run_v11_hex.py --worker <NAME> [--spin-iters 2] [--dt 0.12]
  python3 -u experiments/run_v11_hex.py --summarize-phase2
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

from lab.core.gates import run_v11_hex_gates
from lab.core.hex_sparse_pde import (
    HexEquivariantCNN32k,
    HexMicroMacro32KB,
    HexSparseSingleStage,
    HexWallBatt1KB,
    gauss_markov_quantize_int8,
    measure_int8_footprint_bytes,
)
from lab.core.hex_wall_battery import compute_hex_wall_battery
from lab.core.optim_muon import HybridMuonAdamW
from lab.infra.gpu_queue import (
    atomic_json_save,
    atomic_torch_save,
    configure_runtime,
    query_gpu_telemetry,
    run_gpu_queue,
)
from models import count_params


RES_DIR = Path("results/v11_hex")
CKPT_DIR = Path("checkpoints/v11_hex")
LOG_DIR = Path("logs/v11_hex")
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


V11_HEX_MODELS = {
    "V11_0_WallBatt_1KB":          dict(arch="wb1k",   epochs=36, bs=1024, lr_m=0.018, lr_a=8e-3, vram_gb=1.5),
    "V11_1_SparseCW_2KB":          dict(arch="cw2k",   use_wb=False, epochs=30, bs=512, lr_m=0.020, lr_a=8e-3, vram_gb=3.0),
    "V11_2_SparseCW_WallBatt_2KB": dict(arch="cw2k",   use_wb=True,  epochs=30, bs=512, lr_m=0.020, lr_a=8e-3, vram_gb=3.0),
    "V11_3_MicroMacro_32KB":       dict(arch="mm32k",  no_prec=False, epochs=24, bs=512, lr_m=0.018, lr_a=7e-3, vram_gb=10.0),
    "V11_3_NoPrecess":             dict(arch="mm32k",  no_prec=True,  epochs=24, bs=512, lr_m=0.018, lr_a=7e-3, vram_gb=10.0),
    "V11_4_HexCNN_32k_Muon":       dict(arch="cnn32k", epochs=30, bs=512, lr_m=0.015, lr_a=6e-3, vram_gb=2.5),
}


def build_v11_hex_model(name: str, device: torch.device, dt: float = 0.12, spin_iters: int = 2) -> nn.Module:
    sp = V11_HEX_MODELS[name]
    arch = sp["arch"]
    if arch == "wb1k":
        return HexWallBatt1KB(d_ch=8, pcg_iters=16).to(device)
    if arch == "cw2k":
        return HexSparseSingleStage(
            C=24, C_priv=8, P_spec=8, K=9, dt=dt, n_pond_substeps=4, spin_iters=spin_iters,
            use_wall_battery=sp["use_wb"], disable_precess=False, pcg_iters=16, T0=0.02,
        ).to(device)
    if arch == "mm32k":
        return HexMicroMacro32KB(
            C1=64, C1_priv=16, P1=12, K1=9,
            C2=80, C2_priv=16, P2=16, K2=4,
            dt=dt, n_pond_substeps=4, spin_iters=spin_iters,
            disable_precess=sp["no_prec"], pcg_iters=16, T0=0.02,
        ).to(device)
    return HexEquivariantCNN32k(d_half=32, n_layers=5, dropout=0.05).to(device)


# ============================================================
# 1. GPU-Resident Dataset Loader + Cached 0-Param Wall-Battery Precompute
# ============================================================

def load_hex_oracle_with_wb(device: torch.device, pcg_iters: int = 16) -> tuple[dict, dict]:
    """
    Loads 80K 9x9 oracle (72K/4K/4K) + 2K 11x11 zero-shot onto GPU and caches
    0-param Anshelevich Wall-Battery observables ONCE (~1.5s on RTX 4090, saved to disk cache!).
    """
    cache_wb9 = Path(f"data/hex9_wb_pcg{pcg_iters}.pt")
    cache_wb11 = Path(f"data/hex11_wb_pcg{pcg_iters}.pt")

    d9_raw = torch.load("data/hex9_oracle_80k.pt", map_location="cpu", weights_only=True)
    d11_raw = torch.load("data/hex11_zs_2k.pt", map_location="cpu", weights_only=True)

    def _get_or_compute_wb(raw: dict, cpath: Path, tag: str) -> dict:
        if cpath.exists():
            wb_cpu = torch.load(cpath, map_location="cpu", weights_only=True)
        else:
            t0 = time.perf_counter()
            b_all = raw["boards"]  # int8 (M, L, L)
            M = b_all.shape[0]
            ue_l, uo_l, dg_l = [], [], []
            bs_wb = 2048 if device.type == "cuda" else 256
            with torch.no_grad():
                for i in range(0, M, bs_wb):
                    bb = b_all[i:i + bs_wb].to(device=device, dtype=torch.float32)
                    wb_b = compute_hex_wall_battery(bb, n_iters=pcg_iters)
                    ue_l.append(wb_b["u_even"].half().cpu())
                    uo_l.append(wb_b["u_odd"].half().cpu())
                    dg_l.append(wb_b["dlogG"].float().cpu())
            wb_cpu = {
                "u_even": torch.cat(ue_l, dim=0),
                "u_odd": torch.cat(uo_l, dim=0),
                "dlogG": torch.cat(dg_l, dim=0),
            }
            atomic_torch_save(wb_cpu, cpath)
            print(f"  [WB CACHE] Precomputed 0-param Wall-Battery for {tag} ({M} boards) in {time.perf_counter()-t0:.2f}s -> {cpath}", flush=True)
        return {k: v.to(device) for k, v in wb_cpu.items()}

    wb9 = _get_or_compute_wb(d9_raw, cache_wb9, "9x9_80k")
    wb11 = _get_or_compute_wb(d11_raw, cache_wb11, "11x11_2k")

    def _pack_split(raw, wb, sl: slice):
        b = raw["boards"][sl].to(device=device, dtype=torch.float32)
        v = raw["values"][sl].to(device=device, dtype=torch.float32)
        pi = raw["policies"][sl].to(device=device, dtype=torch.float32)
        lg = (b.reshape(b.shape[0], -1).abs() < 0.5)
        wbs = {k: val[sl] for k, val in wb.items()}
        return {"L": int(raw["L"]), "boards": b, "values": v, "policies": pi, "legal": lg, "wb": wbs}

    M9 = int(d9_raw["M"])
    n_tr = int(0.90 * M9)          # 72,000
    n_va = int(0.05 * M9)          #  4,000
    ds9 = {
        "train": _pack_split(d9_raw, wb9, slice(0, n_tr)),
        "val":   _pack_split(d9_raw, wb9, slice(n_tr, n_tr + n_va)),
        "test":  _pack_split(d9_raw, wb9, slice(n_tr + n_va, M9)),
    }
    ds11 = _pack_split(d11_raw, wb11, slice(0, int(d11_raw["M"])))
    return ds9, ds11


def policy_kl_loss(logits: torch.Tensor, pi_star: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    """Exact KL(pi* || pi_model) over legal moves."""
    neg_inf = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
    masked = torch.where(legal, logits, neg_inf)
    log_p = F.log_softmax(masked, dim=-1)
    # Only accumulate where pi_star > 0
    pi_pos = pi_star.clamp_min(1e-8)
    kl = (pi_star * (torch.log(pi_pos) - log_p)).sum(dim=-1)
    return kl.mean()


@torch.no_grad()
def evaluate_hex_split(model: nn.Module, sp: dict, bs: int = 256) -> dict:
    model.eval()
    bs_t, vs_t, pis_t, lgs_t, wb_t = sp["boards"], sp["values"], sp["policies"], sp["legal"], sp["wb"]
    M = bs_t.shape[0]
    neg_inf = torch.tensor(-1e9, device=bs_t.device, dtype=bs_t.dtype)

    sq_sum = 0.0
    sign_ok = 0
    kl_sum = 0.0
    top1_ok = 0
    top3_ok = 0
    rho_sum = 0.0
    rp_sum = 0.0
    n_b = 0

    for i in range(0, M, bs):
        b = bs_t[i:i + bs]
        v = vs_t[i:i + bs]
        pi = pis_t[i:i + bs]
        lg = lgs_t[i:i + bs]
        wb_b = {k: val[i:i + bs].float() for k, val in wb_t.items()}
        out = model(b, turn=1.0, wb=wb_b)
        vp = out["v"]
        logits = out["logits"]
        nb = b.shape[0]

        sq_sum += float(((vp - v) ** 2).sum().item())
        sign_ok += int(((vp > 0.0) == (v > 0.0)).sum().item())
        kl_sum += float(policy_kl_loss(logits, pi, lg).item()) * nb

        ml = torch.where(lg, logits, neg_inf)
        tgt_top1 = pi.argmax(dim=-1)
        top1_ok += int((ml.argmax(dim=-1) == tgt_top1).sum().item())
        top3 = ml.topk(3, dim=-1).indices
        top3_ok += int((top3 == tgt_top1.unsqueeze(-1)).any(dim=-1).sum().item())

        rho_sum += float(out["rho_term"].item())
        rp_sum += float(out["r_plus"].item())
        n_b += 1

    return {
        "val_mse": round(sq_sum / M, 5),
        "val_sign_acc": round(sign_ok / M, 4),
        "pol_kl": round(kl_sum / M, 4),
        "pol_top1": round(top1_ok / M, 4),
        "pol_top3": round(top3_ok / M, 4),
        "rho_term": round(rho_sum / max(1, n_b), 5),
        "r_plus": round(rp_sum / max(1, n_b), 5),
    }


# ============================================================
# 2. Exact C++20 Binary Exporter (FP32 + Gauss-Markov INT8 <= 32.20 KiB!)
# ============================================================

def _write_stage_bin(f, st, int8_mode: bool):
    """Write one HexSparseSpinorStage in exact canonical order for native/hex9_spinor_mcts.cpp!"""
    # Header ints: C, C_priv, P_spec, use_wb, C_prev, n_pond_substeps, spin_iters
    f.write(struct.pack("<7if", st.C, st.C_priv, st.P_spec, int(st.use_wall_battery), st.C_prev, st.n_pond_substeps, st.spin_iters, float(st.dt)))

    def _w_f32(t: torch.Tensor):
        arr = t.detach().cpu().float().contiguous().numpy()
        f.write(arr.tobytes())

    def _w_f16_or_f32(t: torch.Tensor):
        if int8_mode:
            arr = t.detach().cpu().half().contiguous().numpy()
        else:
            arr = t.detach().cpu().float().contiguous().numpy()
        f.write(arr.tobytes())

    def _w_mat(t: torch.Tensor):
        if int8_mode:
            q, s = gauss_markov_quantize_int8(t)
            f.write(struct.pack("<f", float(s)))
            f.write(q.cpu().contiguous().numpy().tobytes())
        else:
            _w_f32(t)

    # Pre-evaluated 1D physical scalars (exact runtime values so C++ needs zero softplus at eval time!)
    ge = float((F.softplus(st.raw_g_edge) + 1e-3).item())
    gc = float((F.softplus(st.raw_g_cor) + 1e-3).item())
    f.write(struct.pack("<2f", ge, gc))

    c_prec, c_damp = st.get_gilbert_coeffs()
    kappas = st.get_kappas()
    inv_norm = 1.0 / (st.lam_ref + kappas * kappas)
    ksq = kappas * kappas
    w_spec = st.get_w_spec()
    taus = st.get_taus()
    mu_opp = st.get_mu_opp()
    mu_emp = st.get_mu_emp()

    for vec in (
        st.init_thetas, st.K_anis, st.bx_base, st.bz_turn, st.b_wall, st.lam_in,
        c_prec, c_damp, st.src_c, st.src_d, st.src_e,
        inv_norm, ksq, w_spec, taus, st.tau_w, mu_opp, mu_emp,
    ):
        _w_f16_or_f32(vec)

    # Packed triangle / coupling matrices (Gauss-Markov INT8 with 1 FP32 scale each!)
    _w_mat(st.J_self_stril)
    _w_mat(st.D_self_stril)
    _w_mat(st.J_1r_tril)
    _w_mat(st.J_2br_tril)
    _w_mat(st.C_spec)
    if st.use_wall_battery:
        _w_mat(st.eta_wb_even)
        _w_mat(st.eta_wb_odd)
    if st.C_prev > 0:
        _w_mat(st.C_1to2)


def export_v11_model_bins(name: str, model: nn.Module, ref_boards: torch.Tensor) -> dict:
    """Export BOTH FP32 and Gauss-Markov INT8 binaries + 16-board PyTorch parity reference."""
    m_cpu = model.cpu().eval()
    out_info = {}

    if isinstance(m_cpu, (HexMicroMacro32KB, HexSparseSingleStage)):
        n_stages = 2 if isinstance(m_cpu, HexMicroMacro32KB) else 1
        K1 = m_cpu.K1 if n_stages == 2 else m_cpu.K
        K2 = m_cpu.K2 if n_stages == 2 else 0
        for tag, is_i8 in (("fp32", False), ("int8", True)):
            p = CKPT_DIR / f"{name}_{tag}.bin"
            with open(p, "wb") as f:
                magic = 0x48584938 if is_i8 else 0x48584633  # 'HXI8' vs 'HXF3'
                f.write(struct.pack("<4I", magic, n_stages, K1, K2))
                _write_stage_bin(f, m_cpu.stage1, is_i8)
                if n_stages == 2:
                    _write_stage_bin(f, m_cpu.stage2, is_i8)
                # Readout weights
                ro = m_cpu.readout
                f.write(struct.pack("<2I", ro.n_val, ro.n_pol))
                if is_i8:
                    qv, sv = gauss_markov_quantize_int8(ro.val_weight)
                    qp, sp = gauss_markov_quantize_int8(ro.pol_weight)
                    f.write(struct.pack("<f", sv)); f.write(qv.numpy().tobytes())
                    f.write(struct.pack("<f", sp)); f.write(qp.numpy().tobytes())
                else:
                    f.write(ro.val_weight.detach().float().numpy().tobytes())
                    f.write(ro.pol_weight.detach().float().numpy().tobytes())
            sz = p.stat().st_size
            out_info[f"{tag}_bin"] = str(p)
            out_info[f"{tag}_bytes"] = sz
            out_info[f"{tag}_kib"] = round(sz / 1024.0, 2)

    elif isinstance(m_cpu, HexWallBatt1KB):
        p = CKPT_DIR / f"{name}_fp32.bin"
        with open(p, "wb") as f:
            f.write(struct.pack("<2I", 0x5742314B, m_cpu.d_ch))  # 'WB1K'
            for t in (
                m_cpu.W_in_e, m_cpu.W_in_o, m_cpu.W_self_e, m_cpu.W_self_o,
                m_cpu.W_1r_e, m_cpu.W_1r_o, m_cpu.W_2b_e, m_cpu.W_2b_o,
                m_cpu.val_weight, m_cpu.pol_weight,
            ):
                f.write(t.detach().float().contiguous().numpy().tobytes())
        sz = p.stat().st_size
        out_info["fp32_bin"] = str(p)
        out_info["fp32_bytes"] = sz
        out_info["int8_kib"] = measure_int8_footprint_bytes(m_cpu)["total_kib"]

    # Save exact 16-board FP32 PyTorch reference outputs for C++ parity verification!
    with torch.no_grad():
        b16 = ref_boards[:16].cpu().float()
        o16 = m_cpu(b16, turn=1.0)
        ref_p = CKPT_DIR / f"{name}_parity_ref.bin"
        with open(ref_p, "wb") as f:
            B, L, _ = b16.shape
            f.write(struct.pack("<2I", B, L))
            f.write(b16.to(torch.int8).contiguous().numpy().tobytes())
            f.write(o16["v"].float().contiguous().numpy().tobytes())
            f.write(o16["logits"].float().contiguous().numpy().tobytes())
        out_info["parity_ref_bin"] = str(ref_p)
    return out_info


# ============================================================
# 3. Single-Model Worker (Phase 2 GPU Training + Post-Training Gates + Export)
# ============================================================

def train_v11_worker(name: str, device: torch.device, dt: float = 0.12, spin_iters: int = 2, force: bool = False):
    done_p = RES_DIR / f"{name}.done.json"
    ckpt_p = CKPT_DIR / f"{name}_best.pt"
    if (not force) and done_p.exists() and ckpt_p.exists():
        print(f"  [SKIP DONE] {name}", flush=True)
        return

    ds9, ds11 = load_hex_oracle_with_wb(device, pcg_iters=16)
    tr9, va9, te9 = ds9["train"], ds9["val"], ds9["test"]

    torch.manual_seed(42); np.random.seed(42)
    sp = V11_HEX_MODELS[name]
    model = build_v11_hex_model(name, device, dt=dt, spin_iters=spin_iters)
    n_params = count_params(model)
    fp_info = measure_int8_footprint_bytes(model)

    # Use standalone tiny fused Triton elementwise kernels (compiles in ~7s, 5x faster, zero Inductor hang!)
    use_triton = (device.type == "cuda") and (sp["arch"] in ("cw2k", "mm32k"))
    if use_triton:
        model.stage1.enable_tick_compile()
        if isinstance(model, HexMicroMacro32KB):
            model.stage2.enable_tick_compile()
    use_bf16 = (device.type == "cuda") and (sp["arch"] in ("cw2k", "mm32k", "cnn32k"))

    opt = HybridMuonAdamW(model, lr_muon=sp["lr_m"], momentum=0.95, lr_adam=sp["lr_a"], weight_decay=1e-4)
    opt.init_lr_tracking()

    epochs = sp["epochs"]
    bs = sp["bs"]
    M = tr9["boards"].shape[0]
    best_sc, best_sd = 1e9, None
    is_phys = sp["arch"] in ("cw2k", "mm32k")
    r_plus_lam = 0.005 if is_phys else 0.0
    t0 = time.perf_counter()

    print(
        f"=== [TRAIN {name}] params={n_params} INT8={fp_info['total_kib']}KiB dt={dt} spin_iters={spin_iters} "
        f"bs={bs} epochs={epochs} triton={use_triton} bf16={use_bf16} ===",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
        opt.set_lr_scale(0.025 + 0.975 * frac)
        perm = torch.randperm(M, device=device)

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
            # Exact C_2 (180-deg) random symmetry augmentation (zero PCG overhead!)
            if (torch.rand((), device=device).item() < 0.5):
                b = torch.flip(b, dims=(1, 2))
                pi = torch.flip(pi.view(-1, 9, 9), dims=(1, 2)).reshape(-1, 81)
                lg = torch.flip(lg.view(-1, 9, 9), dims=(1, 2)).reshape(-1, 81)
                wb_b["u_even"] = torch.flip(wb_b["u_even"].view(-1, 2, 9, 9), dims=(2, 3)).reshape(-1, 2, 81)
                wb_b["u_odd"] = torch.flip(wb_b["u_odd"].view(-1, 2, 9, 9), dims=(2, 3)).reshape(-1, 2, 81)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(b, turn=1.0, wb=wb_b)
                lv = F.mse_loss(out["v"].float(), v)
                lp = policy_kl_loss(out["logits"].float(), pi, lg)
                loss = lv + 0.50 * lp + r_plus_lam * out["r_plus"].float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

        if ep in (1, 4, 8, 12, 16, 20, 24, 28, 30, 32, epochs):
            vr = evaluate_hex_split(model, va9, bs=bs)
            sc = vr["val_mse"] + 0.50 * vr["pol_kl"]
            print(
                f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | "
                f"val9 MSE={vr['val_mse']:.4f} Sign={vr['val_sign_acc']*100:5.2f}% "
                f"KL={vr['pol_kl']:.4f} T1={vr['pol_top1']*100:5.2f}% T3={vr['pol_top3']*100:5.2f}% "
                f"R+={vr['r_plus']:.4f}",
                flush=True,
            )
            if sc < best_sc:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    atomic_torch_save(best_sd, ckpt_p)

    # Full Test Evaluation on 9x9 (4K) AND Zero-Shot 11x11 (2K)!
    te9_res = evaluate_hex_split(model, te9, bs=bs)
    zs11_res = evaluate_hex_split(model, ds11, bs=max(64, bs // 2))

    # Post-Training float64 1e-12 Constitutional Gates on BOTH 9x9 and 11x11!
    cpu_m = build_v11_hex_model(name, torch.device("cpu"), dt=dt, spin_iters=spin_iters)
    cpu_m.load_state_dict(best_sd)
    gates_post = {
        "9":  run_v11_hex_gates(name, cpu_m, L=9,  K_norm=20, K_lyap=5),
        "11": run_v11_hex_gates(name, cpu_m, L=11, K_norm=20, K_lyap=5),
    }

    # Export FP32 & Gauss-Markov INT8 C++ binaries + 16-board parity reference!
    export_info = export_v11_model_bins(name, cpu_m, te9["boards"][:16])

    # Physical constants diagnostic for physics models
    phys_diag = {}
    if is_phys:
        st_list = [("stage1", cpu_m.stage1)] + ([("stage2", cpu_m.stage2)] if isinstance(cpu_m, HexMicroMacro32KB) else [])
        for sn, st in st_list:
            g_abs = float(st.gamma.abs().mean().item())
            a_mean = float(st.get_alpha().mean().item())
            phys_diag[sn] = {
                "mean_abs_gamma": round(g_abs, 4),
                "mean_alpha": round(a_mean, 4),
                "alpha_over_gamma": round(a_mean / max(g_abs, 1e-6), 4),
                "mean_tau_d": round(float(st.get_taus().mean().item()), 4),
                "mean_abs_tau_w": round(float(st.tau_w.abs().mean().item()), 4),
                "mean_mu_opp": round(float(st.get_mu_opp().mean().item()), 4),
                "mean_mu_emp": round(float(st.get_mu_emp().mean().item()), 4),
                "g_edge": round(float((F.softplus(st.raw_g_edge) + 1e-3).item()), 3),
                "g_cor": round(float((F.softplus(st.raw_g_cor) + 1e-3).item()), 3),
            }

    res = {
        "name": name, "spec": sp, "dt": dt, "spin_iters": spin_iters,
        "params": n_params, "footprint_est": fp_info, "export": export_info,
        "train_sec": round(train_sec, 1),
        "test_9x9": te9_res, "zs_11x11": zs11_res,
        "post_gates": gates_post, "phys": phys_diag,
    }
    atomic_json_save(res, done_p)
    gok = gates_post["9"]["PASS"] and gates_post["11"]["PASS"]
    print(
        f"[DONE {name:<27}] p={n_params:5d} i8={export_info.get('int8_kib', fp_info['total_kib']):5.2f}KiB ({train_sec:5.1f}s) | "
        f"9x9: MSE={te9_res['val_mse']:.4f} Sign={te9_res['val_sign_acc']*100:5.2f}% T1={te9_res['pol_top1']*100:5.2f}% KL={te9_res['pol_kl']:.3f} | "
        f"11x11 ZS: MSE={zs11_res['val_mse']:.4f} Sign={zs11_res['val_sign_acc']*100:5.2f}% T1={zs11_res['pol_top1']*100:5.2f}% | "
        f"Gates={'PASS' if gok else 'FAIL'}",
        flush=True,
    )


# ============================================================
# 4. Pre-Flight 15s Probe (spin_iters=1 vs 2 Speed, VRAM & 1-Epoch Val)
# ============================================================

def run_preflight_probe(device: torch.device):
    ds9, _ = load_hex_oracle_with_wb(device, pcg_iters=16)
    tr9, va9 = ds9["train"], ds9["val"]
    print("=== PHASE 2 PRE-FLIGHT PROBE (RTX 4090 VRAM, Speed & spin_iters=1 vs 2) ===", flush=True)
    for dt, si, bs in ((0.08, 1, 256), (0.12, 2, 256), (0.12, 2, 512)):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        m = build_v11_hex_model("V11_3_MicroMacro_32KB", device, dt=dt, spin_iters=si)
        g9 = run_v11_hex_gates("probe_mm32k", m, L=9, K_norm=20, K_lyap=5)
        opt = HybridMuonAdamW(m, lr_muon=0.018, momentum=0.95, lr_adam=7e-3, weight_decay=1e-4)
        mc = torch.compile(m, mode="default")
        # 5 warmup steps + 15 timed steps
        t_comp0 = time.perf_counter()
        for step in range(20):
            if step == 5:
                torch.cuda.synchronize()
                t_run0 = time.perf_counter()
            i = (step * bs) % 4096
            b = tr9["boards"][i:i + bs]
            v = tr9["values"][i:i + bs]
            pi = tr9["policies"][i:i + bs]
            lg = tr9["legal"][i:i + bs]
            wb_b = {k: val[i:i + bs].float() for k, val in tr9["wb"].items()}
            opt.zero_grad(set_to_none=True)
            out = mc(b, turn=1.0, wb=wb_b)
            loss = F.mse_loss(out["v"], v) + 0.50 * policy_kl_loss(out["logits"], pi, lg) + 0.005 * out["r_plus"]
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms_step = (time.perf_counter() - t_run0) * 1000.0 / 15.0
        ep_sec = ms_step * (72000.0 / bs) / 1000.0
        pk_gb = torch.cuda.max_memory_reserved() / 1e9
        s1 = g9["stages"]["stage1"]; s2 = g9["stages"]["stage2"]
        print(
            f"  dt={dt:.2f} si={si} bs={bs:3d} | step={ms_step:5.1f}ms (~{ep_sec:4.1f}s/ep) | "
            f"VRAM={pk_gb:.2f}GB | Gate={g9['PASS']} (dE_tot={s1['max_dE_tot']:+.2e}/{s2['max_dE_tot']:+.2e})",
            flush=True,
        )
        del m, mc, opt


def launch_phase2(dt: float = 0.12, spin_iters: int = 2, force: bool = False):
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    # Warm up Wall-Battery cache ONCE before parallel workers launch!
    load_hex_oracle_with_wb(dev, pcg_iters=16)

    # Wave 2A: 4 fast/small models concurrently (V11_0, V11_1, V11_2, V11_4) -> ~4-5 min total!
    fast_names = ["V11_0_WallBatt_1KB", "V11_1_SparseCW_2KB", "V11_2_SparseCW_WallBatt_2KB", "V11_4_HexCNN_32k_Muon"]
    j_fast = [
        {
            "name": nm,
            "cmd": f"python3 -u experiments/run_v11_hex.py --worker {nm} --dt {dt} --spin-iters {spin_iters}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"{nm}.done.json"),
        }
        for nm in fast_names
    ]
    run_gpu_queue(
        j_fast, vram_per_job_gb=4.0, max_workers=4, omp_threads=4, compile_threads=4,
        max_job_sec=1800.0, max_log_stall_sec=300.0, log_dir=str(LOG_DIR), force=force,
    )

    # Wave 2B: 2 big 32KB MicroMacro models concurrently (V11_3_MicroMacro_32KB + V11_3_NoPrecess) -> 2-wide!
    big_names = ["V11_3_MicroMacro_32KB", "V11_3_NoPrecess"]
    j_big = [
        {
            "name": nm,
            "cmd": f"python3 -u experiments/run_v11_hex.py --worker {nm} --dt {dt} --spin-iters {spin_iters}" + (" --force" if force else ""),
            "done_file": str(RES_DIR / f"{nm}.done.json"),
        }
        for nm in big_names
    ]
    run_gpu_queue(
        j_big, vram_per_job_gb=10.5, max_workers=2, omp_threads=4, compile_threads=4,
        max_job_sec=2400.0, max_log_stall_sec=360.0, log_dir=str(LOG_DIR), force=force,
    )

    summarize_phase2()
    Path("DONE_V11_P2").write_text(f"DONE_V11_P2 {time.ctime()}\n")
    print("=== PHASE 2 COMPLETE -> results/v11_hex/phase2_summary.json + DONE_V11_P2 ===", flush=True)


def summarize_phase2():
    out = {"hardware": query_gpu_telemetry(), "models": {}}
    for nm in V11_HEX_MODELS:
        p = RES_DIR / f"{nm}.done.json"
        if p.exists():
            out["models"][nm] = json.loads(p.read_text())
    atomic_json_save(out, RES_DIR / "phase2_summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--launch-phase2", action="store_true")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--summarize-phase2", action="store_true")
    ap.add_argument("--dt", type=float, default=0.12)
    ap.add_argument("--spin-iters", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    if args.gates:
        torch.manual_seed(42)
        all_g = {}
        for nm in V11_HEX_MODELS:
            m = build_v11_hex_model(nm, torch.device("cpu"), dt=args.dt, spin_iters=args.spin_iters)
            all_g[nm] = {
                "params": count_params(m),
                "footprint": measure_int8_footprint_bytes(m),
                "L9":  run_v11_hex_gates(nm, m, L=9,  K_norm=20, K_lyap=5),
                "L11": run_v11_hex_gates(nm, m, L=11, K_norm=20, K_lyap=5),
            }
            assert all_g[nm]["L9"]["PASS"] and all_g[nm]["L11"]["PASS"], f"Gate failed: {nm}"
        atomic_json_save(all_g, RES_DIR / "phase2_pre_gates.json")
        print("ALL 12/12 PHASE-2 PRE-TRAINING FLOAT64 1e-12 GATES PASSED!", flush=True)
    elif args.probe:
        run_preflight_probe(dev)
    elif args.launch_phase2:
        launch_phase2(dt=args.dt, spin_iters=args.spin_iters, force=args.force)
    elif args.worker:
        train_v11_worker(args.worker, dev, dt=args.dt, spin_iters=args.spin_iters, force=args.force)
    elif args.summarize_phase2:
        summarize_phase2()
    else:
        ap.print_help()
