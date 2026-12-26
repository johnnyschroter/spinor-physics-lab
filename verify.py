#!/usr/bin/env python3
"""
Standalone 1-Command CPU `float64` Constitutional Physics Verification Suite (`verify.py`).

Verifies ALL `1e-12` physics invariants from scratch on CPU in strict `torch.float64` / `complex128`
(TF32 disabled, exact runtime `dt` and iteration counts, zero overrides):
  1. Protocol v15 Unified SU(2) Sequence Core (`SU2UnifiedModelV15`, 8 gates + high-kappa eigh guard):
     - Direct-spinor antipodal escape & 500-state runtime Lyapunov (0 viols, norm < 1e-12)
     - Global SU(2) covariance, Wirtinger E_GN + E_Compton + scalar Blelloch, Parallel WY / SL(2,C) / 16x16 Fermionic / SO(5)xSU(2)
     - Zero-Gap 2-Level Temporal RG causality (all t mod 4) & Nyquist Pi_4 UV suppression (< 1e-12)
     - v15-SeedCrystal 3-probe algebraic check (100x echo, belief reversal, unknown g_sil == 0)
     - Sync-Free Batched Complex-Hermitian MP-2S U(1) gauge + batch parity + high-kappa eigh fallback guard (< 1e-12)
     - Law-B SU(2) Rotor 0.0 birth shock + Monotone S^3 Bessel I_2/I_1 ODE parity (< 1e-12)
  2. Protocol v15 Hex 8-Lowdin + Isometric Tent V-Cycle + Symplectic S^3 (`HexVCycleS3StageV15`, 2 gates):
     - 8-Lowdin kappa = 1.000, Tent V-Cycle isometry, analytical force parity (< 1e-12),
       exact C_2 / Z_2xT on L=9 & L=11 (Arm A + active Arm B), Law-B Hex rotor 0.0 birth shock
     - Symplectic S^3 0/500 adversarial dH <= 0 + fp32 reversible replay grad_cos >= 0.99999 (K=16, 32)
  3. Protocol v14-LM Core (`SU2SequenceModelV14`, 6 gates) & Complex-Hermitian MP-2S Optimizer Gate
  4. Protocol v13-Seq Core (`SU2SequenceModelV13` + `SO(5)` Peierls Gauge, 11 gates)
  5. Protocol v12 / v12.5 2D Hex PDE (`HexPureV12Single` & `HexReciprocalMicroMacroV12` on L=9 & L=11)
     + Protocol v8.5 2D ComplexWave Othello (`PurePhysicsBoardV85` on L=6 & L=8)

Usage:
    python verify.py
    python verify.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from lab.core.gates import run_v85_board_gates
from lab.core.gates_v12 import run_v12_hex_gates
from lab.core.gates_v13 import run_v13_all_11_gates
from lab.core.gates_v14 import run_v14_wave0_gates
from lab.core.gates_v15 import run_v15_hex_gates, run_v15_seq_gates
from lab.core.hex_v12_pure import HexPureV12Single, HexReciprocalMicroMacroV12
from lab.core.hex_vcycle_s3_v15 import HexVCycleS3StageV15
from lab.core.optim_mp2s import verify_complex_mp2s_gates
from lab.core.optim_mp2s_v15 import update_p4_two_stage_ns_batch
from lab.core.pond_fields import PurePhysicsBoardV85
from lab.core.su2_unified_v15 import SU2UnifiedModelV15
from lab.core.su2_waveguide_v14 import SU2SequenceModelV14


def _verify_v15_mp2s_eigh_fallback() -> dict:
    """
    Verify the v15 high-kappa Hermitian eigh fallback guard in `update_p4_two_stage_ns_batch`:
    Construct a stiff complex Hermitian PSD matrix (kappa = 2e4) plus a drifted P4_prev (> 4*sqrt(d))
    and verify exact P4 @ P4^H == H^{-1/2} (< 1e-12) and zero non-finite drift.
    """
    g = torch.Generator().manual_seed(1515)
    d = 16
    A = torch.complex(
        torch.randn(d, d, generator=g, dtype=torch.float64),
        torch.randn(d, d, generator=g, dtype=torch.float64),
    )
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(-4.0, 0.3, d, dtype=torch.float64)  # kappa ~ 2e4
    H = (Q * eigs.unsqueeze(0)) @ Q.mH
    H = 0.5 * (H + H.mH)
    H_b = H.unsqueeze(0)
    eye = torch.eye(d, dtype=torch.complex128).unsqueeze(0)
    # Deliberately poison P4_prev to force the ||P4||_F > 4*sqrt(d) Hermitian eigh fallback path
    P4_poison = 1e6 * eye
    P4_out = update_p4_two_stage_ns_batch(H_b, P4_poison, eye, cold=False)
    H_inv_half_ref = (Q * eigs.pow(-0.5).unsqueeze(0)) @ Q.mH
    H_inv_half_got = P4_out[0] @ P4_out[0].mH
    rel_err = float((H_inv_half_got - H_inv_half_ref).abs().max().item() / H_inv_half_ref.abs().max().item())
    is_fin = bool(torch.isfinite(P4_out.real).all() and torch.isfinite(P4_out.imag).all())
    return {
        "kappa": float((eigs.max() / eigs.min()).item()),
        "eigh_fallback_rel_err": rel_err,
        "all_finite": is_fin,
        "PASS": bool(is_fin and rel_err < 1e-12),
    }


def run_all_gates(verbose: bool = True) -> dict:
    t_start = time.perf_counter()
    torch.manual_seed(2026)
    report: dict = {"suites": {}, "all_pass": False, "total_sec": 0.0}

    # ------------------------------------------------------------------
    # Suite 1: Protocol v15 Unified SU(2) Sequence Core (8 gates + eigh guard)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_v15_seq = SU2UnifiedModelV15(
        vocab_size=64, n_classes=64, C=16, C_priv=4, n_layers=2, n_heads=2,
        m_k=4, m_v=5, m_g=4, R_GN=8, W_0=16, W_1=16, m_loc=2, K=3,
        use_fermionic=True, use_compton=True, use_gauge_fiber=True,
        use_boundary_adapter=False, use_bf16_gemm=False,
    )
    r_v15_seq = run_v15_seq_gates(m_v15_seq, tag="v15_Unified_SU2_SeedCrystal", verbose=False)
    g_eigh = _verify_v15_mp2s_eigh_fallback()
    r_v15_seq["gates"]["7b_mp2s_high_kappa_eigh_guard"] = g_eigh
    r_v15_seq["PASS"] = bool(r_v15_seq["PASS"] and g_eigh["PASS"])
    r_v15_seq["sec"] = round(time.perf_counter() - t0, 2)
    report["suites"]["1_v15_unified_su2_seq"] = r_v15_seq

    # ------------------------------------------------------------------
    # Suite 2: Protocol v15 Hex 8-Lowdin + Tent V-Cycle + Symplectic S^3 (2 gates)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_v15_ha = HexVCycleS3StageV15(C=24, C_priv=6, dt=0.08, use_symplectic=True, use_boundary_film=False)
    m_v15_hb = HexVCycleS3StageV15(C=24, C_priv=6, dt=0.08, use_symplectic=True, use_boundary_film=True)
    with torch.no_grad():
        g_tmp = torch.Generator().manual_seed(808)
        m_v15_hb.film_v2.weight.copy_(torch.randn(m_v15_hb.film_v2.weight.shape, generator=g_tmp) * 0.1)
        m_v15_hb.film_v2.bias.copy_(torch.randn(m_v15_hb.film_v2.bias.shape, generator=g_tmp) * 0.1)
        m_v15_hb.pol_m2.weight.copy_(torch.randn(m_v15_hb.pol_m2.weight.shape, generator=g_tmp) * 0.1)
    r_v15_hex = run_v15_hex_gates(m_v15_ha, m_v15_hb, tag="v15_Hex_8Lowdin_VCycle_S3", verbose=False)
    r_v15_hex["sec"] = round(time.perf_counter() - t0, 2)
    report["suites"]["2_v15_hex_vcycle_s3"] = r_v15_hex

    # ------------------------------------------------------------------
    # Suite 3: Protocol v14-LM Core (6 float64 1e-12 gates)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_v14 = SU2SequenceModelV14(
        vocab_size=64, n_classes=64, C=16, C_priv=4, C_emb=16,
        n_layers=2, n_heads=2, m_k=4, m_v=5, m_g=4, R_GN=8,
        W_loc=32, m_loc=2, K=3, dt=0.14, spin_iters=2, chunk_size=32,
        tie_readout=True, use_bf16_gemm=False,
    )
    r_v14 = run_v14_wave0_gates(m_v14, tag="v14_SU2_GrossNeveu_Cayley", verbose=False)
    r_v14["sec"] = round(time.perf_counter() - t0, 2)
    report["suites"]["3_v14_su2_core"] = r_v14

    # ------------------------------------------------------------------
    # Suite 4: Complex-Hermitian MP-2S(p=1/4, rms_graft) Optimizer Gate (v14)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    r_mp2s = verify_complex_mp2s_gates(verbose=False)
    r_mp2s["sec"] = round(time.perf_counter() - t0, 2)
    report["suites"]["4_complex_mp2s_optimizer"] = r_mp2s

    # ------------------------------------------------------------------
    # Suite 5: Protocol v13-Seq Core + SO(5) Peierls Gauge (11 gates)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    r_v13 = run_v13_all_11_gates(model=None, tag="v13_SU2_Peierls_SO5", n_adv=500, include_so5=True)
    r_v13["sec"] = round(time.perf_counter() - t0, 2)
    report["suites"]["5_v13_su2_and_so5"] = r_v13

    # ------------------------------------------------------------------
    # Suite 6: Protocol v12 / v12.5 2D Hex PDE (L=9, L=11, Reciprocal Micro<->Macro)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_hex_single = HexPureV12Single(
        C=12, C_priv=4, P_spec=6, K=5, dt=0.07,
        n_pond_substeps=4, spin_iters=2, use_wall_battery=True,
        use_live_2br=True, use_living_glia=True, edge_melt_mode="living",
    )
    g_hex_s9 = run_v12_hex_gates("HexV12_LivingGlia_EdgeMelt_L9", m_hex_single, L=9, K_norm=20, K_lyap=5)
    g_hex_s11 = run_v12_hex_gates("HexV12_LivingGlia_EdgeMelt_L11", m_hex_single, L=11, K_norm=20, K_lyap=5)

    m_hex_mm = HexReciprocalMicroMacroV12(
        C1=12, C1_priv=4, P1=6, C2=12, C2_priv=4, P2=6, K=4,
        dt=0.07, n_pond_substeps=4, spin_iters=2, reciprocal=True,
    )
    g_hex_mm9 = run_v12_hex_gates("HexV125_Reciprocal_MicroMacro_L9", m_hex_mm, L=9, K_norm=20, K_lyap=4)
    hex_pass = bool(g_hex_s9["PASS"] and g_hex_s11["PASS"] and g_hex_mm9["PASS"])
    report["suites"]["6_v12_v125_hex_pde"] = {
        "PASS": hex_pass,
        "L9_LivingGlia_EdgeMelt": g_hex_s9,
        "L11_ZeroShot_Transfer": g_hex_s11,
        "L9_Reciprocal_MicroMacro": g_hex_mm9,
        "sec": round(time.perf_counter() - t0, 2),
    }

    # ------------------------------------------------------------------
    # Suite 7: Protocol v8.5 2D ComplexWave Othello (D_4 & Z_2 on L=6 & L=8)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_oth = PurePhysicsBoardV85(
        domain="othello", pond_mode="complex_wave", C=12, C_priv=4, P_spec=6,
        dt=0.14, spin_iters=2, pond_iters=4,
    )
    g_oth6 = run_v85_board_gates("Oth_V85_ComplexWave_L6", m_oth, L=6)
    g_oth8 = run_v85_board_gates("Oth_V85_ComplexWave_L8", m_oth, L=8)
    oth_pass = bool(g_oth6["PASS"] and g_oth8["PASS"])
    report["suites"]["7_v85_othello_complex_wave"] = {
        "PASS": oth_pass,
        "L6_Othello": g_oth6,
        "L8_ZeroShot_Othello": g_oth8,
        "sec": round(time.perf_counter() - t0, 2),
    }

    report["total_sec"] = round(time.perf_counter() - t_start, 2)
    report["all_pass"] = all(s["PASS"] for s in report["suites"].values())

    if verbose:
        print("=" * 82)
        print("  SPINOR PHYSICS LAB (v0.2) — CONSTITUTIONAL FLOAT64 (1e-12) VERIFICATION SUITE")
        print("=" * 82)

        def _fmt_metrics(gv: dict) -> str:
            parts = []
            for k, v in gv.items():
                if k == "PASS":
                    continue
                if isinstance(v, float):
                    parts.append(f"{k}={v:.6f}" if "cos" in k else f"{k}={v:.2e}")
                else:
                    parts.append(f"{k}={v}")
            return ", ".join(parts)

        # 1. v15 Seq
        s1 = report["suites"]["1_v15_unified_su2_seq"]
        print(f"\n[1/7] Protocol v15 Unified SU(2) + SeedCrystal + SyncFree MP-2S + Law-B ({s1['sec']:.2f}s) -> PASS={s1['PASS']}")
        for gk, gv in s1["gates"].items():
            print(f"      - {gk:<32} PASS={str(gv['PASS']):<5} ({_fmt_metrics(gv)})")

        # 2. v15 Hex
        s2 = report["suites"]["2_v15_hex_vcycle_s3"]
        print(f"\n[2/7] Protocol v15 Hex 8-Lowdin + Isometric Tent V-Cycle + Symplectic S^3 ({s2['sec']:.2f}s) -> PASS={s2['PASS']}")
        for gk, gv in s2["gates"].items():
            print(f"      - {gk:<32} PASS={str(gv['PASS']):<5} ({_fmt_metrics(gv)})")

        # 3. v14
        s3 = report["suites"]["3_v14_su2_core"]
        print(f"\n[3/7] Protocol v14-LM SU(2) + Gross-Neveu + Rational Cayley ({s3['sec']:.2f}s) -> PASS={s3['PASS']}")
        for gk, gv in s3["gates"].items():
            print(f"      - {gk:<32} PASS={str(gv['PASS']):<5} ({_fmt_metrics(gv)})")

        # 4. MP-2S (v14)
        s4 = report["suites"]["4_complex_mp2s_optimizer"]
        print(f"\n[4/7] Complex-Hermitian MP-2S(p=1/4, rms_graft) ({s4['sec']:.2f}s) -> PASS={s4['PASS']}")
        print(f"      - U(1)_err={s4['u1_equivariance_err']:.2e}, min_Re<M,U>={s4['min_re_inner_M_U']:.3e}, P4_eigh_err={s4['p4_vs_eigh_err']:.2e}")

        # 5. v13
        s5 = report["suites"]["5_v13_su2_and_so5"]
        print(f"\n[5/7] Protocol v13-Seq Pure SU(2) + SO(5) Peierls Gauge ({s5['sec']:.2f}s) -> PASS={s5['PASS']}")
        for gk, gv in s5["gates"].items():
            print(f"      - {gk:<32} PASS={str(gv['PASS']):<5} ({_fmt_metrics(gv)})")

        # 6. v12/v12.5 Hex
        s6 = report["suites"]["6_v12_v125_hex_pde"]
        print(f"\n[6/7] Protocol v12/v12.5 2D Hex PDE (L=9, L=11, Micro<->Macro) ({s6['sec']:.2f}s) -> PASS={s6['PASS']}")
        for key in ("L9_LivingGlia_EdgeMelt", "L11_ZeroShot_Transfer"):
            g = s6[key]
            st = g["stage"]
            print(
                f"      - {key:<32} PASS={str(g['PASS']):<5} "
                f"(C2={max(g['c2_v_err'], g['c2_p_err']):.2e}, Z2xT={max(g['z2t_v_err'], g['z2t_p_err']):.2e}, "
                f"grad_m={st['grad_m_err']:.2e}, grad_Psi={st['grad_Psi_err']:.2e}, grad_b={st['grad_b_err']:.2e}, "
                f"max_dE={st['max_dE_tot']:.2e}, norm20={st['norm_err_K20']:.2e})"
            )
        gm = s6["L9_Reciprocal_MicroMacro"]
        gj = gm["joint"]
        print(
            f"      - {'L9_Reciprocal_MicroMacro':<32} PASS={str(gm['PASS']):<5} "
            f"(grad_j1={gj['grad_j1']:.2e}, grad_j2={gj['grad_j2']:.2e}, "
            f"max_dE_joint={gj['max_dE_joint']:.2e}, norm={max(gj['norm1'], gj['norm2']):.2e})"
        )

        # 7. v8.5 Othello
        s7 = report["suites"]["7_v85_othello_complex_wave"]
        print(f"\n[7/7] Protocol v8.5 2D ComplexWave Othello (L=6, L=8) ({s7['sec']:.2f}s) -> PASS={s7['PASS']}")
        for key in ("L6_Othello", "L8_ZeroShot_Othello"):
            g = s7[key]
            print(
                f"      - {key:<32} PASS={str(g['PASS']):<5} "
                f"(D4={g['d4_max']:.2e}, Z2={g['z2_max']:.2e}, grad_m={g['grad_m_err']:.2e}, "
                f"grad_A={g['grad_A_err']:.2e}, dE_tot={g['dE_rt_tot']:.2e}, norm20={g['norm_K20']:.2e})"
            )

        print("\n" + "=" * 82)
        status = "ALL 7 CONSTITUTIONAL SUITES PASSED (100%)" if report["all_pass"] else "CONSTITUTIONAL GATE FAILURE"
        print(f"  RESULT: {status} in {report['total_sec']:.2f}s (float64 CPU)")
        print("=" * 82)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Spinor Physics Lab float64 1e-12 Constitutional Verification Suite")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = parser.parse_args()
    rep = run_all_gates(verbose=(not args.json))
    if args.json:
        print(json.dumps(rep, indent=2))
    return 0 if rep["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
