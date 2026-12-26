#!/usr/bin/env python3
"""
Standalone 1-Command CPU `float64` Constitutional Physics Verification Suite (`verify.py`).

Verifies ALL `1e-12` physics invariants from scratch on CPU in strict `torch.float64` / `complex128`
(TF32 disabled, exact runtime `dt` and iteration counts, zero overrides):
  1. Protocol v14-LM Core (`SU2SequenceModelV14`, 6 gates):
     - Direct-spinor antipodal escape (`Re<Phi_hat | psi*> >= 0.999999`)
     - Global SU(2) spinor covariance & Born-Gibbs logit invariance (< 1e-12)
     - Wirtinger autograd parity (F_GN + F_tot < 1e-12) & 500-state runtime Lyapunov (0 viols, norm < 1e-12)
     - 2x2 Block-Doubling WY reflection scan (beta in [0, 2]) & Log-Rescaled SL(2,C) Blelloch (T=2048) parity
     - Exact causality (0.0), zero stale-overwrite ghost (0.0), zero Muon scalar violations
     - Exact 720-deg spinor Larmor sign-flip (< 1e-12)
  2. Complex-Hermitian MP-2S(p=1/4, rms_graft) Optimizer Gate:
     - Exact U(1) gauge equivariance (< 1e-12), strict descent alignment, P4 spectral parity vs eigh (< 1e-11)
  3. Protocol v13-Seq Core (`SU2SequenceModelV13` + `SO(5)` Peierls Gauge, 11 gates):
     - Peierls U(2) unitarity (< 1e-14), left-ordered Blelloch parity, Sym^2 & Born ray homogeneity,
       Read-Before-Write retrieval, alpha=25 WY stress test, 720-deg Larmor, runtime Lyapunov, SO(5) det=+1
  4. Protocol v12 / v12.5 2D Hex PDE (`HexPureV12Single` & `HexReciprocalMicroMacroV12` on L=9 & L=11)
     + Protocol v8.5 2D ComplexWave Othello (`PurePhysicsBoardV85` on L=6 & L=8):
     - diag(J_self) == 0, exact variational grad_m / grad_Psi / grad_b (< 1e-12),
       exact block-wise runtime Lyapunov descent, K=20 unit-sphere norm (< 1e-12),
       exact C_2 / Z_2xT (Hex) & D_4 / Z_2 (Othello) equivariance, and joint Newton's 3rd Law Micro<->Macro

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
from lab.core.hex_v12_pure import HexPureV12Single, HexReciprocalMicroMacroV12
from lab.core.optim_mp2s import verify_complex_mp2s_gates
from lab.core.pond_fields import PurePhysicsBoardV85
from lab.core.su2_waveguide_v14 import SU2SequenceModelV14


def run_all_gates(verbose: bool = True) -> dict:
    t_start = time.perf_counter()
    torch.manual_seed(2026)
    report: dict = {"suites": {}, "all_pass": False, "total_sec": 0.0}

    # ------------------------------------------------------------------
    # Suite 1: Protocol v14-LM Core (6 float64 1e-12 gates)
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
    report["suites"]["1_v14_su2_core"] = r_v14

    # ------------------------------------------------------------------
    # Suite 2: Complex-Hermitian MP-2S(p=1/4, rms_graft) Optimizer Gate
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    r_mp2s = verify_complex_mp2s_gates(verbose=False)
    r_mp2s["sec"] = round(time.perf_counter() - t0, 2)
    report["suites"]["2_complex_mp2s_optimizer"] = r_mp2s

    # ------------------------------------------------------------------
    # Suite 3: Protocol v13-Seq Core + SO(5) Peierls Gauge (11 gates)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    r_v13 = run_v13_all_11_gates(model=None, tag="v13_SU2_Peierls_SO5", n_adv=500, include_so5=True)
    r_v13["sec"] = round(time.perf_counter() - t0, 2)
    report["suites"]["3_v13_su2_and_so5"] = r_v13

    # ------------------------------------------------------------------
    # Suite 4a: Protocol v12 / v12.5 2D Hex PDE (Single + LivingGlia + EdgeMelt & Reciprocal Micro<->Macro)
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
    report["suites"]["4_v12_v125_hex_pde"] = {
        "PASS": hex_pass,
        "L9_LivingGlia_EdgeMelt": g_hex_s9,
        "L11_ZeroShot_Transfer": g_hex_s11,
        "L9_Reciprocal_MicroMacro": g_hex_mm9,
        "sec": round(time.perf_counter() - t0, 2),
    }

    # ------------------------------------------------------------------
    # Suite 4b: Protocol v8.5 2D ComplexWave Othello (D_4 & Z_2 on L=6 & L=8)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    m_oth = PurePhysicsBoardV85(
        domain="othello", pond_mode="complex_wave", C=12, C_priv=4, P_spec=6,
        dt=0.14, spin_iters=2, pond_iters=4,
    )
    g_oth6 = run_v85_board_gates("Oth_V85_ComplexWave_L6", m_oth, L=6)
    g_oth8 = run_v85_board_gates("Oth_V85_ComplexWave_L8", m_oth, L=8)
    oth_pass = bool(g_oth6["PASS"] and g_oth8["PASS"])
    report["suites"]["5_v85_othello_complex_wave"] = {
        "PASS": oth_pass,
        "L6_Othello": g_oth6,
        "L8_ZeroShot_Othello": g_oth8,
        "sec": round(time.perf_counter() - t0, 2),
    }

    report["total_sec"] = round(time.perf_counter() - t_start, 2)
    report["all_pass"] = all(s["PASS"] for s in report["suites"].values())

    if verbose:
        print("=" * 78)
        print("  SPINOR PHYSICS LAB — CONSTITUTIONAL FLOAT64 (1e-12) VERIFICATION SUITE")
        print("=" * 78)
        # 1. v14
        s1 = report["suites"]["1_v14_su2_core"]
        print(f"\n[1/5] Protocol v14-LM SU(2) + Gross-Neveu + Rational Cayley ({s1['sec']:.2f}s) -> PASS={s1['PASS']}")
        for gk, gv in s1["gates"].items():
            metrics = ", ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in gv.items() if k != "PASS")
            print(f"      - {gk:<26} PASS={str(gv['PASS']):<5} ({metrics})")

        # 2. MP-2S
        s2 = report["suites"]["2_complex_mp2s_optimizer"]
        print(f"\n[2/5] Complex-Hermitian MP-2S(p=1/4, rms_graft) ({s2['sec']:.2f}s) -> PASS={s2['PASS']}")
        print(f"      - U(1)_err={s2['u1_equivariance_err']:.2e}, min_Re<M,U>={s2['min_re_inner_M_U']:.3e}, P4_eigh_err={s2['p4_vs_eigh_err']:.2e}")

        # 3. v13
        s3 = report["suites"]["3_v13_su2_and_so5"]
        print(f"\n[3/5] Protocol v13-Seq Pure SU(2) + SO(5) Peierls Gauge ({s3['sec']:.2f}s) -> PASS={s3['PASS']}")
        for gk, gv in s3["gates"].items():
            metrics = ", ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in gv.items() if k != "PASS")
            print(f"      - {gk:<32} PASS={str(gv['PASS']):<5} ({metrics})")

        # 4. v12/v12.5 Hex
        s4 = report["suites"]["4_v12_v125_hex_pde"]
        print(f"\n[4/5] Protocol v12/v12.5 2D Hex PDE (L=9, L=11, Micro<->Macro) ({s4['sec']:.2f}s) -> PASS={s4['PASS']}")
        for key in ("L9_LivingGlia_EdgeMelt", "L11_ZeroShot_Transfer"):
            g = s4[key]
            st = g["stage"]
            print(
                f"      - {key:<26} PASS={str(g['PASS']):<5} "
                f"(C2={max(g['c2_v_err'], g['c2_p_err']):.2e}, Z2xT={max(g['z2t_v_err'], g['z2t_p_err']):.2e}, "
                f"grad_m={st['grad_m_err']:.2e}, grad_Psi={st['grad_Psi_err']:.2e}, grad_b={st['grad_b_err']:.2e}, "
                f"max_dE={st['max_dE_tot']:.2e}, norm20={st['norm_err_K20']:.2e})"
            )
        gm = s4["L9_Reciprocal_MicroMacro"]
        gj = gm["joint"]
        print(
            f"      - {'L9_Reciprocal_MicroMacro':<26} PASS={str(gm['PASS']):<5} "
            f"(grad_j1={gj['grad_j1']:.2e}, grad_j2={gj['grad_j2']:.2e}, "
            f"max_dE_joint={gj['max_dE_joint']:.2e}, norm={max(gj['norm1'], gj['norm2']):.2e})"
        )

        # 5. v8.5 Othello
        s5 = report["suites"]["5_v85_othello_complex_wave"]
        print(f"\n[5/5] Protocol v8.5 2D ComplexWave Othello (L=6, L=8) ({s5['sec']:.2f}s) -> PASS={s5['PASS']}")
        for key in ("L6_Othello", "L8_ZeroShot_Othello"):
            g = s5[key]
            print(
                f"      - {key:<26} PASS={str(g['PASS']):<5} "
                f"(D4={g['d4_max']:.2e}, Z2={g['z2_max']:.2e}, grad_m={g['grad_m_err']:.2e}, "
                f"grad_A={g['grad_A_err']:.2e}, dE_tot={g['dE_rt_tot']:.2e}, norm20={g['norm_K20']:.2e})"
            )

        print("\n" + "=" * 78)
        status = "ALL CONSTITUTIONAL GATES PASSED (100%)" if report["all_pass"] else "CONSTITUTIONAL GATE FAILURE"
        print(f"  RESULT: {status} in {report['total_sec']:.2f}s (float64 CPU)")
        print("=" * 78)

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
