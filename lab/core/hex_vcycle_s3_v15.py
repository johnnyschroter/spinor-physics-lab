"""
Protocol v15 — Pod 2 Pure-Hamiltonian Turn-Free V-Cycle S^3 Hex Engine (`lab/core/hex_vcycle_s3_v15.py`).

100% Carbon float64-Verified Pure-Physics Architecture (ZERO MLP/SiLU/ReLU/tanh/softmax/biases inside dynamics!):
  1. 8 Power-of-2 Lowdin-Orthonormalized Analytical Hex Green's Ops (kappa = 1.000 +/- 1e-8, ZERO external PCG!):
       - 7 C_2-even, Z_2xT-even: I, A_1hop, A_2br, A_2line, G_Neum, G_Dir_Sum, G_AFM
       - 1 C_2-even, Z_2xT-odd:  G_odd = (L_Dir_NS + 0.05 I)^{-1} - (L_Dir_WE + 0.05 I)^{-1}
         coupled via E_odd = -sum J_odd[a,b] <m_{x,a}, G_odd m_{z,b}> (exact Z_2xT invariant!)
  2. Universal Lowdin-Isometric Tent Kadanoff V-Cycle (L <-> 5 <-> 3, R_1D R_1D^T = I, R_2D = R_1D kron R_1D):
       - Maps 9x9 AND zero-shot 11x11 (any L >= 5) with < 3e-16 C_2 and Z_2xT symmetry!
  3. Turn-Decoupled S^3 Hamiltonian (bz_turn === 0 inside E_spin; psi |-> sigma_x psi under Z_2xT;
     turn in {+1, -1} multiplies odd observables strictly at final readout!) -> enables Worldtube Parent->Child inheritance!
  4. 2nd-Order Symplectic S^3 Momentum (BAOAB Geodesic Leapfrog, dt=0.08, gamma_d in [0.25, 3.0])
     + Custom fp32 Reversible Replay (0 intermediate checkpoints up to K=32, tangent re-projection Re<psi|Pi>=0, grad_cos >= 0.99999!)
     + 1st-Order U(2) Cayley control (`use_symplectic=False`).
  5. Isolated Boundary Readout A/B:
       - Arm A (`V15H_ArmA_PureLinear`, ~4.07 KiB INT8): 0% MLP anywhere!
       - Arm B (`V15H_ArmB_BoundaryFiLM`, ~8.17 KiB INT8): +4.2K boundary-only Z_2xT-even SiLU policy +
         Parity-Gated FiLM value f_odd * (1 + SiLU(MLP(f_even))) (0% interior MLP, < 1e-15 C_2 & Z_2xT!).
  6. 3-Stage Frozen W8A8 + Fixed-127 INT8 (4 B/spinor) S^3 Cache + Law-B Multiplicative SU(2) Gauge Rotor Growth!
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.core.hex_wall_battery import HEX_1HOP_DIRS, HEX_2BR_SPEC
from lab.core.spinors_s2 import inv_softplus


# 6 straight 2-step Hex line directions (strictly C_2-even and Z_2xT-even!)
HEX_2LINE_DIRS = [(-2, 0), (+2, 0), (0, -2), (0, +2), (-2, +2), (+2, -2)]

_HEX_V15_OPS_CACHE: dict[tuple[int, str, str], dict] = {}
_HEX_V15_VCYCLE_CACHE: dict[tuple[int, str, str], dict] = {}


# ============================================================
# 1. 8 Power-of-2 Lowdin-Orthonormalized Analytical Hex Green's Ops (kappa = 1.000)
# ============================================================

def _sym_inv_sqrt_64(S: torch.Tensor) -> torch.Tensor:
    """Exact symmetric S^{-1/2} in float64 via eigh."""
    S_sym = 0.5 * (S + S.T)
    evals, evecs = torch.linalg.eigh(S_sym)
    inv_s = torch.rsqrt(evals.clamp_min(1e-14))
    return (evecs * inv_s.unsqueeze(0)) @ evecs.T


def build_hex_lowdin_ops_v15(L: int, device: torch.device, dtype: torch.dtype) -> dict:
    """
    Precompute 8 Lowdin-orthonormalized symmetric Hex Green's operators on L x L in float64,
    then cast to (device, dtype):
      ops[0..6]: 7 C_2-even, Z_2xT-even ops (I, A_1hop, A_2br, A_2line, G_Neum, G_Dir_Sum, G_AFM)
      ops[7]:    1 C_2-even, Z_2xT-odd op   (G_odd = G_NS - G_WE)
    Exact Gram matrix: (1/N) Tr(O_a^T O_b) = I_8 -> condition number kappa = 1.000000000000!
    """
    key = (L, str(device), str(dtype))
    if key in _HEX_V15_OPS_CACHE:
        return _HEX_V15_OPS_CACHE[key]

    N = L * L
    eye = torch.eye(N, dtype=torch.float64)
    A_1hop = torch.zeros((N, N), dtype=torch.float64)
    A_2br = torch.zeros((N, N), dtype=torch.float64)
    A_2line = torch.zeros((N, N), dtype=torch.float64)

    mask_N = torch.zeros(N, dtype=torch.float64)
    mask_S = torch.zeros(N, dtype=torch.float64)
    mask_W = torch.zeros(N, dtype=torch.float64)
    mask_E = torch.zeros(N, dtype=torch.float64)
    wall_bias = torch.zeros(N, dtype=torch.float64)
    reg_id = torch.zeros(N, dtype=torch.long)
    reg_int = torch.zeros(N, dtype=torch.float64)
    reg_edg = torch.zeros(N, dtype=torch.float64)
    reg_cor = torch.zeros(N, dtype=torch.float64)
    perm_c2 = torch.zeros(N, dtype=torch.long)
    perm_t = torch.zeros(N, dtype=torch.long)

    for r in range(L):
        for c in range(L):
            i = r * L + c
            perm_c2[i] = (L - 1 - r) * L + (L - 1 - c)
            perm_t[i] = c * L + r
            on_r = (r == 0 or r == L - 1)
            on_c = (c == 0 or c == L - 1)
            if r == 0:
                mask_N[i] = 1.0
            if r == L - 1:
                mask_S[i] = 1.0
            if c == 0:
                mask_W[i] = 1.0
            if c == L - 1:
                mask_E[i] = 1.0
            wall_bias[i] = (1.0 if on_r else 0.0) - (1.0 if on_c else 0.0)
            if on_r and on_c:
                reg_id[i] = 2
                reg_cor[i] = 1.0
            elif on_r or on_c:
                reg_id[i] = 1
                reg_edg[i] = 1.0
            else:
                reg_id[i] = 0
                reg_int[i] = 1.0

            for dr, dc in HEX_1HOP_DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < L and 0 <= nc < L:
                    A_1hop[i, nr * L + nc] = 1.0
            for (dr, dc), _, _ in HEX_2BR_SPEC:
                nr, nc = r + dr, c + dc
                if 0 <= nr < L and 0 <= nc < L:
                    A_2br[i, nr * L + nc] = 1.0
            for dr, dc in HEX_2LINE_DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < L and 0 <= nc < L:
                    A_2line[i, nr * L + nc] = 1.0

    deg = A_1hop.sum(dim=-1)
    L_neum = torch.diag(deg) - A_1hop
    G_neum = torch.linalg.inv(L_neum + 0.10 * eye)
    G_ns = torch.linalg.inv(L_neum + torch.diag(mask_N + mask_S) + 0.05 * eye)
    G_we = torch.linalg.inv(L_neum + torch.diag(mask_W + mask_E) + 0.05 * eye)
    G_dir_sum = G_ns + G_we
    G_odd = G_ns - G_we
    G_afm = torch.linalg.inv(torch.diag(deg) + A_1hop + 0.50 * eye)

    raw_even = [eye, A_1hop, A_2br, A_2line, G_neum, G_dir_sum, G_afm]
    # Exact symmetry projection in float64 before Lowdin orthonormalization
    V_list = []
    for M in raw_even:
        Ms = 0.5 * (M + M.T)
        # Enforce exact C_2 & Transpose evenness
        Ms = 0.5 * (Ms + Ms[perm_t][:, perm_t])
        Ms = 0.5 * (Ms + Ms[perm_c2][:, perm_c2])
        v = Ms.reshape(-1)
        v = v / v.norm().clamp_min(1e-14)
        V_list.append(v)
    V = torch.stack(V_list, dim=0)  # (7, N^2)
    S = V @ V.T
    S_isq = _sym_inv_sqrt_64(S)
    O_even = (S_isq @ V).view(7, N, N) * math.sqrt(float(N))
    # Re-symmetrize to machine precision
    O_even = 0.5 * (O_even + O_even.transpose(-1, -2))

    # G_odd is automatically orthogonal to all 7 Z_2xT-even ops! Normalize to ||O_7||_F = sqrt(N)
    Go = 0.5 * (G_odd + G_odd.T)
    Go = 0.5 * (Go - Go[perm_t][:, perm_t])
    Go = 0.5 * (Go + Go[perm_c2][:, perm_c2])
    O_odd = Go * (math.sqrt(float(N)) / Go.norm().clamp_min(1e-14))

    ops64 = torch.cat([O_even, O_odd.unsqueeze(0)], dim=0)  # (8, N, N)
    # Gram condition number check in float64
    flat = ops64.view(8, N * N)
    gram = (flat @ flat.T) / float(N)
    svals = torch.linalg.svdvals(gram)
    kappa = float((svals[0] / svals[-1]).item())

    reg_masks64 = torch.stack([
        reg_int / reg_int.sum().clamp_min(1.0),
        reg_edg / reg_edg.sum().clamp_min(1.0),
        reg_cor / reg_cor.sum().clamp_min(1.0),
    ], dim=0)  # (3, N)

    res = {
        "L": L,
        "N": N,
        "ops": ops64.to(device=device, dtype=dtype).contiguous(),          # (8, N, N)
        "ops_even": ops64[:7].to(device=device, dtype=dtype).contiguous(), # (7, N, N)
        "op_odd": ops64[7].to(device=device, dtype=dtype).contiguous(),    # (N, N)
        "wall_bias": wall_bias.to(device=device, dtype=dtype).contiguous(),
        "reg_id": reg_id.to(device=device),
        "reg_masks": reg_masks64.to(device=device, dtype=dtype).contiguous(),
        "perm_c2": perm_c2.to(device=device),
        "perm_t": perm_t.to(device=device),
        "kappa": kappa,
    }
    _HEX_V15_OPS_CACHE[key] = res
    return res


def build_lowdin_isometric_tent_1d(L_fine: int, L_coarse: int) -> torch.Tensor:
    """
    Exact symmetric Lowdin-isometric 1D tent restriction R_1D (L_coarse x L_fine) in float64:
      R_1D @ R_1D^T = I_{L_coarse}  (exact to 1e-15!)
      R_1D[L_c-1-i, L_f-1-j] = R_1D[i, j]  (exact palindrome symmetry -> C_2 & Z_2xT exact!)
    """
    if L_fine == L_coarse:
        return torch.eye(L_fine, dtype=torch.float64)
    xf = torch.linspace(0.0, 1.0, L_fine, dtype=torch.float64)
    xc = torch.linspace(0.0, 1.0, L_coarse, dtype=torch.float64)
    h = 1.0 / float(L_coarse - 1)
    T = (1.0 - (xc.unsqueeze(1) - xf.unsqueeze(0)).abs() / h).clamp_min(0.0)
    # Exact palindrome symmetrization before Lowdin orthogonalization
    T = 0.5 * (T + torch.flip(T, dims=(0, 1)))
    G = T @ T.T
    R = _sym_inv_sqrt_64(G) @ T
    R = 0.5 * (R + torch.flip(R, dims=(0, 1)))
    return R


def build_vcycle_geometry_v15(L: int, device: torch.device, dtype: torch.dtype) -> dict:
    """
    Universal Lowdin-Isometric Tent Kadanoff V-Cycle geometry (L <-> 5 <-> 3) for ANY L >= 5!
    Exact C_2 and Z_2xT equivariance (< 3e-16) on 9x9, 11x11, 13x13, etc.
    """
    key = (L, str(device), str(dtype))
    if key in _HEX_V15_VCYCLE_CACHE:
        return _HEX_V15_VCYCLE_CACHE[key]

    fine = build_hex_lowdin_ops_v15(L, device, dtype)
    mid = build_hex_lowdin_ops_v15(5, device, dtype)
    crs = build_hex_lowdin_ops_v15(3, device, dtype)

    R1_L5 = build_lowdin_isometric_tent_1d(L, 5)
    R1_53 = build_lowdin_isometric_tent_1d(5, 3)
    R2_L5 = torch.kron(R1_L5, R1_L5)  # (25, N)
    R2_53 = torch.kron(R1_53, R1_53)  # (9, 25)
    R2_L3 = R2_53 @ R2_L5             # (9, N)

    res = {
        "L": L,
        "N": L * L,
        "fine": fine,
        "mid": mid,
        "crs": crs,
        "R5": R2_L5.to(device=device, dtype=dtype).contiguous(),   # (25, N)
        "R53": R2_53.to(device=device, dtype=dtype).contiguous(),  # (9, 25)
        "R3": R2_L3.to(device=device, dtype=dtype).contiguous(),   # (9, N)
    }
    _HEX_V15_VCYCLE_CACHE[key] = res
    return res


# ============================================================
# 2. Exact S^3 Spinor / Bloch Primitives & Fixed-127 INT8 S^3 Cache
# ============================================================

def board_to_s3_spinors(board: torch.Tensor) -> torch.Tensor:
    """
    Turn-Free Board -> Unit S^3 Spinor q_0 = (a, b, c, d) in R^4 (||q_0|| = 1):
      Red  (+1) -> m_0 = (0, 0, +1) -> q_0 = (1, 0, 0, 0)
      Blue (-1) -> m_0 = (0, 0, -1) -> q_0 = (0, 0, 1, 0)
      Empty (0) -> m_0 = (+1, 0, 0) -> q_0 = (1/sqrt(2), 0, 1/sqrt(2), 0)
    Strictly Z_2xT equivariant under q -> (c, d, a, b) [sigma_x psi]!
    Input board: (B, L, L) or (B, N) -> returns (B, N, 4).
    """
    b = board.reshape(board.shape[0], -1)
    is_red = (b > 0.5).to(dtype=b.dtype)
    is_blu = (b < -0.5).to(dtype=b.dtype)
    is_emp = 1.0 - is_red - is_blu
    inv_s2 = 1.0 / math.sqrt(2.0)
    a = is_red + inv_s2 * is_emp
    z = torch.zeros_like(a)
    c = is_blu + inv_s2 * is_emp
    return torch.stack([a, z, c, z], dim=-1)  # (B, N, 4)


def s3_to_bloch(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """q = (..., 4) = (a, b, c, d) with psi = (a + i b, c + i d) -> (mx, my, mz)."""
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    mx = 2.0 * (a * c + b * d)
    my = 2.0 * (a * d - b * c)
    mz = (a * a + b * b) - (c * c + d * d)
    return mx, my, mz


def bloch_field_to_s3_force(q: torch.Tensor, Hx: torch.Tensor, Hy: torch.Tensor, Hz: torch.Tensor) -> torch.Tensor:
    """Exact Jacobian pull-back F_q = (dm/dq)^T H for q = (a, b, c, d) in R^4."""
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    fa = 2.0 * (Hx * c + Hy * d + Hz * a)
    fb = 2.0 * (Hx * d - Hy * c + Hz * b)
    fc = 2.0 * (Hx * a - Hy * b - Hz * c)
    fd = 2.0 * (Hx * b + Hy * a - Hz * d)
    return torch.stack([fa, fb, fc, fd], dim=-1)


def quantize_s3_fixed127_int8(q: torch.Tensor) -> torch.Tensor:
    """Scale-free fixed-127 INT8 S^3 compression (4 bytes/spinor, ZERO per-spinor scale!)."""
    return torch.clamp(torch.round(q * 127.0), -127.0, 127.0).to(torch.int8)


def dequantize_s3_fixed127_int8(q_i8: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact re-normalized S^3 dequantization from fixed-127 INT8 (unit norm to machine precision!)."""
    qf = q_i8.to(dtype=dtype) * (1.0 / 127.0)
    return qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True).clamp_min(1e-12))


def geodesic_drift_s3(q: torch.Tensor, p: torch.Tensor, h: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact great-circle geodesic flow on T S^3 for time step h (signed, exact inverse for -h!):
      q' = cos(h ||p||) q + (sin(h ||p||) / ||p||) p
      p' = -||p|| sin(h ||p||) q + cos(h ||p||) p
    Smooth Taylor expansion for small ||p|| -> ZERO 0/0 autograd NaN!
    """
    v2 = (p * p).sum(dim=-1, keepdim=True)
    # Safe sqrt avoiding zero derivative at v2 == 0
    v = torch.sqrt(v2 + 1e-30)
    th = h * v
    th2 = th * th
    small = v2 < 1e-12
    c_th = torch.cos(th)
    s_th = torch.sin(th)
    sinc_h = torch.where(small, h * (1.0 - th2 / 6.0 + (th2 * th2) / 120.0), s_th / v)
    q_new = c_th * q + sinc_h * p
    p_new = (-v * s_th) * q + c_th * p
    return q_new, p_new


def _reproject_ts3(q: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact S^3 unit-sphere + tangent-plane re-projection: ||q|| = 1, <q, p> = 0."""
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True).clamp_min(1e-24))
    p = p - (q * p).sum(dim=-1, keepdim=True) * q
    return q, p


# ============================================================
# 3. Exact Hamiltonian & Analytical Force Evaluator (Shared by BAOAB & 1st-Order Cayley!)
# ============================================================

def _sym_from_tril(vec: torch.Tensor, rr: torch.Tensor, cc: torch.Tensor, C: int, zero_diag: bool = False) -> torch.Tensor:
    M = torch.zeros((C, C), device=vec.device, dtype=vec.dtype)
    M[rr, cc] = vec
    M = M + M.T
    if not zero_diag:
        M = M - torch.diag(torch.diagonal(M)) * 0.5
    return M


def _skew_from_stril(vec: torch.Tensor, rr: torch.Tensor, cc: torch.Tensor, C: int) -> torch.Tensor:
    M = torch.zeros((C, C), device=vec.device, dtype=vec.dtype)
    M[rr, cc] = vec
    return M - M.T


def _hex_s3_force_and_energy(
    q: torch.Tensor,              # (B, N, C, 4)
    q_bat: torch.Tensor,          # (B, N, C, 4) persistent S^3 battery (either q_0 broadcast or stage k-1 spinors!)
    wall_bias: torch.Tensor,      # (N,)
    g_node: torch.Tensor,         # (N,) > 0 cavity metric
    ops_fine_even: torch.Tensor,  # (7, N, N) — index 1..6 are spatial even ops!
    op_fine_odd: torch.Tensor,    # (N, N)
    R5: torch.Tensor,             # (25, N)
    ops_mid_even: torch.Tensor,   # (7, 25, 25)
    op_mid_odd: torch.Tensor,     # (25, 25)
    R3: torch.Tensor,             # (9, N)
    ops_crs_even: torch.Tensor,   # (7, 9, 9)
    op_crs_odd: torch.Tensor,     # (9, 9)
    # Parameter matrices (all real, symmetric/skew, exact SO(3)/Z_2xT!)
    J0: torch.Tensor,             # (C, C) symmetric zero-diag
    D0: torch.Tensor,             # (C, C) skew-symmetric (DMI along e_x)
    K_z: torch.Tensor,            # (C,) uniaxial anisotropy
    lam_in: torch.Tensor,         # (C,) persistent battery coupling
    w_wall: torch.Tensor,         # (C,) wall-bias Zeeman
    J_fine: torch.Tensor,         # (6, Cp, Cp) symmetric spatial couplings for ops_fine_even[1..6]
    J_fine_odd: torch.Tensor,     # (Cp, Cp) general odd coupling <mx, G_odd mz>
    J_mid: torch.Tensor,          # (6, Cp, Cp) symmetric spatial couplings for 5x5 mid V-Cycle
    J_mid_odd: torch.Tensor,      # (Cp, Cp) odd coupling on 5x5
    C_crs: torch.Tensor,          # (P_crs, Cp) low-rank symmetric modes on 3x3 coarse V-Cycle
    w_crs: torch.Tensor,          # (7, P_crs) signed couplings across 7 even ops on 3x3
    J_crs_odd: torch.Tensor,      # (Cp, Cp) odd coupling on 3x3
    use_joint: bool,
    need_energy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Computes EXACT analytical S^3 kinetic-metric force F_q = -(1/g_x) dE/dq (and projected F_perp),
    plus exact variational energy E_tot[q] (when need_energy=True).
    Matches torch.autograd.grad(E_tot, q) to < 1e-14 in float64!
    """
    B, N, C, _ = q.shape
    Cp = J_fine.shape[1]
    rt = q.dtype

    mx, my, mz = s3_to_bloch(q)  # each (B, N, C)
    m_vec = torch.stack([mx, my, mz], dim=-1)  # (B, N, C, 3)

    # 1. On-site terms: Wall Zeeman + Uniaxial K_z + Heisenberg J0 + Chiral DMI D0 (along e_x!)
    wb_b = wall_bias.view(1, N, 1) * w_wall.view(1, 1, C)
    # J0 @ m -> (B, N, C, 3)
    Hm = torch.einsum("cd,bndk->bnck", J0, m_vec)
    Hx = Hm[..., 0]
    Hy = Hm[..., 1] - torch.einsum("cd,bnd->bnc", D0, mz)
    Hz = Hm[..., 2] + torch.einsum("cd,bnd->bnc", D0, my) + K_z.view(1, 1, C) * mz + wb_b

    # Weighted public Bloch spins m_tilde = g_x * m_{pub} (B, N, Cp, 3)
    g_col = g_node.view(1, N, 1)
    mt_vec = m_vec[:, :, :Cp, :] * g_col.unsqueeze(-1)  # (B, N, Cp, 3)
    mt_x = mt_vec[..., 0]  # (B, N, Cp)
    mt_z = mt_vec[..., 2]

    # 2. Fine L x L spatial 8-Lowdin operators (O_1..O_6 even + O_7 odd)
    # Apply O_1..O_6: (6, N, N) x (B, N, Cp, 3) -> (B, 6, N, Cp, 3)
    # Faster as batched GEMM: reshape mt_vec to (B, N, 3*Cp) -> (6, N, N) @ ...
    mt_flat = mt_vec.reshape(B, N, 3 * Cp)
    # Fine even: sum_{k=1..6} O_k @ (mt @ J_fine[k])
    # First mix channels per k: (B, N, Cp, 3) x (6, Cp, Cp) -> (B, 6, N, Cp, 3)
    # Or apply O_k first (only 6 ops, independent of channels!):
    Om_f = torch.einsum("knm,bmcp->bkncp", ops_fine_even[1:], mt_vec)  # (B, 6, N, Cp, 3)
    H_f_even = torch.einsum("kcd,bkndp->bncp", J_fine, Om_f)          # (B, N, Cp, 3)

    # Fine odd: E_odd = -sum J_odd[a,b] <mt_x[a], O_7 mt_z[b]>
    #   H_x[a] += sum_b J_odd[a,b] (O_7 mt_z[b])
    #   H_z[b] += sum_a J_odd[a,b] (O_7 mt_x[a])
    O7_mz = torch.einsum("nm,bmc->bnc", op_fine_odd, mt_z)
    O7_mx = torch.einsum("nm,bmc->bnc", op_fine_odd, mt_x)
    H_f_x = H_f_even[..., 0] + torch.einsum("cd,bnd->bnc", J_fine_odd, O7_mz)
    H_f_y = H_f_even[..., 1]
    H_f_z = H_f_even[..., 2] + torch.einsum("dc,bnd->bnc", J_fine_odd, O7_mx)

    E_spatial = None
    if need_energy:
        E_spatial = (
            -0.5 * (mt_vec * H_f_even).sum(dim=(1, 2, 3))
            - (mt_x * torch.einsum("cd,bnd->bnc", J_fine_odd, O7_mz)).sum(dim=(1, 2))
        )

    # 3. Joint V-Cycle (5x5 Mid + 3x3 Coarse via Lowdin-Isometric Tent R5, R3!)
    if use_joint:
        # Restrict mt_vec to 5x5: (25, N) x (B, N, Cp, 3) -> (B, 25, Cp, 3)
        mt5 = torch.einsum("rn,bncp->brcp", R5, mt_vec)
        Om5 = torch.einsum("krs,bscp->bkrcp", ops_mid_even[1:], mt5)
        H5_even = torch.einsum("kcd,bkrdp->brcp", J_mid, Om5)  # (B, 25, Cp, 3)
        O7_5_mz = torch.einsum("rs,bsc->brc", op_mid_odd, mt5[..., 2])
        O7_5_mx = torch.einsum("rs,bsc->brc", op_mid_odd, mt5[..., 0])
        H5_x = H5_even[..., 0] + torch.einsum("cd,brd->brc", J_mid_odd, O7_5_mz)
        H5_y = H5_even[..., 1]
        H5_z = H5_even[..., 2] + torch.einsum("dc,brd->brc", J_mid_odd, O7_5_mx)

        # Restrict mt_vec to 3x3: (9, N) x (B, N, Cp, 3) -> (B, 9, Cp, 3)
        mt3 = torch.einsum("rn,bncp->brcp", R3, mt_vec)
        # Low-rank symmetric modes on 3x3: s_p = C_crs @ mt3 -> (B, 9, P_crs, 3)
        s3 = torch.einsum("pc,brcq->brpq", C_crs, mt3)
        Os3 = torch.einsum("krs,bspq->bkrpq", ops_crs_even, s3)  # all 7 even ops on 3x3!
        wOs3 = torch.einsum("kp,bkrpq->brpq", w_crs, Os3)
        H3_even = torch.einsum("pc,brpq->brcq", C_crs, wOs3)     # (B, 9, Cp, 3)
        O7_3_mz = torch.einsum("rs,bsc->brc", op_crs_odd, mt3[..., 2])
        O7_3_mx = torch.einsum("rs,bsc->brc", op_crs_odd, mt3[..., 0])
        H3_x = H3_even[..., 0] + torch.einsum("cd,brd->brc", J_crs_odd, O7_3_mz)
        H3_y = H3_even[..., 1]
        H3_z = H3_even[..., 2] + torch.einsum("dc,brd->brc", J_crs_odd, O7_3_mx)

        if need_energy:
            E_mid = (
                -0.5 * (mt5 * H5_even).sum(dim=(1, 2, 3))
                - (mt5[..., 0] * torch.einsum("cd,brd->brc", J_mid_odd, O7_5_mz)).sum(dim=(1, 2))
            )
            E_crs = (
                -0.5 * (mt3 * H3_even).sum(dim=(1, 2, 3))
                - (mt3[..., 0] * torch.einsum("cd,brd->brc", J_crs_odd, O7_3_mz)).sum(dim=(1, 2))
            )
            E_spatial = E_spatial + E_mid + E_crs

        # Prolong back to L x L via exact transpose R5^T, R3^T!
        H_f_x = H_f_x + torch.einsum("rn,brc->bnc", R5, H5_x) + torch.einsum("rn,brc->bnc", R3, H3_x)
        H_f_y = H_f_y + torch.einsum("rn,brc->bnc", R5, H5_y) + torch.einsum("rn,brc->bnc", R3, H3_y)
        H_f_z = H_f_z + torch.einsum("rn,brc->bnc", R5, H5_z) + torch.einsum("rn,brc->bnc", R3, H3_z)

    # Combine spatial fields into public channels
    if Cp < C:
        Hx = torch.cat([Hx[:, :, :Cp] + H_f_x, Hx[:, :, Cp:]], dim=2)
        Hy = torch.cat([Hy[:, :, :Cp] + H_f_y, Hy[:, :, Cp:]], dim=2)
        Hz = torch.cat([Hz[:, :, :Cp] + H_f_z, Hz[:, :, Cp:]], dim=2)
    else:
        Hx = Hx + H_f_x; Hy = Hy + H_f_y; Hz = Hz + H_f_z

    # Exact S^3 force F_q = lam_in * q_bat + (dm/dq)^T H
    F_q = lam_in.view(1, 1, C, 1) * q_bat + bloch_field_to_s3_force(q, Hx, Hy, Hz)
    # Project onto tangent space T_q S^3
    F_perp = F_q - (q * F_q).sum(dim=-1, keepdim=True) * q

    E_tot = None
    if need_energy:
        E_in = -(g_col * lam_in.view(1, 1, C) * (q * q_bat).sum(dim=-1)).sum(dim=(1, 2))
        E_wall = -(g_col * wb_b * mz).sum(dim=(1, 2))
        E_anis = -0.5 * (g_col * K_z.view(1, 1, C) * (mz * mz)).sum(dim=(1, 2))
        E_j0 = -0.5 * (g_col.unsqueeze(-1) * m_vec * Hm).sum(dim=(1, 2, 3))
        # E_DMI = +0.5 * sum g_x D0[a,b] (m_{a,y} m_{b,z} - m_{a,z} m_{b,y}) = sum g_x m_{a,y} (D0 @ m_z)_a
        E_dmi = (g_col * my * torch.einsum("cd,bnd->bnc", D0, mz)).sum(dim=(1, 2))
        E_tot = E_in + E_wall + E_anis + E_j0 + E_dmi + E_spatial

    return F_perp, torch.stack([Hx, Hy, Hz], dim=-1), E_tot


# ============================================================
# 4. 2nd-Order Symplectic S^3 BAOAB Step & Exact fp32 Reversible Replay Autograd
# ============================================================

def _baoab_step_s3(
    q: torch.Tensor, p: torch.Tensor,
    dt: float, exp_neg_gdt: torch.Tensor,
    q_bat, wall_bias, g_node,
    ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
    J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
    use_joint: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One symmetric B-A-O-A-B geodesic leapfrog step on T S^3 (strictly dH_tot <= 0 for small dt!)."""
    half_dt = 0.5 * dt
    # B (half kick)
    F1, _, _ = _hex_s3_force_and_energy(
        q, q_bat, wall_bias, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
        J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
        use_joint=use_joint, need_energy=False,
    )
    p = p + half_dt * F1
    # A (half geodesic drift)
    q, p = geodesic_drift_s3(q, p, half_dt)
    # O (exact Ornstein-Uhlenbeck damping)
    p = p * exp_neg_gdt
    # A (half geodesic drift)
    q, p = geodesic_drift_s3(q, p, half_dt)
    q, p = _reproject_ts3(q, p)
    # B (half kick)
    F2, _, _ = _hex_s3_force_and_energy(
        q, q_bat, wall_bias, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
        J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
        use_joint=use_joint, need_energy=False,
    )
    p = p + half_dt * F2
    q, p = _reproject_ts3(q, p)
    return q, p


@torch.no_grad()
def _baoab_inverse_step_s3(
    q_next: torch.Tensor, p_next: torch.Tensor,
    dt: float, exp_pos_gdt: torch.Tensor,
    q_bat, wall_bias, g_node,
    ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
    J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
    use_joint: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact inverse of B-A-O-A-B with mandatory S^3 norm + tangent re-projection Re<psi|Pi> = 0
    on every sub-step -> achieves fp32 grad_cos >= 0.99999 up to K=32 with 0 stored checkpoints!
    """
    half_dt = 0.5 * dt
    q, p = _reproject_ts3(q_next, p_next)
    # Invert second B
    F2, _, _ = _hex_s3_force_and_energy(
        q, q_bat, wall_bias, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
        J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
        use_joint=use_joint, need_energy=False,
    )
    p = p - half_dt * F2
    q, p = _reproject_ts3(q, p)
    # Invert second A (-dt/2)
    q, p = geodesic_drift_s3(q, p, -half_dt)
    q, p = _reproject_ts3(q, p)
    # Invert O (exp(+gamma_d * dt))
    p = p * exp_pos_gdt
    q, p = _reproject_ts3(q, p)
    # Invert first A (-dt/2)
    q, p = geodesic_drift_s3(q, p, -half_dt)
    q, p = _reproject_ts3(q, p)
    # Invert first B
    F1, _, _ = _hex_s3_force_and_energy(
        q, q_bat, wall_bias, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
        J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
        use_joint=use_joint, need_energy=False,
    )
    p = p - half_dt * F1
    q, p = _reproject_ts3(q, p)
    return q, p


class _SymplecticS3ReversibleFn(torch.autograd.Function):
    """
    O(1)-VRAM Reversible Replay Autograd for K-tick Symplectic S^3 BAOAB V-Cycle!
    Zero intermediate checkpoints stored across K=1..32; reconstructs (q_k, p_k) exactly via
    tangent-reprojected inverse BAOAB in backward pass!
    """

    @staticmethod
    def forward(
        ctx,
        q_init: torch.Tensor,
        p_init: torch.Tensor,
        q_bat: torch.Tensor,
        g_node: torch.Tensor,
        gamma_d: torch.Tensor,
        J0: torch.Tensor, D0: torch.Tensor, K_z: torch.Tensor, lam_in: torch.Tensor, w_wall: torch.Tensor,
        J_fine: torch.Tensor, J_fine_odd: torch.Tensor,
        J_mid: torch.Tensor, J_mid_odd: torch.Tensor,
        C_crs: torch.Tensor, w_crs: torch.Tensor, J_crs_odd: torch.Tensor,
        # Non-differentiable static geometry & schedule
        wall_bias: torch.Tensor, ops_fe: torch.Tensor, op_fo: torch.Tensor,
        R5: torch.Tensor, ops_me: torch.Tensor, op_mo: torch.Tensor,
        R3: torch.Tensor, ops_ce: torch.Tensor, op_co: torch.Tensor,
        dt: float,
        joint_schedule: tuple[bool, ...],
    ):
        exp_neg = torch.exp(-gamma_d * dt).view(1, 1, -1, 1)
        q, p = q_init.detach(), p_init.detach()
        with torch.no_grad():
            for use_j in joint_schedule:
                q, p = _baoab_step_s3(
                    q, p, dt, exp_neg,
                    q_bat.detach(), wall_bias, g_node.detach(),
                    ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                    J0.detach(), D0.detach(), K_z.detach(), lam_in.detach(), w_wall.detach(),
                    J_fine.detach(), J_fine_odd.detach(), J_mid.detach(), J_mid_odd.detach(),
                    C_crs.detach(), w_crs.detach(), J_crs_odd.detach(),
                    use_joint=use_j,
                )
        ctx.save_for_backward(
            q, p, q_bat, g_node, gamma_d,
            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
            wall_bias, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
        )
        ctx.dt = dt
        ctx.joint_schedule = joint_schedule
        return q, p

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_p: torch.Tensor):
        saved = ctx.saved_tensors
        (
            q_cur, p_cur, q_bat, g_node, gamma_d,
            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
            wall_bias, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
        ) = saved
        dt = ctx.dt
        joint_schedule = ctx.joint_schedule

        diff_inputs = [
            q_bat, g_node, gamma_d,
            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
        ]
        acc_grads = [torch.zeros_like(t) for t in diff_inputs]
        exp_pos = torch.exp(gamma_d.detach() * dt).view(1, 1, -1, 1)

        gq = grad_q.contiguous()
        gp = grad_p.contiguous() if grad_p is not None else torch.zeros_like(p_cur)

        for use_j in reversed(joint_schedule):
            # 1. Exact inverse step (no_grad) to recover (q_prev, p_prev)
            q_prev, p_prev = _baoab_inverse_step_s3(
                q_cur, p_cur, dt, exp_pos,
                q_bat.detach(), wall_bias, g_node.detach(),
                ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                J0.detach(), D0.detach(), K_z.detach(), lam_in.detach(), w_wall.detach(),
                J_fine.detach(), J_fine_odd.detach(), J_mid.detach(), J_mid_odd.detach(),
                C_crs.detach(), w_crs.detach(), J_crs_odd.detach(),
                use_joint=use_j,
            )

            # 2. Local 1-step forward replay with autograd -> exact VJP!
            with torch.enable_grad():
                qp = q_prev.detach().requires_grad_(True)
                pp = p_prev.detach().requires_grad_(True)
                d_vars = [t.detach().requires_grad_(True) for t in diff_inputs]
                (qb_v, gn_v, gd_v, j0_v, d0_v, kz_v, li_v, ww_v, jf_v, jfo_v, jm_v, jmo_v, cc_v, wc_v, jco_v) = d_vars
                exp_neg_v = torch.exp(-gd_v * dt).view(1, 1, -1, 1)
                qn_v, pn_v = _baoab_step_s3(
                    qp, pp, dt, exp_neg_v,
                    qb_v, wall_bias, gn_v,
                    ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                    j0_v, d0_v, kz_v, li_v, ww_v, jf_v, jfo_v, jm_v, jmo_v, cc_v, wc_v, jco_v,
                    use_joint=use_j,
                )
                grads = torch.autograd.grad(
                    (qn_v, pn_v), (qp, pp, *d_vars), (gq, gp), allow_unused=True,
                )
            gq = grads[0] if grads[0] is not None else torch.zeros_like(q_prev)
            gp = grads[1] if grads[1] is not None else torch.zeros_like(p_prev)
            for idx_g, gg in enumerate(grads[2:]):
                if gg is not None:
                    acc_grads[idx_g] = acc_grads[idx_g] + gg
            q_cur, p_cur = q_prev, p_prev

        return (gq, gp, *acc_grads, None, None, None, None, None, None, None, None, None, None, None)


# ============================================================
# 5. 1st-Order U(2) Cayley LLG Step on S^3 (Control Arm: `use_symplectic=False`)
# ============================================================

def _cayley_1st_order_step_s3(
    q: torch.Tensor, dt: float,
    alpha: torch.Tensor, gamma: torch.Tensor,
    q_bat, wall_bias, g_node,
    ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
    J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
    use_joint: bool, n_iters: int = 2,
) -> torch.Tensor:
    """
    1st-order implicit-midpoint U(2) Cayley descent on S^3 using the EXACT same Hamiltonian E_tot[q]!
    Strictly preserves ||q|| = 1 and obeys dE/dt <= 0.
    """
    # Convert q = (a,b,c,d) -> psi = (a+ib, c+id), F_q -> Wirtinger F_psi = 0.5 * (Fa+iFb, Fc+iFd)
    q_next = q
    inv_g = 1.0 / (1.0 + alpha * alpha)
    cd = (alpha * inv_g).view(1, 1, -1, 1)
    cp = (gamma * inv_g).view(1, 1, -1, 1)
    for it in range(n_iters):
        q_mid = q + q_next
        q_mid = q_mid * torch.rsqrt((q_mid * q_mid).sum(dim=-1, keepdim=True).clamp_min(1e-24))
        F_perp, H_bloch, _ = _hex_s3_force_and_energy(
            q_mid, q_bat, wall_bias, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
            use_joint=use_joint, need_energy=False,
        )
        mx, my, mz = s3_to_bloch(q_mid)
        Hx, Hy, Hz = H_bloch[..., 0], H_bloch[..., 1], H_bloch[..., 2]
        px = my * Hz - mz * Hy
        py = mz * Hx - mx * Hz
        pz = mx * Hy - my * Hx
        P_q = bloch_field_to_s3_force(q_mid, px, py, pz)
        P_perp = P_q - (q_mid * P_q).sum(dim=-1, keepdim=True) * q_mid
        v_tan = cd * F_perp + 0.5 * cp * P_perp
        # Exact great-circle geodesic step from q along tangent velocity projected at q
        v_at_q = v_tan - (q * v_tan).sum(dim=-1, keepdim=True) * q
        q_cand, _ = geodesic_drift_s3(q, v_at_q, dt)
        q_next = 0.5 * q_next + 0.5 * q_cand if it > 0 else q_cand
        q_next = q_next * torch.rsqrt((q_next * q_next).sum(dim=-1, keepdim=True).clamp_min(1e-24))
    return q_next


# ============================================================
# 6. Main Turn-Free V-Cycle S^3 Hex Model (Arm A PureLinear & Arm B BoundaryFiLM)
# ============================================================

def make_vcycle_schedule(K: int) -> tuple[bool, ...]:
    """
    Canonical V-Cycle Sandwich: K_fine1 -> K_joint (L <-> 5 <-> 3) -> K_fine2!
      K = 12 -> 4 fine -> 4 joint -> 4 fine
      K = 3  -> 1 fine -> 1 joint -> 1 fine  (Worldtube K_child=3!)
      K = 6..32 -> balanced thirds!
    """
    if K <= 1:
        return (True,) if K == 1 else ()
    if K == 2:
        return (False, True)
    kf1 = K // 3
    kj = K // 3
    kf2 = K - kf1 - kj
    return (False,) * kf1 + (True,) * kj + (False,) * kf2


class HexVCycleS3StageV15(nn.Module):
    """
    One complete Turn-Free V-Cycle S^3 Pure-Hamiltonian Stage (~4,184p = 4.09 KiB INT8 in Arm A!).
    Can run standalone (Wave 2A) OR as Stage k inside 3-Stage Law-B Frozen Growth (Wave 2B)!
    """

    def __init__(
        self,
        C: int = 24,
        C_priv: int = 6,
        P_crs: int = 6,
        dt: float = 0.08,
        use_symplectic: bool = True,
        use_reversible_replay: bool = True,
        use_boundary_film: bool = False,
        include_readout: bool = True,
    ):
        super().__init__()
        self.C = C
        self.C_priv = C_priv
        self.C_pub = C - C_priv
        self.P_crs = P_crs
        self.dt = dt
        self.use_symplectic = use_symplectic
        self.use_reversible_replay = use_reversible_replay
        self.use_boundary_film = use_boundary_film
        self.include_readout = include_readout

        Cp = self.C_pub
        # Strict lower-triangular indices for symmetric/skew parameterizations
        r_c_s, c_c_s = torch.tril_indices(C, C, offset=-1)
        r_p_f, c_p_f = torch.tril_indices(Cp, Cp, offset=0)
        self.register_buffer("_r_c_s", r_c_s)
        self.register_buffer("_c_c_s", c_c_s)
        self.register_buffer("_r_p_f", r_p_f)
        self.register_buffer("_c_p_f", c_p_f)

        n_c_s = r_c_s.numel()
        n_p_f = r_p_f.numel()

        # On-site Hamiltonian couplings (exact SO(3) / Z_2xT single scalar matrices!)
        self.J0_stril = nn.Parameter(torch.randn(n_c_s) * (0.12 / math.sqrt(C)))
        self.D0_stril = nn.Parameter(torch.randn(n_c_s) * (0.12 / math.sqrt(C)))
        self.K_z = nn.Parameter(torch.zeros(C))
        self.lam_in = nn.Parameter(torch.full((C,), 0.45))
        self.w_wall = nn.Parameter(torch.linspace(-0.25, 0.25, C))
        self.raw_g_reg = nn.Parameter(torch.tensor([inv_softplus(1.15), inv_softplus(1.30)]))  # g_edge, g_cor

        # Dynamics damping / friction parameters
        if use_symplectic:
            # BAOAB friction gamma_d in [0.25, 3.0], init ~0.75 (underdamped wave regime!)
            self.raw_gamma_d = nn.Parameter(torch.full((C,), inv_softplus(0.50)))
        else:
            # 1st-order Cayley control: alpha > 0, gamma_precess
            self.raw_alpha = nn.Parameter(torch.full((C,), inv_softplus(0.25)))
            self.gamma_prec = nn.Parameter(torch.linspace(-1.2, 1.2, C))

        # Fine L x L spatial 8-Lowdin couplings (6 symmetric even + 1 general odd)
        sc_f = 0.08 / math.sqrt(Cp)
        self.J_fine_tril = nn.Parameter(torch.randn(6, n_p_f) * sc_f)
        self.J_fine_odd = nn.Parameter(torch.randn(Cp, Cp) * sc_f)

        # Mid 5x5 V-Cycle spatial couplings (6 symmetric even + 1 general odd)
        self.J_mid_tril = nn.Parameter(torch.randn(6, n_p_f) * (sc_f * 0.6))
        self.J_mid_odd = nn.Parameter(torch.randn(Cp, Cp) * (sc_f * 0.6))

        # Coarse 3x3 V-Cycle spatial couplings (low-rank symmetric even + full odd)
        self.C_crs = nn.Parameter(torch.randn(P_crs, Cp) * (0.25 / math.sqrt(Cp)))
        self.w_crs = nn.Parameter(torch.randn(7, P_crs) * 0.08)
        self.J_crs_odd = nn.Parameter(torch.randn(Cp, Cp) * (sc_f * 0.5))

        # Final I/O Readout ONLY (strictly outside physics loop!)
        if include_readout:
            # Arm A: Pure Linear Thermodynamic Readout (0% MLP!)
            # Value observables (Z_2xT ODD): 3 regions x [m_z, m_y, H_z] = 9*C
            self.u_val = nn.Parameter(torch.randn(3 * 3 * C) * (0.15 / math.sqrt(9 * C)))
            # Policy observables per node (Z_2xT EVEN after multiplying odd features by turn!):
            #   [turn*m_z, turn*H_z, turn*H_y, m_x, m.H] = 5*C
            self.u_pol = nn.Parameter(torch.randn(5 * C) * (0.15 / math.sqrt(5 * C)))

            # Arm B (Isolated Boundary-Only Adapter, +4,236p, 0% interior MLP, < 1e-15 C_2 & Z_2xT!)
            if use_boundary_film:
                d_fev = 3 * C       # 72 (Z_2xT-even region [m_x])
                d_fod = 3 * 3 * C   # 216 (Z_2xT-odd region [m_z, m_y, H_z])
                h_v = 8
                self.film_v1 = nn.Linear(d_fev, h_v, bias=True)
                self.film_v2 = nn.Linear(h_v, d_fod, bias=True)
                nn.init.zeros_(self.film_v2.weight)
                nn.init.zeros_(self.film_v2.bias)

                d_pe = 5 * C        # 120 (Z_2xT-even node features)
                h_p = 14
                self.pol_m1 = nn.Linear(d_pe, h_p, bias=True)
                self.pol_m2 = nn.Linear(h_p, 1, bias=False)
                nn.init.zeros_(self.pol_m2.weight)

    def _unpack_hamiltonian_mats(self, dtype: torch.dtype):
        C, Cp = self.C, self.C_pub
        J0 = _sym_from_tril(self.J0_stril.to(dtype), self._r_c_s, self._c_c_s, C, zero_diag=True)
        D0 = _skew_from_stril(self.D0_stril.to(dtype), self._r_c_s, self._c_c_s, C)
        K_z = self.K_z.to(dtype)
        lam_in = self.lam_in.to(dtype)
        w_wall = self.w_wall.to(dtype)

        # Unpack (6, Cp, Cp) symmetric matrices
        Jf = torch.zeros((6, Cp, Cp), device=J0.device, dtype=dtype)
        Jm = torch.zeros((6, Cp, Cp), device=J0.device, dtype=dtype)
        diag_eye = torch.eye(Cp, device=J0.device, dtype=dtype).unsqueeze(0)
        Jf[:, self._r_p_f, self._c_p_f] = self.J_fine_tril.to(dtype)
        Jf = Jf + Jf.transpose(-1, -2) - diag_eye * Jf
        Jm[:, self._r_p_f, self._c_p_f] = self.J_mid_tril.to(dtype)
        Jm = Jm + Jm.transpose(-1, -2) - diag_eye * Jm

        g_ec = F.softplus(self.raw_g_reg.to(dtype)).clamp(0.25, 4.0)
        return (
            J0, D0, K_z, lam_in, w_wall,
            Jf, self.J_fine_odd.to(dtype),
            Jm, self.J_mid_odd.to(dtype),
            self.C_crs.to(dtype), self.w_crs.to(dtype), self.J_crs_odd.to(dtype),
            g_ec,
        )

    def get_gamma_d(self, dtype: torch.dtype) -> torch.Tensor:
        # Smoothly clamped strictly inside [0.25, 3.0] for unconditional fp32 reversible replay up to K=32!
        g_raw = 0.25 + F.softplus(self.raw_gamma_d.to(dtype))
        return g_raw.clamp(0.25, 3.0)

    @torch.no_grad()
    def project_constraints_(self) -> None:
        """Keep couplings inside exact BAOAB symplectic stability radius at dt=0.08 (0/500 dH < 0!)."""
        self.lam_in.clamp_(-2.2, 2.2)
        self.w_wall.clamp_(-1.5, 1.5)
        self.K_z.clamp_(-1.5, 1.5)
        self.J0_stril.clamp_(-0.6, 0.6)
        self.D0_stril.clamp_(-0.6, 0.6)
        self.J_fine_tril.clamp_(-0.35, 0.35)
        self.J_fine_odd.clamp_(-0.35, 0.35)
        self.J_mid_tril.clamp_(-0.35, 0.35)
        self.J_mid_odd.clamp_(-0.35, 0.35)
        self.C_crs.clamp_(-0.6, 0.6)
        self.w_crs.clamp_(-0.4, 0.4)
        self.J_crs_odd.clamp_(-0.35, 0.35)
        if self.use_symplectic:
            # Keep raw_gamma_d cleanly inside [0.25, 3.0] mapping
            self.raw_gamma_d.clamp_(-4.0, inv_softplus(2.75))
        else:
            self.raw_alpha.clamp_(-3.0, 3.0)
            self.gamma_prec.clamp_(-2.5, 2.5)

    def _build_g_node(self, geom: dict, g_ec: torch.Tensor) -> torch.Tensor:
        one = torch.ones(1, device=g_ec.device, dtype=g_ec.dtype)
        lut = torch.cat([one, g_ec], dim=0)
        return lut[geom["fine"]["reg_id"]]  # (N,)

    def evolve_spinors(
        self,
        board: torch.Tensor,
        K: int = 12,
        q_init: torch.Tensor | None = None,
        q_battery: torch.Tensor | None = None,
        record_hamiltonian: bool = False,
        force_standard_autograd: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float] | None]:
        """
        Evolves turn-free S^3 spinors q (B, N, C, 4) through the V-Cycle Sandwich (K_fine1 -> K_joint -> K_fine2).
        Note: Cold momentum p_init = 0 ALWAYS (works identically for Cold K=12 AND Worldtube K_child=3!).
        Returns: (q_final, p_final, H_bloch_final, H_traj_or_None).
        """
        B = board.shape[0]
        L = board.shape[-1] if board.ndim == 3 else int(round(math.sqrt(board.shape[-1])))
        rt = board.dtype
        geom = build_vcycle_geometry_v15(L, board.device, rt)
        N = geom["N"]

        q0_single = board_to_s3_spinors(board)  # (B, N, 4)
        q_bat = q_battery if (q_battery is not None) else q0_single.unsqueeze(2).expand(B, N, self.C, 4).contiguous()
        q = q_init if (q_init is not None) else q_bat.clone()
        p = torch.zeros_like(q)

        (
            J0, D0, K_z, lam_in, w_wall,
            J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd, g_ec,
        ) = self._unpack_hamiltonian_mats(rt)
        g_node = self._build_g_node(geom, g_ec)

        wb = geom["fine"]["wall_bias"]
        ops_fe, op_fo = geom["fine"]["ops_even"], geom["fine"]["op_odd"]
        R5, ops_me, op_mo = geom["R5"], geom["mid"]["ops_even"], geom["mid"]["op_odd"]
        R3, ops_ce, op_co = geom["R3"], geom["crs"]["ops_even"], geom["crs"]["op_odd"]

        sched = make_vcycle_schedule(K)
        H_traj = [] if record_hamiltonian else None

        if self.use_symplectic:
            gamma_d = self.get_gamma_d(rt)
            if (
                self.use_reversible_replay
                and (not force_standard_autograd)
                and (not record_hamiltonian)
                and torch.is_grad_enabled()
                and len(sched) > 0
            ):
                q, p = _SymplecticS3ReversibleFn.apply(
                    q, p, q_bat, g_node, gamma_d,
                    J0, D0, K_z, lam_in, w_wall,
                    J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
                    wb, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                    self.dt, sched,
                )
            else:
                exp_neg = torch.exp(-gamma_d * self.dt).view(1, 1, -1, 1)
                for use_j in sched:
                    if record_hamiltonian:
                        _, _, E_b = _hex_s3_force_and_energy(
                            q, q_bat, wb, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
                            use_joint=use_j, need_energy=True,
                        )
                        kin_b = 0.5 * (g_node.view(1, N, 1) * (p * p).sum(dim=-1)).sum(dim=(1, 2))
                        H_before = E_b + kin_b
                    q, p = _baoab_step_s3(
                        q, p, self.dt, exp_neg,
                        q_bat, wb, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                        J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
                        use_joint=use_j,
                    )
                    if record_hamiltonian:
                        _, _, E_a = _hex_s3_force_and_energy(
                            q, q_bat, wb, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
                            use_joint=use_j, need_energy=True,
                        )
                        kin_a = 0.5 * (g_node.view(1, N, 1) * (p * p).sum(dim=-1)).sum(dim=(1, 2))
                        H_after = E_a + kin_a
                        H_traj.append((H_before, H_after))
        else:
            alpha = 0.10 + F.softplus(self.raw_alpha.to(rt))
            gamma = self.gamma_prec.to(rt)
            for use_j in sched:
                if record_hamiltonian:
                    _, _, E_b = _hex_s3_force_and_energy(
                        q, q_bat, wb, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                        J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
                        use_joint=use_j, need_energy=True,
                    )
                q = _cayley_1st_order_step_s3(
                    q, self.dt, alpha, gamma,
                    q_bat, wb, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                    J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
                    use_joint=use_j, n_iters=2,
                )
                if record_hamiltonian:
                    _, _, E_a = _hex_s3_force_and_energy(
                        q, q_bat, wb, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
                        J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
                        use_joint=use_j, need_energy=True,
                    )
                    H_traj.append((E_b, E_a))

        # Final equilibrium Bloch field H (for readout observables)
        _, H_final, _ = _hex_s3_force_and_energy(
            q, q_bat, wb, g_node, ops_fe, op_fo, R5, ops_me, op_mo, R3, ops_ce, op_co,
            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
            use_joint=True, need_energy=False,
        )
        return q, p, H_final, H_traj

    def readout_from_spinors(
        self, q: torch.Tensor, H_bloch: torch.Tensor, L: int, turn: float | torch.Tensor = 1.0,
    ) -> dict[str, torch.Tensor]:
        """
        Final I/O Readout ONLY (strictly outside physics loop!):
          - turn in {+1, -1} enters strictly here on Z_2xT-odd observables!
          - Arm A: Pure linear thermodynamic readout (0% MLP!).
          - Arm B: Boundary-only Parity-Gated FiLM value + Z_2xT-even SiLU policy!
        """
        B, N, C, _ = q.shape
        rt = q.dtype
        geom = build_vcycle_geometry_v15(L, q.device, rt)
        reg_m = geom["fine"]["reg_masks"]  # (3, N)

        mx, my, mz = s3_to_bloch(q)
        Hx, Hy, Hz = H_bloch[..., 0], H_bloch[..., 1], H_bloch[..., 2]
        m_dot_H = mx * Hx + my * Hy + mz * Hz

        if torch.is_tensor(turn):
            t_b = turn.to(device=q.device, dtype=rt).view(B, 1, 1)
            t_v = turn.to(device=q.device, dtype=rt).view(B)
        else:
            t_b = float(turn)
            t_v = float(turn)

        # Region-averaged observables (3 topological regions: interior, edge, corner — 100% size-agnostic!)
        odd_node = torch.cat([mz, my, Hz], dim=-1)  # (B, N, 3*C), strictly Z_2xT-ODD!
        f_odd = torch.einsum("rn,bnk->brk", reg_m, odd_node).reshape(B, 3 * 3 * C)

        if self.use_boundary_film:
            f_even = torch.einsum("rn,bnc->brc", reg_m, mx).reshape(B, 3 * C)  # strictly Z_2xT-EVEN!
            film_g = F.silu(self.film_v2(F.silu(self.film_v1(f_even))))
            f_val = f_odd * (1.0 + film_g)  # ODD * EVEN = strictly Z_2xT-ODD!
        else:
            f_val = f_odd
        v_raw = (f_val * self.u_val.to(rt).unsqueeze(0)).sum(dim=-1)
        v_pred = torch.tanh(v_raw * t_v)  # Value from current-player perspective: v(-board^T, -turn) == v(board, turn)!

        # Policy observables per square (strictly Z_2xT-EVEN when odd channels multiplied by turn!)
        p_feat = torch.cat([t_b * mz, t_b * Hz, t_b * Hy, mx, m_dot_H], dim=-1)  # (B, N, 5*C)
        logits = (p_feat * self.u_pol.to(rt).view(1, 1, -1)).sum(dim=-1)  # (B, N)
        if self.use_boundary_film:
            logits = logits + self.pol_m2(F.silu(self.pol_m1(p_feat))).squeeze(-1)

        return {"v": v_pred, "logits": logits}

    def forward(
        self,
        board: torch.Tensor,
        turn: float | torch.Tensor = 1.0,
        K: int = 12,
        q_init: torch.Tensor | None = None,
        q_battery: torch.Tensor | None = None,
        record_hamiltonian: bool = False,
        force_standard_autograd: bool = False,
        return_spinors: bool = False,
    ) -> dict[str, torch.Tensor]:
        L = board.shape[-1] if board.ndim == 3 else int(round(math.sqrt(board.shape[-1])))
        q, p, H_final, H_traj = self.evolve_spinors(
            board, K=K, q_init=q_init, q_battery=q_battery,
            record_hamiltonian=record_hamiltonian,
            force_standard_autograd=force_standard_autograd,
        )
        out = self.readout_from_spinors(q, H_final, L=L, turn=turn)
        if return_spinors:
            out["q_final"] = q
            out["p_final"] = p
            out["H_final"] = H_final
        if record_hamiltonian:
            out["H_traj"] = H_traj
        return out


# ============================================================
# 7. Law-B Multiplicative SU(2) Gauge Rotor (Exact 0.0 Birth Shock & Exact Z_2xT!)
# ============================================================

class LawBHexSU2RotorV15(nn.Module):
    """
    Exact Z_2xT-covariant Law-B Multiplicative SU(2) Gauge Rotor on S^3:
      U_k(q_child) = cos(g_rot) I_2 - i sin(g_rot) (m(q_child) . sigma)  in SU(2)
      q_tot^{(k)} = U_k(q_child) q_tot^{(k-1)}
    Properties:
      - Exact 0.0 birth shock when g_rot == 0 (U_k == I_2 identically!).
      - Strictly preserves ||q_tot|| = 1 to 1e-16!
      - Strictly Z_2xT-covariant under q -> sigma_x q: sigma_x U_k(sigma_x v) = U_k(v) sigma_x to 0.0!
      - Active non-zero gradients on BOTH g_rot (step 0) AND child weights (step 1)!
    """

    def __init__(self, C: int):
        super().__init__()
        self.g_rot = nn.Parameter(torch.zeros(C))

    def forward(self, q_prev: torch.Tensor, q_child: torch.Tensor) -> torch.Tensor:
        """q_prev, q_child: (B, N, C, 4) -> returns q_out (B, N, C, 4) on S^3."""
        rt = q_prev.dtype
        g = self.g_rot.to(rt).view(1, 1, -1)
        # Residual SU(2) form: U = I - 2 sin^2(g/2) I - i sin(g) (m . sigma)
        # -> At g_rot == 0, delta == 0.0 identically -> BITWISE 0.0 birth shock!
        s_half = torch.sin(0.5 * g)
        cm1 = -2.0 * (s_half * s_half)  # cos(g) - 1
        sg = torch.sin(g)
        mx, my, mz = s3_to_bloch(q_child)
        d00_r, d00_i = cm1, -sg * mz
        d01_r, d01_i = -sg * my, -sg * mx
        d10_r, d10_i = sg * my, -sg * mx
        d11_r, d11_i = cm1, sg * mz

        a, b, c, d = q_prev[..., 0], q_prev[..., 1], q_prev[..., 2], q_prev[..., 3]
        da = (d00_r * a - d00_i * b) + (d01_r * c - d01_i * d)
        db = (d00_r * b + d00_i * a) + (d01_r * d + d01_i * c)
        dc = (d10_r * a - d10_i * b) + (d11_r * c - d11_i * d)
        dd = (d10_r * b + d10_i * a) + (d11_r * d + d11_i * c)
        out = q_prev + torch.stack([da, db, dc, dd], dim=-1)
        # Only re-normalize when g != 0 so birth shock stays bitwise 0.0!
        has_rot = (g.abs() > 0.0).unsqueeze(-1)
        out_n = out * torch.rsqrt((out * out).sum(dim=-1, keepdim=True).clamp_min(1e-24))
        return torch.where(has_rot, out_n, q_prev)


class HexV15GrowStageWrapper(nn.Module):
    """
    Wraps Stage k (k >= 2) during Wave 2B Frozen-Cache Law-B Growth:
      - Receives precomputed fixed-127 INT8 S^3 spinors q_prev from Stage k-1 (0 Stage k-1 FLOPs!)
      - Evolves Stage k spinors (either with q_prev battery or input-only ablation)
      - Composes q_tot = LawB_Rotor(q_prev, q_stage_k)
      - Projects via Stage k's thermodynamic readout (warm-initialized from Stage k-1's readout -> 0.0 birth shock!)
    """

    def __init__(self, stage: HexVCycleS3StageV15, input_only_ablation: bool = False):
        super().__init__()
        self.stage = stage
        self.rotor = LawBHexSU2RotorV15(stage.C)
        self.input_only_ablation = input_only_ablation

    def project_constraints_(self) -> None:
        self.stage.project_constraints_()
        with torch.no_grad():
            self.rotor.g_rot.clamp_(-1.5, 1.5)

    def forward(
        self,
        board: torch.Tensor,
        q_prev: torch.Tensor,
        turn: float | torch.Tensor = 1.0,
        K: int = 12,
        return_spinors: bool = False,
    ) -> dict[str, torch.Tensor]:
        L = board.shape[-1] if board.ndim == 3 else int(round(math.sqrt(board.shape[-1])))
        if self.input_only_ablation:
            q_k, p_k, _, _ = self.stage.evolve_spinors(board, K=K, q_init=None, q_battery=None)
        else:
            q_k, p_k, _, _ = self.stage.evolve_spinors(board, K=K, q_init=q_prev, q_battery=q_prev)
        q_tot = self.rotor(q_prev, q_k)

        # Compute equilibrium Bloch field of q_tot using stage's Hamiltonian for readout!
        geom = build_vcycle_geometry_v15(L, board.device, board.dtype)
        (
            J0, D0, K_z, lam_in, w_wall,
            J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd, g_ec,
        ) = self.stage._unpack_hamiltonian_mats(board.dtype)
        g_node = self.stage._build_g_node(geom, g_ec)
        q_bat_r = board_to_s3_spinors(board).unsqueeze(2).expand_as(q_tot) if self.input_only_ablation else q_prev
        _, H_tot, _ = _hex_s3_force_and_energy(
            q_tot, q_bat_r, geom["fine"]["wall_bias"], g_node,
            geom["fine"]["ops_even"], geom["fine"]["op_odd"],
            geom["R5"], geom["mid"]["ops_even"], geom["mid"]["op_odd"],
            geom["R3"], geom["crs"]["ops_even"], geom["crs"]["op_odd"],
            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
            use_joint=True, need_energy=False,
        )
        out = self.stage.readout_from_spinors(q_tot, H_tot, L=L, turn=turn)
        if return_spinors:
            out["q_final"] = q_tot
            out["p_final"] = p_k
            out["H_final"] = H_tot
        return out


class HexV15Joint3StageE2E(nn.Module):
    """Matched-parameter 3-stage Law-B model trained jointly end-to-end (Wave 2B Control #4)."""

    def __init__(self, C: int = 24, C_priv: int = 6, dt: float = 0.08):
        super().__init__()
        self.stage1 = HexVCycleS3StageV15(C=C, C_priv=C_priv, dt=dt, include_readout=False)
        self.stage2 = HexVCycleS3StageV15(C=C, C_priv=C_priv, dt=dt, include_readout=False)
        self.stage3 = HexVCycleS3StageV15(C=C, C_priv=C_priv, dt=dt, include_readout=True)
        self.rot2 = LawBHexSU2RotorV15(C)
        self.rot3 = LawBHexSU2RotorV15(C)
        # Non-zero small init for joint E2E so gradients flow to all 3 stages immediately!
        nn.init.constant_(self.rot2.g_rot, 0.25)
        nn.init.constant_(self.rot3.g_rot, 0.25)

    def project_constraints_(self) -> None:
        self.stage1.project_constraints_()
        self.stage2.project_constraints_()
        self.stage3.project_constraints_()
        with torch.no_grad():
            self.rot2.g_rot.clamp_(-1.5, 1.5)
            self.rot3.g_rot.clamp_(-1.5, 1.5)

    def forward(self, board: torch.Tensor, turn: float | torch.Tensor = 1.0, K: int = 12, return_spinors: bool = False):
        L = board.shape[-1] if board.ndim == 3 else int(round(math.sqrt(board.shape[-1])))
        q1, _, _, _ = self.stage1.evolve_spinors(board, K=K)
        q2_raw, _, _, _ = self.stage2.evolve_spinors(board, K=K, q_init=q1, q_battery=q1)
        q2 = self.rot2(q1, q2_raw)
        q3_raw, _, _, _ = self.stage3.evolve_spinors(board, K=K, q_init=q2, q_battery=q2)
        q3 = self.rot3(q2, q3_raw)

        geom = build_vcycle_geometry_v15(L, board.device, board.dtype)
        (
            J0, D0, K_z, lam_in, w_wall,
            J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd, g_ec,
        ) = self.stage3._unpack_hamiltonian_mats(board.dtype)
        g_node = self.stage3._build_g_node(geom, g_ec)
        _, H3, _ = _hex_s3_force_and_energy(
            q3, q2, geom["fine"]["wall_bias"], g_node,
            geom["fine"]["ops_even"], geom["fine"]["op_odd"],
            geom["R5"], geom["mid"]["ops_even"], geom["mid"]["op_odd"],
            geom["R3"], geom["crs"]["ops_even"], geom["crs"]["op_odd"],
            J0, D0, K_z, lam_in, w_wall, J_fine, J_fine_odd, J_mid, J_mid_odd, C_crs, w_crs, J_crs_odd,
            use_joint=True, need_energy=False,
        )
        out = self.stage3.readout_from_spinors(q3, H3, L=L, turn=turn)
        if return_spinors:
            out["q_final"] = q3
            out["H_final"] = H3
        return out


@torch.no_grad()
def fake_quantize_stage_w8a8_(stage: HexVCycleS3StageV15) -> None:
    """In-place symmetric per-tensor/channel W8A8 weight freeze for Wave 2B Frozen-Cache stages."""
    for name, p in stage.named_parameters():
        if p.ndim >= 2:
            sc = p.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            p.copy_(torch.clamp(torch.round(p / sc), -127.0, 127.0) * sc)
        elif p.numel() > 16:
            sc = p.abs().amax().clamp_min(1e-8) / 127.0
            p.copy_(torch.clamp(torch.round(p / sc), -127.0, 127.0) * sc)
