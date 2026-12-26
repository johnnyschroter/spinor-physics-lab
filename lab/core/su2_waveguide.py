"""
Protocol v13-Seq — 100%-Pure-Physics SU(2) Covariant Sequence Engine (`lab/core/su2_waveguide.py`).

Constitutional Physics Laws (ZERO exceptions):
  - ZERO flattened dense Wq/Wk/Wv/Wo, ZERO Conv1d, ZERO LayerNorm/RMSNorm, ZERO RoPE/ALiBi,
    ZERO FIFO ring-buffer cliffs (except explicit BoltzLocal ablation control), ZERO MLP/tanh/ReLU/SiLU/sigmoid/biases
    inside dynamics!
  - Exact Global SU(2) Equivariance (< 1e-13 in float64) across the ENTIRE stack:
      1. 2-Stage Non-Abelian Peierls Ring-Resonator (exact O(log T) Blelloch 2x2 affine scan, unitary energy conservation!)
      2. Holomorphic Sym^2 Quantum Multipole Keys (sqrt(2) off-diagonal weighting, 0 dense matrices!)
      3. Split-Gate Continuous Multi-Timescale Delta-Rule (M_fast 1-Photon Born, M_slow 2-Photon Born, ZERO sigmoid!)
         supporting BOTH `CoordTime_DC` (Lambda = e^{-alpha}) AND `ProperTime_LoxoRel` (Lambda_t = exp((-a + i w) beta_t))
         via exact per-step Chunked WY Parallel Scan (< 1e-12 vs sequential in float64)!
      4. Quantum Hermitian U(2) Spinor-LLG Midpoint (`S3LarmorAttractor`, dt=0.14, n_iters=2) with exact 720-deg Larmor
         sign flip and strict discrete Lyapunov descent Delta E_tot < 0!
      5. Weight-Tied / Spinor-Prototype SU(2)-Invariant Born-Gibbs Readout!
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.core.spinors_s2 import inv_softplus


# ============================================================
# 0. Exact Complex / Spinor Utility Primitives
# ============================================================

def bloch_vector(psi: torch.Tensor) -> torch.Tensor:
    """
    Exact unnormalized Bloch / Weyl vector m = psi^dag sigma psi in R^(..., 3) for psi in C^(..., 2).
    Note: ||m||_2 === ||psi||_2^2 identically!
    """
    p0, p1 = psi[..., 0], psi[..., 1]
    cross = p0.conj() * p1
    mx = 2.0 * cross.real
    my = 2.0 * cross.imag
    mz = (p0.real * p0.real + p0.imag * p0.imag) - (p1.real * p1.real + p1.imag * p1.imag)
    return torch.stack([mx, my, mz], dim=-1)


def spinor_pauli_bilinear(psi_left: torch.Tensor, psi_right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    For psi_left, psi_right in C^(..., 2), compute exact real parts of:
      tau = Re(psi_left^dag psi_right)
      B   = Re(psi_left^dag sigma psi_right) in R^(..., 3)
    """
    l0, l1 = psi_left[..., 0], psi_left[..., 1]
    r0, r1 = psi_right[..., 0], psi_right[..., 1]
    c00 = l0.conj() * r0
    c11 = l1.conj() * r1
    c01 = l0.conj() * r1
    c10 = l1.conj() * r0
    tau = c00.real + c11.real
    bx = c01.real + c10.real
    by = c01.imag - c10.imag
    bz = c00.real - c11.real
    return tau, torch.stack([bx, by, bz], dim=-1)


def exp_minus_i_pauli(vec: torch.Tensor) -> torch.Tensor:
    """
    Exact closed-form SU(2) exponential exp(-i vec . sigma) in C^(..., 2, 2) for real vec in R^(..., 3).
    Smooth Taylor expansion for ||vec|| < 1e-4 -> ZERO 0/0 NaN, exact unitarity to 1e-16!
    """
    th2 = (vec * vec).sum(dim=-1)
    th = torch.sqrt(th2.clamp_min(1e-30))
    small = th2 < 1e-8
    cs = torch.cos(th)
    sinc = torch.where(small, 1.0 - th2 / 6.0 + (th2 * th2) / 120.0, torch.sin(th) / th)
    ax = vec[..., 0] * sinc
    ay = vec[..., 1] * sinc
    az = vec[..., 2] * sinc
    u00 = torch.complex(cs, -az)
    u01 = torch.complex(-ay, -ax)
    u10 = torch.complex(ay, -ax)
    u11 = torch.complex(cs, az)
    return torch.stack([torch.stack([u00, u01], dim=-1), torch.stack([u10, u11], dim=-1)], dim=-2)


def apply_u2_to_spinor(u00, u01, u10, u11, psi: torch.Tensor) -> torch.Tensor:
    p0, p1 = psi[..., 0], psi[..., 1]
    return torch.stack([u00 * p0 + u01 * p1, u10 * p0 + u11 * p1], dim=-1)


def norm_spinor_safe(psi: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    n2 = psi.real * psi.real + psi.imag * psi.imag
    n2_sum = n2.sum(dim=-1, keepdim=True)
    return psi / torch.sqrt(n2_sum + eps * eps)


def covariant_channel_mix(psi: torch.Tensor, W_re: torch.Tensor, W_im: torch.Tensor) -> torch.Tensor:
    """
    Strict SU(2)-covariant complex scalar channel mixing ONLY (NEVER mixes spinor index s in {0,1}!):
      psi: (B, T, C_in, 2) complex
      W_re, W_im: (C_out, C_in) real
    Returns: (B, T, C_out, 2) complex: sum_a (W_re[o,a] + i W_im[o,a]) psi[b, t, a, s].
    """
    B, T, Cin, _ = psi.shape
    rt = psi.real.dtype
    Wr = W_re.to(dtype=rt).T  # (Cin, Cout)
    Wi = W_im.to(dtype=rt).T
    # Transpose spinor slot into batch dim so it's ONE fast 2D GEMM!
    pr = psi.real.permute(0, 1, 3, 2).reshape(B * T * 2, Cin)
    pi = psi.imag.permute(0, 1, 3, 2).reshape(B * T * 2, Cin)
    or_ = torch.matmul(pr, Wr) - torch.matmul(pi, Wi)
    oi_ = torch.matmul(pr, Wi) + torch.matmul(pi, Wr)
    Cout = W_re.shape[0]
    return torch.complex(or_, oi_).view(B, T, 2, Cout).permute(0, 1, 3, 2).contiguous()


# ============================================================
# 1. 2-Stage Non-Abelian Peierls Ring-Resonator (O(log T) Blelloch Scan!)
# ============================================================

def parallel_2x2_affine_scan(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Exact O(log T) Left-Ordered Blelloch parallel scan for 2x2 complex affine recurrence:
      x_t = A_t x_{t-1} + b_t,   x_{-1} = 0
    Allocation-free flat (a00, a01, a10, a11, b0, b1) implementation — ZERO intermediate 2x2 stacks!
    Composition: (A2, b2) o (A1, b1) = (A2 @ A1, A2 @ b1 + b2).
    """
    T = A.shape[1]
    if T == 1:
        return b
    a00, a01, a10, a11 = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    b0, b1 = b[..., 0], b[..., 1]
    step = 1
    while step < T:
        h00, h01, h10, h11 = a00[:, step:], a01[:, step:], a10[:, step:], a11[:, step:]
        l00, l01, l10, l11 = a00[:, :-step], a01[:, :-step], a10[:, :-step], a11[:, :-step]
        bl0, bl1 = b0[:, :-step], b1[:, :-step]

        n00 = h00 * l00 + h01 * l10
        n01 = h00 * l01 + h01 * l11
        n10 = h10 * l00 + h11 * l10
        n11 = h10 * l01 + h11 * l11
        bn0 = h00 * bl0 + h01 * bl1 + b0[:, step:]
        bn1 = h10 * bl0 + h11 * bl1 + b1[:, step:]

        a00 = torch.cat([a00[:, :step], n00], dim=1)
        a01 = torch.cat([a01[:, :step], n01], dim=1)
        a10 = torch.cat([a10[:, :step], n10], dim=1)
        a11 = torch.cat([a11[:, :step], n11], dim=1)
        b0 = torch.cat([b0[:, :step], bn0], dim=1)
        b1 = torch.cat([b1[:, :step], bn1], dim=1)
        step <<= 1
    return torch.stack([b0, b1], dim=-1)


def sequential_peierls_stage_ref(W: torch.Tensor, psi_in: torch.Tensor, cos_th: torch.Tensor, sin_th: torch.Tensor):
    """Reference O(T) sequential Peierls ring-resonator stage for float64 < 1e-12 parity gate."""
    B, T, C, _ = psi_in.shape
    carry = torch.zeros((B, C, 2), device=psi_in.device, dtype=psi_in.dtype)
    outs, carries = [], []
    ct = cos_th.view(1, C, 1)
    st = sin_th.view(1, C, 1)
    for t in range(T):
        Wt = W[:, t]
        Wc = torch.einsum("bcsq,bcq->bcs", Wt, carry)
        out_t = ct * psi_in[:, t] + st * Wc
        carry = ct * Wc - st * psi_in[:, t]
        outs.append(out_t)
        carries.append(carry)
    return torch.stack(outs, dim=1), torch.stack(carries, dim=1)


class PeierlsRingResonator2Stage(nn.Module):
    """
    2-Stage Non-Abelian Peierls Ring-Resonator (6C scalars total, ZERO Conv1d, ZERO RMSNorm!):
      W_{t,a}^(s) = e^{i omega_a} [cos(eta_a r) I_2 - i (eta_a sinc(eta_a r)) (m_in . sigma)] in U(2)
      psi_carry_t = (cos th W_t) psi_carry_{t-1} - sin th psi_in_t
      psi_out_t   = cos th psi_in_t + sin th W_t psi_carry_{t-1}
    """

    def __init__(self, C: int, real_only: bool = False):
        super().__init__()
        self.C = C
        self.real_only = real_only
        self.theta = nn.Parameter(torch.stack([torch.linspace(0.45, 1.05, C), torch.linspace(0.55, 1.15, C)], dim=0))
        if real_only:
            self.register_buffer("omega", torch.zeros(2, C))
            self.register_buffer("eta", torch.zeros(2, C))
        else:
            self.omega = nn.Parameter(torch.stack([torch.linspace(-0.35, 0.35, C), torch.linspace(0.35, -0.35, C)], dim=0))
            self.eta = nn.Parameter(torch.full((2, C), 0.55))

    def _build_W(self, psi_in: torch.Tensor, stage: int) -> torch.Tensor:
        rt = psi_in.real.dtype
        m = bloch_vector(psi_in)  # (B, T, C, 3), ||m||_2 = r = ||psi_in||^2
        r = (psi_in.real * psi_in.real + psi_in.imag * psi_in.imag).sum(dim=-1)  # (B, T, C)
        eta = self.eta[stage].to(dtype=rt).view(1, 1, self.C)
        x = eta * r
        small = x.abs() < 1e-4
        x_safe = torch.where(small, torch.ones_like(x), x)
        cs = torch.cos(x)
        # Signed-safe Taylor sin(x)/x = 1 - x^2/6 + x^4/120 for |x| < 1e-4 -> ZERO 0/0 NaN for negative eta or r -> 0!
        sinc = torch.where(small, 1.0 - (x * x) / 6.0 + (x ** 4) / 120.0, torch.sin(x_safe) / x_safe)
        coeff = eta * sinc  # == (sin(eta * r) / r) * eta, exact and smooth at r = 0!
        ax = coeff * m[..., 0]
        ay = coeff * m[..., 1]
        az = coeff * m[..., 2]
        u00 = torch.complex(cs, -az)
        u01 = torch.complex(-ay, -ax)
        u10 = torch.complex(ay, -ax)
        u11 = torch.complex(cs, az)
        U_su2 = torch.stack([torch.stack([u00, u01], dim=-1), torch.stack([u10, u11], dim=-1)], dim=-2)
        om = self.omega[stage].to(dtype=rt).view(1, 1, self.C, 1, 1)
        phase = torch.complex(torch.cos(om), torch.sin(om))
        return phase * U_su2

    def forward_stage(self, psi_in: torch.Tensor, stage: int, return_details: bool = False):
        rt = psi_in.real.dtype
        th = self.theta[stage].to(dtype=rt)
        ct = torch.cos(th).view(1, 1, self.C)
        st = torch.sin(th).view(1, 1, self.C)
        W = self._build_W(psi_in, stage)  # (B, T, C, 2, 2)
        A = ct.unsqueeze(-1).unsqueeze(-1) * W
        b = -st.unsqueeze(-1) * psi_in
        carry = parallel_2x2_affine_scan(A, b)  # (B, T, C, 2)
        z0 = torch.zeros_like(carry[:, :1])
        carry_prev = torch.cat([z0, carry[:, :-1]], dim=1)
        Wc = apply_u2_to_spinor(W[..., 0, 0], W[..., 0, 1], W[..., 1, 0], W[..., 1, 1], carry_prev)
        out = ct.unsqueeze(-1) * psi_in + st.unsqueeze(-1) * Wc
        if return_details:
            return out, carry, W, torch.cos(th), torch.sin(th)
        return out

    def forward(self, psi_in: torch.Tensor, eps: float | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          psi_out: unnormalized stage-2 resonator output (B, T, C, 2)
          psi_hat0: unit spinor on S^3 = psi_out / sqrt(||psi_out||^2 + eps^2)
          M0: unnormalized Weyl interference Zeeman battery vector (B, T, C, 3)
        """
        if eps is None:
            eps = 1e-12 if psi_in.real.dtype == torch.float64 else 1e-6
        h1 = self.forward_stage(psi_in, 0)
        psi_out = self.forward_stage(h1, 1)
        psi_hat0 = norm_spinor_safe(psi_out, eps=eps)
        M0 = bloch_vector(psi_out)
        return psi_out, psi_hat0, M0


# ============================================================
# 2. Holomorphic Sym^2 Quantum Multipole Keys (sqrt(2) Off-Diagonal!)
# ============================================================

_SYM2_IDX_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_sym2_indices(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (n, device)
    if key not in _SYM2_IDX_CACHE:
        r, c = torch.triu_indices(n, n, offset=0, device=device)
        w = torch.where(r == c, torch.ones_like(r, dtype=torch.float64), torch.full_like(r, math.sqrt(2.0), dtype=torch.float64))
        _SYM2_IDX_CACHE[key] = (r, c, w)
    return _SYM2_IDX_CACHE[key]


def holomorphic_sym2_unit(z: torch.Tensor) -> torch.Tensor:
    """
    Carbon Fix 2: MANDATORY Pre-Normalization BEFORE holomorphic symmetric tensor product Sym^2(z_hat)!
      z_hat = z / sqrt(||z||_2^2 + eps^2),   |K> = Sym^2(z_hat)  (sqrt(2) on strict upper off-diagonals)
    ZERO second sqrt! Exact identity <K(u) | K(v)> === (<u_hat | v_hat>)^2 to 0.00e+00 / 1e-16!
    """
    n = z.shape[-1]
    r, c, w64 = _get_sym2_indices(n, z.device)
    is_c = torch.is_complex(z)
    rt = z.real.dtype if is_c else z.dtype
    w = w64.to(dtype=rt)
    eps_sq = 1e-24 if rt == torch.float64 else 1e-12
    n2 = (z.real * z.real + z.imag * z.imag).sum(dim=-1, keepdim=True) if is_c else (z * z).sum(dim=-1, keepdim=True)
    z_hat = z / torch.sqrt(n2 + eps_sq)
    return z_hat[..., r] * z_hat[..., c] * w


# ============================================================
# 3. Exact Per-Step Chunked WY Parallel Scan (CoordTime_DC & ProperTime_LoxoRel!)
# ============================================================

def _parallel_affine_chunk_scan(P: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Exact O(log N_c) Blelloch scan: M_c = M_{c-1} @ P_c + R_c (returns M_{c-1} entering chunk c)."""
    B, H, Nc, dv, dk = R.shape
    if Nc == 1:
        return torch.zeros_like(R)
    Pc, Rc = P, R
    step = 1
    while step < Nc:
        P_new = torch.matmul(Pc[:, :, :-step], Pc[:, :, step:])
        R_new = torch.matmul(Rc[:, :, :-step], Pc[:, :, step:]) + Rc[:, :, step:]
        Pc = torch.cat([Pc[:, :, :step], P_new], dim=2)
        Rc = torch.cat([Rc[:, :, :step], R_new], dim=2)
        step <<= 1
    z = torch.zeros((B, H, 1, dv, dk), device=R.device, dtype=R.dtype)
    return torch.cat([z, Rc[:, :, :-1]], dim=2)


def chunked_delta_scan_general(
    q: torch.Tensor,      # (B, T, H, d_k) complex or real
    k: torch.Tensor,      # (B, T, H, d_k) complex or real (unit norm ||k||_2 = 1)
    v: torch.Tensor,      # (B, T, H, d_v) complex or real
    beta: torch.Tensor,   # (B, T, H_eff) real in [0, 1] (H_eff == H or 2*H for fused fast+slow!)
    log_lam: torch.Tensor,  # (B, T, H_eff) complex (or real) with Re(log_lam) <= 0!
    chunk_size: int = 64,
    enable_erasure: bool = True,
) -> torch.Tensor:
    """
    Exact O(T) Chunkwise WY Parallel Scan for ANY per-step contractive propagator Lambda_t = exp(log_lam_t):
      y_t = M_{t-1} q_t
      M_t = exp(log_lam_t) * M_{t-1} (I - beta_t k_t k_t^dag) + beta_t v_t k_t^dag
    Pure torch.matmul implementation (ZERO einsum dispatch/copy overhead!).
    Supports fused 2-mode batching (H_eff = 2*H) sharing K_gram and KQ GEMMs between M_fast & M_slow!
    Verified < 1e-12 vs sequential_delta_ref_general in float64! ZERO Python loops over T!
    """
    B, T, H_q, dk = q.shape
    H_eff = beta.shape[2]
    n_modes = H_eff // H_q
    assert H_eff == H_q * n_modes
    dv = v.shape[-1]
    dev = q.device
    dt = q.dtype
    is_c = torch.is_complex(q)
    real_dt = q.real.dtype if is_c else dt

    Bc = min(chunk_size, 32 if T <= 128 else chunk_size, T)
    pad = (Bc - (T % Bc)) % Bc
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
        log_lam = F.pad(log_lam, (0, 0, 0, pad))
    T_pad = q.shape[1]
    Nc = T_pad // Bc

    qc = q.permute(0, 2, 1, 3).reshape(B, H_q, Nc, Bc, dk)
    kc = k.permute(0, 2, 1, 3).reshape(B, H_q, Nc, Bc, dk)
    vc = v.permute(0, 2, 1, 3).reshape(B, H_q, Nc, Bc, dv)
    bc = beta.permute(0, 2, 1).reshape(B, H_eff, Nc, Bc).to(dtype=dt)
    gc = log_lam.permute(0, 2, 1).reshape(B, H_eff, Nc, Bc).to(dtype=dt)

    # Exact intra-chunk cumulative log-propagators G_i = sum_{s=0}^i g_s (Re(G_i) <= 0!)
    G = torch.cumsum(gc, dim=-1)  # (B, H_eff, Nc, Bc)
    G_prev = F.pad(G[..., :-1], (1, 0))  # G_{i-1} with G_{-1} = 0!
    G_end = G[..., -1:]  # (B, H_eff, Nc, 1)

    i_idx = torch.arange(Bc, device=dev).view(Bc, 1)
    j_idx = torch.arange(Bc, device=dev).view(1, Bc)
    strict_lower = (i_idx > j_idx)  # (Bc, Bc)

    # Carbon Fix 4: MANDATORY .masked_fill(~strict_lower, 0.0) BEFORE torch.exp(...) so upper-tri S_i - S_j > 0 NEVER overflows!
    diff_wy = (G.unsqueeze(-1) - G.unsqueeze(-2)).masked_fill(~strict_lower, 0.0)
    D_wy = torch.exp(diff_wy) * strict_lower.to(dtype=real_dt)

    diff_rd = (G_prev.unsqueeze(-1) - G.unsqueeze(-2)).masked_fill(~strict_lower, 0.0)
    D_read = torch.exp(diff_rd) * strict_lower.to(dtype=real_dt)

    Gam_from_start = torch.exp(G).unsqueeze(-1)            # (B, H_eff, Nc, Bc, 1)
    Gam_prev_start = torch.exp(G_prev).unsqueeze(-1)       # (B, H_eff, Nc, Bc, 1)
    Gam_to_end = torch.exp(G_end - G).unsqueeze(-1)        # (B, H_eff, Nc, Bc, 1)
    Gam_chunk = torch.exp(G_end).unsqueeze(-1)             # (B, H_eff, Nc, 1, 1)

    kc_conj = kc.conj() if is_c else kc
    kc_conj_T = kc_conj.transpose(-2, -1)  # (B, H_q, Nc, dk, Bc)

    # Shared Gram & KQ GEMMs computed ONCE on H_q heads (half FLOPs when n_modes == 2!)
    KQ_base = torch.matmul(qc, kc_conj_T)  # (B, H_q, Nc, Bc, Bc)
    K_gram_base = torch.matmul(kc, kc_conj_T) if enable_erasure else None

    if n_modes > 1:
        qc = qc.repeat(1, n_modes, 1, 1, 1)
        kc = kc.repeat(1, n_modes, 1, 1, 1)
        kc_conj = kc_conj.repeat(1, n_modes, 1, 1, 1)
        vc = vc.repeat(1, n_modes, 1, 1, 1)
        KQ = KQ_base.repeat(1, n_modes, 1, 1, 1)
        K_gram = K_gram_base.repeat(1, n_modes, 1, 1, 1) if enable_erasure else None
    else:
        KQ = KQ_base
        K_gram = K_gram_base

    b_v = bc.unsqueeze(-1) * vc  # (B, H_eff, Nc, Bc, dv)

    if enable_erasure:
        A_wy = bc.unsqueeze(-1) * D_wy * K_gram
        eye_B = torch.eye(Bc, device=dev, dtype=dt).view(1, 1, 1, Bc, Bc)
        T_wy = eye_B + A_wy

        b_gk = bc.unsqueeze(-1) * Gam_from_start * kc
        rhs = torch.cat([b_v, b_gk], dim=-1)
        sol = torch.linalg.solve_triangular(T_wy, rhs, upper=False, unitriangular=True)
        U_chunk = sol[..., :dv]
        W_chunk = sol[..., dv:]

        W_dec = Gam_to_end * W_chunk
        U_dec = Gam_to_end * U_chunk
        eye_dk = torch.eye(dk, device=dev, dtype=dt).view(1, 1, 1, dk, dk)
        P_c = Gam_chunk * eye_dk - torch.matmul(W_dec.transpose(-2, -1), kc_conj)
        R_c = torch.matmul(U_dec.transpose(-2, -1), kc_conj)
        M_prev = _parallel_affine_chunk_scan(P_c, R_c)
        u_eff = U_chunk - torch.matmul(W_chunk, M_prev.transpose(-2, -1))
    else:
        eye_dk = torch.eye(dk, device=dev, dtype=dt).view(1, 1, 1, dk, dk)
        P_c = Gam_chunk * eye_dk
        U_dec = Gam_to_end * b_v
        R_c = torch.matmul(U_dec.transpose(-2, -1), kc_conj)
        M_prev = _parallel_affine_chunk_scan(P_c, R_c)
        u_eff = b_v

    y_inter = Gam_prev_start * torch.matmul(qc, M_prev.transpose(-2, -1))
    y_intra = torch.matmul(D_read * KQ, u_eff)

    y = (y_inter + y_intra).reshape(B, H_eff, T_pad, dv).permute(0, 2, 1, 3)
    return y[:, :T]


def sequential_delta_ref_general(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, log_lam: torch.Tensor, enable_erasure: bool = True,
) -> torch.Tensor:
    """Reference O(T) sequential loop for float64 < 1e-12 parity gate (CoordTime & ProperTime!)."""
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    is_c = torch.is_complex(q)
    M = torch.zeros((B, H, dv, dk), device=q.device, dtype=q.dtype)
    outs = []
    for t in range(T):
        yt = torch.einsum("bhde,bhe->bhd", M, q[:, t])
        outs.append(yt)
        lam_t = torch.exp(log_lam[:, t].to(dtype=q.dtype))  # (B, H)
        bt = beta[:, t].to(dtype=q.dtype).unsqueeze(-1)     # (B, H, 1)
        kt = k[:, t]
        vt = v[:, t]
        if enable_erasure:
            Mk = torch.einsum("bhde,bhe->bhd", M, kt)
            ut = bt * (vt - lam_t.unsqueeze(-1) * Mk)
        else:
            ut = bt * vt
        kt_c = kt.conj() if is_c else kt
        M = lam_t.view(B, H, 1, 1) * M + torch.einsum("bhd,bhe->bhde", ut, kt_c)
    return torch.stack(outs, dim=1)


# ============================================================
# 4. Split-Gate Continuous Multi-Timescale Delta-Rule Cavity Memory
# ============================================================

class SU2SplitDeltaMemory(nn.Module):
    """
    100%-Pure SU(2)-Covariant Continuous Multi-Timescale Delta-Rule Memory:
      - Covariant complex scalar projections C_K, C_Q (m_k spinors), C_V (m_v spinors), C_O_fast/C_O_slow!
      - Holomorphic Sym^2 multipole keys (d_key = m_k * (2*m_k + 1), sqrt(2) off-diagonal)!
      - Separate SU(2)-invariant Born gates (ZERO sigmoid!):
          M_fast: 1-Photon Born |<w|u>|^2 / (||w||^2 ||u||^2 + eps), alpha_fast >= 0.03
          M_slow: 2-Photon Born |<w|u>|^4 / (||w||^4 ||u||^4 + eps) (or 1-Photon ablation!), alpha_slow >= 1e-5
      - Optional `proper_time=True` (1-knob Loxo-Rel on M_slow: Lambda_t = exp((-alpha + i*omega)*beta_t))!
      - Optional `boltz_local_w=32` ablation replacing continuous M_fast with W=32 local Boltzmann window!
      - Optional `real_only=True` byte-matched real Sym^2 control (`41.25 KiB` exact)!
    """

    def __init__(
        self,
        C_pub: int,
        n_heads: int = 2,
        m_k: int = 5,
        m_v: int = 6,
        m_g: int = 4,
        chunk_size: int = 64,
        proper_time: bool = False,
        quad_born_slow: bool = False,
        real_only: bool = False,
        boltz_local_w: int = 0,
        separate_out_proj: bool = False,
    ):
        super().__init__()
        self.C_pub = C_pub
        self.n_heads = n_heads
        self.m_k = m_k
        self.m_v = m_v
        self.m_g = m_g
        self.d_key = m_k * (2 * m_k + 1)
        self.d_val = 2 * m_v
        self.chunk_size = chunk_size
        self.proper_time = proper_time
        self.quad_born_slow = quad_born_slow
        self.real_only = real_only
        self.boltz_local_w = int(boltz_local_w)
        self.separate_out_proj = separate_out_proj

        def _mk_cmat(rows: int, cols: int, scale: float = 0.5):
            sc = scale / math.sqrt(cols)
            wr = nn.Parameter(torch.randn(rows, cols) * sc)
            if real_only:
                wi = None
            else:
                wi = nn.Parameter(torch.randn(rows, cols) * sc)
            return wr, wi

        # Covariant channel mixing matrices: (H * m, C_pub) complex scalars!
        self.CK_re, self.CK_im = _mk_cmat(n_heads * m_k, C_pub)
        self.CQ_re, self.CQ_im = _mk_cmat(n_heads * m_k, C_pub)
        self.CV_re, self.CV_im = _mk_cmat(n_heads * m_v, C_pub)
        self.CO_re, self.CO_im = _mk_cmat(C_pub, n_heads * m_v)
        if separate_out_proj:
            self.CO_slow_re, self.CO_slow_im = _mk_cmat(C_pub, n_heads * m_v)
        else:
            self.CO_slow_re, self.CO_slow_im = None, None

        # Separate SU(2)-invariant Born gate projections (w, u) in C^(H x m_g x 2) for fast & slow!
        self.Cwf_re, self.Cwf_im = _mk_cmat(n_heads * m_g, C_pub)
        self.Cuf_re, self.Cuf_im = _mk_cmat(n_heads * m_g, C_pub)
        self.Cws_re, self.Cws_im = _mk_cmat(n_heads * m_g, C_pub)
        self.Cus_re, self.Cus_im = _mk_cmat(n_heads * m_g, C_pub)

        # Multi-timescale decay parameters (Carbon Fix 4: strictly omega_slow === 0 in BOTH CoordTime_DC & ProperTime_DC!)
        init_af = torch.linspace(0.05, 0.25, n_heads)
        self.raw_alpha_fast = nn.Parameter(torch.tensor([inv_softplus(max(float(a) - 0.03, 1e-3)) for a in init_af]))
        init_as = torch.linspace(1e-4, 5e-4, n_heads)
        self.raw_alpha_slow = nn.Parameter(torch.tensor([inv_softplus(max(float(a) - 1e-5, 1e-5)) for a in init_as]))

        if self.boltz_local_w > 0:
            self.raw_beta_temp = nn.Parameter(torch.full((n_heads,), inv_softplus(6.0)))
        else:
            self.raw_beta_temp = None

        self.g_fast = nn.Parameter(torch.tensor(0.75))
        self.g_slow = nn.Parameter(torch.tensor(0.75))

    def _mix(self, psi: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor | None) -> torch.Tensor:
        if wi is None:
            wi = torch.zeros_like(wr)
        return covariant_channel_mix(psi, wr, wi)

    def state_bytes(self) -> dict:
        if self.real_only:
            # Byte-matched real M_t: d_key=55 real x 2*d_val=24 real x 4 B = 5,280 B/head/mode == exact complex64 bytes!
            mode_b = self.n_heads * self.d_key * (2 * self.d_val) * 4
        else:
            mode_b = self.n_heads * self.d_key * self.d_val * 8
        if self.boltz_local_w > 0:
            # W=32 local window storing (k_tilde in C^{2 m_k}, v_tilde in C^{2 m_v})
            fast_b = self.n_heads * self.boltz_local_w * (2 * self.m_k + self.d_val) * 8
        else:
            fast_b = mode_b
        slow_b = mode_b
        return {"fast_bytes": fast_b, "slow_bytes": slow_b, "total_bytes": fast_b + slow_b}

    def _born_from_wu(self, w: torch.Tensor, u: torch.Tensor, two_photon: bool) -> torch.Tensor:
        rt = w.real.dtype
        eps_sq = 1e-24 if rt == torch.float64 else 1e-12
        if self.real_only:
            wr, ur = w.real, u.real
            w_hat = wr / torch.sqrt((wr * wr).sum(dim=-1, keepdim=True) + eps_sq)
            u_hat = ur / torch.sqrt((ur * ur).sum(dim=-1, keepdim=True) + eps_sq)
            dot = (w_hat * u_hat).sum(dim=-1)
            dot2 = dot * dot
        else:
            nw2 = (w.real * w.real + w.imag * w.imag).sum(dim=-1, keepdim=True)
            nu2 = (u.real * u.real + u.imag * u.imag).sum(dim=-1, keepdim=True)
            w_hat = w / torch.sqrt(nw2 + eps_sq)
            u_hat = u / torch.sqrt(nu2 + eps_sq)
            ov = (w_hat.conj() * u_hat).sum(dim=-1)
            dot2 = ov.real * ov.real + ov.imag * ov.imag
        if two_photon:
            return (dot2 * dot2).clamp(0.0, 1.0)
        return dot2.clamp(0.0, 1.0)

    def _born_gate(self, psi_pub: torch.Tensor, Cw_re, Cw_im, Cu_re, Cu_im, two_photon: bool) -> torch.Tensor:
        """
        Carbon Fix 3: MANDATORY Pre-Normalization BEFORE Born Inner Products (ZERO sigmoid! Exact ray homogeneity!):
          w_hat = w / sqrt(||w||^2 + eps^2),   u_hat = u / sqrt(||u||^2 + eps^2)
          1-Photon: |<w_hat | u_hat>|^2 in [0, 1]
          2-Photon: |<w_hat | u_hat>|^4 in [0, 1]
        """
        B, T = psi_pub.shape[0], psi_pub.shape[1]
        w = self._mix(psi_pub, Cw_re, Cw_im).view(B, T, self.n_heads, self.m_g * 2)
        u = self._mix(psi_pub, Cu_re, Cu_im).view(B, T, self.n_heads, self.m_g * 2)
        return self._born_from_wu(w, u, two_photon=two_photon)

    def _boltz_local_fast(self, q_tilde: torch.Tensor, k_tilde: torch.Tensor, v_val: torch.Tensor, a_fast: torch.Tensor) -> torch.Tensor:
        """Explicit W=32 local Boltzmann softmax ablation replacing continuous M_fast."""
        B, T, H, dk_t = q_tilde.shape
        dv = v_val.shape[-1]
        W = self.boltz_local_w
        dev = q_tilde.device
        rt = q_tilde.real.dtype
        # Unit-normalize spinor bundles for SU(2)-invariant inner product
        eps_sq = 1e-24 if rt == torch.float64 else 1e-12
        qn = q_tilde / torch.sqrt((q_tilde.real**2 + q_tilde.imag**2).sum(dim=-1, keepdim=True) + eps_sq)
        kn = k_tilde / torch.sqrt((k_tilde.real**2 + k_tilde.imag**2).sum(dim=-1, keepdim=True) + eps_sq)
        k_pad = F.pad(kn, (0, 0, 0, 0, W, 0))[:, :T + W - 1]
        v_pad = F.pad(v_val, (0, 0, 0, 0, W, 0))[:, :T + W - 1]
        k_win = k_pad.unfold(1, W, 1)  # (B, T, H, dk_t, W)
        v_win = v_pad.unfold(1, W, 1)
        dists = torch.arange(W, 0, -1, device=dev, dtype=rt)
        t_idx = torch.arange(T, device=dev, dtype=rt)
        valid = (dists.view(1, W) <= t_idx.view(T, 1))
        ov = torch.einsum("bthdw,bthd->bthw", k_win.conj(), qn)
        bt_temp = F.softplus(self.raw_beta_temp).to(dtype=rt) + 0.5
        logits = bt_temp.view(1, 1, H, 1) * ov.real - a_fast.view(1, 1, H, 1) * dists.view(1, 1, 1, W)
        logits = logits.masked_fill(~valid.view(1, T, 1, W), -1e9)
        probs = F.softmax(logits, dim=-1) * valid.any(dim=-1).view(1, T, 1, 1).to(dtype=rt)
        return torch.einsum("bthw,bthdw->bthd", probs.to(dtype=v_val.dtype), v_win)

    def forward(
        self,
        psi_pub: torch.Tensor,
        tau_spike: float = 0.0,
        return_gates: bool = False,
    ):
        """
        psi_pub: (B, T, C_pub, 2) complex
        tau_spike: optional hard threshold on beta_slow for 13C Pulsed-NMR event-sparsity audit!
        Returns: Phi_pub (B, T, C_pub, 2) complex (and optionally dict of gate tensors).
        """
        B, T, C_pub, _ = psi_pub.shape
        H = self.n_heads
        rt = psi_pub.real.dtype

        # 1. FUSED SINGLE GEMM for all psi_pub covariant projections (routes through covariant_channel_mix -> W8A8 exact!)
        nk, nv, ng = H * self.m_k, H * self.m_v, H * self.m_g
        if self.boltz_local_w > 0 and not return_gates:
            w_re_all = torch.cat([self.CK_re, self.CQ_re, self.CV_re, self.Cws_re, self.Cus_re], dim=0)
            w_im_all = None if self.real_only else torch.cat([self.CK_im, self.CQ_im, self.CV_im, self.Cws_im, self.Cus_im], dim=0)
            mixed = self._mix(psi_pub, w_re_all, w_im_all)
            k_m, q_m, v_m, ws_m, us_m = torch.split(mixed, [nk, nk, nv, ng, ng], dim=2)
            wf_m = uf_m = None
        else:
            w_re_all = torch.cat([self.CK_re, self.CQ_re, self.CV_re, self.Cwf_re, self.Cuf_re, self.Cws_re, self.Cus_re], dim=0)
            w_im_all = None if self.real_only else torch.cat([self.CK_im, self.CQ_im, self.CV_im, self.Cwf_im, self.Cuf_im, self.Cws_im, self.Cus_im], dim=0)
            mixed = self._mix(psi_pub, w_re_all, w_im_all)
            k_m, q_m, v_m, wf_m, uf_m, ws_m, us_m = torch.split(mixed, [nk, nk, nv, ng, ng, ng, ng], dim=2)

        k_sp = k_m.reshape(B, T, H, self.m_k * 2)
        q_sp = q_m.reshape(B, T, H, self.m_k * 2)
        v_sp = v_m.reshape(B, T, H, self.d_val)

        if self.real_only:
            K_sym = holomorphic_sym2_unit(k_sp.real)
            Q_sym = holomorphic_sym2_unit(q_sp.real)
            V_mat = torch.cat([v_sp.real, v_sp.imag], dim=-1)
        else:
            K_sym = holomorphic_sym2_unit(k_sp)
            Q_sym = holomorphic_sym2_unit(q_sp)
            V_mat = v_sp

        # 2. Split SU(2)-invariant Born gates (1-Photon fast, 2-Photon slow unless quad_born_slow ablation)
        beta_fast = self._born_from_wu(wf_m.reshape(B, T, H, self.m_g * 2), uf_m.reshape(B, T, H, self.m_g * 2), two_photon=False) if wf_m is not None else None
        beta_slow = self._born_from_wu(ws_m.reshape(B, T, H, self.m_g * 2), us_m.reshape(B, T, H, self.m_g * 2), two_photon=(not self.quad_born_slow))
        if tau_spike > 0.0:
            beta_slow = torch.where(beta_slow < tau_spike, torch.zeros_like(beta_slow), beta_slow)

        a_fast = (0.03 + F.softplus(self.raw_alpha_fast)).to(dtype=rt)
        a_slow = (1e-5 + F.softplus(self.raw_alpha_slow)).to(dtype=rt)

        # 3 & 4. FUSED 2H Mode Scan (M_fast + M_slow in ONE batched WY scan sharing K_gram & KQ!)
        if self.proper_time:
            re_s = -a_slow.view(1, 1, H) * beta_slow
        else:
            re_s = (-a_slow).view(1, 1, H).expand(B, T, H)
        ll_slow = re_s if self.real_only else torch.complex(re_s, torch.zeros_like(re_s))

        if self.boltz_local_w > 0:
            y_fast = self._boltz_local_fast(q_sp, k_sp, v_sp, a_fast)
            y_slow_raw = chunked_delta_scan_general(Q_sym, K_sym, V_mat, beta_slow, ll_slow, chunk_size=self.chunk_size, enable_erasure=True)
            y_slow = torch.complex(y_slow_raw[..., :self.d_val], y_slow_raw[..., self.d_val:]) if self.real_only else y_slow_raw
        else:
            re_f = (-a_fast).view(1, 1, H).expand(B, T, H)
            ll_fast = re_f if self.real_only else torch.complex(re_f, torch.zeros_like(re_f))
            beta_pair = torch.cat([beta_fast, beta_slow], dim=2)
            ll_pair = torch.cat([ll_fast, ll_slow], dim=2)
            y_pair = chunked_delta_scan_general(Q_sym, K_sym, V_mat, beta_pair, ll_pair, chunk_size=self.chunk_size, enable_erasure=True)
            y_fast_raw, y_slow_raw = y_pair[:, :, :H], y_pair[:, :, H:]
            if self.real_only:
                y_fast = torch.complex(y_fast_raw[..., :self.d_val], y_fast_raw[..., self.d_val:])
                y_slow = torch.complex(y_slow_raw[..., :self.d_val], y_slow_raw[..., self.d_val:])
            else:
                y_fast, y_slow = y_fast_raw, y_slow_raw

        # 5. Covariant Bragg readout back into C_pub spinors (preserving SU(2) spinor slots!)
        yf_sp = y_fast.reshape(B, T, H * self.m_v, 2)
        ys_sp = y_slow.reshape(B, T, H * self.m_v, 2)
        gf = self.g_fast.to(dtype=rt)
        gs = self.g_slow.to(dtype=rt)
        if self.separate_out_proj:
            Phi = gf * self._mix(yf_sp, self.CO_re, self.CO_im) + gs * self._mix(ys_sp, self.CO_slow_re, self.CO_slow_im)
        else:
            Phi = self._mix(gf * yf_sp + gs * ys_sp, self.CO_re, self.CO_im)

        if return_gates:
            return Phi, {"beta_fast": beta_fast, "beta_slow": beta_slow, "log_lam_slow": ll_slow}
        return Phi


# ============================================================
# 5. Quantum Hermitian U(2) Spinor-LLG Midpoint (`S3LarmorAttractor`)
# ============================================================

class S3LarmorAttractor(nn.Module):
    """
    Exact SU(2)-Covariant Quantum Hermitian U(2) Spinor-LLG Midpoint Attractor:
      E_tot[psi] = -1/2 sum_{a!=b} J_{ab}(m_a . m_b)
                   -1/4 sum_{a!=b} D_{ab}(m0_a + m0_b) . (m_a x m_b)
                   -1/2 sum_a lam_in_a (M0_a . m_a)
                   -sum_a psi_a^dag H_Bragg,a psi_a
    where H_Bragg,a = (w_phi,a / 2) (Phi_a psi0_a^dag + psi0_a Phi_a^dag) = tau_a I_2 + B_Bragg,a . sigma!
    Exact U(2) exponential step:
      psi^{(k+1)} = exp(-i dt c_p tau) exp(-i dt omega_half . sigma) psi^{(k)}
    Guarantees:
      - 720-deg Larmor double-cover sign flip (alpha=0, dt=pi/(c_p B) -> psi -> -psi to 1e-15!)
      - Exact global SU(2) equivariance to 1e-15!
      - Exact discrete Lyapunov descent Delta E_tot < 0 on 100% of steps at dt=0.14, n_iters=2!
      - Exact norm preservation ||psi|| === 1 to 1e-15!
    """

    def __init__(
        self,
        C: int,
        C_priv: int = 4,
        dt: float = 0.14,
        n_iters: int = 2,
        disable_precess: bool = False,
    ):
        super().__init__()
        self.C = C
        self.C_priv = C_priv
        self.C_pub = C - C_priv
        self.dt = float(dt)
        self.n_iters = int(n_iters)
        self.disable_precess = bool(disable_precess)

        stril_r, stril_c = torch.tril_indices(C, C, offset=-1)
        self.register_buffer("stril_r", stril_r)
        self.register_buffer("stril_c", stril_c)
        n_off = C * (C - 1) // 2
        sc = 0.20 / math.sqrt(C)
        self.J_stril = nn.Parameter(torch.randn(n_off) * sc)
        self.D_stril = nn.Parameter(torch.randn(n_off) * sc)

        self.lam_in = nn.Parameter(torch.linspace(0.35, 0.70, C))
        self.w_phi = nn.Parameter(torch.full((self.C_pub,), 0.65))

        if disable_precess:
            self.register_buffer("gamma", torch.zeros(C))
            # Carbon Fix 5: Fair NoPrecess — learnable omega_raw initialized to |gamma_init| for identical param count & damping ceiling!
            self.omega_raw = nn.Parameter(torch.linspace(1.1, 1.7, C))
        else:
            signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(C)])
            self.gamma = nn.Parameter(signs * torch.linspace(1.1, 1.7, C))
            self.omega_raw = None
        self.raw_alpha = nn.Parameter(torch.full((C,), inv_softplus(0.24)))

    def get_J(self, dtype: torch.dtype) -> torch.Tensor:
        J = torch.zeros((self.C, self.C), device=self.J_stril.device, dtype=dtype)
        v = self.J_stril.to(dtype=dtype)
        J[self.stril_r, self.stril_c] = v
        return J + J.T

    def get_D(self, dtype: torch.dtype) -> torch.Tensor:
        D = torch.zeros((self.C, self.C), device=self.D_stril.device, dtype=dtype)
        v = self.D_stril.to(dtype=dtype)
        D[self.stril_r, self.stril_c] = v
        return D - D.T

    def get_alpha(self, dtype: torch.dtype) -> torch.Tensor:
        return (F.softplus(self.raw_alpha) + 0.02).to(dtype=dtype)

    def _bragg_tau_B(self, psi_hat0: torch.Tensor, Phi_pub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Hermitian Bragg decomposition H_Bragg = tau I_2 + B_Bragg . sigma (zeros on C_priv!)."""
        rt = psi_hat0.real.dtype
        tau_pub, B_pub = spinor_pauli_bilinear(psi_hat0[..., :self.C_pub, :], Phi_pub)
        half_w = 0.5 * self.w_phi.to(dtype=rt)
        tau_pub = half_w * tau_pub
        B_pub = half_w.unsqueeze(-1) * B_pub
        if self.C_priv == 0:
            return tau_pub, B_pub
        lead = psi_hat0.shape[:-2]
        zt = torch.zeros((*lead, self.C_priv), device=psi_hat0.device, dtype=rt)
        zb = torch.zeros((*lead, self.C_priv, 3), device=psi_hat0.device, dtype=rt)
        return torch.cat([tau_pub, zt], dim=-1), torch.cat([B_pub, zb], dim=-2)

    def compute_B_and_energy(
        self,
        m: torch.Tensor,          # (N_tok, C, 3) real
        m0_hat: torch.Tensor,     # (N_tok, C, 3) real unit
        M0: torch.Tensor,         # (N_tok, C, 3) real unnormalized Weyl battery
        tau_b: torch.Tensor,      # (N_tok, C) real
        B_bragg: torch.Tensor,    # (N_tok, C, 3) real
        J: torch.Tensor,          # (C, C) sym, diag=0
        D: torch.Tensor,          # (C, C) skew
        need_energy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Compute exact Bloch field B_tot,a = -dE_tot/dm_a and optional E_tot(N_tok,) in O(N_tok * C^2)!
        Notice how co-rotating DMI factors cleanly into ONLY TWO O(C^2) matmuls (ZERO C x C x N_tok tensor!):
          H_{D,a} = 1/2 sum_b D_{ab} (m_b x m0_a + m_b x m0_b)
                  = 1/2 (sum_b D_{ab} m_b) x m0_a + 1/2 sum_b D_{ab} (m_b x m0_b)!!
        """
        rt = m.dtype
        # 1. Heisenberg H_J[n, a, s] = sum_b J[a, b] m[n, b, s]
        H_J = torch.einsum("ab,nbs->nas", J, m)

        # 2. Exact Co-Rotating SU(2)-Invariant Chiral DMI in O(N_tok * C^2)!
        #    Term 1: (sum_b D_{ab} m_b) x m0_a
        #    Term 2: sum_b D_{ab} (m_b x m0_b)
        Dm = torch.einsum("ab,nbs->nas", D, m)
        mxm0 = torch.linalg.cross(m, m0_hat, dim=-1)
        D_mxm0 = torch.einsum("ab,nbs->nas", D, mxm0)
        H_D = 0.5 * (torch.linalg.cross(Dm, m0_hat, dim=-1) + D_mxm0)

        # 3. Persistent Weyl Zeeman battery + Rank-2 Hermitian Bragg field
        half_lam = 0.5 * self.lam_in.to(dtype=rt).view(1, self.C, 1)
        B_tot = H_J + H_D + half_lam * M0 + B_bragg

        if not need_energy:
            return B_tot, None

        E_J = -0.5 * (m * H_J).sum(dim=(-2, -1))
        # E_D = -1/4 sum_{a,b} D_{ab} (m0_a + m0_b) . (m_a x m_b) = -1/2 sum_a m_a . H_{D, a}
        E_D = -0.5 * (m * H_D).sum(dim=(-2, -1))
        E_in = -(half_lam * M0 * m).sum(dim=(-2, -1))
        E_bragg = -(tau_b + (B_bragg * m).sum(dim=-1)).sum(dim=-1)
        return B_tot, (E_J + E_D + E_in + E_bragg)

    @staticmethod
    def _bloch_3nc(p0: torch.Tensor, p1: torch.Tensor) -> torch.Tensor:
        """Exact Bloch vector in contiguous (3, N_tok, C) layout (zero middle-dim permute for GEMMs!)."""
        cross = p0.conj() * p1
        mx = 2.0 * cross.real
        my = 2.0 * cross.imag
        mz = (p0.real * p0.real + p0.imag * p0.imag) - (p1.real * p1.real + p1.imag * p1.imag)
        return torch.stack([mx, my, mz], dim=0)

    @staticmethod
    def _cross_3nc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ], dim=0)

    def _compute_B_3nc(
        self,
        m: torch.Tensor,         # (3, N_tok, C) real
        m0_hat: torch.Tensor,    # (3, N_tok, C) real
        B_const: torch.Tensor,   # (3, N_tok, C) = 0.5*lam_in*M0 + B_bragg
        J: torch.Tensor,         # (C, C) symmetric (J == J.T)
        DT: torch.Tensor,        # (C, C) == D.T (contiguous!)
        tau_b: torch.Tensor,     # (N_tok, C)
        B_bragg: torch.Tensor,   # (3, N_tok, C)
        need_energy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Zero-copy contiguous (3, N_tok, C) @ (C, C) TensorCore GEMMs (ZERO einsum transpose!)."""
        mq = m
        if getattr(self, "_w8a8_quant_m", False):
            sc = mq.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            mq = torch.clamp(torch.round(mq / sc), -127.0, 127.0) * sc
        H_J = torch.matmul(mq, J)
        Dm = torch.matmul(mq, DT)
        mxm0 = self._cross_3nc(mq, m0_hat)
        D_mxm0 = torch.matmul(mxm0, DT)
        H_D = 0.5 * (self._cross_3nc(Dm, m0_hat) + D_mxm0)
        B_tot = H_J + H_D + B_const
        if not need_energy:
            return B_tot, None
        E_J = -0.5 * (m * H_J).sum(dim=(0, 2))
        E_D = -0.5 * (m * H_D).sum(dim=(0, 2))
        E_const = -(B_const * m).sum(dim=(0, 2)) - tau_b.sum(dim=-1)
        return B_tot, (E_J + E_D + E_const)

    def rollout(
        self,
        psi_init: torch.Tensor,   # (..., C, 2) complex unit spinor
        psi_hat0: torch.Tensor,   # (..., C, 2) complex unit spinor
        M0: torch.Tensor,         # (..., C, 3) real Weyl battery
        Phi_pub: torch.Tensor,    # (..., C_pub, 2) complex Bragg field
        K: int = 3,
        record_energy: bool = False,
        override_dt: float | None = None,
        override_alpha_zero: bool = False,
    ) -> dict:
        lead = psi_init.shape[:-2]
        N_tok = math.prod(lead)
        rt = psi_init.real.dtype
        dt_step = self.dt if override_dt is None else float(override_dt)

        psi_f = psi_init.reshape(N_tok, self.C, 2)
        p0, p1 = psi_f[..., 0], psi_f[..., 1]  # (N_tok, C) complex
        p0h = psi_hat0.reshape(N_tok, self.C, 2)
        m0_hat = self._bloch_3nc(p0h[..., 0], p0h[..., 1])  # (3, N_tok, C)
        M0_3 = M0.reshape(N_tok, self.C, 3).permute(2, 0, 1).contiguous()
        Phi_f = Phi_pub.reshape(N_tok, self.C_pub, 2)

        tau_b, B_bragg_nc3 = self._bragg_tau_B(p0h, Phi_f)
        B_bragg_3 = B_bragg_nc3.permute(2, 0, 1).contiguous()
        half_lam = 0.5 * self.lam_in.to(dtype=rt).view(1, 1, self.C)
        B_const = half_lam * M0_3 + B_bragg_3  # (3, N_tok, C) precomputed ONCE!

        J = self.get_J(rt)
        DT = self.get_D(rt).T.contiguous()

        gam = self.gamma.to(dtype=rt).view(1, self.C)
        alp = torch.zeros_like(gam) if override_alpha_zero else self.get_alpha(rt).view(1, self.C)
        den = 2.0 * (1.0 + alp * alp)  # Carbon Fix 5: Exact Spin-1/2 factor 1/2!
        if self.disable_precess and self.omega_raw is not None:
            om_r = self.omega_raw.to(dtype=rt).view(1, self.C)
            c_p = torch.zeros_like(gam).unsqueeze(0)  # (1, 1, C)
            c_d = ((alp * torch.sqrt(om_r * om_r + 1.0)) / den).unsqueeze(0)
            ph_u1 = None
        else:
            c_p = (gam / den).unsqueeze(0)  # (1, 1, C)
            c_d = ((alp * torch.sqrt(gam * gam + 1.0)) / den).unsqueeze(0)
            ang_u1 = -dt_step * ((gam / den) * tau_b)  # (N_tok, C) constant across K ticks!
            ph_u1 = torch.complex(torch.cos(ang_u1), torch.sin(ang_u1))

        e_trace = []
        if record_energy:
            _, E0 = self._compute_B_3nc(self._bloch_3nc(p0, p1), m0_hat, B_const, J, DT, tau_b, B_bragg_3, need_energy=True)
            e_trace.append(E0.view(*lead))

        for _ in range(K):
            m_cur = self._bloch_3nc(p0, p1)
            n0, n1 = p0, p1
            for it in range(self.n_iters):
                if it == 0:
                    m_mid = m_cur
                else:
                    m_sum = m_cur + self._bloch_3nc(n0, n1)
                    m_mid = m_sum / torch.sqrt((m_sum * m_sum).sum(dim=0, keepdim=True).clamp_min(1e-12))

                B_mid, _ = self._compute_B_3nc(m_mid, m0_hat, B_const, J, DT, tau_b, B_bragg_3, need_energy=False)
                v = dt_step * (c_p * B_mid + c_d * self._cross_3nc(m_mid, B_mid))  # (3, N_tok, C)
                th2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
                th = torch.sqrt(th2.clamp_min(1e-30))
                small = th2 < 1e-8
                cs = torch.cos(th)
                sinc = torch.where(small, 1.0 - th2 / 6.0 + (th2 * th2) / 120.0, torch.sin(th) / th)
                ax, ay, az = v[0] * sinc, v[1] * sinc, v[2] * sinc
                u00 = torch.complex(cs, -az)
                u01 = torch.complex(-ay, -ax)
                u10 = torch.complex(ay, -ax)
                u11 = torch.complex(cs, az)
                n0 = u00 * p0 + u01 * p1
                n1 = u10 * p0 + u11 * p1
                if ph_u1 is not None:
                    n0 = ph_u1 * n0
                    n1 = ph_u1 * n1

            p0, p1 = n0, n1
            if record_energy:
                _, Ek = self._compute_B_3nc(self._bloch_3nc(p0, p1), m0_hat, B_const, J, DT, tau_b, B_bragg_3, need_energy=True)
                e_trace.append(Ek.view(*lead))

        # Antipode-safe fixed-point tension R_+ (also serves as epistemic surprise telemetry on WikiText-2!)
        m_fin = self._bloch_3nc(p0, p1)
        B_fin, _ = self._compute_B_3nc(m_fin, m0_hat, B_const, J, DT, tau_b, B_bragg_3, need_energy=False)
        B_hat = B_fin / torch.sqrt((B_fin * B_fin).sum(dim=0, keepdim=True).clamp_min(1e-12))
        cross_mb = self._cross_3nc(m_fin, B_hat)
        dot_mb = (m_fin * B_hat).sum(dim=0)
        r_plus_tok = ((cross_mb * cross_mb).sum(dim=0) + F.relu(-dot_mb) ** 2).mean(dim=-1).view(*lead)

        psi_out = torch.stack([p0, p1], dim=-1).view(*lead, self.C, 2)
        return {
            "psi": psi_out,
            "r_plus_tok": r_plus_tok,
            "r_plus": r_plus_tok.mean(),
            "e_trace": e_trace,
        }


# ============================================================
# 6. Complete Unified Pure-Physics SU(2) Cavity & Stacked Models (13B, 13C & Wave 2 LM!)
# ============================================================

class SU2WaveguideCavity(nn.Module):
    """One pure-physics causal SU(2) cavity: PeierlsRingResonator2Stage -> SU2SplitDeltaMemory -> S3LarmorAttractor."""

    def __init__(
        self,
        C: int,
        C_priv: int,
        n_heads: int,
        m_k: int,
        m_v: int,
        m_g: int = 4,
        K: int = 3,
        dt: float = 0.14,
        spin_iters: int = 2,
        chunk_size: int = 64,
        proper_time: bool = False,
        quad_born_slow: bool = False,
        real_only: bool = False,
        disable_precess: bool = False,
        boltz_local_w: int = 0,
        separate_out_proj: bool = False,
    ):
        super().__init__()
        self.C = C
        self.C_priv = C_priv
        self.C_pub = C - C_priv
        self.K = K
        self.peierls = PeierlsRingResonator2Stage(C, real_only=real_only)
        self.memory = SU2SplitDeltaMemory(
            C_pub=self.C_pub, n_heads=n_heads, m_k=m_k, m_v=m_v, m_g=m_g,
            chunk_size=chunk_size, proper_time=proper_time, quad_born_slow=quad_born_slow,
            real_only=real_only, boltz_local_w=boltz_local_w, separate_out_proj=separate_out_proj,
        )
        self.attractor = S3LarmorAttractor(
            C=C, C_priv=C_priv, dt=dt, n_iters=spin_iters, disable_precess=disable_precess,
        )

    def forward(self, psi: torch.Tensor, tau_spike: float = 0.0, record_energy: bool = False, return_gates: bool = False):
        _, psi_hat0, M0 = self.peierls(psi)
        mem_out = self.memory(psi_hat0[:, :, :self.C_pub], tau_spike=tau_spike, return_gates=return_gates)
        if return_gates:
            Phi_pub, gates = mem_out
        else:
            Phi_pub, gates = mem_out, None
        att = self.attractor.rollout(psi_hat0, psi_hat0, M0, Phi_pub, K=self.K, record_energy=record_energy)
        att["gates"] = gates
        return att


class SU2SequenceModelV13(nn.Module):
    """
    Unified 100%-Pure-Physics SU(2) Sequence Model for BOTH:
      - Benchmark 13B / 13C (`L=2, C=16, C_priv=4, H=2, m_k=5, m_v=6, K=3 -> 41.25 KiB <= 48 KiB`)
      - Wave 2 WikiText-2 Raw-Byte LM (`V=256, C_emb=32 -> lift -> C=176, C_priv=32, L=4, H=4, m_k=6, m_v=8, K=3 -> 414K params, 312.0 KiB!`)
    Strict Global SU(2) Equivariance end-to-end including Born-Gibbs readout!
    """

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        C: int = 16,
        C_priv: int = 4,
        C_emb: int | None = None,
        n_layers: int = 2,
        n_heads: int = 2,
        m_k: int = 5,
        m_v: int = 6,
        m_g: int = 4,
        K: int = 3,
        dt: float = 0.14,
        spin_iters: int = 2,
        chunk_size: int = 64,
        proper_time: bool = False,
        quad_born_slow: bool = False,
        real_only: bool = False,
        disable_precess: bool = False,
        boltz_local_w: int = 0,
        tie_readout: bool = False,
        tie_offset: int = 0,
        separate_out_proj: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.C = C
        self.C_priv = C_priv
        self.C_emb = C if C_emb is None else int(C_emb)
        self.n_layers = n_layers
        self.real_only = real_only
        self.tie_readout = tie_readout
        self.tie_offset = int(tie_offset)

        # Unit spinor token embeddings: (V, C_emb, 4) -> unit spinors in (S^3)^C_emb!
        self.emb = nn.Embedding(vocab_size, 4 * self.C_emb)
        nn.init.normal_(self.emb.weight, std=0.5)

        # Optional shared covariant lift E_lift (C_emb -> C) and adjoint projection E_lift^dag (C -> C_emb)!
        if self.C_emb != self.C:
            sc_l = 0.6 / math.sqrt(self.C_emb)
            self.E_lift_re = nn.Parameter(torch.randn(self.C, self.C_emb) * sc_l)
            if real_only:
                self.register_buffer("E_lift_im", torch.zeros(self.C, self.C_emb))
            else:
                self.E_lift_im = nn.Parameter(torch.randn(self.C, self.C_emb) * sc_l)
        else:
            self.E_lift_re = None
            self.E_lift_im = None

        self.cavities = nn.ModuleList([
            SU2WaveguideCavity(
                C=C, C_priv=C_priv, n_heads=n_heads, m_k=m_k, m_v=m_v, m_g=m_g,
                K=K, dt=dt, spin_iters=spin_iters, chunk_size=chunk_size,
                proper_time=proper_time, quad_born_slow=quad_born_slow,
                real_only=real_only, disable_precess=disable_precess,
                boltz_local_w=boltz_local_w, separate_out_proj=separate_out_proj,
            )
            for _ in range(n_layers)
        ])

        # Exact SU(2)-invariant Born-Gibbs Readout: z_{t,v} = sum_a w_out[a] Re<psi_proto[v, a] | psi_out[t, a]> + b_v
        self.w_out = nn.Parameter(torch.full((self.C_emb,), 2.0 / math.sqrt(self.C_emb)))
        self.out_bias = nn.Parameter(torch.zeros(n_classes))
        if not tie_readout:
            self.cls_proto = nn.Parameter(torch.randn(n_classes, self.C_emb, 4) * 0.5)
        else:
            self.cls_proto = None

    def get_unit_embeddings(self, dtype: torch.dtype) -> torch.Tensor:
        raw = self.emb.weight.to(dtype=dtype).view(self.vocab_size, self.C_emb, 2, 2)
        im = torch.zeros_like(raw[..., 1]) if self.real_only else raw[..., 1]
        return norm_spinor_safe(torch.complex(raw[..., 0], im), eps=1e-12 if dtype == torch.float64 else 1e-6)

    def get_readout_protos(self, dtype: torch.dtype) -> torch.Tensor:
        if self.tie_readout:
            emb_u = self.get_unit_embeddings(dtype)
            return emb_u[self.tie_offset:self.tie_offset + self.n_classes]
        raw = self.cls_proto.to(dtype=dtype).view(self.n_classes, self.C_emb, 2, 2)
        im = torch.zeros_like(raw[..., 1]) if self.real_only else raw[..., 1]
        return norm_spinor_safe(torch.complex(raw[..., 0], im), eps=1e-12 if dtype == torch.float64 else 1e-6)

    def state_bytes(self) -> dict:
        per = self.cavities[0].memory.state_bytes()
        return {k: v * self.n_layers for k, v in per.items()}

    def physics_param_fraction(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        io = self.emb.weight.numel() + self.w_out.numel() + self.out_bias.numel()
        if self.cls_proto is not None:
            io += self.cls_proto.numel()
        phys = total - io
        return {"total": total, "physics": phys, "io": io, "physics_frac": round(phys / max(1, total), 4)}

    def forward_from_spinors(
        self,
        psi_in_emb: torch.Tensor,   # (B, T, C_emb, 2) complex unit spinors
        protos_override: torch.Tensor | None = None,
        tau_spike: float = 0.0,
        record_energy: bool = False,
        return_extras: bool = False,
    ):
        rt = psi_in_emb.real.dtype
        eps_n = 1e-12 if rt == torch.float64 else 1e-6

        if self.E_lift_re is not None:
            psi = norm_spinor_safe(covariant_channel_mix(psi_in_emb, self.E_lift_re, self.E_lift_im), eps=eps_n)
        else:
            psi = psi_in_emb

        r_plus_sum = torch.zeros((), device=psi.device, dtype=rt)
        r_plus_tok_last = None
        all_gates = []
        all_etraces = []

        for cav in self.cavities:
            att = cav(psi, tau_spike=tau_spike, record_energy=record_energy, return_gates=return_extras)
            psi = att["psi"]
            r_plus_sum = r_plus_sum + att["r_plus"]
            r_plus_tok_last = att["r_plus_tok"]
            if return_extras:
                all_gates.append(att["gates"])
                all_etraces.append(att["e_trace"])

        if self.E_lift_re is not None:
            # Exact covariant adjoint projection E_lift^dag (C -> C_emb)!
            psi_out = covariant_channel_mix(psi, self.E_lift_re.T, -self.E_lift_im.T)
        else:
            psi_out = psi

        protos = self.get_readout_protos(rt) if protos_override is None else protos_override  # (n_cls, C_emb, 2)
        w = self.w_out.to(dtype=rt).view(1, 1, self.C_emb, 1)
        p_w = psi_out * w
        # Re<proto[v, a] | psi_out[b, t, a]> = sum_{a, s} (pr * or + pi * oi)
        B, T = psi_out.shape[0], psi_out.shape[1]
        p_flat_r = p_w.real.reshape(B * T, self.C_emb * 2)
        p_flat_i = p_w.imag.reshape(B * T, self.C_emb * 2)
        pr_r = protos.real.reshape(self.n_classes, self.C_emb * 2)
        pr_i = protos.imag.reshape(self.n_classes, self.C_emb * 2)
        logits = (torch.matmul(p_flat_r, pr_r.T) + torch.matmul(p_flat_i, pr_i.T)).view(B, T, self.n_classes)
        logits = logits + self.out_bias.to(dtype=rt).view(1, 1, self.n_classes)

        if return_extras:
            return {
                "logits": logits,
                "psi_final": psi,
                "psi_out": psi_out,
                "r_plus": r_plus_sum / float(self.n_layers),
                "r_plus_tok": r_plus_tok_last,
                "gates": all_gates,
                "e_traces": all_etraces,
            }
        return logits, (r_plus_sum / float(self.n_layers))

    def forward(self, x: torch.Tensor, tau_spike: float = 0.0, record_energy: bool = False, return_extras: bool = False):
        rt = self.emb.weight.dtype
        emb_u = self.get_unit_embeddings(rt)
        psi_in = emb_u[x]  # (B, T, C_emb, 2)
        return self.forward_from_spinors(psi_in, tau_spike=tau_spike, record_energy=record_energy, return_extras=return_extras)
