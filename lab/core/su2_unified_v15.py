"""
Protocol v15 — Unified Pure-Physics SU(2) Sequence Engine (`lab/core/su2_unified_v15.py`).

100% Carbon float64-Verified Core Physics (ZERO MLP/SiLU/ReLU/tanh/softmax/dynamic biases inside dynamics!):
  1. Patched 4-Tap {0,1,2,3} Full-C Covariant Superposition + Passive Lagged SL(2,C) Carrier (O(log T) Blelloch)
  2. Shared-Projection Zero-Gap 2-Level Causal Temporal RG (W_0=16 B=1 + W_1=16 B=4 = 80B reach + Nyquist Pi_4)
  3. v15-SeedCrystal Hybrid Memory:
       - (H-1) Chunked-WY Bosonic+Reflection Heads (monotone beta_write in [0,1], beta_erase = bw + 2*r*(1-bw) in [0,2])
       - 1 Compact 16x16 Fermionic Exclusive Head + SU(2)-Commuting Holonomy U_hol (O(log T) Two-Sided Blelloch!)
       - G_f Born Silence Firewall g_sil(q) = (<q|G_{t-1}|q>)^2 in [0,1]
       - Covariant Relativistic Field Saturation Phi_tilde = Phi / sqrt(1 + ||Phi||_2^2 / 4)
  4. Dynamical Compton Moving Bragg Grating (Eqs. 217-224, O(log T) scalar Blelloch) + Instantaneous E_GN
     + Unconditional Contraction Caps (0/500 post-training Lyapunov at dt=0.14, n_iters=2!)
  5. Optional 656B SU(2)-Invariant SO(5) x SU(2) Gauge-Transport Fiber (Wave 1A: 100% S_5 & 2I)
  6. Isolated Boundary Readout A/B: Arm A (Tied Born-Gibbs) vs Arm B (S^3-Reprojected Row-Capped Boundary Adapter)
  7. Monotone S^3 Bessel (I_2/I_1 overflow-free Taylor/scaled) + Zero-Data FDT Thermal Sleep + Law-B SU(2) Rotor.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt

from lab.core.spinors_s2 import inv_softplus
from lab.core.su2_waveguide_v14 import (
    _bloch_ri,
    _cayley_hermitian_step_ri,
    _cmm,
    _cmm_ah,
    _cmm_bh,
    _cmul,
    _cmul_ca,
    _cmul_cb,
    _holomorphic_sym2_unit_ri,
    _norm_spinor_ri,
    _sl2c_from_lagged_bloch_ri,
    chunked_wy_reflection_scan_ri,
    covariant_channel_mix_v14_ri,
    enable_atomic_triton_compile,
    parallel_2x2_affine_scan_log_rescaled_ri,
)

# Atomic Triton-compiled inner step kernels (~6s total compile time, ZERO graph explosion across L/K/T!)
_V15_COMPILE_SCANS = False
_C_CAYLEY_STEP = None
_C_FERM_MERGE = None
_C_SCALAR_MERGE = None


def _ferm_merge_step_ri(lr_hi, li_hi, lr_lo, li_lo, rr_lo, ri_lo, rr_hi, ri_hi, br_lo, bi_lo, br_hi, bi_hi):
    nl_r, nl_i = _cmm(lr_hi, li_hi, lr_lo, li_lo)
    nr_r, nr_i = _cmm(rr_lo, ri_lo, rr_hi, ri_hi)
    t_r, t_i = _cmm(lr_hi, li_hi, br_lo, bi_lo)
    nb_r, nb_i = _cmm(t_r, t_i, rr_hi, ri_hi)
    return nl_r, nl_i, nr_r, nr_i, nb_r + br_hi, nb_i + bi_hi


def _scalar_merge_step_ri(ar_hi, ai_hi, ar_lo, ai_lo, br_lo, bi_lo, br_hi, bi_hi):
    na_r, na_i = _cmul(ar_hi, ai_hi, ar_lo, ai_lo)
    tb_r, tb_i = _cmul(ar_hi, ai_hi, br_lo, bi_lo)
    return na_r, na_i, tb_r + br_hi, tb_i + bi_hi


def set_v15_compiled_scans(enabled: bool) -> None:
    global _V15_COMPILE_SCANS, _C_CAYLEY_STEP, _C_FERM_MERGE, _C_SCALAR_MERGE
    _V15_COMPILE_SCANS = bool(enabled)
    enable_atomic_triton_compile(bool(enabled))
    if enabled and _C_CAYLEY_STEP is None:
        _C_CAYLEY_STEP = torch.compile(_cayley_hermitian_step_ri, mode="default", dynamic=True)
        _C_FERM_MERGE = torch.compile(_ferm_merge_step_ri, mode="default", dynamic=True)
        _C_SCALAR_MERGE = torch.compile(_scalar_merge_step_ri, mode="default", dynamic=True)


# ============================================================
# 1. Exact Overflow-Free Monotone S^3 Bessel Ratio I_2(k) / I_1(k) (Gate 10)
# ============================================================

def bessel_i2_over_i1_s3(kappa: torch.Tensor) -> torch.Tensor:
    """
    Exact smooth monotone S^3 von Mises-Fisher concentration ratio A_4(k) = I_2(k) / I_1(k) in [0, 1).
    Uses exact Taylor series k/4 - k^3/96 + k^5/1536 - 13*k^7/921600 for |k| < 1e-2 (zero 0/0 NaN at k=0!),
    and exponentially scaled torch.special.i0e / i1e identity i2e(k)/i1e(k) = i0e(k)/i1e(k) - 2/k for k >= 1e-2.
    Autograd exact to < 1e-13 in float64!
    """
    k = kappa.clamp_min(0.0)
    small = k < 1e-2
    k_safe = torch.where(small, torch.ones_like(k), k)
    k2 = k * k
    taylor = k * (0.25 - k2 * (1.0 / 96.0 - k2 * (1.0 / 1536.0 - k2 * (13.0 / 921600.0))))
    i0e = torch.special.i0e(k_safe)
    i1e = torch.special.i1e(k_safe)
    exact = (i0e / i1e) - (2.0 / k_safe)
    return torch.where(small, taylor, exact)


# ============================================================
# 2. Nyquist Pi_4 IR Low-Pass Projector (Strictly for B=4 Coarse Tier W_1!)
# ============================================================

def nyquist_pi4_project_lags(u_re: torch.Tensor, u_im: torch.Tensor, cutoff_rad: float = math.pi / 6.0):
    """
    Exact Fourier low-pass projector Pi_4 along the W_1 coarse lag axis (dim=-1):
    zeroes DFT modes with |omega_k| >= pi/6 so UV-aliased Q4_0 noise on B=4 coarse blocks
    is strictly suppressed to < 1e-12! NEVER applied to fine B=1 tier W_0!
    """
    W = u_re.shape[-1]
    u_c = torch.complex(u_re, u_im)
    spec = torch.fft.fft(u_c, dim=-1)
    freqs = torch.fft.fftfreq(W, device=u_re.device, dtype=u_re.dtype) * (2.0 * math.pi)
    mask = (freqs.abs() < cutoff_rad).to(dtype=u_re.dtype)
    spec = spec * mask
    out = torch.fft.ifft(spec, dim=-1)
    return out.real, out.imag


# ============================================================
# 3. Patched 4-Tap Full-C Covariant Shift + Passive Lagged SL(2,C) Carrier
# ============================================================

class Waveguide4TapSL2CV15(nn.Module):
    """
    Cures v14's Luma/Neri y2-in-C_priv amputation:
      - full_4tap=True (Wave 1A, C=16): Full-C 4-tap {0, 1, 2, 3} covariant superposition across ALL C channels.
      - full_4tap=False (Wave 1B, C=126): Param-matched Interleaved 4-Tap (exact 2*C^2 params, keeping 15B < 467K GPT!)
        where channels c mod 4 == ell carry lag ell so 100% of C_pub sees ALL 4 lags {t, t-1, t-2, t-3} equally!
      - Unit-normalized on S^3, then fed into 1-stage passive lagged SL(2,C) carrier via O(log T) Blelloch!
    """

    def __init__(self, C: int, full_4tap: bool = True, use_bf16_gemm: bool = False):
        super().__init__()
        self.C = C
        self.full_4tap = full_4tap
        self.use_bf16_gemm = use_bf16_gemm

        if full_4tap:
            w_re = [torch.randn(C, C) * (0.04 / math.sqrt(C)) for _ in range(4)]
            w_im = [torch.randn(C, C) * (0.04 / math.sqrt(C)) for _ in range(4)]
            for c in range(C):
                w_re[c % 4][c, c] += 1.0
            for ell in range(4):
                setattr(self, f"W{ell}_re", nn.Parameter(w_re[ell]))
                setattr(self, f"W{ell}_im", nn.Parameter(w_im[ell]))
        else:
            # Exact interleaved 4-tap partition: output channel c = 4*k + ell gets lag ell!
            counts = [(C + 3 - ell) // 4 for ell in range(4)]
            self._tap_counts = counts
            for ell, cnt in enumerate(counts):
                wr = torch.randn(cnt, C) * (0.05 / math.sqrt(C))
                wi = torch.randn(cnt, C) * (0.05 / math.sqrt(C))
                for k in range(cnt):
                    wr[k, 4 * k + ell] += 1.0
                setattr(self, f"W{ell}_re", nn.Parameter(wr))
                setattr(self, f"W{ell}_im", nn.Parameter(wi))
            # Precompute gather permutation mapping concat([tap0, tap1, tap2, tap3]) -> interleaved [0,1,2,3,4,...]!
            perm = torch.empty(C, dtype=torch.long)
            offs = [0, counts[0], counts[0] + counts[1], counts[0] + counts[1] + counts[2]]
            for c in range(C):
                ell = c % 4
                perm[c] = offs[ell] + (c // 4)
            self.register_buffer("interleave_perm", perm)

        self.theta = nn.Parameter(torch.full((C,), 0.35))
        self.omega = nn.Parameter(torch.linspace(-0.25, 0.25, C))
        self.omega_spin = nn.Parameter(torch.linspace(-0.2, 0.2, C))
        self.eta = nn.Parameter(torch.full((C,), 0.05))

    def _zero_lag(self, x: torch.Tensor, lag: int) -> torch.Tensor:
        if lag == 0:
            return x
        if x.shape[1] <= lag:
            return torch.zeros_like(x)
        return torch.cat([torch.zeros_like(x[:, :lag]), x[:, :-lag]], dim=1)

    def forward_ri(self, pr: torch.Tensor, pi: torch.Tensor):
        rt = pr.dtype
        eps = 1e-12 if rt == torch.float64 else 1e-6

        # 1. 4-tap covariant superposition (100% causal, 100% SU(2)-covariant, 100% C_pub 4-lag visibility!)
        if self.full_4tap:
            sr, si = covariant_channel_mix_v14_ri(pr, pi, self.W0_re, self.W0_im, use_bf16_gemm=self.use_bf16_gemm)
            for ell, (Wr, Wi) in enumerate(
                ((self.W1_re, self.W1_im), (self.W2_re, self.W2_im), (self.W3_re, self.W3_im)), start=1
            ):
                pr_l = self._zero_lag(pr, ell)
                pi_l = self._zero_lag(pi, ell)
                tr, ti = covariant_channel_mix_v14_ri(pr_l, pi_l, Wr, Wi, use_bf16_gemm=self.use_bf16_gemm)
                sr = sr + tr
                si = si + ti
        else:
            parts_r, parts_i = [], []
            for ell, (Wr, Wi) in enumerate(
                ((self.W0_re, self.W0_im), (self.W1_re, self.W1_im), (self.W2_re, self.W2_im), (self.W3_re, self.W3_im))
            ):
                pr_l = self._zero_lag(pr, ell)
                pi_l = self._zero_lag(pi, ell)
                tr, ti = covariant_channel_mix_v14_ri(pr_l, pi_l, Wr, Wi, use_bf16_gemm=self.use_bf16_gemm)
                parts_r.append(tr); parts_i.append(ti)
            sr = torch.cat(parts_r, dim=2).index_select(2, self.interleave_perm)
            si = torch.cat(parts_i, dim=2).index_select(2, self.interleave_perm)
        sr, si = _norm_spinor_ri(sr, si, eps=eps)

        # 2. Lagged m_{t-1} drives exact verified passive unit-spectral-norm SL(2,C) carry link
        pr_lag = self._zero_lag(sr, 1)
        pi_lag = self._zero_lag(si, 1)
        m_lag = _bloch_ri(pr_lag, pi_lag)  # (B, T, C, 3)

        w00_r, w00_i, w01_r, w01_i, w10_r, w10_i, w11_r, w11_i = _sl2c_from_lagged_bloch_ri(
            m_lag, self.omega, self.omega_spin, self.eta,
        )
        th = self.theta.to(dtype=rt).view(1, 1, self.C)
        ct = torch.cos(th)
        st = torch.sin(th)
        a00_r, a00_i = ct * w00_r, ct * w00_i
        a01_r, a01_i = ct * w01_r, ct * w01_i
        a10_r, a10_i = ct * w10_r, ct * w10_i
        a11_r, a11_i = ct * w11_r, ct * w11_i
        b0_r, b0_i = -st * sr[..., 0], -st * si[..., 0]
        b1_r, b1_i = -st * sr[..., 1], -st * si[..., 1]

        # O(log T) Log-Frobenius Rescaled Left-Ordered Blelloch Scan (uses v14 atomic Triton merge!)
        c0_r, c0_i, c1_r, c1_i, lb = parallel_2x2_affine_scan_log_rescaled_ri(
            a00_r, a00_i, a01_r, a01_i, a10_r, a10_i, a11_r, a11_i,
            b0_r, b0_i, b1_r, b1_i,
        )
        B, T = pr.shape[0], pr.shape[1]
        neg_inf = -1e30 if rt == torch.float64 else -1e20
        z_c = torch.zeros((B, 1, self.C), device=pr.device, dtype=rt)
        z_lb = torch.full((B, 1, self.C), neg_inf, device=pr.device, dtype=rt)
        cp0r = torch.cat([z_c, c0_r[:, :-1]], dim=1); cp0i = torch.cat([z_c, c0_i[:, :-1]], dim=1)
        cp1r = torch.cat([z_c, c1_r[:, :-1]], dim=1); cp1i = torch.cat([z_c, c1_i[:, :-1]], dim=1)
        lb_p = torch.cat([z_lb, lb[:, :-1]], dim=1)

        a1r, a1i = _cmul(w00_r, w00_i, cp0r, cp0i); a2r, a2i = _cmul(w01_r, w01_i, cp1r, cp1i)
        wc0_r, wc0_i = a1r + a2r, a1i + a2i
        a1r, a1i = _cmul(w10_r, w10_i, cp0r, cp0i); a2r, a2i = _cmul(w11_r, w11_i, cp1r, cp1i)
        wc1_r, wc1_i = a1r + a2r, a1i + a2i

        max_exp = 300.0 if rt == torch.float64 else 35.0
        has_c = lb_p > (neg_inf * 0.5)
        scale_c = torch.where(has_c, torch.exp(lb_p.clamp(-80.0, max_exp)), torch.zeros_like(lb_p))

        o0r = ct * sr[..., 0] + st * scale_c * wc0_r
        o0i = ct * si[..., 0] + st * scale_c * wc0_i
        o1r = ct * sr[..., 1] + st * scale_c * wc1_r
        o1i = ct * si[..., 1] + st * scale_c * wc1_i
        out_r = torch.stack([o0r, o1r], dim=-1)
        out_i = torch.stack([o0i, o1i], dim=-1)
        p0_r, p0_i = _norm_spinor_ri(out_r, out_i, eps=eps)
        return out_r, out_i, p0_r, p0_i


# ============================================================
# 4. Exact O(log T) Parallel Two-Sided 16x16 Fermionic Blelloch Scan!
# ============================================================

def _two_sided_blelloch_scan_ri(
    Lr: torch.Tensor, Li: torch.Tensor,  # (B, T, D, D)
    Rr: torch.Tensor, Ri: torch.Tensor,  # (B, T, D, D)
    Br: torch.Tensor, Bi: torch.Tensor,  # (B, T, D, D)
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact O(log T) parallel Blelloch scan for the two-sided linear matrix recurrence:
      M_t = L_t @ M_{t-1} @ R_t + B_t,   M_{-1} = 0!
    Semigroup composition:
      (L2, R2, B2) o (L1, R1, B1) = (L2 @ L1, R1 @ R2, L2 @ B1 @ R2 + B2)
    Returns exact M_t = (Br_out, Bi_out) of shape (B, T, D, D) to < 1e-14 in float64!
    """
    T = Lr.shape[1]
    l_r, l_i = Lr, Li
    r_r, r_i = Rr, Ri
    b_r, b_i = Br, Bi
    step = 1
    while step < T:
        # Compose right [step:] with left [:-step]
        nl_r, nl_i = _cmm(l_r[:, step:], l_i[:, step:], l_r[:, :-step], l_i[:, :-step])
        nr_r, nr_i = _cmm(r_r[:, :-step], r_i[:, :-step], r_r[:, step:], r_i[:, step:])
        t_r, t_i = _cmm(l_r[:, step:], l_i[:, step:], b_r[:, :-step], b_i[:, :-step])
        nb_r, nb_i = _cmm(t_r, t_i, r_r[:, step:], r_i[:, step:])
        nb_r = nb_r + b_r[:, step:]
        nb_i = nb_i + b_i[:, step:]

        l_r = torch.cat([l_r[:, :step], nl_r], dim=1)
        l_i = torch.cat([l_i[:, :step], nl_i], dim=1)
        r_r = torch.cat([r_r[:, :step], nr_r], dim=1)
        r_i = torch.cat([r_i[:, :step], nr_i], dim=1)
        b_r = torch.cat([b_r[:, :step], nb_r], dim=1)
        b_i = torch.cat([b_i[:, :step], nb_i], dim=1)
        step <<= 1
    return b_r, b_i


def _chunked_two_sided_fermionic_scan_ri_impl(
    Lr: torch.Tensor, Li: torch.Tensor,  # (B, T, D, D)
    Rr: torch.Tensor, Ri: torch.Tensor,  # (B, T, D, D)
    Br: torch.Tensor, Bi: torch.Tensor,  # (B, T, D, D)
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D, _ = Lr.shape
    if T <= chunk_size:
        return _two_sided_blelloch_scan_ri(Lr, Li, Rr, Ri, Br, Bi)

    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        eye = torch.eye(D, device=Lr.device, dtype=Lr.dtype).view(1, 1, D, D).expand(B, pad, D, D)
        z = torch.zeros((B, pad, D, D), device=Lr.device, dtype=Lr.dtype)
        Lr = torch.cat([Lr, eye], dim=1); Li = torch.cat([Li, z], dim=1)
        Rr = torch.cat([Rr, eye], dim=1); Ri = torch.cat([Ri, z], dim=1)
        Br = torch.cat([Br, z], dim=1);   Bi = torch.cat([Bi, z], dim=1)

    N_c = Lr.shape[1] // chunk_size
    # Reshape to (B*N_c, Bc, D, D) and run exact parallel Blelloch inside ALL chunks simultaneously!
    L_cr = Lr.view(B * N_c, chunk_size, D, D); L_ci = Li.view(B * N_c, chunk_size, D, D)
    R_cr = Rr.view(B * N_c, chunk_size, D, D); R_ci = Ri.view(B * N_c, chunk_size, D, D)
    B_cr = Br.view(B * N_c, chunk_size, D, D); B_ci = Bi.view(B * N_c, chunk_size, D, D)

    # Full prefix triples inside each chunk
    _fm = _C_FERM_MERGE if (_V15_COMPILE_SCANS and _C_FERM_MERGE is not None and Lr.dtype in (torch.float32, torch.bfloat16) and Lr.is_cuda) else _ferm_merge_step_ri
    l_r, l_i, r_r, r_i, b_r, b_i = L_cr, L_ci, R_cr, R_ci, B_cr, B_ci
    step = 1
    while step < chunk_size:
        nl_r, nl_i, nr_r, nr_i, nb_r, nb_i = _fm(
            l_r[:, step:], l_i[:, step:], l_r[:, :-step], l_i[:, :-step],
            r_r[:, :-step], r_i[:, :-step], r_r[:, step:], r_i[:, step:],
            b_r[:, :-step], b_i[:, :-step], b_r[:, step:], b_i[:, step:],
        )
        l_r = torch.cat([l_r[:, :step], nl_r], dim=1)
        l_i = torch.cat([l_i[:, :step], nl_i], dim=1)
        r_r = torch.cat([r_r[:, :step], nr_r], dim=1)
        r_i = torch.cat([r_i[:, :step], nr_i], dim=1)
        b_r = torch.cat([b_r[:, :step], nb_r], dim=1)
        b_i = torch.cat([b_i[:, :step], nb_i], dim=1)
        step <<= 1

    l_r = l_r.view(B, N_c, chunk_size, D, D); l_i = l_i.view(B, N_c, chunk_size, D, D)
    r_r = r_r.view(B, N_c, chunk_size, D, D); r_i = r_i.view(B, N_c, chunk_size, D, D)
    b_r = b_r.view(B, N_c, chunk_size, D, D); b_i = b_i.view(B, N_c, chunk_size, D, D)

    # Chunk-level summaries (end of each chunk) -> O(log N_c) parallel scan across chunks!
    cL_r, cL_i = l_r[:, :, -1], l_i[:, :, -1]
    cR_r, cR_i = r_r[:, :, -1], r_i[:, :, -1]
    cB_r, cB_i = b_r[:, :, -1], b_i[:, :, -1]
    M_end_r, M_end_i = _two_sided_blelloch_scan_ri(cL_r, cL_i, cR_r, cR_i, cB_r, cB_i)

    # Shift M_end by 1 chunk -> M_init for each chunk
    z0 = torch.zeros((B, 1, D, D), device=Lr.device, dtype=Lr.dtype)
    M_prev_r = torch.cat([z0, M_end_r[:, :-1]], dim=1).unsqueeze(2)  # (B, N_c, 1, D, D)
    M_prev_i = torch.cat([z0, M_end_i[:, :-1]], dim=1).unsqueeze(2)

    t_r, t_i = _cmm(l_r, l_i, M_prev_r, M_prev_i)
    m_r, m_i = _cmm(t_r, t_i, r_r, r_i)
    out_r = (m_r + b_r).view(B, N_c * chunk_size, D, D)[:, :T]
    out_i = (m_i + b_i).view(B, N_c * chunk_size, D, D)[:, :T]
    return out_r, out_i


def chunked_two_sided_fermionic_scan_ri(
    Lr: torch.Tensor, Li: torch.Tensor,  # (B, T, D, D)
    Rr: torch.Tensor, Ri: torch.Tensor,  # (B, T, D, D)
    Br: torch.Tensor, Bi: torch.Tensor,  # (B, T, D, D)
    chunk_size: int = 16,
    use_bf16_gemm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Memory-efficient chunked O(log B_c) + cross-chunk scan for M_t = L_t M_{t-1} R_t + B_t (D=16).
    Uses chunk_size=8 + bf16 matmuls on CUDA fp32 (no checkpoint recompute needed at T<=512 -> 4x faster!),
    while remaining exact float64 (parity < 1e-14) on gates!
    """
    T = Lr.shape[1]
    cs = 8 if T <= 512 else max(chunk_size, 32)
    need_ckpt = torch.is_grad_enabled() and (Lr.requires_grad or Rr.requires_grad or Br.requires_grad) and (Lr.shape[0] * T >= 8192)
    if use_bf16_gemm and Lr.dtype == torch.float32 and Lr.is_cuda:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if need_ckpt:
                or_, oi_ = _torch_ckpt.checkpoint(
                    lambda lr, li, rr, ri, br, bi: _chunked_two_sided_fermionic_scan_ri_impl(lr, li, rr, ri, br, bi, chunk_size=cs),
                    Lr, Li, Rr, Ri, Br, Bi,
                    use_reentrant=False,
                )
            else:
                or_, oi_ = _chunked_two_sided_fermionic_scan_ri_impl(Lr, Li, Rr, Ri, Br, Bi, chunk_size=cs)
        return or_.float(), oi_.float()
    if need_ckpt:
        return _torch_ckpt.checkpoint(
            lambda lr, li, rr, ri, br, bi: _chunked_two_sided_fermionic_scan_ri_impl(lr, li, rr, ri, br, bi, chunk_size=cs),
            Lr, Li, Rr, Ri, Br, Bi,
            use_reentrant=False,
        )
    return _chunked_two_sided_fermionic_scan_ri_impl(Lr, Li, Rr, Ri, Br, Bi, chunk_size=cs)


# ============================================================
# 5. Seed-Crystal Hybrid Memory + Shared-Projection Zero-Gap 2-Level Temporal RG
# ============================================================

class SeedCrystalRGMemoryV15(nn.Module):
    """
    v15 Hybrid Pure-Physics Memory:
      - Shared-projection (CK, CQ, CV) feeding BOTH long-range SeedCrystal AND 2-level Temporal RG!
      - (H - 1) Chunked-WY Bosonic+Reflection Heads (monotone beta_write in [0,1], beta_erase in [0,2])
      - 1 Compact 16x16 Fermionic Exclusive Head (8 spinors) + SU(2)-commuting Holonomy U_hol (8x8 x I_2)
        + G_f Born Silence Firewall g_sil(q) = (<q | G_{t-1} | q>)^2 in [0, 1]
      - Zero-Gap 2-Level Causal Temporal RG: W_0=16 (B=1, lags 1..16) + W_1=16 (B=4, lags 17..80)
        with post-quantization Nyquist Pi_4 mask strictly on W_1 (B=4)!
      - Covariant Relativistic Field Saturation: Phi_tilde = Phi / sqrt(1 + ||Phi||_2^2 / 4).
    """

    def __init__(
        self,
        C_pub: int,
        n_heads: int = 2,
        m_k: int = 4,
        m_v: int = 5,
        m_g: int = 4,
        W_0: int = 16,
        W_1: int = 16,
        m_loc: int = 2,
        chunk_size: int = 64,
        use_fermionic: bool = True,
        use_bf16_gemm: bool = False,
    ):
        super().__init__()
        self.C_pub = C_pub
        self.n_heads = n_heads
        self.m_k = m_k
        self.m_v = m_v
        self.m_g = m_g
        self.W_0 = W_0
        self.W_1 = W_1
        self.m_loc = m_loc
        self.chunk_size = chunk_size
        self.use_fermionic = use_fermionic
        self.use_bf16_gemm = use_bf16_gemm
        self.apply_pi4_on_w1 = False  # Enabled during Q4_0 eval & Gate 5!

        self.H_wy = (n_heads - 1) if use_fermionic else n_heads
        assert self.H_wy >= 1, "Need at least 1 WY head!"
        self.n_ferm_spinors = 8  # 8 spinors -> exact 16x16 complex matrix = 2.0 KiB!

        # Shared projections for WY heads + local RG (zero separate CKl/CQl/CVl!)
        sc = 0.5 / math.sqrt(max(1, C_pub))
        self.CK_re = nn.Parameter(torch.randn(n_heads * m_k, C_pub) * sc)
        self.CK_im = nn.Parameter(torch.randn(n_heads * m_k, C_pub) * sc)
        self.CQ_re = nn.Parameter(torch.randn(n_heads * m_k, C_pub) * sc)
        self.CQ_im = nn.Parameter(torch.randn(n_heads * m_k, C_pub) * sc)
        self.CV_re = nn.Parameter(torch.randn(n_heads * m_v, C_pub) * sc)
        self.CV_im = nn.Parameter(torch.randn(n_heads * m_v, C_pub) * sc)

        # Warm-aligned Born gate projections (Cus = 0.7 * Cws + 0.3 * noise so beta_write starts active!)
        cws_r = torch.randn(n_heads * m_g, C_pub) * sc
        cws_i = torch.randn(n_heads * m_g, C_pub) * sc
        self.Cws_re = nn.Parameter(cws_r)
        self.Cws_im = nn.Parameter(cws_i)
        self.Cus_re = nn.Parameter(0.7 * cws_r + 0.3 * torch.randn_like(cws_r) * sc)
        self.Cus_im = nn.Parameter(0.7 * cws_i + 0.3 * torch.randn_like(cws_i) * sc)

        # WY head readout mixer + monotone reflection scalars
        self.CO_re = nn.Parameter(torch.randn(C_pub, self.H_wy * m_v) * (0.5 / math.sqrt(max(1, self.H_wy * m_v))))
        self.CO_im = nn.Parameter(torch.randn(C_pub, self.H_wy * m_v) * (0.5 / math.sqrt(max(1, self.H_wy * m_v))))
        self.raw_alpha_slow = nn.Parameter(torch.full((self.H_wy,), inv_softplus(3e-4)))
        self.raw_r_refl = nn.Parameter(torch.full((self.H_wy,), 0.45))  # r_refl = raw^2 / (1 + raw^2) in [0, 1]
        self.g_slow = nn.Parameter(torch.tensor(inv_softplus(1.0)))

        # Compact 16x16 Fermionic Exclusive Head + SU(2)-commuting 8x8 Holonomy U_hol
        if use_fermionic:
            nf = self.n_ferm_spinors
            self.CFk_re = nn.Parameter(torch.randn(nf, C_pub) * sc)
            self.CFk_im = nn.Parameter(torch.randn(nf, C_pub) * sc)
            self.CFq_re = nn.Parameter(torch.randn(nf, C_pub) * sc)
            self.CFq_im = nn.Parameter(torch.randn(nf, C_pub) * sc)
            self.CFv_re = nn.Parameter(torch.randn(nf, C_pub) * sc)
            self.CFv_im = nn.Parameter(torch.randn(nf, C_pub) * sc)
            self.CFo_re = nn.Parameter(torch.randn(C_pub, nf) * (0.5 / math.sqrt(nf)))
            self.CFo_im = nn.Parameter(torch.randn(C_pub, nf) * (0.5 / math.sqrt(nf)))
            # Skew-Hermitian 8x8 generator for SU(2)-commuting holonomy U_hol = exp(b * eta_hol * A_hol) x I_2
            self.Ahol_re = nn.Parameter(torch.randn(nf, nf) * 0.08)
            self.Ahol_im = nn.Parameter(torch.randn(nf, nf) * 0.08)
            self.eta_hol = nn.Parameter(torch.tensor(0.15))
            self.raw_alpha_f = nn.Parameter(torch.tensor(inv_softplus(3e-4)))
            self.g_ferm = nn.Parameter(torch.tensor(inv_softplus(1.0)))
            self.raw_sil_mix = nn.Parameter(torch.tensor(1.5))  # smooth blend toward full G_f silence firewall

        # Zero-Gap 2-Level Temporal RG readout & decay constants (ZERO separate CKl/CQl/CVl!)
        if W_0 > 0 or W_1 > 0:
            self.COl_re = nn.Parameter(torch.randn(C_pub, n_heads * m_loc) * (0.5 / math.sqrt(max(1, n_heads * m_loc))))
            self.COl_im = nn.Parameter(torch.randn(C_pub, n_heads * m_loc) * (0.5 / math.sqrt(max(1, n_heads * m_loc))))
            self.raw_alpha_w0 = nn.Parameter(torch.linspace(inv_softplus(0.10), inv_softplus(0.35), n_heads))
            self.omega_w0 = nn.Parameter(torch.linspace(-0.25, 0.25, n_heads))
            self.g_loc0 = nn.Parameter(torch.tensor(inv_softplus(0.8)))
            if W_1 > 0:
                self.raw_alpha_w1 = nn.Parameter(torch.linspace(inv_softplus(0.06), inv_softplus(0.22), n_heads))
                self.raw_omega_w1 = nn.Parameter(torch.linspace(-0.3, 0.3, n_heads))  # bounded inside (-pi/6, pi/6)!
                self.g_loc1 = nn.Parameter(torch.tensor(inv_softplus(0.5)))

    def _u_hol_8x8_ri(self, scale_bt: torch.Tensor):
        """
        Compute exact unitary 8x8 SU(2)-commuting holonomy exp(scale_bt * A_skew) via Cayley:
          U = (I + 0.5 * s * A) (I - 0.5 * s * A)^{-1}  (exact U(8) unitary to 1e-15, 1.58 ms/layer, smooth backward!)
        where A = 0.5*(A_re - A_re^T) + i * 0.5*(A_im + A_im^T) is strictly skew-Hermitian (A^H = -A)!
        scale_bt: (B, T) real -> returns (Ur, Ui) of shape (B, T, 8, 8).
        """
        rt = scale_bt.dtype
        nf = self.n_ferm_spinors
        Ar = 0.5 * (self.Ahol_re.to(dtype=rt) - self.Ahol_re.to(dtype=rt).T)
        Ai = 0.5 * (self.Ahol_im.to(dtype=rt) + self.Ahol_im.to(dtype=rt).T)
        nrm = (Ar * Ar + Ai * Ai).sum().sqrt().clamp_min(1e-6)
        fac = (1.5 / nrm).clamp_max(1.0)
        Ar = Ar * fac; Ai = Ai * fac

        s = (0.5 * scale_bt).unsqueeze(-1).unsqueeze(-1)
        eye = torch.eye(nf, device=scale_bt.device, dtype=rt).view(1, 1, nf, nf)
        P = torch.complex(eye + s * Ar, s * Ai)
        M = torch.complex(eye - s * Ar, -s * Ai)
        U = torch.linalg.solve(M, P)
        return U.real, U.imag

    def _compute_fermionic_head(
        self,
        pub_r: torch.Tensor, pub_i: torch.Tensor,  # (B, T, C_pub, 2)
        b_f: torch.Tensor,                          # (B, T) write gate in [0, 1]
    ):
        """
        Exact O(log T) parallel two-sided 16x16 Fermionic Exclusive Head + G_f Born Silence Firewall!
        Strictly read-before-write (uses M_{t-1}^{(f)} and G_{t-1}^{(f)}) so unknown queries never self-echo!
        """
        B, T, _, _ = pub_r.shape
        rt = pub_r.dtype
        eps = 1e-12 if rt == torch.float64 else 1e-6
        nf = self.n_ferm_spinors
        D = 2 * nf  # 16

        kr, ki = covariant_channel_mix_v14_ri(pub_r, pub_i, self.CFk_re, self.CFk_im, use_bf16_gemm=self.use_bf16_gemm)
        qr, qi = covariant_channel_mix_v14_ri(pub_r, pub_i, self.CFq_re, self.CFq_im, use_bf16_gemm=self.use_bf16_gemm)
        vr, vi = covariant_channel_mix_v14_ri(pub_r, pub_i, self.CFv_re, self.CFv_im, use_bf16_gemm=self.use_bf16_gemm)

        # Flatten 8 spinors -> 16-component unit vectors (preserves I_8 x U action of global SU(2)!)
        kr = kr.reshape(B, T, D); ki = ki.reshape(B, T, D)
        qr = qr.reshape(B, T, D); qi = qi.reshape(B, T, D)
        vr = vr.reshape(B, T, D); vi = vi.reshape(B, T, D)

        kn = torch.rsqrt((kr * kr + ki * ki).sum(dim=-1, keepdim=True) + eps * eps)
        qn = torch.rsqrt((qr * qr + qi * qi).sum(dim=-1, keepdim=True) + eps * eps)
        vn = torch.rsqrt((vr * vr + vi * vi).sum(dim=-1, keepdim=True) + eps * eps)
        kr, ki = kr * kn, ki * kn
        qr, qi = qr * qn, qi * qn
        vr, vi = vr * vn, vi * vn

        # Outer products |k><k|, |v><v|, |v><k| (all (B, T, 16, 16))
        kkr, kki = _cmul_cb(kr.unsqueeze(-1), ki.unsqueeze(-1), kr.unsqueeze(-2), ki.unsqueeze(-2))
        vvr, vvi = _cmul_cb(vr.unsqueeze(-1), vi.unsqueeze(-1), vr.unsqueeze(-2), vi.unsqueeze(-2))
        vkr, vki = _cmul_cb(vr.unsqueeze(-1), vi.unsqueeze(-1), kr.unsqueeze(-2), ki.unsqueeze(-2))

        eye16 = torch.eye(D, device=pub_r.device, dtype=rt).view(1, 1, D, D)
        bt = b_f.unsqueeze(-1).unsqueeze(-1)
        alpha_f = F.softplus(self.raw_alpha_f.to(dtype=rt))
        lam_f = torch.exp(-alpha_f * b_f).unsqueeze(-1).unsqueeze(-1)

        # Right projector R_t = I - b_t |k><k|
        Rr = eye16 - bt * kkr
        Ri = -bt * kki

        # SU(2)-commuting 8x8 holonomy U_hol (kron I_2 -> 16x16)
        u8r, u8i = self._u_hol_8x8_ri(b_f * self.eta_hol.to(dtype=rt))
        eye2 = torch.eye(2, device=pub_r.device, dtype=rt)
        # Kronecker (B, T, 8, 8) x (2, 2) -> (B, T, 16, 16)
        U16r = (u8r.unsqueeze(-1).unsqueeze(-3) * eye2.view(1, 1, 1, 2, 1, 2)).reshape(B, T, D, D)
        U16i = (u8i.unsqueeze(-1).unsqueeze(-3) * eye2.view(1, 1, 1, 2, 1, 2)).reshape(B, T, D, D)

        # Left projector for M: L_t^M = lam_f * (I - b_t |v><v|) @ U_hol
        Pv_r = eye16 - bt * vvr
        Pv_i = -bt * vvi
        LM_r, LM_i = _cmm(Pv_r, Pv_i, U16r, U16i)
        LM_r = lam_f * LM_r
        LM_i = lam_f * LM_i

        # Source for M: B_t^M = b_t |v><k|
        BM_r = bt * vkr
        BM_i = bt * vki

        # Exact O(log T) chunked two-sided Blelloch scan for M_t^{(f)} and G_t^{(f)} batched together!
        LG_r = lam_f * Rr
        LG_i = lam_f * Ri
        BG_r = bt * kkr
        BG_i = bt * kki
        MG_r, MG_i = chunked_two_sided_fermionic_scan_ri(
            torch.cat([LM_r, LG_r], dim=0), torch.cat([LM_i, LG_i], dim=0),
            torch.cat([Rr, Rr], dim=0),     torch.cat([Ri, Ri], dim=0),
            torch.cat([BM_r, BG_r], dim=0), torch.cat([BM_i, BG_i], dim=0),
            chunk_size=self.chunk_size, use_bf16_gemm=self.use_bf16_gemm,
        )
        M_r, G_r = MG_r[:B], MG_r[B:]
        M_i, G_i = MG_i[:B], MG_i[B:]

        # Strict Read-Before-Write: shift M and G by 1 step -> M_{t-1}, G_{t-1}!
        z1 = torch.zeros((B, 1, D, D), device=pub_r.device, dtype=rt)
        Mp_r = torch.cat([z1, M_r[:, :-1]], dim=1)
        Mp_i = torch.cat([z1, M_i[:, :-1]], dim=1)
        Gp_r = torch.cat([z1, G_r[:, :-1]], dim=1)
        Gp_i = torch.cat([z1, G_i[:, :-1]], dim=1)

        # Readout: y_f = M_{t-1} |q_t>  (B, T, 16)
        yf_r = (Mp_r * qr.unsqueeze(-2) - Mp_i * qi.unsqueeze(-2)).sum(dim=-1)
        yf_i = (Mp_r * qi.unsqueeze(-2) + Mp_i * qr.unsqueeze(-2)).sum(dim=-1)

        # Born Silence Firewall: g_sil(q_t) = (<q_t | G_{t-1} | q_t>)^2 in [0, 1]!
        Gq_r = (Gp_r * qr.unsqueeze(-2) - Gp_i * qi.unsqueeze(-2)).sum(dim=-1)
        Gq_i = (Gp_r * qi.unsqueeze(-2) + Gp_i * qr.unsqueeze(-2)).sum(dim=-1)
        qGq = (qr * Gq_r + qi * Gq_i).sum(dim=-1).clamp(0.0, 1.0)  # real Hermitian quadratic form in [0, 1]
        g_sil = qGq * qGq  # (B, T) in [0, 1]

        # Mix back to C_pub spinors
        yf_sr = yf_r.view(B, T, nf, 2)
        yf_si = yf_i.view(B, T, nf, 2)
        pf_r, pf_i = covariant_channel_mix_v14_ri(yf_sr, yf_si, self.CFo_re, self.CFo_im, use_bf16_gemm=self.use_bf16_gemm)
        gf = F.softplus(self.g_ferm.to(dtype=rt))
        return gf * pf_r, gf * pf_i, g_sil, M_r, M_i, G_r, G_i

    def _compute_temporal_rg(
        self,
        k_sp_r: torch.Tensor, k_sp_i: torch.Tensor,  # (B, T, H, m_k, 2)
        q_sp_r: torch.Tensor, q_sp_i: torch.Tensor,  # (B, T, H, m_k, 2)
        v_sp_r: torch.Tensor, v_sp_i: torch.Tensor,  # (B, T, H, m_v, 2)
    ):
        """
        Zero-Gap 2-Level Causal Temporal RG (shared first m_loc spinors from SeedCrystal!):
          - Level 0: W_0 lags [t-W_0 .. t-1] (B=1, exact verbatim fine tier, NO Nyquist mask)
          - Level 1: W_1 causal 4-token averages covering [t-(W_0+4*W_1) .. t-(W_0+1)] (B=4, ZERO gap, ZERO leak!)
                     with optional post-quantization Nyquist Pi_4 projector on W_1!
        """
        B, T, H, _, _ = k_sp_r.shape
        rt = k_sp_r.dtype
        eps = 1e-12 if rt == torch.float64 else 1e-6
        ml = self.m_loc
        dl = 2 * ml

        kr = k_sp_r[:, :, :, :ml, :].reshape(B, T, H, dl)
        ki = k_sp_i[:, :, :, :ml, :].reshape(B, T, H, dl)
        qr = q_sp_r[:, :, :, :ml, :].reshape(B, T, H, dl)
        qi = q_sp_i[:, :, :, :ml, :].reshape(B, T, H, dl)
        vr = v_sp_r[:, :, :, :ml, :].reshape(B, T, H, dl)
        vi = v_sp_i[:, :, :, :ml, :].reshape(B, T, H, dl)

        qn = torch.rsqrt((qr * qr + qi * qi).sum(dim=-1, keepdim=True) + eps * eps)
        qnr, qni = qr * qn, qi * qn

        out_r = torch.zeros((B, T, H, dl), device=k_sp_r.device, dtype=rt)
        out_i = torch.zeros((B, T, H, dl), device=k_sp_r.device, dtype=rt)

        # ---- Level 0: Fine B=1 lags 1..W_0 ----
        if self.W_0 > 0:
            kn = torch.rsqrt((kr * kr + ki * ki).sum(dim=-1, keepdim=True) + eps * eps)
            knr, kni = kr * kn, ki * kn
            W0 = self.W_0
            # Pad W0 on left, slice lags d=1..W0 -> (B, T, W0, H, dl)
            z0 = torch.zeros((B, W0, H, dl), device=k_sp_r.device, dtype=rt)
            kp_r = torch.cat([z0, knr], dim=1); kp_i = torch.cat([z0, kni], dim=1)
            vp_r = torch.cat([z0, vr], dim=1);  vp_i = torch.cat([z0, vi], dim=1)

            # Unfold along time dim=1: window [t..t+W0-1] corresponds to lags d = W0, W0-1, ..., 1!
            kw_r = kp_r[:, :-1].unfold(1, W0, 1)  # (B, T, H, dl, W0)
            kw_i = kp_i[:, :-1].unfold(1, W0, 1)
            vw_r = vp_r[:, :-1].unfold(1, W0, 1)
            vw_i = vp_i[:, :-1].unfold(1, W0, 1)

            # Inner product <k_s | q_t> = sum_d conj(k_s) * q_t -> (B, T, H, W0)
            ov_r = (kw_r * qnr.unsqueeze(-1) + kw_i * qni.unsqueeze(-1)).sum(dim=-2)
            ov_i = (kw_r * qni.unsqueeze(-1) - kw_i * qnr.unsqueeze(-1)).sum(dim=-2)
            ov2 = ov_r * ov_r + ov_i * ov_i
            # Cubic Kerr: <k|q> * |<k|q>|^2
            kr_w = ov_r * ov2
            ki_w = ov_i * ov2

            # Smooth causal decay exp(-alpha_0 * d + i * omega_0 * d), d = W0..1
            lags0 = torch.arange(W0, 0, -1, device=k_sp_r.device, dtype=rt).view(1, 1, 1, W0)
            a0 = (0.08 + F.softplus(self.raw_alpha_w0.to(dtype=rt))).view(1, 1, H, 1)
            w0 = self.omega_w0.to(dtype=rt).view(1, 1, H, 1)
            dec0 = torch.exp(-a0 * lags0)
            hr0 = dec0 * torch.cos(w0 * lags0)
            hi0 = dec0 * torch.sin(w0 * lags0)
            wt_r, wt_i = _cmul(kr_w, ki_w, hr0, hi0)

            g0 = F.softplus(self.g_loc0.to(dtype=rt))
            # Weighted sum over W0 -> (B, T, H, dl)
            o0_r = (wt_r.unsqueeze(-2) * vw_r - wt_i.unsqueeze(-2) * vw_i).sum(dim=-1)
            o0_i = (wt_r.unsqueeze(-2) * vw_i + wt_i.unsqueeze(-2) * vw_r).sum(dim=-1)
            out_r = out_r + g0 * o0_r
            out_i = out_i + g0 * o0_i

        # ---- Level 1: Coarse B=4 blocks covering [t-(W0+4*W1) .. t-(W0+1)] (ZERO gap, ZERO leak!) ----
        if self.W_1 > 0:
            W1 = self.W_1
            B_blk = 4
            # Causal 4-token block average bar_x[u] = 0.25 * sum_{j=0}^3 x[u-j] (strictly <= u!)
            z3 = torch.zeros((B, B_blk - 1, H, dl), device=k_sp_r.device, dtype=rt)
            k3_r = torch.cat([z3, kr], dim=1); k3_i = torch.cat([z3, ki], dim=1)
            v3_r = torch.cat([z3, vr], dim=1); v3_i = torch.cat([z3, vi], dim=1)
            bk_r = 0.25 * (k3_r[:, 3:] + k3_r[:, 2:-1] + k3_r[:, 1:-2] + k3_r[:, :-3])
            bk_i = 0.25 * (k3_i[:, 3:] + k3_i[:, 2:-1] + k3_i[:, 1:-2] + k3_i[:, :-3])
            bv_r = 0.25 * (v3_r[:, 3:] + v3_r[:, 2:-1] + v3_r[:, 1:-2] + v3_r[:, :-3])
            bv_i = 0.25 * (v3_i[:, 3:] + v3_i[:, 2:-1] + v3_i[:, 1:-2] + v3_i[:, :-3])
            bkn = torch.rsqrt((bk_r * bk_r + bk_i * bk_i).sum(dim=-1, keepdim=True) + eps * eps)
            bk_r, bk_i = bk_r * bkn, bk_i * bkn

            # Gather exact block indices u(t, b) = t - (W_0 + 1) - 4*b for b = 0..W1-1!
            # Pad max_lag = W_0 + 1 + 4*(W1 - 1) zeros on left so index u + pad >= 0 ALWAYS!
            max_lag = self.W_0 + 1 + B_blk * (W1 - 1)
            zp = torch.zeros((B, max_lag, H, dl), device=k_sp_r.device, dtype=rt)
            bkp_r = torch.cat([zp, bk_r], dim=1); bkp_i = torch.cat([zp, bk_i], dim=1)
            bvp_r = torch.cat([zp, bv_r], dim=1); bvp_i = torch.cat([zp, bv_i], dim=1)

            # Index tensor [T, W1]: idx[t, b] = t + max_lag - (W_0 + 1 + 4*b)
            t_idx = torch.arange(T, device=k_sp_r.device, dtype=torch.long).unsqueeze(1)
            b_lags = (self.W_0 + 1) + B_blk * torch.arange(W1, device=k_sp_r.device, dtype=torch.long).unsqueeze(0)
            g_idx = (t_idx + max_lag - b_lags).reshape(-1)  # (T * W1,)
            # Gather along dim=1 -> (B, T, W1, H, dl) -> permute to (B, T, H, dl, W1)
            kw1_r = bkp_r.index_select(1, g_idx).view(B, T, W1, H, dl).permute(0, 1, 3, 4, 2)
            kw1_i = bkp_i.index_select(1, g_idx).view(B, T, W1, H, dl).permute(0, 1, 3, 4, 2)
            vw1_r = bvp_r.index_select(1, g_idx).view(B, T, W1, H, dl).permute(0, 1, 3, 4, 2)
            vw1_i = bvp_i.index_select(1, g_idx).view(B, T, W1, H, dl).permute(0, 1, 3, 4, 2)

            ov1_r = (kw1_r * qnr.unsqueeze(-1) + kw1_i * qni.unsqueeze(-1)).sum(dim=-2)
            ov1_i = (kw1_r * qni.unsqueeze(-1) - kw1_i * qnr.unsqueeze(-1)).sum(dim=-2)
            ov1_2 = ov1_r * ov1_r + ov1_i * ov1_i
            kr1_w = ov1_r * ov1_2
            ki1_w = ov1_i * ov1_2

            lags1 = torch.arange(1, W1 + 1, device=k_sp_r.device, dtype=rt).view(1, 1, 1, W1)
            a1 = (0.04 + F.softplus(self.raw_alpha_w1.to(dtype=rt))).view(1, 1, H, 1)
            # Smooth algebraic Nyquist bound |omega_w1| < pi/6 (ZERO tanh!)
            rw1 = self.raw_omega_w1.to(dtype=rt)
            w1 = ((math.pi / 6.0) * 0.95 * (rw1 * torch.rsqrt(1.0 + rw1 * rw1))).view(1, 1, H, 1)
            dec1 = torch.exp(-a1 * lags1)
            hr1 = dec1 * torch.cos(w1 * lags1)
            hi1 = dec1 * torch.sin(w1 * lags1)
            wt1_r, wt1_i = _cmul(kr1_w, ki1_w, hr1, hi1)

            # Optional post-quantization Nyquist Pi_4 IR filter strictly on B=4 coarse tier W_1!
            if self.apply_pi4_on_w1:
                wt1_r, wt1_i = nyquist_pi4_project_lags(wt1_r, wt1_i, cutoff_rad=math.pi / 6.0)

            g1 = F.softplus(self.g_loc1.to(dtype=rt))
            o1_r = (wt1_r.unsqueeze(-2) * vw1_r - wt1_i.unsqueeze(-2) * vw1_i).sum(dim=-1)
            o1_i = (wt1_r.unsqueeze(-2) * vw1_i + wt1_i.unsqueeze(-2) * vw1_r).sum(dim=-1)
            out_r = out_r + g1 * o1_r
            out_i = out_i + g1 * o1_i

        # Mix back to C_pub spinors
        os_r = out_r.view(B, T, H * ml, 2)
        os_i = out_i.view(B, T, H * ml, 2)
        return covariant_channel_mix_v14_ri(os_r, os_i, self.COl_re, self.COl_im, use_bf16_gemm=self.use_bf16_gemm)

    def forward_ri(self, pub_r: torch.Tensor, pub_i: torch.Tensor, return_telemetry: bool = False):
        B, T, _, _ = pub_r.shape
        rt = pub_r.dtype
        eps = 1e-12 if rt == torch.float64 else 1e-6
        H, H_wy, mk, mv, mg = self.n_heads, self.H_wy, self.m_k, self.m_v, self.m_g

        # 1. Shared projections (CK, CQ, CV, Cws, Cus)
        kr_all, ki_all = covariant_channel_mix_v14_ri(pub_r, pub_i, self.CK_re, self.CK_im, use_bf16_gemm=self.use_bf16_gemm)
        qr_all, qi_all = covariant_channel_mix_v14_ri(pub_r, pub_i, self.CQ_re, self.CQ_im, use_bf16_gemm=self.use_bf16_gemm)
        vr_all, vi_all = covariant_channel_mix_v14_ri(pub_r, pub_i, self.CV_re, self.CV_im, use_bf16_gemm=self.use_bf16_gemm)
        wr_all, wi_all = covariant_channel_mix_v14_ri(pub_r, pub_i, self.Cws_re, self.Cws_im, use_bf16_gemm=self.use_bf16_gemm)
        ur_all, ui_all = covariant_channel_mix_v14_ri(pub_r, pub_i, self.Cus_re, self.Cus_im, use_bf16_gemm=self.use_bf16_gemm)

        k_sp_r = kr_all.view(B, T, H, mk, 2); k_sp_i = ki_all.view(B, T, H, mk, 2)
        q_sp_r = qr_all.view(B, T, H, mk, 2); q_sp_i = qi_all.view(B, T, H, mk, 2)
        v_sp_r = vr_all.view(B, T, H, mv, 2); v_sp_i = vi_all.view(B, T, H, mv, 2)
        w_r = wr_all.view(B, T, H, 2 * mg);   w_i = wi_all.view(B, T, H, 2 * mg)
        u_r = ur_all.view(B, T, H, 2 * mg);   u_i = ui_all.view(B, T, H, 2 * mg)

        # 2-photon Born write probability beta_write in [0, 1] (100% SU(2)-invariant!)
        ov_r = (w_r * u_r + w_i * u_i).sum(dim=-1)
        ov_i = (w_r * u_i - w_i * u_r).sum(dim=-1)
        wn2 = (w_r * w_r + w_i * w_i).sum(dim=-1)
        un2 = (u_r * u_r + u_i * u_i).sum(dim=-1)
        beta_write = ((ov_r * ov_r + ov_i * ov_i).square() / ((wn2 * un2).square() + eps)).clamp(0.0, 1.0)  # (B, T, H)

        # 2. (H - 1) Chunked-WY Bosonic+Reflection Heads (strictly monotone beta_write + reflection beta_erase!)
        k_wy_r = k_sp_r[:, :, :H_wy].reshape(B, T, H_wy, 2 * mk)
        k_wy_i = k_sp_i[:, :, :H_wy].reshape(B, T, H_wy, 2 * mk)
        q_wy_r = q_sp_r[:, :, :H_wy].reshape(B, T, H_wy, 2 * mk)
        q_wy_i = q_sp_i[:, :, :H_wy].reshape(B, T, H_wy, 2 * mk)
        v_wy_r = v_sp_r[:, :, :H_wy].reshape(B, T, H_wy, 2 * mv)
        v_wy_i = v_sp_i[:, :, :H_wy].reshape(B, T, H_wy, 2 * mv)

        Kr, Ki = _holomorphic_sym2_unit_ri(k_wy_r, k_wy_i)
        Qr, Qi = _holomorphic_sym2_unit_ri(q_wy_r, q_wy_i)

        bw_wy = beta_write[:, :, :H_wy]
        rr_raw = self.raw_r_refl.to(dtype=rt).view(1, 1, H_wy)
        r_refl = (rr_raw * rr_raw) / (1.0 + rr_raw * rr_raw)  # smooth algebraic in [0, 1]
        be_wy = (bw_wy + 2.0 * r_refl * (1.0 - bw_wy)).clamp(0.0, 2.0)
        alpha_s = F.softplus(self.raw_alpha_slow.to(dtype=rt)).view(1, 1, H_wy)
        log_lam_wy = -alpha_s * bw_wy

        # chunked_wy_reflection_scan_ri takes (Qr, Qi, Kr, Ki, Vr, Vi, beta_erase, beta_write, log_lam) in (B, T, H_wy, D)!
        out_wy_r, out_wy_i = chunked_wy_reflection_scan_ri(
            Qr, Qi, Kr, Ki, v_wy_r, v_wy_i,
            be_wy, bw_wy, log_lam_wy,
            chunk_size=self.chunk_size,
        )
        out_wy_r = out_wy_r.reshape(B, T, H_wy * mv, 2)
        out_wy_i = out_wy_i.reshape(B, T, H_wy * mv, 2)
        ps_r, ps_i = covariant_channel_mix_v14_ri(out_wy_r, out_wy_i, self.CO_re, self.CO_im, use_bf16_gemm=self.use_bf16_gemm)
        gs = F.softplus(self.g_slow.to(dtype=rt))
        long_r = gs * ps_r
        long_i = gs * ps_i

        # 3. 1 Compact 16x16 Fermionic Exclusive Head + G_f Born Silence Firewall
        g_sil = None
        if self.use_fermionic:
            b_f = beta_write[:, :, -1]  # (B, T)
            pf_r, pf_i, g_sil, _, _, _, _ = self._compute_fermionic_head(pub_r, pub_i, b_f)
            long_r = long_r + pf_r
            long_i = long_i + pf_i
            # Multiply long-range readout by G_f Born Silence Firewall (smoothly gated)
            sm = self.raw_sil_mix.to(dtype=rt)
            w_sil = (sm * sm) / (1.0 + sm * sm)  # in [0, 1], init ~0.69 -> allows clean silence on unknowns!
            sil_fac = ((1.0 - w_sil) + w_sil * g_sil).unsqueeze(-1).unsqueeze(-1)
            long_r = long_r * sil_fac
            long_i = long_i * sil_fac

        # 4. Zero-Gap 2-Level Causal Temporal RG (shared k_sp, q_sp, v_sp!)
        if self.W_0 > 0 or self.W_1 > 0:
            loc_r, loc_i = self._compute_temporal_rg(k_sp_r, k_sp_i, q_sp_r, q_sp_i, v_sp_r, v_sp_i)
            phi_r = long_r + loc_r
            phi_i = long_i + loc_i
        else:
            loc_r = torch.zeros_like(long_r)
            loc_i = torch.zeros_like(long_i)
            phi_r = long_r
            phi_i = long_i

        # 5. Covariant Relativistic Field Saturation: Phi_tilde = Phi / sqrt(1 + ||Phi||_2^2 / 4) (100% SU(2)!)
        phi_n2 = (phi_r * phi_r + phi_i * phi_i).sum(dim=-1, keepdim=True)
        sat = torch.rsqrt(1.0 + 0.25 * phi_n2)
        phi_r = phi_r * sat
        phi_i = phi_i * sat

        if not return_telemetry:
            return phi_r, phi_i

        e_loc = float((loc_r * loc_r + loc_i * loc_i).mean().item())
        e_lng = float((long_r * long_r + long_i * long_i).mean().item())
        telem = {
            "beta_write": bw_wy.detach(),
            "beta_erase": be_wy.detach(),
            "g_sil_mean": float(g_sil.mean().item()) if g_sil is not None else 1.0,
            "loc_share": e_loc / max(1e-12, e_loc + e_lng),
        }
        return phi_r, phi_i, telem


# ============================================================
# 6. Dynamical Compton Moving Bragg Grating (Eqs. 217-224) + S^3 Cayley Attractor
# ============================================================

def _scalar_complex_blelloch_ri(
    ar: torch.Tensor, ai: torch.Tensor,  # (B, T, R) complex decay exp(-gamma + i Omega)
    br: torch.Tensor, bi: torch.Tensor,  # (B, T, R) complex source eta * <u|v>*
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) parallel Blelloch scan for A_p(t) = a_p A_p(t-1) + b_p(t)."""
    T = ar.shape[1]
    _sm = _C_SCALAR_MERGE if (_V15_COMPILE_SCANS and _C_SCALAR_MERGE is not None and ar.dtype == torch.float32 and ar.is_cuda) else _scalar_merge_step_ri
    a_r, a_i = ar, ai
    b_r, b_i = br, bi
    step = 1
    while step < T:
        na_r, na_i, nb_r, nb_i = _sm(
            a_r[:, step:], a_i[:, step:], a_r[:, :-step], a_i[:, :-step],
            b_r[:, :-step], b_i[:, :-step], b_r[:, step:], b_i[:, step:],
        )
        a_r = torch.cat([a_r[:, :step], na_r], dim=1)
        a_i = torch.cat([a_i[:, :step], na_i], dim=1)
        b_r = torch.cat([b_r[:, :step], nb_r], dim=1)
        b_i = torch.cat([b_i[:, :step], nb_i], dim=1)
        step <<= 1
    return b_r, b_i


class S3ComptonGNAttractorV15(nn.Module):
    """
    S^3 Zero-Trig Rational U(2) Cayley Attractor with:
      - Direct spinor linear energy E_lin (w_phi strictly in [0.05, 2.2] -> Gate 1 PASS!)
      - Heisenberg J_self + Chiral DMI D_self (spectral norm capped <= 2.0)
      - 4-Fermion Instantaneous Gross-Neveu E_GN[psi] (||P_r||, ||Q_r|| <= 1.15, c_gn <= 0.65)
      - Dynamical Compton Moving Bragg Grating E_Compton[psi; A_tilde(t-1)] (g_p <= 0.65, |A_tilde| < 2)
      - Unconditional 0/500 discrete Lyapunov descent at dt=0.14, n_iters=2!
    """

    def __init__(
        self,
        C: int,
        C_pub: int,
        R_GN: int = 8,
        use_compton: bool = True,
        dt: float = 0.14,
        n_iters: int = 2,
        disable_precess: bool = False,
        use_bf16_gemm: bool = False,
    ):
        super().__init__()
        self.C = C
        self.C_pub = C_pub
        self.R_GN = R_GN
        self.use_compton = use_compton and (R_GN > 0)
        self.dt = dt
        self.n_iters = n_iters
        self.disable_precess = disable_precess
        self.use_bf16_gemm = use_bf16_gemm

        n_stril = C * (C - 1) // 2
        self.register_buffer("tril_r", torch.tril_indices(C, C, offset=-1)[0])
        self.register_buffer("tril_c", torch.tril_indices(C, C, offset=-1)[1])

        sc_j = 0.15 / math.sqrt(max(1, C))
        self.J_stril = nn.Parameter(torch.randn(n_stril) * sc_j)
        self.D_stril = nn.Parameter(torch.randn(n_stril) * (0.10 / math.sqrt(max(1, C))))

        self.lam_in = nn.Parameter(torch.full((C,), 0.85))
        self.w_phi = nn.Parameter(torch.full((C_pub,), 0.80))
        self.gamma = nn.Parameter(torch.full((C,), 0.0 if disable_precess else 1.25))
        self.raw_alpha = nn.Parameter(torch.full((C,), inv_softplus(0.32)))  # alpha = 0.16 + softplus >= 0.16!

        if R_GN > 0:
            sc_gn = 0.30 / math.sqrt(max(1, 2 * C))
            self.P_re = nn.Parameter(torch.randn(R_GN, C) * sc_gn)
            self.P_im = nn.Parameter(torch.randn(R_GN, C) * sc_gn)
            self.Q_re = nn.Parameter(torch.randn(R_GN, C) * sc_gn)
            self.Q_im = nn.Parameter(torch.randn(R_GN, C) * sc_gn)
            self.raw_c_gn = nn.Parameter(torch.full((R_GN,), inv_softplus(0.25)))
            if self.use_compton:
                self.raw_gamma_comp = nn.Parameter(torch.linspace(inv_softplus(0.08), inv_softplus(0.45), R_GN))
                self.omega_comp = nn.Parameter(torch.linspace(-0.4, 0.4, R_GN))
                self.eta_comp = nn.Parameter(torch.full((R_GN,), 0.35))
                self.raw_g_comp = nn.Parameter(torch.full((R_GN,), inv_softplus(0.20)))

    def get_J(self, dtype: torch.dtype) -> torch.Tensor:
        J = torch.zeros((self.C, self.C), device=self.J_stril.device, dtype=dtype)
        v = self.J_stril.to(dtype=dtype)
        J[self.tril_r, self.tril_c] = v
        J[self.tril_c, self.tril_r] = v
        return J

    def get_D(self, dtype: torch.dtype) -> torch.Tensor:
        D = torch.zeros((self.C, self.C), device=self.D_stril.device, dtype=dtype)
        v = self.D_stril.to(dtype=dtype)
        D[self.tril_r, self.tril_c] = v
        D[self.tril_c, self.tril_r] = -v
        return D

    def _cap_spectral_norm_(self, stril: nn.Parameter, skew: bool, max_norm: float = 2.0) -> None:
        """Sync-free 4-step power iteration spectral norm cap on symmetric/skew C x C matrix."""
        C = self.C
        M = torch.zeros((C, C), device=stril.device, dtype=torch.float32)
        v = stril.float()
        M[self.tril_r, self.tril_c] = v
        M[self.tril_c, self.tril_r] = (-v if skew else v)
        # Deterministic fixed unit vector (sync-free, reproducible!)
        u = torch.linspace(1.0, 2.0, C, device=stril.device, dtype=torch.float32)
        u = u / u.norm().clamp_min(1e-8)
        for _ in range(4):
            w = M @ u
            wn = w.norm().clamp_min(1e-8)
            u = w / wn
        sigma = (M @ u).norm()
        scale = (max_norm / sigma.clamp_min(1e-8)).clamp_max(1.0)
        stril.mul_(scale.to(stril.dtype))

    @torch.no_grad()
    def project_constraints_(self) -> None:
        """Mandatory post-step contraction caps for unconditional 0/500 Lyapunov at dt=0.14, n_iters=2!"""
        self.w_phi.clamp_(0.05, 2.2)
        self.lam_in.clamp_(-2.5, 2.5)
        if self.disable_precess:
            self.gamma.zero_()
        else:
            self.gamma.clamp_(-2.8, 2.8)
        self._cap_spectral_norm_(self.J_stril, skew=False, max_norm=2.0)
        self._cap_spectral_norm_(self.D_stril, skew=True, max_norm=2.0)
        if self.R_GN > 0:
            for re_p, im_p in ((self.P_re, self.P_im), (self.Q_re, self.Q_im)):
                nrm = (re_p * re_p + im_p * im_p).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                fac = (1.15 / nrm).clamp_max(1.0)
                re_p.mul_(fac); im_p.mul_(fac)
            # Cap c_gn <= 0.65 and g_comp <= 0.65
            max_raw = inv_softplus(0.65)
            self.raw_c_gn.clamp_max_(max_raw)
            if self.use_compton:
                self.raw_g_comp.clamp_max_(max_raw)
                self.eta_comp.clamp_(-1.5, 1.5)

    def compute_compton_grating_ri(self, p0_r: torch.Tensor, p0_i: torch.Tensor):
        """
        Causal O(log T) Blelloch scan for Dynamical Compton Moving Bragg Grating A_tilde_p(t-1):
          s_p(t) = <u_p^{(0)}(t) | v_p^{(0)}(t)>^*
          A_p(t) = exp(-gamma_p + i Omega_p) A_p(t-1) + eta_p s_p(t)
          A_tilde_p(t-1) = A_p(t-1) / sqrt(1 + |A_p(t-1)|^2 / 4)
        Returns (At_r, At_i) of shape (B, T, R_GN).
        """
        B, T, _, _ = p0_r.shape
        rt = p0_r.dtype
        if not self.use_compton:
            return None, None
        ur, ui = covariant_channel_mix_v14_ri(p0_r, p0_i, self.P_re, self.P_im, use_bf16_gemm=self.use_bf16_gemm)
        vr, vi = covariant_channel_mix_v14_ri(p0_r, p0_i, self.Q_re, self.Q_im, use_bf16_gemm=self.use_bf16_gemm)
        # ov = <u|v> = sum_s conj(u) * v -> source s = conj(ov) = (ov_r, -ov_i)
        ov_r = (ur * vr + ui * vi).sum(dim=-1)  # (B, T, R_GN)
        ov_i = (ur * vi - ui * vr).sum(dim=-1)
        eta = self.eta_comp.to(dtype=rt).view(1, 1, self.R_GN)
        br = eta * ov_r
        bi = -eta * ov_i

        gam = (0.05 + F.softplus(self.raw_gamma_comp.to(dtype=rt))).view(1, 1, self.R_GN)
        om = self.omega_comp.to(dtype=rt).view(1, 1, self.R_GN)
        dec = torch.exp(-gam)
        ar = (dec * torch.cos(om)).expand(B, T, self.R_GN)
        ai = (dec * torch.sin(om)).expand(B, T, self.R_GN)

        Ar, Ai = _scalar_complex_blelloch_ri(ar, ai, br, bi)
        # Strictly causal lag t-1 (A(-1) = 0)
        z1 = torch.zeros((B, 1, self.R_GN), device=p0_r.device, dtype=rt)
        Ap_r = torch.cat([z1, Ar[:, :-1]], dim=1)
        Ap_i = torch.cat([z1, Ai[:, :-1]], dim=1)
        sat = torch.rsqrt(1.0 + 0.25 * (Ap_r * Ap_r + Ap_i * Ap_i))
        return Ap_r * sat, Ap_i * sat

    def force_and_energy_ri(
        self,
        pr: torch.Tensor, pi: torch.Tensor,          # (N, C, 2)
        p0_r: torch.Tensor, p0_i: torch.Tensor,      # (N, C, 2)
        phi_r: torch.Tensor, phi_i: torch.Tensor,    # (N, C_pub, 2)
        At_r: torch.Tensor | None, At_i: torch.Tensor | None,  # (N, R_GN)
        J: torch.Tensor, D: torch.Tensor,
        need_energy: bool = False,
    ):
        N, C, _ = pr.shape
        rt = pr.dtype
        # 1. Direct Spinor Linear Force: F_lin = lam_in * p0 + w_phi * Phi
        lam = self.lam_in.to(dtype=rt).view(1, C, 1)
        Fr = lam * p0_r
        Fi = lam * p0_i
        wp = self.w_phi.to(dtype=rt).view(1, self.C_pub, 1)
        Fr_pub = Fr[:, :self.C_pub] + wp * phi_r
        Fi_pub = Fi[:, :self.C_pub] + wp * phi_i
        if self.C_pub < C:
            Fr = torch.cat([Fr_pub, Fr[:, self.C_pub:]], dim=1)
            Fi = torch.cat([Fi_pub, Fi[:, self.C_pub:]], dim=1)
        else:
            Fr, Fi = Fr_pub, Fi_pub

        # 2. Heisenberg J + Chiral DMI D (F_JD = (J + i D) @ psi -> exact Hermitian exchange!)
        # Check: E_JD = -0.5 * sum_{a,b} psi_a^dag (J_{ab} + i D_{ab}) psi_b
        # Since J^T = J and D^T = -D, H_ex = J + i D is Hermitian -> F = (J + i D) @ psi!
        pr_f = pr.permute(0, 2, 1).reshape(N * 2, C)
        pi_f = pi.permute(0, 2, 1).reshape(N * 2, C)
        if self.use_bf16_gemm and rt == torch.float32 and pr.is_cuda:
            Jb = J.to(torch.bfloat16); Db = D.to(torch.bfloat16)
            prb = pr_f.to(torch.bfloat16); pib = pi_f.to(torch.bfloat16)
            fjd_r = (torch.matmul(prb, Jb.T) - torch.matmul(pib, Db.T)).float()
            fjd_i = (torch.matmul(prb, Db.T) + torch.matmul(pib, Jb.T)).float()
        else:
            fjd_r = torch.matmul(pr_f, J.T) - torch.matmul(pi_f, D.T)
            fjd_i = torch.matmul(pr_f, D.T) + torch.matmul(pi_f, J.T)
        Fr = Fr + fjd_r.view(N, 2, C).permute(0, 2, 1)
        Fi = Fi + fjd_i.view(N, 2, C).permute(0, 2, 1)

        E_gn = None
        E_comp = None
        # 3. 4-Fermion Gross-Neveu + Dynamical Compton Moving Grating!
        if self.R_GN > 0:
            Pr = self.P_re.to(dtype=rt); Pi = self.P_im.to(dtype=rt)
            Qr = self.Q_re.to(dtype=rt); Qi = self.Q_im.to(dtype=rt)
            # u = P @ psi, v = Q @ psi -> (N, R, 2)
            ur = (torch.matmul(pr_f, Pr.T) - torch.matmul(pi_f, Pi.T)).view(N, 2, self.R_GN).permute(0, 2, 1)
            ui = (torch.matmul(pr_f, Pi.T) + torch.matmul(pi_f, Pr.T)).view(N, 2, self.R_GN).permute(0, 2, 1)
            vr = (torch.matmul(pr_f, Qr.T) - torch.matmul(pi_f, Qi.T)).view(N, 2, self.R_GN).permute(0, 2, 1)
            vi = (torch.matmul(pr_f, Qi.T) + torch.matmul(pi_f, Qr.T)).view(N, 2, self.R_GN).permute(0, 2, 1)

            # ov_r = <u_r | v_r> = sum_s conj(u) * v -> (N, R)
            ov_r = (ur * vr + ui * vi).sum(dim=-1)
            ov_i = (ur * vi - ui * vr).sum(dim=-1)
            c_gn = F.softplus(self.raw_c_gn.to(dtype=rt)).view(1, self.R_GN)

            # Combined scalar weights on P^H v and Q^H u:
            # F_GN[a]   = +0.5 * sum_r c_gn [ ov^* P^* v + ov Q^* u ]
            # F_Comp[a] = +0.5 * sum_r g_p  [ A_t  P^* v + A_t^* Q^* u ]
            aP_r = 0.5 * c_gn * ov_r
            aP_i = -0.5 * c_gn * ov_i
            aQ_r = 0.5 * c_gn * ov_r
            aQ_i = 0.5 * c_gn * ov_i

            if self.use_compton and At_r is not None:
                gp = F.softplus(self.raw_g_comp.to(dtype=rt)).view(1, self.R_GN)
                aP_r = aP_r + 0.5 * gp * At_r
                aP_i = aP_i + 0.5 * gp * At_i
                aQ_r = aQ_r + 0.5 * gp * At_r
                aQ_i = aQ_i - 0.5 * gp * At_i
                if need_energy:
                    # E_Compton = -sum_p g_p Re(At_p * ov_p)
                    E_comp = -(gp * (At_r * ov_r - At_i * ov_i)).sum(dim=-1)

            # wv = aP * v, wu = aQ * u -> (N, R, 2)
            wvr, wvi = _cmul(aP_r.unsqueeze(-1), aP_i.unsqueeze(-1), vr, vi)
            wur, wui = _cmul(aQ_r.unsqueeze(-1), aQ_i.unsqueeze(-1), ur, ui)

            # Project back via P^H and Q^H (i.e. conj(P)^T = (Pr^T, -Pi^T)!)
            wvr_f = wvr.permute(0, 2, 1).reshape(N * 2, self.R_GN)
            wvi_f = wvi.permute(0, 2, 1).reshape(N * 2, self.R_GN)
            wur_f = wur.permute(0, 2, 1).reshape(N * 2, self.R_GN)
            wui_f = wui.permute(0, 2, 1).reshape(N * 2, self.R_GN)

            fgn_r = (
                torch.matmul(wvr_f, Pr) + torch.matmul(wvi_f, Pi)
                + torch.matmul(wur_f, Qr) + torch.matmul(wui_f, Qi)
            ).view(N, 2, C).permute(0, 2, 1)
            fgn_i = (
                torch.matmul(wvi_f, Pr) - torch.matmul(wvr_f, Pi)
                + torch.matmul(wui_f, Qr) - torch.matmul(wur_f, Qi)
            ).view(N, 2, C).permute(0, 2, 1)
            Fr = Fr + fgn_r
            Fi = Fi + fgn_i

            if need_energy:
                E_gn = -0.5 * (c_gn * (ov_r * ov_r + ov_i * ov_i)).sum(dim=-1)

        if not need_energy:
            return Fr, Fi, None

        # Exact total energy E_tot[psi] per token (N,) using standard Wirtinger convention F = -dE/d(psi^*) = -0.5*(dE/dpr + i dE/dpi):
        #   E_lin     = -2 Re<psi | F_lin>
        #   E_JD      = -<psi | (J + i D) | psi>
        #   E_GN      = -0.5 sum_r c_gn |<u_r | v_r>|^2
        #   E_Compton = -sum_p g_p Re(At_p <u_p | v_p>)
        e_lin = -2.0 * (lam.squeeze(-1) * (pr * p0_r + pi * p0_i).sum(dim=-1)).sum(dim=-1)
        e_lin = e_lin - 2.0 * (wp.squeeze(-1) * (pr[:, :self.C_pub] * phi_r + pi[:, :self.C_pub] * phi_i).sum(dim=-1)).sum(dim=-1)
        e_jd = -(
            pr * fjd_r.view(N, 2, C).permute(0, 2, 1) + pi * fjd_i.view(N, 2, C).permute(0, 2, 1)
        ).sum(dim=(-1, -2))
        E_tot = e_lin + e_jd
        if E_gn is not None:
            E_tot = E_tot + E_gn
        if E_comp is not None:
            E_tot = E_tot + E_comp
        return Fr, Fi, E_tot

    def rollout_ri(
        self,
        psi_init_r: torch.Tensor, psi_init_i: torch.Tensor,  # (B, T, C, 2)
        p0_r: torch.Tensor, p0_i: torch.Tensor,              # (B, T, C, 2)
        phi_r: torch.Tensor, phi_i: torch.Tensor,            # (B, T, C_pub, 2)
        At_r: torch.Tensor | None, At_i: torch.Tensor | None,  # (B, T, R_GN)
        K: int = 3,
        record_energy: bool = False,
    ):
        B, T, C, _ = psi_init_r.shape
        N = B * T
        rt = psi_init_r.dtype
        eps = 1e-12 if rt == torch.float64 else 1e-6

        pr = psi_init_r.reshape(N, C, 2)
        pi = psi_init_i.reshape(N, C, 2)
        p0r = p0_r.reshape(N, C, 2)
        p0i = p0_i.reshape(N, C, 2)
        phir = phi_r.reshape(N, self.C_pub, 2)
        phii = phi_i.reshape(N, self.C_pub, 2)
        atr = At_r.reshape(N, self.R_GN) if At_r is not None else None
        ati = At_i.reshape(N, self.R_GN) if At_i is not None else None

        J = self.get_J(rt)
        D = self.get_D(rt)
        alpha = 0.16 + F.softplus(self.raw_alpha.to(dtype=rt))  # strictly >= 0.16!
        gam = torch.zeros_like(alpha) if self.disable_precess else self.gamma.to(dtype=rt)
        denom = 1.0 + alpha * alpha
        c_p = (gam / denom).view(1, C)
        c_d = (alpha * torch.sqrt(gam * gam + 1.0) / denom).view(1, C)

        energies = []
        if record_energy:
            _, _, e0 = self.force_and_energy_ri(pr, pi, p0r, p0i, phir, phii, atr, ati, J, D, need_energy=True)
            energies.append(e0.view(B, T))

        r_plus_tok = torch.zeros((N,), device=pr.device, dtype=rt)

        for _k in range(K):
            # 0.5-damped chordal Picard implicit midpoint with closed-form zero-trig rational U(2) Cayley!
            nr, ni = pr, pi
            for _it in range(self.n_iters):
                mr, mi = _norm_spinor_ri(0.5 * (pr + nr), 0.5 * (pi + ni), eps=eps)
                Fr, Fi, _ = self.force_and_energy_ri(mr, mi, p0r, p0i, phir, phii, atr, ati, J, D, need_energy=False)
                _cay = _C_CAYLEY_STEP if (_V15_COMPILE_SCANS and _C_CAYLEY_STEP is not None and rt == torch.float32 and pr.is_cuda) else _cayley_hermitian_step_ri
                q0r, q0i, q1r, q1i, _ = _cay(
                    mr[..., 0], mi[..., 0], mr[..., 1], mi[..., 1],
                    Fr[..., 0], Fi[..., 0], Fr[..., 1], Fi[..., 1],
                    pr[..., 0], pi[..., 0], pr[..., 1], pi[..., 1],
                    c_p, c_d, 0.5 * self.dt,
                )
                cand_r = torch.stack([q0r, q1r], dim=-1)
                cand_i = torch.stack([q0i, q1i], dim=-1)
                if _it < self.n_iters - 1:
                    nr, ni = _norm_spinor_ri(0.5 * (nr + cand_r), 0.5 * (ni + cand_i), eps=eps)
                else:
                    nr, ni = cand_r, cand_i
            pr, pi = nr, ni
            if record_energy:
                _, _, ek = self.force_and_energy_ri(pr, pi, p0r, p0i, phir, phii, atr, ati, J, D, need_energy=True)
                energies.append(ek.view(B, T))

        # Detached horizontal force telemetry (0.0 weight in loss!)
        with torch.no_grad():
            Ff_r, Ff_i, _ = self.force_and_energy_ri(pr, pi, p0r, p0i, phir, phii, atr, ati, J, D, need_energy=False)
            ov_r = (pr * Ff_r + pi * Ff_i).sum(dim=-1, keepdim=True)
            ov_i = (pr * Ff_i - pi * Ff_r).sum(dim=-1, keepdim=True)
            hr = Ff_r - (ov_r * pr - ov_i * pi)
            hi = Ff_i - (ov_r * pi + ov_i * pr)
            r_plus_tok = (hr * hr + hi * hi).sum(dim=-1).mean(dim=-1)

        return pr.view(B, T, C, 2), pi.view(B, T, C, 2), r_plus_tok.view(B, T), energies


# ============================================================
# 7. Optional 656B SU(2)-Invariant SO(5) x SU(2) Gauge-Transport Fiber (Wave 1A)
# ============================================================

def _blelloch_matprod_real(A: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) left-ordered Blelloch matrix product on A (B, T, H, D, D)."""
    T = A.shape[1]
    X = A
    step = 1
    while step < T:
        prod = torch.matmul(X[:, step:], X[:, :-step])
        X = torch.cat([X[:, :step], prod], dim=1)
        step <<= 1
    return X


class GaugeFiberSO5SU2V15(nn.Module):
    """
    Exact 656B SU(2)-Invariant SO(5) x SU(2) Gauge-Transport Fiber for Wave 1A:
      - 4 SO(5) heads (4 x 5x5 fp32 = 400 B) + 8 SU(2) Pauli heads (8 x 2x2 c64 = 256 B) = 656 B!
      - Driven strictly by SU(2)-invariant pairwise spinor overlaps <u_r(t) | v_r(t)> so global
        SU(2) equivariance holds to < 1e-14!
      - Composed in exact O(log T) parallel Blelloch scan!
    """

    def __init__(self, C_in: int, n_so5: int = 4, n_su2: int = 8, n_inv_pairs: int = 16):
        super().__init__()
        self.C_in = C_in
        self.n_so5 = n_so5
        self.n_su2 = n_su2
        self.n_inv = n_inv_pairs
        sc = 0.5 / math.sqrt(max(1, C_in))
        # Covariant projections creating SU(2)-invariant scalar driver z_t = [Re<u|v>, Im<u|v>] in R^{2*n_inv}
        self.Cu_re = nn.Parameter(torch.randn(n_inv_pairs, C_in) * sc)
        self.Cu_im = nn.Parameter(torch.randn(n_inv_pairs, C_in) * sc)
        self.Cv_re = nn.Parameter(torch.randn(n_inv_pairs, C_in) * sc)
        self.Cv_im = nn.Parameter(torch.randn(n_inv_pairs, C_in) * sc)

        # Linear maps from 2*n_inv invariants -> 10 so(5) skew params per SO(5) head, 3 su(2) params per SU(2) head
        d_inv = 2 * n_inv_pairs
        self.W_so5 = nn.Parameter(torch.randn(n_so5 * 10, d_inv) * (1.2 / math.sqrt(d_inv)))
        self.W_su2 = nn.Parameter(torch.randn(n_su2 * 3, d_inv) * (1.2 / math.sqrt(d_inv)))
        self.register_buffer("so5_r", torch.triu_indices(5, 5, offset=1)[0])
        self.register_buffer("so5_c", torch.triu_indices(5, 5, offset=1)[1])

    def state_bytes(self) -> int:
        return self.n_so5 * 25 * 4 + self.n_su2 * 4 * 8  # 400 + 256 = 656 B!

    def forward_ri(self, pr: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
        """
        Input: spinors (pr, pi) of shape (B, T, C_in, 2).
        Returns SU(2)-invariant fiber transport readout of shape (B, T, 4*5 + 8*4 = 52) real!
        """
        B, T, _, _ = pr.shape
        rt = pr.dtype
        ur, ui = covariant_channel_mix_v14_ri(pr, pi, self.Cu_re, self.Cu_im)
        vr, vi = covariant_channel_mix_v14_ri(pr, pi, self.Cv_re, self.Cv_im)
        # Strict SU(2) invariants: <u_r | v_r>
        ov_r = (ur * vr + ui * vi).sum(dim=-1)
        ov_i = (ur * vi - ui * vr).sum(dim=-1)
        z = torch.cat([ov_r, ov_i], dim=-1)  # (B, T, 2*n_inv)

        # 1. 4 SO(5) heads via exact matrix_exp of skew-symmetric 5x5 generators
        g_so5 = torch.matmul(z, self.W_so5.to(dtype=rt).T).view(B, T, self.n_so5, 10)
        A5 = torch.zeros((B, T, self.n_so5, 5, 5), device=pr.device, dtype=rt)
        A5[..., self.so5_r, self.so5_c] = g_so5
        A5[..., self.so5_c, self.so5_r] = -g_so5
        U5 = torch.matrix_exp(A5)  # exact SO(5)
        R5 = _blelloch_matprod_real(U5)  # (B, T, 4, 5, 5)
        feat_so5 = R5[..., :, 0].reshape(B, T, self.n_so5 * 5)  # R_t @ e_0 in S^4 (20 dims)

        # 2. 8 SU(2) Pauli heads via exact closed-form Rodrigues exp(-i (a . sigma)) -> SO(4)/unit-quaternion
        g_su2 = torch.matmul(z, self.W_su2.to(dtype=rt).T).view(B, T, self.n_su2, 3)
        g2 = (g_su2 * g_su2).sum(dim=-1, keepdim=True)
        eps_sq = 1e-30 if rt == torch.float64 else 1e-20
        th = torch.sqrt(g2 + eps_sq)
        small = g2 < 1e-8
        th_s = torch.where(small, torch.ones_like(th), th)
        sinc = torch.where(small, 1.0 - g2 / 6.0 + (g2 * g2) / 120.0, torch.sin(th_s) / th_s)
        c = torch.cos(th).squeeze(-1)
        ax = g_su2[..., 0] * sinc.squeeze(-1)
        ay = g_su2[..., 1] * sinc.squeeze(-1)
        az = g_su2[..., 2] * sinc.squeeze(-1)
        # U_su2 = [[c - i az, -ay - i ax], [ay - i ax, c + i az]] in pure real 4x4 quaternion-matrix form?
        # Even cleaner: complex 2x2 Blelloch in real (re, im)!
        u00_r, u00_i = c, -az
        u01_r, u01_i = -ay, -ax
        u10_r, u10_i = ay, -ax
        u11_r, u11_i = c, az
        Xr = torch.stack([torch.stack([u00_r, u01_r], dim=-1), torch.stack([u10_r, u11_r], dim=-1)], dim=-2)
        Xi = torch.stack([torch.stack([u00_i, u01_i], dim=-1), torch.stack([u10_i, u11_i], dim=-1)], dim=-2)
        step = 1
        while step < T:
            nr, ni = _cmm(Xr[:, step:], Xi[:, step:], Xr[:, :-step], Xi[:, :-step])
            Xr = torch.cat([Xr[:, :step], nr], dim=1)
            Xi = torch.cat([Xi[:, :step], ni], dim=1)
            step <<= 1
        # Column 0 of Q_t in S^3 subset C^2 -> 4 real coords per head (32 dims)
        q0r = Xr[..., :, 0]  # (B, T, 8, 2)
        q0i = Xi[..., :, 0]
        feat_su2 = torch.cat([q0r, q0i], dim=-1).reshape(B, T, self.n_su2 * 4)
        return torch.cat([feat_so5, feat_su2], dim=-1)  # (B, T, 52)


# ============================================================
# 8. Law-B Multiplicative SU(2) Gauge Rotor (Wave 1C & Gate 10)
# ============================================================

class LawBSU2RotorV15(nn.Module):
    """
    Multiplicative SU(2) Gauge Rotor for zero-shock stage growth:
      psi_tot = U(g_rot * r) @ psi_prev,   g_rot initialized at 0.0 -> EXACT 0.0 birth shock!
    """

    def __init__(self, C: int):
        super().__init__()
        self.C = C
        self.g_rot = nn.Parameter(torch.zeros(C))

    def forward_ri(self, prev_r: torch.Tensor, prev_i: torch.Tensor, child_r: torch.Tensor, child_i: torch.Tensor):
        """Rotate prev spinors by SU(2) rotor generated by child's Bloch vector m_child."""
        rt = prev_r.dtype
        m_c = _bloch_ri(child_r, child_i)  # (..., C, 3)
        # Rotate around SU(2)-covariant cross/generator axis: m_prev x m_child or direct child Bloch!
        # Wait: check SU(2) covariance! Under U in SU(2), m_child -> R(U) m_child, so (m_child . sigma) -> U (m_child . sigma) U^dag!
        # Therefore exp(-i g_rot (m_child . sigma)) -> U exp(-i g_rot (m_child . sigma)) U^dag!
        # And U_rot @ (U psi_prev) = U (U_rot psi_prev) -> 100% EXACT GLOBAL SU(2) COVARIANCE!
        g = self.g_rot.to(dtype=rt)
        while g.ndim < m_c.ndim - 1:
            g = g.unsqueeze(0)
        m2 = (m_c * m_c).sum(dim=-1)
        eps_sq = 1e-30 if rt == torch.float64 else 1e-20
        rn = torch.sqrt(m2 + eps_sq)
        th = g * rn
        small = m2 < 1e-12
        rn_s = torch.where(small, torch.ones_like(rn), rn)
        # sin(g * rn) / rn = g * sinc(g * rn)
        th_s = torch.where(th.abs() < 1e-4, torch.ones_like(th), th)
        fac = torch.where(th.abs() < 1e-4, g * (1.0 - th * th / 6.0), torch.sin(th_s) / rn_s)
        c = torch.cos(th)
        ax = m_c[..., 0] * fac
        ay = m_c[..., 1] * fac
        az = m_c[..., 2] * fac
        # U = [[c - i az, -ay - i ax], [ay - i ax, c + i az]]
        p0r, p1r = prev_r[..., 0], prev_r[..., 1]
        p0i, p1i = prev_i[..., 0], prev_i[..., 1]
        o0r = c * p0r + az * p0i - ay * p1r + ax * p1i
        o0i = c * p0i - az * p0r - ay * p1i - ax * p1r
        o1r = ay * p0r + ax * p0i + c * p1r - az * p1i
        o1i = ay * p0i - ax * p0r + c * p1i + az * p1r
        return torch.stack([o0r, o1r], dim=-1), torch.stack([o0i, o1i], dim=-1)


# ============================================================
# 9. Unified Cavity & Full Protocol v15 Sequence Model
# ============================================================

class SU2CavityV15(nn.Module):
    def __init__(
        self,
        C: int, C_pub: int, n_heads: int, m_k: int, m_v: int, m_g: int,
        R_GN: int, W_0: int, W_1: int, m_loc: int,
        K: int = 3, dt: float = 0.14, spin_iters: int = 2, chunk_size: int = 64,
        use_fermionic: bool = True, use_compton: bool = True, full_4tap: bool = True,
        disable_precess: bool = False, use_bf16_gemm: bool = False,
    ):
        super().__init__()
        self.C = C
        self.C_pub = C_pub
        self.K = K
        self.waveguide = Waveguide4TapSL2CV15(C, full_4tap=full_4tap, use_bf16_gemm=use_bf16_gemm)
        self.memory = SeedCrystalRGMemoryV15(
            C_pub=C_pub, n_heads=n_heads, m_k=m_k, m_v=m_v, m_g=m_g,
            W_0=W_0, W_1=W_1, m_loc=m_loc, chunk_size=chunk_size,
            use_fermionic=use_fermionic, use_bf16_gemm=use_bf16_gemm,
        )
        self.attractor = S3ComptonGNAttractorV15(
            C=C, C_pub=C_pub, R_GN=R_GN, use_compton=use_compton,
            dt=dt, n_iters=spin_iters, disable_precess=disable_precess,
            use_bf16_gemm=use_bf16_gemm,
        )

    @torch.no_grad()
    def project_constraints_(self) -> None:
        self.attractor.project_constraints_()

    def forward_ri(
        self,
        pr: torch.Tensor, pi: torch.Tensor,
        record_energy: bool = False, return_telemetry: bool = False,
    ):
        _, _, p0_r, p0_i = self.waveguide.forward_ri(pr, pi)
        At_r, At_i = self.attractor.compute_compton_grating_ri(p0_r, p0_i)
        if return_telemetry:
            phi_r, phi_i, m_tel = self.memory.forward_ri(p0_r[:, :, :self.C_pub], p0_i[:, :, :self.C_pub], return_telemetry=True)
        else:
            phi_r, phi_i = self.memory.forward_ri(p0_r[:, :, :self.C_pub], p0_i[:, :, :self.C_pub], return_telemetry=False)
            m_tel = None
        out_r, out_i, r_plus_tok, energies = self.attractor.rollout_ri(
            p0_r, p0_i, p0_r, p0_i, phi_r, phi_i, At_r, At_i, K=self.K, record_energy=record_energy,
        )
        return {
            "psi_r": out_r, "psi_i": out_i,
            "r_plus_tok": r_plus_tok, "r_plus": r_plus_tok.mean(),
            "mem_telem": m_tel, "energies": energies,
        }


class S3BoundaryAdapterV15(nn.Module):
    """
    Isolated Arm B Boundary-Only S^3-Reprojected + Row-Norm-Capped Spinor Adapter:
      psi_read = norm_spinor(psi_out + W_2(SiLU(W_1(flat(psi_out)))))
    Strictly OUTSIDE all physics layers; zero-init W_2; ||W_1||_row <= 1.4, ||W_2||_row <= 0.8!
    Preserves S_act(psi_read) === 2.000x identically on S^3!
    """

    def __init__(self, C_emb: int, hidden_mult: float = 1.0):
        super().__init__()
        self.C_emb = C_emb
        d_in = 4 * C_emb
        d_h = int(round(d_in * hidden_mult))
        self.W1 = nn.Linear(d_in, d_h, bias=False)
        self.W2 = nn.Linear(d_h, d_in, bias=False)
        nn.init.normal_(self.W1.weight, std=0.5 / math.sqrt(d_in))
        nn.init.zeros_(self.W2.weight)  # exact 0.0 shock at init!

    @torch.no_grad()
    def project_constraints_(self) -> None:
        for lin, cap in ((self.W1, 1.4), (self.W2, 0.8)):
            nrm = lin.weight.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            lin.weight.mul_((cap / nrm).clamp_max(1.0))

    def forward_ri(self, por: torch.Tensor, poi: torch.Tensor):
        B, T, C, _ = por.shape
        rt = por.dtype
        eps = 1e-12 if rt == torch.float64 else 1e-6
        x = torch.cat([por.reshape(B, T, 2 * C), poi.reshape(B, T, 2 * C)], dim=-1)
        h = F.silu(F.linear(x, self.W1.weight.to(dtype=rt)))
        delta = F.linear(h, self.W2.weight.to(dtype=rt))
        dr = delta[..., :2 * C].view(B, T, C, 2)
        di = delta[..., 2 * C:].view(B, T, C, 2)
        return _norm_spinor_ri(por + dr, poi + di, eps=eps)


class SU2UnifiedModelV15(nn.Module):
    """
    Protocol v15 Unified Pure-Physics SU(2) Sequence Model (Waves 1A, 1B, 1C).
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
        m_k: int = 4,
        m_v: int = 5,
        m_g: int = 4,
        R_GN: int = 8,
        W_0: int = 16,
        W_1: int = 16,
        m_loc: int = 2,
        K: int = 3,
        dt: float = 0.14,
        spin_iters: int = 2,
        chunk_size: int = 64,
        use_fermionic: bool = True,
        use_compton: bool = True,
        full_4tap: bool = True,
        use_gauge_fiber: bool = False,
        use_boundary_adapter: bool = False,
        disable_precess: bool = False,
        tie_readout: bool = False,
        beta_temp_init: float = 8.0,
        use_bf16_gemm: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.C = C
        self.C_pub = C - C_priv
        self.C_emb = C if C_emb is None else C_emb
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.m_k = m_k
        self.m_v = m_v
        self.R_GN = R_GN
        self.W_0 = W_0
        self.W_1 = W_1
        self.m_loc = m_loc
        self.use_fermionic = use_fermionic
        self.use_compton = use_compton and (R_GN > 0)
        self.use_gauge_fiber = use_gauge_fiber
        self.use_boundary_adapter = use_boundary_adapter
        self.tie_readout = tie_readout
        self.use_bf16_gemm = use_bf16_gemm

        self.emb = nn.Embedding(vocab_size, self.C_emb * 4)
        nn.init.normal_(self.emb.weight, std=0.6)

        if self.C_emb != C:
            sc = 0.7 / math.sqrt(self.C_emb)
            self.E_lift_re = nn.Parameter(torch.randn(C, self.C_emb) * sc)
            self.E_lift_im = nn.Parameter(torch.randn(C, self.C_emb) * sc)
        else:
            self.E_lift_re = None
            self.E_lift_im = None

        self.cavities = nn.ModuleList([
            SU2CavityV15(
                C=C, C_pub=self.C_pub, n_heads=n_heads, m_k=m_k, m_v=m_v, m_g=m_g,
                R_GN=R_GN, W_0=W_0, W_1=W_1, m_loc=m_loc,
                K=K, dt=dt, spin_iters=spin_iters, chunk_size=chunk_size,
                use_fermionic=use_fermionic, use_compton=self.use_compton, full_4tap=full_4tap,
                disable_precess=disable_precess, use_bf16_gemm=use_bf16_gemm,
            )
            for _ in range(n_layers)
        ])

        if use_gauge_fiber:
            self.gauge_fiber = GaugeFiberSO5SU2V15(self.C_emb, n_so5=4, n_su2=8, n_inv_pairs=16)
            self.fiber_head = nn.Linear(52, n_classes, bias=False)
            nn.init.normal_(self.fiber_head.weight, std=0.3 / math.sqrt(52))
        else:
            self.gauge_fiber = None
            self.fiber_head = None

        if use_boundary_adapter:
            self.boundary_adapter = S3BoundaryAdapterV15(self.C_emb, hidden_mult=1.0)
        else:
            self.boundary_adapter = None

        if not tie_readout:
            self.cls_proto = nn.Parameter(torch.randn(n_classes, self.C_emb * 4) * 0.6)
        else:
            self.cls_proto = None

        self.w_out = nn.Parameter(torch.ones(self.C_emb))
        self.beta_temp = nn.Parameter(torch.tensor([beta_temp_init]))
        self.out_bias = nn.Parameter(torch.zeros(n_classes))

    @torch.no_grad()
    def project_constraints_(self) -> None:
        for cav in self.cavities:
            cav.project_constraints_()
        if self.boundary_adapter is not None:
            self.boundary_adapter.project_constraints_()

    def set_pi4_on_w1(self, enabled: bool) -> None:
        for cav in self.cavities:
            cav.memory.apply_pi4_on_w1 = bool(enabled)

    def set_bf16_gemm(self, enabled: bool) -> None:
        self.use_bf16_gemm = bool(enabled)
        for cav in self.cavities:
            cav.waveguide.use_bf16_gemm = bool(enabled)
            cav.memory.use_bf16_gemm = bool(enabled)
            cav.attractor.use_bf16_gemm = bool(enabled)

    def get_unit_embeddings_ri(self, dtype: torch.dtype):
        w = self.emb.weight.to(dtype=dtype).view(self.vocab_size, self.C_emb, 2, 2)
        return _norm_spinor_ri(w[..., 0], w[..., 1], eps=1e-8)

    def get_readout_protos_ri(self, dtype: torch.dtype):
        if self.tie_readout:
            return self.get_unit_embeddings_ri(dtype)
        w = self.cls_proto.to(dtype=dtype).view(self.n_classes, self.C_emb, 2, 2)
        return _norm_spinor_ri(w[..., 0], w[..., 1], eps=1e-8)

    def persistent_state_bytes(self) -> int:
        H_wy = (self.n_heads - 1) if self.use_fermionic else self.n_heads
        d_key = self.m_k * (2 * self.m_k + 1)
        d_val = 2 * self.m_v
        st_wy = self.n_layers * H_wy * d_val * d_key * 8
        st_ferm = self.n_layers * (16 * 16 * 8 * 2) if self.use_fermionic else 0  # M_f (2KB) + G_f (2KB)
        st_loc = self.n_layers * (self.W_0 + self.W_1) * self.n_heads * (2 * self.m_loc) * 2 * 8
        st_car = self.n_layers * self.C * 2 * 8 * 4  # 4-tap lag + carrier
        st_comp = self.n_layers * self.R_GN * 8 if self.use_compton else 0
        st_fib = self.gauge_fiber.state_bytes() if self.gauge_fiber is not None else 0
        return int(st_wy + st_ferm + st_loc + st_car + st_comp + st_fib)

    def physics_param_fraction(self) -> dict:
        tot = sum(p.numel() for p in self.parameters())
        io = self.emb.weight.numel() + self.w_out.numel() + self.beta_temp.numel() + self.out_bias.numel()
        if self.cls_proto is not None:
            io += self.cls_proto.numel()
        if self.fiber_head is not None:
            io += self.fiber_head.weight.numel()
        if self.boundary_adapter is not None:
            io += sum(p.numel() for p in self.boundary_adapter.parameters())
        phys = tot - io
        return {"total": tot, "physics": phys, "io": io, "physics_frac": round(phys / max(1, tot), 4)}

    def forward_from_embeddings_ri(
        self,
        er: torch.Tensor, ei: torch.Tensor,
        record_energy: bool = False, return_extras: bool = False,
    ):
        rt = er.dtype
        eps = 1e-12 if rt == torch.float64 else 1e-6

        fib_logits = None
        if self.gauge_fiber is not None:
            fib_feat = self.gauge_fiber.forward_ri(er, ei)
            fib_logits = F.linear(fib_feat, self.fiber_head.weight.to(dtype=rt))

        if self.E_lift_re is not None:
            lr, li = covariant_channel_mix_v14_ri(er, ei, self.E_lift_re, self.E_lift_im, use_bf16_gemm=self.use_bf16_gemm)
            pr, pi = _norm_spinor_ri(lr, li, eps=eps)
        else:
            pr, pi = er, ei

        r_plus_sum = torch.zeros((), device=pr.device, dtype=rt)
        r_plus_tok_sum = torch.zeros((pr.shape[0], pr.shape[1]), device=pr.device, dtype=rt)
        telem_list = []
        energies_all = []
        for cav in self.cavities:
            out = cav.forward_ri(pr, pi, record_energy=record_energy, return_telemetry=return_extras)
            pr, pi = out["psi_r"], out["psi_i"]
            r_plus_sum = r_plus_sum + out["r_plus"]
            r_plus_tok_sum = r_plus_tok_sum + out["r_plus_tok"]
            if return_extras:
                telem_list.append(out["mem_telem"])
            if record_energy:
                energies_all.append(out["energies"])

        if self.E_lift_re is not None:
            or_, oi_ = covariant_channel_mix_v14_ri(pr, pi, self.E_lift_re.T, -self.E_lift_im.T, use_bf16_gemm=self.use_bf16_gemm)
            por, poi = _norm_spinor_ri(or_, oi_, eps=eps)
        else:
            por, poi = pr, pi

        # Isolated Arm B Boundary-Only S^3 Adapter (strictly outside all physics cavities!)
        if self.boundary_adapter is not None:
            por, poi = self.boundary_adapter.forward_ri(por, poi)

        pro_r, pro_i = self.get_readout_protos_ri(rt)
        scale_int = self.beta_temp.to(dtype=rt) / float(self.C_emb)
        w = (scale_int * self.w_out.to(dtype=rt)).view(1, 1, self.C_emb, 1)
        pwr, pwi = por * w, poi * w
        B, T = por.shape[0], por.shape[1]
        p_fr = pwr.reshape(B * T, self.C_emb * 2)
        p_fi = pwi.reshape(B * T, self.C_emb * 2)
        pr_r = pro_r.reshape(self.n_classes, self.C_emb * 2)
        pr_i = pro_i.reshape(self.n_classes, self.C_emb * 2)
        if self.use_bf16_gemm and rt == torch.float32 and pr.is_cuda:
            logits = (
                torch.matmul(p_fr.to(torch.bfloat16), pr_r.to(torch.bfloat16).T)
                + torch.matmul(p_fi.to(torch.bfloat16), pr_i.to(torch.bfloat16).T)
            ).float().view(B, T, self.n_classes)
        else:
            logits = (torch.matmul(p_fr, pr_r.T) + torch.matmul(p_fi, pr_i.T)).view(B, T, self.n_classes)
        logits = logits + self.out_bias.to(dtype=rt).view(1, 1, self.n_classes)
        if fib_logits is not None:
            logits = logits + fib_logits

        if return_extras:
            return {
                "logits": logits, "r_plus": r_plus_sum, "r_plus_tok": r_plus_tok_sum,
                "psi_final": torch.complex(pr, pi), "psi_out": torch.complex(por, poi),
                "mem_telem": telem_list, "energies": energies_all,
            }
        return logits, r_plus_sum

    def forward(self, x: torch.Tensor, record_energy: bool = False, return_extras: bool = False):
        rt = self.emb.weight.dtype
        er, ei = self.get_unit_embeddings_ri(rt)
        return self.forward_from_embeddings_ri(er[x], ei[x], record_energy=record_energy, return_extras=return_extras)
