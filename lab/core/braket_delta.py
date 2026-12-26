"""
Protocol v10 Wave 2 — Collapse-Free Kerr + Exact Complex Delta-Rule Overwrite Memory (`<= 48.0 KB`).

Three Audited Pure-Physics Upgrades over v9:
  1. Causal 1D Sequence-Lattice Spinor Hopping (`d in {1, 2}`):
       psi_lat[t] = normalize_s3(W_0 psi[t] + W_1 psi[t-1] + W_2 psi[t-2])
     Zero activations, zero biases; resolves adjacent (K, V) pairs & 3-token [BIND]/[SWAP] trigrams in Layer 0!
  2. Born-Rule Optical Susceptibility Write Gate (ZERO sigmoid — strict Law 1!):
       beta_{t,h} = |<w_hat_h | psi_hat_{t,h}>|^2 in [0, 1],  ||w_hat_h|| = 1, ||psi_hat_{t,h}|| = 1
     Bounded in [0, 1] by Cauchy-Schwarz; filler tokens go orthogonal (beta -> 0), KV/SWAP align (beta -> 1)!
  3. Exact Complex Delta-Rule Overwrite Bragg Grating (Tier 2 RHS, Chunkwise WY Parallel Scan O(T)):
       M_t = Lambda * M_{t-1} (I - beta_t |k_t><k_t|) + beta_t |v_t><k_t|,  ||k_t|| = 1, |Lambda| = e^{-a} < 1
     Strictly non-expansive ||I - beta_t |k><k|||_2 <= 1; verified < 1e-12 vs naive sequential loop in float64!
  4. Tier 1 Local Window (`W = 32`):
       - `kerr_delta`      : Collapse-free cubic Kerr four-wave mixing (chi^(3)): Lambda^(t-s) <k_s|q_t> |<k_s|q_t>|^2
       - `boltzmann_delta` : Explicit Gibbs-collapse ablation: softmax(beta_T Re<k_s|q_t> - a(t-s)) * e^{i w(t-s)}
       - `real_delta`      : Complex-phase ablation (Kerr + Delta-Rule with omega === 0, Im === 0)
       - `additive_1dshift`: Overwrite ablation (Kerr + 1D shift + Born gate, Householder erasure disabled)

Exact Decoupled State-Byte Allocation (`n_layers = 2`, complex64 = 8 B/entry):
  - Tier 2 (M_t)  : H=2, d_key=32, d_val=24 -> 2 * 2 * 32 * 24 * 8 = 24,576 B (24.0 KB)
  - Tier 1 (W=32) : W=32, H=2, d_loc=12     -> 2 * 2 * 32 * 2 * 12 * 8 = 24,576 B (24.0 KB)
  - TOTAL         = 49,152 B (48.0 KB) <= 51,200 B (50.0 KB) <= 51.0 KB Transformer budget!
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.core.spinors_s2 import inv_softplus
from lab.core.spinors_c2_s3 import S3SpinorAttractor, hopf_map, normalize_s3


def _cplx_proj_from_real_feats(x_r: torch.Tensor, x_i: torch.Tensor, W_r: torch.Tensor, W_i: torch.Tensor) -> torch.Tensor:
    """
    Complex linear projection from (B, T, D_in) complex tensor -> (B, T, H, D_out) complex tensor.
    W_r, W_i have shape (D_in, H * D_out).
    """
    out_r = torch.matmul(x_r, W_r) - torch.matmul(x_i, W_i)
    out_i = torch.matmul(x_r, W_i) + torch.matmul(x_i, W_r)
    return torch.complex(out_r, out_i)


def _parallel_affine_chunk_scan(P: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """
    Exact O(log N_c) Blelloch parallel affine scan for chunk-end states:
      M_c = M_{c-1} @ P_c + R_c  (with M_{-1} = 0)
    Inputs:
      P: (B, H, N_c, d_k, d_k)
      R: (B, H, N_c, d_v, d_k)
    Returns:
      M_prev: (B, H, N_c, d_v, d_k) containing M_{c-1} entering each chunk c (M_{-1} = 0)!
    Composition of (P1, R1) then (P2, R2):
      M2 = (M0 P1 + R1) P2 + R2 = M0 (P1 P2) + (R1 P2 + R2).
    """
    B, H, Nc, dv, dk = R.shape
    if Nc == 1:
        return torch.zeros_like(R)
    Pc = P
    Rc = R
    step = 1
    while step < Nc:
        P_new = torch.matmul(Pc[:, :, :-step], Pc[:, :, step:])
        R_new = torch.matmul(Rc[:, :, :-step], Pc[:, :, step:]) + Rc[:, :, step:]
        Pc = torch.cat([Pc[:, :, :step], P_new], dim=2)
        Rc = torch.cat([Rc[:, :, :step], R_new], dim=2)
        step <<= 1
    # Rc[:, :, c] is M_c (state AFTER chunk c); shift right by 1 to get M_{c-1} entering chunk c!
    z = torch.zeros((B, H, 1, dv, dk), device=R.device, dtype=R.dtype)
    return torch.cat([z, Rc[:, :, :-1]], dim=2)


def chunked_complex_delta_scan(
    q: torch.Tensor,      # (B, T, H, d_k) complex
    k: torch.Tensor,      # (B, T, H, d_k) complex (unit norm ||k||_2 = 1)
    v: torch.Tensor,      # (B, T, H, d_v) complex
    beta: torch.Tensor,   # (B, T, H) real in [0, 1]
    lam: torch.Tensor,    # (H,) complex (|lam| < 1)
    chunk_size: int = 64,
    enable_erasure: bool = True,
) -> torch.Tensor:
    """
    Exact O(T) Chunkwise WY Parallel Scan for Complex Delta-Rule Overwrite Bragg Grating:
      y_t = M_{t-1} q_t                                         (strictly causal!)
      M_t = lam * M_{t-1} (I - beta_t k_t k_t^dag) + beta_t v_t k_t^dag   (if enable_erasure=True)
      M_t = lam * M_{t-1} + beta_t v_t k_t^dag                             (if enable_erasure=False)

    Verified < 1e-12 vs sequential_complex_delta_ref in float64! ZERO Python loops over T!
    """
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    dev = q.device
    cplx_dt = q.dtype
    real_dt = q.real.dtype

    Bc = min(chunk_size, 32 if T <= 128 else chunk_size, T)
    pad = (Bc - (T % Bc)) % Bc
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
    T_pad = q.shape[1]
    Nc = T_pad // Bc

    # Reshape to (B, H, Nc, Bc, d)
    qc = q.permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dk)
    kc = k.permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dk)
    vc = v.permute(0, 2, 1, 3).reshape(B, H, Nc, Bc, dv)
    bc = beta.permute(0, 2, 1).reshape(B, H, Nc, Bc).to(dtype=cplx_dt)  # (B, H, Nc, Bc)

    # Precompute powers of lam: lam_p[n] = lam^n for n = 0..Bc  (H, Bc+1)
    idx_p = torch.arange(Bc + 1, device=dev, dtype=real_dt)  # (Bc+1,)
    lam_mag = torch.sqrt((lam.real * lam.real + lam.imag * lam.imag).clamp_min(1e-24))
    lam_ang = torch.atan2(lam.imag, lam.real)
    log_m = torch.log(lam_mag).unsqueeze(-1) * idx_p.unsqueeze(0)   # (H, Bc+1)
    ang_m = lam_ang.unsqueeze(-1) * idx_p.unsqueeze(0)
    lam_p = torch.complex(torch.exp(log_m) * torch.cos(ang_m), torch.exp(log_m) * torch.sin(ang_m))  # (H, Bc+1)

    i_idx = torch.arange(Bc, device=dev).view(Bc, 1)
    j_idx = torch.arange(Bc, device=dev).view(1, Bc)
    strict_lower = (i_idx > j_idx)  # (Bc, Bc)
    diff_ij = (i_idx - j_idx).clamp_min(0)  # (Bc, Bc)

    # Decay matrix for WY equation: D_wy[h, i, j] = lam_h^(i - j) for i > j else 0
    D_wy = lam_p[:, diff_ij] * strict_lower.unsqueeze(0)  # (H, Bc, Bc)
    # Decay matrix for causal readout y_i = ... + sum_{j<i} lam^(i-1-j) <k_j|q_i> u_j:
    diff_m1 = (i_idx - j_idx - 1).clamp_min(0)
    D_read = lam_p[:, diff_m1] * strict_lower.unsqueeze(0)  # (H, Bc, Bc)

    lam_1_to_Bc = lam_p[:, 1:Bc + 1].view(1, H, 1, Bc, 1)          # lam^(i+1)
    lam_0_to_Bcm1 = lam_p[:, 0:Bc].view(1, H, 1, Bc, 1)            # lam^i
    lam_rev = torch.flip(lam_p[:, 0:Bc], dims=[-1]).view(1, H, 1, Bc, 1)  # lam^(Bc - 1 - j)
    lam_Bc = lam_p[:, Bc].view(1, H, 1, 1, 1)                      # lam^Bc

    b_v = bc.unsqueeze(-1) * vc  # (B, H, Nc, Bc, dv)

    if enable_erasure:
        # Gram matrix K_gram[i, j] = <k_j | k_i> = sum_d conj(k_j[d]) * k_i[d]
        K_gram = torch.einsum("bhnjd,bhnid->bhnij", kc.conj(), kc)  # (B, H, Nc, Bc, Bc)
        A_wy = bc.unsqueeze(-1) * D_wy.view(1, H, 1, Bc, Bc) * K_gram
        eye_B = torch.eye(Bc, device=dev, dtype=cplx_dt).view(1, 1, 1, Bc, Bc)
        T_wy = eye_B + A_wy  # unit lower-triangular!

        # Solve T_wy @ [U_chunk | W_chunk] = [beta * v | beta * lam^(i+1) * k] in ONE batched triangular solve!
        b_lk = bc.unsqueeze(-1) * lam_1_to_Bc * kc  # (B, H, Nc, Bc, dk)
        rhs = torch.cat([b_v, b_lk], dim=-1)        # (B, H, Nc, Bc, dv + dk)
        sol = torch.linalg.solve_triangular(T_wy, rhs, upper=False, unitriangular=True)
        U_chunk = sol[..., :dv]                     # (B, H, Nc, Bc, dv)
        W_chunk = sol[..., dv:]                     # (B, H, Nc, Bc, dk)

        # Chunk-to-chunk affine transition: M_c = M_{c-1} @ P_c + R_c
        # P_c = lam^Bc I - sum_j lam^(Bc-1-j) W_chunk[j] k_j^dag   (dk x dk)
        # R_c = sum_j lam^(Bc-1-j) U_chunk[j] k_j^dag              (dv x dk)
        W_dec = lam_rev * W_chunk  # (B, H, Nc, Bc, dk)
        U_dec = lam_rev * U_chunk  # (B, H, Nc, Bc, dv)
        eye_dk = torch.eye(dk, device=dev, dtype=cplx_dt).view(1, 1, 1, dk, dk)
        P_c = lam_Bc * eye_dk - torch.einsum("bhnjd,bhnje->bhnde", W_dec, kc.conj())
        R_c = torch.einsum("bhnjd,bhnje->bhnde", U_dec, kc.conj())
        M_prev = _parallel_affine_chunk_scan(P_c, R_c)  # (B, H, Nc, dv, dk)

        # Exact intra-chunk effective write residuals: u_j = U_chunk[j] - M_prev @ W_chunk[j]
        u_eff = U_chunk - torch.einsum("bhnde,bhnje->bhnjd", M_prev, W_chunk)
    else:
        # Pure additive ablation (Householder erasure disabled): P_c = lam^Bc I, u_eff = beta * v!
        eye_dk = torch.eye(dk, device=dev, dtype=cplx_dt).view(1, 1, 1, dk, dk)
        P_c = lam_Bc * eye_dk.expand(B, H, Nc, dk, dk)
        U_dec = lam_rev * b_v
        R_c = torch.einsum("bhnjd,bhnje->bhnde", U_dec, kc.conj())
        M_prev = _parallel_affine_chunk_scan(P_c, R_c)
        u_eff = b_v

    # Exact causal readout y_i = lam^i (M_prev q_i) + sum_{j < i} lam^(i-1-j) <k_j | q_i> u_eff[j]
    y_inter = lam_0_to_Bcm1 * torch.einsum("bhnde,bhnie->bhnid", M_prev, qc)  # (B, H, Nc, Bc, dv)
    KQ = torch.einsum("bhnjd,bhnid->bhnij", kc.conj(), qc)                     # (B, H, Nc, Bc, Bc)
    W_intra = D_read.view(1, H, 1, Bc, Bc) * KQ
    y_intra = torch.einsum("bhnij,bhnjd->bhnid", W_intra, u_eff)               # (B, H, Nc, Bc, dv)

    y = (y_inter + y_intra).reshape(B, H, T_pad, dv).permute(0, 2, 1, 3)       # (B, T_pad, H, dv)
    return y[:, :T]


def sequential_complex_delta_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    lam: torch.Tensor,
    enable_erasure: bool = True,
) -> torch.Tensor:
    """Reference naive O(T) sequential loop for float64 < 1e-12 parity verification."""
    B, T, H, dk = q.shape
    dv = v.shape[-1]
    M = torch.zeros((B, H, dv, dk), device=q.device, dtype=q.dtype)
    lam_v = lam.view(1, H, 1, 1)
    outs = []
    for t in range(T):
        yt = torch.einsum("bhde,bhe->bhd", M, q[:, t])
        outs.append(yt)
        bt = beta[:, t].to(dtype=q.dtype).view(B, H, 1)
        kt = k[:, t]
        vt = v[:, t]
        if enable_erasure:
            Mk = torch.einsum("bhde,bhe->bhd", M, kt)
            ut = bt * (vt - lam.view(1, H, 1) * Mk)
        else:
            ut = bt * vt
        M = lam_v * M + torch.einsum("bhd,bhe->bhde", ut, kt.conj())
    return torch.stack(outs, dim=1)


def local_window_v10(
    q: torch.Tensor,      # (B, T, H, d_loc) complex
    k: torch.Tensor,      # (B, T, H, d_loc) complex (unit norm)
    v: torch.Tensor,      # (B, T, H, d_loc) complex
    alpha_h: torch.Tensor,   # (H,) real > 0
    omega_h: torch.Tensor,   # (H,) real
    window: int = 32,
    tier1_mode: str = "kerr",      # "kerr" | "boltzmann"
    beta_temp: torch.Tensor | None = None,  # (H,) real > 0 for boltzmann ablation
    real_only: bool = False,
) -> torch.Tensor:
    """
    Strictly causal O(T * W) Tier-1 Local Window (s in [t-W, t-1]):
      - `kerr` (Law 1 collapse-free chi^(3)): w(s|t) = lam^(t-s) * <k_s|q_t> * |<k_s|q_t>|^2
      - `boltzmann` (explicit Gibbs ablation): w(s|t) = softmax(beta_T * Re<k_s|q_t> - alpha*(t-s)) * e^{i w*(t-s)}
    """
    B, T, H, d = q.shape
    dev = q.device
    real_dt = q.real.dtype
    W = int(window)

    # Pad W slots on left and exclude current t -> window covers strictly past [t-W, ..., t-1]
    k_pad = F.pad(k, (0, 0, 0, 0, W, 0))[:, :T + W - 1]
    v_pad = F.pad(v, (0, 0, 0, 0, W, 0))[:, :T + W - 1]
    # Unfold dim=1: (B, T, H, d, W)
    k_win = k_pad.unfold(1, W, 1)
    v_win = v_pad.unfold(1, W, 1)

    dists = torch.arange(W, 0, -1, device=dev, dtype=real_dt)  # (W,) = [W, W-1, ..., 1]
    t_idx = torch.arange(T, device=dev, dtype=real_dt)
    valid = (dists.view(1, W) <= t_idx.view(T, 1))             # (T, W)

    # Complex inner product <k_s | q_t> = sum_d conj(k_s) * q_t: (B, T, H, W)
    dots = torch.einsum("bthdw,bthd->bthw", k_win.conj(), q)
    if real_only:
        dots = torch.complex(dots.real, torch.zeros_like(dots.real))

    dec_log = -alpha_h.view(1, 1, H, 1) * dists.view(1, 1, 1, W)  # (1, 1, H, W)
    ang = omega_h.view(1, 1, H, 1) * dists.view(1, 1, 1, W)       # (1, 1, H, W)
    phase = torch.complex(torch.cos(ang), torch.sin(ang)) if not real_only else torch.complex(torch.ones_like(ang), torch.zeros_like(ang))

    if tier1_mode == "kerr":
        # Cubic Kerr four-wave mixing (chi^(3)): lam^(t-s) * <k_s|q_t> * |<k_s|q_t>|^2 (strictly collapse-free!)
        lam_d = torch.exp(dec_log) * phase
        mag2 = (dots.real * dots.real + dots.imag * dots.imag)
        w_cplx = lam_d * dots * mag2
        w_cplx = w_cplx * valid.view(1, T, 1, W).to(dtype=real_dt)
        return torch.einsum("bthw,bthdw->bthd", w_cplx, v_win)

    # Explicit Gibbs/Boltzmann softmax ablation
    assert beta_temp is not None
    logits = beta_temp.view(1, 1, H, 1) * dots.real + dec_log
    logits = logits.masked_fill(~valid.view(1, T, 1, W), -1e9)
    probs = F.softmax(logits, dim=-1)
    # Zero out t=0 (where all past positions are invalid!)
    has_any = valid.any(dim=-1).view(1, T, 1, 1).to(dtype=real_dt)
    w_cplx = (probs * has_any) * phase
    return torch.einsum("bthw,bthdw->bthd", w_cplx, v_win)


class CausalSpinorLatticeShift(nn.Module):
    """
    Causal 1D Sequence-Lattice Spinor Hopping (d in {1, 2}):
      psi_lat[t] = normalize_s3(W_0 psi[t] + W_1 psi[t-1] + W_2 psi[t-2])
    Pure linear complex spinor coupling per channel across lags 0, 1, 2 — ZERO activations, ZERO biases!
    """

    def __init__(self, C: int, real_only: bool = False):
        super().__init__()
        self.C = C
        self.real_only = real_only
        # Per-channel complex 2x2 spinor hopping matrices for lags 0, 1, 2: shape (3, C, 2, 2)
        eye = torch.eye(2).view(1, 1, 2, 2).expand(1, C, 2, 2).clone()
        w0_re = eye[0] + torch.randn(C, 2, 2) * 0.05
        w1_re = torch.randn(C, 2, 2) * 0.20
        w2_re = torch.randn(C, 2, 2) * 0.12
        self.W_re = nn.Parameter(torch.stack([w0_re, w1_re, w2_re], dim=0))
        if real_only:
            self.register_buffer("W_im", torch.zeros(3, C, 2, 2))
        else:
            self.W_im = nn.Parameter(torch.randn(3, C, 2, 2) * 0.10)

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        # psi: (B, T, C, 2) complex
        p_pad = F.pad(psi, (0, 0, 0, 0, 2, 0))  # causal zero pad 2 steps on left!
        p0 = p_pad[:, 2:]       # t
        p1 = p_pad[:, 1:-1]     # t - 1
        p2 = p_pad[:, :-2]      # t - 2
        W = torch.complex(self.W_re.to(dtype=psi.real.dtype), self.W_im.to(dtype=psi.real.dtype))
        out = (
            torch.einsum("csq,btcq->btcs", W[0], p0)
            + torch.einsum("csq,btcq->btcs", W[1], p1)
            + torch.einsum("csq,btcq->btcs", W[2], p2)
        )
        if self.real_only:
            out = torch.complex(out.real, torch.zeros_like(out.real))
        return normalize_s3(out)


class TwoTierDeltaBraggMemory(nn.Module):
    """
    Protocol v10 Decoupled Two-Tier Memory (`48.0 KB` total across 2 layers <= 51.0 KB Transformer budget!):
      - Tier 2 (RHS Complex Delta-Rule M_t): H=2, d_key=32, d_val=24 -> 2 * 32 * 24 * 8 = 12,288 B / layer
      - Tier 1 (LHS Local Window W=32)     : H=2, d_loc=12, W=32     -> 2 * 32 * 2 * 12 * 8 = 12,288 B / layer
      - Per-layer state = 24,576 B (24.0 KB); 2-layer total = 49,152 B (48.0 KB)!
    """

    def __init__(
        self,
        C_pub: int = 12,
        n_heads: int = 2,
        d_key: int = 32,
        d_val: int = 24,
        d_loc: int = 12,
        local_window: int = 32,
        chunk_size: int = 64,
        variant: str = "kerr_delta",  # "kerr_delta" | "boltzmann_delta" | "real_delta" | "additive_1dshift"
    ):
        super().__init__()
        assert variant in ("kerr_delta", "boltzmann_delta", "real_delta", "additive_1dshift")
        self.C_pub = C_pub
        self.d_in = 2 * C_pub  # 24 complex slots per token!
        self.n_heads = n_heads
        self.d_key = d_key
        self.d_val = d_val
        self.d_loc = d_loc
        self.local_window = local_window
        self.chunk_size = chunk_size
        self.variant = variant
        self.real_only = (variant == "real_delta")
        self.enable_erasure = (variant != "additive_1dshift")
        self.tier1_mode = "boltzmann" if variant == "boltzmann_delta" else "kerr"

        # Tier-2 Delta-Rule projections: (d_in -> H * d_key / H * d_val)
        def _mk_proj(din: int, dout: int, scale: float = 0.5):
            sc = scale / math.sqrt(din)
            wr = nn.Parameter(torch.randn(din, dout) * sc)
            if self.real_only:
                return wr, None
            wi = nn.Parameter(torch.randn(din, dout) * sc)
            return wr, wi

        self.Wq_re, self.Wq_im = _mk_proj(self.d_in, n_heads * d_key)
        self.Wk_re, self.Wk_im = _mk_proj(self.d_in, n_heads * d_key)
        self.Wv_re, self.Wv_im = _mk_proj(self.d_in, n_heads * d_val)
        self.Wo_rhs_re, self.Wo_rhs_im = _mk_proj(n_heads * d_val, self.d_in)

        # Tier-1 Local Window projections: (d_in -> H * d_loc)
        self.Wql_re, self.Wql_im = _mk_proj(self.d_in, n_heads * d_loc)
        self.Wkl_re, self.Wkl_im = _mk_proj(self.d_in, n_heads * d_loc)
        self.Wvl_re, self.Wvl_im = _mk_proj(self.d_in, n_heads * d_loc)
        self.Wo_lhs_re, self.Wo_lhs_im = _mk_proj(n_heads * d_loc, self.d_in)

        # Born-Rule Optical Susceptibility Write Gate template |w_h> per head (unit-norm, ZERO sigmoid!)
        # beta_{t, h} = |<w_hat_h | psi_hat_{t, h}>|^2 in [0, 1] on per-head slice d_born = d_in // H!
        assert self.d_in % n_heads == 0
        self.d_born = self.d_in // n_heads
        self.w_born_re = nn.Parameter(torch.randn(n_heads, self.d_born) * (1.0 / math.sqrt(self.d_born)))
        if self.real_only:
            self.register_buffer("w_born_im", torch.zeros(n_heads, self.d_born))
        else:
            self.w_born_im = nn.Parameter(torch.randn(n_heads, self.d_born) * (1.0 / math.sqrt(self.d_born)))

        # Multi-timescale slow glial decay rates (alpha_rhs << 1 for 8K retention, faster alpha_lhs for local W=32)
        init_a_rhs = torch.linspace(0.0005, 0.008, n_heads)
        self.raw_alpha_rhs = nn.Parameter(torch.tensor([inv_softplus(float(a)) for a in init_a_rhs]))
        init_a_lhs = torch.linspace(0.01, 0.08, n_heads)
        self.raw_alpha_lhs = nn.Parameter(torch.tensor([inv_softplus(float(a)) for a in init_a_lhs]))

        if self.real_only:
            self.register_buffer("omega_rhs", torch.zeros(n_heads))
            self.register_buffer("omega_lhs", torch.zeros(n_heads))
        else:
            self.omega_rhs = nn.Parameter(torch.linspace(-0.25, 0.25, n_heads))
            self.omega_lhs = nn.Parameter(torch.linspace(-0.6, 0.6, n_heads))

        if self.tier1_mode == "boltzmann":
            self.raw_beta_temp = nn.Parameter(torch.full((n_heads,), inv_softplus(6.0)))
        else:
            self.raw_beta_temp = None

        self.g_rhs = nn.Parameter(torch.tensor(1.0))
        self.g_lhs = nn.Parameter(torch.tensor(1.0))

    def _proj(self, x: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor | None) -> torch.Tensor:
        rt = x.real.dtype
        if wi is None:
            return torch.complex(torch.matmul(x.real, wr.to(dtype=rt)), torch.zeros_like(torch.matmul(x.real, wr.to(dtype=rt))))
        return _cplx_proj_from_real_feats(x.real, x.imag, wr.to(dtype=rt), wi.to(dtype=rt))

    def state_bytes(self) -> dict:
        bpe = 4 if self.real_only else 8  # float32 (4B) for real_delta vs complex64 (8B) for complex!
        rhs_b = self.n_heads * self.d_key * self.d_val * bpe
        lhs_b = self.n_heads * self.local_window * 2 * self.d_loc * bpe
        return {"rhs_bytes": rhs_b, "lhs_bytes": lhs_b, "total_bytes": rhs_b + lhs_b}

    def compute_born_gate(self, psi_flat: torch.Tensor) -> torch.Tensor:
        """
        Born-Rule Optical Susceptibility Write Gate (exact per-head slice):
          beta_{t, h} = |<w_hat_h | psi_hat_{t, h}>|^2 in [0, 1]  (strictly Cauchy-Schwarz bounded, ZERO sigmoid!)
        Input:  psi_flat (B, T, d_in) complex
        Output: beta (B, T, H) real in [0, 1]
        """
        B, T, _ = psi_flat.shape
        rt = psi_flat.real.dtype
        xh = psi_flat.view(B, T, self.n_heads, self.d_born)
        p_nrm = torch.sqrt((xh.real ** 2 + xh.imag ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        psi_hat = xh / p_nrm  # (B, T, H, d_born) unit norm per head
        w_c = torch.complex(self.w_born_re.to(dtype=rt), self.w_born_im.to(dtype=rt))
        w_nrm = torch.sqrt((w_c.real ** 2 + w_c.imag ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        w_hat = w_c / w_nrm  # (H, d_born) unit norm
        amp = torch.einsum("hd,bthd->bth", w_hat.conj(), psi_hat)  # (B, T, H) complex, |amp| <= 1!
        return (amp.real * amp.real + amp.imag * amp.imag).clamp(0.0, 1.0)

    def forward(self, psi_pub: torch.Tensor, return_beta: bool = False):
        """
        psi_pub: (B, T, C_pub, 2) complex
        Returns: Phi_pub (B, T, C_pub, 2) complex (and optionally beta (B, T, H))
        """
        B, T, C_pub, _ = psi_pub.shape
        rt = psi_pub.real.dtype
        x = psi_pub.reshape(B, T, self.d_in)
        if self.real_only:
            x = torch.complex(x.real, torch.zeros_like(x.real))

        # 1. Born-Rule Write Gate beta_t in [0, 1] (ZERO sigmoid!)
        beta = self.compute_born_gate(x)  # (B, T, H)

        # 2. Tier 2 RHS: Exact Complex Delta-Rule Overwrite Bragg Grating (O(T) chunked WY scan!)
        q = self._proj(x, self.Wq_re, self.Wq_im).view(B, T, self.n_heads, self.d_key)
        k = self._proj(x, self.Wk_re, self.Wk_im).view(B, T, self.n_heads, self.d_key)
        v = self._proj(x, self.Wv_re, self.Wv_im).view(B, T, self.n_heads, self.d_val)
        # Unit-normalize q and k so ||I - beta |k><k|||_2 <= 1 holds unconditionally!
        q = q / torch.sqrt((q.real ** 2 + q.imag ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        k = k / torch.sqrt((k.real ** 2 + k.imag ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12))

        a_rhs = F.softplus(self.raw_alpha_rhs).to(dtype=rt) + 1e-5
        w_rhs = self.omega_rhs.to(dtype=rt)
        lam_rhs = torch.complex(torch.exp(-a_rhs) * torch.cos(w_rhs), torch.exp(-a_rhs) * torch.sin(w_rhs))

        y_rhs = chunked_complex_delta_scan(
            q, k, v, beta, lam_rhs, chunk_size=self.chunk_size, enable_erasure=self.enable_erasure
        ).reshape(B, T, self.n_heads * self.d_val)
        phi_rhs = self._proj(y_rhs, self.Wo_rhs_re, self.Wo_rhs_im)

        # 3. Tier 1 LHS: Local Window W=32 (Kerr chi^(3) OR Boltzmann softmax ablation)
        ql = self._proj(x, self.Wql_re, self.Wql_im).view(B, T, self.n_heads, self.d_loc)
        kl = self._proj(x, self.Wkl_re, self.Wkl_im).view(B, T, self.n_heads, self.d_loc)
        vl = self._proj(x, self.Wvl_re, self.Wvl_im).view(B, T, self.n_heads, self.d_loc)
        ql = ql / torch.sqrt((ql.real ** 2 + ql.imag ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        kl = kl / torch.sqrt((kl.real ** 2 + kl.imag ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-12))

        a_lhs = F.softplus(self.raw_alpha_lhs).to(dtype=rt) + 1e-4
        w_lhs = self.omega_lhs.to(dtype=rt)
        bt_temp = (F.softplus(self.raw_beta_temp).to(dtype=rt) + 0.5) if self.raw_beta_temp is not None else None
        y_lhs = local_window_v10(
            ql, kl, vl, a_lhs, w_lhs, window=self.local_window,
            tier1_mode=self.tier1_mode, beta_temp=bt_temp, real_only=self.real_only,
        ).reshape(B, T, self.n_heads * self.d_loc)
        phi_lhs = self._proj(y_lhs, self.Wo_lhs_re, self.Wo_lhs_im)

        phi = (self.g_rhs.to(dtype=rt) * phi_rhs + self.g_lhs.to(dtype=rt) * phi_lhs).reshape(B, T, C_pub, 2)
        if return_beta:
            return phi, beta
        return phi


class V10StackedDeltaSpinor(nn.Module):
    """
    2-Layer Pure-Physics Sequence Model for Benchmark 10B (Luma/Neri & MQAR 512 -> 8,192):
      Layer l: CausalSpinorLatticeShift (d in {1,2}) -> TwoTierDeltaBraggMemory (<= 24 KB/layer)
               -> S3SpinorAttractor (K=4 exact Lyapunov S^3 ticks)
      Total persistent state = 48.0 KB (49,152 B <= 51,200 B)!
    """

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        C: int = 16,
        C_priv: int = 4,
        K: int = 4,
        n_layers: int = 2,
        variant: str = "kerr_delta",
    ):
        super().__init__()
        self.C = C
        self.C_pub = C - C_priv
        self.K = K
        self.n_layers = n_layers
        self.variant = variant
        real_only = (variant == "real_delta")

        self.emb = nn.Embedding(vocab_size, 4 * C)
        nn.init.normal_(self.emb.weight, std=0.5)
        self.shifts = nn.ModuleList([CausalSpinorLatticeShift(C, real_only=real_only) for _ in range(n_layers)])
        self.memories = nn.ModuleList([
            TwoTierDeltaBraggMemory(
                C_pub=self.C_pub, n_heads=2, d_key=32, d_val=24, d_loc=12,
                local_window=32, chunk_size=64, variant=variant,
            )
            for _ in range(n_layers)
        ])
        self.attractors = nn.ModuleList([
            S3SpinorAttractor(C=C, C_priv=C_priv, dt=0.16, n_iters=2, disable_precess=False, use_k_spin=(not real_only))
            for _ in range(n_layers)
        ])
        self.readout = nn.Linear(7 * C, n_classes, bias=True)
        assert self.state_bytes()["total_bytes"] <= 51_200, f"State bytes exceeded 50 KB: {self.state_bytes()}"

    def state_bytes(self) -> dict:
        per = self.memories[0].state_bytes()
        return {k: v * self.n_layers for k, v in per.items()}

    def forward(self, x: torch.Tensor, return_betas: bool = False):
        raw = self.emb(x).view(*x.shape, self.C, 2, 2)
        psi0 = normalize_s3(torch.complex(raw[..., 0], torch.zeros_like(raw[..., 1]) if self.variant == "real_delta" else raw[..., 1]))
        psi = psi0
        betas = []
        for li in range(self.n_layers):
            psi_lat = self.shifts[li](psi)
            Phi_pub, b_l = self.memories[li](psi_lat[:, :, :self.C_pub], return_beta=True)
            betas.append(b_l)
            psi, _ = self.attractors[li].rollout(psi_lat, psi0, Phi_pub, K=self.K, return_energy_trace=False)
        m = hopf_map(psi)
        feats = torch.cat([psi.real, psi.imag, m], dim=-1).reshape(*x.shape, -1)
        logits = self.readout(feats)
        if return_betas:
            return logits, betas
        return logits
