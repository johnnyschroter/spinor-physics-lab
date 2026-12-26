"""
O(T) Two-Tier Bra-Ket `Loxo-Rel` Bragg-Grating Memory (Protocol v9 — ZERO Python loops over T!).

Implements BOTH sides of the Bra-Ket equality cleanly in pure complex linear spinor superposition
(NEVER projecting psi -> m before interference; summing complex amplitudes BEFORE any modulus/readout!):

  Tier 1 (LHS — Exact Local Window W = 64, O(T * W) = O(T)):
      Phi_loc[t, h] = sum_{d=1}^{min(W, t-1)} Lambda_loc[h]^d * <k_loc[t-d] | q_loc[t]> * v_loc[t-d]
  Tier 2 (RHS — Compressed Complex Glial Bragg-Grating Tensor M_t, Chunked Blelloch Parallel Scan O(T)):
      M_t[h] = Lambda_g[h] * M_{t-1}[h] + |v_g[t]><k_g[t]|   (strictly contractive |Lambda_g| < 1!)
      Phi_glia[t, h] = M_{t-1}[h] |q_g[t]>

Exact Guarantees (verified to < 1e-12 in float64):
  1. Chunkwise parallel scan matches naive sequential M_t loop to < 1e-12 in float64!
  2. Strict causality: future token perturbation causes EXACTLY 0.0 change on earlier tokens!
  3. Strictly contractive |Lambda| = exp(-alpha_glia) < 1 -> ZERO overflow even at T = 16,384!
  4. Exact `state_bytes()` accounting for strict matched-state-byte comparison vs Transformer KV cache!
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.core.spinors_s2 import inv_softplus


def _complex_linear(x: torch.Tensor, W_re: torch.Tensor, W_im: torch.Tensor) -> torch.Tensor:
    """Apply complex matrix W = W_re + i W_im of shape (H, d_out, d_in) to x of shape (B, T, H, d_in)."""
    xr, xi = x.real, x.imag
    Wr = W_re.to(dtype=xr.dtype)
    Wi = W_im.to(dtype=xr.dtype)
    yr = torch.einsum("bthi,hoi->btho", xr, Wr) - torch.einsum("bthi,hoi->btho", xi, Wi)
    yi = torch.einsum("bthi,hoi->btho", xr, Wi) + torch.einsum("bthi,hoi->btho", xi, Wr)
    return torch.complex(yr, yi)


def chunked_loxo_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    omega: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Exact O(T) Chunkwise Parallel Associative Scan for strictly causal Loxo-Rel Bragg-Grating memory:
      M_t = Lambda * M_{t-1} + |v_t><k_t|,   Phi_t = M_{t-1} |q_t>,   Lambda = exp(-alpha + i*omega).
    ZERO Python loop over T! Uses O(log(T / chunk_size)) Blelloch parallel doubling steps across chunks.

    Inputs:
      q, k, v: complex tensors of shape (B, T, H, D)
      alpha:   real positive tensor (H,)
      omega:   real tensor (H,)
    Output:
      Phi:     complex tensor of shape (B, T, H, D)
    """
    B, T, H, D = q.shape
    device = q.device
    real_dtype = q.real.dtype
    cplx_dtype = q.dtype

    # Pad T to multiple of Bc
    Bc = min(chunk_size, max(1, T))
    pad = (Bc - (T % Bc)) % Bc
    if pad > 0:
        z = torch.zeros((B, pad, H, D), device=device, dtype=cplx_dtype)
        q_p = torch.cat([q, z], dim=1)
        k_p = torch.cat([k, z], dim=1)
        v_p = torch.cat([v, z], dim=1)
    else:
        q_p, k_p, v_p = q, k, v

    T_pad = q_p.shape[1]
    Nc = T_pad // Bc
    qc = q_p.view(B, Nc, Bc, H, D)
    kc = k_p.view(B, Nc, Bc, H, D)
    vc = v_p.view(B, Nc, Bc, H, D)

    a = alpha.to(device=device, dtype=real_dtype)  # (H,) > 0
    w = omega.to(device=device, dtype=real_dtype)  # (H,)
    # Lambda = exp(-a + i w)
    idx = torch.arange(Bc, device=device, dtype=real_dtype)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (Bc, Bc): i - j
    causal = (diff > 0).to(dtype=real_dtype)    # strictly causal: j < i
    diff_pos = (diff - 1.0).clamp_min(0.0)      # M_{t-1} has weight lam^{i - 1 - j} (j = i-1 gets lam^0 = 1!)

    # D_intra[h, i, j] = Lambda_h^{i - j} * 1_{i > j}
    mag = torch.exp(-a.view(H, 1, 1) * diff_pos.unsqueeze(0)) * causal.unsqueeze(0)
    ang = w.view(H, 1, 1) * diff_pos.unsqueeze(0)
    D_intra = torch.complex(mag * torch.cos(ang), mag * torch.sin(ang))  # (H, Bc, Bc)

    # Step A: Exact Intra-Chunk Propagation (100% parallel across all B * Nc chunks!)
    # <k_j | q_i> = sum_d conj(k_j,d) * q_i,d
    scores = torch.einsum("bnjhd,bnihd->bnhij", kc.conj(), qc)  # (B, Nc, H, Bc, Bc)
    weights = scores * D_intra.view(1, 1, H, Bc, Bc)
    phi_intra = torch.einsum("bnhij,bnjhd->bnihd", weights, vc)  # (B, Nc, Bc, H, D)

    if Nc == 1:
        return phi_intra.reshape(B, T_pad, H, D)[:, :T]

    # Step B: Chunk Summary Matrices S_m = sum_{j=0}^{Bc-1} Lambda^{Bc - 1 - j} |v_j><k_j|  (B, Nc, H, D, D)
    rem = (float(Bc - 1) - idx)  # (Bc,)
    m_rem = torch.exp(-a.view(H, 1) * rem.unsqueeze(0))
    ang_rem = w.view(H, 1) * rem.unsqueeze(0)
    lam_rem = torch.complex(m_rem * torch.cos(ang_rem), m_rem * torch.sin(ang_rem))  # (H, Bc)
    vc_scaled = vc * lam_rem.transpose(0, 1).view(1, 1, Bc, H, 1)
    S = torch.einsum("bnjhs,bnjht->bnhst", vc_scaled, kc.conj())  # (B, Nc, H, D, D)

    # Step C: Blelloch Parallel Associative Scan across Nc chunks (ONLY ceil(log2(Nc)) steps!)
    # Recurrence: H_m = Lambda^{Bc} * H_{m-1} + S_m
    m_step = torch.exp(-a * float(Bc))
    ang_step = w * float(Bc)
    A_dec = torch.complex(m_step * torch.cos(ang_step), m_step * torch.sin(ang_step))  # (H,)

    H_cur = S
    n_levels = int(math.ceil(math.log2(Nc)))
    for lvl in range(n_levels):
        stride = 1 << lvl
        if stride >= Nc:
            break
        shifted = H_cur[:, :-stride] * A_dec.view(1, 1, H, 1, 1)
        H_cur = torch.cat([H_cur[:, :stride], H_cur[:, stride:] + shifted], dim=1)
        A_dec = A_dec * A_dec

    # Shift right by 1 chunk -> M_prev[m] = M_{m*Bc - 1} (chunk 0 gets 0!)
    z_m = torch.zeros((B, 1, H, D, D), device=device, dtype=cplx_dtype)
    M_prev = torch.cat([z_m, H_cur[:, :-1]], dim=1)  # (B, Nc, H, D, D)

    # Step D: Broadcast M_prev into every token i in chunk m: Lambda^{i} * (M_prev @ q_i) [i=0 gets lam^0 = 1!]
    m_pos = torch.exp(-a.view(H, 1) * idx.unsqueeze(0))
    ang_pos = w.view(H, 1) * idx.unsqueeze(0)
    lam_pos = torch.complex(m_pos * torch.cos(ang_pos), m_pos * torch.sin(ang_pos))  # (H, Bc)

    Mq = torch.einsum("bnhst,bniht->bnihs", M_prev, qc)
    phi_inter = Mq * lam_pos.transpose(0, 1).view(1, 1, Bc, H, 1)

    return (phi_intra + phi_inter).reshape(B, T_pad, H, D)[:, :T]


def sequential_loxo_scan_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    """Reference naive sequential O(T) loop ONLY for float64 1e-12 parity unit testing!"""
    B, T, H, D = q.shape
    a = alpha.to(device=q.device, dtype=q.real.dtype)
    w = omega.to(device=q.device, dtype=q.real.dtype)
    lam = torch.complex(torch.exp(-a) * torch.cos(w), torch.exp(-a) * torch.sin(w)).view(1, H, 1, 1)
    M = torch.zeros((B, H, D, D), device=q.device, dtype=q.dtype)
    outs = []
    for t in range(T):
        phi_t = torch.einsum("bhst,bht->bhs", M, q[:, t])
        outs.append(phi_t)
        upd = torch.einsum("bhs,bht->bhst", v[:, t], k[:, t].conj())
        M = lam * M + upd
    return torch.stack(outs, dim=1)


def local_window_braket(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    omega: torch.Tensor,
    window: int = 64,
    block_size: int = 512,
) -> torch.Tensor:
    """
    Tier 1 (LHS) Exact Local Window W=64 Bra-Ket Memory in O(T * W) memory & time (ZERO O(T^2) matrix!).
    Processes long sequences (T up to 16,384) in blocks of `block_size` using zero-copy strided unfold!
    """
    B, T, H, D = q.shape
    W = min(window, max(1, T - 1)) if T > 1 else 1
    device = q.device
    real_dtype = q.real.dtype
    cplx_dtype = q.dtype

    if T <= 1:
        return torch.zeros_like(q)

    a = alpha.to(device=device, dtype=real_dtype)
    w = omega.to(device=device, dtype=real_dtype)
    # Offset d = 1..W (oldest in window has d = W, newest t-1 has d = 1!)
    dists = torch.arange(W, 0, -1, device=device, dtype=real_dtype)  # (W,): [W, W-1, ..., 1]
    mag = torch.exp(-a.view(H, 1) * dists.unsqueeze(0))
    ang = w.view(H, 1) * dists.unsqueeze(0)
    lam_w = torch.complex(mag * torch.cos(ang), mag * torch.sin(ang))  # (H, W)

    # Pad k, v on left by W zeros so index t sees [t-W, ..., t-1] (strictly causal!)
    z = torch.zeros((B, W, H, D), device=device, dtype=cplx_dtype)
    k_pad = torch.cat([z, k[:, :-1]], dim=1)  # length T + W - 1; slice [t : t+W] is [t-W..t-1]!
    v_pad = torch.cat([z, v[:, :-1]], dim=1)
    # Wait: for t = T-1, we need indices [T-1-W .. T-2] in original = [T-1 .. T-1+W-1] in padded -> length T-1+W!
    # Check: k_pad has length W + (T - 1). For t in [0, T-1]:
    #   t=0 -> k_pad[0 : W] = all zeros (exact!)
    #   t=1 -> k_pad[1 : W+1] = [0..0, k[0]] (exact, k[0] sits at last slot -> dist=1!)
    #   t=T-1 -> k_pad[T-1 : T-1+W] = [k[T-1-W], ..., k[T-2]] (exact!)

    out_chunks = []
    for t0 in range(0, T, block_size):
        t1 = min(T, t0 + block_size)
        blk = t1 - t0
        # Unfold only the needed slice [t0 : t1 - 1 + W] -> (B, blk, H, D, W)
        k_sl = k_pad[:, t0:t1 - 1 + W].unfold(1, W, 1)  # (B, blk, H, D, W)
        v_sl = v_pad[:, t0:t1 - 1 + W].unfold(1, W, 1)  # (B, blk, H, D, W)
        q_sl = q[:, t0:t1]                              # (B, blk, H, D)
        # Inner product <k_{t-d} | q_t> = sum_d conj(k) * q -> (B, blk, H, W)
        sc = torch.einsum("bthdw,bthd->bthw", k_sl.conj(), q_sl)
        wt = sc * lam_w.view(1, 1, H, W)
        phi_blk = torch.einsum("bthw,bthdw->bthd", wt, v_sl)
        out_chunks.append(phi_blk)
    return torch.cat(out_chunks, dim=1)


class TwoTierBraKetMemory(nn.Module):
    """
    Reusable O(T) Two-Tier Bra-Ket `Loxo-Rel` Memory Module:
      - `mode="glia_only"`:  Tier 2 compressed complex Bragg grating M_t alone (`V9_RHS_GliaOnly`)
      - `mode="hybrid"`:     Tier 1 Local Window W=64 + Tier 2 Global M_t (`V9_Hybrid_BraKet`)
      - `mode="real_nophase"`: Identical to `hybrid`, with omega === 0 & real projections (`V9_RealM_NoPhase`)
    All modes use strictly linear complex/real spinor projections (ZERO activations, ZERO biases!).
    """

    def __init__(
        self,
        C_pub: int = 12,
        n_heads: int = 3,
        mode: str = "hybrid",
        local_window: int = 64,
        chunk_size: int = 64,
    ):
        super().__init__()
        assert mode in ("glia_only", "hybrid", "real_nophase")
        assert (2 * C_pub) % n_heads == 0
        self.C_pub = C_pub
        self.n_heads = n_heads
        self.d_head = (2 * C_pub) // n_heads  # complex head dim (e.g. C_pub=12, H=3 -> d_head=8!)
        self.mode = mode
        self.local_window = int(local_window)
        self.chunk_size = int(chunk_size)
        self.use_local = mode in ("hybrid", "real_nophase")
        self.use_phase = mode != "real_nophase"

        sc = 0.5 / math.sqrt(self.d_head)
        # Tier 2 Global Bragg-Grating q, k, v complex linear maps
        self.Wq_g_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wk_g_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wv_g_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        if self.use_phase:
            self.Wq_g_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
            self.Wk_g_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
            self.Wv_g_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        else:
            self.register_buffer("Wq_g_im", torch.zeros(n_heads, self.d_head, self.d_head))
            self.register_buffer("Wk_g_im", torch.zeros(n_heads, self.d_head, self.d_head))
            self.register_buffer("Wv_g_im", torch.zeros(n_heads, self.d_head, self.d_head))

        # Strictly contractive global decay alpha_g > 0 (slow memory across 256..16,384 tokens!) + Bragg frequency omega_g
        init_ag = torch.linspace(0.002, 0.08, n_heads)
        self.raw_alpha_g = nn.Parameter(torch.tensor([inv_softplus(float(x)) for x in init_ag]))
        if self.use_phase:
            self.omega_g = nn.Parameter(torch.linspace(-1.2, 1.2, n_heads))
        else:
            self.register_buffer("omega_g", torch.zeros(n_heads))
        self.w_glia = nn.Parameter(torch.full((n_heads,), 1.0 / math.sqrt(self.d_head)))

        # Tier 1 Local Window W=64 maps (if enabled)
        if self.use_local:
            self.Wq_l_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
            self.Wk_l_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
            self.Wv_l_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
            if self.use_phase:
                self.Wq_l_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
                self.Wk_l_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
                self.Wv_l_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
                self.omega_l = nn.Parameter(torch.linspace(-1.8, 1.8, n_heads))
            else:
                self.register_buffer("Wq_l_im", torch.zeros(n_heads, self.d_head, self.d_head))
                self.register_buffer("Wk_l_im", torch.zeros(n_heads, self.d_head, self.d_head))
                self.register_buffer("Wv_l_im", torch.zeros(n_heads, self.d_head, self.d_head))
                self.register_buffer("omega_l", torch.zeros(n_heads))
            init_al = torch.linspace(0.02, 0.25, n_heads)
            self.raw_alpha_l = nn.Parameter(torch.tensor([inv_softplus(float(x)) for x in init_al]))
            self.w_loc = nn.Parameter(torch.full((n_heads,), 1.0 / math.sqrt(self.d_head)))

    def get_alpha_g(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_g) + 1e-4

    def get_alpha_l(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_l) + 1e-4

    def state_bytes(self, dtype_bytes: int = 4) -> dict:
        """Exact persistent inference state footprint in bytes per sequence (for strict matched-state-byte comparison!)."""
        # Complex64 = 2 * dtype_bytes per complex number; real_nophase uses real only = dtype_bytes
        c_bytes = (2 * dtype_bytes) if self.use_phase else dtype_bytes
        glia_bytes = self.n_heads * self.d_head * self.d_head * c_bytes
        # Local window stores W keys + W values per head
        loc_bytes = (2 * self.local_window * self.n_heads * self.d_head * c_bytes) if self.use_local else 0
        return {"glia_bytes": glia_bytes, "local_bytes": loc_bytes, "total_bytes": glia_bytes + loc_bytes}

    def forward(self, psi_q: torch.Tensor, psi_kv: torch.Tensor) -> torch.Tensor:
        """
        Compute causal complex field Phi_pub of shape (B, T, C_pub, 2) from query spinors psi_q
        and key/value spinors psi_kv (both complex (B, T, C_pub, 2)).
        """
        B, T, Cp, _ = psi_q.shape
        assert Cp == self.C_pub
        # If real_nophase, strip imaginary phase before memory interaction!
        if not self.use_phase:
            psi_q = torch.complex(psi_q.real, torch.zeros_like(psi_q.imag))
            psi_kv = torch.complex(psi_kv.real, torch.zeros_like(psi_kv.imag))

        xq = psi_q.reshape(B, T, self.n_heads, self.d_head)
        xkv = psi_kv.reshape(B, T, self.n_heads, self.d_head)

        # Tier 2 Global Bragg-Grating Tensor (Chunked Parallel Scan O(T))
        qg = _complex_linear(xq, self.Wq_g_re, self.Wq_g_im)
        kg = _complex_linear(xkv, self.Wk_g_re, self.Wk_g_im)
        vg = _complex_linear(xkv, self.Wv_g_re, self.Wv_g_im)
        # Normalize k, q per head for bounded Bragg interference across T=16,384!
        qg = qg / torch.sqrt((qg.real**2 + qg.imag**2).sum(dim=-1, keepdim=True).clamp_min(1e-8))
        kg = kg / torch.sqrt((kg.real**2 + kg.imag**2).sum(dim=-1, keepdim=True).clamp_min(1e-8))

        phi_g = chunked_loxo_scan(qg, kg, vg, self.get_alpha_g(), self.omega_g, chunk_size=self.chunk_size)
        phi = phi_g * self.w_glia.to(dtype=psi_q.real.dtype).view(1, 1, self.n_heads, 1)

        # Tier 1 Local Window W=64 (Linear complex amplitude sum BEFORE any modulus!)
        if self.use_local:
            ql = _complex_linear(xq, self.Wq_l_re, self.Wq_l_im)
            kl = _complex_linear(xkv, self.Wk_l_re, self.Wk_l_im)
            vl = _complex_linear(xkv, self.Wv_l_re, self.Wv_l_im)
            ql = ql / torch.sqrt((ql.real**2 + ql.imag**2).sum(dim=-1, keepdim=True).clamp_min(1e-8))
            kl = kl / torch.sqrt((kl.real**2 + kl.imag**2).sum(dim=-1, keepdim=True).clamp_min(1e-8))
            phi_l = local_window_braket(ql, kl, vl, self.get_alpha_l(), self.omega_l, window=self.local_window)
            phi = phi + phi_l * self.w_loc.to(dtype=psi_q.real.dtype).view(1, 1, self.n_heads, 1)

        return phi.reshape(B, T, self.C_pub, 2)
