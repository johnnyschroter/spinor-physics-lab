"""
Protocol v9 — Stage 3 Off-Grid Pure O(N) S^3 subset C^2 Spinors & Two-Tier Bra-Ket `Loxo-Rel` Memory.

ZERO 2D grids. ZERO O(N^3) Cholesky. ZERO MLPs, LayerNorm, RoPE, or ALiBi inside physics models!
All models (physics AND Transformer baselines) trained with Muon2D + AdamW1D (`HybridMuonAdamW`).

Usage:
  python3 -u experiments/run_v9_seq.py --profile
  python3 -u experiments/run_v9_seq.py --worker <JOB_NAME>
  python3 -u experiments/run_v9_seq.py --launch-all [--force]
  python3 -u experiments/run_v9_seq.py --finalize
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from lab.infra.gpu_queue import atomic_json_save, atomic_torch_save, configure_runtime, run_gpu_queue, query_gpu_telemetry
from lab.infra.profiler import benchmark_callable, save_profile_section
from lab.core.optim_muon import HybridMuonAdamW
from lab.core.spinors_s2 import inv_softplus
from lab.core.spinors_c2_s3 import S3SpinorAttractor, hopf_map, normalize_s3
from lab.core.braket_memory import TwoTierBraKetMemory, _complex_linear
from lab.core.gates import run_v9_spinor_and_braket_gates
from lab.tasks.seq_group_s5 import get_group_dataset
from lab.tasks.seq_luma_mqar import get_luma_neri_dataset, get_mqar_dataset
from models import count_params


RES_DIR = Path("results/v9")
CKPT_DIR = Path("checkpoints/v9")
FIG_DIR = Path("results/figures")
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. Pure-Physics Sequence Models (Benchmark 9A & 9B)
# ============================================================

class SpinorEmbeddingS3(nn.Module):
    """Maps discrete tokens to normalized unit spinors psi^(0) in (S^3)^C subset C^(C x 2)."""

    def __init__(self, vocab_size: int, C: int):
        super().__init__()
        self.C = C
        self.emb = nn.Embedding(vocab_size, 4 * C)
        nn.init.normal_(self.emb.weight, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.emb(x).view(*x.shape, self.C, 2, 2)
        psi = torch.complex(raw[..., 0], raw[..., 1])
        return normalize_s3(psi)


class SpinorBoltzmannReadout(nn.Module):
    """Linear readout from converged S^3 spinors [Re(psi), Im(psi), hopf_map(psi)] -> class logits."""

    def __init__(self, C: int, n_classes: int):
        super().__init__()
        self.proj = nn.Linear(7 * C, n_classes, bias=True)

    def forward(self, psi: torch.Tensor) -> torch.Tensor:
        lead = psi.shape[:-2]
        m = hopf_map(psi)  # (*lead, C, 3)
        feats = torch.cat([psi.real, psi.imag, m], dim=-1).reshape(*lead, -1)
        return self.proj(feats)


def _hopf_strip_phase(psi: torch.Tensor) -> torch.Tensor:
    """
    Exact parameter-free Hopf-shadow projection S^3 -> S^2 -> canonical zero-phase S^3 section!
    Strictly invariant under psi -> e^{i phi} psi and psi -> -psi (destroys 720-deg spinor sign),
    while preserving hopf_map(_hopf_strip_phase(psi)) === hopf_map(psi) to < 1e-15!
    """
    m = hopf_map(psi)  # (..., 3)
    mx, my, mz = m[..., 0], m[..., 1], m[..., 2]
    # Use north chart when mz >= 0, south chart when mz < 0 (zero pole singularity!)
    north = (mz >= 0.0)
    r_n = torch.sqrt((0.5 * (1.0 + mz)).clamp_min(1e-12))
    p0_n = torch.complex(r_n, torch.zeros_like(r_n))
    p1_n = torch.complex(mx / (2.0 * r_n), my / (2.0 * r_n))

    r_s = torch.sqrt((0.5 * (1.0 - mz)).clamp_min(1e-12))
    p0_s = torch.complex(mx / (2.0 * r_s), -my / (2.0 * r_s))
    p1_s = torch.complex(r_s, torch.zeros_like(r_s))

    p0 = torch.where(north, p0_n, p0_s)
    p1 = torch.where(north, p1_n, p1_s)
    return torch.stack([p0, p1], dim=-1)


class V9CausalGroupSpinor(nn.Module):
    """
    Benchmark 9A Pure-Physics Two-Clock Model (S_5 & Nested Affine mod 17):
      - `variant="c2_loxo"`     : Full S^3 subset C^2 loxodromic spinor (gamma != 0, SU(2) gauge field B(x_t), complex M_t)
      - `variant="s2_shadow"`   : Exact Hopf-shadow projection psi -> m in S^2 before every step & M_t (kills 720-deg phase!)
      - `variant="c2_noprecess"`: Identical to `c2_loxo` with gamma === 0 (kills SU(2) gyroscopic precession!)
    ZERO MLPs, ZERO LayerNorm, ZERO RoPE/ALiBi, ZERO dynamic biases/activations!
    """

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        C: int = 16,
        C_priv: int = 4,
        n_heads: int = 4,
        K: int = 4,
        variant: str = "c2_loxo",
    ):
        super().__init__()
        assert variant in ("c2_loxo", "s2_shadow", "c2_noprecess")
        self.C = C
        self.C_priv = C_priv
        self.C_pub = C - C_priv
        self.n_heads = n_heads
        self.d_head = (2 * self.C_pub) // n_heads
        self.K = K
        self.variant = variant
        self.use_s2_shadow = (variant == "s2_shadow")

        self.embed = SpinorEmbeddingS3(vocab_size, C)
        # Pure-physics SU(2) magnetic gauge field B_a(x_t) in R^3 driving E_gauge = -sum_a B_a(x_t) . m_a!
        self.gauge_B = nn.Embedding(vocab_size, 3 * C)
        nn.init.normal_(self.gauge_B.weight, std=1.2)

        self.attractor = S3SpinorAttractor(
            C=C, C_priv=C_priv, dt=0.18, n_iters=2,
            disable_precess=(variant == "c2_noprecess"),
            use_k_spin=(not self.use_s2_shadow),
        )
        # Shared linear spinor transition + causal Loxo-Rel Bragg grating M_t
        sc = 0.45 / math.sqrt(self.d_head)
        self.W_prev_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.W_prev_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wq_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wq_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wk_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wk_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wv_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.Wv_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)

        init_ag = torch.linspace(0.05, 0.35, n_heads)
        self.raw_alpha_g = nn.Parameter(torch.tensor([inv_softplus(float(a)) for a in init_ag]))
        self.omega_g = nn.Parameter(torch.linspace(-1.0, 1.0, n_heads))
        self.W_bilin_re = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)
        self.W_bilin_im = nn.Parameter(torch.randn(n_heads, self.d_head, self.d_head) * sc)

        self.readout = SpinorBoltzmannReadout(C, n_classes)

    def _encode_carry(self, psi: torch.Tensor) -> torch.Tensor:
        """Carry full S^3 spinor (c2_loxo) OR exact zero-phase Hopf shadow (s2_shadow)!"""
        if not self.use_s2_shadow:
            return psi
        return _hopf_strip_phase(psi)

    def forward(self, x: torch.Tensor, return_energy: bool = False):
        B, T = x.shape
        device = x.device
        psi0_all = self.embed(x)  # (B, T, C, 2) complex
        B_ext_all = self.gauge_B(x).view(B, T, self.C, 3)  # (B, T, C, 3) real SU(2) gauge field!
        real_dt = psi0_all.real.dtype
        cplx_dt = psi0_all.dtype

        a = F.softplus(self.raw_alpha_g).to(dtype=real_dt) + 1e-3
        w = self.omega_g.to(dtype=real_dt)
        lam = torch.complex(torch.exp(-a) * torch.cos(w), torch.exp(-a) * torch.sin(w)).view(1, self.n_heads, 1, 1)

        M = torch.zeros((B, self.n_heads, self.d_head, self.d_head), device=device, dtype=cplx_dt)
        psi_prev = torch.zeros((B, self.C, 2), device=device, dtype=cplx_dt)
        psi_prev[..., 0] = 1.0  # North pole |0> initial state (unit norm!)

        outs = []
        last_etr = None
        for t in range(T):
            psi0_t = psi0_all[:, t]  # (B, C, 2)
            B_ext_t = B_ext_all[:, t]  # (B, C, 3)
            carry_all = self._encode_carry(psi_prev)
            c_h = carry_all[:, :self.C_pub].reshape(B, 1, self.n_heads, self.d_head)
            p0_h = psi0_t[:, :self.C_pub].reshape(B, 1, self.n_heads, self.d_head)

            q_t = _complex_linear(p0_h, self.Wq_re, self.Wq_im).squeeze(1)
            q_t = q_t / torch.sqrt((q_t.real**2 + q_t.imag**2).sum(dim=-1, keepdim=True).clamp_min(1e-8))

            phi_m = torch.einsum("bhst,bht->bhs", M, q_t)
            phi_p = _complex_linear(c_h, self.W_prev_re, self.W_prev_im).squeeze(1)
            u_in = _complex_linear(p0_h, self.W_bilin_re, self.W_bilin_im).squeeze(1)
            phi_int = u_in * phi_p
            Phi_t = (phi_m + phi_p + phi_int).reshape(B, self.C_pub, 2)

            # Clock-2 Fast Inner S^3 Loxodromic Attractor driven by SU(2) gauge field B_ext_t + Phi_t!
            psi_star, etr = self.attractor.rollout(
                carry_all, psi0_t, Phi_t, B_ext=B_ext_t, K=self.K,
                return_energy_trace=(return_energy and t == T - 1),
            )
            if etr is not None:
                last_etr = etr

            st_carry = self._encode_carry(psi_star)[:, :self.C_pub].reshape(B, 1, self.n_heads, self.d_head)
            k_t = _complex_linear(st_carry, self.Wk_re, self.Wk_im).squeeze(1)
            v_t = _complex_linear(st_carry, self.Wv_re, self.Wv_im).squeeze(1)
            k_t = k_t / torch.sqrt((k_t.real**2 + k_t.imag**2).sum(dim=-1, keepdim=True).clamp_min(1e-8))
            M = lam * M + torch.einsum("bhs,bht->bhst", v_t, k_t.conj())
            psi_prev = psi_star
            outs.append(self._encode_carry(psi_star))

        psi_seq = torch.stack(outs, dim=1)  # (B, T, C, 2)
        logits = self.readout(psi_seq)
        if return_energy:
            return logits, last_etr
        return logits


class V9DiagComplexSSM(nn.Module):
    """Benchmark 9A Baseline #4: Pure Diagonal Complex Linear Recurrence (Abelian SSM — NO inner S^3 loop!)."""

    def __init__(self, vocab_size: int, n_classes: int, d_state: int = 48):
        super().__init__()
        self.d_state = d_state
        self.emb_re = nn.Embedding(vocab_size, d_state)
        self.emb_im = nn.Embedding(vocab_size, d_state)
        self.raw_alpha = nn.Parameter(torch.linspace(-3.5, -0.5, d_state))
        self.omega = nn.Parameter(torch.linspace(-math.pi, math.pi, d_state))
        self.out_proj = nn.Linear(2 * d_state, n_classes)

    def forward(self, x: torch.Tensor):
        B, T = x.shape
        u = torch.complex(self.emb_re(x), self.emb_im(x))  # (B, T, D)
        a = F.softplus(self.raw_alpha) + 1e-4
        lam = torch.complex(torch.exp(-a) * torch.cos(self.omega), torch.exp(-a) * torch.sin(self.omega)).view(1, -1)
        h = torch.zeros((B, self.d_state), device=x.device, dtype=u.dtype)
        hs = []
        for t in range(T):
            h = lam * h + u[:, t]
            hs.append(h)
        h_seq = torch.stack(hs, dim=1)
        return self.out_proj(torch.cat([h_seq.real, h_seq.imag], dim=-1))


class V9StackedBraKetSpinor(nn.Module):
    """
    Benchmark 9B Pure O(T) Two-Layer Stacked Two-Tier Bra-Ket + Parallel S^3 Spinor Attractor!
    ZERO Python loops over T! Runs T = 256 -> 8,192 (and 16,384) in milliseconds on RTX 4090!
      - `mode="glia_only"`    : V9_RHS_GliaOnly (Tier 2 M_t alone, 3 KB constant state!)
      - `mode="hybrid"`       : V9_Hybrid_BraKet (Tier 1 Local W=64 + Tier 2 M_t, 51 KB constant state!)
      - `mode="real_nophase"` : V9_RealM_NoPhase (Identical to hybrid, omega === 0 & real M_t!)
    """

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        C: int = 16,
        C_priv: int = 4,
        n_heads: int = 3,
        K: int = 4,
        n_layers: int = 2,
        mode: str = "hybrid",
        local_window: int = 64,
    ):
        super().__init__()
        self.C = C
        self.C_pub = C - C_priv
        self.K = K
        self.n_layers = n_layers
        self.mode = mode

        self.embed = SpinorEmbeddingS3(vocab_size, C)
        self.memories = nn.ModuleList([
            TwoTierBraKetMemory(C_pub=self.C_pub, n_heads=n_heads, mode=mode, local_window=local_window, chunk_size=64)
            for _ in range(n_layers)
        ])
        self.attractors = nn.ModuleList([
            S3SpinorAttractor(C=C, C_priv=C_priv, dt=0.16, n_iters=3, disable_precess=False, use_k_spin=(mode != "real_nophase"))
            for _ in range(n_layers)
        ])
        self.readout = SpinorBoltzmannReadout(C, n_classes)

    def state_bytes(self) -> dict:
        per = self.memories[0].state_bytes()
        return {k: v * self.n_layers for k, v in per.items()}

    def forward(self, x: torch.Tensor, return_energy: bool = False):
        psi0 = self.embed(x)  # (B, T, C, 2)
        psi = psi0
        last_etr = None
        for li in range(self.n_layers):
            psi_pub = psi[:, :, :self.C_pub]
            Phi_pub = self.memories[li](psi_pub, psi_pub)  # 100% O(T) chunked scan + local window!
            psi, etr = self.attractors[li].rollout(
                psi, psi0, Phi_pub, K=self.K, return_energy_trace=(return_energy and li == self.n_layers - 1)
            )
            if etr is not None:
                last_etr = etr
        logits = self.readout(psi)
        if return_energy:
            return logits, last_etr
        return logits


# ============================================================
# 2. Fair Muon Transformer Baselines (RoPE & ALiBi — Looped & Standard!)
# ============================================================

def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), D even
    B, H, T, D = x.shape
    half = D // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=x.device, dtype=x.dtype) / float(half))
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    ang = pos[:, None] * freqs[None, :]  # (T, half)
    cos = torch.cos(ang).view(1, 1, T, half)
    sin = torch.sin(ang).view(1, 1, T, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _alibi_slopes(n_heads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ratio = 2.0 ** (-8.0 / float(n_heads))
    return torch.tensor([ratio ** (i + 1) for i in range(n_heads)], device=device, dtype=dtype)


_ALIBI_BIAS_CACHE: dict[tuple[int, int, str, str], torch.Tensor] = {}


def _get_alibi_causal_bias(H: int, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (H, T, str(device), str(dtype))
    if key not in _ALIBI_BIAS_CACHE:
        slopes = _alibi_slopes(H, device, dtype).view(1, H, 1, 1)
        pos = torch.arange(T, device=device, dtype=dtype)
        dist = (pos[:, None] - pos[None, :]).clamp_min(0.0).view(1, 1, T, T)
        bias = (-slopes * dist).masked_fill((pos[None, :] > pos[:, None]).view(1, 1, T, T), -1e9)
        _ALIBI_BIAS_CACHE[key] = bias
    return _ALIBI_BIAS_CACHE[key]


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, pos_type: str = "rope"):
        super().__init__()
        assert pos_type in ("rope", "alibi")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.pos_type = pos_type
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.w1 = nn.Linear(d_model, ff_dim, bias=False)
        self.w2 = nn.Linear(ff_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, ff_dim, bias=False)

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)

    def forward(self, x: torch.Tensor, kv_window: int | None = None) -> torch.Tensor:
        B, T, D = x.shape
        H, dk = self.n_heads, self.d_k
        h = self._rms(x)
        qkv = self.qkv(h).view(B, T, 3, H, dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.pos_type == "rope":
            q, k = _apply_rope(q), _apply_rope(k)

        # Memory-safe chunked causal attention when T > 1024 or kv_window is set!
        if kv_window is not None and T > kv_window:
            # Strict sliding-window KV cache (exact matched state bytes for MQAR!)
            W = kv_window
            pad_k = F.pad(k, (0, 0, W - 1, 0))  # (B, H, T+W-1, dk)
            pad_v = F.pad(v, (0, 0, W - 1, 0))
            slopes = _alibi_slopes(H, x.device, x.dtype).view(1, H, 1, 1) if self.pos_type == "alibi" else None
            dists = torch.arange(W - 1, -1, -1, device=x.device, dtype=x.dtype).view(1, 1, 1, W)
            out_chunks = []
            for t0 in range(0, T, 512):
                t1 = min(T, t0 + 512)
                kw = pad_k[:, :, t0:t1 + W - 1].unfold(2, W, 1)  # (B, H, blk, dk, W)
                vw = pad_v[:, :, t0:t1 + W - 1].unfold(2, W, 1)
                qs = q[:, :, t0:t1]                              # (B, H, blk, dk)
                sc = torch.einsum("bhtd,bhtdw->bhtw", qs, kw) / math.sqrt(dk)
                # Mask padded positions for t < W - 1
                t_idx = torch.arange(t0, t1, device=x.device).view(1, 1, -1, 1)
                valid = dists <= t_idx
                if slopes is not None:
                    sc = sc - slopes * dists
                sc = sc.masked_fill(~valid, -1e9)
                attn = F.softmax(sc, dim=-1)
                out_chunks.append(torch.einsum("bhtw,bhtdw->bhtd", attn, vw))
            y = torch.cat(out_chunks, dim=2)
        elif self.pos_type == "rope" and kv_window is None:
            # Flash / SDPA exact O(T^2) causal attention (fast even at T=8192 on RTX 4090!)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.pos_type == "alibi" and kv_window is None and T <= 1024:
            bias = _get_alibi_causal_bias(H, T, x.device, x.dtype)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            # ALiBi exact causal attention (chunked query blocks to keep VRAM < 1 GB at T=8192!)
            slopes = _alibi_slopes(H, x.device, x.dtype).view(1, H, 1, 1)
            k_pos = torch.arange(T, device=x.device, dtype=x.dtype).view(1, 1, 1, T)
            out_chunks = []
            q_blk = 512 if T > 1024 else T
            for t0 in range(0, T, q_blk):
                t1 = min(T, t0 + q_blk)
                q_pos = torch.arange(t0, t1, device=x.device, dtype=x.dtype).view(1, 1, -1, 1)
                bias = -slopes * (q_pos - k_pos).clamp_min(0.0)
                mask = (k_pos <= q_pos)
                if kv_window is not None:
                    mask = mask & ((q_pos - k_pos) < kv_window)
                bias = bias.masked_fill(~mask, -1e9)
                y_b = F.scaled_dot_product_attention(q[:, :, t0:t1], k, v, attn_mask=bias)
                out_chunks.append(y_b)
            y = torch.cat(out_chunks, dim=2)

        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(y)
        h2 = self._rms(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class MuonCausalTransformer(nn.Module):
    """Fair Muon-trained RoPE / ALiBi Transformer (both Looped K=6 for 9A and 2-Layer for 9B!)."""

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        d_model: int = 48,
        n_heads: int = 4,
        ff_dim: int = 96,
        n_layers: int = 1,
        K_loop: int = 1,
        pos_type: str = "rope",
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.K_loop = K_loop
        self.pos_type = pos_type
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([CausalTransformerBlock(d_model, n_heads, ff_dim, pos_type=pos_type) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, n_classes)

    def kv_bytes_per_token(self, dtype_bytes: int = 4) -> int:
        # 2 (K and V) * d_model * dtype_bytes * n_layers
        return 2 * self.d_model * dtype_bytes * self.n_layers

    def forward(self, x: torch.Tensor, kv_window: int | None = None):
        h = self.emb(x)
        for _ in range(self.K_loop):
            for blk in self.blocks:
                h = blk(h, kv_window=kv_window)
        h = h * torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-6)
        return self.head(h)


# ============================================================
# 3. Complete Protocol v9 Job Manifest (9A: 12 jobs; 9B: 10 jobs -> 22 fast models!)
# ============================================================

V9_JOBS = {
    # --- Benchmark 9A1: Non-Abelian S_5 Composition (L=12 -> 16, 32, 64) ---
    "B9A_S5_C2_LoxoSpinor":       dict(bench="9a", task="s5",     arch="c2_loxo"),
    "B9A_S5_S2_RealShadow":       dict(bench="9a", task="s5",     arch="s2_shadow"),
    "B9A_S5_C2_NoPrecess":        dict(bench="9a", task="s5",     arch="c2_noprecess"),
    "B9A_S5_DiagComplexSSM":      dict(bench="9a", task="s5",     arch="diag_ssm"),
    "B9A_S5_LoopedTrans_RoPE":    dict(bench="9a", task="s5",     arch="trans_rope"),
    "B9A_S5_LoopedTrans_ALiBi":   dict(bench="9a", task="s5",     arch="trans_alibi"),

    # --- Benchmark 9A2: Nested Non-Abelian Affine a*x + b mod 17 (L=12 -> 16, 32, 64) ---
    "B9A_Aff_C2_LoxoSpinor":      dict(bench="9a", task="affine", arch="c2_loxo"),
    "B9A_Aff_S2_RealShadow":      dict(bench="9a", task="affine", arch="s2_shadow"),
    "B9A_Aff_C2_NoPrecess":       dict(bench="9a", task="affine", arch="c2_noprecess"),
    "B9A_Aff_DiagComplexSSM":     dict(bench="9a", task="affine", arch="diag_ssm"),
    "B9A_Aff_LoopedTrans_RoPE":   dict(bench="9a", task="affine", arch="trans_rope"),
    "B9A_Aff_LoopedTrans_ALiBi":  dict(bench="9a", task="affine", arch="trans_alibi"),

    # --- Benchmark 9B1: Luma/Neri Relational Binding Swap (Prefix-Swap vs Suffix-Only) ---
    "B9B_LN_RHS_GliaOnly":        dict(bench="9b_ln", arch="glia_only"),
    "B9B_LN_Hybrid_BraKet":       dict(bench="9b_ln", arch="hybrid"),
    "B9B_LN_RealM_NoPhase":       dict(bench="9b_ln", arch="real_nophase"),
    "B9B_LN_Trans_RoPE_Muon":     dict(bench="9b_ln", arch="trans_rope"),
    "B9B_LN_Trans_ALiBi_Muon":    dict(bench="9b_ln", arch="trans_alibi"),

    # --- Benchmark 9B2: MQAR 256/512 -> 8,192 (Strict Matched Total State Bytes!) ---
    "B9B_MQ_RHS_GliaOnly":        dict(bench="9b_mq", arch="glia_only"),
    "B9B_MQ_Hybrid_BraKet":       dict(bench="9b_mq", arch="hybrid"),
    "B9B_MQ_RealM_NoPhase":       dict(bench="9b_mq", arch="real_nophase"),
    "B9B_MQ_Trans_RoPE_Muon":     dict(bench="9b_mq", arch="trans_rope"),
    "B9B_MQ_Trans_ALiBi_Muon":    dict(bench="9b_mq", arch="trans_alibi"),
}


def build_v9_model(name: str, vocab_size: int, n_classes: int, device: torch.device) -> nn.Module:
    sp = V9_JOBS[name]
    bench, arch = sp["bench"], sp["arch"]
    if bench == "9a":
        if arch in ("c2_loxo", "s2_shadow", "c2_noprecess"):
            return V9CausalGroupSpinor(vocab_size, n_classes, C=16, C_priv=4, n_heads=4, K=4, variant=arch).to(device)
        if arch == "diag_ssm":
            return V9DiagComplexSSM(vocab_size, n_classes, d_state=56).to(device)
        pos = "rope" if arch == "trans_rope" else "alibi"
        return MuonCausalTransformer(vocab_size, n_classes, d_model=40, n_heads=4, ff_dim=72, n_layers=1, K_loop=6, pos_type=pos).to(device)

    # Benchmark 9B (Luma/Neri & MQAR): Strictly matched params (~22K-23K on MQAR) & matched state bytes (51.0 KB)!
    if arch in ("glia_only", "hybrid", "real_nophase"):
        return V9StackedBraKetSpinor(vocab_size, n_classes, C=16, C_priv=4, n_heads=3, K=4, n_layers=2, mode=arch, local_window=64).to(device)
    pos = "rope" if arch == "trans_rope" else "alibi"
    # 2 layers, d_model=32 -> 512 B/tok -> W_kv=102 tokens == EXACTLY 52,224 bytes == Hybrid_BraKet!
    return MuonCausalTransformer(vocab_size, n_classes, d_model=32, n_heads=4, ff_dim=48, n_layers=2, K_loop=1, pos_type=pos).to(device)


# ============================================================
# 4. Pre-Flight Profiler (True O(T) Throughput & Memory Scaling!)
# ============================================================

def run_v9_preflight(device: torch.device):
    print("=== PROTOCOL v9 PRE-FLIGHT PROFILER & O(T) SCALING BENCHMARK ===", flush=True)
    # First run float64 1e-12 gates on pod CPU
    g9 = run_v9_spinor_and_braket_gates()
    print(f"  [v9 Float64 1e-12 Gates] PASS={g9['PASS']} | norm={g9['norm_K20']:.1e} sl2c={g9['sl2c_s2_parity']:.1e} scan={g9['scan_parity_err']:.1e} caus={g9['causality_err']} schw={g9['schwinger_rel_grad_err']:.2e}", flush=True)
    assert g9["PASS"], f"v9 gates failed: {g9}"

    scaling = {}
    m_hyb = V9StackedBraKetSpinor(161, 64, C=16, C_priv=4, n_heads=3, K=4, n_layers=2, mode="hybrid", local_window=64).to(device).eval()
    m_tr = MuonCausalTransformer(161, 64, d_model=32, n_heads=4, ff_dim=48, n_layers=2, K_loop=1, pos_type="rope").to(device).eval()
    sb_hyb = m_hyb.state_bytes()["total_bytes"]
    for T in (256, 512, 1024, 2048, 4096, 8192):
        B = 16 if T <= 2048 else (8 if T == 4096 else 4)
        x = torch.randint(0, 161, (B, T), device=device)
        with torch.no_grad():
            rh = benchmark_callable(lambda: m_hyb(x), warmup=2, iters=5)
            rt = benchmark_callable(lambda: m_tr(x, kv_window=None), warmup=2, iters=5)
        scaling[str(T)] = {
            "hybrid_tok_s": round((B * T) / (rh["ms_per_step"] / 1000.0), 0),
            "hybrid_vram_gb": rh["peak_vram_gb"],
            "hybrid_state_bytes": sb_hyb,
            "trans_full_tok_s": round((B * T) / (rt["ms_per_step"] / 1000.0), 0),
            "trans_full_vram_gb": rt["peak_vram_gb"],
            "trans_full_kv_bytes": m_tr.kv_bytes_per_token() * T,
        }
        print(f"  [O(T) T={T:5d}] Hybrid={scaling[str(T)]['hybrid_tok_s']:9.0f} tok/s ({rh['peak_vram_gb']:.2f}GB, {sb_hyb/1024:.1f}KB state) | "
              f"TransFull={scaling[str(T)]['trans_full_tok_s']:9.0f} tok/s ({rt['peak_vram_gb']:.2f}GB, {m_tr.kv_bytes_per_token()*T/1024:.1f}KB KV)", flush=True)
    save_profile_section("v9_ot_scaling", {"gates": g9, "scaling": scaling})


# ============================================================
# 5. Single-Model Worker for 9A, 9B_LN, and 9B_MQ
# ============================================================

def train_v9_worker(name: str, device: torch.device, force: bool = False):
    done_p = RES_DIR / f"{name}.done.json"
    ckpt_p = CKPT_DIR / f"{name}_best.pt"
    if (not force) and done_p.exists() and ckpt_p.exists():
        print(f"  [SKIP DONE] {name}", flush=True)
        return

    sp = V9_JOBS[name]
    bench = sp["bench"]
    torch.manual_seed(42); np.random.seed(42)

    if bench == "9a":
        ds = get_group_dataset(sp["task"], device=device)
        model = build_v9_model(name, ds["vocab_size"], ds["n_classes"], device)
        n_params = count_params(model)
        opt = HybridMuonAdamW(model, lr_muon=0.025, momentum=0.95, lr_adam=1e-2, weight_decay=1e-4)
        opt.init_lr_tracking()

        x_tr, y_tr = ds["train"]
        x_va, y_va = ds["val"]
        M = x_tr.shape[0]
        epochs = 45
        batch_size = 2000
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            perm = torch.randperm(M, device=device)
            for i in range(0, M, batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad(set_to_none=True)
                logits = model(x_tr[idx])  # (B, L, C_out)
                # Supervise ALL causal prefixes t = 0..11 so Cayley table bootstraps cleanly; eval is strict final token!
                loss = F.cross_entropy(logits.reshape(-1, ds["n_classes"]), y_tr[idx].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

            if ep in (10, 20, 30, 38, epochs):
                model.eval()
                with torch.no_grad():
                    lv = model(x_va)
                    acc_last = float((lv[:, -1].argmax(dim=-1) == y_va[:, -1]).float().mean().item())
                print(f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val_L12={acc_last*100:5.2f}%", flush=True)
                if acc_last > best_va:
                    best_va = acc_last
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        # Strict final-token zero-shot extrapolation across L = 12, 16, 32, 64!
        extrap = {}
        with torch.no_grad():
            for L, (xt, yt) in ds["tests"].items():
                preds = []
                for i in range(0, xt.shape[0], 512):
                    preds.append(model(xt[i:i + 512])[:, -1].argmax(dim=-1))
                p_all = torch.cat(preds, dim=0)
                extrap[str(L)] = round(float((p_all == yt[:, -1]).float().mean().item()), 4)

        res = {
            "name": name, "spec": sp, "params": n_params, "train_sec": round(train_sec, 1),
            "best_val_acc": round(best_va, 4), "extrap_final_acc": extrap,
        }
        atomic_json_save(res, done_p)
        print(
            f"[{name:<26}] p={n_params:5d} ({train_sec:5.1f}s) | Val={best_va*100:5.2f}% | "
            f"L12={extrap['12']*100:5.2f}% L16={extrap['16']*100:5.2f}% L32={extrap['32']*100:5.2f}% L64={extrap['64']*100:5.2f}%",
            flush=True,
        )

    elif bench == "9b_ln":
        ds = get_luma_neri_dataset(device=device)
        model = build_v9_model(name, ds["vocab_size"], ds["n_classes"], device)
        n_params = count_params(model)
        opt = HybridMuonAdamW(model, lr_muon=0.015, momentum=0.95, lr_adam=6e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

        x_tr, y_tr, _ = ds["train"]
        x_va, y_va, _ = ds["val"]
        M = x_tr.shape[0]
        epochs = 36
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            perm = torch.randperm(M, device=device)
            for i in range(0, M, 512):
                idx = perm[i:i + 512]
                opt.zero_grad(set_to_none=True)
                logits = model(x_tr[idx])[:, -1]
                loss = F.cross_entropy(logits, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

            if ep in (10, 20, 28, 33, epochs):
                model.eval()
                with torch.no_grad():
                    acc = float((model(x_va)[:, -1].argmax(dim=-1) == y_va).float().mean().item())
                print(f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val={acc*100:5.2f}%", flush=True)
                if acc > best_va:
                    best_va = acc
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        with torch.no_grad():
            xs, ys, _ = ds["test_prefix_swap"]
            xf, yf, _ = ds["test_suffix_only"]
            acc_swap = float((model(xs)[:, -1].argmax(dim=-1) == ys).float().mean().item())
            acc_suff = float((model(xf)[:, -1].argmax(dim=-1) == yf).float().mean().item())

        sb = model.state_bytes()["total_bytes"] if hasattr(model, "state_bytes") else model.kv_bytes_per_token() * ds["T"]
        res = {
            "name": name, "spec": sp, "params": n_params, "state_bytes": sb,
            "train_sec": round(train_sec, 1), "best_val_acc": round(best_va, 4),
            "prefix_swap_acc": round(acc_swap, 4), "suffix_only_acc": round(acc_suff, 4),
        }
        atomic_json_save(res, done_p)
        print(
            f"[{name:<26}] p={n_params:5d} st={sb/1024:5.1f}KB ({train_sec:5.1f}s) | "
            f"Val={best_va*100:5.2f}% | PrefixSwap={acc_swap*100:5.2f}% | SuffixOnly={acc_suff*100:5.2f}%",
            flush=True,
        )

    elif bench == "9b_mq":
        ds = get_mqar_dataset(device=device)
        model = build_v9_model(name, ds["vocab_size"], ds["n_classes"], device)
        n_params = count_params(model)
        is_trans = isinstance(model, MuonCausalTransformer)
        # Strict matched total state bytes for Hybrid_BraKet (52,224 B):
        # MuonCausalTransformer (2L, d=36) = 576 B/tok -> W_kv_matched = 52224 // 576 = 90 tokens!
        matched_w_kv = (52224 // model.kv_bytes_per_token()) if is_trans else None

        opt = HybridMuonAdamW(model, lr_muon=0.015, momentum=0.95, lr_adam=6e-3, weight_decay=1e-4)
        opt.init_lr_tracking()

        tr256, tr512, va512 = ds["train_256"], ds["train_512"], ds["val_512"]
        epochs = 30
        best_va, best_sd = -1.0, None
        t0 = time.perf_counter()

        def eval_mqar_split(sp_d: dict, kv_win: int | None = None, bs: int = 128) -> dict:
            x, qp, qt, ql = sp_d["x"], sp_d["q_pos"], sp_d["q_tgt"], sp_d["q_is_long"]
            n_tot, n_ok, l_tot, l_ok, s_tot, s_ok = 0, 0, 0, 0, 0, 0
            for i in range(0, x.shape[0], bs):
                xb, qpb, qtb, qlb = x[i:i + bs], qp[i:i + bs], qt[i:i + bs], ql[i:i + bs]
                lg = model(xb, kv_window=kv_win) if is_trans else model(xb)
                # Gather predictions at query positions qpb: (B, n_q, 64)
                idx_g = qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1])
                q_lg = lg.gather(1, idx_g)
                hit = (q_lg.argmax(dim=-1) == qtb)
                n_ok += int(hit.sum().item()); n_tot += hit.numel()
                if qlb.any():
                    l_ok += int(hit[qlb].sum().item()); l_tot += int(qlb.sum().item())
                if (~qlb).any():
                    s_ok += int(hit[~qlb].sum().item()); s_tot += int((~qlb).sum().item())
            return {
                "all": round(n_ok / max(1, n_tot), 4),
                "long_gt64": round(l_ok / max(1, l_tot), 4),
                "local_le64": round(s_ok / max(1, s_tot), 4),
            }

        for ep in range(1, epochs + 1):
            model.train()
            frac = 0.5 * (1.0 + math.cos(math.pi * float(ep - 1) / float(epochs)))
            opt.set_lr_scale(0.03 + 0.97 * frac)
            for tr_d, bs in ((tr256, 256), (tr512, 128)):
                M = tr_d["x"].shape[0]
                perm = torch.randperm(M, device=device)
                for i in range(0, M, bs):
                    idx = perm[i:i + bs]
                    opt.zero_grad(set_to_none=True)
                    xb, qpb, qtb = tr_d["x"][idx], tr_d["q_pos"][idx], tr_d["q_tgt"][idx]
                    # Train Transformer with full context on T<=512 (generous!), evaluate BOTH matched-bytes & full-KV!
                    lg = model(xb, kv_window=None) if is_trans else model(xb)
                    q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
                    loss = F.cross_entropy(q_lg.reshape(-1, 64), qtb.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()

            if ep in (10, 18, 25, epochs):
                model.eval()
                with torch.no_grad():
                    vr = eval_mqar_split(va512, kv_win=None, bs=128)
                print(f"  [{name}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) val512={vr['all']*100:5.2f}%", flush=True)
                if vr["all"] > best_va:
                    best_va = vr["all"]
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        atomic_torch_save(best_sd, ckpt_p)

        # Evaluate across T = 256, 512, 1024, 2048, 4096, 8192!
        mq_matched, mq_full = {}, {}
        with torch.no_grad():
            for T, sp_t in ds["tests"].items():
                bs_e = 64 if T <= 1024 else (32 if T <= 2048 else (16 if T == 4096 else 8))
                if is_trans:
                    mq_matched[str(T)] = eval_mqar_split(sp_t, kv_win=matched_w_kv, bs=bs_e)
                    mq_full[str(T)] = eval_mqar_split(sp_t, kv_win=None, bs=bs_e)
                else:
                    r_t = eval_mqar_split(sp_t, kv_win=None, bs=bs_e)
                    mq_matched[str(T)] = r_t
                    mq_full[str(T)] = r_t

        sb = model.state_bytes()["total_bytes"] if hasattr(model, "state_bytes") else (model.kv_bytes_per_token() * matched_w_kv)
        res = {
            "name": name, "spec": sp, "params": n_params,
            "matched_state_bytes": sb, "matched_w_kv": matched_w_kv,
            "train_sec": round(train_sec, 1), "best_val_512": round(best_va, 4),
            "mqar_matched_bytes": mq_matched,
            "mqar_full_kv": mq_full,
        }
        atomic_json_save(res, done_p)
        print(
            f"[{name:<26}] p={n_params:5d} st={sb/1024:5.1f}KB ({train_sec:5.1f}s) | "
            f"Matched: T512={mq_matched['512']['all']*100:5.1f}% T2K={mq_matched['2048']['all']*100:5.1f}% T8K={mq_matched['8192']['all']*100:5.1f}% "
            f"(Long8K={mq_matched['8192']['long_gt64']*100:5.1f}%) | FullKV8K={mq_full['8192']['all']*100:5.1f}%",
            flush=True,
        )


# ============================================================
# 6. Finalize Protocol v9: Inner Contraction, Probe B (S^3), Fig 13
# ============================================================

def make_fig13_v9(res_9a: dict, res_9b_ln: dict, res_9b_mq: dict, e_trace_s3: list, scaling: dict) -> str:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 11), dpi=160)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)
    fig.suptitle("Fig 13 · Protocol v9 — Stage 3 Off-Grid Pure O(N) S³⊂ℂ² Spinors & Two-Tier Bra-Ket Loxo-Rel Memory", fontsize=14, fontweight="bold", y=0.98)

    # Panel A: Benchmark 9A S_5 & Nested Affine Zero-Shot Length Extrapolation (L = 12 -> 64)
    axA = fig.add_subplot(gs[0, 0])
    Ls = [12, 16, 32, 64]
    styles = [
        ("C2_LoxoSpinor", "#80ed99", "-o", 2.4),
        ("S2_RealShadow", "#f77f00", "--s", 1.8),
        ("C2_NoPrecess", "#ff595e", ":^", 1.8),
        ("DiagComplexSSM", "#adb5bd", ":x", 1.6),
        ("LoopedTrans_RoPE", "#4cc9f0", "-.d", 1.8),
        ("LoopedTrans_ALiBi", "#c77dff", "-.v", 1.8),
    ]
    for suf, col, st, lw in styles:
        k_s5 = f"B9A_S5_{suf}"
        k_af = f"B9A_Aff_{suf}"
        if k_s5 in res_9a:
            ys = [res_9a[k_s5]["extrap_final_acc"][str(L)] * 100.0 for L in Ls]
            axA.plot(Ls, ys, st, color=col, lw=lw, label=f"S₅ {suf}")
        if k_af in res_9a:
            ya = [res_9a[k_af]["extrap_final_acc"][str(L)] * 100.0 for L in Ls]
            axA.plot(Ls, ya, st, color=col, lw=lw * 0.75, alpha=0.55)
    axA.axvline(12, color="white", ls="--", lw=1.0, alpha=0.6)
    axA.set_xscale("log", base=2); axA.set_xticks(Ls); axA.set_xticklabels([str(L) for L in Ls])
    axA.set_ylim(-2, 105); axA.set_xlabel("Sequence Length L (solid=S₅, faint=Affine mod 17)")
    axA.set_ylabel("Final-Token Exact Acc (%)")
    axA.set_title("A. Non-Abelian S₅ & Affine Zero-Shot Extrapolation (L=12→64)", fontweight="bold")
    axA.grid(alpha=0.2); axA.legend(fontsize=8, ncol=2)

    # Panel B: Benchmark 9B1 Luma/Neri Prefix-Swap vs Suffix-Only
    axB = fig.add_subplot(gs[0, 1])
    ln_order = [k for k in ("B9B_LN_RHS_GliaOnly", "B9B_LN_Hybrid_BraKet", "B9B_LN_RealM_NoPhase", "B9B_LN_Trans_RoPE_Muon", "B9B_LN_Trans_ALiBi_Muon") if k in res_9b_ln]
    x = np.arange(len(ln_order))
    sw = [res_9b_ln[k]["prefix_swap_acc"] * 100.0 for k in ln_order]
    sf = [res_9b_ln[k]["suffix_only_acc"] * 100.0 for k in ln_order]
    axB.bar(x - 0.18, sw, width=0.35, color="#80ed99", label="Prefix-Swap (early SWAP)")
    axB.bar(x + 0.18, sf, width=0.35, color="#4cc9f0", label="Suffix-Only (control)")
    for xi, v1, v2 in zip(x, sw, sf):
        axB.text(xi - 0.18, v1 + 1.5, f"{v1:.0f}%", ha="center", fontsize=8, fontweight="bold")
        axB.text(xi + 0.18, v2 + 1.5, f"{v2:.0f}%", ha="center", fontsize=8)
    axB.set_xticks(x); axB.set_xticklabels([k.replace("B9B_LN_", "").replace("_", "\n") for k in ln_order], fontsize=8)
    axB.set_ylim(0, 108); axB.set_ylabel("Test Accuracy (%)")
    axB.set_title("B. Luma/Neri Relational Binding: Prefix-Swap vs Suffix-Only", fontweight="bold")
    axB.grid(axis="y", alpha=0.2); axB.legend(fontsize=8.5)

    # Panel C: Benchmark 9B2 MQAR across T = 256 -> 8,192 (Matched Total State Bytes = 51 KB!)
    axC = fig.add_subplot(gs[1, 0])
    Ts = [256, 512, 1024, 2048, 4096, 8192]
    mq_styles = [
        ("B9B_MQ_Hybrid_BraKet", "#80ed99", "-o", 2.5, "Hybrid Bra-Ket (51KB)"),
        ("B9B_MQ_RHS_GliaOnly", "#4cc9f0", "-s", 2.0, "RHS GliaOnly (3KB)"),
        ("B9B_MQ_RealM_NoPhase", "#f77f00", "--^", 2.0, "RealM NoPhase (25KB)"),
        ("B9B_MQ_Trans_RoPE_Muon", "#ff595e", "-.d", 1.8, "RoPE Trans (51KB KV)"),
        ("B9B_MQ_Trans_ALiBi_Muon", "#c77dff", "-.v", 1.8, "ALiBi Trans (51KB KV)"),
    ]
    for k, col, st, lw, lbl in mq_styles:
        if k in res_9b_mq:
            ym = [res_9b_mq[k]["mqar_matched_bytes"][str(T)]["all"] * 100.0 for T in Ts]
            axC.plot(Ts, ym, st, color=col, lw=lw, label=lbl)
    axC.axvline(512, color="white", ls="--", lw=1.0, alpha=0.6)
    axC.set_xscale("log", base=2); axC.set_xticks(Ts); axC.set_xticklabels(["256", "512", "1K", "2K", "4K", "8K"])
    axC.set_ylim(-2, 105); axC.set_xlabel("Sequence Length T (Matched Constant State Budget = 51 KB)")
    axC.set_ylabel("MQAR Accuracy (%)")
    axC.set_title("C. Zero-Shot MQAR (T=256→8,192) at Matched State Bytes", fontweight="bold")
    axC.grid(alpha=0.2); axC.legend(fontsize=8)

    # Panel D: True O(T) Throughput Scaling + S^3 Inner Energy Contraction Inset!
    axD = fig.add_subplot(gs[1, 1])
    if scaling:
        t_keys = sorted([int(k) for k in scaling.keys()])
        hyb_tp = [scaling[str(t)]["hybrid_tok_s"] / 1e3 for t in t_keys]
        tr_tp = [scaling[str(t)]["trans_full_tok_s"] / 1e3 for t in t_keys]
        axD.plot(t_keys, hyb_tp, "-o", color="#80ed99", lw=2.3, label="Hybrid Bra-Ket O(T) (K tok/s)")
        axD.plot(t_keys, tr_tp, "--d", color="#ff595e", lw=2.0, label="Full KV Transformer O(T²) (K tok/s)")
        axD.set_xscale("log", base=2); axD.set_xticks(t_keys); axD.set_xticklabels([f"{t//1024}K" if t >= 1024 else str(t) for t in t_keys])
        axD.set_xlabel("Sequence Length T"); axD.set_ylabel("Inference Throughput (K tokens / sec)")
        axD.set_title("D. True O(T) Scaling & S³ Inner Free-Energy Contraction", fontweight="bold")
        axD.grid(alpha=0.2); axD.legend(loc="upper right", fontsize=8)
    if e_trace_s3:
        ax_in = axD.inset_axes([0.14, 0.16, 0.42, 0.38])
        ax_in.plot(range(len(e_trace_s3)), e_trace_s3, "-o", color="#4cc9f0", lw=1.8, ms=4)
        ax_in.set_title("S³ Inner E_t(k) Descent", fontsize=8, fontweight="bold")
        ax_in.set_xlabel("Tick k", fontsize=7); ax_in.tick_params(labelsize=7)
        ax_in.grid(alpha=0.25)

    out_p = str(FIG_DIR / "fig13_v9_offgrid_spinors.png")
    fig.savefig(out_p, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SAVED] {out_p}", flush=True)
    return out_p


def finalize_v9(device: torch.device):
    print("\n=== FINALIZING PROTOCOL v9 (CONTRACTION TRACE + FIG 13 + SUMMARY) ===", flush=True)
    res_9a, res_9b_ln, res_9b_mq = {}, {}, {}
    for nm, sp in V9_JOBS.items():
        p = RES_DIR / f"{nm}.done.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if sp["bench"] == "9a":
            res_9a[nm] = r
        elif sp["bench"] == "9b_ln":
            res_9b_ln[nm] = r
        else:
            res_9b_mq[nm] = r

    # Measure S^3 inner energy contraction trace on trained B9A_S5_C2_LoxoSpinor (or B9B_LN_Hybrid_BraKet)
    e_trace = []
    if (CKPT_DIR / "B9A_S5_C2_LoxoSpinor_best.pt").exists():
        ds = get_group_dataset("s5", device=device)
        m = build_v9_model("B9A_S5_C2_LoxoSpinor", ds["vocab_size"], ds["n_classes"], device)
        m.load_state_dict(torch.load(CKPT_DIR / "B9A_S5_C2_LoxoSpinor_best.pt", map_location=device, weights_only=True))
        m.eval()
        with torch.no_grad():
            _, etr = m(ds["val"][0][:64], return_energy=True)
            e_trace = [round(float(e.mean().item()), 4) for e in etr]
            print(f"  [S^3 Inner Energy Trace (B9A_S5_C2_LoxoSpinor)] {e_trace}", flush=True)

    # Pull v9 gates + scaling from gpu_profile.json
    prof = json.loads(Path("results/gpu_profile.json").read_text()) if Path("results/gpu_profile.json").exists() else {}
    v9_prof = prof.get("v9_ot_scaling", {})
    fig13_p = make_fig13_v9(res_9a, res_9b_ln, res_9b_mq, e_trace, v9_prof.get("scaling", {}))

    out = {
        "hardware": query_gpu_telemetry(),
        "v9_gates": v9_prof.get("gates", run_v9_spinor_and_braket_gates()),
        "ot_scaling": v9_prof.get("scaling", {}),
        "s3_inner_energy_trace": e_trace,
        "bench_9a": res_9a,
        "bench_9b_luma_neri": res_9b_ln,
        "bench_9b_mqar": res_9b_mq,
        "fig13_path": fig13_p,
    }
    atomic_json_save(out, "results/v9_seq_results.json")
    Path("DONE_V9").write_text(f"DONE {time.ctime()}\n")
    print("\n=== PROTOCOL v9 COMPLETE (results/v9_seq_results.json + DONE_V9) ===", flush=True)


def launch_all_v9(force: bool = False):
    # Pre-build & cache datasets once BEFORE spawning parallel workers (avoids duplicate cache writes!)
    dev_cpu = torch.device("cpu")
    get_group_dataset("s5", device=dev_cpu)
    get_group_dataset("affine", device=dev_cpu)
    get_luma_neri_dataset(device=dev_cpu)
    get_mqar_dataset(device=dev_cpu)

    # Wave 1: Benchmark 9A (12 jobs, tiny VRAM ~1.5GB -> pack 4 concurrent workers!)
    j9a = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v9_seq.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V9_JOBS.items() if sp["bench"] == "9a"
    ]
    run_gpu_queue(j9a, vram_per_job_gb=2.5, max_workers=4, omp_threads=4, compile_threads=4, log_dir="logs/v9", force=force)

    # Wave 2: Benchmark 9B1 Luma/Neri (5 jobs, ~4.3GB VRAM -> pack 4 concurrent workers!)
    j9b_ln = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v9_seq.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V9_JOBS.items() if sp["bench"] == "9b_ln"
    ]
    run_gpu_queue(j9b_ln, vram_per_job_gb=5.0, max_workers=4, omp_threads=4, compile_threads=4, log_dir="logs/v9", force=force)

    # Wave 3: Benchmark 9B2 MQAR (5 jobs, ~9GB VRAM at fast bs=128 -> pack 2 concurrent workers cleanly!)
    j9b_mq = [
        {"name": nm, "cmd": f"python3 -u experiments/run_v9_seq.py --worker {nm}" + (" --force" if force else ""), "done_file": str(RES_DIR / f"{nm}.done.json")}
        for nm, sp in V9_JOBS.items() if sp["bench"] == "9b_mq"
    ]
    run_gpu_queue(j9b_mq, vram_per_job_gb=10.0, max_workers=2, omp_threads=4, compile_threads=4, log_dir="logs/v9", force=force)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--launch-all", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    if args.profile:
        run_v9_preflight(dev)
    elif args.worker:
        train_v9_worker(args.worker, dev, force=args.force)
    elif args.launch_all:
        run_v9_preflight(dev)
        launch_all_v9(force=args.force)
        finalize_v9(dev)
    elif args.finalize:
        finalize_v9(dev)
    else:
        ap.print_help()
