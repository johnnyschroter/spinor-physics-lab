"""
Protocol v12 — Purified Pure-Physics Hex Lattice Chassis:
  1. Circularly Polarized Scalar Cavity-Magnon Pond (Psi_p^+, Psi_p^- in C^N; 3x smaller & faster than C^3,
     coupling Re(Psi) -> H_z AND Im(Psi) -> H_y directly with exact Z_2 x T symmetry!).
  2. Live Smooth 2-Bridge Vacancy Backreaction w_e^vac(m) = rho_emp(e1) * rho_emp(e2) with exact Law-3
     variational torque on threatened carrier squares (e1, e2).
  3. Unified Compartment-3 Scalar Spatial Edge Bonds b_e(t) in [0, 1] (~412 edges on 9x9) evolved via
     strict 3-block operator-split descent: Spin (spin_iters=2) -> Pond (4 Jacobi substeps) -> Proximal BE b_e!
  4. Rung-7 Mass-Weighted Hamiltonian (w_a = softplus(raw_w_a) * active_mask_a) satisfying ALL 4 Carbon
     Birth-Identity Patches to < 1e-14 in float64 + exact 14-VJP WFR Cross-Hessian Mitosis!
  5. Rung-5 State-Dependent Living Glia Onsager Mobilities alpha_a(x, t) > 0, gamma_a(x, t) with Carbon's
     3 mandatory guards (strictly positive alpha, evaluated at m_mid, broadcast detached FDT noise!).
  6. Reciprocal Newton's 3rd Law 2-Scale (Micro <-> Macro) Joint Hamiltonian vs One-Way Detached Control!
  7. Fair Wall-Battery-Aware Equivariant Hex CNN Control (V12_HexCNN_32k_WithWB_Muon)!

Constitutional Laws (STRICT — ZERO EXCEPTIONS):
  - ZERO dynamic activations (tanh/ReLU/SiLU/sigmoid) and ZERO dynamic biases inside the physics loop.
  - ZERO Wall-Battery logit bypass in all pure-physics models (WB enters strictly inside E_wb!).
  - 100% float64 1e-12 gates verified pre- and post-training on BOTH 9x9 and 11x11 at exact runtime dt/iters!
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.core.hex_wall_battery import HEX_1HOP_DIRS, HEX_2BR_SPEC, compute_hex_wall_battery
from lab.core.spinors_s2 import cross0, inv_softplus


# ============================================================
# 0. Precomputed Undirected Edge-List & Sparse Hex Geometry Cache
# ============================================================

_HEX_V12_GEOM_CACHE: dict[tuple[int, str, str], dict] = {}


def build_hex_v12_geom(L: int, device: torch.device, dtype: torch.dtype) -> dict:
    """
    Precompute O(E) sparse Hex geometry including exact undirected edge lists for 1-ring and 2-bridge!
    On 9x9: E_1r = 212 undirected edges, E_2br = 200 undirected quads (412 total scalar bonds b_e!).
    """
    key = (L, str(device), str(dtype))
    if key in _HEX_V12_GEOM_CACHE:
        return _HEX_V12_GEOM_CACHE[key]

    N = L * L
    g_int = torch.zeros((L, L), device=device, dtype=dtype)
    g_edge = torch.zeros((L, L), device=device, dtype=dtype)
    g_cor = torch.zeros((L, L), device=device, dtype=dtype)
    wall_bias = torch.zeros((N,), device=device, dtype=dtype)

    for r in range(L):
        for c in range(L):
            idx = r * L + c
            on_r = (r == 0 or r == L - 1)
            on_c = (c == 0 or c == L - 1)
            if on_r and on_c:
                g_cor[r, c] = 1.0
            elif on_r or on_c:
                g_edge[r, c] = 1.0
            else:
                g_int[r, c] = 1.0
            wb = 0.0
            if on_r:
                wb += 1.0
            if on_c:
                wb -= 1.0
            wall_bias[idx] = wb

    A_1r = torch.zeros((N, N), device=device, dtype=dtype)
    e1_u, e1_v = [], []
    deg_cnt = torch.zeros((N,), device=device, dtype=dtype)
    for r in range(L):
        for c in range(L):
            i = r * L + c
            for dr, dc in HEX_1HOP_DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < L and 0 <= nc < L:
                    j = nr * L + nc
                    A_1r[i, j] = 1.0 / 6.0
                    deg_cnt[i] += 1.0
                    if i < j:
                        e1_u.append(i)
                        e1_v.append(j)
    deg_frac = deg_cnt / 6.0
    L_smooth = torch.diag(deg_frac) - A_1r
    L_stag = torch.diag(deg_frac) + A_1r

    # Undirected 2-bridge quads (u < v) with shared carriers (e1, e2)
    e2_u, e2_v, e2_c1, e2_c2 = [], [], [], []
    for r in range(L):
        for c in range(L):
            i = r * L + c
            for (dr, dc), (er1, ec1), (er2, ec2) in HEX_2BR_SPEC:
                nr, nc = r + dr, c + dc
                if 0 <= nr < L and 0 <= nc < L:
                    j = nr * L + nc
                    if i < j:
                        e2_u.append(i)
                        e2_v.append(j)
                        e2_c1.append((r + er1) * L + (c + ec1))
                        e2_c2.append((r + er2) * L + (c + ec2))

    reg_int = g_int.reshape(N)
    reg_edge = g_edge.reshape(N)
    reg_cor = g_cor.reshape(N)
    reg_masks = torch.stack([
        reg_int / reg_int.sum().clamp_min(1.0),
        reg_edge / reg_edge.sum().clamp_min(1.0),
        reg_cor / reg_cor.sum().clamp_min(1.0),
    ], dim=0)  # (3, N)

    e1_u_t = torch.tensor(e1_u, device=device, dtype=torch.long)
    e1_v_t = torch.tensor(e1_v, device=device, dtype=torch.long)
    e2_u_t = torch.tensor(e2_u, device=device, dtype=torch.long)
    e2_v_t = torch.tensor(e2_v, device=device, dtype=torch.long)
    e2_c1_t = torch.tensor(e2_c1, device=device, dtype=torch.long)
    e2_c2_t = torch.tensor(e2_c2, device=device, dtype=torch.long)

    # Directed index pairs for vectorized scatter into (B, N, N) adjacency matrices
    e1_dir_r = torch.cat([e1_u_t, e1_v_t], dim=0)
    e1_dir_c = torch.cat([e1_v_t, e1_u_t], dim=0)
    e1_dir_flat = e1_dir_r * N + e1_dir_c  # (2*E1,)

    e2_dir_r = torch.cat([e2_u_t, e2_v_t], dim=0)
    e2_dir_c = torch.cat([e2_v_t, e2_u_t], dim=0)
    e2_dir_flat = e2_dir_r * N + e2_dir_c  # (2*E2,)

    # Atomic-free coalesced index lookup tables for (B, N, N) adjacency construction & carrier V_vac!
    E1, E2 = len(e1_u), len(e2_u)
    e1_mat_id = torch.full((N * N,), E1, device=device, dtype=torch.long)
    for eid, (u, v) in enumerate(zip(e1_u, e1_v)):
        e1_mat_id[u * N + v] = eid
        e1_mat_id[v * N + u] = eid

    e2_mat_id = torch.full((N * N,), E2, device=device, dtype=torch.long)
    for eid, (u, v) in enumerate(zip(e2_u, e2_v)):
        e2_mat_id[u * N + v] = eid
        e2_mat_id[v * N + u] = eid

    # Every node x is a shared carrier of at most 12 2-bridge quads (actually max 6, pad dynamically to max_deg!)
    c_lists: list[list[tuple[int, int]]] = [[] for _ in range(N)]
    for eid, (c1, c2) in enumerate(zip(e2_c1, e2_c2)):
        c_lists[c1].append((eid, c2))
        c_lists[c2].append((eid, c1))
    max_cd = max(1, max(len(lst) for lst in c_lists))
    c_to_e2_eid = torch.full((N, max_cd), E2, device=device, dtype=torch.long)
    c_to_e2_oth = torch.zeros((N, max_cd), device=device, dtype=torch.long)
    c_to_e2_msk = torch.zeros((N, max_cd), device=device, dtype=dtype)
    for x in range(N):
        for slot, (eid, oth) in enumerate(c_lists[x]):
            c_to_e2_eid[x, slot] = eid
            c_to_e2_oth[x, slot] = oth
            c_to_e2_msk[x, slot] = 1.0

    geom = {
        "L": L, "N": N,
        "E1": E1, "E2": E2,
        "g_int": reg_int, "g_edge": reg_edge, "g_cor": reg_cor,
        "wall_bias": wall_bias,
        "deg_frac": deg_frac,
        "A_1r": A_1r, "L_smooth": L_smooth, "L_stag": L_stag,
        "e1_u": e1_u_t, "e1_v": e1_v_t, "e1_dir_flat": e1_dir_flat, "e1_mat_id": e1_mat_id,
        "e2_u": e2_u_t, "e2_v": e2_v_t, "e2_c1": e2_c1_t, "e2_c2": e2_c2_t,
        "e2_dir_flat": e2_dir_flat, "e2_mat_id": e2_mat_id,
        "c_to_e2_eid": c_to_e2_eid, "c_to_e2_oth": c_to_e2_oth, "c_to_e2_msk": c_to_e2_msk,
        "reg_masks": reg_masks,
    }
    _HEX_V12_GEOM_CACHE[key] = geom
    return geom


# ============================================================
# 1. Tiny Standalone Fused Elementwise Kernels (4 Static Width Buckets -> Zero Recompile Storms!)
# ============================================================

def _pond_scalar_upd_impl(
    Psi: torch.Tensor, L_stk: torch.Tensor,
    sp_re: torch.Tensor, sp_im: torch.Tensor,
    sm_re: torch.Tensor, sm_im: torch.Tensor,
    d_p: torch.Tensor, d_m: torch.Tensor,
    cp_re: torch.Tensor, cp_im: torch.Tensor,
    cm_re: torch.Tensor, cm_im: torch.Tensor,
) -> torch.Tensor:
    """Scalar complex pond Psi shape: (4, P, B, N) = [p_re, p_im, m_re, m_im]."""
    p_re, p_im, m_re, m_im = Psi[0], Psi[1], Psi[2], Psi[3]
    rp_re = sp_re - (L_stk[0] + d_p * p_re)
    rp_im = sp_im - (L_stk[1] + d_p * p_im)
    rm_re = sm_re - (L_stk[2] + d_m * m_re)
    rm_im = sm_im - (L_stk[3] + d_m * m_im)
    return torch.stack([
        p_re + cp_re * rp_re - cp_im * rp_im,
        p_im + cp_re * rp_im + cp_im * rp_re,
        m_re + cm_re * rm_re - cm_im * rm_im,
        m_im + cm_re * rm_im + cm_im * rm_re,
    ], dim=0)


def _cayley_llg_v12_impl(
    m: torch.Tensor, m_mid: torch.Tensor, H: torch.Tensor,
    cp: torch.Tensor, cd: torch.Tensor, dt: float,
) -> torch.Tensor:
    """Supports both static (C, 1, 1) and Living-Glia local (C, B, N) cp/cd!"""
    mx, my, mz = m_mid[0], m_mid[1], m_mid[2]
    hx, hy, hz = H[0], H[1], H[2]
    cx = my * hz - mz * hy
    cy = mz * hx - mx * hz
    cz = mx * hy - my * hx
    hdt = 0.5 * dt
    ux = hdt * (cp * hx + cd * cx)
    uy = hdt * (cp * hy + cd * cy)
    uz = hdt * (cp * hz + cd * cz)
    inv = 2.0 / (1.0 + ux * ux + uy * uy + uz * uz)
    m0x, m0y, m0z = m[0], m[1], m[2]
    tx = uy * m0z - uz * m0y
    ty = uz * m0x - ux * m0z
    tz = ux * m0y - uy * m0x
    nx = m0x + inv * (tx + uy * tz - uz * ty)
    ny = m0y + inv * (ty + uz * tx - ux * tz)
    nz = m0z + inv * (tz + ux * ty - uy * tx)
    return torch.stack([nx, ny, nz], dim=0)


def _magnon_backreact_impl(
    m_pub: torch.Tensor,
    Fp_re: torch.Tensor, Fp_im: torch.Tensor,
    Fm_re: torch.Tensor, Fm_im: torch.Tensor,
    U_rm: torch.Tensor, U_rp: torch.Tensor, U_emp: torch.Tensor,
    sc: torch.Tensor, sd: torch.Tensor, se: torch.Tensor,
    inv_Wp: torch.Tensor,
) -> torch.Tensor:
    """Exact circularly polarized Cavity-Magnon + Meissner spin backreaction torque."""
    mx, my, mz = m_pub[0], m_pub[1], m_pub[2]
    bp = sc + sd * mx
    pp = bp + se * mz
    pm = bp - se * mz
    bet_p = mz * Fp_re + my * Fp_im
    bet_m = mz * Fm_re + my * Fm_im
    hx = sd * (bet_p + bet_m) + inv_Wp * (U_rm * (1.0 - mz) + U_rp * (1.0 + mz) - 2.0 * U_emp) * mx
    hy = pp * Fp_im + pm * Fm_im
    hz = pp * Fp_re + pm * Fm_re + se * (bet_p - bet_m) + (0.5 * inv_Wp) * (U_rm - U_rp) * (1.0 - mx * mx)
    return torch.stack([hx, hy, hz], dim=0)


_V12_COMPILED: dict[str, object] = {}


def _get_v12_kernels(use_compile: bool):
    if not use_compile:
        return _pond_scalar_upd_impl, _cayley_llg_v12_impl, _magnon_backreact_impl
    if not _V12_COMPILED:
        try:
            import torch._inductor.config as _ic
            _ic.compile_threads = 4
        except Exception:
            pass
        _V12_COMPILED["pond"] = torch.compile(_pond_scalar_upd_impl, mode="default")
        _V12_COMPILED["cayley"] = torch.compile(_cayley_llg_v12_impl, mode="default")
        _V12_COMPILED["magnon"] = torch.compile(_magnon_backreact_impl, mode="default")
    return _V12_COMPILED["pond"], _V12_COMPILED["cayley"], _V12_COMPILED["magnon"]


# ============================================================
# 2. Purified Pure-Physics Stage (Mass-Weighted S^2 + Scalar Cavity-Magnon Pond + Living Glia + Edge Bonds)
# ============================================================

class HexPureV12Stage(nn.Module):
    """
    Unified Purified Pure-Physics Hex Stage for BOTH 12A (WFR Mitosis) and 12B (Living Glia + Edge Melting).
      - Spin channels C = C_pub + C_priv, each with positive Fisher-Rao mass w_a = softplus(raw_w_a) * active_mask_a
      - Circularly polarized scalar Cavity-Magnon pond Psi^+, Psi^- in C^N (4 real channels per mode p, 3x smaller!)
      - Live smooth 2-bridge vacancy w_e^vac(m) = rho_emp(e1) * rho_emp(e2) with exact Law-3 carrier backreaction!
      - Optional Rung-5 Living Glia state-dependent Onsager mobilities alpha_a(x, t) > 0, gamma_a(x, t)!
      - Optional Compartment-3 scalar spatial edge bonds b_e(t) in [0, 1] (412 bonds on 9x9) via exact proximal BE!
    """

    def __init__(
        self,
        C: int,
        C_priv: int,
        P_spec: int,
        dt: float = 0.07,
        n_pond_substeps: int = 4,
        spin_iters: int = 2,
        disable_precess: bool = False,
        use_wall_battery: bool = True,
        use_live_2br: bool = True,
        use_living_glia: bool = False,
        edge_melt_mode: str = "none",   # "none" | "adiabatic" (tau_B=0) | "living" (tau_B>0)
        use_mass_weights: bool = True,
        C_prev: int = 0,
        thermal_mode: str = "linear",
        T0: float = 0.015,
    ):
        super().__init__()
        assert P_spec % 2 == 0 and 0 <= C_priv < C
        self.C = int(C)
        self.C_priv = int(C_priv)
        self.C_pub = int(C - C_priv)
        self.P_spec = int(P_spec)
        self.P_half = int(P_spec // 2)
        self.dt = float(dt)
        self.n_pond_substeps = int(n_pond_substeps)
        self.spin_iters = int(spin_iters)
        self.disable_precess = bool(disable_precess)
        self.use_wall_battery = bool(use_wall_battery)
        self.use_live_2br = bool(use_live_2br)
        self.use_living_glia = bool(use_living_glia)
        self.edge_melt_mode = str(edge_melt_mode)
        self.use_mass_weights = bool(use_mass_weights)
        self.C_prev = int(C_prev)
        self.thermal_mode = str(thermal_mode)
        self.T0 = float(T0)
        self.lam_ref = 0.25
        self._use_fused_triton = False

        # Carbon Patch 1: explicit per-channel init_thetas buffer (copied verbatim on split!)
        self.register_buffer("init_thetas", torch.linspace(-0.22, 0.22, C, dtype=torch.float64))
        self.register_buffer("active_mask", torch.ones(C, dtype=torch.float32))
        self.register_buffer("melt_ramp", torch.ones(C, dtype=torch.float32))

        # Fisher-Rao channel masses w_a = softplus(raw_w_a) * active_mask * melt_ramp
        if use_mass_weights:
            self.raw_w = nn.Parameter(torch.full((C,), inv_softplus(1.0)))
        else:
            self.register_buffer("raw_w", torch.full((C,), inv_softplus(1.0)))

        # Cavity metric g(x) = g_int + softplus(raw_g_edge)*g_edge + softplus(raw_g_cor)*g_cor
        self.raw_g_edge = nn.Parameter(torch.tensor(inv_softplus(1.25)))
        self.raw_g_cor = nn.Parameter(torch.tensor(inv_softplus(1.65)))

        # Strictly off-diagonal symmetric J_self (diag===0), skew-symmetric D_self, symmetric J_1r & J_2br
        stril_r, stril_c = torch.tril_indices(C, C, offset=-1)
        tril_r, tril_c = torch.tril_indices(C, C, offset=0)
        self.register_buffer("stril_r", stril_r)
        self.register_buffer("stril_c", stril_c)
        self.register_buffer("tril_r", tril_r)
        self.register_buffer("tril_c", tril_c)

        n_off = C * (C - 1) // 2
        n_sym = C * (C + 1) // 2
        sc_c = 0.22 / math.sqrt(C)
        self.J_self_stril = nn.Parameter(torch.randn(n_off) * sc_c)
        self.D_self_stril = nn.Parameter(torch.randn(n_off) * sc_c)
        self.J_1r_tril = nn.Parameter(torch.randn(n_sym) * sc_c)
        self.J_2br_tril = nn.Parameter(torch.randn(n_sym) * (0.75 * sc_c))
        self.K_anis = nn.Parameter(torch.randn(C) * 0.10)

        # Minimal global external fields + persistent input Zeeman battery
        self.bx_base = nn.Parameter(torch.zeros(C))
        self.bz_turn = nn.Parameter(torch.randn(C) * 0.12)
        self.b_wall = nn.Parameter(torch.randn(C) * 0.30)
        self.lam_in = nn.Parameter(torch.linspace(0.24, 0.50, C))

        # Optional Wall-Battery Zeeman injection strictly in E_wb
        if use_wall_battery:
            self.eta_wb_even = nn.Parameter(torch.randn(2, C) * 0.12)
            self.eta_wb_odd = nn.Parameter(torch.randn(2, C) * 0.18)
        else:
            self.eta_wb_even = None
            self.eta_wb_odd = None

        # Optional upstream stage coupling (for one-way detached Micro -> Macro control)
        if self.C_prev > 0:
            self.C_1to2 = nn.Parameter(torch.randn(C, self.C_prev) * (0.30 / math.sqrt(self.C_prev)))
        else:
            self.C_1to2 = None

        # Exact Textbook Gilbert parameters (deeply underdamped init: |gamma| ~ 1.5, alpha ~ 0.18)
        if disable_precess:
            self.register_buffer("gamma", torch.zeros(C))
        else:
            signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(C)])
            self.gamma = nn.Parameter(signs * torch.linspace(1.2, 1.8, C))
        self.raw_alpha = nn.Parameter(torch.full((C,), inv_softplus(0.18)))

        # Optional Rung-5 Living Glia state-dependent Onsager kinetic mobilities (Carbon's 3 guards!)
        if use_living_glia:
            # kappa_a_coh = -0.8 + softplus(raw) > -0.8 (init 0.0 -> raw = inv_softplus(0.8))
            self.raw_ka_coh = nn.Parameter(torch.full((C,), inv_softplus(0.8)))
            # kappa_a_glia = softplus(raw) >= 0 (init ~0.05)
            self.raw_ka_glia = nn.Parameter(torch.full((C,), inv_softplus(0.05)))
            self.kg_frust = nn.Parameter(torch.zeros(C))
            self.kg_glia = nn.Parameter(torch.zeros(C))
        else:
            self.raw_ka_coh = None
            self.raw_ka_glia = None
            self.kg_frust = None
            self.kg_glia = None

        # Optional Compartment-3 Scalar Spatial Edge Bonds b_e(t) in [0, 1]
        if edge_melt_mode != "none":
            # Elastic bond stiffness chi_B > 0 (init ~0.35 so frustrated edges u_e < 0 visibly melt!)
            self.raw_chi_b1 = nn.Parameter(torch.tensor(inv_softplus(0.35)))
            self.raw_chi_b2 = nn.Parameter(torch.tensor(inv_softplus(0.35)))
            if edge_melt_mode == "living":
                self.raw_tau_b1 = nn.Parameter(torch.tensor(inv_softplus(0.15)))
                self.raw_tau_b2 = nn.Parameter(torch.tensor(inv_softplus(0.15)))
            else:
                self.raw_tau_b1 = None
                self.raw_tau_b2 = None
        else:
            self.raw_chi_b1 = None
            self.raw_chi_b2 = None
            self.raw_tau_b1 = None
            self.raw_tau_b2 = None

        # Compartment 2: Scalar Complex Cavity-Magnon Pond (Psi_p^+, Psi_p^- in C^N)
        self.src_c = nn.Parameter(torch.ones(self.C_pub))
        self.src_d = nn.Parameter(torch.zeros(self.C_pub))
        self.src_e = nn.Parameter(torch.randn(self.C_pub) * 0.22)
        self.C_spec = nn.Parameter(torch.randn(P_spec, self.C_pub) * (0.35 / math.sqrt(self.C_pub)))

        init_k = torch.linspace(-0.9, 0.7, self.P_half).repeat(2)
        self.raw_kappa = nn.Parameter(init_k)
        self.raw_w_spec = nn.Parameter(torch.full((P_spec,), inv_softplus(0.32)))
        init_tau = torch.linspace(0.08, 0.65, P_spec)
        self.raw_tau = nn.Parameter(torch.tensor([inv_softplus(float(t) - 5e-3) for t in init_tau]))
        self.tau_w = nn.Parameter(torch.linspace(-0.45, 0.45, P_spec))
        self.raw_mu_opp = nn.Parameter(torch.full((P_spec,), inv_softplus(1.40)))
        self.raw_mu_emp = nn.Parameter(torch.full((P_spec,), inv_softplus(0.35)))

    # ---- Exact Parameter Accessors ----

    def get_w(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        w = F.softplus(self.raw_w) * self.active_mask.to(dtype=self.raw_w.dtype) * self.melt_ramp.to(dtype=self.raw_w.dtype)
        return w.to(dtype=dtype) if dtype is not None else w

    def get_metric(self, geom: dict) -> torch.Tensor:
        ge = F.softplus(self.raw_g_edge) + 1e-3
        gc = F.softplus(self.raw_g_cor) + 1e-3
        return geom["g_int"] + ge * geom["g_edge"] + gc * geom["g_cor"]

    def get_alpha0(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha) + 0.01

    def get_J_self(self, dtype: torch.dtype) -> torch.Tensor:
        J = torch.zeros((self.C, self.C), device=self.J_self_stril.device, dtype=dtype)
        v = self.J_self_stril.to(dtype=dtype)
        J[self.stril_r, self.stril_c] = v
        return J + J.T

    def get_D_self(self, dtype: torch.dtype) -> torch.Tensor:
        D = torch.zeros((self.C, self.C), device=self.D_self_stril.device, dtype=dtype)
        v = self.D_self_stril.to(dtype=dtype)
        D[self.stril_r, self.stril_c] = v
        return D - D.T

    def get_J_1r(self, dtype: torch.dtype) -> torch.Tensor:
        J = torch.zeros((self.C, self.C), device=self.J_1r_tril.device, dtype=dtype)
        v = self.J_1r_tril.to(dtype=dtype)
        J[self.tril_r, self.tril_c] = v
        J[self.tril_c, self.tril_r] = v
        return J

    def get_J_2br(self, dtype: torch.dtype) -> torch.Tensor:
        J = torch.zeros((self.C, self.C), device=self.J_2br_tril.device, dtype=dtype)
        v = self.J_2br_tril.to(dtype=dtype)
        J[self.tril_r, self.tril_c] = v
        J[self.tril_c, self.tril_r] = v
        return J

    def get_kappas(self) -> torch.Tensor:
        return F.softplus(self.raw_kappa) + 0.08

    def get_w_spec(self) -> torch.Tensor:
        return F.softplus(self.raw_w_spec) + 1e-3

    def get_taus(self) -> torch.Tensor:
        return F.softplus(self.raw_tau) + 5e-3

    def get_mu_opp(self) -> torch.Tensor:
        return F.softplus(self.raw_mu_opp)

    def get_mu_emp(self) -> torch.Tensor:
        return F.softplus(self.raw_mu_emp)

    def get_chi_b(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        c1 = (F.softplus(self.raw_chi_b1) + 0.05).to(dtype=dtype)
        c2 = (F.softplus(self.raw_chi_b2) + 0.05).to(dtype=dtype)
        return c1, c2

    def get_tau_b(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.raw_tau_b1 is None:
            z = torch.zeros((), device=self.raw_g_edge.device, dtype=dtype)
            return z, z
        return F.softplus(self.raw_tau_b1).to(dtype=dtype), F.softplus(self.raw_tau_b2).to(dtype=dtype)

    def thermal_temp(self, k: int, K_max: int) -> float:
        if (not self.training) or self.thermal_mode == "none" or self.T0 <= 0.0:
            return 0.0
        lin = max(0.0, 1.0 - float(k - 1) / float(max(1, K_max)))
        return self.T0 * lin

    def init_spin_state(self, board: torch.Tensor) -> torch.Tensor:
        B, L, _ = board.shape
        N = L * L
        b = board.reshape(B, N)
        occ = b.abs()
        emp = 1.0 - occ
        dt = board.dtype
        th = self.init_thetas.to(device=board.device, dtype=dt).view(self.C, 1, 1)
        mx = emp.unsqueeze(0) + occ.unsqueeze(0) * torch.sin(th)
        my = torch.zeros_like(mx)
        mz = b.unsqueeze(0) * torch.cos(th)
        return torch.stack([mx, my, mz], dim=0).contiguous()

    def build_h_ext(
        self,
        geom: dict,
        m0_scbn: torch.Tensor,
        turns: torch.Tensor,
        wb: dict | None = None,
        m_prev: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        use_board_battery: bool = True,
    ) -> torch.Tensor:
        B, N = m0_scbn.shape[2], geom["N"]
        dt = m0_scbn.dtype
        hx = self.bx_base.to(dtype=dt).view(self.C, 1, 1).expand(self.C, B, N)
        hy = torch.zeros_like(hx)
        hz = (
            self.bz_turn.to(dtype=dt).view(self.C, 1, 1) * turns.view(1, B, 1)
            + self.b_wall.to(dtype=dt).view(self.C, 1, 1) * geom["wall_bias"].view(1, 1, N)
        ).expand(self.C, B, N)

        if self.use_wall_battery and wb is not None:
            ue = wb["u_even"].to(dtype=dt)
            uo = wb["u_odd"].to(dtype=dt)
            hx = hx + torch.einsum("mc,bmn->cbn", self.eta_wb_even.to(dtype=dt), ue)
            hz = hz + torch.einsum("mc,bmn->cbn", self.eta_wb_odd.to(dtype=dt), uo)

        h_ext = torch.stack([hx, hy, hz], dim=0)
        if use_board_battery:
            h_ext = h_ext + self.lam_in.to(dtype=dt).view(1, self.C, 1, 1) * m0_scbn

        if self.C_prev > 0 and m_prev is not None:
            C12 = self.C_1to2.to(dtype=dt)
            mp = m_prev if w_prev is None else (m_prev * w_prev.to(dtype=dt).view(1, self.C_prev, 1, 1))
            h_prev = torch.matmul(C12, mp.reshape(3, self.C_prev, B * N)).view(3, self.C, B, N)
            h_ext = h_ext + h_prev
        return h_ext

    # ---- Exact Helpers for Mass-Weighted Densities, Smooth 2-Bridge & Scalar Cavity-Magnon Pond ----

    def _compute_rhos(self, m_scbn: torch.Tensor, w_pub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Carbon Patch 2: Normalize all Meissner & vacancy densities by W_pub = sum_{a<C_pub} w_a!"""
        m_pub = m_scbn[:, :self.C_pub]  # (3, C_pub, B, N)
        W_pub = w_pub.sum().clamp_min(1e-8)
        inv_Wp = 1.0 / W_pub
        wv = w_pub.view(self.C_pub, 1, 1)
        mx2 = m_pub[0] * m_pub[0]
        omx2 = 1.0 - mx2
        rho_emp = (wv * mx2).sum(dim=0) * inv_Wp
        rho_p = 0.5 * (wv * omx2 * (1.0 + m_pub[2])).sum(dim=0) * inv_Wp
        rho_m = 0.5 * (wv * omx2 * (1.0 - m_pub[2])).sum(dim=0) * inv_Wp
        return rho_p, rho_m, rho_emp, inv_Wp

    def _compute_scalar_sources(
        self, m_scbn: torch.Tensor, g_flat: torch.Tensor, w_pub: torch.Tensor,
        C_sp: torch.Tensor, sc: torch.Tensor, sd: torch.Tensor, se: torch.Tensor,
    ):
        """
        Circularly polarized scalar complex sources s_p^± = s_re^± + i s_im^±, shape (P, B, N) each!
          s_p^±(x) = g(x) * sum_{a in pub} w_a * C_{pa} * (c_a + d_a m_x ± e_a m_z) * (m_z + i m_y)
        """
        B, N = m_scbn.shape[2], m_scbn.shape[3]
        m_pub = m_scbn[:, :self.C_pub]  # (3, C_pub, B, N)
        mx, my, mz = m_pub[0], m_pub[1], m_pub[2]
        gw = g_flat.squeeze(0) * w_pub.view(self.C_pub, 1, 1)  # (C_pub, 1, N)
        bp = sc + sd * mx
        pp = (bp + se * mz) * gw
        pm = (bp - se * mz) * gw
        # Stack [pp*mz, pp*my, pm*mz, pm*my] into ONE batched GEMM (4, C_pub, B*N) -> (4, P, B, N)!
        stk = torch.stack([pp * mz, pp * my, pm * mz, pm * my], dim=0).reshape(4, self.C_pub, B * N)
        out = torch.matmul(C_sp, stk).view(4, self.P_spec, B, N)
        return out[0], out[1], out[2], out[3]

    def _apply_lap_scalar(self, Psi: torch.Tensor, L_smooth: torch.Tensor, L_stag: torch.Tensor) -> torch.Tensor:
        """Psi shape: (4, P, B, N) -> exact conservative Hex Laplacian (3x fewer elements than v11!)."""
        ph = self.P_half
        x_sm = torch.matmul(Psi[:, :ph], L_smooth)
        x_st = torch.matmul(Psi[:, ph:], L_stag)
        return torch.cat([x_sm, x_st], dim=1)

    def _compute_local_gilbert(
        self, m_mid: torch.Tensor, Psi: torch.Tensor, w_all: torch.Tensor,
        alpha0: torch.Tensor, gamma0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Rung-5 Living Glia state-dependent Onsager mobilities (Carbon's 3 Guards!):
          I_glia(x, t) = (1/P) sum_p (|Psi_p^+|^2 + |Psi_p^-|^2)   [C_2-even, Z_2xT-even]
          Phi_coh(x, t) = || (1/W) sum_a w_a m_a ||^2              [C_2-even, Z_2xT-even]
          alpha_a(x, t) = alpha_{0,a} * (1 + k^a_coh * Phi_coh) / (1 + k^a_glia * I_glia) > 0 strictly!
          gamma_a(x, t) = clamp(gamma_{0,a} * (1 + k^g_frust*(1 - Phi_coh) + k^g_glia * I_glia/(1+I_glia)), -3.5, 3.5)
        Returns (c_prec, c_damp) of shape (C, 1, 1) if static or (C, B, N) if Living Glia!
        """
        dt = m_mid.dtype
        if not self.use_living_glia:
            g = gamma0.view(self.C, 1, 1)
            a = alpha0.view(self.C, 1, 1)
        else:
            I_glia = (Psi * Psi).sum(dim=0).mean(dim=0)  # (B, N) >= 0
            W_tot = w_all.sum().clamp_min(1e-8)
            m_bar = (m_mid * w_all.view(1, self.C, 1, 1)).sum(dim=1) / W_tot  # (3, B, N)
            Phi_coh = (m_bar * m_bar).sum(dim=0).clamp(0.0, 1.0)              # (B, N) in [0, 1]

            # Carbon Guard 1: ka_coh > -0.8, ka_glia >= 0 => alpha > 0.2 * alpha0 > 0 ALWAYS!
            ka_coh = (-0.8 + F.softplus(self.raw_ka_coh)).to(dtype=dt).view(self.C, 1, 1)
            ka_glia = F.softplus(self.raw_ka_glia).to(dtype=dt).view(self.C, 1, 1)
            kg_fr = self.kg_frust.to(dtype=dt).view(self.C, 1, 1)
            kg_gl = self.kg_glia.to(dtype=dt).view(self.C, 1, 1)

            a = alpha0.view(self.C, 1, 1) * (1.0 + ka_coh * Phi_coh.unsqueeze(0)) / (1.0 + ka_glia * I_glia.unsqueeze(0))
            g_raw = gamma0.view(self.C, 1, 1) * (
                1.0 + kg_fr * (1.0 - Phi_coh.unsqueeze(0)) + kg_gl * (I_glia / (1.0 + I_glia)).unsqueeze(0)
            )
            g = g_raw.clamp(-3.5, 3.5)

        w0 = torch.sqrt(g * g + 1.0)
        den = 1.0 + a * a
        return g / den, (a * w0) / den

    def _gather_sym_adj(self, weights_be: torch.Tensor, mat_id: torch.Tensor, B: int, N: int) -> torch.Tensor:
        """Atomic-free coalesced (B, N, N) symmetric adjacency builder from undirected edge weights (B, E)!"""
        w_pad = F.pad(weights_be, (0, 1))  # trailing 0.0 for non-edges!
        return w_pad[:, mat_id].view(B, N, N)

    def _compute_edge_stresses(
        self, m_scbn: torch.Tensor, g_1d: torch.Tensor, w_all: torch.Tensor,
        J_1r: torch.Tensor, J_2br: torch.Tensor,
        rho_emp: torch.Tensor, geom: dict, static_w2_e: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute exact undirected edge stresses u_e = (1/3) * g_i * g_j * (m_i^T W J W m_j) for 1-ring & 2-bridge!
        100% vectorized over all E1=212 and E2=200 edges simultaneously (ZERO Python loops!).
        Also returns smooth (or static) 2-bridge vacancy w_vac_e (B, E2).
        """
        B, N = m_scbn.shape[2], geom["N"]
        wm = m_scbn * w_all.view(1, self.C, 1, 1)  # (3, C, B, N)
        # Jwm: (3, C, B, N)
        J1_wm = torch.matmul(J_1r, wm.reshape(3, self.C, B * N)).view(3, self.C, B, N)
        J2_wm = torch.matmul(J_2br, wm.reshape(3, self.C, B * N)).view(3, self.C, B, N)

        e1_u, e1_v = geom["e1_u"], geom["e1_v"]
        e2_u, e2_v = geom["e2_u"], geom["e2_v"]

        # Undirected dot products: sum_{s, c} wm[s, c, b, u] * Jwm[s, c, b, v] -> (B, E)
        dot1 = (wm[:, :, :, e1_u] * J1_wm[:, :, :, e1_v]).sum(dim=(0, 1))
        gg1 = (g_1d[e1_u] * g_1d[e1_v]).unsqueeze(0)
        u_1r = (1.0 / 3.0) * gg1 * dot1  # (B, E1)

        dot2 = (wm[:, :, :, e2_u] * J2_wm[:, :, :, e2_v]).sum(dim=(0, 1))
        gg2 = (g_1d[e2_u] * g_1d[e2_v]).unsqueeze(0)
        if self.use_live_2br:
            w_vac_e = rho_emp[:, geom["e2_c1"]] * rho_emp[:, geom["e2_c2"]]  # (B, E2)
        else:
            w_vac_e = static_w2_e
        u_2br_raw = (1.0 / 3.0) * gg2 * dot2  # without w_vac_e (needed for carrier backreaction Q_e = 0.5*b*u_2br_raw!)
        return u_1r, u_2br_raw, w_vac_e

    def _pack_params(self, dtype: torch.dtype) -> tuple:
        w_all = self.get_w(dtype)
        w_pub = w_all[:self.C_pub]
        J_self = self.get_J_self(dtype)
        D_self = self.get_D_self(dtype)
        J_1r = self.get_J_1r(dtype)
        J_2br = self.get_J_2br(dtype)
        K_anis = self.K_anis.to(dtype=dtype)
        alpha0 = self.get_alpha0().to(dtype=dtype)
        gamma0 = self.gamma.to(dtype=dtype)
        kappas = self.get_kappas().to(dtype=dtype)
        inv_norm = 1.0 / (self.lam_ref + kappas * kappas)
        ksq = kappas * kappas
        w_spec = self.get_w_spec().to(dtype=dtype)
        taus = self.get_taus().to(dtype=dtype)
        tau_w = self.tau_w.to(dtype=dtype)
        mu_opp = self.get_mu_opp().to(dtype=dtype)
        mu_emp = self.get_mu_emp().to(dtype=dtype)
        C_sp = self.C_spec.to(dtype=dtype)
        sc = self.src_c.to(dtype=dtype).view(self.C_pub, 1, 1)
        sd = self.src_d.to(dtype=dtype).view(self.C_pub, 1, 1)
        se = self.src_e.to(dtype=dtype).view(self.C_pub, 1, 1)
        return (
            w_all, w_pub, J_self, D_self, J_1r, J_2br, K_anis,
            alpha0, gamma0, inv_norm, ksq, w_spec, taus, tau_w,
            mu_opp, mu_emp, C_sp, sc, sd, se,
        )

    def compute_H_and_energy(
        self,
        m_scbn: torch.Tensor,
        Psi: torch.Tensor,        # (4, P, B, N)
        b_1r: torch.Tensor | None,  # (B, E1) or None (== 1)
        b_2br: torch.Tensor | None, # (B, E2) or None (== 1)
        g_1d: torch.Tensor,
        g_flat: torch.Tensor,
        h_ext: torch.Tensor,
        geom: dict,
        packed: tuple,
        static_w2_e: torch.Tensor | None = None,
        need_energy: bool = False,
        extra_H: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Exact variational field H_a(x) = -(1 / (g(x) w_a)) dE_tot/dm_a(x) AND optional exact total free energy E_tot(B,)!
        """
        (
            w_all, w_pub, J_self, D_self, J_1r, J_2br, K_anis,
            _, _, inv_norm, ksq, w_spec, _, _,
            mu_opp, mu_emp, C_sp, sc, sd, se,
        ) = packed
        B, N = m_scbn.shape[2], geom["N"]
        dt = m_scbn.dtype
        _, _, magnon_fn = _get_v12_kernels(m_scbn.is_cuda and self._use_fused_triton and (not need_energy))

        # 1. On-site Heisenberg J_self, Chiral DMI D_self, Anisotropy K_anis, External h_ext
        wm = m_scbn * w_all.view(1, self.C, 1, 1)  # (3, C, B, N)
        H_j = torch.matmul(J_self, wm.reshape(3, self.C, B * N)).view(3, self.C, B, N)
        D_yz = torch.matmul(D_self, wm[1:3].reshape(2, self.C, B * N)).view(2, self.C, B, N)
        H_x = h_ext[0] + H_j[0]
        H_y = h_ext[1] + H_j[1] - D_yz[1]
        H_z = h_ext[2] + H_j[2] + D_yz[0] + K_anis.view(self.C, 1, 1) * m_scbn[2]
        H = torch.stack([H_x, H_y, H_z], dim=0)

        # 2. Spatial 1-ring & 2-bridge (with optional b_e(t) and live smooth 2-bridge vacancy + Law-3 carrier backreaction!)
        rho_p, rho_m, rho_emp, inv_Wp = self._compute_rhos(m_scbn, w_pub)
        gwm = wm * g_flat  # (3, C, B, N)

        if b_1r is None:
            S_1r = torch.matmul(gwm, geom["A_1r"])
        else:
            W1_mat = self._gather_sym_adj(b_1r * (1.0 / 6.0), geom["e1_mat_id"], B, N)
            S_1r = torch.matmul(gwm.permute(2, 0, 1, 3).reshape(B, 3 * self.C, N), W1_mat).view(B, 3, self.C, N).permute(1, 2, 0, 3)
        H = H + torch.matmul(J_1r, S_1r.reshape(3, self.C, B * N)).view(3, self.C, B, N)

        w_vac_e = (rho_emp[:, geom["e2_c1"]] * rho_emp[:, geom["e2_c2"]]) if self.use_live_2br else static_w2_e
        eff_b2 = (w_vac_e if b_2br is None else (b_2br * w_vac_e)) * (1.0 / 6.0)
        W2_mat = self._gather_sym_adj(eff_b2, geom["e2_mat_id"], B, N)
        # Single J_2br GEMM reused for BOTH endpoint exchange AND Law-3 carrier backreaction!
        J2_wm = torch.matmul(J_2br, wm.reshape(3, self.C, B * N)).view(3, self.C, B, N)
        g_J2_wm = J2_wm * g_flat
        H_2br = torch.matmul(g_J2_wm.permute(2, 0, 1, 3).reshape(B, 3 * self.C, N), W2_mat).view(B, 3, self.C, N).permute(1, 2, 0, 3)
        H = H + H_2br

        # Law-3 exact variational backreaction on threatened 2-bridge carrier squares (atomic-free coalesced gather!)
        if self.use_live_2br:
            e2_u, e2_v = geom["e2_u"], geom["e2_v"]
            dot2 = (wm[:, :, :, e2_u] * J2_wm[:, :, :, e2_v]).sum(dim=(0, 1))
            Q_e = (1.0 / 6.0) * (g_1d[e2_u] * g_1d[e2_v]).unsqueeze(0) * dot2
            if b_2br is not None:
                Q_e = Q_e * b_2br
            Q_pad = F.pad(Q_e, (0, 1))  # (B, E2+1)
            V_vac = (Q_pad[:, geom["c_to_e2_eid"]] * rho_emp[:, geom["c_to_e2_oth"]] * geom["c_to_e2_msk"].unsqueeze(0)).sum(dim=-1)
            h_vac_x = ((2.0 * inv_Wp) * (V_vac / g_1d.unsqueeze(0))).unsqueeze(0) * m_scbn[0, :self.C_pub]  # (C_pub, B, N)
            if self.C_priv == 0:
                H = torch.stack([H[0] + h_vac_x, H[1], H[2]], dim=0)
            else:
                z_p = torch.zeros((self.C_priv, B, N), device=m_scbn.device, dtype=dt)
                H = torch.stack([H[0] + torch.cat([h_vac_x, z_p], dim=0), H[1], H[2]], dim=0)

        # 3. Scalar Cavity-Magnon Pond + Meissner Backreaction on Public Spins
        wA = Psi * w_spec.view(1, self.P_spec, 1, 1)  # (4, P, B, N)
        F_stk = torch.matmul(C_sp.T, wA.reshape(4, self.P_spec, B * N)).view(4, self.C_pub, B, N)
        Fp_re, Fp_im, Fm_re, Fm_im = F_stk[0], F_stk[1], F_stk[2], F_stk[3]

        I_p = Psi[0] * Psi[0] + Psi[1] * Psi[1]  # (P, B, N)
        I_m = Psi[2] * Psi[2] + Psi[3] * Psi[3]  # (P, B, N)
        we = 0.5 * w_spec * inv_norm
        U_rm = torch.einsum("p,pbn->bn", we * mu_opp, I_p).unsqueeze(0)
        U_rp = torch.einsum("p,pbn->bn", we * mu_opp, I_m).unsqueeze(0)
        U_emp = torch.einsum("p,pbn->bn", we * mu_emp, I_p + I_m).unsqueeze(0)

        H_pub = magnon_fn(m_scbn[:, :self.C_pub], Fp_re, Fp_im, Fm_re, Fm_im, U_rm, U_rp, U_emp, sc, sd, se, inv_Wp)
        if self.C_priv == 0:
            H = H + H_pub
        else:
            z_priv = torch.zeros((3, self.C_priv, B, N), device=m_scbn.device, dtype=dt)
            H = H + torch.cat([H_pub, z_priv], dim=1)

        if extra_H is not None:
            H = H + extra_H

        if not need_energy:
            return H, None

        # ---- Exact Total Joint Free Energy E_tot[m, Psi, b] (for float64 1e-12 verification!) ----
        gw_flat = g_flat * w_all.view(1, self.C, 1, 1)
        E_self = -0.5 * (gw_flat * m_scbn * H_j).sum(dim=(0, 1, 3))
        E_dmi = 0.5 * (gw_flat[0] * (m_scbn[1] * D_yz[1] - m_scbn[2] * D_yz[0])).sum(dim=(0, 2))
        E_anis = -0.5 * (gw_flat[0] * K_anis.view(self.C, 1, 1) * (m_scbn[2] * m_scbn[2])).sum(dim=(0, 2))
        E_ext = -(gw_flat * h_ext * m_scbn).sum(dim=(0, 1, 3))

        # Exact edge spin energy: -1/2 sum_{i} g_i m_i . (w_i H_edge_i) == -(1/6) sum_{e={i,j}} b_e g_i g_j m_i^T W J W m_j
        H_1r = torch.matmul(J_1r, S_1r.reshape(3, self.C, B * N)).view(3, self.C, B, N)
        E_1r = -0.5 * (gw_flat * m_scbn * H_1r).sum(dim=(0, 1, 3))
        E_2br = -0.5 * (gw_flat * m_scbn * H_2br).sum(dim=(0, 1, 3))

        # Compartment-3 Bond elastic energy (chi_B / 2) sum (b_e - 1)^2
        E_b_el = torch.zeros((B,), device=m_scbn.device, dtype=dt)
        if b_1r is not None and b_2br is not None:
            chi1, chi2 = self.get_chi_b(dt)
            E_b_el = 0.5 * chi1 * ((b_1r - 1.0) ** 2).sum(dim=1) + 0.5 * chi2 * ((b_2br - 1.0) ** 2).sum(dim=1)

        # Scalar Cavity-Magnon Pond Energy
        sp_re, sp_im, sm_re, sm_im = self._compute_scalar_sources(m_scbn, g_flat, w_pub, C_sp, sc, sd, se)
        inv_n_v = inv_norm.view(self.P_spec, 1, 1)
        ksq_v = ksq.view(self.P_spec, 1, 1)
        g_bn = g_1d.view(1, 1, N)
        d_p = inv_n_v * (ksq_v + g_bn * (mu_opp.view(self.P_spec, 1, 1) * rho_m.unsqueeze(0) + mu_emp.view(self.P_spec, 1, 1) * rho_emp.unsqueeze(0)))
        d_m = inv_n_v * (ksq_v + g_bn * (mu_opp.view(self.P_spec, 1, 1) * rho_p.unsqueeze(0) + mu_emp.view(self.P_spec, 1, 1) * rho_emp.unsqueeze(0)))
        L_stk = inv_norm.view(1, self.P_spec, 1, 1) * self._apply_lap_scalar(Psi, geom["L_smooth"], geom["L_stag"])
        Ep = 0.5 * (Psi[0] * (L_stk[0] + d_p * Psi[0]) + Psi[1] * (L_stk[1] + d_p * Psi[1])).sum(dim=2) - (sp_re * Psi[0] + sp_im * Psi[1]).sum(dim=2)
        Em = 0.5 * (Psi[2] * (L_stk[2] + d_m * Psi[2]) + Psi[3] * (L_stk[3] + d_m * Psi[3])).sum(dim=2) - (sm_re * Psi[2] + sm_im * Psi[3]).sum(dim=2)
        E_pond = (w_spec.view(self.P_spec, 1) * (Ep + Em)).sum(dim=0)

        E_tot = E_self + E_dmi + E_anis + E_ext + E_1r + E_2br + E_b_el + E_pond
        return H, E_tot

    def step_pond_substeps(
        self, Psi: torch.Tensor, m_scbn: torch.Tensor, g_1d: torch.Tensor, g_flat: torch.Tensor,
        geom: dict, packed: tuple, record_sub_E: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        (
            _, w_pub, _, _, _, _, _,
            _, _, inv_norm, ksq, w_spec, taus, tau_w,
            mu_opp, mu_emp, C_sp, sc, sd, se,
        ) = packed
        N = geom["N"]
        pond_fn, _, _ = _get_v12_kernels(m_scbn.is_cuda and self._use_fused_triton and (not record_sub_E))

        rho_p, rho_m, rho_emp, _ = self._compute_rhos(m_scbn, w_pub)
        sp_re, sp_im, sm_re, sm_im = self._compute_scalar_sources(m_scbn, g_flat, w_pub, C_sp, sc, sd, se)

        inv_n_v = inv_norm.view(self.P_spec, 1, 1)
        ksq_v = ksq.view(self.P_spec, 1, 1)
        g_bn = g_1d.view(1, 1, N)
        d_p = inv_n_v * (ksq_v + g_bn * (mu_opp.view(self.P_spec, 1, 1) * rho_m.unsqueeze(0) + mu_emp.view(self.P_spec, 1, 1) * rho_emp.unsqueeze(0)))
        d_m = inv_n_v * (ksq_v + g_bn * (mu_opp.view(self.P_spec, 1, 1) * rho_p.unsqueeze(0) + mu_emp.view(self.P_spec, 1, 1) * rho_emp.unsqueeze(0)))
        deg_eff = inv_n_v * geom["deg_frac"].view(1, 1, N)

        h = self.dt / float(self.n_pond_substeps)
        td = taus.view(self.P_spec, 1, 1)
        tw = tau_w.view(self.P_spec, 1, 1)
        ap = td + h * (deg_eff + d_p)
        inv_dp = h / (ap * ap + tw * tw)
        cp_re, cp_im = ap * inv_dp, -tw * inv_dp
        am = td + h * (deg_eff + d_m)
        inv_dm = h / (am * am + tw * tw)
        cm_re, cm_im = am * inv_dm, -tw * inv_dm

        inv_n4 = inv_norm.view(1, self.P_spec, 1, 1)
        sub_Es = []

        def _eval_ep(P_cur):
            Ls = inv_n4 * self._apply_lap_scalar(P_cur, geom["L_smooth"], geom["L_stag"])
            Ep = 0.5 * (P_cur[0] * (Ls[0] + d_p * P_cur[0]) + P_cur[1] * (Ls[1] + d_p * P_cur[1])).sum(dim=2) - (sp_re * P_cur[0] + sp_im * P_cur[1]).sum(dim=2)
            Em = 0.5 * (P_cur[2] * (Ls[2] + d_m * P_cur[2]) + P_cur[3] * (Ls[3] + d_m * P_cur[3])).sum(dim=2) - (sm_re * P_cur[2] + sm_im * P_cur[3]).sum(dim=2)
            return (w_spec.view(self.P_spec, 1) * (Ep + Em)).sum(dim=0)

        Psi_cur = Psi
        if record_sub_E:
            sub_Es.append(_eval_ep(Psi_cur))
        for _ in range(self.n_pond_substeps):
            L_stk = inv_n4 * self._apply_lap_scalar(Psi_cur, geom["L_smooth"], geom["L_stag"])
            Psi_cur = pond_fn(Psi_cur, L_stk, sp_re, sp_im, sm_re, sm_im, d_p, d_m, cp_re, cp_im, cm_re, cm_im)
            if record_sub_E:
                sub_Es.append(_eval_ep(Psi_cur))
        return Psi_cur, sub_Es

    def step_spin_block(
        self, m_scbn: torch.Tensor, Psi: torch.Tensor,
        b_1r: torch.Tensor | None, b_2br: torch.Tensor | None,
        g_1d: torch.Tensor, g_flat: torch.Tensor, h_ext: torch.Tensor,
        geom: dict, packed: tuple, T_k: float,
        static_w2_e: torch.Tensor | None = None,
        extra_H: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Block 1: Spin Picard Cayley LLG (spin_iters=2) with frozen (Psi, b).
        Evaluates Living-Glia (alpha, gamma) at m_mid (Carbon Guard 2) + mass-weighted detached FDT noise (Carbon Patch 4 & Guard 3)!
        """
        w_all, alpha0, gamma0 = packed[0], packed[7], packed[8]
        _, cayley_fn, _ = _get_v12_kernels(m_scbn.is_cuda and self._use_fused_triton)
        N = geom["N"]
        dt_t = m_scbn.dtype

        # Pre-draw thermal unit normal once per tick (same noise across Picard iters -> consistent midpoint!)
        z_noise = torch.randn_like(m_scbn) if T_k > 0.0 else None
        w_fdt = w_all.detach().clamp_min(0.05).view(1, self.C, 1, 1)
        g_fdt = g_1d.detach().view(1, 1, 1, N)

        m_next = m_scbn
        for it in range(self.spin_iters):
            if it == 0:
                m_mid = m_scbn
            else:
                m_mid = 0.5 * (m_scbn + m_next)
                m_mid = m_mid / torch.sqrt((m_mid * m_mid).sum(dim=0, keepdim=True).clamp_min(1e-12))

            H_mid, _ = self.compute_H_and_energy(
                m_mid, Psi, b_1r, b_2br, g_1d, g_flat, h_ext, geom, packed,
                static_w2_e=static_w2_e, need_energy=False, extra_H=extra_H,
            )
            cp, cd = self._compute_local_gilbert(m_mid, Psi, w_all, alpha0, gamma0)
            if z_noise is not None:
                # Carbon Patch 4 + Guard 3: detached (1, C, B, N) or (1, C, 1, N) FDT noise!
                cp_d = cp.detach().unsqueeze(0)
                cd_d = cd.detach().unsqueeze(0)
                denom = (g_fdt * w_fdt * self.dt * (cp_d * cp_d + cd_d * cd_d)).clamp_min(1e-8)
                sigma = torch.sqrt((2.0 * cd_d * float(T_k)) / denom)
                H_mid = H_mid + sigma * z_noise

            m_cand = cayley_fn(m_scbn, m_mid, H_mid, cp, cd, self.dt)
            if it < self.spin_iters - 1:
                m_mix = 0.5 * m_next + 0.5 * m_cand
                m_next = m_mix / torch.sqrt((m_mix * m_mix).sum(dim=0, keepdim=True).clamp_min(1e-12))
            else:
                m_next = m_cand
        return m_next

    def step_bonds_block(
        self, b_1r: torch.Tensor, b_2br: torch.Tensor,
        m_scbn: torch.Tensor, g_1d: torch.Tensor, geom: dict, packed: tuple,
        static_w2_e: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Block 3: Exact Proximal Backward-Euler update for Compartment-3 scalar spatial edge bonds b_e in [0, 1]!
          b_e^(k+1) = clip_{[0, 1]}((tau_B * b_e^(k) + dt * (1 + u_e / (2 * chi_B))) / (tau_B + dt))
        Analytically guarantees Delta E_b <= 0 to 1e-16 for ALL chi_B > 0 and ALL tau_B >= 0!
        """
        w_all, w_pub, J_1r, J_2br = packed[0], packed[1], packed[4], packed[5]
        dt_t = m_scbn.dtype
        _, _, rho_emp, _ = self._compute_rhos(m_scbn, w_pub)
        u_1r, u_2br_raw, w_vac_e = self._compute_edge_stresses(
            m_scbn, g_1d, w_all, J_1r, J_2br, rho_emp, geom, static_w2_e=static_w2_e,
        )
        u_2br = w_vac_e * u_2br_raw
        chi1, chi2 = self.get_chi_b(dt_t)
        tau1, tau2 = self.get_tau_b(dt_t)
        b1_new = ((tau1 * b_1r + self.dt * (1.0 + u_1r / (2.0 * chi1))) / (tau1 + self.dt)).clamp(0.0, 1.0)
        b2_new = ((tau2 * b_2br + self.dt * (1.0 + u_2br / (2.0 * chi2))) / (tau2 + self.dt)).clamp(0.0, 1.0)
        return b1_new, b2_new

    def enable_triton_kernels(self):
        self._use_fused_triton = True
        return self

    def rollout(
        self,
        board: torch.Tensor,
        K: int,
        turns: torch.Tensor,
        geom: dict,
        wb: dict | None = None,
        m_prev: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        record_traces: bool = False,
        use_board_battery: bool = True,
    ) -> dict:
        B, N = board.shape[0], geom["N"]
        dt_t = board.dtype
        g_1d = self.get_metric(geom).to(dtype=dt_t)
        g_flat = g_1d.view(1, 1, 1, N)
        m = self.init_spin_state(board)
        h_ext = self.build_h_ext(geom, m, turns, wb=wb, m_prev=m_prev, w_prev=w_prev, use_board_battery=use_board_battery)
        Psi = torch.zeros((4, self.P_spec, B, N), device=board.device, dtype=dt_t)

        static_w2_e = None
        if not self.use_live_2br:
            emp = (board.reshape(B, N).abs() < 0.5).to(dtype=dt_t)
            static_w2_e = emp[:, geom["e2_c1"]] * emp[:, geom["e2_c2"]]

        if self.edge_melt_mode != "none":
            b_1r = torch.ones((B, geom["E1"]), device=board.device, dtype=dt_t)
            b_2br = torch.ones((B, geom["E2"]), device=board.device, dtype=dt_t)
        else:
            b_1r, b_2br = None, None

        packed = self._pack_params(dt_t)

        e_trace = []
        dE_spin_list, dE_pond_list, dE_b_list = [], [], []
        sub_pond_traces = []

        if record_traces:
            _, E_cur = self.compute_H_and_energy(m, Psi, b_1r, b_2br, g_1d, g_flat, h_ext, geom, packed, static_w2_e, need_energy=True)
            e_trace.append(E_cur)

        # Strict 3-Block Operator-Split Descent per tick: (1) Spin -> (2) Pond -> (3) Bonds!
        for k in range(1, K + 1):
            T_k = self.thermal_temp(k, K)
            # Block 1: Spin
            m = self.step_spin_block(m, Psi, b_1r, b_2br, g_1d, g_flat, h_ext, geom, packed, T_k, static_w2_e=static_w2_e)
            if record_traces:
                _, E_after_s = self.compute_H_and_energy(m, Psi, b_1r, b_2br, g_1d, g_flat, h_ext, geom, packed, static_w2_e, need_energy=True)
                dE_spin_list.append(E_after_s - E_cur)
                E_cur = E_after_s

            # Block 2: Pond (4 incremental 1-sweep Jacobi substeps)
            Psi, sub_Es = self.step_pond_substeps(Psi, m, g_1d, g_flat, geom, packed, record_sub_E=record_traces)
            if record_traces:
                sub_pond_traces.append(sub_Es)
                _, E_after_p = self.compute_H_and_energy(m, Psi, b_1r, b_2br, g_1d, g_flat, h_ext, geom, packed, static_w2_e, need_energy=True)
                dE_pond_list.append(E_after_p - E_cur)
                E_cur = E_after_p

            # Block 3: Compartment-3 Scalar Edge Bonds b_e
            if b_1r is not None:
                b_1r, b_2br = self.step_bonds_block(b_1r, b_2br, m, g_1d, geom, packed, static_w2_e=static_w2_e)
                if record_traces:
                    _, E_after_b = self.compute_H_and_energy(m, Psi, b_1r, b_2br, g_1d, g_flat, h_ext, geom, packed, static_w2_e, need_energy=True)
                    dE_b_list.append(E_after_b - E_cur)
                    E_cur = E_after_b
            if record_traces:
                e_trace.append(E_cur)

        H, _ = self.compute_H_and_energy(m, Psi, b_1r, b_2br, g_1d, g_flat, h_ext, geom, packed, static_w2_e, need_energy=False)

        # Antipode-Safe Fixed-Point Contraction Penalty R_+
        H_norm = torch.sqrt((H * H).sum(dim=0, keepdim=True).clamp_min(1e-12))
        h_hat = H / H_norm
        cross_mh = cross0(m, h_hat)
        dot_mh = (m * h_hat).sum(dim=0)
        w_all = packed[0]
        w_norm = (w_all / w_all.sum().clamp_min(1e-8)).view(self.C, 1, 1)
        rho_term = (w_norm * (cross_mh * cross_mh).sum(dim=0)).sum(dim=0).mean()
        r_plus = (w_norm * ((cross_mh * cross_mh).sum(dim=0) + F.relu(-dot_mh) ** 2)).sum(dim=0).mean()

        return {
            "m": m, "H": H, "Psi": Psi, "b_1r": b_1r, "b_2br": b_2br, "w": w_all,
            "rho_term": rho_term, "r_plus": r_plus,
            "e_trace": e_trace, "sub_pond_traces": sub_pond_traces,
            "dE_spin_list": dE_spin_list, "dE_pond_list": dE_pond_list, "dE_b_list": dE_b_list,
        }


# ============================================================
# 3. Mass-Weighted Gauss's-Law Linear Readout (EXACT 14 Features per Spin Channel!)
# ============================================================

class HexV12GaussReadout(nn.Module):
    """
    Carbon Patch 3: Spin readout fields multiplied by w_a (pond fields unweighted since s_p already sums over w_a!).
    Per-channel weights stored cleanly as:
      - spin_val_w: (C, 9)   = 3 regions x [w_a m_z, w_a m_y, w_a H_z]
      - spin_pol_w: (C, 5)   = [turn*w_a H_z, turn*w_a H_y, w_a(m.H), w_a m_x, turn*w_a m_z]
      -> TOTAL = 14 weights per spin channel a (matches exact 14-VJP H_WFR Cross-Hessian!)
      - pond_val_w: (P, 6)   = 3 regions x [Re(Psi^+ + Psi^-), Im(Psi^+ + Psi^-)]
      - pond_pol_w: (P, 4)   = [turn*Re, turn*Im, I_+ + I_-, turn*(I_+ - I_-)]
    """

    def __init__(self, C: int, P_spec: int):
        super().__init__()
        self.C = int(C)
        self.P_spec = int(P_spec)
        n_v = 9 * C + 6 * P_spec
        n_p = 5 * C + 4 * P_spec
        self.spin_val_w = nn.Parameter(torch.randn(C, 9) * (0.18 / math.sqrt(n_v)))
        self.spin_pol_w = nn.Parameter(torch.randn(C, 5) * (0.18 / math.sqrt(n_p)))
        self.pond_val_w = nn.Parameter(torch.randn(P_spec, 6) * (0.18 / math.sqrt(n_v)))
        self.pond_pol_w = nn.Parameter(torch.randn(P_spec, 4) * (0.18 / math.sqrt(n_p)))

    def extract_spin_channel_features(
        self, m: torch.Tensor, H: torch.Tensor, w: torch.Tensor, turns: torch.Tensor, geom: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return:
          v_spin: (B, C, 9)  — 3 regions x [w m_z, w m_y, w H_z]
          p_spin: (B, N, C, 5) — [turn*w H_z, turn*w H_y, w(m.H), w m_x, turn*w m_z]
        """
        dt = m.dtype
        B, N = m.shape[2], geom["N"]
        wv = w.to(dtype=dt).view(self.C, 1, 1)
        tv = turns.view(1, B, 1)
        rm = geom["reg_masks"].to(dtype=dt)  # (3, N)

        # Value regional means per channel: (3, 3, C, B) -> (B, C, 9)
        vf = torch.stack([wv * m[2], wv * m[1], wv * H[2]], dim=0)  # (3, C, B, N)
        v_reg = torch.einsum("rn,fcbn->bcrf", rm, vf).reshape(B, self.C, 9)

        mdoth = (m * H).sum(dim=0)  # (C, B, N)
        pf = torch.stack([tv * wv * H[2], tv * wv * H[1], wv * mdoth, wv * m[0], tv * wv * m[2]], dim=-1)  # (C, B, N, 5)
        p_spin = pf.permute(1, 2, 0, 3).contiguous()  # (B, N, C, 5)
        return v_reg, p_spin

    def forward(
        self, m: torch.Tensor, H: torch.Tensor, Psi: torch.Tensor, w: torch.Tensor,
        turns: torch.Tensor, geom: dict, return_spin_feats: bool = False,
    ):
        dt = m.dtype
        B, N = m.shape[2], geom["N"]
        tv = turns.view(1, B, 1)
        rm = geom["reg_masks"].to(dtype=dt)  # (3, N)

        v_spin, p_spin = self.extract_spin_channel_features(m, H, w, turns, geom)
        v_dot = (v_spin * self.spin_val_w.to(dtype=dt).unsqueeze(0)).sum(dim=(1, 2))
        logits = torch.einsum("bncf,cf->bn", p_spin, self.spin_pol_w.to(dtype=dt))

        # Pond readout (unweighted — s_p already sums over w_a!)
        psi_re = Psi[0] + Psi[2]  # (P, B, N) strictly Z_2 x T ODD!
        psi_im = Psi[1] + Psi[3]  # (P, B, N) strictly Z_2 x T ODD!
        I_p = Psi[0] * Psi[0] + Psi[1] * Psi[1]
        I_m = Psi[2] * Psi[2] + Psi[3] * Psi[3]

        vp = torch.stack([psi_re, psi_im], dim=0)  # (2, P, B, N)
        v_pond = torch.einsum("rn,fpbn->bprf", rm, vp).reshape(B, self.P_spec, 6)
        v_dot = v_dot + (v_pond * self.pond_val_w.to(dtype=dt).unsqueeze(0)).sum(dim=(1, 2))

        pp = torch.stack([tv * psi_re, tv * psi_im, I_p + I_m, tv * (I_p - I_m)], dim=-1)  # (P, B, N, 4)
        logits = logits + torch.einsum("pbnf,pf->bn", pp, self.pond_pol_w.to(dtype=dt))

        v_pred = torch.tanh(v_dot)
        if return_spin_feats:
            return v_pred, logits, v_spin, p_spin
        return v_pred, logits


# ============================================================
# 4. Complete V12 Model Wrappers (Single-Stage, Reciprocal Micro<->Macro, One-Way Control, Fair CNN+WB)
# ============================================================

class HexPureV12Single(nn.Module):
    """Single-compartment pure-physics Hex model for ALL 12A arms and 12B_0..12B_3!"""

    def __init__(
        self,
        C: int = 24,
        C_priv: int = 6,
        P_spec: int = 12,
        K: int = 8,
        dt: float = 0.07,
        n_pond_substeps: int = 4,
        spin_iters: int = 2,
        disable_precess: bool = False,
        use_wall_battery: bool = True,
        use_live_2br: bool = True,
        use_living_glia: bool = False,
        edge_melt_mode: str = "none",
        use_mass_weights: bool = True,
        pcg_iters: int = 16,
        T0: float = 0.015,
    ):
        super().__init__()
        self.K = int(K)
        self.pcg_iters = int(pcg_iters)
        self.use_wall_battery = bool(use_wall_battery)
        self.stage = HexPureV12Stage(
            C=C, C_priv=C_priv, P_spec=P_spec, dt=dt, n_pond_substeps=n_pond_substeps,
            spin_iters=spin_iters, disable_precess=disable_precess,
            use_wall_battery=use_wall_battery, use_live_2br=use_live_2br,
            use_living_glia=use_living_glia, edge_melt_mode=edge_melt_mode,
            use_mass_weights=use_mass_weights, C_prev=0, thermal_mode="linear", T0=T0,
        )
        self.readout = HexV12GaussReadout(C=C, P_spec=P_spec)

    def forward(
        self, board: torch.Tensor, turn: float = 1.0, wb: dict | None = None,
        K_override: int | None = None, record_traces: bool = False, return_spin_feats: bool = False,
    ) -> dict:
        B, L, _ = board.shape
        dt_t = board.dtype
        geom = build_hex_v12_geom(L, board.device, dt_t)
        turns = torch.full((B,), float(turn), device=board.device, dtype=dt_t)
        if self.use_wall_battery and wb is None:
            wb = compute_hex_wall_battery(board, n_iters=self.pcg_iters)
        K_use = self.K if K_override is None else int(K_override)
        out = self.stage.rollout(board, K_use, turns, geom, wb=wb, record_traces=record_traces)
        ro = self.readout(out["m"], out["H"], out["Psi"], out["w"], turns, geom, return_spin_feats=return_spin_feats)
        if return_spin_feats:
            out["v"], out["logits"], out["v_spin"], out["p_spin"] = ro
        else:
            out["v"], out["logits"] = ro
        return out


class HexReciprocalMicroMacroV12(nn.Module):
    """
    12B_4: Newton's 3rd Law Reciprocal Two-Scale (Micro <-> Macro) Joint Hamiltonian vs One-Way Detached Control!
      - E_12 = -sum_x g_micro(x) * sum_{a2, a1} C_{21}[a2, a1] * (w2_a2 m2_a2) . (w1_a1 m1_a1)
        (For exact single joint free energy, we share ONE metric g(x) between Micro & Macro so
         H_1_from_2 = +C_21^T (w2 m2) and H_2_from_1 = +C_21 (w1 m1) are exact variational derivatives of E_12!)
      - Macro sees ONLY Micro (use_board_battery=False, use_wall_battery=False — ZERO direct peek at raw t=0 board!).
      - In reciprocal=True: Micro & Macro evolve TOGETHER for K=8 ticks with exact alternating block descent:
          Micro Spin -> Macro Spin -> Micro+Macro Pond -> Micro+Macro Bonds (strictly Delta E_joint < 0!).
      - In reciprocal=False (Parameter-Matched One-Way Control): Micro runs K=8 alone, then detached m_1 feeds Macro!
    """

    def __init__(
        self,
        C1: int = 32, C1_priv: int = 8, P1: int = 8,
        C2: int = 40, C2_priv: int = 8, P2: int = 10,
        K: int = 8,
        dt: float = 0.07,
        n_pond_substeps: int = 4,
        spin_iters: int = 2,
        reciprocal: bool = True,
        detach_oneway: bool = False,
        pcg_iters: int = 16,
        T0: float = 0.015,
    ):
        super().__init__()
        self.K = int(K)
        self.reciprocal = bool(reciprocal)
        self.detach_oneway = bool(detach_oneway)
        self.pcg_iters = int(pcg_iters)
        self.micro = HexPureV12Stage(
            C=C1, C_priv=C1_priv, P_spec=P1, dt=dt, n_pond_substeps=n_pond_substeps,
            spin_iters=spin_iters, use_wall_battery=True, use_live_2br=True,
            use_living_glia=False, edge_melt_mode="none", use_mass_weights=False, C_prev=0, T0=T0,
        )
        self.macro = HexPureV12Stage(
            C=C2, C_priv=C2_priv, P_spec=P2, dt=dt, n_pond_substeps=n_pond_substeps,
            spin_iters=spin_iters, use_wall_battery=False, use_live_2br=True,
            use_living_glia=False, edge_melt_mode="none", use_mass_weights=False, C_prev=0, T0=T0,
        )
        # Shared inter-scale SO(3) coupling matrix C_21: shape (C2, C1) — exact same param count in both arms!
        self.C_21 = nn.Parameter(torch.randn(C2, C1) * (0.28 / math.sqrt(C1)))
        self.readout = HexV12GaussReadout(C=C2, P_spec=P2)

    def _joint_energy(
        self, m1, Psi1, m2, Psi2, g_1d, g_flat, h1, h2, geom, p1, p2,
    ) -> torch.Tensor:
        B, N = m1.shape[2], geom["N"]
        C21 = self.C_21.to(dtype=m1.dtype)
        _, E1 = self.micro.compute_H_and_energy(m1, Psi1, None, None, g_1d, g_flat, h1, geom, p1, need_energy=True)
        _, E2 = self.macro.compute_H_and_energy(m2, Psi2, None, None, g_1d, g_flat, h2, geom, p2, need_energy=True)
        w1m1 = m1 * p1[0].view(1, self.micro.C, 1, 1)
        w2m2 = m2 * p2[0].view(1, self.macro.C, 1, 1)
        C_m1 = torch.matmul(C21, w1m1.reshape(3, self.micro.C, B * N)).view(3, self.macro.C, B, N)
        E_12 = -(g_flat * w2m2 * C_m1).sum(dim=(0, 1, 3))
        return E1 + E2 + E_12

    def forward(
        self, board: torch.Tensor, turn: float = 1.0, wb: dict | None = None,
        K_override: int | None = None, record_traces: bool = False,
    ) -> dict:
        B, L, _ = board.shape
        N = L * L
        dt_t = board.dtype
        geom = build_hex_v12_geom(L, board.device, dt_t)
        turns = torch.full((B,), float(turn), device=board.device, dtype=dt_t)
        if wb is None:
            wb = compute_hex_wall_battery(board, n_iters=self.pcg_iters)
        K_use = self.K if K_override is None else int(K_override)

        # Shared cavity metric g(x) from micro so E_12 has exact variational symmetry!
        g_1d = self.micro.get_metric(geom).to(dtype=dt_t)
        g_flat = g_1d.view(1, 1, 1, N)
        p1 = self.micro._pack_params(dt_t)
        p2 = self.macro._pack_params(dt_t)
        C21 = self.C_21.to(dtype=dt_t)

        m1 = self.micro.init_spin_state(board)
        h1 = self.micro.build_h_ext(geom, m1, turns, wb=wb, use_board_battery=True)
        Psi1 = torch.zeros((4, self.micro.P_spec, B, N), device=board.device, dtype=dt_t)

        # Macro starts at neutral equator (1, 0, 0) with ZERO direct peek at raw t=0 board!
        m2 = torch.zeros((3, self.macro.C, B, N), device=board.device, dtype=dt_t)
        m2[0] = 1.0
        h2 = self.macro.build_h_ext(geom, m2, turns, wb=None, use_board_battery=False)
        Psi2 = torch.zeros((4, self.macro.P_spec, B, N), device=board.device, dtype=dt_t)

        e_trace = []
        if not self.reciprocal:
            # One-Way Detached Control: evolve Micro for K ticks alone, then feed detached m1 into Macro for K ticks!
            for k in range(1, K_use + 1):
                Tk = self.micro.thermal_temp(k, K_use)
                m1 = self.micro.step_spin_block(m1, Psi1, None, None, g_1d, g_flat, h1, geom, p1, Tk)
                Psi1, _ = self.micro.step_pond_substeps(Psi1, m1, g_1d, g_flat, geom, p1)
            w1m1 = m1 * p1[0].view(1, self.micro.C, 1, 1)
            if self.detach_oneway:
                w1m1 = w1m1.detach()
            h2_ext = h2 + torch.matmul(C21, w1m1.reshape(3, self.micro.C, B * N)).view(3, self.macro.C, B, N)
            if record_traces:
                _, E_cur = self.macro.compute_H_and_energy(m2, Psi2, None, None, g_1d, g_flat, h2_ext, geom, p2, need_energy=True)
                e_trace.append(E_cur)
            for k in range(1, K_use + 1):
                Tk = self.macro.thermal_temp(k, K_use)
                m2 = self.macro.step_spin_block(m2, Psi2, None, None, g_1d, g_flat, h2_ext, geom, p2, Tk)
                Psi2, _ = self.macro.step_pond_substeps(Psi2, m2, g_1d, g_flat, geom, p2)
                if record_traces:
                    _, E_cur = self.macro.compute_H_and_energy(m2, Psi2, None, None, g_1d, g_flat, h2_ext, geom, p2, need_energy=True)
                    e_trace.append(E_cur)
            H2, _ = self.macro.compute_H_and_energy(m2, Psi2, None, None, g_1d, g_flat, h2_ext, geom, p2, need_energy=False)
            H1, _ = self.micro.compute_H_and_energy(m1, Psi1, None, None, g_1d, g_flat, h1, geom, p1, need_energy=False)
        else:
            # Reciprocal Newton's 3rd Law Joint Evolution (exact alternating block descent on E_1 + E_2 + E_12!)
            if record_traces:
                e_trace.append(self._joint_energy(m1, Psi1, m2, Psi2, g_1d, g_flat, h1, h2, geom, p1, p2))
            for k in range(1, K_use + 1):
                Tk = self.micro.thermal_temp(k, K_use)
                # Block 1a: Micro spins feel reciprocal torque +C_21^T (w2 m2) from Macro!
                w2m2 = m2 * p2[0].view(1, self.macro.C, 1, 1)
                h1_from_2 = torch.matmul(C21.T, w2m2.reshape(3, self.macro.C, B * N)).view(3, self.micro.C, B, N)
                m1 = self.micro.step_spin_block(m1, Psi1, None, None, g_1d, g_flat, h1, geom, p1, Tk, extra_H=h1_from_2)
                # Block 1b: Macro spins feel forward torque +C_21 (w1 m1) from updated Micro!
                w1m1 = m1 * p1[0].view(1, self.micro.C, 1, 1)
                h2_from_1 = torch.matmul(C21, w1m1.reshape(3, self.micro.C, B * N)).view(3, self.macro.C, B, N)
                m2 = self.macro.step_spin_block(m2, Psi2, None, None, g_1d, g_flat, h2, geom, p2, Tk, extra_H=h2_from_1)
                # Block 2: Both Cavity-Magnon ponds descend independently on frozen (m1, m2)!
                Psi1, _ = self.micro.step_pond_substeps(Psi1, m1, g_1d, g_flat, geom, p1)
                Psi2, _ = self.macro.step_pond_substeps(Psi2, m2, g_1d, g_flat, geom, p2)
                if record_traces:
                    e_trace.append(self._joint_energy(m1, Psi1, m2, Psi2, g_1d, g_flat, h1, h2, geom, p1, p2))
            w1m1 = m1 * p1[0].view(1, self.micro.C, 1, 1)
            w2m2 = m2 * p2[0].view(1, self.macro.C, 1, 1)
            h1_from_2 = torch.matmul(C21.T, w2m2.reshape(3, self.macro.C, B * N)).view(3, self.micro.C, B, N)
            h2_from_1 = torch.matmul(C21, w1m1.reshape(3, self.micro.C, B * N)).view(3, self.macro.C, B, N)
            H1, _ = self.micro.compute_H_and_energy(m1, Psi1, None, None, g_1d, g_flat, h1, geom, p1, extra_H=h1_from_2)
            H2, _ = self.macro.compute_H_and_energy(m2, Psi2, None, None, g_1d, g_flat, h2, geom, p2, extra_H=h2_from_1)

        v, logits = self.readout(m2, H2, Psi2, p2[0], turns, geom)
        # Fixed-point contraction penalty averaged across both scales
        def _rp(ms, Hs):
            hn = torch.sqrt((Hs * Hs).sum(dim=0, keepdim=True).clamp_min(1e-12))
            hh = Hs / hn
            cm = cross0(ms, hh)
            dm = (ms * hh).sum(dim=0)
            return ((cm * cm).sum(dim=0) + F.relu(-dm) ** 2).mean()

        r_plus = 0.5 * (_rp(m1, H1) + _rp(m2, H2))
        return {
            "v": v, "logits": logits, "r_plus": r_plus, "rho_term": r_plus,
            "m1": m1, "H1": H1, "Psi1": Psi1, "m2": m2, "H2": H2, "Psi2": Psi2,
            "e_trace": e_trace,
        }


class HexEquivariantCNNWithWB(nn.Module):
    """
    V12_HexCNN_32k_WithWB_Muon (~31.5K params, Brutally Fair Referee Control!):
      Exact C_2 & Z_2 x Transpose equivariant Hex CNN receiving the EXACT SAME 0-param Wall-Battery inputs
      (u_even_1hop, u_even_2br, u_odd_1hop, u_odd_2br, dlogG) in strict parity-matched streams!
    """

    def __init__(self, d_half: int = 32, n_layers: int = 5, dropout: float = 0.05, pcg_iters: int = 16):
        super().__init__()
        self.d_half = d_half
        self.n_layers = n_layers
        self.pcg_iters = pcg_iters
        self.drop = nn.Dropout(dropout)

        # Even inputs (4): [emp, occ, u_even_1h, u_even_2b]
        # Odd inputs  (4): [board, wall_bias, u_odd_1h, u_odd_2b]
        self.in_e = nn.Linear(4, d_half, bias=True)
        self.in_o = nn.Linear(4, d_half, bias=False)

        self.W_self_e = nn.ModuleList([nn.Linear(d_half, d_half, bias=True) for _ in range(n_layers)])
        self.W_self_o = nn.ModuleList([nn.Linear(d_half, d_half, bias=False) for _ in range(n_layers)])
        self.W_1r_e = nn.ModuleList([nn.Linear(d_half, d_half, bias=False) for _ in range(n_layers)])
        self.W_1r_o = nn.ModuleList([nn.Linear(d_half, d_half, bias=False) for _ in range(n_layers)])
        self.W_2b_e = nn.ModuleList([nn.Linear(d_half, d_half, bias=False) for _ in range(n_layers)])
        self.W_2b_o = nn.ModuleList([nn.Linear(d_half, d_half, bias=False) for _ in range(n_layers)])

        # Strictly Z_2-odd value head (3 cavity regions + 2 dlogG scalars!) & Z_2-even policy head!
        self.val_head = nn.Linear(3 * d_half + 2, 1, bias=False)
        self.pol_head = nn.Linear(2 * d_half, 1, bias=False)

    def forward(self, board: torch.Tensor, turn: float = 1.0, wb: dict | None = None) -> dict:
        B, L, _ = board.shape
        N = L * L
        dt_t = board.dtype
        geom = build_hex_v12_geom(L, board.device, dt_t)
        if wb is None:
            wb = compute_hex_wall_battery(board, n_iters=self.pcg_iters)

        b_flat = board.reshape(B, N)
        emp = (b_flat.abs() < 0.5).to(dtype=dt_t)
        ue = wb["u_even"].to(dtype=dt_t)  # (B, 2, N)
        uo = wb["u_odd"].to(dtype=dt_t)   # (B, 2, N)
        dg = wb["dlogG"].to(dtype=dt_t)   # (B, 2)

        xe = torch.stack([emp, 1.0 - emp, ue[:, 0], ue[:, 1]], dim=-1)
        xo = torch.stack([b_flat, geom["wall_bias"].view(1, N).expand(B, N), uo[:, 0], uo[:, 1]], dim=-1)

        he = F.silu(self.in_e(xe))
        ho = torch.tanh(self.in_o(xo))

        # Static board 2-bridge adjacency
        w2_e = (emp[:, geom["e2_c1"]] * emp[:, geom["e2_c2"]]) * (1.0 / 6.0)
        W2_flat = torch.zeros((B, N * N), device=board.device, dtype=dt_t)
        W2_flat.scatter_add_(1, geom["e2_dir_flat"].unsqueeze(0).expand(B, -1), torch.cat([w2_e, w2_e], dim=1))
        w_2br = W2_flat.view(B, N, N)
        A_1r = geom["A_1r"]

        for li in range(self.n_layers):
            s1e = torch.matmul(A_1r, he)
            s1o = torch.matmul(A_1r, ho)
            s2e = torch.bmm(w_2br, he)
            s2o = torch.bmm(w_2br, ho)
            de = self.W_self_e[li](he) + self.W_1r_e[li](s1e) + self.W_2b_e[li](s2e)
            do = self.W_self_o[li](ho) + self.W_1r_o[li](s1o) + self.W_2b_o[li](s2o)
            he = he + self.drop(F.silu(de) + 0.25 * (ho * torch.tanh(do)))
            ho = ho + self.drop(torch.tanh(do) * torch.sigmoid(de))

        v_reg = torch.einsum("rn,bnd->brd", geom["reg_masks"].to(dtype=dt_t), ho).reshape(B, 3 * self.d_half)
        v_pred = torch.tanh(self.val_head(torch.cat([v_reg, dg], dim=-1)).squeeze(-1))
        logits = self.pol_head(torch.cat([he, float(turn) * ho], dim=-1)).squeeze(-1)
        zero = torch.zeros((), device=board.device, dtype=dt_t)
        return {"v": v_pred, "logits": logits, "rho_term": zero, "r_plus": zero}


# ============================================================
# 5. Analytical FLOP Counter for Equal-FLOP Referee Control (12A!)
# ============================================================

def analytic_step_flops_single_stage(C: int, C_priv: int, P: int, K: int, spin_iters: int = 2, N: int = 81) -> float:
    """
    Exact forward+backward GEMM FLOPs per sample for HexPureV12Single at width C, P, ticks K.
    Used to set V12A_Fixed_EqualFLOP's exact step budget analytically (immune to multi-worker contention!).
    """
    C_pub = C - C_priv
    # Per compute_H call: J_self (3*C^2), D_self (2*C^2), J_1r (3*C^2), J_2br (3*C^2) + J_2br_vac (3*C^2) + C_sp^T (4*P*C_pub)
    h_macs = (14.0 * C * C + 4.0 * P * C_pub) * N
    # Per pond tick: C_sp (4*P*C_pub)*N + 4 substeps * 4*P*N^2
    p_macs = (4.0 * P * C_pub * N) + (4.0 * 4.0 * P * N * N)
    # K ticks * (spin_iters * h_macs + p_macs) + final h_macs
    fwd_flops = 2.0 * (K * (spin_iters * h_macs + p_macs) + h_macs)
    return 3.0 * fwd_flops  # fwd + bwd
