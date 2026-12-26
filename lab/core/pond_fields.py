"""
Pluggable Compartment-2 Paper Field Solvers & Unified Board Engine (`PurePhysicsBoardV85`).

Implements ALL four Protocol v8.5 Compartment-2 field theories inside ONE clean modular engine:
  1. `pond_mode="spin_cond"` (`V85_0_CleanFix` / `V85_0_NoPrecess`):
       - Bug 1 Fix: Stone-only alignment rho_stone,ij = mean_a(m_{y,i} m_{y,j} + m_{z,i} m_{z,j}) (Empty-Empty == 0!).
       - Diagonal Z_2-even Empty-Space Meissner Screening: E_emp = 0.5 sum mu_emp * rho_emp(x) * g(x) * ||A||^2
         with exact variational reaction torque -dE_emp/dm!
       - Optional local quartic soliton (+1/4 lam4 |A|^4).
  2. `pond_mode="meissner_pair"` (`V85_1_MeissnerPair` — Paper §10.3.3 & §11.2.2 Eq. 185):
       - ZERO edge conductance sigma(rho_ij); 100% STATIC graph Laplacian L_0!
       - Z_2-conjugate condensate pair (A^+, A^-) sharing ONE parameter set with smooth S^2 partition of unity
         rho_+, rho_-, rho_emp (rho_+ + rho_- + rho_emp === 1) and exact Meissner + conjugate source reaction forces!
       - Exact 1-solve SPD Cholesky update (pond_iters = 1 exact conditional minimum, dE_field <= 0 to 1e-16!).
  3. `pond_mode="wk_nonlocal"` (`V85_2_WK_Nonlocal` — Paper p. 34 Eq. 60):
       - Replaces local lam4 |A|^4 with nonlocal Woinowsky-Krieger stiffening:
         E_WK = (lam_nl / (4 N)) * Q_p^2,  Q_p = <A_p, L_p(m) A_p>.
       - Exact Law-3 variational stiffness q_p = 1 + (lam_nl / N) Q_p multiplying BOTH pond Laplacian AND spin Maxwell stress!
  4. `pond_mode="complex_wave"` (`V85_3_ComplexWave` — Paper pp. 54-56 Eq. 155):
       - 1st-order complex demodulated Schrodinger wave envelope Psi_p = A_re + i A_im:
         (tau_d + i tau_w) d_t Psi_p = -M_p(m) Psi_p + s_p[m],  tau_d > 0, tau_w in R.
       - Joint real energy E_pond = 0.5 Re<Psi, M Psi> - Re<s, Psi>, solved via 1-step exact Backward Euler
         (supports both `complex_solve` and `real_schur_chol`!) with unconditional discrete dE_pond <= 0!
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.core.spinors_s2 import (
    S2SpinorCompartment,
    cayley_rot0,
    compute_bb_zero_atomic_v85,
    compute_detached_fdt_noise,
    cross0,
    inv_softplus,
)


# ============================================================
# 1. Generic Graph Geometry Builder (Othello 4+4 / Hex 6-nbr)
# ============================================================

def build_graph_geom_v85(domain: str, L: int, device: torch.device, dtype: torch.dtype) -> dict:
    N = L * L
    g_int = torch.zeros((L, L), device=device, dtype=dtype)
    g_edge = torch.zeros((L, L), device=device, dtype=dtype)
    g_cor = torch.zeros((L, L), device=device, dtype=dtype)
    is_bnd = torch.zeros((N,), device=device, dtype=dtype)

    if domain == "othello":
        for r in range(L):
            for c in range(L):
                idx = r * L + c
                on_r = (r == 0 or r == L - 1)
                on_c = (c == 0 or c == L - 1)
                if on_r and on_c:
                    g_cor[r, c] = 1.0
                    is_bnd[idx] = 1.0
                elif on_r or on_c:
                    g_edge[r, c] = 1.0
                    is_bnd[idx] = 1.0
                else:
                    g_int[r, c] = 1.0
        group_defs = [
            ("orth", [(-1, 0), (1, 0), (0, -1), (0, 1)], 4),
            ("diag", [(-1, -1), (-1, 1), (1, -1), (1, 1)], 4),
        ]
        wall_bias = torch.zeros((N,), device=device, dtype=dtype)
    elif domain == "hex":
        wall_bias = torch.zeros((N,), device=device, dtype=dtype)
        for r in range(L):
            for c in range(L):
                idx = r * L + c
                on_r = (r == 0 or r == L - 1)
                on_c = (c == 0 or c == L - 1)
                if on_r and on_c:
                    g_cor[r, c] = 1.0
                    is_bnd[idx] = 1.0
                elif on_r or on_c:
                    g_edge[r, c] = 1.0
                    is_bnd[idx] = 1.0
                else:
                    g_int[r, c] = 1.0
                wb = 0.0
                if on_r:
                    wb += 1.0
                if on_c:
                    wb -= 1.0
                wall_bias[idx] = wb
        group_defs = [
            ("hex", [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)], 6),
        ]
    else:
        raise ValueError(f"Unknown domain: {domain}")

    edge_groups = []
    # Also precompute static adjacency matrices for MeissnerPair (100% static graph Laplacian L_0!)
    A_static_sum = torch.zeros((N, N), device=device, dtype=dtype)
    deg_static_sum = torch.zeros((N,), device=device, dtype=dtype)

    for gname, dirs, deg_max in group_defs:
        nbr_idx = torch.zeros((N, deg_max), device=device, dtype=torch.long)
        nbr_mask = torch.zeros((N, deg_max), device=device, dtype=dtype)
        src_l, dst_l = [], []
        A_g = torch.zeros((N, N), device=device, dtype=dtype)
        for r in range(L):
            for c in range(L):
                i = r * L + c
                for di, (dr, dc) in enumerate(dirs):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < L and 0 <= nc < L:
                        j = nr * L + nc
                        nbr_idx[i, di] = j
                        nbr_mask[i, di] = 1.0
                        src_l.append(i)
                        dst_l.append(j)
                        A_g[i, j] = 1.0
                    else:
                        nbr_idx[i, di] = i
        scale = 1.0 / float(len(group_defs) * deg_max)
        A_static_sum = A_static_sum + scale * A_g
        deg_static_sum = deg_static_sum + scale * A_g.sum(dim=-1)
        edge_groups.append({
            "name": gname,
            "nbr_idx": nbr_idx,
            "nbr_mask": nbr_mask,
            "src_idx": torch.tensor(src_l, device=device, dtype=torch.long),
            "dst_idx": torch.tensor(dst_l, device=device, dtype=torch.long),
            "scale": scale,
            "A_mat": A_g,
        })

    # Static normalized Smooth & Staggered Laplacians: L_plus = D - A >= 0, L_minus = D + A >= 0
    L_static_plus = torch.diag(deg_static_sum) - A_static_sum
    L_static_minus = torch.diag(deg_static_sum) + A_static_sum

    reg_int = g_int.reshape(N)
    reg_edge = g_edge.reshape(N)
    reg_cor = g_cor.reshape(N)
    reg_masks = torch.stack([
        reg_int / reg_int.sum().clamp_min(1.0),
        reg_edge / reg_edge.sum().clamp_min(1.0),
        reg_cor / reg_cor.sum().clamp_min(1.0),
    ], dim=0)  # (3, N)

    return {
        "L": L, "N": N,
        "g_int": g_int, "g_edge": g_edge, "g_cor": g_cor,
        "is_bnd": is_bnd, "wall_bias": wall_bias,
        "edge_groups": edge_groups,
        "L_static_plus": L_static_plus,
        "L_static_minus": L_static_minus,
        "reg_masks": reg_masks,
        "eye_N": torch.eye(N, device=device, dtype=dtype),
    }


# ============================================================
# 2. Unified Protocol v8.5 Pure-Physics Board Model
# ============================================================

class PurePhysicsBoardV85(nn.Module):
    """
    Unified, Constitutional Pure-Physics Graph Engine (Protocol v8.5) for Othello & Hex.

    Supported `pond_mode`:
      - "spin_cond"     : V85_0_CleanFix / V85_0_NoPrecess (rho_stone + Empty Meissner + local lam4|A|^4)
      - "meissner_pair" : V85_1_MeissnerPair (100% static L_0 + Z_2-conjugate pair (A+, A-) + Meissner)
      - "wk_nonlocal"   : V85_2_WK_Nonlocal (rho_stone + Empty Meissner + Paper Eq. 60 nonlocal WK stiffening)
      - "complex_wave"  : V85_3_ComplexWave (rho_stone + Empty Meissner + Paper Eq. 155 complex demodulated Psi)
    """

    def __init__(
        self,
        domain: str = "othello",
        pond_mode: str = "spin_cond",
        C: int = 16,
        C_priv: int = 4,
        P_spec: int = 8,
        dt: float = 0.12,
        spin_iters: int = 4,
        pond_iters: int | None = None,
        disable_precess: bool = False,
        use_battery: bool = True,
        use_bb: bool = True,
        thermal_mode: str = "none",
        T0: float = 0.0,
        complex_solver: str = "real_schur_chol",
    ):
        super().__init__()
        assert pond_mode in ("spin_cond", "meissner_pair", "wk_nonlocal", "complex_wave")
        assert P_spec % 2 == 0 and 0 <= C_priv < C
        self.domain = domain
        self.pond_mode = pond_mode
        self.C = C
        self.C_priv = C_priv
        self.C_pub = C - C_priv
        self.P_spec = P_spec
        self.P_half = P_spec // 2
        self.dt = float(dt)
        self.spin_iters = int(spin_iters)
        # Exact runtime pond_iters (NEVER overridden in gates!)
        if pond_iters is None:
            if pond_mode in ("meissner_pair", "complex_wave"):
                self.pond_iters = 1
            elif pond_mode == "wk_nonlocal":
                self.pond_iters = 3
            else:
                self.pond_iters = 2
        else:
            self.pond_iters = int(pond_iters)
        self.complex_solver = complex_solver
        self.lam_ref = 0.25

        # Compartment 1: Reusable S^2 Spinor Core
        self.spin = S2SpinorCompartment(
            domain=domain, C=C, disable_precess=disable_precess,
            use_battery=use_battery, use_bb=use_bb, break_collinearity=True,
            thermal_mode=thermal_mode, T0=T0,
        )
        self.n_edge_groups = self.spin.n_edge_groups

        # Mode sign structure: first half smooth (eps=-1: ||A_i - A_j||^2), second half staggered (eps=+1: ||A_i + A_j||^2)
        eps_modes = torch.cat([-torch.ones(self.P_half), torch.ones(self.P_half)], dim=0)
        self.register_buffer("eps_modes", eps_modes)
        if domain == "othello":
            pin_mask = torch.tensor([1.0 if (i % 2 == 0) else 0.0 for i in range(P_spec)])
        else:
            pin_mask = torch.zeros(P_spec)
        self.register_buffer("pin_mask", pin_mask)

        # Dipole + Quadrupole spin source parameters (+ conjugate e_a for MeissnerPair!)
        self.src_c = nn.Parameter(torch.ones(C))
        self.src_d = nn.Parameter(torch.zeros(C))
        if pond_mode == "meissner_pair":
            self.src_e = nn.Parameter(torch.randn(self.C_pub) * 0.25)
        else:
            self.src_e = None

        # Shared Compartment-2 Pond parameters
        init_k = torch.linspace(-1.0, 0.8, self.P_half).repeat(2)
        self.raw_kappa = nn.Parameter(init_k)
        self.raw_w_spec = nn.Parameter(torch.full((P_spec,), inv_softplus(0.35)))
        init_tau = torch.linspace(0.08, 0.70, P_spec)
        self.raw_tau = nn.Parameter(torch.tensor([inv_softplus(float(t) - 1e-3) for t in init_tau]))
        self.C_spec = nn.Parameter(torch.randn(P_spec, self.C_pub) * (0.35 / math.sqrt(self.C_pub)))

        # Empty-Space Meissner Screening (in ALL v8.5 modes — Bug 1 Fix!)
        self.raw_mu_emp = nn.Parameter(torch.full((P_spec,), inv_softplus(0.35)))

        # Mode-specific physical constants
        if pond_mode == "meissner_pair":
            self.raw_mu_opp = nn.Parameter(torch.full((P_spec,), inv_softplus(1.50)))
            self.raw_sigma_base = None
            self.cond_poly = None
            self.raw_lam4 = None
            self.raw_lam_nl = None
            self.tau_w = None
        else:
            self.raw_mu_opp = None
            self.raw_sigma_base = nn.Parameter(torch.full((P_spec,), inv_softplus(0.03)))
            a_init = torch.zeros((self.n_edge_groups, P_spec, 3))
            a_init[:, :, 0] = 0.85
            a_init[:, :, 1] = 0.35
            a_init[:, :, 2] = 0.0
            self.cond_poly = nn.Parameter(a_init)  # (G, P, 3)

            self.raw_lam4 = nn.Parameter(torch.full((P_spec,), inv_softplus(0.12))) if pond_mode == "spin_cond" else None
            self.raw_lam_nl = nn.Parameter(torch.full((P_spec,), inv_softplus(0.08))) if pond_mode == "wk_nonlocal" else None
            self.tau_w = nn.Parameter(torch.linspace(-0.45, 0.45, P_spec)) if pond_mode == "complex_wave" else None

        # Gauss's-Law 3-Region Cavity Observable Readout (ZERO hidden layers, ZERO biases!)
        n_pond_feats = 2 * P_spec if pond_mode == "complex_wave" else P_spec
        n_val = 9 * C + 3 * n_pond_feats
        n_pol = 5 * C + n_pond_feats
        self.val_weight = nn.Parameter(torch.randn(n_val) * (0.20 / math.sqrt(n_val)))
        self.pol_weight = nn.Parameter(torch.randn(n_pol) * (0.20 / math.sqrt(n_pol)))

        self._geom_cache = {}
        self._compiled_spin_fn = None

    def enable_compile(self, mode: str = "default"):
        if torch.cuda.is_available():
            torch.set_float32_matmul_precision("high")
        torch._dynamo.config.cache_size_limit = 64
        try:
            import torch._inductor.config as _ind_cfg
            _ind_cfg.compile_threads = 4
        except Exception:
            pass
        self._compiled_spin_fn = torch.compile(self._spin_substep_core, mode=mode, dynamic=False, fullgraph=False)
        return self

    def _get_geom(self, L: int, device: torch.device, dtype: torch.dtype) -> dict:
        key = (L, str(device), str(dtype))
        if key not in self._geom_cache:
            self._geom_cache[key] = build_graph_geom_v85(self.domain, L, device, dtype)
        return self._geom_cache[key]

    def get_kappas(self) -> torch.Tensor:
        return F.softplus(self.raw_kappa) + 0.08

    def get_w_spec(self) -> torch.Tensor:
        return F.softplus(self.raw_w_spec) + 1e-3

    def get_taus(self) -> torch.Tensor:
        return F.softplus(self.raw_tau) + 5e-3

    def get_mu_emp(self) -> torch.Tensor:
        return F.softplus(self.raw_mu_emp)

    def get_mu_opp(self) -> torch.Tensor | None:
        return F.softplus(self.raw_mu_opp) if self.raw_mu_opp is not None else None

    def get_lam4(self) -> torch.Tensor | None:
        return F.softplus(self.raw_lam4) if self.raw_lam4 is not None else None

    def get_lam_nl(self) -> torch.Tensor | None:
        return F.softplus(self.raw_lam_nl) if self.raw_lam_nl is not None else None

    # ---- Stone-Only Conductance sigma_p(rho_stone) & derivative ----

    def _stone_rho_and_sigma(
        self, m_pub: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, gi: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        v8.5 Bug 1 Fix: Stone-only alignment rho_stone,ij = mean_{a<C_pub}(m_{y,i} m_{y,j} + m_{z,i} m_{z,j}).
        Returns (sigma: (P,B,N,D), dsigma_drho: (P,B,N,D), m_pub_nb: (3,C_pub,B,N,D), rho_stone: (B,N,D)).
        """
        m_nb = m_pub[:, :, :, nbr_idx]  # (3, C_pub, B, N, D)
        # ONLY y and z components -> Empty-Empty (1,0,0).(1,0,0) = 0.0!!
        rho = ((m_pub[1].unsqueeze(-1) * m_nb[1]) + (m_pub[2].unsqueeze(-1) * m_nb[2])).mean(dim=0)  # (B, N, D)
        rho_m = rho * nbr_mask.unsqueeze(0)

        dtype = m_pub.dtype
        sbase = (F.softplus(self.raw_sigma_base) + 1e-4).to(dtype=dtype).view(self.P_spec, 1, 1, 1)
        a0 = self.cond_poly[gi, :, 0].to(dtype=dtype).view(self.P_spec, 1, 1, 1)
        a1 = self.cond_poly[gi, :, 1].to(dtype=dtype).view(self.P_spec, 1, 1, 1)
        a2 = self.cond_poly[gi, :, 2].to(dtype=dtype).view(self.P_spec, 1, 1, 1)
        r_v = rho_m.unsqueeze(0)  # (1, B, N, D)
        poly = a0 + a1 * r_v + a2 * (r_v * r_v)
        sigma = (sbase + poly * poly) * nbr_mask.view(1, 1, nbr_idx.shape[0], nbr_idx.shape[1])
        dsigma = (2.0 * poly * (a1 + 2.0 * a2 * r_v)) * nbr_mask.view(1, 1, nbr_idx.shape[0], nbr_idx.shape[1])
        return sigma, dsigma, m_nb, rho_m

    def _assemble_weighted_laplacian(
        self, m_scbn: torch.Tensor, geom: dict
    ) -> torch.Tensor:
        """Assemble strictly symmetric PSD weighted graph Laplacian L_p(m) of shape (P, B, N, N)."""
        B = m_scbn.shape[2]
        N = geom["N"]
        device, dtype = m_scbn.device, m_scbn.dtype
        m_pub = m_scbn[:, :self.C_pub]
        eps_v = self.eps_modes.to(dtype=dtype).view(self.P_spec, 1, 1, 1)

        L_mat = torch.zeros((self.P_spec, B, N, N), device=device, dtype=dtype)
        diag_acc = torch.zeros((self.P_spec, B, N), device=device, dtype=dtype)
        for gi, eg in enumerate(geom["edge_groups"]):
            nbr_idx, nbr_mask, scale = eg["nbr_idx"], eg["nbr_mask"], float(eg["scale"])
            sigma, _, _, _ = self._stone_rho_and_sigma(m_pub, nbr_idx, nbr_mask, gi)
            w_e = sigma * scale  # (P, B, N, D)
            diag_acc = diag_acc + w_e.sum(dim=-1)
            # Scatter off-diagonal: eps=-1 -> -w_e (smooth), eps=+1 -> +w_e (staggered)
            idx_exp = nbr_idx.view(1, 1, N, -1).expand(self.P_spec, B, N, nbr_idx.shape[1])
            L_mat.scatter_add_(-1, idx_exp, eps_v * w_e)
        diag_idx = torch.arange(N, device=device)
        L_mat[:, :, diag_idx, diag_idx] = L_mat[:, :, diag_idx, diag_idx] + diag_acc
        return L_mat

    def _compute_s_spec(self, m_scbn: torch.Tensor, g_flat: torch.Tensor) -> torch.Tensor:
        """
        Dipole+Quadrupole public spin source:
          - For non-pair modes: (3, P, B, N)
          - For meissner_pair:  (2, 3, P, B, N) = [s^+, s^-]
        """
        B, N = m_scbn.shape[2], m_scbn.shape[3]
        BN = B * N
        m_pub = m_scbn[:, :self.C_pub]  # (3, C_pub, B, N)
        sc = self.src_c[:self.C_pub].to(dtype=m_scbn.dtype).view(1, self.C_pub, 1, 1)
        sd = self.src_d[:self.C_pub].to(dtype=m_scbn.dtype).view(1, self.C_pub, 1, 1)
        C_sp = self.C_spec.to(dtype=m_scbn.dtype)

        base_phi = sc + sd * m_pub[0:1]  # (1, C_pub, B, N)
        if self.pond_mode != "meissner_pair":
            src = (base_phi * m_pub * g_flat).reshape(3, self.C_pub, BN)
            return torch.matmul(C_sp, src).view(3, self.P_spec, B, N)

        se = self.src_e.to(dtype=m_scbn.dtype).view(1, self.C_pub, 1, 1)
        phi_p = base_phi + se * m_pub[2:3]
        phi_m = base_phi - se * m_pub[2:3]
        s_p = torch.matmul(C_sp, (phi_p * m_pub * g_flat).reshape(3, self.C_pub, BN)).view(3, self.P_spec, B, N)
        s_m = torch.matmul(C_sp, (phi_m * m_pub * g_flat).reshape(3, self.C_pub, BN)).view(3, self.P_spec, B, N)
        return torch.stack([s_p, s_m], dim=0)

    def _compute_wk_Q(self, A_spatial: torch.Tensor, L_mat: torch.Tensor) -> torch.Tensor:
        """Compute exact Dirichlet energy quadratic form Q_p = <A_p, L_p A_p> of shape (P, B)."""
        # A_spatial: (3, P, B, N) -> (P, B, N, 3)
        A_pbn3 = A_spatial.permute(1, 2, 3, 0)
        LA = torch.matmul(L_mat, A_pbn3)
        return (A_pbn3 * LA).sum(dim=(-1, -2))  # (P, B)

    # ---- Compartment-2 Pond Half-Step (Holding m fixed, STRICT runtime pond_iters!) ----

    def _step_pond_compartment(
        self,
        A_state: torch.Tensor,
        m_scbn: torch.Tensor,
        g_1d: torch.Tensor,
        g_flat: torch.Tensor,
        geom: dict,
        step_dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Exact Backward-Euler update of Compartment 2 holding m fixed.
        Returns (A_next, wk_q_scale_or_None).
        """
        B, N = m_scbn.shape[2], geom["N"]
        device, dtype = m_scbn.device, m_scbn.dtype
        eye = geom["eye_N"].view(1, 1, N, N)

        kappas = self.get_kappas().to(dtype=dtype)
        inv_norm = 1.0 / (self.lam_ref + kappas * kappas)  # (P,)
        inv_n_v = inv_norm.view(self.P_spec, 1, 1, 1)
        taus = self.get_taus().to(dtype=dtype)
        r_dt = (step_dt / taus).view(self.P_spec, 1, 1, 1)
        ksq = (kappas * kappas).view(self.P_spec, 1, 1)
        pin_term = self.pin_mask.to(dtype=dtype).view(self.P_spec, 1, 1) * geom["is_bnd"].view(1, 1, N)
        mu_emp = self.get_mu_emp().to(dtype=dtype).view(self.P_spec, 1, 1)

        m_pub = m_scbn[:, :self.C_pub]
        rho_emp = (m_pub[0] * m_pub[0]).mean(dim=0)  # (B, N)
        s_spec = self._compute_s_spec(m_scbn, g_flat)
        diag_idx = torch.arange(N, device=device)

        # ---- Mode 2: MeissnerPair (100% STATIC L_0, Z_2-conjugate pair, 1 exact SPD Cholesky solve!) ----
        if self.pond_mode == "meissner_pair":
            mu_opp = self.get_mu_opp().to(dtype=dtype).view(self.P_spec, 1, 1)
            one_m_x2 = (1.0 - m_pub[0] * m_pub[0])
            rho_p = 0.5 * (one_m_x2 * (1.0 + m_pub[2])).mean(dim=0)  # (B, N)
            rho_m = 0.5 * (one_m_x2 * (1.0 - m_pub[2])).mean(dim=0)  # (B, N)

            # Build static L_0 stack: (P, 1, N, N)
            L_p_mat = geom["L_static_plus"]
            L_m_mat = geom["L_static_minus"]
            L0 = torch.cat([
                L_p_mat.unsqueeze(0).expand(self.P_half, N, N),
                L_m_mat.unsqueeze(0).expand(self.P_half, N, N),
            ], dim=0).unsqueeze(1)  # (P, 1, N, N)

            # Diagonal mass terms (strictly > 0): k^2 + pin + g * (mu_opp * rho_mp + mu_emp * rho_emp)
            g_bn = g_1d.view(1, 1, N)
            d_plus = ksq + pin_term + g_bn * (mu_opp * rho_m.unsqueeze(0) + mu_emp * rho_emp.unsqueeze(0))
            d_minus = ksq + pin_term + g_bn * (mu_opp * rho_p.unsqueeze(0) + mu_emp * rho_emp.unsqueeze(0))

            # Stack both conjugates along batch dim (2*B) -> ONE batched Cholesky!
            r_inv = r_dt * inv_n_v
            M_base = (r_inv * L0).expand(self.P_spec, B, N, N)
            M_both = torch.cat([M_base, M_base], dim=1).clone()  # (P, 2B, N, N)
            d_both = torch.cat([d_plus, d_minus], dim=1)         # (P, 2B, N)
            M_both[:, :, diag_idx, diag_idx] = M_both[:, :, diag_idx, diag_idx] + 1.0 + r_inv.squeeze(-1) * d_both

            # A_state: (2, 3, P, B, N) -> (P, 2B, N, 3)
            A_cat = torch.cat([A_state[0], A_state[1]], dim=2).permute(1, 2, 3, 0)
            s_cat = torch.cat([s_spec[0], s_spec[1]], dim=2).permute(1, 2, 3, 0)
            rhs = A_cat + r_dt * s_cat
            L_chol = torch.linalg.cholesky(M_both)
            A_sol = torch.cholesky_solve(rhs, L_chol)  # (P, 2B, N, 3)
            A_p = A_sol[:, :B].permute(3, 0, 1, 2).contiguous()
            A_m = A_sol[:, B:].permute(3, 0, 1, 2).contiguous()
            return torch.stack([A_p, A_m], dim=0), None

        # Assemble dynamic stone-weighted Laplacian L_mat: (P, B, N, N)
        L_mat = self._assemble_weighted_laplacian(m_scbn, geom)
        g_bn = g_1d.view(1, 1, N)
        d_lin = ksq + pin_term + g_bn * (mu_emp * rho_emp.unsqueeze(0))  # (P, B, N)

        # ---- Mode 4: ComplexWave (Paper Eq. 155, 1st-order demodulated Schrodinger wave, 1 exact solve!) ----
        if self.pond_mode == "complex_wave":
            # M_eff = inv_norm * (L_mat + diag(d_lin))  [strictly SPD real symmetric!]
            M_eff = inv_n_v * L_mat
            M_eff[:, :, diag_idx, diag_idx] = M_eff[:, :, diag_idx, diag_idx] + inv_norm.view(self.P_spec, 1, 1) * d_lin

            td = taus.view(self.P_spec, 1, 1, 1)
            tw = self.tau_w.to(dtype=dtype).view(self.P_spec, 1, 1, 1)
            R = td * eye + step_dt * M_eff  # (P, B, N, N) real SPD!

            A_re = A_state[0].permute(1, 2, 3, 0)  # (P, B, N, 3)
            A_im = A_state[1].permute(1, 2, 3, 0)  # (P, B, N, 3)
            s_pbn3 = s_spec.permute(1, 2, 3, 0)

            # RHS = (td + i tw)(A_re + i A_im) + dt * s
            rhs_re = td * A_re - tw * A_im + step_dt * s_pbn3
            rhs_im = td * A_im + tw * A_re

            if self.complex_solver == "real_schur_chol":
                # Exact real SPD Schur inverse: (R + i tw I)^{-1} = (R^2 + tw^2 I)^{-1} (R - i tw I)
                M_spd = torch.matmul(R, R) + (tw * tw) * eye
                L_chol = torch.linalg.cholesky(M_spd)
                tr_re = torch.matmul(R, rhs_re) + tw * rhs_im
                tr_im = torch.matmul(R, rhs_im) - tw * rhs_re
                sol_cat = torch.cholesky_solve(torch.cat([tr_re, tr_im], dim=-1), L_chol)
                new_re = sol_cat[..., :3].permute(3, 0, 1, 2).contiguous()
                new_im = sol_cat[..., 3:].permute(3, 0, 1, 2).contiguous()
            else:
                M_c = torch.complex(R, tw * eye)
                rhs_c = torch.complex(rhs_re, rhs_im)
                sol_c = torch.linalg.solve(M_c, rhs_c)
                new_re = sol_c.real.permute(3, 0, 1, 2).contiguous()
                new_im = sol_c.imag.permute(3, 0, 1, 2).contiguous()
            return torch.stack([new_re, new_im], dim=0), None

        # ---- Mode 3: WK Nonlocal (Paper Eq. 60, nonlocal Dirichlet stiffening q_p = 1 + (lam_nl/N) Q_p!) ----
        if self.pond_mode == "wk_nonlocal":
            lam_nl = self.get_lam_nl().to(dtype=dtype).view(self.P_spec, 1)  # (P, 1)
            r_inv = r_dt * inv_n_v
            A_cur = A_state
            A_prev_pbn3 = A_state.permute(1, 2, 3, 0)
            rhs = A_prev_pbn3 + r_dt * s_spec.permute(1, 2, 3, 0)

            # Exact damped Picard iteration for convex scalar q_p = 1 + (lam_nl / N) Q_p
            q_eff = 1.0 + (lam_nl / float(N)) * self._compute_wk_Q(A_cur, L_mat)  # (P, B)
            for it in range(self.pond_iters):
                q_v = q_eff.view(self.P_spec, B, 1, 1)
                M_sys = r_inv * (q_v * L_mat)
                M_sys[:, :, diag_idx, diag_idx] = M_sys[:, :, diag_idx, diag_idx] + 1.0 + r_inv.squeeze(-1) * d_lin
                L_chol = torch.linalg.cholesky(M_sys)
                A_cand = torch.cholesky_solve(rhs, L_chol).permute(3, 0, 1, 2).contiguous()
                if it < self.pond_iters - 1:
                    q_cand = 1.0 + (lam_nl / float(N)) * self._compute_wk_Q(A_cand, L_mat)
                    # 0.5-damped Picard on the scalar stiffening q_p guarantees rapid contraction!
                    q_eff = 0.5 * q_eff + 0.5 * q_cand
                A_cur = A_cand
            q_final = 1.0 + (lam_nl / float(N)) * self._compute_wk_Q(A_cur, L_mat)
            return A_cur, q_final

        # ---- Mode 1: SpinCond + Empty Meissner + Local Quartic Soliton (V85_0_CleanFix) ----
        r_inv = r_dt * inv_n_v
        M_base = r_inv * L_mat
        M_base[:, :, diag_idx, diag_idx] = M_base[:, :, diag_idx, diag_idx] + 1.0 + r_inv.squeeze(-1) * d_lin
        A_prev_pbn3 = A_state.permute(1, 2, 3, 0)
        rhs = A_prev_pbn3 + r_dt * s_spec.permute(1, 2, 3, 0)

        lam4 = self.get_lam4().to(dtype=dtype).view(self.P_spec, 1, 1)  # (P, 1, 1)
        A_cur = A_state
        for it in range(self.pond_iters):
            A2 = (A_cur * A_cur).sum(dim=0)  # (P, B, N)
            M_sys = M_base.clone()
            M_sys[:, :, diag_idx, diag_idx] = M_sys[:, :, diag_idx, diag_idx] + r_dt.squeeze(-1) * lam4 * A2
            L_chol = torch.linalg.cholesky(M_sys)
            A_cand = torch.cholesky_solve(rhs, L_chol).permute(3, 0, 1, 2).contiguous()
            if it < self.pond_iters - 1:
                A_cur = 0.5 * A_cur + 0.5 * A_cand
            else:
                A_cur = A_cand
        return A_cur, None

    # ---- Exact Variational Spin Field H(m, A/Psi) & Total Joint Free Energy E_tot ----

    def _compute_pond_reaction_and_edge_energy(
        self,
        m_scbn: torch.Tensor,
        A_state: torch.Tensor,
        g_1d: torch.Tensor,
        w_spec: torch.Tensor,
        inv_norm: torch.Tensor,
        geom: dict,
        need_energy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Compute exact Compartment-2 backreaction torque on public spins H_react (3, C_pub, B, N),
        plus exact pond Dirichlet+WK energy E_dir_wk and Meissner diagonal energy E_mass_meiss if need_energy!
        """
        B, N = m_scbn.shape[2], geom["N"]
        device, dtype = m_scbn.device, m_scbn.dtype
        m_pub = m_scbn[:, :self.C_pub]
        w_eff = (w_spec * inv_norm).to(dtype=dtype)  # (P,)
        kappas = self.get_kappas().to(dtype=dtype)
        ksq = (kappas * kappas).view(self.P_spec, 1, 1)
        pin_term = self.pin_mask.to(dtype=dtype).view(self.P_spec, 1, 1) * geom["is_bnd"].view(1, 1, N)
        mu_emp = self.get_mu_emp().to(dtype=dtype).view(self.P_spec, 1, 1)
        rho_emp = (m_pub[0] * m_pub[0]).mean(dim=0)  # (B, N)

        # ---- MeissnerPair exact backreaction (ZERO Maxwell edge stress; pure Meissner diagonal torque!) ----
        if self.pond_mode == "meissner_pair":
            mu_opp = self.get_mu_opp().to(dtype=dtype).view(self.P_spec, 1, 1)
            A_p, A_m = A_state[0], A_state[1]  # each (3, P, B, N)
            A2_p = (A_p * A_p).sum(dim=0)      # (P, B, N)
            A2_m = (A_m * A_m).sum(dim=0)      # (P, B, N)
            we_v = w_eff.view(self.P_spec, 1, 1)

            U_p = 0.5 * (we_v * mu_opp * A2_p).sum(dim=0)               # (B, N)
            U_m = 0.5 * (we_v * mu_opp * A2_m).sum(dim=0)               # (B, N)
            U_e = 0.5 * (we_v * mu_emp * (A2_p + A2_m)).sum(dim=0)      # (B, N)

            inv_Cp = 1.0 / float(self.C_pub)
            mx = m_pub[0]  # (C_pub, B, N)
            mz = m_pub[2]  # (C_pub, B, N)
            # Exact -(1/g) dE_Meissner / dm_a:
            Hx = inv_Cp * (U_p.unsqueeze(0) * (1.0 - mz) + U_m.unsqueeze(0) * (1.0 + mz) - 2.0 * U_e.unsqueeze(0)) * mx
            Hy = torch.zeros_like(Hx)
            Hz = (0.5 * inv_Cp) * (U_p - U_m).unsqueeze(0) * (1.0 - mx * mx)
            H_react = torch.stack([Hx, Hy, Hz], dim=0)

            E_pond_tot = None
            if need_energy:
                L_p_mat = geom["L_static_plus"]
                L_m_mat = geom["L_static_minus"]
                L0 = torch.cat([
                    L_p_mat.unsqueeze(0).expand(self.P_half, N, N),
                    L_m_mat.unsqueeze(0).expand(self.P_half, N, N),
                ], dim=0).unsqueeze(1)  # (P, 1, N, N)
                Qp = self._compute_wk_Q(A_p, L0) + self._compute_wk_Q(A_m, L0)  # (P, B)
                E_dir = 0.5 * (w_eff.view(self.P_spec, 1) * Qp).sum(dim=0)
                one_m_x2 = (1.0 - mx * mx)
                rho_p = 0.5 * (one_m_x2 * (1.0 + mz)).mean(dim=0)
                rho_m = 0.5 * (one_m_x2 * (1.0 - mz)).mean(dim=0)
                g_bn = g_1d.view(1, 1, N)
                dp = ksq + pin_term + g_bn * (mu_opp * rho_m.unsqueeze(0) + mu_emp * rho_emp.unsqueeze(0))
                dm = ksq + pin_term + g_bn * (mu_opp * rho_p.unsqueeze(0) + mu_emp * rho_emp.unsqueeze(0))
                E_mass = 0.5 * (we_v * (dp * A2_p + dm * A2_m)).sum(dim=(0, 2))
                E_pond_tot = E_dir + E_mass
            return H_react, E_pond_tot, None

        # ---- SpinCond / WK_Nonlocal / ComplexWave: Maxwell edge stress + Empty-Space Meissner torque! ----
        is_cplx = (self.pond_mode == "complex_wave")
        eps_v = self.eps_modes.to(dtype=dtype).view(self.P_spec, 1, 1, 1)
        A_list = [A_state[0], A_state[1]] if is_cplx else [A_state]

        # First pass over edge groups: compute Q_p (for WK stiffening) and pair edge norms ||A_i +/- A_j||^2
        Q_p = torch.zeros((self.P_spec, B), device=device, dtype=dtype)
        group_cache = []
        for gi, eg in enumerate(geom["edge_groups"]):
            nbr_idx, nbr_mask, scale = eg["nbr_idx"], eg["nbr_mask"], float(eg["scale"])
            sigma, dsigma, m_nb, _ = self._stone_rho_and_sigma(m_pub, nbr_idx, nbr_mask, gi)
            diff2 = torch.zeros((self.P_spec, B, N, nbr_idx.shape[1]), device=device, dtype=dtype)
            for A_comp in A_list:
                A_nb = A_comp[:, :, :, nbr_idx]  # (3, P, B, N, D)
                diff = A_comp.unsqueeze(-1) + eps_v.unsqueeze(0) * A_nb
                diff2 = diff2 + (diff * diff).sum(dim=0)
            # Each undirected edge {i,j} appears twice in directed (i, nbr), so Q_p = 0.5 * scale * sum sigma * diff2
            Q_p = Q_p + (0.5 * scale) * (sigma * diff2).sum(dim=(2, 3))
            group_cache.append((scale, dsigma, m_nb, diff2))

        if self.pond_mode == "wk_nonlocal":
            lam_nl = self.get_lam_nl().to(dtype=dtype).view(self.P_spec, 1)
            q_scale = 1.0 + (lam_nl / float(N)) * Q_p  # (P, B) exact Law-3 variational multiplier!
        else:
            q_scale = torch.ones((self.P_spec, B), device=device, dtype=dtype)

        # Maxwell-stress backreaction on y, z components of public spins (zero-atomic!)
        inv_Cp = 1.0 / float(self.C_pub)
        Hy_acc = torch.zeros((self.C_pub, B, N), device=device, dtype=dtype)
        Hz_acc = torch.zeros((self.C_pub, B, N), device=device, dtype=dtype)
        we_q = (w_eff.view(self.P_spec, 1) * q_scale).view(self.P_spec, B, 1, 1)

        for scale, dsigma, m_nb, diff2 in group_cache:
            # E_dir = 0.5 * w_eff * (0.5 * scale) * sum_{i,j} sigma_ij * diff2_ij  [undirected counted twice -> factor 0.25!]
            # dE / dm_{a,y,i} has factor 2 (edge (i,j) and (j,i)) -> 2 * 0.25 * scale = 0.5 * scale!
            # Wait: check! E_edge = 0.5 * sum_p w_eff_p * Q_p = 0.25 * scale * sum_{i,j} sigma_ij * diff2_ij.
            # Since sigma_ij depends on m_i symmetrically through (i,j) AND (j,i), dQ_p/dm_i = scale * sum_j (dsigma_ij/dm_i) * diff2_ij,
            # so d(0.5 * w_eff * Q_p)/dm_i = 0.5 * w_eff * scale * sum_j dsigma_ij * diff2_ij * (m_j / C_pub)!
            coeff_ij = (-0.5 * scale * inv_Cp) * (we_q * dsigma * diff2).sum(dim=0)  # (B, N, D)
            Hy_acc = Hy_acc + (coeff_ij.unsqueeze(0) * m_nb[1]).sum(dim=-1)
            Hz_acc = Hz_acc + (coeff_ij.unsqueeze(0) * m_nb[2]).sum(dim=-1)

        g_inv = (1.0 / g_1d).view(1, 1, N)
        Hy_max = Hy_acc * g_inv
        Hz_max = Hz_acc * g_inv

        # Empty-Space Meissner backreaction on x component of public spins!
        A2_tot = sum((A_comp * A_comp).sum(dim=0) for A_comp in A_list)  # (P, B, N)
        we_v = w_eff.view(self.P_spec, 1, 1)
        coeff_emp = (-inv_Cp) * (we_v * mu_emp * A2_tot).sum(dim=0)  # (B, N)
        Hx_emp = coeff_emp.unsqueeze(0) * m_pub[0]                   # (C_pub, B, N)
        H_react = torch.stack([Hx_emp, Hy_max, Hz_max], dim=0)

        E_pond_tot = None
        if need_energy:
            if self.pond_mode == "wk_nonlocal":
                lam_nl = self.get_lam_nl().to(dtype=dtype).view(self.P_spec, 1)
                E_dir = (w_eff.view(self.P_spec, 1) * (0.5 * Q_p + (0.25 * lam_nl / float(N)) * (Q_p * Q_p))).sum(dim=0)
            else:
                E_dir = (0.5 * w_eff.view(self.P_spec, 1) * Q_p).sum(dim=0)
            g_bn = g_1d.view(1, 1, N)
            d_lin = ksq + pin_term + g_bn * (mu_emp * rho_emp.unsqueeze(0))
            E_mass = 0.5 * (we_v * d_lin * A2_tot).sum(dim=(0, 2))
            E_pond_tot = E_dir + E_mass
            if self.pond_mode == "spin_cond" and self.raw_lam4 is not None:
                lam4 = self.get_lam4().to(dtype=dtype).view(self.P_spec, 1, 1)
                E_pond_tot = E_pond_tot + 0.25 * (w_spec.to(dtype=dtype).view(self.P_spec, 1, 1) * lam4 * (A2_tot * A2_tot)).sum(dim=(0, 2))

        return H_react, E_pond_tot, q_scale

    def _compute_spin_field_and_energy(
        self,
        m_scbn: torch.Tensor,
        A_state: torch.Tensor,
        F_spec_pub: torch.Tensor,
        J_self: torch.Tensor,
        D_self: torch.Tensor,
        g_1d: torch.Tensor,
        g_flat: torch.Tensor,
        h_ext_scbn: torch.Tensor,
        w_spec: torch.Tensor,
        inv_norm: torch.Tensor,
        geom: dict,
        need_energy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, N = m_scbn.shape[2], geom["N"]
        BN = B * N
        dtype = m_scbn.dtype
        m_pub = m_scbn[:, :self.C_pub]
        sc = self.src_c[:self.C_pub].to(dtype=dtype).view(1, self.C_pub, 1, 1)
        sd = self.src_d[:self.C_pub].to(dtype=dtype).view(1, self.C_pub, 1, 1)
        Ka_v = self.spin.K_anis.to(dtype=dtype).view(self.C, 1, 1)

        # 1. Source coupling force from Compartment 2 -> Compartment 1
        if self.pond_mode == "meissner_pair":
            Fp = F_spec_pub[0].view(3, self.C_pub, B, N)
            Fm = F_spec_pub[1].view(3, self.C_pub, B, N)
            se = self.src_e.to(dtype=dtype).view(1, self.C_pub, 1, 1)
            phi_p = sc + sd * m_pub[0:1] + se * m_pub[2:3]
            phi_m = sc + sd * m_pub[0:1] - se * m_pub[2:3]
            dot_p = (m_pub * Fp).sum(dim=0)  # (C_pub, B, N)
            dot_m = (m_pub * Fm).sum(dim=0)
            sd_1 = sd.squeeze(0)
            se_1 = se.squeeze(0)
            H_src_pub = phi_p * Fp + phi_m * Fm
            H_src_pub = H_src_pub + torch.stack([
                sd_1 * (dot_p + dot_m),
                torch.zeros_like(dot_p),
                se_1 * (dot_p - dot_m),
            ], dim=0)
        else:
            F_pub = F_spec_pub.view(3, self.C_pub, B, N)
            phi = sc + sd * m_pub[0:1]
            m_dot_F = (m_pub * F_pub).sum(dim=0)
            H_src_pub = phi * F_pub
            H_src_pub = H_src_pub + torch.stack([
                sd.squeeze(0) * m_dot_F,
                torch.zeros_like(m_dot_F),
                torch.zeros_like(m_dot_F),
            ], dim=0)

        # 2. Compartment-2 Maxwell-stress / Meissner reaction torque on public spins
        H_react_pub, E_pond, _ = self._compute_pond_reaction_and_edge_energy(
            m_scbn, A_state, g_1d, w_spec, inv_norm, geom, need_energy
        )
        H_pub_all = H_src_pub + H_react_pub
        if self.C_priv == 0:
            H_total = H_pub_all
        else:
            H_total = torch.cat([
                H_pub_all,
                torch.zeros((3, self.C_priv, B, N), device=m_scbn.device, dtype=dtype),
            ], dim=1)

        # 3. On-site Heisenberg (diag===0) + Chiral DMI + Uniaxial Anisotropy + External/Battery
        H_J = torch.matmul(J_self, m_scbn.reshape(3, self.C, BN)).view(3, self.C, B, N)
        Dm_z = torch.matmul(D_self, m_scbn[2].reshape(self.C, BN)).view(self.C, B, N)
        Dm_y = torch.matmul(D_self, m_scbn[1].reshape(self.C, BN)).view(self.C, B, N)
        H_dmi_anis = torch.stack([torch.zeros_like(Dm_y), -Dm_z, Dm_y + Ka_v * m_scbn[2]], dim=0)
        H_total = H_total + H_J + H_dmi_anis + h_ext_scbn

        # 4. Zero-atomic Live Bilinear-Biquadratic Exchange E_BB[m]
        E_bb = torch.zeros((B,), device=m_scbn.device, dtype=dtype) if need_energy else None
        if self.spin.use_bb:
            for gi, eg in enumerate(geom["edge_groups"]):
                Hb_g, Eb_g = compute_bb_zero_atomic_v85(
                    m_scbn, g_1d, eg["nbr_idx"], eg["nbr_mask"],
                    self.spin.J1_bb[gi].to(dtype=dtype), self.spin.J2_bb[gi].to(dtype=dtype),
                    float(eg["scale"]), need_energy,
                )
                H_total = H_total + Hb_g
                if need_energy:
                    E_bb = E_bb + Eb_g

        energy = None
        if need_energy:
            s_spec = self._compute_s_spec(m_scbn, g_flat)
            w_v = w_spec.to(dtype=dtype).view(1, self.P_spec, 1, 1)
            if self.pond_mode == "meissner_pair":
                E_coup = -(w_v * (A_state[0] * s_spec[0] + A_state[1] * s_spec[1])).sum(dim=(0, 1, 3))
            elif self.pond_mode == "complex_wave":
                E_coup = -(w_v * A_state[0] * s_spec).sum(dim=(0, 1, 3))
            else:
                E_coup = -(w_v * A_state * s_spec).sum(dim=(0, 1, 3))

            gm_raw = m_scbn * g_flat
            E_J = -0.5 * (gm_raw * H_J).sum(dim=(0, 1, 3))
            E_ext = -(gm_raw * h_ext_scbn).sum(dim=(0, 1, 3))
            E_dmi = 0.5 * (g_flat.squeeze(0) * (m_scbn[1] * Dm_z - m_scbn[2] * Dm_y)).sum(dim=(0, 2))
            E_anis = -0.5 * (g_flat.squeeze(0) * Ka_v * (m_scbn[2] * m_scbn[2])).sum(dim=(0, 2))
            energy = E_pond + E_coup + E_J + E_ext + E_dmi + E_anis + E_bb

        return H_total, energy

    # ---- Pure-Tensor 0.5-Damped Chordal Picard Spin Substep Core (Triton-Compilable!) ----

    def _spin_substep_core(
        self,
        m_scbn: torch.Tensor,
        A_state: torch.Tensor,
        F_spec_pub: torch.Tensor,
        J_self: torch.Tensor,
        D_self: torch.Tensor,
        g_1d: torch.Tensor,
        h_ext_scbn: torch.Tensor,
        w_spec: torch.Tensor,
        inv_norm: torch.Tensor,
        c_prec_v: torch.Tensor,
        c_damp_v: torch.Tensor,
        nbr_idx0: torch.Tensor,
        nbr_mask0: torch.Tensor,
        scale0: float,
        nbr_idx1: torch.Tensor | None,
        nbr_mask1: torch.Tensor | None,
        scale1: float,
        thermal_noise: torch.Tensor | None,
        step_dt: float,
        n_iters: int,
    ) -> torch.Tensor:
        """
        v8.5 Bug 4 Fix: 0.5-damped chordal Picard midpoint integrator on S^2!
        Kills period-2 Picard oscillations even when gamma === 0 and ||J_self|| is large,
        while ending on an exact Cayley rotation so ||m|| === 1 to 1e-16!
        """
        B, N = m_scbn.shape[2], m_scbn.shape[3]
        BN = B * N
        dtype = m_scbn.dtype
        g_inv = (1.0 / g_1d).view(1, 1, N)
        inv_Cp = 1.0 / float(self.C_pub)
        sc = self.src_c[:self.C_pub].to(dtype=dtype).view(1, self.C_pub, 1, 1)
        sd = self.src_d[:self.C_pub].to(dtype=dtype).view(1, self.C_pub, 1, 1)
        Ka_v = self.spin.K_anis.to(dtype=dtype).view(self.C, 1, 1)
        w_eff = (w_spec * inv_norm).to(dtype=dtype)
        we_v = w_eff.view(self.P_spec, 1, 1)
        mu_emp = self.get_mu_emp().to(dtype=dtype).view(self.P_spec, 1, 1)
        eps_v = self.eps_modes.to(dtype=dtype).view(self.P_spec, 1, 1, 1)
        is_pair = (self.pond_mode == "meissner_pair")
        is_cplx = (self.pond_mode == "complex_wave")
        is_wk = (self.pond_mode == "wk_nonlocal")

        # Precompute A-dependent constants (A_state is held fixed during spin half-step!)
        if is_pair:
            mu_opp = self.get_mu_opp().to(dtype=dtype).view(self.P_spec, 1, 1)
            A2_p = (A_state[0] * A_state[0]).sum(dim=0)
            A2_m = (A_state[1] * A_state[1]).sum(dim=0)
            U_p = 0.5 * (we_v * mu_opp * A2_p).sum(dim=0)
            U_m = 0.5 * (we_v * mu_opp * A2_m).sum(dim=0)
            U_e = 0.5 * (we_v * mu_emp * (A2_p + A2_m)).sum(dim=0)
            Fp = F_spec_pub[0].view(3, self.C_pub, B, N)
            Fm = F_spec_pub[1].view(3, self.C_pub, B, N)
            se = self.src_e.to(dtype=dtype).view(1, self.C_pub, 1, 1)
            diff2_0 = diff2_1 = None
            coeff_emp = None
        else:
            A_list = [A_state[0], A_state[1]] if is_cplx else [A_state]
            A2_tot = sum((Ac * Ac).sum(dim=0) for Ac in A_list)
            coeff_emp = (-inv_Cp) * (we_v * mu_emp * A2_tot).sum(dim=0)
            F_pub = F_spec_pub.view(3, self.C_pub, B, N)
            # Precompute edge ||A_i +/- A_j||^2 once since A_state is fixed during spin substep!
            diff2_0 = torch.zeros((self.P_spec, B, N, nbr_idx0.shape[1]), device=m_scbn.device, dtype=dtype)
            for Ac in A_list:
                d0 = Ac.unsqueeze(-1) + eps_v.unsqueeze(0) * Ac[:, :, :, nbr_idx0]
                diff2_0 = diff2_0 + (d0 * d0).sum(dim=0)
            if nbr_idx1 is not None:
                diff2_1 = torch.zeros((self.P_spec, B, N, nbr_idx1.shape[1]), device=m_scbn.device, dtype=dtype)
                for Ac in A_list:
                    d1 = Ac.unsqueeze(-1) + eps_v.unsqueeze(0) * Ac[:, :, :, nbr_idx1]
                    diff2_1 = diff2_1 + (d1 * d1).sum(dim=0)
            else:
                diff2_1 = None

        m_next = m_scbn
        for it in range(n_iters):
            m_mid = 0.5 * (m_scbn + m_next)
            m_pub = m_mid[:, :self.C_pub]

            # 1+2. Source + Compartment-2 reaction torque at m_mid
            if is_pair:
                phi_p = sc + sd * m_pub[0:1] + se * m_pub[2:3]
                phi_m = sc + sd * m_pub[0:1] - se * m_pub[2:3]
                dot_p = (m_pub * Fp).sum(dim=0)
                dot_m = (m_pub * Fm).sum(dim=0)
                mx, mz = m_pub[0], m_pub[2]
                Hx_r = inv_Cp * (U_p.unsqueeze(0) * (1.0 - mz) + U_m.unsqueeze(0) * (1.0 + mz) - 2.0 * U_e.unsqueeze(0)) * mx
                Hz_r = (0.5 * inv_Cp) * (U_p - U_m).unsqueeze(0) * (1.0 - mx * mx)
                H_pub = phi_p * Fp + phi_m * Fm + torch.stack([
                    sd.squeeze(0) * (dot_p + dot_m) + Hx_r,
                    torch.zeros_like(dot_p),
                    se.squeeze(0) * (dot_p - dot_m) + Hz_r,
                ], dim=0)
            else:
                phi = sc + sd * m_pub[0:1]
                m_dot_F = (m_pub * F_pub).sum(dim=0)
                sigma0, dsigma0, m_nb0, _ = self._stone_rho_and_sigma(m_pub, nbr_idx0, nbr_mask0, 0)
                Q_p = (0.5 * scale0) * (sigma0 * diff2_0).sum(dim=(2, 3))
                if nbr_idx1 is not None:
                    sigma1, dsigma1, m_nb1, _ = self._stone_rho_and_sigma(m_pub, nbr_idx1, nbr_mask1, 1)
                    Q_p = Q_p + (0.5 * scale1) * (sigma1 * diff2_1).sum(dim=(2, 3))
                if is_wk:
                    lam_nl = self.get_lam_nl().to(dtype=dtype).view(self.P_spec, 1)
                    q_scale = 1.0 + (lam_nl / float(N)) * Q_p
                else:
                    q_scale = torch.ones((self.P_spec, B), device=m_scbn.device, dtype=dtype)
                we_q = (w_eff.view(self.P_spec, 1) * q_scale).view(self.P_spec, B, 1, 1)

                c0 = (-0.5 * scale0 * inv_Cp) * (we_q * dsigma0 * diff2_0).sum(dim=0)
                Hy_acc = (c0.unsqueeze(0) * m_nb0[1]).sum(dim=-1)
                Hz_acc = (c0.unsqueeze(0) * m_nb0[2]).sum(dim=-1)
                if nbr_idx1 is not None:
                    c1 = (-0.5 * scale1 * inv_Cp) * (we_q * dsigma1 * diff2_1).sum(dim=0)
                    Hy_acc = Hy_acc + (c1.unsqueeze(0) * m_nb1[1]).sum(dim=-1)
                    Hz_acc = Hz_acc + (c1.unsqueeze(0) * m_nb1[2]).sum(dim=-1)

                H_pub = phi * F_pub + torch.stack([
                    sd.squeeze(0) * m_dot_F + coeff_emp.unsqueeze(0) * m_pub[0],
                    Hy_acc * g_inv,
                    Hz_acc * g_inv,
                ], dim=0)

            if self.C_priv == 0:
                H_mid = H_pub
            else:
                H_mid = torch.cat([
                    H_pub,
                    torch.zeros((3, self.C_priv, B, N), device=m_scbn.device, dtype=dtype),
                ], dim=1)

            # 3. On-site Heisenberg + DMI + Anisotropy + External/Battery
            H_J = torch.matmul(J_self, m_mid.reshape(3, self.C, BN)).view(3, self.C, B, N)
            Dm_z = torch.matmul(D_self, m_mid[2].reshape(self.C, BN)).view(self.C, B, N)
            Dm_y = torch.matmul(D_self, m_mid[1].reshape(self.C, BN)).view(self.C, B, N)
            H_mid = H_mid + H_J + torch.stack([torch.zeros_like(Dm_y), -Dm_z, Dm_y + Ka_v * m_mid[2]], dim=0) + h_ext_scbn

            # 4. Live Bilinear-Biquadratic Exchange E_BB[m]
            if self.spin.use_bb:
                Hb0, _ = compute_bb_zero_atomic_v85(
                    m_mid, g_1d, nbr_idx0, nbr_mask0,
                    self.spin.J1_bb[0].to(dtype=dtype), self.spin.J2_bb[0].to(dtype=dtype), scale0, False,
                )
                H_mid = H_mid + Hb0
                if nbr_idx1 is not None:
                    Hb1, _ = compute_bb_zero_atomic_v85(
                        m_mid, g_1d, nbr_idx1, nbr_mask1,
                        self.spin.J1_bb[1].to(dtype=dtype), self.spin.J2_bb[1].to(dtype=dtype), scale1, False,
                    )
                    H_mid = H_mid + Hb1

            if thermal_noise is not None:
                H_mid = H_mid + thermal_noise

            # Exact Textbook Gilbert LLG rotation axis: omega = c_prec * H + c_damp * (m x H)
            omega = c_prec_v * H_mid + c_damp_v * cross0(m_mid, H_mid)
            m_cand = cayley_rot0(m_scbn, step_dt * omega)
            if it < n_iters - 1:
                # 0.5-damped chordal Picard blending on S^2 kills period-2 overshooting (gamma=0 safe!)
                m_next = F.normalize(0.5 * m_next + 0.5 * m_cand, dim=0, eps=1e-12)
            else:
                # Final iterate is an exact Cayley rotation -> ||m_next|| === 1 to 1e-16!
                m_next = m_cand
        return m_next

    # ---- Gauss's-Law 3-Region Cavity Observable Readout ----

    def _readout_gauss_cavity(
        self,
        m_scbn: torch.Tensor,
        H_cur: torch.Tensor,
        A_state: torch.Tensor,
        geom: dict,
        turn_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N = m_scbn.shape[2], geom["N"]
        dtype = m_scbn.dtype
        reg = geom["reg_masks"]  # (3, N)

        # Compartment 1 + Field value features (Z_2-odd): [m_z, m_y, H_z] pooled over 3 cavity regions
        v_c1 = torch.cat([m_scbn[2], m_scbn[1], H_cur[2]], dim=0)  # (3C, B, N)
        # Compartment 2 pond value features (strictly Z_2-odd!)
        if self.pond_mode == "meissner_pair":
            pond_z = A_state[0, 2] + A_state[1, 2]  # (P, B, N)
        elif self.pond_mode == "complex_wave":
            pond_z = torch.cat([A_state[0, 2], A_state[1, 2]], dim=0)  # (2P, B, N)
        else:
            pond_z = A_state[2]  # (P, B, N)

        v_all = torch.cat([v_c1, pond_z], dim=0)  # (3C + P_feat, B, N)
        v_reg = torch.einsum("rn,fbn->brf", reg, v_all).reshape(B, -1)
        v_pred = torch.tanh(torch.matmul(v_reg, self.val_weight.to(dtype=dtype)))

        # Policy observables at each square (Z_2-even for active player turn_t!)
        m_dot_H = (m_scbn * H_cur).sum(dim=0)  # (C, B, N)
        # Raw Z_2-odd features (flipped by turn) & Z_2-even features
        odd_f = torch.cat([H_cur[2], H_cur[1], m_scbn[2], pond_z], dim=0)  # (3C + P_feat, B, N)
        even_f = torch.cat([m_dot_H, m_scbn[0]], dim=0)                    # (2C, B, N)

        w_pol = self.pol_weight.to(dtype=dtype)
        n_odd = odd_f.shape[0]
        w_odd = w_pol[:n_odd]
        w_even = w_pol[n_odd:]

        sc_odd = torch.einsum("f,fbn->bn", w_odd, odd_f)
        sc_even = torch.einsum("f,fbn->bn", w_even, even_f)
        logit_B = sc_even + sc_odd
        logit_W = sc_even - sc_odd
        move_logits = sc_even + turn_t.view(B, 1) * sc_odd
        return v_pred, move_logits, logit_B, logit_W

    # ---- Full Trajectory Rollout (Supports Persistent Worldtube Warm-Start A_init!) ----

    def forward_trajectory(
        self,
        board: torch.Tensor,
        K_max: int = 8,
        K_readouts: tuple[int, ...] = (4, 6, 8),
        turn: float | torch.Tensor = 1.0,
        return_fields: bool = False,
        return_diagnostics: bool = False,
        init_state: torch.Tensor | None = None,
        init_pond: torch.Tensor | None = None,
        dt_override: float | None = None,
    ) -> tuple[dict, torch.Tensor, torch.Tensor]:
        B, L, _ = board.shape
        N = L * L
        device, dtype = board.device, board.dtype
        geom = self._get_geom(L, device, dtype)
        step_dt = float(dt_override) if dt_override is not None else self.dt

        if isinstance(turn, (int, float)):
            turn_t = torch.full((B,), float(turn), device=device, dtype=dtype)
        else:
            turn_t = turn.to(device=device, dtype=dtype).reshape(B)

        m0_scbn, _ = self.spin.init_spin_state(board)
        g_1d = self.spin.get_metric(geom).to(dtype=dtype).reshape(N)
        g_flat = g_1d.view(1, 1, 1, N)
        h_ext_scbn = self.spin.get_h_ext_scbn(geom, m0_scbn, turn_t)

        J_self = self.spin.get_J_self().to(dtype=dtype)
        D_self = self.spin.get_D_self().to(dtype=dtype)
        w_spec = self.get_w_spec().to(dtype=dtype)
        kappas = self.get_kappas().to(dtype=dtype)
        inv_norm = 1.0 / (self.lam_ref + kappas * kappas)
        w_spec_v = w_spec.view(1, self.P_spec, 1, 1)
        C_sp_T = self.C_spec.to(dtype=dtype).T

        c_prec, c_damp = self.spin.get_gilbert_coeffs()
        c_prec_v = c_prec.to(dtype=dtype).view(1, self.C, 1, 1)
        c_damp_v = c_damp.to(dtype=dtype).view(1, self.C, 1, 1)

        eg0 = geom["edge_groups"][0]
        nbr_idx0, nbr_mask0, scale0 = eg0["nbr_idx"], eg0["nbr_mask"], float(eg0["scale"])
        if len(geom["edge_groups"]) > 1:
            eg1 = geom["edge_groups"][1]
            nbr_idx1, nbr_mask1, scale1 = eg1["nbr_idx"], eg1["nbr_mask"], float(eg1["scale"])
        else:
            nbr_idx1, nbr_mask1, scale1 = None, None, 0.0

        m_scbn = init_state.permute(2, 1, 0, 3, 4).reshape(3, self.C, B, N).contiguous() if init_state is not None else m0_scbn.clone()

        if init_pond is not None:
            A_state = init_pond.to(device=device, dtype=dtype).clone()
        elif self.pond_mode in ("meissner_pair", "complex_wave"):
            A_state = torch.zeros((2, 3, self.P_spec, B, N), device=device, dtype=dtype)
        else:
            A_state = torch.zeros((3, self.P_spec, B, N), device=device, dtype=dtype)

        use_comp = (
            (self._compiled_spin_fn is not None)
            and self.training
            and (B == 512)
            and (dtype != torch.float64)
            and (device.type == "cuda")
        )
        spin_core = self._compiled_spin_fn if use_comp else self._spin_substep_core

        readout_set = set(K_readouts)
        outs = {}
        sin_thetas = [] if return_diagnostics else None
        phi_cohs = [] if return_diagnostics else None
        energies = [] if return_diagnostics else None
        last_res = torch.tensor(0.0, device=device, dtype=dtype)
        BN = B * N

        for k in range(1, K_max + 1):
            prev_m = m_scbn
            # Half-Step 1: Compartment-2 Pond Update (holding m fixed)
            A_state, _ = self._step_pond_compartment(A_state, m_scbn, g_1d, g_flat, geom, step_dt)

            if self.pond_mode == "meissner_pair":
                Fp = torch.matmul(C_sp_T, (A_state[0] * w_spec_v).reshape(3, self.P_spec, BN))
                Fm = torch.matmul(C_sp_T, (A_state[1] * w_spec_v).reshape(3, self.P_spec, BN))
                F_spec_pub = torch.stack([Fp, Fm], dim=0)
            elif self.pond_mode == "complex_wave":
                F_spec_pub = torch.matmul(C_sp_T, (A_state[0] * w_spec_v).reshape(3, self.P_spec, BN))
            else:
                F_spec_pub = torch.matmul(C_sp_T, (A_state * w_spec_v).reshape(3, self.P_spec, BN))

            # Optional Detached Brown (1963) FDT thermal kick (strictly T = 0 in eval & float64 gates!)
            Tk = self.spin.thermal_temp(k, K_max)
            thermal_noise = compute_detached_fdt_noise(m_scbn, c_prec, c_damp, g_1d, Tk, step_dt)

            # Half-Step 2: 0.5-Damped Chordal Picard S^2 LLG Spin Update (holding A fixed)
            m_scbn = spin_core(
                m_scbn, A_state, F_spec_pub, J_self, D_self,
                g_1d, h_ext_scbn, w_spec, inv_norm,
                c_prec_v, c_damp_v,
                nbr_idx0, nbr_mask0, scale0, nbr_idx1, nbr_mask1, scale1,
                thermal_noise, step_dt, self.spin_iters,
            )

            need_H = (k in readout_set) or return_diagnostics
            if need_H:
                H_cur, E_cur = self._compute_spin_field_and_energy(
                    m_scbn, A_state, F_spec_pub, J_self, D_self,
                    g_1d, g_flat, h_ext_scbn, w_spec, inv_norm, geom, need_energy=return_diagnostics,
                )
                if return_diagnostics:
                    tau_cur = cross0(m_scbn, H_cur)
                    tau_n = torch.sqrt((tau_cur * tau_cur).sum(dim=0) + 1e-12)
                    H_n = torch.sqrt((H_cur * H_cur).sum(dim=0) + 1e-12)
                    sin_thetas.append((tau_n / (H_n + 1e-6)).mean(dim=(0, 2)))  # (B,)
                    # Probe A Condensate Coherence: Phi_coh(k) = mean_x ||(1/C) sum_a m_a(x, k)||^2
                    m_mean = m_scbn.mean(dim=1)  # (3, B, N)
                    phi_cohs.append((m_mean * m_mean).sum(dim=0).mean(dim=1))  # (B,)
                    energies.append(E_cur)  # (B,)

                if k in readout_set:
                    v_pred, move_logits, logit_B, logit_W = self._readout_gauss_cavity(
                        m_scbn, H_cur, A_state, geom, turn_t
                    )
                    diff = m_scbn - prev_m
                    res_norm = torch.sqrt((diff * diff).sum(dim=0) + 1e-12).mean()
                    last_res = res_norm
                    rec = {
                        "v": v_pred, "logits": move_logits,
                        "v_pred": v_pred, "move_logits": move_logits,
                        "logit_B": logit_B, "logit_W": logit_W,
                        "res_norm": res_norm,
                        "state": m_scbn.permute(2, 1, 0, 3).reshape(B, self.C, 3, L, L),
                    }
                    if return_fields:
                        rec["A_state"] = A_state
                        rec["H_field"] = H_cur.permute(2, 1, 0, 3).reshape(B, self.C, 3, L, L)
                    outs[k] = rec

        if return_diagnostics:
            outs["sin_theta"] = torch.stack(sin_thetas, dim=1)  # (B, K_max)
            outs["phi_coh"] = torch.stack(phi_cohs, dim=1)      # (B, K_max)
            outs["energy"] = torch.stack(energies, dim=1)       # (B, K_max)

        final_state = m_scbn.permute(2, 1, 0, 3).reshape(B, self.C, 3, L, L)
        return outs, final_state, last_res

    def forward(
        self,
        board: torch.Tensor,
        K: int = 8,
        turn: float | torch.Tensor = 1.0,
        return_diag: bool = False,
        init_pond: torch.Tensor | None = None,
    ):
        outs, _, _ = self.forward_trajectory(
            board, K_max=K, K_readouts=(K,), turn=turn,
            return_fields=return_diag, init_pond=init_pond,
        )
        r = outs[K]
        if return_diag:
            return r["v"], r["logits"], r
        return r["v"], r["logits"]

    def physical_constants_report(self) -> dict:
        with torch.no_grad():
            alpha = self.spin.get_alpha()
            g_abs = self.spin.gamma.abs()
            _, c_d = self.spin.get_gilbert_coeffs()
            J = self.spin.get_J_self()
            D = self.spin.get_D_self()
            out = {
                "domain": self.domain,
                "pond_mode": self.pond_mode,
                "params": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "g_edge": round(float((F.softplus(self.spin.raw_g_edge) + 1e-3).item()), 4),
                "g_cor": round(float((F.softplus(self.spin.raw_g_cor) + 1e-3).item()), 4),
                "gamma_abs_mean": round(float(g_abs.mean().item()), 4),
                "alpha_mean": round(float(alpha.mean().item()), 4),
                "alpha_over_gamma": round(float((alpha.mean() / g_abs.mean().clamp_min(1e-6)).item()), 4),
                "gilbert_damp_eff_mean": round(float(c_d.mean().item()), 4),
                "tau_min": round(float(self.get_taus().min().item()), 4),
                "tau_max": round(float(self.get_taus().max().item()), 4),
                "J_self_fro": round(float(J.norm().item()), 4),
                "J_diag_max": round(float(J.diag().abs().max().item()), 8),
                "D_self_fro": round(float(D.norm().item()), 4),
                "K_anis_abs_mean": round(float(self.spin.K_anis.abs().mean().item()), 4),
                "mu_emp_mean": round(float(self.get_mu_emp().mean().item()), 4),
            }
            if self.spin.lam_in is not None:
                out["lam_in_mean"] = round(float(self.spin.lam_in.mean().item()), 4)
            if self.raw_mu_opp is not None:
                out["mu_opp_mean"] = round(float(self.get_mu_opp().mean().item()), 4)
            if self.raw_lam4 is not None:
                l4 = self.get_lam4()
                out["lam4_mean"] = round(float(l4.mean().item()), 4)
            if self.raw_lam_nl is not None:
                lnl = self.get_lam_nl()
                out["lam_nl_mean"] = round(float(lnl.mean().item()), 4)
                out["lam_nl_max"] = round(float(lnl.max().item()), 4)
            if self.tau_w is not None:
                out["tau_w_abs_mean"] = round(float(self.tau_w.abs().mean().item()), 4)
                out["tau_w_over_tau_d"] = round(float((self.tau_w.abs() / self.get_taus()).mean().item()), 4)
            if self.cond_poly is not None:
                sbase = F.softplus(self.raw_sigma_base) + 1e-4
                rhos = torch.tensor([-1.0, 0.0, 1.0], device=sbase.device, dtype=sbase.dtype)
                curves = {}
                names = ("orth", "diag") if self.domain == "othello" else ("hex",)
                for gi, nm in enumerate(names):
                    a0 = self.cond_poly[gi, :, 0:1]
                    a1 = self.cond_poly[gi, :, 1:2]
                    a2 = self.cond_poly[gi, :, 2:3]
                    sig = sbase[:, None] + (a0 + a1 * rhos[None, :] + a2 * (rhos[None, :] ** 2)) ** 2
                    curves[nm] = {
                        "sigma_opp(-1)_mean": round(float(sig[:, 0].mean().item()), 4),
                        "sigma_emp(0)_mean": round(float(sig[:, 1].mean().item()), 4),
                        "sigma_same(+1)_mean": round(float(sig[:, 2].mean().item()), 4),
                        "ratio_same_over_opp": round(float((sig[:, 2].mean() / sig[:, 0].mean().clamp_min(1e-6)).item()), 3),
                    }
                out["conductance"] = curves
            return out
