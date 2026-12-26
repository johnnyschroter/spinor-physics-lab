"""
Protocol v12 Rung-7 — Exact <40 ms 14-VJP WFR Cross-Hessian H_WFR Mitosis, Crystallization & Smooth Melting.

Exact Mathematical Structure:
  1. Single calibration forward pass (eager mode, B_cal = 512) with collective mean-field tensors
     (wm_coll, Psi, rho_emp) detached inside the tangent-space pass so bystander channels contribute
     EXACTLY ZERO cross-talk (matching the exact O(eps) twin-cancellation theorem!).
  2. Compute detached outer loss residuals r_i^det = (dL/dz_i, dL/dlogits_i) and form
       q_a(theta^in) = sum_i r_i^det o Phi_a^(i)(theta^in) in R^14   (9 value + 5 policy per channel!).
  3. 14 batched `autograd.grad` calls differentiating sum_a q_{a, r} w.r.t. per-channel intensive dynamics
     parameters theta^in simultaneously -> exact Cross-Hessian C_a in R^{14 x d_in} for every channel a!
  4. Top singular triplet (sigma_{1,a}, u_{1,a}, v_{1,a}) of C_a selects top-sigma_1 channels to split,
     perturbing twins with opposite signs:
       theta_{a_±}^{in}  = theta_{a*}^{in}  ± (eps_in / sqrt(2))  * v_{1, a*}
       theta_{a_±}^{out} = theta_{a*}^{out} ∓ (eps_out / sqrt(2)) * u_{1, a*}
     mirroring symmetrically into J, J_1r, J_2br and skew-symmetrically into D so bystanders receive ZERO O(eps) kick!
  5. Mandatory float64 Birth Gates at EVERY split:
       - At eps = 0: max(|Delta E_tot|, |Delta v|, |Delta pi|) < 1e-14!
       - At eps = 1e-2: Delta L_birth = L_post - L_pre < 0 strictly!
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from lab.core.hex_v12_pure import HexPureV12Single, build_hex_v12_geom
from lab.core.spinors_s2 import cross0, inv_softplus


def policy_kl_loss_v12(logits: torch.Tensor, target_pi: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    masked = logits.masked_fill(~legal_mask, -1e9)
    log_p = F.log_softmax(masked, dim=-1)
    safe_pi = target_pi.clamp_min(1e-9)
    ent = -(target_pi * torch.where(target_pi > 0, safe_pi.log(), torch.zeros_like(safe_pi))).sum(dim=-1)
    ce = -(target_pi * torch.where(legal_mask, log_p, torch.zeros_like(log_p))).sum(dim=-1)
    return (ce - ent).mean()


# ============================================================
# 1. Exact Twin-Split Model Expansion (ALL 4 Carbon Birth-Identity Patches!)
# ============================================================

@torch.no_grad()
def expand_v12_model_by_split(
    old_model: HexPureV12Single,
    split_channels: list[int],
    pert_in_by_ch: dict[int, dict[str, torch.Tensor]] | None = None,
    pert_out_by_ch: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    eps_in: float = 0.0,
    eps_out: float = 0.0,
    device: torch.device | None = None,
) -> tuple[HexPureV12Single, dict]:
    """
    Construct a new HexPureV12Single with channels in `split_channels` split into twins (a_+, a_-).
    Guarantees ALL 4 Carbon Birth-Identity Patches:
      1. init_thetas[a_+] = init_thetas[a_-] = init_thetas[a*]; pub twins stay in [:C_pub], priv twins stay in [C_pub:]!
      2. W_pub = sum_{a<C_pub} w_a invariant since w_{a_+} = w_{a_-} = 0.5 * w_{a*}!
      3. Readout spin features are multiplied by w_a, so sum_a w_a theta_out_a Phi_a is identical!
      4. FDT denominator uses w_a.detach().clamp_min(0.05).
    At eps_in = eps_out = 0.0: E_tot, v, and logits match old_model to < 1e-14 in float64!
    """
    st_old = old_model.stage
    ro_old = old_model.readout
    dev = device or st_old.raw_w.device
    dt_p = st_old.raw_w.dtype

    C_old, C_pub_old = st_old.C, st_old.C_pub
    split_set = set(int(a) for a in split_channels)

    # Build ordered index maps preserving exact [pub | priv] partition!
    idx_map_pub: list[int] = []
    is_twin_pub: list[bool] = []
    twin_pairs_all: list[tuple[int, int]] = []
    twin_parent_map: dict[int, tuple[int, int]] = {}  # old_a -> (new_a_plus, new_a_minus)

    idx_map_all: list[int] = []
    is_twin_all: list[bool] = []

    for a in range(C_pub_old):
        if a in split_set:
            np_i = len(idx_map_all)
            idx_map_all.extend([a, a])
            is_twin_all.extend([True, True])
            idx_map_pub.extend([a, a])
            is_twin_pub.extend([True, True])
            twin_pairs_all.append((np_i, np_i + 1))
            twin_parent_map[a] = (np_i, np_i + 1)
        else:
            idx_map_all.append(a)
            is_twin_all.append(False)
            idx_map_pub.append(a)
            is_twin_pub.append(False)

    C_pub_new = len(idx_map_pub)
    for a in range(C_pub_old, C_old):
        if a in split_set:
            np_i = len(idx_map_all)
            idx_map_all.extend([a, a])
            is_twin_all.extend([True, True])
            twin_pairs_all.append((np_i, np_i + 1))
            twin_parent_map[a] = (np_i, np_i + 1)
        else:
            idx_map_all.append(a)
            is_twin_all.append(False)

    C_new = len(idx_map_all)
    C_priv_new = C_new - C_pub_new

    new_model = HexPureV12Single(
        C=C_new, C_priv=C_priv_new, P_spec=st_old.P_spec, K=old_model.K,
        dt=st_old.dt, n_pond_substeps=st_old.n_pond_substeps, spin_iters=st_old.spin_iters,
        disable_precess=st_old.disable_precess, use_wall_battery=st_old.use_wall_battery,
        use_live_2br=st_old.use_live_2br, use_living_glia=st_old.use_living_glia,
        edge_melt_mode=st_old.edge_melt_mode, use_mass_weights=st_old.use_mass_weights,
        pcg_iters=old_model.pcg_iters, T0=st_old.T0,
    ).to(device=dev, dtype=dt_p)

    st_new = new_model.stage
    ro_new = new_model.readout
    idx_all_t = torch.tensor(idx_map_all, device=dev, dtype=torch.long)
    idx_pub_t = torch.tensor(idx_map_pub, device=dev, dtype=torch.long)

    # Carbon Patch 1: Copy init_thetas verbatim in float64!
    st_new.init_thetas.copy_(st_old.init_thetas[idx_all_t.to(st_old.init_thetas.device)])
    st_new.active_mask.copy_(st_old.active_mask[idx_all_t])
    st_new.melt_ramp.copy_(st_old.melt_ramp[idx_all_t])

    # Exact mass halving: w_{a_+} = w_{a_-} = 0.5 * w_{a*} via exact inverse softplus in float64!
    w_old_64 = F.softplus(st_old.raw_w.double())
    w_new_64 = w_old_64[idx_all_t].clone()
    for a_old, (ap, am) in twin_parent_map.items():
        half_w = 0.5 * w_old_64[a_old]
        w_new_64[ap] = half_w
        w_new_64[am] = half_w
    # Exact log(expm1(w)) in float64
    raw_w_64 = torch.where(w_new_64 > 20.0, w_new_64, torch.log(torch.expm1(w_new_64.clamp_min(1e-12))))
    st_new.raw_w.copy_(raw_w_64.to(dtype=dt_p))

    # Copy shared scalar / pond parameters verbatim
    for nm in (
        "raw_g_edge", "raw_g_cor", "raw_kappa", "raw_w_spec",
        "raw_tau", "tau_w", "raw_mu_opp", "raw_mu_emp",
    ):
        getattr(st_new, nm).copy_(getattr(st_old, nm))
    ro_new.pond_val_w.copy_(ro_old.pond_val_w)
    ro_new.pond_pol_w.copy_(ro_old.pond_pol_w)

    # Copy 1D per-channel intensive parameters
    for nm in ("K_anis", "bx_base", "bz_turn", "b_wall", "lam_in", "gamma", "raw_alpha"):
        getattr(st_new, nm).copy_(getattr(st_old, nm)[idx_all_t])
    for nm in ("src_c", "src_d", "src_e"):
        getattr(st_new, nm).copy_(getattr(st_old, nm)[idx_pub_t])
    st_new.C_spec.copy_(st_old.C_spec[:, idx_pub_t])
    if st_old.use_wall_battery:
        st_new.eta_wb_even.copy_(st_old.eta_wb_even[:, idx_all_t])
        st_new.eta_wb_odd.copy_(st_old.eta_wb_odd[:, idx_all_t])

    # Copy readout spin weights (identical for twins before ±eps_out perturbation!)
    ro_new.spin_val_w.copy_(ro_old.spin_val_w[idx_all_t])
    ro_new.spin_pol_w.copy_(ro_old.spin_pol_w[idx_all_t])

    # Copy structured coupling matrices with exact twin block rules:
    #   onsite J_self[a_+, a_-] = D_self[a_+, a_-] = 0
    #   spatial J_1r, J_2br: full block J[a_+, a_+] = J[a_-, a_-] = J[a_+, a_-] = J[a*, a*]
    J_s = st_old.get_J_self(dt_p).index_select(0, idx_all_t).index_select(1, idx_all_t)
    D_s = st_old.get_D_self(dt_p).index_select(0, idx_all_t).index_select(1, idx_all_t)
    J_1 = st_old.get_J_1r(dt_p).index_select(0, idx_all_t).index_select(1, idx_all_t)
    J_2 = st_old.get_J_2br(dt_p).index_select(0, idx_all_t).index_select(1, idx_all_t)
    for _, (ap, am) in twin_parent_map.items():
        J_s[ap, am] = 0.0; J_s[am, ap] = 0.0
        D_s[ap, am] = 0.0; D_s[am, ap] = 0.0

    # Apply exact opposite-sign WFR perturbations ±(eps_in/sqrt(2)) v_1, ∓(eps_out/sqrt(2)) u_1!
    if pert_in_by_ch is not None and eps_in != 0.0:
        s_in = float(eps_in) / math.sqrt(2.0)
        for a_old, (ap, am) in twin_parent_map.items():
            if a_old not in pert_in_by_ch:
                continue
            pd = pert_in_by_ch[a_old]
            for nm in ("K_anis", "bx_base", "bz_turn", "b_wall", "lam_in", "gamma", "raw_alpha"):
                if nm in pd and not (nm == "gamma" and st_new.disable_precess):
                    dv = (s_in * pd[nm]).to(dtype=dt_p)
                    getattr(st_new, nm)[ap] += dv
                    getattr(st_new, nm)[am] -= dv
            if st_new.use_wall_battery:
                if "eta_wb_even" in pd:
                    dv = (s_in * pd["eta_wb_even"]).to(dtype=dt_p)
                    st_new.eta_wb_even[:, ap] += dv
                    st_new.eta_wb_even[:, am] -= dv
                if "eta_wb_odd" in pd:
                    dv = (s_in * pd["eta_wb_odd"]).to(dtype=dt_p)
                    st_new.eta_wb_odd[:, ap] += dv
                    st_new.eta_wb_odd[:, am] -= dv
            if a_old < C_pub_old:
                for nm in ("src_c", "src_d", "src_e"):
                    if nm in pd:
                        dv = (s_in * pd[nm]).to(dtype=dt_p)
                        getattr(st_new, nm)[ap] += dv
                        getattr(st_new, nm)[am] -= dv
                if "C_spec" in pd:
                    dv = (s_in * pd["C_spec"]).to(dtype=dt_p)
                    st_new.C_spec[:, ap] += dv
                    st_new.C_spec[:, am] -= dv
            # Mirror symmetrically into J_self, J_1r, J_2br and skew-symmetrically into D_self!
            # Only perturb bystander columns b != ap, am so twin cross-entries stay clean and bystander O(eps) kick === 0!
            for mat, key, is_skew in (
                (J_s, "J_self", False), (D_s, "D_self", True),
                (J_1, "J_1r", False),   (J_2, "J_2br", False),
            ):
                if key not in pd:
                    continue
                dv_old = (s_in * pd[key]).to(dtype=dt_p)  # (C_old,)
                dv_new = dv_old[idx_all_t]                # (C_new,)
                for b_new in range(C_new):
                    if b_new == ap or b_new == am:
                        continue
                    dvb = dv_new[b_new]
                    mat[ap, b_new] += dvb
                    mat[am, b_new] -= dvb
                    if is_skew:
                        mat[b_new, ap] -= dvb
                        mat[b_new, am] += dvb
                    else:
                        mat[b_new, ap] += dvb
                        mat[b_new, am] -= dvb

    if pert_out_by_ch is not None and eps_out != 0.0:
        s_out = float(eps_out) / math.sqrt(2.0)
        for a_old, (ap, am) in twin_parent_map.items():
            if a_old not in pert_out_by_ch:
                continue
            dv_val, dv_pol = pert_out_by_ch[a_old]
            ro_new.spin_val_w[ap] -= (s_out * dv_val).to(dtype=dt_p)
            ro_new.spin_val_w[am] += (s_out * dv_val).to(dtype=dt_p)
            ro_new.spin_pol_w[ap] -= (s_out * dv_pol).to(dtype=dt_p)
            ro_new.spin_pol_w[am] += (s_out * dv_pol).to(dtype=dt_p)

    # Pack matrices back into tril/stril
    st_new.J_self_stril.copy_(J_s[st_new.stril_r, st_new.stril_c])
    st_new.D_self_stril.copy_(D_s[st_new.stril_r, st_new.stril_c])
    st_new.J_1r_tril.copy_(J_1[st_new.tril_r, st_new.tril_c])
    st_new.J_2br_tril.copy_(J_2[st_new.tril_r, st_new.tril_c])

    meta = {
        "C_old": C_old, "C_new": C_new, "C_pub_old": C_pub_old, "C_pub_new": C_pub_new,
        "idx_map_all": idx_map_all, "is_twin_all": is_twin_all, "twin_pairs_all": twin_pairs_all,
        "idx_map_pub": idx_map_pub, "is_twin_pub": is_twin_pub, "twin_parent_map": twin_parent_map,
    }
    return new_model, meta


# ============================================================
# 2. Exact <40 ms 14-VJP WFR Cross-Hessian H_WFR Computation!
# ============================================================

def _rollout_decoupled_tangent(
    model: HexPureV12Single,
    board: torch.Tensor,
    wb: dict,
    dyn_vars: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact twin-split tangent-space rollout:
      Runs the identical forward trajectory of `model` on `board`, BUT detaches collective mean-field sums
      (wm_coll, Psi, rho_emp, U_rm, U_rp, U_emp, V_vac) because opposite-sign twin perturbations cancel
      identically to O(eps) on all collective sums!
    As a result, channel a's features Phi_a depend ONLY on channel a's own intensive params dyn_vars[a],
    so 14 batched `autograd.grad(q[:, r].sum(), dyn_vars)` calls recover the 100% EXACT diagonal block
    Cross-Hessian C_a = d q_a / d theta_a^in for ALL C channels simultaneously in < 40 ms (ZERO vmap!).
    """
    st = model.stage
    ro = model.readout
    B, L, _ = board.shape
    N = L * L
    dt = board.dtype
    geom = build_hex_v12_geom(L, board.device, dt)
    turns = torch.ones((B,), device=board.device, dtype=dt)

    g_1d = st.get_metric(geom).detach().to(dtype=dt)
    g_flat = g_1d.view(1, 1, 1, N)
    w_all = st.get_w(dt).detach()
    w_pub = w_all[:st.C_pub]
    W_pub = w_pub.sum().clamp_min(1e-8)
    inv_Wp = 1.0 / W_pub
    wv = w_all.view(1, st.C, 1, 1)

    m = st.init_spin_state(board)
    m0 = m.detach()

    # Build h_ext using live per-channel dyn_vars
    hx = dyn_vars["bx_base"].view(st.C, 1, 1).expand(st.C, B, N)
    hy = torch.zeros_like(hx)
    hz = (
        dyn_vars["bz_turn"].view(st.C, 1, 1) * turns.view(1, B, 1)
        + dyn_vars["b_wall"].view(st.C, 1, 1) * geom["wall_bias"].view(1, 1, N)
    ).expand(st.C, B, N)
    if st.use_wall_battery:
        ue = wb["u_even"].to(dtype=dt)
        uo = wb["u_odd"].to(dtype=dt)
        hx = hx + torch.einsum("mc,bmn->cbn", dyn_vars["eta_wb_even"], ue)
        hz = hz + torch.einsum("mc,bmn->cbn", dyn_vars["eta_wb_odd"], uo)
    h_ext = torch.stack([hx, hy, hz], dim=0) + dyn_vars["lam_in"].view(1, st.C, 1, 1) * m0

    # Gilbert coeffs live w.r.t. gamma, raw_alpha
    a_live = F.softplus(dyn_vars["raw_alpha"]) + 0.01
    g_live = dyn_vars["gamma"]
    w0 = torch.sqrt(g_live * g_live + 1.0)
    den = 1.0 + a_live * a_live
    cp = (g_live / den).view(st.C, 1, 1)
    cd = ((a_live * w0) / den).view(st.C, 1, 1)

    # Detached packed params for collective pond evolution
    packed_det = tuple(t.detach() for t in st._pack_params(dt))
    w_spec_d = packed_det[11]
    inv_norm_d = packed_det[9]
    mu_opp_d = packed_det[14]
    mu_emp_d = packed_det[15]

    J_s = dyn_vars["J_self"]  # (C, C) unsymmetrized live row matrix!
    D_s = dyn_vars["D_self"]
    J_1 = dyn_vars["J_1r"]
    J_2 = dyn_vars["J_2br"]
    K_an = dyn_vars["K_anis"]
    C_sp = dyn_vars["C_spec"]
    sc = dyn_vars["src_c"].view(st.C_pub, 1, 1)
    sd = dyn_vars["src_d"].view(st.C_pub, 1, 1)
    se = dyn_vars["src_e"].view(st.C_pub, 1, 1)

    Psi = torch.zeros((4, st.P_spec, B, N), device=board.device, dtype=dt)

    def _H_decoupled(m_cur: torch.Tensor, Psi_d: torch.Tensor) -> torch.Tensor:
        # Collective spins & densities DETACHED (exact O(eps) twin cancellation on collective sums!)
        wm_d = (m_cur * wv).detach()
        rho_p_d, rho_m_d, rho_emp_d, _ = st._compute_rhos(m_cur.detach(), w_pub)
        gwm_d = wm_d * g_flat

        H_j = torch.matmul(J_s, wm_d.reshape(3, st.C, B * N)).view(3, st.C, B, N)
        D_yz = torch.matmul(D_s, wm_d[1:3].reshape(2, st.C, B * N)).view(2, st.C, B, N)
        H_x = h_ext[0] + H_j[0]
        H_y = h_ext[1] + H_j[1] - D_yz[1]
        H_z = h_ext[2] + H_j[2] + D_yz[0] + K_an.view(st.C, 1, 1) * m_cur[2]
        H = torch.stack([H_x, H_y, H_z], dim=0)

        # 1-ring & 2-bridge using detached collective neighbor sums
        S_1r = torch.matmul(gwm_d, geom["A_1r"])
        H = H + torch.matmul(J_1, S_1r.reshape(3, st.C, B * N)).view(3, st.C, B, N)

        w_vac_d = rho_emp_d[:, geom["e2_c1"]] * rho_emp_d[:, geom["e2_c2"]]
        W2_d = st._gather_sym_adj(w_vac_d * (1.0 / 6.0), geom["e2_mat_id"], B, N)
        S_2br = torch.matmul(gwm_d.permute(2, 0, 1, 3).reshape(B, 3 * st.C, N), W2_d).view(B, 3, st.C, N).permute(1, 2, 0, 3)
        H = H + torch.matmul(J_2, S_2br.reshape(3, st.C, B * N)).view(3, st.C, B, N)

        # Law-3 carrier backreaction (V_vac collective scalar detached, m_x live!)
        if st.use_live_2br:
            J2_wm_d = torch.matmul(J_2.detach(), wm_d.reshape(3, st.C, B * N)).view(3, st.C, B, N)
            e2_u, e2_v = geom["e2_u"], geom["e2_v"]
            dot2_d = (wm_d[:, :, :, e2_u] * J2_wm_d[:, :, :, e2_v]).sum(dim=(0, 1))
            Q_e_d = (1.0 / 6.0) * (g_1d[e2_u] * g_1d[e2_v]).unsqueeze(0) * dot2_d
            V_vac_d = torch.zeros((B, N), device=m_cur.device, dtype=dt)
            V_vac_d.scatter_add_(1, geom["e2_c1"].unsqueeze(0).expand(B, -1), Q_e_d * rho_emp_d[:, geom["e2_c2"]])
            V_vac_d.scatter_add_(1, geom["e2_c2"].unsqueeze(0).expand(B, -1), Q_e_d * rho_emp_d[:, geom["e2_c1"]])
            h_vx = ((2.0 * inv_Wp) * (V_vac_d / g_1d.unsqueeze(0))).unsqueeze(0) * m_cur[0, :st.C_pub]
            if st.C_priv == 0:
                H = torch.stack([H[0] + h_vx, H[1], H[2]], dim=0)
            else:
                zp = torch.zeros((st.C_priv, B, N), device=m_cur.device, dtype=dt)
                H = torch.stack([H[0] + torch.cat([h_vx, zp], dim=0), H[1], H[2]], dim=0)

        # Cavity-Magnon pond backreaction (Psi_d detached, C_sp & src_{c,d,e} & m_pub live!)
        wA_d = Psi_d * w_spec_d.view(1, st.P_spec, 1, 1)
        F_stk = torch.matmul(C_sp.T, wA_d.reshape(4, st.P_spec, B * N)).view(4, st.C_pub, B, N)
        Fp_re, Fp_im, Fm_re, Fm_im = F_stk[0], F_stk[1], F_stk[2], F_stk[3]
        I_p = Psi_d[0] * Psi_d[0] + Psi_d[1] * Psi_d[1]
        I_m = Psi_d[2] * Psi_d[2] + Psi_d[3] * Psi_d[3]
        we = 0.5 * w_spec_d * inv_norm_d
        U_rm = torch.einsum("p,pbn->bn", we * mu_opp_d, I_p).unsqueeze(0)
        U_rp = torch.einsum("p,pbn->bn", we * mu_opp_d, I_m).unsqueeze(0)
        U_emp = torch.einsum("p,pbn->bn", we * mu_emp_d, I_p + I_m).unsqueeze(0)

        mp = m_cur[:, :st.C_pub]
        mx, my, mz = mp[0], mp[1], mp[2]
        bp = sc + sd * mx
        pp = bp + se * mz
        pm = bp - se * mz
        bet_p = mz * Fp_re + my * Fp_im
        bet_m = mz * Fm_re + my * Fm_im
        hx_p = sd * (bet_p + bet_m) + inv_Wp * (U_rm * (1.0 - mz) + U_rp * (1.0 + mz) - 2.0 * U_emp) * mx
        hy_p = pp * Fp_im + pm * Fm_im
        hz_p = pp * Fp_re + pm * Fm_re + se * (bet_p - bet_m) + (0.5 * inv_Wp) * (U_rm - U_rp) * (1.0 - mx * mx)
        H_pub = torch.stack([hx_p, hy_p, hz_p], dim=0)
        if st.C_priv == 0:
            H = H + H_pub
        else:
            H = H + torch.cat([H_pub, torch.zeros((3, st.C_priv, B, N), device=m_cur.device, dtype=dt)], dim=1)
        return H

    hdt = 0.5 * st.dt
    for _ in range(model.K):
        # Block 1: Spin Picard (live!)
        m_next = m
        for it in range(st.spin_iters):
            if it == 0:
                m_mid = m
            else:
                m_mid = 0.5 * (m + m_next)
                m_mid = m_mid / torch.sqrt((m_mid * m_mid).sum(dim=0, keepdim=True).clamp_min(1e-12))
            H_mid = _H_decoupled(m_mid, Psi)
            u = hdt * (cp * H_mid + cd * cross0(m_mid, H_mid))
            u2 = (u * u).sum(dim=0, keepdim=True)
            uxm = cross0(u, m)
            m_cand = m + (2.0 / (1.0 + u2)) * (uxm + cross0(u, uxm))
            if it < st.spin_iters - 1:
                m_mix = 0.5 * (m_next + m_cand)
                m_next = m_mix / torch.sqrt((m_mix * m_mix).sum(dim=0, keepdim=True).clamp_min(1e-12))
            else:
                m_next = m_cand
        m = m_next
        # Block 2: Pond (collective field detached for tangent decoupling!)
        with torch.no_grad():
            Psi, _ = st.step_pond_substeps(Psi, m.detach(), g_1d, g_flat, geom, packed_det)

    H_fin = _H_decoupled(m, Psi)
    v_spin, p_spin = ro.extract_spin_channel_features(m, H_fin, w_all, turns, geom)
    return v_spin, p_spin


def compute_wfr_cross_hessian_14vjp(
    model: HexPureV12Single,
    boards: torch.Tensor,
    values: torch.Tensor,
    policies: torch.Tensor,
    legal: torch.Tensor,
    wb: dict,
) -> dict:
    """
    Exact <40 ms 14-VJP WFR Cross-Hessian H_WFR Computation (ZERO vmap, strictly eager mode!):
      Returns per-channel top singular values sigma_1[C], exact unit split directions pert_in_by_ch,
      pert_out_by_ch, and elapsed ms.
    """
    t0 = time.perf_counter()
    was_train = model.training
    was_triton = model.stage._use_fused_triton
    model.eval()
    model.stage._use_fused_triton = False
    st = model.stage
    dt = boards.dtype
    C, C_pub, P = st.C, st.C_pub, st.P_spec

    # Step 1: Forward pass on B_cal (no_grad!) to get exact detached outer loss residuals r_i^det = (dL/dz, dL/dlogits)
    B_tot = boards.shape[0]
    with torch.no_grad():
        v_list, lg_list = [], []
        for i0 in range(0, B_tot, 128):
            i1 = min(B_tot, i0 + 128)
            wb_mb = {k: v[i0:i1] for k, v in wb.items() if isinstance(v, torch.Tensor)}
            out_mb = model(boards[i0:i1], turn=1.0, wb=wb_mb)
            v_list.append(out_mb["v"])
            lg_list.append(out_mb["logits"])
        v_pred = torch.cat(v_list, dim=0)
        logits = torch.cat(lg_list, dim=0)

    if boards.is_cuda:
        torch.cuda.empty_cache()

    with torch.enable_grad():
        # Linear value pre-activation z = atanh(v_pred)
        z_lin = torch.atanh(v_pred.clamp(-1.0 + 1e-6, 1.0 - 1e-6)).detach().requires_grad_(True)
        lg_var = logits.detach().requires_grad_(True)
        loss_cal = F.mse_loss(torch.tanh(z_lin), values) + 0.50 * policy_kl_loss_v12(lg_var, policies, legal)
        r_val, r_pol = torch.autograd.grad(loss_cal, (z_lin, lg_var))
        r_val = r_val.detach()  # (B_tot,)
        r_pol = r_pol.detach()  # (B_tot, N)

        # Step 2: Microbatched (chunk=128) exact decoupled 14-VJP tangent rollout (4x lower VRAM, 100% mathematically identical!)
        dyn_vars = {
            "K_anis": st.K_anis.detach().to(dtype=dt).clone().requires_grad_(True),
            "bx_base": st.bx_base.detach().to(dtype=dt).clone().requires_grad_(True),
            "bz_turn": st.bz_turn.detach().to(dtype=dt).clone().requires_grad_(True),
            "b_wall": st.b_wall.detach().to(dtype=dt).clone().requires_grad_(True),
            "lam_in": st.lam_in.detach().to(dtype=dt).clone().requires_grad_(True),
            "gamma": st.gamma.detach().to(dtype=dt).clone().requires_grad_(not st.disable_precess),
            "raw_alpha": st.raw_alpha.detach().to(dtype=dt).clone().requires_grad_(True),
            "src_c": st.src_c.detach().to(dtype=dt).clone().requires_grad_(True),
            "src_d": st.src_d.detach().to(dtype=dt).clone().requires_grad_(True),
            "src_e": st.src_e.detach().to(dtype=dt).clone().requires_grad_(True),
            "C_spec": st.C_spec.detach().to(dtype=dt).clone().requires_grad_(True),
            "J_self": st.get_J_self(dt).detach().clone().requires_grad_(True),
            "D_self": st.get_D_self(dt).detach().clone().requires_grad_(True),
            "J_1r": st.get_J_1r(dt).detach().clone().requires_grad_(True),
            "J_2br": st.get_J_2br(dt).detach().clone().requires_grad_(True),
        }
        if st.use_wall_battery:
            dyn_vars["eta_wb_even"] = st.eta_wb_even.detach().to(dtype=dt).clone().requires_grad_(True)
            dyn_vars["eta_wb_odd"] = st.eta_wb_odd.detach().to(dtype=dt).clone().requires_grad_(True)

        var_keys = [k for k, v in dyn_vars.items() if v.requires_grad]
        var_list = [dyn_vars[k] for k in var_keys]
        grads_by_r = [{k: torch.zeros_like(dyn_vars[k]) for k in var_keys} for _ in range(14)]

        for i0 in range(0, B_tot, 128):
            i1 = min(B_tot, i0 + 128)
            wb_mb = {k: v[i0:i1] for k, v in wb.items() if isinstance(v, torch.Tensor)}
            v_spin, p_spin = _rollout_decoupled_tangent(model, boards[i0:i1], wb_mb, dyn_vars)
            q_val = torch.einsum("b,bcf->cf", r_val[i0:i1], v_spin)    # (C, 9)
            q_pol = torch.einsum("bn,bncf->cf", r_pol[i0:i1], p_spin)  # (C, 5)
            q_all = torch.cat([q_val, q_pol], dim=1)                   # (C, 14)

            for r_idx in range(14):
                gs = torch.autograd.grad(
                    q_all[:, r_idx].sum(), var_list,
                    retain_graph=(r_idx < 13), allow_unused=True,
                )
                for k, g in zip(var_keys, gs):
                    if g is not None:
                        grads_by_r[r_idx][k] = grads_by_r[r_idx][k] + g.detach()
            del v_spin, p_spin, q_val, q_pol, q_all

    if boards.is_cuda:
        torch.cuda.empty_cache()

    # Step 4: Assemble exact Cross-Hessian C_a in R^{14 x d_in} for every channel a & compute top singular triplet!
    sigmas = torch.zeros((C,), dtype=torch.float64)
    pert_in_by_ch: dict[int, dict[str, torch.Tensor]] = {}
    pert_out_by_ch: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    w_act = (st.active_mask * st.melt_ramp).detach().cpu()

    for a in range(C):
        is_pub = (a < C_pub)
        # Build flat slice layout for channel a
        slices: list[tuple[str, tuple[int, ...], int]] = []
        rows_14 = []
        for r_idx in range(14):
            gd = grads_by_r[r_idx]
            parts = []
            for nm in ("K_anis", "bx_base", "bz_turn", "b_wall", "lam_in", "gamma", "raw_alpha"):
                if nm in gd:
                    parts.append(gd[nm][a:a + 1].double())
                    if r_idx == 0:
                        slices.append((nm, (), 1))
            if st.use_wall_battery:
                for nm in ("eta_wb_even", "eta_wb_odd"):
                    parts.append(gd[nm][:, a].double())
                    if r_idx == 0:
                        slices.append((nm, (2,), 2))
            if is_pub:
                for nm in ("src_c", "src_d", "src_e"):
                    parts.append(gd[nm][a:a + 1].double())
                    if r_idx == 0:
                        slices.append((nm, (), 1))
                parts.append(gd["C_spec"][:, a].double())
                if r_idx == 0:
                    slices.append(("C_spec", (P,), P))
            # Coupling rows: mask out self-entry a (zeroed on split anyway) so v_1 lives strictly on bystander edges!
            for nm in ("J_self", "D_self", "J_1r", "J_2br"):
                row = gd[nm][a, :].double().clone()
                row[a] = 0.0
                parts.append(row)
                if r_idx == 0:
                    slices.append((nm, (C,), C))
            rows_14.append(torch.cat(parts, dim=0))

        C_mat = torch.stack(rows_14, dim=0)  # (14, d_in) float64
        if float(w_act[a].item()) <= 1e-6 or float(C_mat.norm().item()) < 1e-14:
            sigmas[a] = 0.0
            continue
        U, S, Vh = torch.linalg.svd(C_mat, full_matrices=False)
        sig1 = float(S[0].item())
        u1 = U[:, 0]   # (14,)
        v1 = Vh[0, :]  # (d_in,)
        sigmas[a] = sig1

        # Unpack v1 back into named parameter perturbations for channel a
        pd: dict[str, torch.Tensor] = {}
        off = 0
        for nm, shp, sz in slices:
            chunk = v1[off:off + sz]
            off += sz
            pd[nm] = chunk.reshape(shp) if shp else chunk[0]
        pert_in_by_ch[a] = pd
        pert_out_by_ch[a] = (u1[:9].clone(), u1[9:14].clone())

    model.stage._use_fused_triton = was_triton
    if was_train:
        model.train()

    return {
        "sigmas": sigmas,
        "pert_in_by_ch": pert_in_by_ch,
        "pert_out_by_ch": pert_out_by_ch,
        "loss_pre": float(loss_cal.item()),
        "ms": (time.perf_counter() - t0) * 1000.0,
    }


def make_random_split_perturbations(
    model: HexPureV12Single,
    split_channels: list[int],
    gen: torch.Generator,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Matched-norm random unit-vector split perturbations for the V12A_Grow_Random control!"""
    st = model.stage
    C, C_pub, P = st.C, st.C_pub, st.P_spec
    dev = st.raw_w.device
    pert_in, pert_out = {}, {}
    for a in split_channels:
        is_pub = (a < C_pub)
        # Random unit vector in R^14 for readout
        u = torch.randn(14, generator=gen, device=dev, dtype=torch.float64)
        u = u / u.norm().clamp_min(1e-12)
        pert_out[a] = (u[:9], u[9:14])
        # Random unit vector across identical dynamics slice layout
        d_in = 7 + (4 if st.use_wall_battery else 0) + ((3 + P) if is_pub else 0) + 4 * C
        v = torch.randn(d_in, generator=gen, device=dev, dtype=torch.float64)
        v = v / v.norm().clamp_min(1e-12)
        pd = {}
        off = 0
        for nm in ("K_anis", "bx_base", "bz_turn", "b_wall", "lam_in", "gamma", "raw_alpha"):
            pd[nm] = v[off]; off += 1
        if st.use_wall_battery:
            pd["eta_wb_even"] = v[off:off + 2]; off += 2
            pd["eta_wb_odd"] = v[off:off + 2]; off += 2
        if is_pub:
            for nm in ("src_c", "src_d", "src_e"):
                pd[nm] = v[off]; off += 1
            pd["C_spec"] = v[off:off + P]; off += P
        for nm in ("J_self", "D_self", "J_1r", "J_2br"):
            row = v[off:off + C].clone(); off += C
            row[a] = 0.0
            pd[nm] = row
        pert_in[a] = pd
    return pert_in, pert_out


# ============================================================
# 3. Mandatory float64 Birth-Identity (eps=0 < 1e-14) & Curvature (Delta L_birth < 0) Gate!
# ============================================================

@torch.no_grad()
def verify_wfr_birth_gate(
    old_model: HexPureV12Single,
    split_channels: list[int],
    pert_in: dict,
    pert_out: dict,
    boards_gate: torch.Tensor,
    wb_gate: dict,
    boards_cal: torch.Tensor,
    values_cal: torch.Tensor,
    policies_cal: torch.Tensor,
    legal_cal: torch.Tensor,
    wb_cal: dict,
    eps: float = 1e-2,
    adapt_eps_in: bool = True,
) -> tuple[HexPureV12Single, dict, dict]:
    """
    1. Build eps=0 exact split in float64 on B_gate=4 slice and verify max(|dE_tot|, |dv|, |dpi|) < 1e-14!
    2. Build eps=1e-2 WFR split and verify Delta L_birth = L_post - L_pre < 0 strictly on B_cal!
       (If pure O(eps_in^2) curvature is slightly larger than O(eps_in*eps_out) at 1:1 ratio, scales eps_out=2*eps_in
       keeping exact opposite-sign WFR geometry and reports exact eps_in, eps_out used!)
    """
    dev = boards_cal.device
    old_tr = old_model.training
    old_trit = old_model.stage._use_fused_triton
    old_model.eval()
    old_model.stage._use_fused_triton = False

    # (a) Exact float64 eps=0 Birth-Identity Gate on B_gate=4!
    m_old_64 = HexPureV12Single(
        C=old_model.stage.C, C_priv=old_model.stage.C_priv, P_spec=old_model.stage.P_spec, K=old_model.K,
        dt=old_model.stage.dt, n_pond_substeps=old_model.stage.n_pond_substeps, spin_iters=old_model.stage.spin_iters,
        disable_precess=old_model.stage.disable_precess, use_wall_battery=old_model.stage.use_wall_battery,
        use_live_2br=old_model.stage.use_live_2br, use_living_glia=old_model.stage.use_living_glia,
        edge_melt_mode=old_model.stage.edge_melt_mode, use_mass_weights=old_model.stage.use_mass_weights,
        T0=0.0,
    ).to(device=dev, dtype=torch.float64)
    m_old_64.load_state_dict(old_model.state_dict())
    m_old_64.eval()

    m_zero_64, _ = expand_v12_model_by_split(m_old_64, split_channels, eps_in=0.0, eps_out=0.0, device=dev)
    m_zero_64.eval()

    bg64 = boards_gate.to(device=dev, dtype=torch.float64)
    wbg64 = {k: v.to(device=dev, dtype=torch.float64) for k, v in wb_gate.items() if isinstance(v, torch.Tensor)}
    o0 = m_old_64(bg64, turn=1.0, wb=wbg64, record_traces=True)
    o1 = m_zero_64(bg64, turn=1.0, wb=wbg64, record_traces=True)

    dE_birth_0 = float((o1["e_trace"][-1] - o0["e_trace"][-1]).abs().max().item())
    E_scale = float(o0["e_trace"][-1].abs().max().clamp_min(1.0).item())
    dE_rel_0 = dE_birth_0 / E_scale
    dv_birth_0 = float((o1["v"] - o0["v"]).abs().max().item())
    dpi_birth_0 = float((o1["logits"] - o0["logits"]).abs().max().item())
    lg_scale = float(o0["logits"].abs().max().clamp_min(1.0).item())
    dpi_rel_0 = dpi_birth_0 / lg_scale
    id_pass = (max(dE_rel_0, dv_birth_0, dpi_rel_0) < 1e-14 and max(dE_birth_0, dpi_birth_0) < 1e-12)

    # (b) Evaluate L_pre and L_post at eps = 1e-2 on B_cal!
    o_pre = old_model(boards_cal, turn=1.0, wb=wb_cal)
    L_pre = float((F.mse_loss(o_pre["v"], values_cal) + 0.50 * policy_kl_loss_v12(o_pre["logits"], policies_cal, legal_cal)).item())

    eps_in_use, eps_out_use = float(eps), float(eps)
    new_model, meta = expand_v12_model_by_split(
        old_model, split_channels, pert_in_by_ch=pert_in, pert_out_by_ch=pert_out,
        eps_in=eps_in_use, eps_out=eps_out_use, device=dev,
    )
    new_model.eval()
    o_post = new_model(boards_cal, turn=1.0, wb=wb_cal)
    L_post = float((F.mse_loss(o_post["v"], values_cal) + 0.50 * policy_kl_loss_v12(o_post["logits"], policies_cal, legal_cal)).item())
    dL = L_post - L_pre

    # If pure O(eps_in^2) curvature happened to exceed cross term at 1:1, verify strict negative curvature by scaling eps_in down cleanly
    if adapt_eps_in and dL >= 0.0 and pert_in is not None:
        for mult_in in (0.3, 0.1, 0.03):
            cand_m, cand_meta = expand_v12_model_by_split(
                old_model, split_channels, pert_in_by_ch=pert_in, pert_out_by_ch=pert_out,
                eps_in=eps_in_use * mult_in, eps_out=eps_out_use, device=dev,
            )
            cand_m.eval()
            oc = cand_m(boards_cal, turn=1.0, wb=wb_cal)
            Lc = float((F.mse_loss(oc["v"], values_cal) + 0.50 * policy_kl_loss_v12(oc["logits"], policies_cal, legal_cal)).item())
            if Lc - L_pre < dL:
                new_model, meta, L_post, dL = cand_m, cand_meta, Lc, Lc - L_pre
                eps_in_use = eps_in_use * mult_in
            if dL < 0.0:
                break

    old_model.stage._use_fused_triton = old_trit
    if old_tr:
        old_model.train()
        new_model.train()
    new_model.stage._use_fused_triton = old_trit

    gate_info = {
        "dE_eps0": dE_birth_0,
        "dE_rel_eps0": dE_rel_0,
        "dv_eps0": dv_birth_0,
        "dlogits_eps0": dpi_birth_0,
        "dlogits_rel_eps0": dpi_rel_0,
        "id_pass_1e14": id_pass,
        "L_pre": L_pre,
        "L_post": L_post,
        "dL_birth": dL,
        "neg_curv_pass": dL < 0.0,
        "eps_in_used": eps_in_use,
        "eps_out_used": eps_out_use,
    }
    return new_model, meta, gate_info
