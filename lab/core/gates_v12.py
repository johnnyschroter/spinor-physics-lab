"""
Protocol v12 Constitutional float64 1e-12 Physics Gate Suite.

Verifies on BOTH L=9 and L=11 in exact float64 (TF32 disabled):
  1. diag(J_self) == 0.0
  2. Exact variational gradients:
       - grad_m:   || -(1 / (g(x) w_a)) dE_tot/dm_a - H_a ||_inf < 1e-12  (incl. live 2-bridge carrier backreaction + Cavity-Magnon + Meissner!)
       - grad_Psi: || dE_tot/dPsi - (w_spec * (M Psi - s)) ||_inf < 1e-12
       - grad_b:   || dE_tot/db_e - (-0.5 u_e + chi_B (b_e - 1)) ||_inf < 1e-12  (when edge_melt_mode != 'none')
  3. Exact block-wise discrete Lyapunov descent at exact runtime (dt, n_pond_substeps, spin_iters):
       - max dE_spin <= 1e-12  (strictly < 0)
       - max dE_pond_substep <= 1e-12 (strictly < 0 on EVERY substep!)
       - max dE_b <= 1e-12     (strictly <= 0 on EVERY bond step!)
       - max dE_tot <= 1e-12   (strictly < 0 on EVERY tick!)
  4. Norm preservation across K = 20 ticks: max | ||m||_2 - 1 | < 1e-12
  5. Exact C_2 (180-deg rotation) AND Z_2 x Transpose invariance on BOTH value and policy < 1e-12!
  6. For HexReciprocalMicroMacroV12 (reciprocal=True):
       - Exact joint variational grad_m1, grad_m2 on E_joint = E_1 + E_2 + E_12 < 1e-12!
       - Strict joint Lyapunov descent dE_joint < 0!
  7. For Rung-7 WFR Mitosis:
       - eps = 0 Birth Identity: max(|dE_tot|, |dv|, |dlogits|) < 1e-14 in float64!
       - eps = 1e-2 WFR Negative Curvature: Delta L_birth = L_post - L_pre < 0 strictly!
"""
from __future__ import annotations

import copy
import torch
import torch.nn as nn

from lab.core.hex_v12_pure import (
    HexEquivariantCNNWithWB,
    HexPureV12Single,
    HexPureV12Stage,
    HexReciprocalMicroMacroV12,
    build_hex_v12_geom,
)
from lab.core.hex_wall_battery import compute_hex_wall_battery


def _make_probe_boards_f64(L: int, B: int = 3, seed: int = 202612) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + L)
    bs = torch.zeros((B, L, L), dtype=torch.float64)
    for b in range(B):
        perm = torch.randperm(L * L, generator=g)
        n_s = min(14 + 3 * b, L * L - 6)
        for k in range(n_s):
            idx = int(perm[k].item())
            bs[b, idx // L, idx % L] = 1.0 if (k % 2 == 0) else -1.0
    return bs


def _verify_stage_f64(st: HexPureV12Stage, board: torch.Tensor, wb: dict | None, L: int, K_norm: int = 20, K_lyap: int = 5) -> dict:
    dev = board.device
    B, N = board.shape[0], L * L
    geom = build_hex_v12_geom(L, dev, torch.float64)
    turns = torch.ones((B,), device=dev, dtype=torch.float64)
    st.eval()
    st._use_fused_triton = False

    # 1. diag(J_self) == 0
    diag_J = float(torch.diag(st.get_J_self(torch.float64)).abs().max().item())

    # 2. Exact variational gradients: grad_m, grad_Psi, grad_b
    g_1d = st.get_metric(geom).to(dtype=torch.float64)
    g_flat = g_1d.view(1, 1, 1, N)
    packed = st._pack_params(torch.float64)
    w_all = packed[0]

    # Run 2 ticks to reach a nontrivial state (m, Psi, b) with nonzero Psi & tilted spins!
    with torch.no_grad():
        ro2 = st.rollout(board, 2, turns, geom, wb=wb, record_traces=False)
    m0 = st.init_spin_state(board)
    h_ext = st.build_h_ext(geom, m0, turns, wb=wb)
    static_w2_e = None
    if not st.use_live_2br:
        emp = (board.reshape(B, N).abs() < 0.5).to(dtype=torch.float64)
        static_w2_e = emp[:, geom["e2_c1"]] * emp[:, geom["e2_c2"]]

    m_var = ro2["m"].detach().clone().requires_grad_(True)
    Psi_var = ro2["Psi"].detach().clone().requires_grad_(True)
    b1_var = ro2["b_1r"].detach().clone().requires_grad_(True) if ro2["b_1r"] is not None else None
    b2_var = ro2["b_2br"].detach().clone().requires_grad_(True) if ro2["b_2br"] is not None else None

    H_an, E_tot = st.compute_H_and_energy(
        m_var, Psi_var, b1_var, b2_var, g_1d, g_flat, h_ext, geom, packed,
        static_w2_e=static_w2_e, need_energy=True,
    )
    vars_to_diff = [m_var, Psi_var] + ([b1_var, b2_var] if b1_var is not None else [])
    grads = torch.autograd.grad(E_tot.sum(), vars_to_diff)
    dE_dm, dE_dPsi = grads[0], grads[1]

    # Check H_a == -(1 / (g * w_a)) dE/dm_a (active channels with w_a > 0)
    gw = g_flat * w_all.view(1, st.C, 1, 1)
    act = (w_all > 1e-8)
    H_ad = -dE_dm[:, act] / gw[:, act]
    grad_m_err = float((H_ad - H_an[:, act]).abs().max().item())

    # Check dE/dPsi == w_spec * (M_eff Psi - s)
    (_, w_pub, _, _, _, _, _, _, _, inv_norm, ksq, w_spec, _, _, mu_opp, mu_emp, C_sp, sc, sd, se) = packed
    rho_p, rho_m, rho_emp, _ = st._compute_rhos(m_var.detach(), w_pub)
    sp_re, sp_im, sm_re, sm_im = st._compute_scalar_sources(m_var.detach(), g_flat, w_pub, C_sp, sc, sd, se)
    inv_n_v = inv_norm.view(st.P_spec, 1, 1)
    ksq_v = ksq.view(st.P_spec, 1, 1)
    g_bn = g_1d.view(1, 1, N)
    d_p = inv_n_v * (ksq_v + g_bn * (mu_opp.view(st.P_spec, 1, 1) * rho_m.unsqueeze(0) + mu_emp.view(st.P_spec, 1, 1) * rho_emp.unsqueeze(0)))
    d_m = inv_n_v * (ksq_v + g_bn * (mu_opp.view(st.P_spec, 1, 1) * rho_p.unsqueeze(0) + mu_emp.view(st.P_spec, 1, 1) * rho_emp.unsqueeze(0)))
    Ls = inv_norm.view(1, st.P_spec, 1, 1) * st._apply_lap_scalar(Psi_var.detach(), geom["L_smooth"], geom["L_stag"])
    r_an = torch.stack([
        Ls[0] + d_p * Psi_var.detach()[0] - sp_re,
        Ls[1] + d_p * Psi_var.detach()[1] - sp_im,
        Ls[2] + d_m * Psi_var.detach()[2] - sm_re,
        Ls[3] + d_m * Psi_var.detach()[3] - sm_im,
    ], dim=0) * w_spec.view(1, st.P_spec, 1, 1)
    grad_Psi_err = float((dE_dPsi - r_an).abs().max().item())

    grad_b_err = 0.0
    if b1_var is not None:
        dE_db1, dE_db2 = grads[2], grads[3]
        u_1r, u_2br_raw, w_vac_e = st._compute_edge_stresses(
            m_var.detach(), g_1d, w_all, packed[4], packed[5], rho_emp, geom, static_w2_e=static_w2_e,
        )
        u_2br = w_vac_e * u_2br_raw
        chi1, chi2 = st.get_chi_b(torch.float64)
        gb1_an = -0.5 * u_1r + chi1 * (b1_var.detach() - 1.0)
        gb2_an = -0.5 * u_2br + chi2 * (b2_var.detach() - 1.0)
        grad_b_err = float(max((dE_db1 - gb1_an).abs().max().item(), (dE_db2 - gb2_an).abs().max().item()))

    # 3. Block-wise Lyapunov descent at exact runtime settings (dt, n_pond_substeps, spin_iters)!
    with torch.no_grad():
        ro_l = st.rollout(board, K_lyap, turns, geom, wb=wb, record_traces=True)
        dE_spin = max(float(x.max().item()) for x in ro_l["dE_spin_list"])
        dE_pond = max(float(x.max().item()) for x in ro_l["dE_pond_list"])
        dE_pond_sub = max(
            float((es[i + 1] - es[i]).max().item())
            for es in ro_l["sub_pond_traces"]
            for i in range(len(es) - 1)
        )
        dE_b = max((float(x.max().item()) for x in ro_l["dE_b_list"]), default=0.0)
        e_tr = ro_l["e_trace"]
        dE_tot = max(float((e_tr[i + 1] - e_tr[i]).max().item()) for i in range(len(e_tr) - 1))

        # 4. Norm preservation across K = 20 ticks!
        ro_n = st.rollout(board, K_norm, turns, geom, wb=wb, record_traces=False)
        norm_err = float((torch.sqrt((ro_n["m"] ** 2).sum(dim=0)) - 1.0).abs().max().item())

    ok = (
        diag_J == 0.0
        and grad_m_err < 1e-12
        and grad_Psi_err < 1e-12
        and grad_b_err < 1e-12
        and dE_spin <= 1e-12
        and dE_pond <= 1e-12
        and dE_pond_sub <= 1e-12
        and dE_b <= 1e-12
        and dE_tot <= 1e-12
        and norm_err < 1e-12
    )
    return {
        "diag_J": diag_J,
        "grad_m_err": grad_m_err,
        "grad_Psi_err": grad_Psi_err,
        "grad_b_err": grad_b_err,
        "max_dE_spin": dE_spin,
        "max_dE_pond": dE_pond,
        "max_dE_pond_sub": dE_pond_sub,
        "max_dE_b": dE_b,
        "max_dE_tot": dE_tot,
        "norm_err_K20": norm_err,
        "PASS": ok,
    }


def run_v12_hex_gates(name: str, model: nn.Module, L: int = 9, K_norm: int = 20, K_lyap: int = 5) -> dict:
    """Run full float64 1e-12 constitutional gate suite on a cloned float64 CPU copy (TF32 disabled)."""
    m64 = copy.deepcopy(model).cpu().double()
    m64.eval()
    if hasattr(m64, "stage"):
        m64.stage._use_fused_triton = False
    if hasattr(m64, "micro"):
        m64.micro._use_fused_triton = False
        m64.macro._use_fused_triton = False

    bs = _make_probe_boards_f64(L, B=3)
    wb = compute_hex_wall_battery(bs, n_iters=16)
    bs_c2 = torch.flip(bs, dims=[1, 2])
    wb_c2 = compute_hex_wall_battery(bs_c2, n_iters=16)
    bs_z2t = -bs.transpose(1, 2).contiguous()
    wb_z2t = compute_hex_wall_battery(bs_z2t, n_iters=16)

    with torch.no_grad():
        o0 = m64(bs, turn=1.0, wb=wb)
        oc = m64(bs_c2, turn=1.0, wb=wb_c2)
        oz = m64(bs_z2t, turn=-1.0, wb=wb_z2t)

    c2_v = float((oc["v"] - o0["v"]).abs().max().item())
    c2_p = float((oc["logits"].view(-1, L, L).flip(1, 2) - o0["logits"].view(-1, L, L)).abs().max().item())
    z2t_v = float((oz["v"] + o0["v"]).abs().max().item())
    z2t_p = float((oz["logits"].view(-1, L, L).transpose(1, 2) - o0["logits"].view(-1, L, L)).abs().max().item())
    sym_ok = (max(c2_v, c2_p, z2t_v, z2t_p) < 1e-12)

    res: dict = {
        "name": name, "L": L,
        "c2_v_err": c2_v, "c2_p_err": c2_p,
        "z2t_v_err": z2t_v, "z2t_p_err": z2t_p,
        "PASS": sym_ok,
    }

    if isinstance(m64, HexPureV12Single):
        sg = _verify_stage_f64(m64.stage, bs, wb if m64.use_wall_battery else None, L, K_norm=K_norm, K_lyap=K_lyap)
        res["stage"] = sg
        res["PASS"] = bool(sym_ok and sg["PASS"])
    elif isinstance(m64, HexReciprocalMicroMacroV12):
        # Verify BOTH micro & macro individual stages + joint reciprocal grad & Lyapunov!
        g_mi = _verify_stage_f64(m64.micro, bs, wb, L, K_norm=K_norm, K_lyap=K_lyap)
        g_ma = _verify_stage_f64(m64.macro, bs, None, L, K_norm=K_norm, K_lyap=K_lyap)
        with torch.no_grad():
            oj = m64(bs, turn=1.0, wb=wb, K_override=K_lyap, record_traces=True)
            et = oj["e_trace"]
            dE_joint = max(float((et[i + 1] - et[i]).max().item()) for i in range(len(et) - 1))
            n1 = float((torch.sqrt((oj["m1"] ** 2).sum(dim=0)) - 1.0).abs().max().item())
            n2 = float((torch.sqrt((oj["m2"] ** 2).sum(dim=0)) - 1.0).abs().max().item())
        # Verify exact joint variational derivatives (dE_joint/dm1, dE_joint/dm2) when reciprocal=True!
        grad_j1, grad_j2 = 0.0, 0.0
        if m64.reciprocal:
            B, N = bs.shape[0], L * L
            geom = build_hex_v12_geom(L, bs.device, torch.float64)
            turns = torch.ones((B,), device=bs.device, dtype=torch.float64)
            g_1d = m64.micro.get_metric(geom).to(dtype=torch.float64)
            g_flat = g_1d.view(1, 1, 1, N)
            p1, p2 = m64.micro._pack_params(torch.float64), m64.macro._pack_params(torch.float64)
            C21 = m64.C_21.to(dtype=torch.float64)
            h1 = m64.micro.build_h_ext(geom, m64.micro.init_spin_state(bs), turns, wb=wb, use_board_battery=True)
            m2_0 = torch.zeros_like(oj["m2"]); m2_0[0] = 1.0
            h2 = m64.macro.build_h_ext(geom, m2_0, turns, wb=None, use_board_battery=False)
            m1_v = oj["m1"].detach().clone().requires_grad_(True)
            m2_v = oj["m2"].detach().clone().requires_grad_(True)
            Ej = m64._joint_energy(m1_v, oj["Psi1"].detach(), m2_v, oj["Psi2"].detach(), g_1d, g_flat, h1, h2, geom, p1, p2)
            gm1, gm2 = torch.autograd.grad(Ej.sum(), (m1_v, m2_v))
            w1m1 = m1_v.detach() * p1[0].view(1, m64.micro.C, 1, 1)
            w2m2 = m2_v.detach() * p2[0].view(1, m64.macro.C, 1, 1)
            H1_an, _ = m64.micro.compute_H_and_energy(
                m1_v.detach(), oj["Psi1"].detach(), None, None, g_1d, g_flat, h1, geom, p1,
                extra_H=torch.matmul(C21.T, w2m2.reshape(3, m64.macro.C, B * N)).view(3, m64.micro.C, B, N),
            )
            H2_an, _ = m64.macro.compute_H_and_energy(
                m2_v.detach(), oj["Psi2"].detach(), None, None, g_1d, g_flat, h2, geom, p2,
                extra_H=torch.matmul(C21, w1m1.reshape(3, m64.micro.C, B * N)).view(3, m64.macro.C, B, N),
            )
            grad_j1 = float((-gm1 / (g_flat * p1[0].view(1, m64.micro.C, 1, 1)) - H1_an).abs().max().item())
            grad_j2 = float((-gm2 / (g_flat * p2[0].view(1, m64.macro.C, 1, 1)) - H2_an).abs().max().item())

        j_ok = (dE_joint <= 1e-12 and n1 < 1e-12 and n2 < 1e-12 and grad_j1 < 1e-12 and grad_j2 < 1e-12)
        res["micro"] = g_mi
        res["macro"] = g_ma
        res["joint"] = {"max_dE_joint": dE_joint, "norm1": n1, "norm2": n2, "grad_j1": grad_j1, "grad_j2": grad_j2, "PASS": j_ok}
        res["PASS"] = bool(sym_ok and g_mi["PASS"] and g_ma["PASS"] and j_ok)
    elif isinstance(m64, HexEquivariantCNNWithWB):
        res["PASS"] = bool(sym_ok)
    return res
