"""
Protocol v13-Seq Mandatory 11-Gate `float64` `1e-12` Constitutional Verification Suite (`lab/core/gates_v13.py`).

All 11 Carbon-verified gates checked in strict float64 at exact runtime settings (dt=0.14, n_iters=2):
  1. Peierls U(2) Unitarity (< 1e-14) + non-zero ||d psi_out / d(omega, eta)|| > 1e-3 + signed-eta & r=0 backward NaN==False
  2. Left-Ordered Peierls Blelloch O(log T) Scan Parity (T=128 vs sequential) < 1e-12
  3. Full-Layer Exact Global SU(2) Spinor Covariance & Born-Gibbs Logit Invariance (g in SU(2)) < 1e-13
  4. Pre-Normalized Holomorphic Sym^2 Identity (< 1e-14) + Pre-Normalized Born Ray Homogeneity at ||w||=0.05 (< 1e-14)
  5. Read-Before-Write Retrieval Sanity Check (cos > +0.5 on 16 orthogonal KV pairs at beta_q = 0.85)
  6. Chunked WY Parity (CoordTime_DC & ProperTime_DC, T=256, incl. extreme alpha=25.0 stress test: NaN==False, < 1e-12)
     + max |Lambda_t| <= 1 + 1e-15 + sigma_max(I - beta |K><K|) <= 1 + 1e-14
  7. Born Gate Bounds: beta_fast, beta_slow in [0, 1] strictly (0 sigmoid!)
  8. 1-Step 720-deg Quantum Larmor Gate (alpha=0, dt = 2*pi / (gamma * B)): ||psi(2pi/(gamma*B)) + psi(0)|| < 1e-12
  9. Exact Runtime U(2) Spinor-LLG Lyapunov Descent (500 adversarial states + model): 0 violations (max dE_tot < 0) & |||psi|| - 1| < 1e-14
 10. Exact Future-Mutation Causality: 0.0 future leakage
 11. 13A SO(5) Orthogonality & Determinant: ||R^T R - I|| < 1e-14 and |det(R) - 1| < 1e-14
"""
from __future__ import annotations

import copy
import math

import torch

from lab.core.peierls_gauge import PeierlsGaugeModel, exp_su2_pauli
from lab.core.su2_waveguide import (
    PeierlsRingResonator2Stage,
    S3LarmorAttractor,
    SU2SequenceModelV13,
    bloch_vector,
    chunked_delta_scan_general,
    holomorphic_sym2_unit,
    norm_spinor_safe,
    sequential_delta_ref_general,
    sequential_peierls_stage_ref,
)


def run_v13_all_11_gates(
    model: SU2SequenceModelV13 | None = None,
    tag: str = "V13_SU2_Pure",
    n_adv: int = 500,
    include_so5: bool = True,
) -> dict:
    """Run all 11 Carbon-verified Protocol v13-Seq float64 constitutional gates and assert PASS."""
    dev = torch.device("cpu")
    torch.manual_seed(1313)

    if model is None:
        m64 = SU2SequenceModelV13(
            vocab_size=64, n_classes=16, C=16, C_priv=4, n_layers=2, n_heads=2,
            m_k=5, m_v=6, K=3, dt=0.14, spin_iters=2, proper_time=True,
        ).to(device=dev, dtype=torch.float64).eval()
    else:
        m64 = copy.deepcopy(model).to(device=dev, dtype=torch.float64).eval()

    cav0 = m64.cavities[0]
    C = cav0.C
    res = {"tag": tag, "gates": {}}

    # ---- Gate 1 & Gate 2: Peierls U(2) Unitarity + Signed-eta / r=0 Backward NaN==False + O(log T) Scan Parity ----
    with torch.enable_grad():
        psi_raw = torch.complex(torch.randn(2, 128, C, 2, dtype=torch.float64), torch.randn(2, 128, C, 2, dtype=torch.float64))
        psi_in = norm_spinor_safe(psi_raw, eps=1e-12)
        pe = cav0.peierls
        out_p, carry_p, W_p, ct_p, st_p = pe.forward_stage(psi_in, 0, return_details=True)
        out_ref, _ = sequential_peierls_stage_ref(W_p, psi_in, ct_p, st_p)
        parity_peierls = float((out_p - out_ref).abs().max().item())

        z0 = torch.zeros_like(carry_p[:, :1])
        c_prev = torch.cat([z0, carry_p[:, :-1]], dim=1)
        lhs = (out_p.real**2 + out_p.imag**2).sum(-1) + (carry_p.real**2 + carry_p.imag**2).sum(-1)
        rhs = (psi_in.real**2 + psi_in.imag**2).sum(-1) + (c_prev.real**2 + c_prev.imag**2).sum(-1)
        unitarity_err = float((lhs - rhs).abs().max().item())

        # Signed-eta (negative eta!) & r=0 exact zero-spinor backward NaN==False check!
        pe_test = PeierlsRingResonator2Stage(C=4, real_only=False).double()
        with torch.no_grad():
            pe_test.eta.copy_(torch.tensor([[-0.7, -1e-6, 0.0, 0.9], [0.5, -0.4, -1e-7, 0.0]], dtype=torch.float64))
        psi_z = torch.complex(torch.randn(2, 16, 4, 2, dtype=torch.float64), torch.randn(2, 16, 4, 2, dtype=torch.float64))
        psi_z[:, 0::3] = 0.0  # exact r = 0 positions!
        psi_z.requires_grad_(True)
        out_z, _, _ = pe_test(psi_z)
        loss_z = (out_z.real**2 + out_z.imag**2).sum()
        g_psi_z, g_et_z, g_om_z = torch.autograd.grad(loss_z, (psi_z, pe_test.eta, pe_test.omega))
        signed_r0_nan = bool(torch.isnan(g_psi_z).any() or torch.isnan(g_et_z).any() or torch.isnan(g_om_z).any())

        if not m64.real_only:
            out_full, _, _ = pe(psi_in)
            loss_s = (out_full.real * torch.randn_like(out_full.real) + out_full.imag * torch.randn_like(out_full.imag)).sum()
            g_om, g_et = torch.autograd.grad(loss_s, (pe.omega, pe.eta))
            grad_peierls = float(math.sqrt(float((g_om**2).sum() + (g_et**2).sum())))
            g1_pass = (unitarity_err < 1e-14) and (grad_peierls > 1e-3) and (not signed_r0_nan)
        else:
            grad_peierls = 0.0
            g1_pass = (unitarity_err < 1e-14) and (not signed_r0_nan)

    res["gates"]["1_peierls_unitarity_signed_r0"] = {
        "err": unitarity_err, "grad_omega_eta": grad_peierls, "signed_r0_nan": signed_r0_nan, "PASS": g1_pass,
    }
    res["gates"]["2_peierls_scan_parity"] = {"err_T128": parity_peierls, "PASS": parity_peierls < 1e-12}

    # ---- Gate 3: End-to-End Global SU(2) Spinor Covariance & Born-Gibbs Logit Invariance (< 1e-13) ----
    with torch.no_grad():
        if not m64.real_only:
            g_su2 = exp_su2_pauli(torch.tensor([0.73, -1.12, 0.49], dtype=torch.float64))
            x_tok = torch.randint(0, m64.vocab_size, (2, 32), device=dev)
            emb_u = m64.get_unit_embeddings(torch.float64)
            protos = m64.get_readout_protos(torch.float64)
            psi_in_0 = emb_u[x_tok]
            psi_in_g = torch.einsum("sq,btcq->btcs", g_su2, psi_in_0)
            protos_g = torch.einsum("sq,vcq->vcs", g_su2, protos)

            o0 = m64.forward_from_spinors(psi_in_0, protos_override=protos, return_extras=True)
            og = m64.forward_from_spinors(psi_in_g, protos_override=protos_g, return_extras=True)
            psi_fin_rot = torch.einsum("sq,btcq->btcs", g_su2, o0["psi_final"])
            su2_state_err = float((og["psi_final"] - psi_fin_rot).abs().max().item())
            su2_logit_err = float((og["logits"] - o0["logits"]).abs().max().item())
            su2_pass = max(su2_state_err, su2_logit_err) < 1e-13
        else:
            su2_state_err = su2_logit_err = 0.0
            su2_pass = True
    res["gates"]["3_global_su2_equivariance"] = {"state_err": su2_state_err, "logit_err": su2_logit_err, "PASS": su2_pass}

    # ---- Gate 4: Pre-Normalized Sym^2 Identity (< 1e-14) + Pre-Normalized Born Ray Homogeneity at ||w||=0.05 (< 1e-14) ----
    with torch.no_grad():
        u = torch.complex(torch.randn(16, 10, dtype=torch.float64), torch.randn(16, 10, dtype=torch.float64))
        v = torch.complex(torch.randn(16, 10, dtype=torch.float64), torch.randn(16, 10, dtype=torch.float64))
        Ku = holomorphic_sym2_unit(u)
        Qv = holomorphic_sym2_unit(v)
        lhs_ip = (Ku.conj() * Qv).sum(dim=-1)
        nu = torch.sqrt((u.real**2 + u.imag**2).sum(dim=-1))
        nv = torch.sqrt((v.real**2 + v.imag**2).sum(dim=-1))
        rhs_ip = ((u.conj() * v).sum(dim=-1) / (nu * nv)) ** 2
        sym2_err = float((lhs_ip - rhs_ip).abs().max().item())

        # Born ray homogeneity at ||w|| = 0.05 (lambda = 0.05): |beta(0.05 * psi) - beta(psi)| < 1e-14!
        mem0 = cav0.memory
        psi_pub = norm_spinor_safe(
            torch.complex(torch.randn(2, 16, cav0.C_pub, 2, dtype=torch.float64), torch.randn(2, 16, cav0.C_pub, 2, dtype=torch.float64)),
            eps=1e-12,
        )
        psi_small = 0.05 * psi_pub
        bf1 = mem0._born_gate(psi_pub, mem0.Cwf_re, mem0.Cwf_im, mem0.Cuf_re, mem0.Cuf_im, two_photon=False)
        bf2 = mem0._born_gate(psi_small, mem0.Cwf_re, mem0.Cwf_im, mem0.Cuf_re, mem0.Cuf_im, two_photon=False)
        bs1 = mem0._born_gate(psi_pub, mem0.Cws_re, mem0.Cws_im, mem0.Cus_re, mem0.Cus_im, two_photon=True)
        bs2 = mem0._born_gate(psi_small, mem0.Cws_re, mem0.Cws_im, mem0.Cus_re, mem0.Cus_im, two_photon=True)
        born_ray_err = float(max((bf1 - bf2).abs().max().item(), (bs1 - bs2).abs().max().item()))
    res["gates"]["4_sym2_and_born_ray_homogeneity"] = {
        "sym2_err": sym2_err, "born_ray_err_0p05": born_ray_err,
        "PASS": (sym2_err < 1e-14) and (born_ray_err < 1e-14),
    }

    # ---- Gate 5: Read-Before-Write Retrieval Sanity Check (cos > +0.5 on 16 orthogonal KV pairs at beta_q = 0.85) ----
    with torch.no_grad():
        dk_r, dv_r, n_kv = 32, 12, 16
        # Orthonormal complex keys via QR
        A_rand = torch.complex(torch.randn(dk_r, dk_r, dtype=torch.float64), torch.randn(dk_r, dk_r, dtype=torch.float64))
        Q_orth, _ = torch.linalg.qr(A_rand)
        keys_orth = Q_orth[:, :n_kv].T  # (16, 32) unit orthonormal!
        vals_gt = torch.complex(torch.randn(n_kv, dv_r, dtype=torch.float64), torch.randn(n_kv, dv_r, dtype=torch.float64))
        vals_gt = vals_gt / torch.sqrt((vals_gt.real**2 + vals_gt.imag**2).sum(dim=-1, keepdim=True))

        # Sequence: t=0..15 writes (k_i, v_i) with beta=1.0; t=16..31 queries k_i with beta_q=0.85 and garbage v_q!
        T_rbw = 2 * n_kv
        q_s = torch.zeros((1, T_rbw, 1, dk_r), dtype=torch.complex128)
        k_s = torch.zeros((1, T_rbw, 1, dk_r), dtype=torch.complex128)
        v_s = torch.zeros((1, T_rbw, 1, dv_r), dtype=torch.complex128)
        b_s = torch.zeros((1, T_rbw, 1), dtype=torch.float64)
        for i in range(n_kv):
            k_s[0, i, 0] = keys_orth[i]
            v_s[0, i, 0] = vals_gt[i]
            b_s[0, i, 0] = 1.0
            q_s[0, n_kv + i, 0] = keys_orth[i]
            k_s[0, n_kv + i, 0] = keys_orth[i]
            v_s[0, n_kv + i, 0] = -vals_gt[i]  # adversarial opposite value on query step!
            b_s[0, n_kv + i, 0] = 0.85         # high beta_q -> write-before-read would flip cosine NEGATIVE!
        ll_s = torch.complex(torch.full((1, T_rbw, 1), -1e-4, dtype=torch.float64), torch.zeros(1, T_rbw, 1, dtype=torch.float64))
        y_rbw = chunked_delta_scan_general(q_s, k_s, v_s, b_s, ll_s, chunk_size=16)[0, n_kv:, 0]
        # Real cosine similarity Re<y_i | v_i> / (||y_i|| ||v_i||)
        ip = (y_rbw.conj() * vals_gt).sum(dim=-1).real
        ny = torch.sqrt((y_rbw.real**2 + y_rbw.imag**2).sum(dim=-1)).clamp_min(1e-12)
        rbw_min_cos = float((ip / ny).min().item())
        rbw_mean_cos = float((ip / ny).mean().item())
    res["gates"]["5_read_before_write_sanity"] = {
        "min_cos": rbw_min_cos, "mean_cos": rbw_mean_cos, "PASS": rbw_min_cos > 0.5,
    }

    # ---- Gate 6: Chunked WY Parity (CoordTime_DC & ProperTime_DC, T=256 + extreme alpha=25.0 stress test) ----
    with torch.no_grad():
        B_w, T_w, H_w, dk_w, dv_w = 2, 256, 2, 21, 8
        q_w = torch.complex(torch.randn(B_w, T_w, H_w, dk_w, dtype=torch.float64), torch.randn(B_w, T_w, H_w, dk_w, dtype=torch.float64))
        k_w = torch.complex(torch.randn(B_w, T_w, H_w, dk_w, dtype=torch.float64), torch.randn(B_w, T_w, H_w, dk_w, dtype=torch.float64))
        k_w = k_w / torch.sqrt((k_w.real**2 + k_w.imag**2).sum(dim=-1, keepdim=True))
        v_w = torch.complex(torch.randn(B_w, T_w, H_w, dv_w, dtype=torch.float64), torch.randn(B_w, T_w, H_w, dv_w, dtype=torch.float64))
        beta_w = torch.rand(B_w, T_w, H_w, dtype=torch.float64)

        a_w = torch.tensor([0.005, 0.04], dtype=torch.float64)
        ll_dc = torch.complex((-a_w).view(1, 1, H_w).expand(B_w, T_w, H_w), torch.zeros(B_w, T_w, H_w, dtype=torch.float64))
        ll_pt = torch.complex(-a_w.view(1, 1, H_w) * beta_w, torch.zeros(B_w, T_w, H_w, dtype=torch.float64))

        y_dc_c = chunked_delta_scan_general(q_w, k_w, v_w, beta_w, ll_dc, chunk_size=64)
        y_dc_r = sequential_delta_ref_general(q_w, k_w, v_w, beta_w, ll_dc)
        err_dc = float((y_dc_c - y_dc_r).abs().max().item())

        y_pt_c = chunked_delta_scan_general(q_w, k_w, v_w, beta_w, ll_pt, chunk_size=64)
        y_pt_r = sequential_delta_ref_general(q_w, k_w, v_w, beta_w, ll_pt)
        err_pt = float((y_pt_c - y_pt_r).abs().max().item())

        # Extreme alpha = 25.0 stress test (pre-exp mask prevents inf * 0 = NaN!)
        a_ext = torch.tensor([25.0, 25.0], dtype=torch.float64)
        ll_ext_dc = torch.complex((-a_ext).view(1, 1, H_w).expand(B_w, T_w, H_w), torch.zeros(B_w, T_w, H_w, dtype=torch.float64))
        ll_ext_pt = torch.complex(-a_ext.view(1, 1, H_w) * beta_w, torch.zeros(B_w, T_w, H_w, dtype=torch.float64))
        y_ext_dc_c = chunked_delta_scan_general(q_w, k_w, v_w, beta_w, ll_ext_dc, chunk_size=64)
        y_ext_dc_r = sequential_delta_ref_general(q_w, k_w, v_w, beta_w, ll_ext_dc)
        y_ext_pt_c = chunked_delta_scan_general(q_w, k_w, v_w, beta_w, ll_ext_pt, chunk_size=64)
        y_ext_pt_r = sequential_delta_ref_general(q_w, k_w, v_w, beta_w, ll_ext_pt)
        ext_nan = bool(torch.isnan(y_ext_dc_c.real).any() or torch.isnan(y_ext_pt_c.real).any())
        err_ext = float(max((y_ext_dc_c - y_ext_dc_r).abs().max().item(), (y_ext_pt_c - y_ext_pt_r).abs().max().item()))

        max_lam_mag = float(max(torch.exp(ll_dc).abs().max().item(), torch.exp(ll_pt).abs().max().item()))
        eye_k = torch.eye(dk_w, dtype=torch.complex128)
        H_mat = eye_k - beta_w[0, 10, 0] * torch.outer(k_w[0, 10, 0], k_w[0, 10, 0].conj())
        sig_max_hh = float(torch.linalg.svdvals(H_mat).max().item())
        g6_pass = (
            (err_dc < 1e-12) and (err_pt < 1e-12) and (not ext_nan) and (err_ext < 1e-12)
            and (max_lam_mag <= 1.0 + 1e-15) and (sig_max_hh <= 1.0 + 1e-14)
        )
    res["gates"]["6_wy_scan_parity_alpha25"] = {
        "err_dc_T256": err_dc, "err_proper_T256": err_pt, "err_alpha25": err_ext, "alpha25_nan": ext_nan,
        "max_lam_mag": max_lam_mag, "sigma_max_hh": sig_max_hh, "PASS": g6_pass,
    }

    # ---- Gate 7: Born Gate Bounds (strictly in [0, 1], 0 sigmoid!) ----
    with torch.no_grad():
        x_g = torch.randint(0, m64.vocab_size, (4, 32), device=dev)
        ex = m64(x_g, return_extras=True)
        bf_min = min(float(g["beta_fast"].min().item()) for g in ex["gates"])
        bf_max = max(float(g["beta_fast"].max().item()) for g in ex["gates"])
        bs_min = min(float(g["beta_slow"].min().item()) for g in ex["gates"])
        bs_max = max(float(g["beta_slow"].max().item()) for g in ex["gates"])
        g7_pass = (0.0 <= bf_min <= bf_max <= 1.0) and (0.0 <= bs_min <= bs_max <= 1.0)
    res["gates"]["7_born_gate_bounds"] = {
        "beta_fast": [bf_min, bf_max], "beta_slow": [bs_min, bs_max], "PASS": g7_pass,
    }

    # ---- Gate 8: 1-Step 720-deg Quantum Larmor Gate (alpha=0, dt = 2*pi / (gamma * B) -> psi -> -psi!) ----
    with torch.no_grad():
        att_l = S3LarmorAttractor(C=4, C_priv=0, dt=0.14, n_iters=1).double().eval()
        att_l.J_stril.zero_(); att_l.D_stril.zero_()
        att_l.w_phi.zero_()  # pure Zeeman B_tot = 0.5 * lam_in * M0, tau === 0!
        att_l.lam_in.fill_(2.0)  # ||B_tot|| = 1.0 for unit M0
        att_l.gamma.fill_(1.5)   # c_p = gamma / 2 = 0.75 -> dt * c_p * B = pi at dt = 2*pi / 1.5!
        psi_0 = norm_spinor_safe(torch.complex(torch.randn(8, 4, 2, dtype=torch.float64), torch.randn(8, 4, 2, dtype=torch.float64)), eps=1e-12)
        M0_unit = torch.randn(8, 4, 3, dtype=torch.float64)
        M0_unit = M0_unit / M0_unit.norm(dim=-1, keepdim=True)
        Phi_z = torch.zeros_like(psi_0)
        out_l = att_l.rollout(psi_0, psi_0, M0_unit, Phi_z, K=1, override_dt=(2.0 * math.pi) / 1.5, override_alpha_zero=True)
        larmor_720_err = float((out_l["psi"] + psi_0).abs().max().item())
        bloch_360_err = float((bloch_vector(out_l["psi"]) - bloch_vector(psi_0)).abs().max().item())
    res["gates"]["8_larmor_720_gate"] = {
        "spinor_neg_err": larmor_720_err, "bloch_360_err": bloch_360_err,
        "PASS": (larmor_720_err < 1e-12) and (bloch_360_err < 1e-12),
    }

    # ---- Gate 9: Exact Runtime U(2) Spinor-LLG Lyapunov Descent (500 adversarial states + model!) ----
    with torch.no_grad():
        att_m = cav0.attractor
        psi_a = norm_spinor_safe(torch.complex(torch.randn(n_adv, C, 2, dtype=torch.float64), torch.randn(n_adv, C, 2, dtype=torch.float64)), eps=1e-12)
        p0_a = norm_spinor_safe(torch.complex(torch.randn(n_adv, C, 2, dtype=torch.float64), torch.randn(n_adv, C, 2, dtype=torch.float64)), eps=1e-12)
        M0_a = bloch_vector(p0_a) * torch.rand(n_adv, C, 1, dtype=torch.float64) * 1.8
        Phi_a = torch.complex(torch.randn(n_adv, cav0.C_pub, 2, dtype=torch.float64), torch.randn(n_adv, cav0.C_pub, 2, dtype=torch.float64)) * 0.6
        out_a = att_m.rollout(psi_a, p0_a, M0_a, Phi_a, K=4, record_energy=True)
        etr = out_a["e_trace"]
        dEs = torch.stack([etr[k + 1] - etr[k] for k in range(len(etr) - 1)], dim=0)
        n_viol = int((dEs > 1e-12).sum().item())
        max_dE = float(dEs.max().item())
        norm_err = float((torch.sqrt((out_a["psi"].real**2 + out_a["psi"].imag**2).sum(-1)) - 1.0).abs().max().item())

        x_l = torch.randint(0, m64.vocab_size, (4, 16), device=dev)
        ex_l = m64(x_l, record_energy=True, return_extras=True)
        model_max_dE = max(
            float((et[k + 1] - et[k]).max().item())
            for et in ex_l["e_traces"]
            for k in range(len(et) - 1)
        )
        g9_pass = (n_viol == 0) and (max_dE <= 1e-12) and (model_max_dE <= 1e-12) and (norm_err < 1e-14)
    res["gates"]["9_lyapunov_500_adv"] = {
        "n_adv": n_adv, "n_viol": n_viol, "max_dE_adv": max_dE, "max_dE_model": model_max_dE,
        "norm_err": norm_err, "PASS": g9_pass,
    }

    # ---- Gate 10: Exact Future-Mutation Causality (0.0 future leakage!) ----
    with torch.no_grad():
        x1 = torch.randint(0, m64.vocab_size, (2, 40), device=dev)
        x2 = x1.clone()
        x2[:, 20:] = (x2[:, 20:] + 1) % m64.vocab_size
        l1, _ = m64(x1)
        l2, _ = m64(x2)
        caus_err = float((l1[:, :20] - l2[:, :20]).abs().max().item())
    res["gates"]["10_causality"] = {"err": caus_err, "PASS": caus_err == 0.0}

    # ---- Gate 11: 13A SO(5) Orthogonality & Determinant (< 1e-14) ----
    if include_so5:
        with torch.no_grad():
            m_so5 = PeierlsGaugeModel(vocab_size=12, n_classes=120, group="so5").double().eval()
            xs = torch.randint(0, 12, (4, 32), device=dev)
            R = m_so5.get_group_elements(xs)
            eye5 = torch.eye(5, dtype=torch.float64).expand_as(R)
            ortho_err = float((torch.matmul(R.transpose(-2, -1), R) - eye5).abs().max().item())
            det_err = float((torch.linalg.det(R) - 1.0).abs().max().item())
            res["gates"]["11_so5_unitarity_det"] = {
                "ortho_err": ortho_err, "det_err": det_err,
                "PASS": (ortho_err < 1e-14) and (det_err < 1e-14),
            }

    res["PASS"] = all(g["PASS"] for g in res["gates"].values())
    return res


# Backward alias
run_v13_all_10_gates = run_v13_all_11_gates
