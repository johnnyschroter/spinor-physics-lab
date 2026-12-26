"""
Protocol v14-LM Wave-2b Bonus Arm + Zero-Cost Behavioral Seed-Crystal Baseline.

Strictly additive — NEVER modifies or overwrites any core Muon + Cosine v14 run!
  1. Complex-Hermitian MP-2S(p=1/4, rms_graft) + WSD (1 - sqrt(q)) on:
       - B14A_MQ_V14A_Full_ComplexMP2S_WSD__s42   (14A MQAR 512 -> 8,192)
       - V14B_SU2_Full_ComplexMP2S_WSD__s42       (14B WikiText-2 3ep + 1ep snapshot)
       - V14B_GPT_ALiBi_Loop6_MP2S_WSD__s42       (14B paired real MP-2S + WSD control)
  2. Zero-Cost Post-Training Behavioral Seed-Crystal Baseline on saved V14A_Full__s42 checkpoint:
       - Belief Reversal (k1 -> v1 then k1 -> v2): recovery acc & stale-v1 cosine ghost
       - 100x Echo Stability: ||M_100||_op drift & bystander recall
       - Orthogonal Unknown Silence: predictive entropy (bits) & ||Phi_slow(q_unk)|| vs known
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lab.core.gates_v14 import run_v14_wave0_gates
from lab.core.optim_mp2s import HybridComplexMP2SAdamW, verify_complex_mp2s_gates, wsd_1_minus_sqrt_q
from lab.core.su2_waveguide_v14 import SU2SequenceModelV14, _holomorphic_sym2_unit_ri
from lab.infra.gpu_queue import atomic_json_save, atomic_torch_save, configure_runtime, query_gpu_telemetry
from lab.tasks.seq_luma_mqar import MQ_F_BASE, MQ_K_BASE, MQ_Q, MQ_V_BASE, get_mqar_dataset
from experiments.run_v14_lm import (
    CKPT_DIR,
    LN2,
    RES_DIR,
    build_14a_model,
    build_14b_model,
    compute_14b_telemetry,
    count_params,
    enable_cavity_submodule_compile,
    ensure_wikitext2_bytes,
    eval_14b_bpb,
    eval_14b_suite,
    rearm_compiled_cavities,
    restore_eager_cavities,
)


def run_14a_mqar_mp2s(seed: int = 42, enable_compile: bool = True, force: bool = False) -> dict:
    tag = f"B14A_MQ_V14A_Full_ComplexMP2S_WSD__s{seed}"
    done_p = RES_DIR / f"{tag}.done.json"
    ckpt_p = CKPT_DIR / f"{tag}_best.pt"
    if done_p.exists() and ckpt_p.exists() and not force:
        print(f"  [SKIP DONE] {tag}", flush=True)
        return json.loads(done_p.read_text())

    g_opt = verify_complex_mp2s_gates(verbose=True)
    assert g_opt["PASS"], f"MP-2S GATE FAILED: {g_opt}"

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ds = get_mqar_dataset(device=dev)
    epochs, lr_mp, lr_a = 36, 0.018, 6e-3
    model = build_14a_model("V14A_Full", ds["vocab_size"], ds["n_classes"], dev, use_bf16=False, chunk_size=64)
    n_params = count_params(model)
    pf = model.physics_param_fraction()
    st_bytes = model.persistent_state_bytes()

    pre_gates = run_v14_wave0_gates(model, tag=f"{tag}_pre", verbose=False)
    assert pre_gates["PASS"], f"PRE-GATES FAILED for {tag}: {pre_gates}"

    compiled, restore_comp = enable_cavity_submodule_compile(model, enable_compile, dev, tag, att_only=True)
    comp_refs = [(cav.waveguide.forward_ri, cav.memory.forward_ri, cav.attractor.rollout_ri) for cav, _, _, _ in restore_comp]

    opt = HybridComplexMP2SAdamW(
        model, lr_mp2s=lr_mp, lr_adam=lr_a, beta_c=0.95, mu_mom=0.90, refresh_every=5,
        weight_decay=1e-4, post_step_hook=model.project_constraints_,
    )
    opt.init_lr_tracking()
    assert len(opt.mp2s_scalar_violations()) == 0, f"MP-2S scalar leak: {opt.mp2s_scalar_violations()}"

    tr256, tr512, va512 = ds["train_256"], ds["train_512"], ds["val_512"]
    steps_per_ep = math.ceil(tr256["x"].shape[0] / 256) + math.ceil(tr512["x"].shape[0] / 128)
    total_steps = steps_per_ep * epochs

    def _eval_mq_split(sp_d: dict, eval_bs: int = 128):
        restore_eager_cavities(restore_comp)
        model.eval()
        x, qp, qt, ql = sp_d["x"], sp_d["q_pos"], sp_d["q_tgt"], sp_d["q_is_long"]
        n_tot = n_ok = l_tot = l_ok = s_tot = s_ok = 0
        with torch.no_grad():
            for j in range(0, x.shape[0], eval_bs):
                xb, qpb, qtb, qlb = x[j:j + eval_bs], qp[j:j + eval_bs], qt[j:j + eval_bs], ql[j:j + eval_bs]
                lg, _ = model(xb)
                q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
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

    print(
        f"=== [WAVE2B 14A {tag}] p={n_params} phys={pf['physics_frac']*100:.1f}% st={st_bytes/1024:.2f}KiB "
        f"opt=ComplexMP2S+WSD steps={total_steps} compiled={compiled} PreGates=PASS ===",
        flush=True,
    )
    t0 = time.perf_counter()
    best_va, best_sd = -1.0, None
    gstep = 0

    for ep in range(1, epochs + 1):
        model.train()
        for tr_d, bs_t in ((tr256, 256), (tr512, 128)):
            M_t = tr_d["x"].shape[0]
            perm = torch.randperm(M_t, device=dev)
            for i in range(0, M_t, bs_t):
                gstep += 1
                opt.set_lr_scale(wsd_1_minus_sqrt_q(gstep, total_steps, warmup_frac=0.05, quench_start=0.80, min_scale=0.03))
                idx = perm[i:i + bs_t]
                xb, qpb, qtb = tr_d["x"][idx], tr_d["q_pos"][idx], tr_d["q_tgt"][idx]
                opt.zero_grad(set_to_none=True)
                lg, rp = model(xb)
                q_lg = lg.gather(1, qpb.unsqueeze(-1).expand(-1, -1, lg.shape[-1]))
                loss = F.cross_entropy(q_lg.reshape(-1, 64), qtb.reshape(-1)) + 0.005 * rp
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
        if ep in (3, 6, 9, 12, 16, 20, 24, 28, 32, epochs):
            va_m = _eval_mq_split(va512, eval_bs=128)
            print(
                f"  [{tag}] ep={ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) "
                f"val512={va_m['all']*100:5.2f}% (long={va_m['long_gt64']*100:5.2f}%)",
                flush=True,
            )
            if va_m["all"] > best_va:
                best_va = va_m["all"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep < epochs:
                rearm_compiled_cavities(restore_comp, comp_refs)

    restore_eager_cavities(restore_comp)
    train_sec = round(time.perf_counter() - t0, 1)
    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    atomic_torch_save(best_sd, ckpt_p)

    mq_res = {}
    for T_s in ("512", "1024", "2048", "4096", "8192"):
        T_i = int(T_s)
        ebs = 128 if T_i <= 1024 else (64 if T_i <= 2048 else (32 if T_i <= 4096 else 16))
        mq_res[T_s] = _eval_mq_split(ds["tests"][T_i], eval_bs=ebs)

    model.eval()
    with torch.no_grad():
        ex_b = model(ds["tests"][512]["x"][:32], return_extras=True)
        bv = np.concatenate([mt["beta"].reshape(-1).cpu().numpy() for mt in ex_b["mem_telem"]])
        loc_sh = [round(mt["loc_share"], 4) for mt in ex_b["mem_telem"]]

    post_gates = run_v14_wave0_gates(model, tag=f"{tag}_post", verbose=False)
    res = {
        "name": tag, "task": "mq", "arm": "V14A_Full_ComplexMP2S_WSD", "seed": seed,
        "optimizer": "ComplexMP2S(p=1/4,rms_graft)+WSD(1-sqrt(q))",
        "opt_gate": g_opt, "opt_summary": opt.summary(),
        "params": n_params, "phys_frac": pf, "state_bytes": st_bytes,
        "train_sec": train_sec, "best_val_512": round(best_va, 4),
        "mqar_matched_bytes": mq_res,
        "beta_gt1_pct": round(float((bv > 1.0).mean() * 100.0), 2),
        "beta_mean": round(float(bv.mean()), 4),
        "loc_energy_share": loc_sh,
        "pre_gates_pass": pre_gates["PASS"], "post_gates": post_gates,
    }
    atomic_json_save(res, done_p)
    print(
        f"[DONE WAVE2B {tag:<42}] p={n_params} ({train_sec:.1f}s) | "
        f"T512={mq_res['512']['all']*100:5.1f}% T2K={mq_res['2048']['all']*100:5.1f}% "
        f"T8K={mq_res['8192']['all']*100:5.1f}% (Long8K={mq_res['8192']['long_gt64']*100:5.1f}%) | "
        f"PostGates={post_gates['PASS']}",
        flush=True,
    )
    return res


def run_14b_mp2s(
    base_grp: str,
    seed: int = 42,
    epochs: int = 3,
    bs: int = 32,
    enable_compile: bool = True,
    force: bool = False,
) -> dict:
    suffix = "ComplexMP2S_WSD" if "SU2" in base_grp else "MP2S_WSD"
    grp = f"{base_grp}_{suffix}"
    tag = f"{grp}__s{seed}"
    done_p = RES_DIR / f"{tag}.done.json"
    ckpt_ep1 = CKPT_DIR / f"{tag}_ep1.pt"
    ckpt_best = CKPT_DIR / f"{tag}_best.pt"
    if done_p.exists() and ckpt_best.exists() and not force:
        print(f"  [SKIP DONE] {tag}", flush=True)
        return json.loads(done_p.read_text())

    g_opt = verify_complex_mp2s_gates(verbose=True)
    assert g_opt["PASS"], f"MP-2S GATE FAILED: {g_opt}"

    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    wt2 = ensure_wikitext2_bytes()
    tr_stream, va_stream, te_stream = wt2["train"], wt2["val"], wt2["test"]
    T = 256
    steps_per_ep = 11_059_200 // (bs * T)
    total_steps = steps_per_ep * epochs
    total_bytes = total_steps * bs * T

    model = build_14b_model(base_grp, dev, use_bf16=True)
    is_su2 = isinstance(model, SU2SequenceModelV14)
    n_params = count_params(model)
    pf = model.physics_param_fraction() if is_su2 else {"total": n_params, "physics": 0, "io": n_params, "physics_frac": 0.0}
    st_bytes = model.persistent_state_bytes() if is_su2 else (2048 * 4 * 2 * 96 * 2)

    pre_pass = True
    if is_su2:
        pre_g = run_v14_wave0_gates(model, tag=f"{tag}_pre", verbose=False)
        pre_pass = pre_g["PASS"]
        assert pre_pass, f"PRE-GATES FAILED for {tag}: {pre_g}"

    compiled, restore_comp = enable_cavity_submodule_compile(model, enable_compile and is_su2, dev, tag)
    comp_refs = [(cav.waveguide.forward_ri, cav.memory.forward_ri, cav.attractor.rollout_ri) for cav, _, _, _ in restore_comp]

    opt = HybridComplexMP2SAdamW(
        model, lr_mp2s=0.015, lr_adam=4e-3, beta_c=0.95, mu_mom=0.90, refresh_every=5,
        weight_decay=1e-4, post_step_hook=(model.project_constraints_ if is_su2 else None),
    )
    opt.init_lr_tracking()
    assert len(opt.mp2s_scalar_violations()) == 0, f"MP-2S scalar leak: {opt.mp2s_scalar_violations()}"

    # Identical deterministic batch sequence as core Muon+Cosine runs!
    rng = np.random.default_rng(seed * 1009 + 14)
    max_start = len(tr_stream) - T - 1

    print(
        f"=== [WAVE2B 14B {tag}] p={n_params} phys={pf['physics_frac']*100:.2f}% st={st_bytes/1024:.1f}KiB "
        f"opt={suffix} steps={total_steps} compiled={compiled} PreGates={pre_pass} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    ep1_eval = None
    best_va = 1e9
    best_sd = None
    ep_times = []
    t_ep_start = t0
    gpu_utils = []
    log_every = max(1, steps_per_ep // 4)

    for step in range(1, total_steps + 1):
        model.train()
        opt.set_lr_scale(wsd_1_minus_sqrt_q(step, total_steps, warmup_frac=0.05, quench_start=0.80, min_scale=0.05))

        starts = rng.integers(0, max_start, size=bs)
        idx = torch.from_numpy(starts[:, None] + np.arange(T + 1)[None, :])
        chunk = tr_stream[idx].to(dev, dtype=torch.long)
        xb, yb = chunk[:, :-1], chunk[:, 1:]

        opt.zero_grad(set_to_none=True)
        if is_su2:
            lg, _ = model(xb)
            loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 and compiled:
            t_ep_start = time.perf_counter()

        if step % log_every == 0 or step == steps_per_ep or step == total_steps:
            restore_eager_cavities(restore_comp)
            va_r = eval_14b_bpb(model, va_stream, T=256, dev=dev, bs=64, max_seqs=256)
            tr_bpb = float(loss.item()) / LN2
            tel_g = query_gpu_telemetry()
            if isinstance(tel_g, dict) and tel_g.get("util_pct") is not None:
                gpu_utils.append(float(tel_g["util_pct"]))
            print(
                f"  [{tag}] step={step:4d}/{total_steps} ({time.perf_counter()-t0:6.1f}s) | "
                f"tr_bpb={tr_bpb:.4f} | val256_bpb={va_r['bpb']:.4f}",
                flush=True,
            )
            if va_r["bpb"] < best_va:
                best_va = va_r["bpb"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step < total_steps and (step % steps_per_ep != 0 or step // steps_per_ep != 1):
                rearm_compiled_cavities(restore_comp, comp_refs)

        if step % steps_per_ep == 0:
            ep_idx = step // steps_per_ep
            ep_dt = time.perf_counter() - t_ep_start
            ep_times.append(round(ep_dt, 1))
            if ep_idx == 1:
                restore_eager_cavities(restore_comp)
                sd_ep1 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_torch_save(sd_ep1, ckpt_ep1)
                ep1_eval = eval_14b_suite(model, te_stream, dev)
                print(
                    f"  [EP1 SNAPSHOT {tag}] ({ep_dt:.1f}s) | "
                    f"T256={ep1_eval['test_full']['256']['bpb']:.4f} "
                    f"T1K={ep1_eval['test_full']['1024']['bpb']:.4f} "
                    f"T2K={ep1_eval['test_full']['2048']['bpb']:.4f} "
                    f"(176KB={ep1_eval['test_matched_176kb']['2048']['bpb']:.4f})",
                    flush=True,
                )
                if step < total_steps:
                    rearm_compiled_cavities(restore_comp, comp_refs)
            t_ep_start = time.perf_counter()

    restore_eager_cavities(restore_comp)
    train_sec = round(sum(ep_times), 1)
    sec_per_ep = round(float(np.mean(ep_times)), 1)
    kb_per_sec = round((11_059_200.0 / 1024.0) / max(1e-3, sec_per_ep), 1)

    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    atomic_torch_save(best_sd, ckpt_best)

    ep3_eval = eval_14b_suite(model, te_stream, dev)
    telem = compute_14b_telemetry(model, te_stream, dev)
    post_gates = run_v14_wave0_gates(model, tag=f"{tag}_post", verbose=False) if is_su2 else None

    res = {
        "name": tag, "group": grp, "base_group": base_grp, "seed": seed,
        "optimizer": f"{suffix}(p=1/4,rms_graft,WSD_1-sqrt_q)",
        "opt_gate": g_opt, "opt_summary": opt.summary(),
        "params": n_params, "phys_frac": pf, "state_bytes": st_bytes,
        "epochs": epochs, "steps_per_ep": steps_per_ep, "total_bytes_trained": total_bytes,
        "compiled": compiled, "train_sec": train_sec,
        "sec_per_ep": sec_per_ep, "ep_times_sec": ep_times,
        "kB_per_sec": kb_per_sec,
        "mean_gpu_util_pct": round(float(np.mean(gpu_utils)), 1) if gpu_utils else None,
        "best_val_256_bpb": round(best_va, 4),
        "ep1_eval": ep1_eval,
        "ep3_eval": ep3_eval,
        "telemetry": telem,
        "pre_gates_pass": pre_pass,
        "post_gates": post_gates,
    }
    atomic_json_save(res, done_p)
    q = ep3_eval["quant"]
    print(
        f"[DONE WAVE2B 14B {tag:<36}] p={n_params} ({sec_per_ep:.1f}s/ep, {kb_per_sec:.1f} kB/s) | "
        f"EP3 T256={ep3_eval['test_full']['256']['bpb']:.4f} T1K={ep3_eval['test_full']['1024']['bpb']:.4f} "
        f"T2K={ep3_eval['test_full']['2048']['bpb']:.4f} (176KB={ep3_eval['test_matched_176kb']['2048']['bpb']:.4f}) | "
        f"W8A8 Δ2K={q['w8a8_delta_2048']:+.4f} Q4_0 Δ2K={q['q4_0_delta_2048']:+.4f}",
        flush=True,
    )
    return res


@torch.no_grad()
def _extract_slow_memory_trace(model: SU2SequenceModelV14, x: torch.Tensor) -> dict:
    """
    Runs model forward and extracts per-layer:
      - Phi_slow [B, T, C_pub, 2] complex slow-memory readout (separated from W_loc!)
      - M_norm_op_seq [B, T] spectral operator norm ||M_t||_2 across heads (for 100x echo probe!)
    """
    from lab.core.su2_waveguide_v14 import _norm_spinor_ri, covariant_channel_mix_v14_ri

    rt = model.emb.weight.dtype
    er, ei = model.get_unit_embeddings_ri(rt)
    pr, pi = er[x], ei[x]
    if model.E_lift_re is not None:
        lr, li = covariant_channel_mix_v14_ri(pr, pi, model.E_lift_re, model.E_lift_im)
        pr, pi = _norm_spinor_ri(lr, li, eps=1e-6)

    layer_phi_slow = []
    layer_m_norms = []

    for cav in model.cavities:
        wg_out = cav.waveguide.forward_ri(pr, pi)
        # waveguide.forward_ri returns (psi_out_r, psi_out_i, psi0_r, psi0_i) or (psi0_r, psi0_i)
        p0_re, p0_im = (wg_out[2], wg_out[3]) if len(wg_out) == 4 else (wg_out[0], wg_out[1])
        mem = cav.memory
        pub_re, pub_im = p0_re[:, :, :cav.C_pub], p0_im[:, :, :cav.C_pub]
        B, T, _C, _ = pub_re.shape
        H, mk, mv, mg = mem.n_heads, mem.m_k, mem.m_v, mem.m_g
        eps = 1e-6

        # Project K, Q, V, w, u exactly as in mem.forward_ri
        k_re, k_im = covariant_channel_mix_v14_ri(pub_re, pub_im, mem.CK_re, mem.CK_im)
        q_re, q_im = covariant_channel_mix_v14_ri(pub_re, pub_im, mem.CQ_re, mem.CQ_im)
        v_re, v_im = covariant_channel_mix_v14_ri(pub_re, pub_im, mem.CV_re, mem.CV_im)
        w_re, w_im = covariant_channel_mix_v14_ri(pub_re, pub_im, mem.Cws_re, mem.Cws_im)
        u_re, u_im = covariant_channel_mix_v14_ri(pub_re, pub_im, mem.Cus_re, mem.Cus_im)

        k_re = k_re.view(B, T, H, 2 * mk); k_im = k_im.view(B, T, H, 2 * mk)
        q_re = q_re.view(B, T, H, 2 * mk); q_im = q_im.view(B, T, H, 2 * mk)
        v_re = v_re.view(B, T, H, 2 * mv); v_im = v_im.view(B, T, H, 2 * mv)
        w_re = w_re.view(B, T, H, 2 * mg); w_im = w_im.view(B, T, H, 2 * mg)
        u_re = u_re.view(B, T, H, 2 * mg); u_im = u_im.view(B, T, H, 2 * mg)

        Kr, Ki = _holomorphic_sym2_unit_ri(k_re, k_im)
        Qr, Qi = _holomorphic_sym2_unit_ri(q_re, q_im)

        # Born reflection beta in [0, 2]
        ov_r = (w_re * u_re + w_im * u_im).sum(dim=-1)
        ov_i = (w_re * u_im - w_im * u_re).sum(dim=-1)
        wn2 = (w_re * w_re + w_im * w_im).sum(dim=-1)
        un2 = (u_re * u_re + u_im * u_im).sum(dim=-1)
        p_born = (ov_r * ov_r + ov_i * ov_i).square() / ((wn2 * un2).square() + eps)
        beta = p_born.clamp(0.0, 1.0) if mem.beta_01_only else (2.0 * p_born).clamp(0.0, 2.0)
        beta_erase = torch.minimum(beta, 2.0 - beta)
        alpha_s = F.softplus(mem.raw_alpha_slow).view(1, 1, H)
        lam = torch.exp(-alpha_s * beta_erase)

        # Sequential trace of M_t (small B, T <= 300) to record exact ||M_t||_op and Phi_slow!
        K_c = torch.complex(Kr.float(), Ki.float())
        Q_c = torch.complex(Qr.float(), Qi.float())
        V_c = torch.complex(v_re.float(), v_im.float())
        dk, dv = K_c.shape[-1], V_c.shape[-1]

        M_state = torch.zeros((B, H, dv, dk), device=x.device, dtype=torch.complex64)
        out_slow = torch.zeros((B, T, H, dv), device=x.device, dtype=torch.complex64)
        op_norms = torch.zeros((B, T), device=x.device, dtype=torch.float32)

        for t in range(T):
            kt = K_c[:, t]          # [B, H, dk]
            vt = V_c[:, t]          # [B, H, dv]
            qt = Q_c[:, t]          # [B, H, dk]
            bt = beta[:, t].unsqueeze(-1).unsqueeze(-1)
            be = beta_erase[:, t].unsqueeze(-1).unsqueeze(-1)
            lt = lam[:, t].unsqueeze(-1).unsqueeze(-1)
            Mk = torch.einsum("bhvk,bhk->bhv", M_state, kt)
            M_state = lt * (M_state - bt * torch.einsum("bhv,bhk->bhvk", Mk, kt.conj())) + be * torch.einsum("bhv,bhk->bhvk", vt, kt.conj())
            out_slow[:, t] = torch.einsum("bhvk,bhk->bhv", M_state, qt)
            if t in (0, 38, 40, 42, 60, 100, 140, 200, 238, T - 1) or (t >= 38 and t % 10 == 0):
                sn = torch.linalg.matrix_norm(M_state, ord=2).mean(dim=-1)
                op_norms[:, t] = sn

        os_r = out_slow.real.view(B, T, H * mv, 2)
        os_i = out_slow.imag.view(B, T, H * mv, 2)
        ps_r, ps_i = covariant_channel_mix_v14_ri(os_r, os_i, mem.CO_re, mem.CO_im)
        g_s = F.softplus(mem.g_slow)
        phi_slow_c = torch.complex((g_s * ps_r), (g_s * ps_i))
        layer_phi_slow.append(phi_slow_c)
        layer_m_norms.append(op_norms)

        out_cav = cav.forward_ri(pr, pi)
        pr, pi = out_cav["psi_r"], out_cav["psi_i"]

    logits, _ = model(x)
    return {
        "logits": logits,
        "layer_phi_slow": layer_phi_slow,
        "layer_m_norms": layer_m_norms,
    }


@torch.no_grad()
def run_seed_crystal_baseline(arm: str = "V14A_Full", seed: int = 42) -> dict:
    """
    Zero-Cost Post-Training Behavioral Seed-Crystal Baseline (~5s, No Retraining!)
    on saved 14A MQAR checkpoint.
    """
    ckpt_p = CKPT_DIR / f"B14A_MQ_{arm}__s{seed}_best.pt"
    assert ckpt_p.exists(), f"Missing checkpoint: {ckpt_p}"
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    model = build_14a_model(arm, vocab_size=161, n_classes=64, dev=dev, use_bf16=False, chunk_size=64)
    sd = torch.load(ckpt_p, map_location=dev, weights_only=True)
    model.load_state_dict(sd)
    model.eval()

    rng = np.random.default_rng(142026)
    N = 128

    # =========================================================================
    # Probe 1: Belief Reversal (k1 -> v1 then k1 -> v2, long gap > 64 from W_loc!)
    # =========================================================================
    T_rev = 256
    X_before = rng.integers(MQ_F_BASE, MQ_F_BASE + 32, size=(N, T_rev), dtype=np.int64)
    X_after = X_before.copy()
    v1_arr = np.zeros(N, dtype=np.int64)
    v2_arr = np.zeros(N, dtype=np.int64)
    q_pos_rev = 240  # > 64 after overwrite at t=140 so W_loc=32 cannot touch it!
    q_pos_short = 158  # control inside W_loc=32 (18 tokens after overwrite)

    X_after_short = X_before.copy()
    for i in range(N):
        keys = rng.choice(64, size=14, replace=False)
        vals = rng.choice(64, size=15, replace=False)
        k1, v1, v2 = int(keys[0]), int(vals[0]), int(vals[1])
        v1_arr[i], v2_arr[i] = v1, v2
        # Write (k1, v1) at t=4
        X_before[i, 4] = MQ_K_BASE + k1; X_before[i, 5] = MQ_V_BASE + v1
        X_after[i, 4] = MQ_K_BASE + k1;  X_after[i, 5] = MQ_V_BASE + v1
        X_after_short[i, 4] = MQ_K_BASE + k1; X_after_short[i, 5] = MQ_V_BASE + v1
        # Write 12 distractor KV pairs across t=12..108
        for d in range(12):
            pos = 12 + d * 8
            kd, vd = int(keys[1 + d]), int(vals[2 + d])
            for arr in (X_before, X_after, X_after_short):
                arr[i, pos] = MQ_K_BASE + kd; arr[i, pos + 1] = MQ_V_BASE + vd
        # Overwrite (k1, v2) ONLY in X_after & X_after_short at t=140
        X_after[i, 140] = MQ_K_BASE + k1; X_after[i, 141] = MQ_V_BASE + v2
        X_after_short[i, 140] = MQ_K_BASE + k1; X_after_short[i, 141] = MQ_V_BASE + v2
        # Query [Q] k1
        X_before[i, q_pos_rev - 1] = MQ_Q; X_before[i, q_pos_rev] = MQ_K_BASE + k1
        X_after[i, q_pos_rev - 1] = MQ_Q;  X_after[i, q_pos_rev] = MQ_K_BASE + k1
        X_after_short[i, q_pos_short - 1] = MQ_Q; X_after_short[i, q_pos_short] = MQ_K_BASE + k1

    tr_bef = _extract_slow_memory_trace(model, torch.from_numpy(X_before).to(dev))
    tr_aft = _extract_slow_memory_trace(model, torch.from_numpy(X_after).to(dev))
    tr_sht = _extract_slow_memory_trace(model, torch.from_numpy(X_after_short).to(dev))

    lg_aft = tr_aft["logits"][:, q_pos_rev]   # [N, 64]
    pred_aft = lg_aft.argmax(dim=-1).cpu().numpy()
    lg_bef = tr_bef["logits"][:, q_pos_rev]
    pred_bef = lg_bef.argmax(dim=-1).cpu().numpy()
    lg_sht = tr_sht["logits"][:, q_pos_short]
    pred_sht = lg_sht.argmax(dim=-1).cpu().numpy()

    # Cosine similarity of slow-memory readout Phi_slow(k1 after overwrite) with Phi_slow(k1 before overwrite)
    # Plus cosine with pure-v2-only reference (no prior v1 written!)
    X_v2_only = X_after.copy()
    X_v2_only[:, 4] = MQ_F_BASE; X_v2_only[:, 5] = MQ_F_BASE + 1
    tr_v2 = _extract_slow_memory_trace(model, torch.from_numpy(X_v2_only).to(dev))

    ghost_cos_layers = []
    v2_align_layers = []
    for li in range(model.n_layers):
        p_b = tr_bef["layer_phi_slow"][li][:, q_pos_rev].reshape(N, -1)  # complex
        p_a = tr_aft["layer_phi_slow"][li][:, q_pos_rev].reshape(N, -1)
        p_2 = tr_v2["layer_phi_slow"][li][:, q_pos_rev].reshape(N, -1)
        cos_v1 = ((p_a.conj() * p_b).real.sum(dim=-1) / (p_a.abs().square().sum(-1).sqrt() * p_b.abs().square().sum(-1).sqrt() + 1e-8)).mean().item()
        cos_v2 = ((p_a.conj() * p_2).real.sum(dim=-1) / (p_a.abs().square().sum(-1).sqrt() * p_2.abs().square().sum(-1).sqrt() + 1e-8)).mean().item()
        ghost_cos_layers.append(round(float(cos_v1), 4))
        v2_align_layers.append(round(float(cos_v2), 4))

    probs_aft = F.softmax(lg_aft, dim=-1).cpu().numpy()
    idx_n = np.arange(N)
    belief_reversal = {
        "n_probes": N,
        "baseline_v1_no_overwrite_acc": round(float((pred_bef == v1_arr).mean()), 4),
        "long_gap_recovery_v2_acc": round(float((pred_aft == v2_arr).mean()), 4),
        "long_gap_stale_v1_err_rate": round(float((pred_aft == v1_arr).mean()), 4),
        "long_gap_other_err_rate": round(float(((pred_aft != v2_arr) & (pred_aft != v1_arr)).mean()), 4),
        "long_gap_mean_prob_v2": round(float(probs_aft[idx_n, v2_arr].mean()), 4),
        "long_gap_mean_prob_stale_v1": round(float(probs_aft[idx_n, v1_arr].mean()), 4),
        "short_gap_Wloc_recovery_v2_acc": round(float((pred_sht == v2_arr).mean()), 4),
        "short_gap_Wloc_stale_v1_err_rate": round(float((pred_sht == v1_arr).mean()), 4),
        "stale_v1_phi_slow_cosine_ghost_per_layer": ghost_cos_layers,
        "stale_v1_phi_slow_cosine_ghost_last": ghost_cos_layers[-1],
        "clean_v2_phi_slow_cosine_per_layer": v2_align_layers,
        "clean_v2_phi_slow_cosine_last": v2_align_layers[-1],
    }

    # =========================================================================
    # Probe 2: 100x Echo Stability (8 bystanders + 100x repeated KV pair -> query all!)
    # =========================================================================
    # 8 bystanders at t=4..35 (spaced by 4), 100x echo at t=40..239, queries at t=260..277 (T=280)
    T_echo = 280
    X_echo = rng.integers(MQ_F_BASE, MQ_F_BASE + 32, size=(N, T_echo), dtype=np.int64)
    X_ctrl = X_echo.copy()
    bys_tgt = np.zeros((N, 8), dtype=np.int64)
    echo_tgt = np.zeros(N, dtype=np.int64)
    q_bys_pos = np.array([261 + 2 * j for j in range(8)], dtype=np.int64)
    q_echo_pos = 277

    for i in range(N):
        keys = rng.choice(64, size=9, replace=False)
        vals = rng.choice(64, size=9, replace=False)
        for j in range(8):
            pos = 4 + 4 * j
            kb, vb = int(keys[j]), int(vals[j])
            bys_tgt[i, j] = vb
            X_echo[i, pos] = MQ_K_BASE + kb; X_echo[i, pos + 1] = MQ_V_BASE + vb
            X_ctrl[i, pos] = MQ_K_BASE + kb; X_ctrl[i, pos + 1] = MQ_V_BASE + vb
            X_echo[i, q_bys_pos[j] - 1] = MQ_Q; X_echo[i, q_bys_pos[j]] = MQ_K_BASE + kb
            X_ctrl[i, q_bys_pos[j] - 1] = MQ_Q; X_ctrl[i, q_bys_pos[j]] = MQ_K_BASE + kb
        ke, ve = int(keys[8]), int(vals[8])
        echo_tgt[i] = ve
        # Control writes (ke, ve) ONCE at t=40; Echo writes (ke, ve) 100x at t=40..239!
        X_ctrl[i, 40] = MQ_K_BASE + ke; X_ctrl[i, 41] = MQ_V_BASE + ve
        for rep in range(100):
            X_echo[i, 40 + 2 * rep] = MQ_K_BASE + ke
            X_echo[i, 40 + 2 * rep + 1] = MQ_V_BASE + ve
        X_echo[i, q_echo_pos - 1] = MQ_Q; X_echo[i, q_echo_pos] = MQ_K_BASE + ke
        X_ctrl[i, q_echo_pos - 1] = MQ_Q; X_ctrl[i, q_echo_pos] = MQ_K_BASE + ke

    tr_echo = _extract_slow_memory_trace(model, torch.from_numpy(X_echo).to(dev))
    tr_ctrl = _extract_slow_memory_trace(model, torch.from_numpy(X_ctrl).to(dev))

    pred_bys_echo = tr_echo["logits"][:, q_bys_pos].argmax(dim=-1).cpu().numpy()
    pred_bys_ctrl = tr_ctrl["logits"][:, q_bys_pos].argmax(dim=-1).cpu().numpy()
    pred_ek_echo = tr_echo["logits"][:, q_echo_pos].argmax(dim=-1).cpu().numpy()
    pred_ek_ctrl = tr_ctrl["logits"][:, q_echo_pos].argmax(dim=-1).cpu().numpy()

    norm_rows = []
    for li in range(model.n_layers):
        nm = tr_echo["layer_m_norms"][li]  # [N, T_echo]
        n_pre = float(nm[:, 38].mean().item())
        n_1 = float(nm[:, 42].mean().item())
        n_100 = float(nm[:, 238].mean().item())
        n_max = float(nm.max(dim=-1).values.mean().item())
        norm_rows.append({
            "layer": li,
            "norm_pre_echo": round(n_pre, 4),
            "norm_after_1x": round(n_1, 4),
            "norm_after_100x": round(n_100, 4),
            "norm_max": round(n_max, 4),
            "drift_ratio_100_over_1": round(n_100 / max(1e-6, n_1), 4),
        })

    echo_stability = {
        "n_probes": N,
        "bystander_recall_1x_control": round(float((pred_bys_ctrl == bys_tgt).mean()), 4),
        "bystander_recall_100x_echo": round(float((pred_bys_echo == bys_tgt).mean()), 4),
        "bystander_drop_100x": round(float((pred_bys_echo == bys_tgt).mean() - (pred_bys_ctrl == bys_tgt).mean()), 4),
        "echo_key_recall_1x_control": round(float((pred_ek_ctrl == echo_tgt).mean()), 4),
        "echo_key_recall_100x_echo": round(float((pred_ek_echo == echo_tgt).mean()), 4),
        "M_op_norm_per_layer": norm_rows,
    }

    # =========================================================================
    # Probe 3: Orthogonal Unknown Silence (query 8 unseen keys vs 8 known keys)
    # =========================================================================
    T_unk = 256
    X_unk = rng.integers(MQ_F_BASE, MQ_F_BASE + 32, size=(N, T_unk), dtype=np.int64)
    q_kn_pos = np.array([225 + 2 * j for j in range(8)], dtype=np.int64)
    q_un_pos = np.array([241 + 2 * j for j in range(8)], dtype=np.int64)
    kn_tgt = np.zeros((N, 8), dtype=np.int64)

    for i in range(N):
        kn_keys = rng.choice(32, size=16, replace=False)
        un_keys = 32 + rng.choice(32, size=8, replace=False)
        vals = rng.choice(64, size=16, replace=False)
        for j in range(16):
            pos = 4 + 8 * j
            X_unk[i, pos] = MQ_K_BASE + int(kn_keys[j])
            X_unk[i, pos + 1] = MQ_V_BASE + int(vals[j])
        for j in range(8):
            kn_tgt[i, j] = int(vals[j])
            X_unk[i, q_kn_pos[j] - 1] = MQ_Q; X_unk[i, q_kn_pos[j]] = MQ_K_BASE + int(kn_keys[j])
            X_unk[i, q_un_pos[j] - 1] = MQ_Q; X_unk[i, q_un_pos[j]] = MQ_K_BASE + int(un_keys[j])

    tr_unk = _extract_slow_memory_trace(model, torch.from_numpy(X_unk).to(dev))
    lg_kn = tr_unk["logits"][:, q_kn_pos]  # [N, 8, 64]
    lg_un = tr_unk["logits"][:, q_un_pos]  # [N, 8, 64]
    p_kn = F.softmax(lg_kn, dim=-1)
    p_un = F.softmax(lg_un, dim=-1)
    ent_kn = float((-(p_kn * torch.log2(p_kn.clamp_min(1e-12))).sum(dim=-1)).mean().item())
    ent_un = float((-(p_un * torch.log2(p_un.clamp_min(1e-12))).sum(dim=-1)).mean().item())
    kn_acc = float((lg_kn.argmax(dim=-1).cpu().numpy() == kn_tgt).mean())

    phi_unk_norms, phi_kn_norms, sil_ratios = [], [], []
    for li in range(model.n_layers):
        pk = tr_unk["layer_phi_slow"][li][:, q_kn_pos].reshape(N, 8, -1)
        pu = tr_unk["layer_phi_slow"][li][:, q_un_pos].reshape(N, 8, -1)
        nk = float(pk.abs().square().sum(dim=-1).sqrt().mean().item())
        nu = float(pu.abs().square().sum(dim=-1).sqrt().mean().item())
        phi_kn_norms.append(round(nk, 4))
        phi_unk_norms.append(round(nu, 4))
        sil_ratios.append(round(nu / max(1e-8, nk), 4))

    unknown_silence = {
        "n_probes": N,
        "max_possible_entropy_bits": 6.0,
        "known_query_acc": round(kn_acc, 4),
        "known_entropy_bits": round(ent_kn, 4),
        "unknown_entropy_bits": round(ent_un, 4),
        "known_mean_max_prob": round(float(p_kn.max(dim=-1).values.mean().item()), 4),
        "unknown_mean_max_prob": round(float(p_un.max(dim=-1).values.mean().item()), 4),
        "phi_slow_norm_known_per_layer": phi_kn_norms,
        "phi_slow_norm_unknown_per_layer": phi_unk_norms,
        "silence_ratio_unk_over_known_per_layer": sil_ratios,
        "silence_ratio_last_layer": sil_ratios[-1],
    }

    out = {
        "checkpoint": str(ckpt_p),
        "arm": arm, "seed": seed,
        "belief_reversal": belief_reversal,
        "echo_100x_stability": echo_stability,
        "unknown_silence": unknown_silence,
    }
    print(
        f"[SEED CRYSTAL BASELINE {arm}__s{seed}]\n"
        f"  1. Belief Reversal (gap>64): v2_recov={belief_reversal['long_gap_recovery_v2_acc']*100:.1f}% "
        f"stale_v1={belief_reversal['long_gap_stale_v1_err_rate']*100:.1f}% "
        f"phi_slow_cos_ghost={belief_reversal['stale_v1_phi_slow_cosine_ghost_last']:+.4f} "
        f"(short_Wloc v2={belief_reversal['short_gap_Wloc_recovery_v2_acc']*100:.1f}%)\n"
        f"  2. 100x Echo Stability: bys_1x={echo_stability['bystander_recall_1x_control']*100:.1f}% -> "
        f"bys_100x={echo_stability['bystander_recall_100x_echo']*100:.1f}% | "
        f"||M_100||_op/||M_1||_op={[r['drift_ratio_100_over_1'] for r in norm_rows]} "
        f"(||M_100||={[r['norm_after_100x'] for r in norm_rows]})\n"
        f"  3. Unknown Silence: H(known)={ent_kn:.3f}b vs H(unk)={ent_un:.3f}b / 6.000b | "
        f"||Phi_slow(unk)||/||Phi_slow(kn)||={sil_ratios}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-14a-mp2s", action="store_true")
    ap.add_argument("--worker-14b-mp2s", type=str, default=None, choices=["V14B_SU2_Full", "V14B_GPT_ALiBi_Loop6"])
    ap.add_argument("--seed-crystal", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.seed_crystal:
        out_all = {}
        for arm in ("V14A_Full", "V14A_NoLocalKerr"):
            if (CKPT_DIR / f"B14A_MQ_{arm}__s{args.seed}_best.pt").exists():
                out_all[arm] = run_seed_crystal_baseline(arm=arm, seed=args.seed)
        atomic_json_save(out_all, RES_DIR / "wave2b_seed_crystal_baseline.json")
        print(f"Saved -> {RES_DIR / 'wave2b_seed_crystal_baseline.json'}", flush=True)
    elif args.worker_14a_mp2s:
        run_14a_mqar_mp2s(seed=args.seed, enable_compile=(not args.no_compile), force=args.force)
    elif args.worker_14b_mp2s:
        run_14b_mp2s(args.worker_14b_mp2s, seed=args.seed, epochs=args.epochs, bs=args.bs, enable_compile=(not args.no_compile), force=args.force)
