"""
Probe C (End of Protocol v9, < 3 min Isolated Micro-Lab) — Topological Winding Memory (Q_top in Z).

1D Periodic Complex Ginzburg-Landau (CGL) Ring (L = 16 sites, psi_j in C):
  Free energy: E[psi] = 1/2 sum_j |psi_{j+1} - psi_j|^2 + 1/4 g sum_j (|psi_j|^2 - 1)^2
  Discrete gauge-invariant topological winding number:
      Q_top = (1 / 2 pi) sum_{j=0}^{L-1} atan2(Im(psi_j^* psi_{j+1}), Re(psi_j^* psi_{j+1})) in Z

Two Brutal Falsification Tests:
  1. 10,000-Step Noisy Retention Test:
       Initialize Q_top in {-2, -1, 0, +1, +2} (200 trials each = 1,000 rings batched on GPU),
       evolve 10,000 Langevin steps with continuous thermal noise sigma in {0.02, 0.05, 0.08, 0.12}
       + random zero-mean distractor kicks! Compare exact integer retention vs a matched linear decaying state.
  2. Hostile-Referee Differentiability Test (Learned Phase-Slip Write Gate):
       Train a minimal differentiable write pulse u_write(cmd) (cmd in {-1, 0, +1}) to flip Q_top cleanly
       (0 -> +1, 0 -> -1, +1 -> 0) by nucleating a local phase slip (|psi_j| -> 0), then hold the written
       integer across 1,000 noisy distractor steps! Report honestly whether standard SGD learns the
       topological barrier crossing cleanly or stalls on the barrier.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from lab.infra.gpu_queue import atomic_json_save, configure_runtime


def init_winding_ring(Q: torch.Tensor, L: int = 16) -> torch.Tensor:
    """Initialize exact unit-modulus plane wave psi_j = exp(2 pi i Q j / L) for batch of integers Q (B,)."""
    j = torch.arange(L, device=Q.device, dtype=torch.float32).view(1, L)
    ang = (2.0 * math.pi / float(L)) * Q.float().view(-1, 1) * j
    return torch.complex(torch.cos(ang), torch.sin(ang))


def compute_q_top(psi: torch.Tensor) -> torch.Tensor:
    """Exact gauge-invariant winding number Q_top (differentiable everywhere except |psi_j|=0!)."""
    psi_next = torch.roll(psi, shifts=-1, dims=-1)
    prod = psi.conj() * psi_next
    dphi = torch.atan2(prod.imag, prod.real + 1e-12)
    return dphi.sum(dim=-1) / (2.0 * math.pi)


def cgl_step(psi: torch.Tensor, dt: float = 0.04, g: float = 4.0, u_ext: torch.Tensor | None = None, noise_std: float = 0.0) -> torch.Tensor:
    """Overdamped Langevin / time-dependent CGL step: d(psi)/dt = (psi_{j+1} + psi_{j-1} - 2 psi_j) - g(|psi|^2 - 1) psi + u_ext."""
    lap = torch.roll(psi, -1, dims=-1) + torch.roll(psi, 1, dims=-1) - 2.0 * psi
    amp2 = psi.real * psi.real + psi.imag * psi.imag
    # Clamp amp2 gently for numerical overflow protection only at extreme kicks
    drift = lap - g * (amp2.clamp_max(9.0) - 1.0) * psi
    if u_ext is not None:
        drift = drift + u_ext
    psi_next = psi + dt * drift
    if noise_std > 0.0:
        scale = noise_std * math.sqrt(dt)
        noise = torch.complex(torch.randn_like(psi.real), torch.randn_like(psi.imag)) * scale
        psi_next = psi_next + noise
    return psi_next


@torch.no_grad()
def run_retention_test(device: torch.device, L: int = 16, T_steps: int = 10000, g: float = 4.0) -> dict:
    """Test 1: 10,000-step noisy + distractor-kick retention of Q_top in {-2,-1,0,+1,+2} vs linear decay."""
    q_vals = torch.tensor([-2, -1, 0, 1, 2], device=device)
    Q0 = q_vals.repeat_interleave(200)  # 1,000 rings in parallel!
    B = Q0.shape[0]
    results = {}

    for sigma in (0.02, 0.05, 0.08, 0.12):
        torch.manual_seed(100 + int(sigma * 1000))
        psi = init_winding_ring(Q0, L=L)
        # Matched linear decaying complex state (decay alpha=5e-4 -> exp(-5) over 10k steps)
        lin_state = Q0.float().clone()
        alpha_lin = 5e-4

        for t in range(T_steps):
            # Every 100 steps inject a random zero-mean distractor kick (amplitude 0.15)
            kick = None
            if (t % 100) == 50:
                kr = torch.randn((B, L), device=device)
                ki = torch.randn((B, L), device=device)
                kr = kr - kr.mean(dim=-1, keepdim=True)
                ki = ki - ki.mean(dim=-1, keepdim=True)
                kick = torch.complex(kr, ki) * 0.15
            psi = cgl_step(psi, dt=0.04, g=g, u_ext=kick, noise_std=sigma)
            lin_state = (1.0 - alpha_lin) * lin_state + sigma * math.sqrt(0.04) * torch.randn_like(lin_state)

        q_final = torch.round(compute_q_top(psi)).long()
        exact_acc = float((q_final == Q0).float().mean().item())
        per_q = {str(int(q)): round(float((q_final[Q0 == q] == q).float().mean().item()), 4) for q in (-2, -1, 0, 1, 2)}
        lin_acc = float((torch.round(lin_state).long() == Q0).float().mean().item())
        results[f"sigma_{sigma:.2f}"] = {
            "cgl_exact_retention": round(exact_acc, 4),
            "cgl_per_q": per_q,
            "linear_decay_retention": round(lin_acc, 4),
        }
        print(f"  [Retention 10k steps, σ={sigma:.2f}] CGL Q_top={exact_acc*100:5.1f}% (per-Q={per_q}) | Linear Decay={lin_acc*100:5.1f}%", flush=True)
    return results


class LearnedPhaseSlipWriter(nn.Module):
    """Minimal differentiable complex write pulse u_write(cmd, t, j) over W_steps=24 ticks on L=16 ring."""

    def __init__(self, L: int = 16, W_steps: int = 24):
        super().__init__()
        self.L = L
        self.W_steps = W_steps
        # 3 commands: cmd=-1 (idx 0), cmd=0 (idx 1), cmd=+1 (idx 2) -> direct complex pulse profile (3, W_steps, L)
        self.u_re = nn.Parameter(torch.randn(3, W_steps, L) * 0.25)
        self.u_im = nn.Parameter(torch.randn(3, W_steps, L) * 0.25)
        # Zero-init cmd=0 (no-op) so identity is trivial
        with torch.no_grad():
            self.u_re[1].zero_()
            self.u_im[1].zero_()

    def get_pulse(self, cmd_idx: torch.Tensor) -> torch.Tensor:
        return torch.complex(self.u_re[cmd_idx], self.u_im[cmd_idx])  # (B, W_steps, L)


def run_differentiability_write_test(device: torch.device, L: int = 16, g: float = 4.0) -> dict:
    """
    Test 2 (Hostile-Referee Barrier Crossing):
    Can standard SGD learn a phase-slip write pulse that flips Q_top:
      (Q=0, cmd=+1 -> +1), (Q=0, cmd=-1 -> -1), (Q=+1, cmd=-1 -> 0), (Q=+1, cmd=0 -> +1), (Q=0, cmd=0 -> 0)
    and holds the written integer across 1,000 noisy distractor steps?
    Tests TWO losses honestly:
      (A) Raw Q_top MSE loss directly (tests raw barrier gradient obstruction!)
      (B) Complex target-wave matching surrogate loss during write + raw Q_top test after 1,000 noisy steps!
    """
    cases = [(0, +1, +1), (0, -1, -1), (+1, -1, 0), (+1, 0, +1), (0, 0, 0)]
    q_in = torch.tensor([c[0] for c in cases], device=device)
    cmd_idx = torch.tensor([c[1] + 1 for c in cases], device=device)  # -1->0, 0->1, +1->2
    q_tgt = torch.tensor([c[2] for c in cases], device=device)
    psi_tgt_wave = init_winding_ring(q_tgt, L=L)

    out = {}
    for mode in ("raw_qtop_loss", "complex_surrogate_loss", "josephson_weak_link", "wavefunction_mse_weak_link", "squid_point_junction"):
        torch.manual_seed(42)
        W_steps = 28
        if mode == "squid_point_junction":
            # Physical RF-SQUID: single designated weak-link junction at site j = 0 (breaks Z_L symmetry structurally!).
            # Bulk sites j = 1..L-1 stay at rigid superconducting barrier g = 4.0 with ZERO bulk drive.
            # Controls ONLY: (1) local junction barrier g_0(cmd, t) at j=0, (2) local junction complex pulse u_0(cmd, t) at j=0,
            # (3) gauge-invariant Josephson flux phase bias phi_ext(cmd, t) & coupling strength J_0(cmd, t) across weak link (L-1 <-> 0)!
            # Trained STRICTLY on gauge-invariant link-phase / Q_top objective (ZERO psi_tgt_wave full-wavefunction teacher forcing!).
            u0_re = nn.Parameter(torch.randn(3, W_steps, device=device) * 0.30)
            u0_im = nn.Parameter(torch.randn(3, W_steps, device=device) * 0.30)
            raw_g0 = nn.Parameter(torch.zeros(3, W_steps, device=device))
            raw_J0 = nn.Parameter(torch.zeros(3, W_steps, device=device))
            phi_ext = nn.Parameter(torch.randn(3, W_steps, device=device) * 0.5)
            with torch.no_grad():
                u0_re[1].zero_(); u0_im[1].zero_(); raw_g0[1].fill_(4.0); raw_J0[1].fill_(4.0); phi_ext[1].zero_()
            params = [u0_re, u0_im, raw_g0, raw_J0, phi_ext]
            opt = torch.optim.Adam(params, lr=0.10)

            def _squid_rollout(q_init_t: torch.Tensor, cmd_t: torch.Tensor) -> tuple[torch.Tensor, float]:
                psi = init_winding_ring(q_init_t, L=L)
                min_a = 1e9
                u0 = torch.complex(u0_re[cmd_t], u0_im[cmd_t])          # (B, W_steps)
                g0 = g * torch.sigmoid(raw_g0[cmd_t])                   # (B, W_steps) in (0, g)
                J0 = torch.sigmoid(raw_J0[cmd_t])                       # (B, W_steps) in (0, 1)
                pe = phi_ext[cmd_t]                                     # (B, W_steps)
                for t in range(W_steps):
                    # Standard bulk CGL Laplacian with gauge-covariant Josephson weak link on bond (L-1 <-> 0):
                    #   Link (L-1 -> 0) gets hopping J0 * exp(+i pe); link (0 -> L-1) gets J0 * exp(-i pe)!
                    psi_r = torch.roll(psi, -1, dims=-1)
                    psi_l = torch.roll(psi, 1, dims=-1)
                    lap = psi_r + psi_l - 2.0 * psi
                    e_pos = torch.complex(torch.cos(pe[:, t]), torch.sin(pe[:, t]))
                    e_neg = e_pos.conj()
                    # Replace bond (L-1 <-> 0) contribution at site 0 (left nbr is L-1) and site L-1 (right nbr is 0)
                    d_site0 = (J0[:, t] * e_pos * psi[:, L - 1] - psi[:, L - 1]) - (J0[:, t] - 1.0) * psi[:, 0]
                    d_siteL = (J0[:, t] * e_neg * psi[:, 0] - psi[:, 0]) - (J0[:, t] - 1.0) * psi[:, L - 1]
                    lap_mod = lap.clone()
                    lap_mod[:, 0] = lap[:, 0] + d_site0
                    lap_mod[:, L - 1] = lap[:, L - 1] + d_siteL

                    g_vec = torch.full((psi.shape[0], L), g, device=device)
                    g_vec[:, 0] = g0[:, t]
                    amp2 = psi.real * psi.real + psi.imag * psi.imag
                    drift = lap_mod - g_vec * (amp2.clamp_max(9.0) - 1.0) * psi
                    drift[:, 0] = drift[:, 0] + u0[:, t]
                    psi = psi + 0.05 * drift
                    min_a = min(min_a, float(psi.abs().min().item()))
                return psi, min_a

            for ep in range(1, 501):
                opt.zero_grad()
                psi, _ = _squid_rollout(q_in, cmd_idx)
                for _ in range(12):
                    psi = cgl_step(psi, dt=0.05, g=g, u_ext=None, noise_std=0.0)
                # STRICTLY gauge-invariant link-phase + Q_top loss (ZERO psi_tgt_wave!)
                psi_next = torch.roll(psi, -1, dims=-1)
                prod = psi.conj() * psi_next
                tgt_ang = (2.0 * math.pi / float(L)) * q_tgt.float().view(-1, 1)
                tgt_link = torch.complex(torch.cos(tgt_ang), torch.sin(tgt_ang)).expand_as(prod)
                q_pred = compute_q_top(psi)
                loss = ((prod - tgt_link).abs() ** 2).mean() + 0.25 * ((q_pred - q_tgt.float()) ** 2).mean() + 0.002 * (u0_re ** 2 + u0_im ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()

            with torch.no_grad():
                q_in_ev = q_in.repeat_interleave(50)
                cmd_ev = cmd_idx.repeat_interleave(50)
                q_tgt_ev = q_tgt.repeat_interleave(50)
                psi, min_write_amp = _squid_rollout(q_in_ev, cmd_ev)
                for _ in range(12):
                    psi = cgl_step(psi, dt=0.05, g=g, u_ext=None, noise_std=0.0)
                q_post_write = torch.round(compute_q_top(psi)).long()
                write_acc = float((q_post_write == q_tgt_ev).float().mean().item())
                for t in range(1000):
                    kick = None
                    if (t % 50) == 25:
                        kr = torch.randn_like(psi.real); ki = torch.randn_like(psi.imag)
                        kick = torch.complex(kr - kr.mean(-1, keepdim=True), ki - ki.mean(-1, keepdim=True)) * 0.12
                    psi = cgl_step(psi, dt=0.04, g=g, u_ext=kick, noise_std=0.05)
                q_held = torch.round(compute_q_top(psi)).long()
                hold_acc = float((q_held == q_tgt_ev).float().mean().item())
                per_case = {}
                for ci, (qi, cm, qt) in enumerate(cases):
                    sl = slice(ci * 50, (ci + 1) * 50)
                    per_case[f"Q{qi}_cmd{cm:+d}->Q{qt}"] = round(float((q_held[sl] == q_tgt_ev[sl]).float().mean().item()), 3)
            out[mode] = {
                "write_acc_immediate": round(write_acc, 4),
                "hold_1000_noisy_acc": round(hold_acc, 4),
                "min_write_modulus_phase_slip": round(min_write_amp, 4),
                "per_case": per_case,
            }
            print(f"  [Write Gate {mode:<26}] Immediate={write_acc*100:5.1f}% | Hold1000={hold_acc*100:5.1f}% | min|psi|={min_write_amp:.3f} | {per_case}", flush=True)
            continue

        writer = LearnedPhaseSlipWriter(L=L, W_steps=W_steps).to(device)
        use_wl = mode in ("josephson_weak_link", "wavefunction_mse_weak_link")
        raw_g_mod = nn.Parameter(torch.zeros(3, 28, L, device=device)) if use_wl else None
        params = list(writer.parameters()) + ([raw_g_mod] if raw_g_mod is not None else [])
        opt = torch.optim.Adam(params, lr=0.08 if use_wl else 0.05)

        for ep in range(1, 401):
            opt.zero_grad()
            psi = init_winding_ring(q_in, L=L)
            pulse = writer.get_pulse(cmd_idx)  # (B, W_steps, L)
            g_mod = torch.sigmoid(raw_g_mod[cmd_idx]) if raw_g_mod is not None else None
            min_amp = 1e9
            for t in range(writer.W_steps):
                g_t = (g * g_mod[:, t]) if g_mod is not None else g
                psi = cgl_step(psi, dt=0.05, g=g_t, u_ext=pulse[:, t], noise_std=0.0)
                min_amp = min(min_amp, float(psi.abs().min().item()))
            # Relax 12 free CGL steps at FULL rigid barrier g=4.0 to snap onto quantized attractor!
            for _ in range(12):
                psi = cgl_step(psi, dt=0.05, g=g, u_ext=None, noise_std=0.0)

            q_pred = compute_q_top(psi)
            if mode == "raw_qtop_loss":
                loss = ((q_pred - q_tgt.float()) ** 2).mean() + 0.002 * (pulse.abs() ** 2).mean()
            elif mode == "wavefunction_mse_weak_link":
                loss = ((psi - psi_tgt_wave).abs() ** 2).mean() + 0.002 * (pulse.abs() ** 2).mean()
            else:
                # Gauge-invariant phase-gradient matching (sin/cos of site-to-site phase jump dphi_j == 2 pi Q_tgt / L)
                psi_next = torch.roll(psi, -1, dims=-1)
                prod = psi.conj() * psi_next
                tgt_ang = (2.0 * math.pi / float(L)) * q_tgt.float().view(-1, 1)
                tgt_link = torch.complex(torch.cos(tgt_ang), torch.sin(tgt_ang)).expand_as(prod)
                loss = ((prod - tgt_link).abs() ** 2).mean() + 0.002 * (pulse.abs() ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()

        # Final rigorous test: write + hold across 1,000 noisy distractor steps (50 trials per case = 250 runs!)
        with torch.no_grad():
            q_in_ev = q_in.repeat_interleave(50)
            cmd_ev = cmd_idx.repeat_interleave(50)
            q_tgt_ev = q_tgt.repeat_interleave(50)
            psi = init_winding_ring(q_in_ev, L=L)
            pulse = writer.get_pulse(cmd_ev)
            g_mod_ev = torch.sigmoid(raw_g_mod[cmd_ev]) if raw_g_mod is not None else None
            min_write_amp = 1e9
            for t in range(writer.W_steps):
                g_t = (g * g_mod_ev[:, t]) if g_mod_ev is not None else g
                psi = cgl_step(psi, dt=0.05, g=g_t, u_ext=pulse[:, t], noise_std=0.0)
                min_write_amp = min(min_write_amp, float(psi.abs().min().item()))
            q_post_write = torch.round(compute_q_top(psi)).long()
            write_acc = float((q_post_write == q_tgt_ev).float().mean().item())
            # Hold 1,000 noisy distractor steps (sigma = 0.05)
            for t in range(1000):
                kick = None
                if (t % 50) == 25:
                    kr = torch.randn_like(psi.real); ki = torch.randn_like(psi.imag)
                    kick = torch.complex(kr - kr.mean(-1, keepdim=True), ki - ki.mean(-1, keepdim=True)) * 0.12
                psi = cgl_step(psi, dt=0.04, g=g, u_ext=kick, noise_std=0.05)
            q_held = torch.round(compute_q_top(psi)).long()
            hold_acc = float((q_held == q_tgt_ev).float().mean().item())
            per_case = {}
            for ci, (qi, cm, qt) in enumerate(cases):
                sl = slice(ci * 50, (ci + 1) * 50)
                per_case[f"Q{qi}_cmd{cm:+d}->Q{qt}"] = round(float((q_held[sl] == q_tgt_ev[sl]).float().mean().item()), 3)

        out[mode] = {
            "write_acc_immediate": round(write_acc, 4),
            "hold_1000_noisy_acc": round(hold_acc, 4),
            "min_write_modulus_phase_slip": round(min_write_amp, 4),
            "per_case": per_case,
        }
        print(f"  [Write Gate {mode:<22}] Immediate={write_acc*100:5.1f}% | Hold1000={hold_acc*100:5.1f}% | min|psi|={min_write_amp:.3f} | {per_case}", flush=True)
    return out


def main():
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=False)
    t0 = time.perf_counter()
    print("=== PROBE C: TOPOLOGICAL WINDING MEMORY (1D CGL RING, L=16, Q_top in Z) ===", flush=True)
    ret = run_retention_test(dev)
    wrt = run_differentiability_write_test(dev)
    res = {
        "sec": round(time.perf_counter() - t0, 2),
        "retention_10000_steps": ret,
        "differentiable_write_gate": wrt,
    }
    atomic_json_save(res, "results/v9/probe_9c_topology.json")
    print(f"=== PROBE C COMPLETE in {res['sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
