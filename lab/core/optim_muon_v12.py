"""
Protocol v12 Optimizer — HybridMuonAdamW with:
  1. Zero weight decay on Fisher-Rao channel masses `raw_w` (grand-canonical chemical potential handles mass gauge!).
  2. Post-Newton-Schulz Plasticity & Weight-Decay Masking:
       P_{ab} = sqrt(mu_a * mu_b) applied AFTER newton_schulz_5 to BOTH the update step (O = P * O)
       AND weight decay (p -= lr * wd * P * p) so crystallized physical laws are NEVER eroded!
  3. Exact Optimizer State Inheritance across WFR Channel Mitosis Splits (C_old -> C_new):
       - Muon 2D & structured momentum buffers: unpack to (C, C), duplicate twin row/col scaled by 0.5 on
         (a_±, b) and 0.25 on (a_±, a_±) (0 on (a_+, a_-) for stril/skew), repack!
       - AdamW states: preserve `step` (never reset!), scale twin `exp_avg` by 0.5 and `exp_avg_sq` by 0.25!
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from lab.core.optim_muon import newton_schulz_5


def _expand_1d_opt(t: torch.Tensor, idx_map: list[int], is_twin: list[bool], scale_twin: float) -> torch.Tensor:
    out = t[torch.tensor(idx_map, device=t.device, dtype=torch.long)].clone()
    for new_i, tw in enumerate(is_twin):
        if tw:
            out[new_i] = out[new_i] * scale_twin
    return out


def _expand_col_opt(t: torch.Tensor, idx_map: list[int], is_twin: list[bool], scale_twin: float) -> torch.Tensor:
    """Expand last dim (or dim=1 for (M, C)) according to idx_map."""
    idx = torch.tensor(idx_map, device=t.device, dtype=torch.long)
    out = t.index_select(1, idx).clone()
    for new_i, tw in enumerate(is_twin):
        if tw:
            out[:, new_i] = out[:, new_i] * scale_twin
    return out


def _expand_row_opt(t: torch.Tensor, idx_map: list[int], is_twin: list[bool], scale_twin: float) -> torch.Tensor:
    """Expand dim=0 for (C, F) tensors (e.g. readout weights)."""
    idx = torch.tensor(idx_map, device=t.device, dtype=torch.long)
    out = t.index_select(0, idx).clone()
    for new_i, tw in enumerate(is_twin):
        if tw:
            out[new_i] = out[new_i] * scale_twin
    return out


def _expand_cc_mat(
    M_old: torch.Tensor, idx_map: list[int], is_twin: list[bool], twin_pairs: list[tuple[int, int]], zero_twin_cross: bool
) -> torch.Tensor:
    """Expand (C_old, C_old) momentum buffer: 0.5 on (a_±, b), 0.25 on (a_±, a_±), optional 0 on (a_+, a_-)."""
    idx = torch.tensor(idx_map, device=M_old.device, dtype=torch.long)
    M = M_old.index_select(0, idx).index_select(1, idx).clone()
    sc = torch.ones((len(idx_map),), device=M_old.device, dtype=M_old.dtype)
    for ni, tw in enumerate(is_twin):
        if tw:
            sc[ni] = 0.5
    M = M * (sc.unsqueeze(1) * sc.unsqueeze(0))
    if zero_twin_cross:
        for a_p, a_m in twin_pairs:
            M[a_p, a_m] = 0.0
            M[a_m, a_p] = 0.0
    return M


class HybridMuonAdamWV12:
    """
    Protocol v12 Hybrid Muon + AdamW optimizer supporting:
      - Zero weight decay on `raw_w` (masses controlled solely by grand-canonical mu_chem)
      - Per-channel plasticity vector `mu_chan` (length C) applied POST-Newton-Schulz to BOTH updates & weight decay!
      - Exact momentum & AdamW state inheritance across WFR mitosis splits!
    """

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 0.02,
        momentum: float = 0.95,
        lr_adam: float = 8e-3,
        weight_decay: float = 1e-4,
        nesterov: bool = True,
        post_step_hook: Callable[[], None] | None = None,
    ):
        self.model = model
        self.lr_muon = float(lr_muon)
        self.base_lr_muon = float(lr_muon)
        self.lr_adam = float(lr_adam)
        self.base_lr_adam = float(lr_adam)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.nesterov = bool(nesterov)
        self.post_step_hook = post_step_hook
        self.mu_chan: torch.Tensor | None = None  # optional (C,) plasticity in (0, 1] for single-stage 12A

        self._bind_model(model)

    def _bind_model(self, model: nn.Module) -> None:
        self.model = model
        self.muon_2d: list[tuple[str, nn.Parameter]] = []
        self.muon_struct: list[tuple[str, str, nn.Parameter]] = []
        self.adam_named: list[tuple[str, nn.Parameter, float]] = []  # (name, param, wd)

        adam_wd_params: list[nn.Parameter] = []
        adam_nowd_params: list[nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            is_emb = ("emb" in lname) or ("token" in lname) or ("pos_" in lname)
            is_readout = ("val_weight" in lname) or ("pol_weight" in lname) or ("spin_val_w" in lname) or ("spin_pol_w" in lname) or ("pond_val_w" in lname) or ("pond_pol_w" in lname) or ("val_head" in lname) or ("pol_head" in lname)
            if "j_self_stril" in lname:
                self.muon_struct.append((name, "sym_zero_diag", p))
            elif "j_1r_tril" in lname or "j_2br_tril" in lname:
                self.muon_struct.append((name, "sym", p))
            elif "d_self_stril" in lname:
                self.muon_struct.append((name, "skew", p))
            elif (p.ndim >= 2) and (not is_emb) and (not is_readout) and (min(p.shape[0], p.numel() // p.shape[0]) >= 2):
                self.muon_2d.append((name, p))
            else:
                # Zero weight decay on Fisher-Rao masses `raw_w`!
                wd = 0.0 if ("raw_w" in lname and "raw_w_spec" not in lname) else self.weight_decay
                self.adam_named.append((name, p, wd))
                if wd == 0.0:
                    adam_nowd_params.append(p)
                else:
                    adam_wd_params.append(p)

        groups = []
        if adam_wd_params:
            groups.append({"params": adam_wd_params, "lr": self.lr_adam, "base_lr": self.base_lr_adam, "weight_decay": self.weight_decay})
        if adam_nowd_params:
            groups.append({"params": adam_nowd_params, "lr": self.lr_adam, "base_lr": self.base_lr_adam, "weight_decay": 0.0})

        self.adam = torch.optim.AdamW(groups, lr=self.lr_adam) if groups else None
        self._buf_2d = {n: torch.zeros_like(p) for n, p in self.muon_2d}
        self._buf_struct = {n: torch.zeros_like(p) for n, _, p in self.muon_struct}
        # Track manual AdamW state per named param when plasticity masking is active
        self._adam_step: dict[str, int] = {n: 0 for n, _, _ in self.adam_named}
        self._adam_m: dict[str, torch.Tensor] = {n: torch.zeros_like(p) for n, p, _ in self.adam_named}
        self._adam_v: dict[str, torch.Tensor] = {n: torch.zeros_like(p) for n, p, _ in self.adam_named}

    def set_plasticity(self, mu_chan: torch.Tensor | None) -> None:
        self.mu_chan = mu_chan

    def init_lr_tracking(self) -> None:
        self.base_lr_muon = self.lr_muon
        self.base_lr_adam = self.lr_adam

    def set_lr_scale(self, scale: float) -> None:
        self.lr_muon = self.base_lr_muon * scale
        self.lr_adam = self.base_lr_adam * scale
        if self.adam is not None:
            for g in self.adam.param_groups:
                g["lr"] = self.lr_adam

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p, _ in self.adam_named:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        for _, p in self.muon_2d:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        for _, _, p in self.muon_struct:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def _chan_mask_for_param(self, name: str, p: torch.Tensor) -> torch.Tensor | None:
        """Return plasticity mask P matching p.shape (or None if not channel-indexed)."""
        if self.mu_chan is None:
            return None
        mu = self.mu_chan.to(device=p.device, dtype=p.dtype)
        C = mu.numel()
        C_pub = getattr(getattr(self.model, "stage", None), "C_pub", C)
        ln = name.lower()
        if p.ndim == 1:
            if p.numel() == C and not any(k in ln for k in ("kappa", "tau", "w_spec", "mu_opp", "mu_emp")):
                return mu
            if p.numel() == C_pub and any(k in ln for k in ("src_c", "src_d", "src_e")):
                return mu[:C_pub]
        elif p.ndim == 2:
            if "c_spec" in ln and p.shape[1] == C_pub:
                return torch.sqrt(mu[:C_pub]).unsqueeze(0).expand_as(p)
            if ("eta_wb" in ln) and p.shape[1] == C:
                return torch.sqrt(mu).unsqueeze(0).expand_as(p)
            if ("spin_val_w" in ln or "spin_pol_w" in ln) and p.shape[0] == C:
                return mu.unsqueeze(1).expand_as(p)
        return None

    @torch.no_grad()
    def step(self) -> None:
        # 1. AdamW step (supports exact per-channel plasticity masking on BOTH update AND weight decay!)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for name, p, wd in self.adam_named:
            if p.grad is None:
                continue
            g = p.grad
            self._adam_step[name] += 1
            t = self._adam_step[name]
            m = self._adam_m[name]
            v = self._adam_v[name]
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            bc1 = 1.0 - beta1 ** t
            bc2 = 1.0 - beta2 ** t
            step_dir = (m / bc1) / (torch.sqrt(v / bc2) + eps)

            pmask = self._chan_mask_for_param(name, p)
            if pmask is not None:
                if wd > 0.0:
                    p.addcmul_(pmask, p, value=-self.lr_adam * wd)
                p.addcmul_(pmask, step_dir, value=-self.lr_adam)
            else:
                if wd > 0.0:
                    p.mul_(1.0 - self.lr_adam * wd)
                p.add_(step_dir, alpha=-self.lr_adam)

        # 2. Muon 2D step (plasticity applied POST-Newton-Schulz to BOTH update and weight decay!)
        for name, p in self.muon_2d:
            if p.grad is None:
                continue
            g = p.grad
            buf = self._buf_2d[name]
            buf.mul_(self.momentum).add_(g)
            upd = g.add(buf, alpha=self.momentum) if self.nesterov else buf
            orig_shape = upd.shape
            mat = upd.reshape(orig_shape[0], -1)
            orth = newton_schulz_5(mat, steps=5).reshape(orig_shape)
            scale = math.sqrt(max(1.0, float(mat.size(0)) / float(mat.size(1))))
            pmask = self._chan_mask_for_param(name, p)
            if pmask is not None:
                if self.weight_decay > 0.0:
                    p.addcmul_(pmask, p, value=-self.lr_muon * self.weight_decay)
                p.addcmul_(pmask, orth, value=-self.lr_muon * scale)
            else:
                if self.weight_decay > 0.0:
                    p.mul_(1.0 - self.lr_muon * self.weight_decay)
                p.add_(orth, alpha=-self.lr_muon * scale)

        # 3. Muon Structured (J_self, D_self, J_1r, J_2br) step with POST-NS P_{ab} = sqrt(mu_a * mu_b)!
        mu_sq = torch.sqrt(self.mu_chan) if self.mu_chan is not None else None
        for name, mode, p in self.muon_struct:
            if p.grad is None:
                continue
            g = p.grad
            buf = self._buf_struct[name]
            buf.mul_(self.momentum).add_(g)
            upd = g.add(buf, alpha=self.momentum) if self.nesterov else buf

            L = p.numel()
            if mode == "sym":
                C = int(round((math.sqrt(1 + 8 * L) - 1) / 2))
                rr, cc = torch.tril_indices(C, C, offset=0, device=p.device)
                M = torch.zeros((C, C), device=p.device, dtype=p.dtype)
                M[rr, cc] = upd
                M = 0.5 * (M + M.T)
                O = newton_schulz_5(M, steps=5)
                O = 0.5 * (O + O.T)
            elif mode == "sym_zero_diag":
                C = int(round((1 + math.sqrt(1 + 8 * L)) / 2))
                rr, cc = torch.tril_indices(C, C, offset=-1, device=p.device)
                M = torch.zeros((C, C), device=p.device, dtype=p.dtype)
                M[rr, cc] = upd
                M = M + M.T
                O = newton_schulz_5(M, steps=5)
                O = 0.5 * (O + O.T)
            else:  # skew
                C = int(round((1 + math.sqrt(1 + 8 * L)) / 2))
                rr, cc = torch.tril_indices(C, C, offset=-1, device=p.device)
                M = torch.zeros((C, C), device=p.device, dtype=p.dtype)
                M[rr, cc] = upd
                M = M - M.T
                O = newton_schulz_5(M, steps=5)
                O = 0.5 * (O - O.T)

            if mu_sq is not None and mu_sq.numel() == C:
                ms = mu_sq.to(device=p.device, dtype=p.dtype)
                P_mat = ms.unsqueeze(1) * ms.unsqueeze(0)  # P_{ab} = sqrt(mu_a * mu_b)
                p_vec = P_mat[rr, cc]
                vec = (P_mat * O)[rr, cc]
                if self.weight_decay > 0.0:
                    p.addcmul_(p_vec, p, value=-self.lr_muon * self.weight_decay)
                p.add_(vec, alpha=-self.lr_muon)
            else:
                vec = O[rr, cc]
                if self.weight_decay > 0.0:
                    p.mul_(1.0 - self.lr_muon * self.weight_decay)
                p.add_(vec, alpha=-self.lr_muon)

        if self.post_step_hook is not None:
            self.post_step_hook()

    @torch.no_grad()
    def inherit_after_split(
        self,
        new_model: nn.Module,
        idx_map_all: list[int],
        is_twin_all: list[bool],
        twin_pairs_all: list[tuple[int, int]],
        idx_map_pub: list[int],
        is_twin_pub: list[bool],
        new_mu_chan: torch.Tensor | None = None,
    ) -> None:
        """
        Exact Optimizer State Inheritance across C_old -> C_new WFR Mitosis Split!
          - Structured Muon buffers: unpack to (C_old, C_old), scale (a_±, b) by 0.5 & (a_±, a_±) by 0.25,
            zero (a_+, a_-) for stril/skew, repack into new tril!
          - 2D Muon buffers (C_spec, eta_wb): duplicate twin columns scaled by 0.5!
          - AdamW states: preserve exact `step` (NEVER reset!), scale twin `exp_avg` by 0.5 & `exp_avg_sq` by 0.25!
        """
        old_buf_2d = self._buf_2d
        old_buf_struct = self._buf_struct
        old_step = self._adam_step
        old_m = self._adam_m
        old_v = self._adam_v
        C_old = max(idx_map_all) + 1
        C_pub_old = max(idx_map_pub) + 1 if idx_map_pub else 0

        self._bind_model(new_model)
        self.mu_chan = new_mu_chan

        # Inherit Muon structured buffers
        for name, mode, p in self.muon_struct:
            if name not in old_buf_struct:
                continue
            ob = old_buf_struct[name]
            C_new = len(idx_map_all)
            if mode == "sym":
                rr0, cc0 = torch.tril_indices(C_old, C_old, offset=0, device=p.device)
                M0 = torch.zeros((C_old, C_old), device=p.device, dtype=p.dtype)
                M0[rr0, cc0] = ob; M0[cc0, rr0] = ob
                M1 = _expand_cc_mat(M0, idx_map_all, is_twin_all, twin_pairs_all, zero_twin_cross=False)
                rr1, cc1 = torch.tril_indices(C_new, C_new, offset=0, device=p.device)
                self._buf_struct[name] = M1[rr1, cc1].clone()
            elif mode == "sym_zero_diag":
                rr0, cc0 = torch.tril_indices(C_old, C_old, offset=-1, device=p.device)
                M0 = torch.zeros((C_old, C_old), device=p.device, dtype=p.dtype)
                M0[rr0, cc0] = ob; M0 = M0 + M0.T
                M1 = _expand_cc_mat(M0, idx_map_all, is_twin_all, twin_pairs_all, zero_twin_cross=True)
                rr1, cc1 = torch.tril_indices(C_new, C_new, offset=-1, device=p.device)
                self._buf_struct[name] = M1[rr1, cc1].clone()
            else:  # skew
                rr0, cc0 = torch.tril_indices(C_old, C_old, offset=-1, device=p.device)
                M0 = torch.zeros((C_old, C_old), device=p.device, dtype=p.dtype)
                M0[rr0, cc0] = ob; M0 = M0 - M0.T
                M1 = _expand_cc_mat(M0, idx_map_all, is_twin_all, twin_pairs_all, zero_twin_cross=True)
                rr1, cc1 = torch.tril_indices(C_new, C_new, offset=-1, device=p.device)
                self._buf_struct[name] = M1[rr1, cc1].clone()

        # Inherit Muon 2D buffers
        for name, p in self.muon_2d:
            if name not in old_buf_2d:
                continue
            ob = old_buf_2d[name]
            ln = name.lower()
            if "c_spec" in ln and ob.shape[1] == C_pub_old:
                self._buf_2d[name] = _expand_col_opt(ob, idx_map_pub, is_twin_pub, 0.5)
            elif "eta_wb" in ln and ob.shape[1] == C_old:
                self._buf_2d[name] = _expand_col_opt(ob, idx_map_all, is_twin_all, 0.5)
            elif ob.shape == p.shape:
                self._buf_2d[name] = ob.clone()

        # Inherit AdamW states (step preserved, exp_avg * 0.5, exp_avg_sq * 0.25 on twins!)
        for name, p, _ in self.adam_named:
            if name not in old_m:
                continue
            self._adam_step[name] = old_step[name]
            om, ov = old_m[name], old_v[name]
            ln = name.lower()
            if om.shape == p.shape:
                self._adam_m[name] = om.clone()
                self._adam_v[name] = ov.clone()
            elif om.ndim == 1 and om.numel() == C_old and p.numel() == len(idx_map_all):
                self._adam_m[name] = _expand_1d_opt(om, idx_map_all, is_twin_all, 0.5)
                self._adam_v[name] = _expand_1d_opt(ov, idx_map_all, is_twin_all, 0.25)
            elif om.ndim == 1 and om.numel() == C_pub_old and p.numel() == len(idx_map_pub):
                self._adam_m[name] = _expand_1d_opt(om, idx_map_pub, is_twin_pub, 0.5)
                self._adam_v[name] = _expand_1d_opt(ov, idx_map_pub, is_twin_pub, 0.25)
            elif om.ndim == 2 and ("spin_val_w" in ln or "spin_pol_w" in ln):
                self._adam_m[name] = _expand_row_opt(om, idx_map_all, is_twin_all, 0.5)
                self._adam_v[name] = _expand_row_opt(ov, idx_map_all, is_twin_all, 0.25)
            elif om.ndim == 2 and ("eta_wb" in ln):
                self._adam_m[name] = _expand_col_opt(om, idx_map_all, is_twin_all, 0.5)
                self._adam_v[name] = _expand_col_opt(ov, idx_map_all, is_twin_all, 0.25)
