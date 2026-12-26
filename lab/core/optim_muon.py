"""
Shared Muon2D + AdamW1D Optimizer (`HybridMuonAdamW`) with exact physics matrix constraints.

- Applies 5-step Newton-Schulz orthogonalized momentum (Muon) to ALL 2D+ linear/conv/coupling matrices
  (excluding token embeddings, biases, 1D scalars, and readouts), plus symmetric off-diagonal `J_self_stril`
  and skew-symmetric `D_self_stril` matrices (reconstructed to C x C, orthogonalized, and projected back!).
- Automatically enforces `diag(J_self) == 0` via optional post-step constraint hooks.
- Works identically for PurePhysicsBoardV85, PurePhysicsSeqV9, Muon CNNs, and Muon Transformers!
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn


def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Jordan et al. Muon)."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class HybridMuonAdamW:
    """
    Muon on 2D+ coupling/conv/attention matrices (and structured J_self_stril / D_self_stril / K_spin_stril)
    + AdamW on 1D physical scalars, embeddings, and readout vectors.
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
        self.lr_muon = lr_muon
        self.base_lr_muon = lr_muon
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.post_step_hook = post_step_hook

        self.muon_2d: list[tuple[str, nn.Parameter]] = []
        self.muon_struct: list[tuple[str, str, nn.Parameter]] = []  # (name, mode, param)
        self.adam_named: list[tuple[str, nn.Parameter]] = []
        adam_params: list[nn.Parameter] = []

        # Explicit physical scalar / angle / rate protection: NEVER send these to Newton-Schulz Muon!
        _SCALAR_TOKENS = (
            "theta", "omega", "eta", "alpha", "gamma", "c_p", "c_d",
            "lambda_in", "lam_in", "w_phi", "beta_temp", "raw_c_gn", "c_gn",
            "g_fast", "g_slow", "g_loc", "out_bias", "bias",
        )

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            tail = lname.rsplit(".", 1)[-1]
            # Never apply Muon to embeddings, spinor class prototypes, 1D/physical scalars, or readout vectors
            is_emb = ("emb" in lname) or ("token" in lname) or ("pos_" in lname) or ("cls_proto" in lname)
            is_readout = ("val_weight" in lname) or ("pol_weight" in lname) or ("w_out" in lname) or ("head" in lname and p.ndim < 2)
            is_phys_scalar = any(tok in tail for tok in _SCALAR_TOKENS) or (p.ndim < 2)
            if "j_self_stril" in lname or "j_self_tril" in lname or lname.endswith(".j_stril") or lname == "j_stril":
                self.muon_struct.append((name, "sym_zero_diag" if "stril" in lname else "sym", p))
            elif "j_1r_tril" in lname or "j_2br_tril" in lname:
                self.muon_struct.append((name, "sym", p))
            elif "d_self_stril" in lname or "d_self_tril" in lname or lname.endswith(".d_stril") or lname == "d_stril":
                self.muon_struct.append((name, "skew", p))
            elif "k_spin_re_stril" in lname:
                self.muon_struct.append((name, "sym_zero_diag", p))
            elif "k_spin_im_stril" in lname:
                self.muon_struct.append((name, "skew", p))
            elif (p.ndim >= 2) and (not is_emb) and (not is_readout) and (not is_phys_scalar) and (min(p.shape[0], p.numel() // p.shape[0]) >= 2):
                self.muon_2d.append((name, p))
            else:
                self.adam_named.append((name, p))
                adam_params.append(p)

        self.adam = torch.optim.AdamW(adam_params, lr=lr_adam, weight_decay=weight_decay) if adam_params else None
        self.base_lr_adam = lr_adam
        self._buf_2d = {n: torch.zeros_like(p) for n, p in self.muon_2d}
        self._buf_struct = {n: torch.zeros_like(p) for n, _, p in self.muon_struct}

    def muon_scalar_violations(self) -> list[str]:
        """Return any scalar/angle/rate tensor names mistakenly placed in Muon groups (must be []!)."""
        bad_toks = (
            "theta", "omega", "eta", "alpha", "gamma", "c_p", "c_d",
            "lambda_in", "lam_in", "w_phi", "beta_temp", "c_gn", "g_loc", "g_slow", "g_fast",
        )
        bad = []
        for n, p in self.muon_2d:
            tail = n.lower().rsplit(".", 1)[-1]
            if p.ndim < 2 or any(t in tail for t in bad_toks):
                bad.append(n)
        return bad

    def init_lr_tracking(self) -> None:
        self.base_lr_muon = self.lr_muon
        if self.adam is not None:
            for g in self.adam.param_groups:
                g["base_lr"] = g["lr"]

    def set_lr_scale(self, scale: float) -> None:
        self.lr_muon = self.base_lr_muon * scale
        if self.adam is not None:
            for g in self.adam.param_groups:
                g["lr"] = g.get("base_lr", self.base_lr_adam) * scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)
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

    @torch.no_grad()
    def step(self) -> None:
        if self.adam is not None:
            self.adam.step()

        for name, p in self.muon_2d:
            if p.grad is None:
                continue
            g = p.grad
            buf = self._buf_2d[name]
            buf.mul_(self.momentum).add_(g)
            upd = g.add(buf, alpha=self.momentum) if self.nesterov else buf
            # Reshape conv/3D/4D tensors to (out, -1) for Muon orthogonalization
            orig_shape = upd.shape
            mat = upd.reshape(orig_shape[0], -1)
            orth = newton_schulz_5(mat, steps=5).reshape(orig_shape)
            scale = math.sqrt(max(1.0, float(mat.size(0)) / float(mat.size(1))))
            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.lr_muon * self.weight_decay)
            p.add_(orth, alpha=-self.lr_muon * scale)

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
                vec = O[rr, cc]
            elif mode == "sym_zero_diag":
                C = int(round((1 + math.sqrt(1 + 8 * L)) / 2))
                rr, cc = torch.tril_indices(C, C, offset=-1, device=p.device)
                M = torch.zeros((C, C), device=p.device, dtype=p.dtype)
                M[rr, cc] = upd
                M = M + M.T
                O = newton_schulz_5(M, steps=5)
                O = 0.5 * (O + O.T)
                vec = O[rr, cc]
            else:  # skew
                C = int(round((1 + math.sqrt(1 + 8 * L)) / 2))
                rr, cc = torch.tril_indices(C, C, offset=-1, device=p.device)
                M = torch.zeros((C, C), device=p.device, dtype=p.dtype)
                M[rr, cc] = upd
                M = M - M.T
                O = newton_schulz_5(M, steps=5)
                O = 0.5 * (O - O.T)
                vec = O[rr, cc]

            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.lr_muon * self.weight_decay)
            p.add_(vec, alpha=-self.lr_muon)

        if self.post_step_hook is not None:
            self.post_step_hook()
