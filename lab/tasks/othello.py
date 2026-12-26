"""
Othello Task Module (Protocol v8.5):
  - 100% GPU-resident 6x6 (30k D4-dedup) and 8x8 (2k zero-shot) splits
  - Fair Muon + Dropout D4-Equivariant Looped CNN (`D4LoopedCNNMuon`, ~30K params, exact D4/Z2!)
  - Strict K_eval = K_val evaluation + early/midgame (occ <= 24) & margin-stratified metrics
  - Persistent Worldtube Warm-Start Arena wrapper (Probe A2)
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_v5 import load_splits
from run_e7 import OthelloEngine, wilson_ci
from batched_arena import BatchedOthelloAgent, play_othello_match_batched


class D4Conv2d(nn.Module):
    """Exact D4-equivariant 3x3 convolution (center, edge, corner shared kernel weights)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.w_center = nn.Parameter(torch.randn(c_out, c_in) * (0.5 / math.sqrt(c_in)))
        self.w_orth = nn.Parameter(torch.randn(c_out, c_in) * (0.25 / math.sqrt(c_in)))
        self.w_diag = nn.Parameter(torch.randn(c_out, c_in) * (0.25 / math.sqrt(c_in)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Build (c_out, c_in, 3, 3) D4-symmetric kernel
        c, o, d = self.w_center, self.w_orth, self.w_diag
        row0 = torch.stack([d, o, d], dim=-1)
        row1 = torch.stack([o, c, o], dim=-1)
        row2 = torch.stack([d, o, d], dim=-1)
        k = torch.stack([row0, row1, row2], dim=-2)  # (c_out, c_in, 3, 3)
        return F.conv2d(x, k, padding=1)


class D4LoopedCNNMuon(nn.Module):
    """
    Fair Referee Baseline: Exact D4 & Z2 equivariant Looped ResNet/CNN (~30K params)
    upgraded with Dropout (p=0.1) + Muon2D compatibility + matched K=8/10 depth!
    Uses odd/even Z2 channel splitting (zero bias on odd channels -> exact Z2 to 1e-15!).
    """

    def __init__(self, d_half: int = 30, ff_half: int = 52, dropout: float = 0.1):
        super().__init__()
        self.d_half = d_half
        self.dropout = dropout
        # Input: odd=[board, turn], even=[occ, is_edge, is_cor]
        self.in_odd = nn.Linear(2, d_half, bias=False)
        self.in_even = nn.Linear(3, d_half, bias=True)

        self.conv_oo = D4Conv2d(d_half, d_half)
        self.conv_ee = D4Conv2d(d_half, d_half)
        self.gate_eo = nn.Linear(d_half, d_half, bias=True)
        self.gate_oo = nn.Linear(d_half, d_half, bias=False)

        self.ff_o1 = nn.Linear(d_half, ff_half, bias=False)
        self.ff_e1 = nn.Linear(d_half, ff_half, bias=True)
        self.ff_o2 = nn.Linear(ff_half, d_half, bias=False)
        self.ff_e2 = nn.Linear(ff_half, d_half, bias=True)

        self.v_head = nn.Linear(3 * d_half, 1, bias=False)
        self.p_even = nn.Linear(d_half, 1, bias=True)
        self.p_odd = nn.Linear(d_half, 1, bias=False)

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + 1e-6)

    def _step(self, ho: torch.Tensor, he: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ho, he: (B, d_half, L, L)
        no, ne = self._rms(ho), self._rms(he)
        co = self.conv_oo(no)
        ce = self.conv_ee(ne)
        # Equivariant multiplicative gating: odd * even = odd; odd * odd = even!
        ne_p = ne.permute(0, 2, 3, 1)
        no_p = no.permute(0, 2, 3, 1)
        go = torch.sigmoid(self.gate_eo(ne_p)).permute(0, 3, 1, 2)
        ge = (self.gate_oo(no_p) * no_p).permute(0, 3, 1, 2)
        ho = ho + F.dropout(co * go, p=self.dropout, training=self.training)
        he = he + F.dropout(ce + 0.1 * ge, p=self.dropout, training=self.training)

        # Equivariant SwiGLU FFN: silu(even) * odd = odd; silu(even) * even = even!
        no2 = self._rms(ho).permute(0, 2, 3, 1)
        ne2 = self._rms(he).permute(0, 2, 3, 1)
        g_ff = F.silu(self.ff_e1(ne2))
        do = self.ff_o2(F.dropout(g_ff * self.ff_o1(no2), p=self.dropout, training=self.training)).permute(0, 3, 1, 2)
        de = self.ff_e2(F.dropout(g_ff * g_ff, p=self.dropout, training=self.training)).permute(0, 3, 1, 2)
        return ho + 0.25 * do, he + 0.25 * de

    def forward_trajectory(self, board: torch.Tensor, K_max: int = 8, K_readouts=(4, 6, 8), turn: float = 1.0):
        B, L, _ = board.shape
        device, dtype = board.device, board.dtype
        occ = board.abs()
        r = torch.arange(L, device=device)
        on_r = ((r == 0) | (r == L - 1)).to(dtype=dtype).view(1, L, 1).expand(B, L, L)
        on_c = ((r == 0) | (r == L - 1)).to(dtype=dtype).view(1, 1, L).expand(B, L, L)
        is_cor = on_r * on_c
        is_edge = (on_r + on_c - 2.0 * is_cor).clamp(0.0, 1.0)
        is_int = (1.0 - is_cor - is_edge).clamp(0.0, 1.0)
        trn = torch.full_like(board, float(turn))

        x_o = torch.stack([board, trn], dim=-1)
        x_e = torch.stack([occ, is_edge, is_cor], dim=-1)
        ho = self.in_odd(x_o).permute(0, 3, 1, 2)
        he = self.in_even(x_e).permute(0, 3, 1, 2)

        m_int = is_int / is_int.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        m_edge = is_edge / is_edge.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
        m_cor = is_cor / is_cor.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)

        read_set = set(K_readouts)
        outs = {}
        last_res = torch.tensor(0.0, device=device, dtype=dtype)
        for k in range(1, K_max + 1):
            prev_o = ho
            ho, he = self._step(ho, he)
            if k in read_set:
                p_int = (ho * m_int.unsqueeze(1)).sum(dim=(2, 3))
                p_edg = (ho * m_edge.unsqueeze(1)).sum(dim=(2, 3))
                p_cor = (ho * m_cor.unsqueeze(1)).sum(dim=(2, 3))
                v_pred = torch.tanh(self.v_head(torch.cat([p_int, p_edg, p_cor], dim=-1)).squeeze(-1))
                lg = (self.p_even(he.permute(0, 2, 3, 1)) + float(turn) * self.p_odd(ho.permute(0, 2, 3, 1))).squeeze(-1).reshape(B, L * L)
                last_res = (ho - prev_o).pow(2).mean().sqrt()
                outs[k] = {"v": v_pred, "logits": lg, "res_norm": last_res}
        return outs, ho, last_res

    def forward(self, board: torch.Tensor, K: int = 8, turn: float = 1.0):
        outs, _, _ = self.forward_trajectory(board, K_max=K, K_readouts=(K,), turn=turn)
        return outs[K]["v"], outs[K]["logits"]


def load_othello_gpu(device: torch.device) -> tuple[dict, dict, dict, dict]:
    """Load D4-deduplicated 6x6 Train/Val/Test and 8x8 zero-shot test directly onto GPU."""
    _, _, _, _, _, tr, va, t6, t8 = load_splits(device)
    return tr, va, t6, t8


@torch.no_grad()
def eval_othello_full(model: nn.Module, sp: dict, ks=(1, 2, 4, 6, 8, 10, 12, 20), batch_size: int = 512) -> dict:
    model.eval()
    bs, vs, mvs, legs = sp["boards"], sp["values"], sp["move_vals"], sp["legal"]
    M = bs.shape[0]
    K_max = max(ks)
    neg_inf = torch.tensor(-1e9, device=bs.device, dtype=bs.dtype)
    acc = {k: {"sq": 0.0, "sgn": 0, "t1": 0, "t1_tot": 0, "rn": 0.0, "nb": 0} for k in ks}
    for i in range(0, M, batch_size):
        b, v, mv, lg = bs[i:i + batch_size], vs[i:i + batch_size], mvs[i:i + batch_size], legs[i:i + batch_size]
        outs, _, _ = model.forward_trajectory(b, K_max=K_max, K_readouts=ks, turn=1.0)
        mmv = torch.where(lg, mv, neg_inf)
        bmv = mmv.max(dim=-1).values
        is_opt = (mmv >= (bmv[:, None] - 1e-4)) & lg
        has_leg = lg.any(dim=-1)
        for k in ks:
            r = outs[k]
            a = acc[k]
            a["sq"] += ((r["v"] - v) ** 2).sum().item()
            a["sgn"] += ((r["v"] > 0) == (v > 0)).sum().item()
            a["rn"] += float(r["res_norm"].item())
            a["nb"] += 1
            if has_leg.any():
                ml = torch.where(lg[has_leg], r["logits"][has_leg], neg_inf)
                p1 = ml.argmax(dim=-1)
                a["t1"] += is_opt[has_leg].gather(1, p1[:, None]).squeeze(1).sum().item()
                a["t1_tot"] += int(has_leg.sum().item())
    return {
        str(k): {
            "mse": round(acc[k]["sq"] / M, 5),
            "sign_acc": round(acc[k]["sgn"] / M, 4),
            "top1_acc": round(acc[k]["t1"] / max(1, acc[k]["t1_tot"]), 4),
            "res_norm": round(acc[k]["rn"] / max(1, acc[k]["nb"]), 4),
        }
        for k in ks
    }


@torch.no_grad()
def eval_othello_stratified_v85(model: nn.Module, sp: dict, K: int, batch_size: int = 512) -> dict:
    """Margin-stratified (Easy/Med/Hard) + Stage-stratified (early/midgame occ <= 24 vs endgame occ > 24)!"""
    model.eval()
    bs, vs = sp["boards"], sp["values"]
    M = bs.shape[0]
    preds = []
    for i in range(0, M, batch_size):
        v_p, _ = model(bs[i:i + batch_size], K=K, turn=1.0)
        preds.append(v_p)
    vp = torch.cat(preds, dim=0)
    sq = (vp - vs) ** 2
    av = vs.abs()
    occ = bs.abs().sum(dim=(1, 2))
    out = {}
    for label, mask in [
        ("all", torch.ones(M, dtype=torch.bool, device=bs.device)),
        ("easy_gt05", av > 0.5),
        ("med_025_05", (av >= 0.25) & (av <= 0.5)),
        ("hard_lt025", av < 0.25),
        ("early_occ_le24", occ <= 24),
        ("late_occ_gt24", occ > 24),
    ]:
        cnt = int(mask.sum().item())
        out[label] = {
            "n": cnt,
            "mse": round(float(sq[mask].mean().item()), 5) if cnt > 0 else None,
            "sign_acc": round(float(((vp[mask] > 0) == (vs[mask] > 0)).float().mean().item()), 4) if cnt > 0 else None,
        }
    return out


@torch.no_grad()
def play_othello_worldtube_match(
    eng: OthelloEngine,
    hero_model: nn.Module,
    opp: BatchedOthelloAgent,
    openings: list[tuple[int, int]],
    K_hero: int,
    beta_carry: float,
    device: torch.device,
    seed: int = 2026,
) -> dict:
    """
    Probe A2 — Persistent Worldtube Warm-Start Arena on Othello (0-ply policy):
    Carries A_prev* across plies of the same game (beta_carry in {0.0 [cold], 0.5, 1.0})!
    Under canonical color perspective (player-to-move = +1), since the opponent moves between our turns,
    when the same game returns to Hero's turn, canonical player-to-move is STILL Hero (+1) -> no sign flip needed!
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()
    states, hero_turn = [], []
    for P0, O0 in openings:
        states.append((P0, O0)); hero_turn.append(True)
        states.append((P0, O0)); hero_turn.append(False)

    G_tot = len(states)
    # Per-game persistent pond memory (None until first turn!)
    pond_mem: list[torch.Tensor | None] = [None] * G_tot
    active = list(range(G_tot))
    W = D = L_cnt = 0
    disc_sum = 0.0
    hero_evals = 0

    while active:
        h_idx, h_pairs, h_legs = [], [], []
        o_idx, o_pairs, o_legs = [], [], []
        still = []
        for gi in active:
            P, O = states[gi]
            ms = eng.legal_moves_list(P, O)
            if not ms:
                if eng.legal_moves_mask(O, P) == 0:
                    diff = P.bit_count() - O.bit_count()
                    h_diff = diff if hero_turn[gi] else -diff
                    disc_sum += h_diff
                    if h_diff > 0:
                        W += 1
                    elif h_diff < 0:
                        L_cnt += 1
                    else:
                        D += 1
                    continue
                states[gi] = (O, P)
                hero_turn[gi] = not hero_turn[gi]
                still.append(gi)
                continue
            still.append(gi)
            if hero_turn[gi]:
                h_idx.append(gi); h_pairs.append((P, O)); h_legs.append(ms)
            else:
                o_idx.append(gi); o_pairs.append((P, O)); o_legs.append(ms)

        if h_idx:
            bt = eng.boards_to_tensor(h_pairs, device)
            # Build batched init_pond from persistent memory!
            init_p = None
            if beta_carry > 0.0:
                first_mem = next((pond_mem[gi] for gi in h_idx if pond_mem[gi] is not None), None)
                if first_mem is not None:
                    # Shape is (..., 1, N) per game -> concatenate along batch axis (-2)
                    chunks = []
                    for gi in h_idx:
                        if pond_mem[gi] is None:
                            chunks.append(torch.zeros_like(first_mem))
                        else:
                            chunks.append(beta_carry * pond_mem[gi])
                    init_p = torch.cat(chunks, dim=-2)
            _, logits, diag = hero_model(bt, K=K_hero, turn=1.0, return_diag=True, init_pond=init_p)
            hero_evals += len(h_idx)
            A_out = diag["A_state"].detach()
            l_np = logits.detach().cpu().numpy()
            for j, gi in enumerate(h_idx):
                if beta_carry > 0.0:
                    pond_mem[gi] = A_out[..., j:j + 1, :].clone()
                ms = h_legs[j]
                sq = ms[0] if len(ms) == 1 else max(ms, key=lambda s: float(l_np[j, s]))
                P, O = states[gi]
                states[gi] = eng.apply_move(P, O, sq)
                hero_turn[gi] = not hero_turn[gi]

        if o_idx:
            moves = opp.choose_moves_batch(eng, o_pairs, o_legs, rng)
            for gi, sq in zip(o_idx, moves):
                P, O = states[gi]
                states[gi] = eng.apply_move(P, O, sq)
                hero_turn[gi] = not hero_turn[gi]
        active = still

    sec = time.perf_counter() - t0
    n = W + D + L_cnt
    wr = (W + 0.5 * D) / max(1, n)
    lo, hi = wilson_ci(W + 0.5 * D, n)
    return {
        "L": eng.L, "K": K_hero, "beta_carry": beta_carry, "opponent": opp.name,
        "games": n, "W": W, "D": D, "L_cnt": L_cnt,
        "win_rate": round(wr, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "avg_disc_diff": round(disc_sum / max(1, n), 2),
        "sec": round(sec, 2), "boards_per_sec": round(hero_evals / max(1e-6, sec), 1),
    }
