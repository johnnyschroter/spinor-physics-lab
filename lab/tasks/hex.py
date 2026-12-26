"""
Hex Task Module (Protocol v8.5):
  - 100% GPU-resident E19a (Percolation 5x5/7x7/9x9) & E19b_v8 (Full-Range 5x5 24k -> 7x7 2.5k)
  - Fair Muon + Dropout Hex-Equivariant Looped CNN (`HexLoopedCNNMuon`, ~28K-30K params, exact C2 & Z2xT!)
  - Persistent Worldtube Warm-Start Arena wrapper (Probe A2 on 7x7 Hex)
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_v7_stage2_hex import load_hex_perc_bin, slice_perc, eval_e19a, HexEngine
from run_v8_hex import load_hex_full_bin, slice_hex_full, eval_hex_full
from run_e7 import wilson_ci
from batched_arena import BatchedHexAgent


class HexConv2d(nn.Module):
    """Exact C2 & Z2xTranspose equivariant 6-neighbor honeycomb convolution (center + 6-nbr shared)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.w_center = nn.Parameter(torch.randn(c_out, c_in) * (0.5 / math.sqrt(c_in)))
        self.w_nbr = nn.Parameter(torch.randn(c_out, c_in) * (0.20 / math.sqrt(c_in)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, n = self.w_center, self.w_nbr
        z = torch.zeros_like(c)
        # 6 hex neighbors: (-1,0),(+1,0),(0,-1),(0,+1),(-1,+1),(+1,-1)
        row0 = torch.stack([z, n, n], dim=-1)
        row1 = torch.stack([n, c, n], dim=-1)
        row2 = torch.stack([n, n, z], dim=-1)
        k = torch.stack([row0, row1, row2], dim=-2)
        return F.conv2d(x, k, padding=1)


class HexLoopedCNNMuon(nn.Module):
    """
    Fair Referee Baseline for Hex: Exact C2 & Z2xTranspose equivariant Looped CNN (~28K params)
    upgraded with Dropout (p=0.1) + Muon2D + matched K=8/10 depth!
    """

    def __init__(self, d_half: int = 38, ff_half: int = 68, dropout: float = 0.1):
        super().__init__()
        self.d_half = d_half
        self.dropout = dropout
        # Odd channels: [board, turn, wall_bias] (all flip sign under Z2 x Transpose!)
        # Even channels: [occ, is_edge, is_cor] (all invariant under Z2 x Transpose!)
        self.in_odd = nn.Linear(3, d_half, bias=False)
        self.in_even = nn.Linear(3, d_half, bias=True)

        self.conv_oo = HexConv2d(d_half, d_half)
        self.conv_ee = HexConv2d(d_half, d_half)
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
        no, ne = self._rms(ho), self._rms(he)
        co, ce = self.conv_oo(no), self.conv_ee(ne)
        ne_p, no_p = ne.permute(0, 2, 3, 1), no.permute(0, 2, 3, 1)
        go = torch.sigmoid(self.gate_eo(ne_p)).permute(0, 3, 1, 2)
        ge = (self.gate_oo(no_p) * no_p).permute(0, 3, 1, 2)
        ho = ho + F.dropout(co * go, p=self.dropout, training=self.training)
        he = he + F.dropout(ce + 0.1 * ge, p=self.dropout, training=self.training)

        no2, ne2 = self._rms(ho).permute(0, 2, 3, 1), self._rms(he).permute(0, 2, 3, 1)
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
        wall_bias = on_r - on_c
        trn = torch.full_like(board, float(turn))

        x_o = torch.stack([board, trn, wall_bias], dim=-1)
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
                sc_e = self.p_even(he.permute(0, 2, 3, 1)).squeeze(-1).reshape(B, L * L)
                sc_o = self.p_odd(ho.permute(0, 2, 3, 1)).squeeze(-1).reshape(B, L * L)
                logit_B = sc_e + sc_o
                logit_W = sc_e - sc_o
                lg = sc_e + float(turn) * sc_o
                last_res = (ho - prev_o).pow(2).mean().sqrt()
                outs[k] = {"v": v_pred, "logits": lg, "logit_B": logit_B, "logit_W": logit_W, "res_norm": last_res}
        return outs, ho, last_res

    def forward(self, board: torch.Tensor, K: int = 8, turn: float = 1.0):
        outs, _, _ = self.forward_trajectory(board, K_max=K, K_readouts=(K,), turn=turn)
        return outs[K]["v"], outs[K]["logits"]


@torch.no_grad()
def play_hex_worldtube_match(
    eng: HexEngine,
    hero_model: nn.Module,
    opp: BatchedHexAgent,
    openings: list[list[int]],
    K_hero: int,
    beta_carry: float,
    device: torch.device,
    seed: int = 9100,
    quench_blockade: bool = False,
) -> dict:
    """
    Probe A2 — Persistent Worldtube Warm-Start Arena on Hex (0-ply policy).
    When `quench_blockade=True`, zeros `init_pond` on any square where `board != prev_hero_board`
    and its 6 Hex neighbors (in canonical coordinates) so stale pond flux doesn't sit across newly placed stones.
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()
    L = eng.L
    hex_nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1))
    boards, turns, hero_colors = [], [], []
    for op in openings:
        for hc in (1, -1):
            boards.append(list(op))
            turns.append(1)
            hero_colors.append(hc)

    G_tot = len(boards)
    pond_mem: list[torch.Tensor | None] = [None] * G_tot
    prev_canon: list[np.ndarray | None] = [None] * G_tot
    active = list(range(G_tot))
    W = L_cnt = 0
    hero_evals = 0

    while active:
        h_idx, o_idx = [], []
        for gi in active:
            if turns[gi] == hero_colors[gi]:
                h_idx.append(gi)
            else:
                o_idx.append(gi)

        if h_idx:
            canon = []
            for gi in h_idx:
                arr = np.array(boards[gi], dtype=np.float32).reshape(L, L)
                if turns[gi] == -1:
                    arr = -arr.T.copy()
                canon.append(arr)
            bt = torch.from_numpy(np.stack(canon, axis=0)).to(device)
            init_p = None
            if beta_carry > 0.0:
                first_mem = next((pond_mem[gi] for gi in h_idx if pond_mem[gi] is not None), None)
                if first_mem is not None:
                    chunks = []
                    for arr, gi in zip(canon, h_idx):
                        if pond_mem[gi] is None:
                            chunks.append(torch.zeros_like(first_mem))
                        else:
                            pm = beta_carry * pond_mem[gi]
                            if quench_blockade and prev_canon[gi] is not None:
                                diff = (arr != prev_canon[gi])
                                if diff.any():
                                    mask = np.ones((L, L), dtype=np.float32)
                                    rs, cs = np.nonzero(diff)
                                    for r0, c0 in zip(rs, cs):
                                        mask[r0, c0] = 0.0
                                        for dr, dc in hex_nbrs:
                                            nr, nc = r0 + dr, c0 + dc
                                            if 0 <= nr < L and 0 <= nc < L:
                                                mask[nr, nc] = 0.0
                                    m_t = torch.from_numpy(mask.reshape(-1)).to(device=pm.device, dtype=pm.dtype)
                                    pm = pm * m_t
                            chunks.append(pm)
                    init_p = torch.cat(chunks, dim=-2)
            _, logits, diag = hero_model(bt, K=K_hero, turn=1.0, return_diag=True, init_pond=init_p)
            hero_evals += len(h_idx)
            A_out = diag["A_state"].detach()
            l_np = logits.detach().cpu().numpy().reshape(len(h_idx), L, L)
            for j, (arr, gi) in enumerate(zip(canon, h_idx)):
                if beta_carry > 0.0:
                    pond_mem[gi] = A_out[..., j:j + 1, :].clone()
                    prev_canon[gi] = arr.copy()
                lg = l_np[j].T if turns[gi] == -1 else l_np[j]
                lflat = lg.reshape(-1)
                legal = [sq for sq in range(eng.N) if boards[gi][sq] == 0]
                sq = max(legal, key=lambda s: float(lflat[s]))
                boards[gi][sq] = turns[gi]
                turns[gi] = -turns[gi]

        if o_idx:
            o_moves = opp.choose_moves_batch(eng, [boards[gi] for gi in o_idx], [turns[gi] for gi in o_idx], rng)
            for gi, sq in zip(o_idx, o_moves):
                boards[gi][sq] = turns[gi]
                turns[gi] = -turns[gi]

        still = []
        for gi in active:
            if eng.has_won(boards[gi], 1):
                w = 1
            elif eng.has_won(boards[gi], -1):
                w = -1
            else:
                w = 0
            if w != 0:
                if w == hero_colors[gi]:
                    W += 1
                else:
                    L_cnt += 1
            else:
                still.append(gi)
        active = still

    sec = time.perf_counter() - t0
    n = W + L_cnt
    wr = W / max(1, n)
    lo, hi = wilson_ci(W, n)
    return {
        "L": L, "K": K_hero, "beta_carry": beta_carry, "quench_blockade": quench_blockade,
        "opponent": opp.name, "games": n, "W": W, "L_cnt": L_cnt,
        "win_rate": round(wr, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "sec": round(sec, 2), "boards_per_sec": round(hero_evals / max(1e-6, sec), 1),
    }
