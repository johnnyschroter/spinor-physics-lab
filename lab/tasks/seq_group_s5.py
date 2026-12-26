"""
Benchmark 9A — Non-Abelian Group Composition Datasets (S_5 & Nested Affine a*x + b mod 17).

Deterministic cached `.pt` datasets designed for 100% GPU-resident training:
  - Task 1 (`s5`):    Non-Abelian unsolvable S_5 permutation composition (|S_5| = 120 states!).
                      Input tokens = 12 canonical generators of S_5: identity + all 10 transpositions
                      (i, j) + 5-cycle (0 1 2 3 4). Mixes over ALL 120 distinct states of S_5!
                      Train L = 12 (supervising all causal prefixes t = 0..11);
                      Zero-shot extrapolation test at L = 12, 16, 32, 64 (strict final-token accuracy!).
  - Task 2 (`affine`): Nested non-Abelian affine group x_t = (a_t * x_{t-1} + b_t) mod 17 (17 states!).
                      Input tokens = 16 non-commuting affine generators (a in {2,3,5,7}, b in {0,1,3,7}).
                      Train L = 12 (supervising all causal prefixes t = 0..11);
                      Zero-shot extrapolation test at L = 12, 16, 32, 64!
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import torch


def _build_s5_generators_and_mul() -> tuple[np.ndarray, np.ndarray]:
    perms = list(itertools.permutations(range(5)))
    p2i = {p: idx for idx, p in enumerate(perms)}
    mul = np.zeros((120, 120), dtype=np.int64)
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            comp = tuple(p[q[k]] for k in range(5))
            mul[i, j] = p2i[comp]

    # 12 canonical generators of S_5: identity + all 10 transpositions (i,j) + 5-cycle (1,2,3,4,0)
    gens = [(0, 1, 2, 3, 4)]
    for i in range(5):
        for j in range(i + 1, 5):
            g = list(range(5))
            g[i], g[j] = g[j], g[i]
            gens.append(tuple(g))
    gens.append((1, 2, 3, 4, 0))
    gen_ids = np.array([p2i[g] for g in gens], dtype=np.int64)  # shape (12,)
    return gen_ids, mul


def _gen_s5_split(n: int, L: int, gen_ids: np.ndarray, mul: np.ndarray, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    tok = rng.integers(0, len(gen_ids), size=(n, L), dtype=np.int64)
    y = np.zeros((n, L), dtype=np.int64)
    cur = gen_ids[tok[:, 0]].copy()
    y[:, 0] = cur
    for t in range(1, L):
        cur = mul[gen_ids[tok[:, t]], cur]  # left-multiply by generator g_t
        y[:, t] = cur
    return torch.from_numpy(tok), torch.from_numpy(y)


def _gen_affine_split(n: int, L: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """16 non-commuting affine ops (a in {2,3,5,7}, b in {0,1,3,7}), x_0 = 0, x_t = (a_t * x_{t-1} + b_t) mod 17."""
    a_vals = np.array([2, 3, 5, 7], dtype=np.int64)
    b_vals = np.array([0, 1, 3, 7], dtype=np.int64)
    rng = np.random.default_rng(seed)
    tok = rng.integers(0, 16, size=(n, L), dtype=np.int64)
    a = a_vals[tok // 4]
    b = b_vals[tok % 4]
    y = np.zeros((n, L), dtype=np.int64)
    x_st = np.zeros((n,), dtype=np.int64)
    for t in range(L):
        x_st = (a[:, t] * x_st + b[:, t]) % 17
        y[:, t] = x_st
    return torch.from_numpy(tok), torch.from_numpy(y)


def get_group_dataset(
    task: str = "s5",
    cache_dir: str = "data/v9_cache",
    device: torch.device = torch.device("cpu"),
    n_train: int = 32000,
    n_val: int = 4000,
    n_test: int = 2000,
) -> dict:
    assert task in ("s5", "affine")
    cpath = Path(cache_dir) / f"group_{task}_v9b.pt"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if cpath.exists():
        raw = torch.load(cpath, map_location="cpu", weights_only=True)
    else:
        if task == "s5":
            gen_ids, mul = _build_s5_generators_and_mul()
            x_tr, y_tr = _gen_s5_split(n_train, 12, gen_ids, mul, seed=9001)
            x_va, y_va = _gen_s5_split(n_val, 12, gen_ids, mul, seed=9002)
            tests = {L: _gen_s5_split(n_test, L, gen_ids, mul, seed=9100 + L) for L in (12, 16, 32, 64)}
            vocab_size, n_classes = len(gen_ids), 120
        else:
            x_tr, y_tr = _gen_affine_split(n_train, 12, seed=9201)
            x_va, y_va = _gen_affine_split(n_val, 12, seed=9202)
            tests = {L: _gen_affine_split(n_test, L, seed=9300 + L) for L in (12, 16, 32, 64)}
            vocab_size, n_classes = 16, 17
        raw = {
            "task": task, "vocab_size": vocab_size, "n_classes": n_classes,
            "train": (x_tr, y_tr), "val": (x_va, y_va), "tests": tests,
        }
        torch.save(raw, cpath)

    return {
        "task": raw["task"],
        "vocab_size": raw["vocab_size"],
        "n_classes": raw["n_classes"],
        "train": (raw["train"][0].to(device), raw["train"][1].to(device)),
        "val": (raw["val"][0].to(device), raw["val"][1].to(device)),
        "tests": {L: (xt.to(device), yt.to(device)) for L, (xt, yt) in raw["tests"].items()},
    }
