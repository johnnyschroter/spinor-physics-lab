"""
Benchmark 10A — Exact Order-120 Non-Abelian Group Representation Ladder (`2I` vs `S_5`).

Two order-120 non-Abelian finite groups with sharply separated representation ceilings:
  1. Task 10A-1 (`2I`): Binary Icosahedral Group (|2I| = 120, exact finite subgroup of SU(2), 6 generators).
     Exact theoretical ceilings (for ANY channel count C >= 1):
       - Abelian U(1)^C          : <= 1/120 = 0.83% ([2I, 2I] = 2I, trivial abelianization!)
       - Real 3D SO(3)^C (S^2)   : <= 50.0%         (central -1 in 2I maps to +I in every SO(3) rep!)
       - Pauli SU(2)^C (C^2)     : 100.0%           (faithful 2D spinor rep!)
       - Dirac U(4)^C (C^4)      : 100.0%           (contains SU(2)!)
  2. Task 10A-2 (`s5`): Symmetric Group S_5 (|S_5| = 120, 12 canonical generators).
     Exact theoretical ceilings (for ANY channel count C >= 1):
       - U(1)^C, SO(3)^C, SU(2)^C: <= 2/120 = 1.67% (every S_5 -> SU(2) factors through sgn: S_5 -> {+/-1}!)
       - Dirac U(4)^C / SO(4)^C  : 100.0%           (faithful 4D standard irrep of S_5!)

Deterministic cached `.pt` datasets (100% GPU-resident):
  Train: 32,000 sequences at L_train = 12 (supervise ALL causal prefixes t = 0..11).
  Val:    4,000 sequences at L = 12.
  Tests:  2,000 sequences each at L in {12, 16, 32, 64, 128} (report final-token AND all-pos acc!).
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import torch


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Hamilton quaternion product (w, x, y, z)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _even_perms_4() -> list[tuple[int, int, int, int]]:
    out = []
    for p in itertools.permutations(range(4)):
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
        if inv % 2 == 0:
            out.append(p)
    return out


def _build_2i_generators_and_mul() -> tuple[np.ndarray, np.ndarray]:
    """
    Construct the exact 120 unit quaternions of the Binary Icosahedral Group 2I subset SU(2)
    (vertices of the 600-cell), verify exact group closure & |2I| = 120, and verify that
    our 6 chosen generators generate all 120 elements!
    """
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    inv_phi = 1.0 / phi
    elems = []

    # 1) 8 axis units (+/-1, 0, 0, 0) and permutations
    for pos in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[pos] = s
            elems.append(np.array(v, dtype=np.float64))

    # 2) 16 half-integer units (+/-0.5, +/-0.5, +/-0.5, +/-0.5)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        elems.append(np.array(signs, dtype=np.float64))

    # 3) 96 golden units: even permutations of (+/-phi/2, +/-1/2, +/-1/(2*phi), 0)
    base_vals = (0.5 * phi, 0.5, 0.5 * inv_phi, 0.0)
    for p in _even_perms_4():
        for s0, s1, s2 in itertools.product((-1.0, 1.0), repeat=3):
            vals = (s0 * base_vals[0], s1 * base_vals[1], s2 * base_vals[2], 0.0)
            v = [0.0, 0.0, 0.0, 0.0]
            for idx, target_pos in enumerate(p):
                v[target_pos] = vals[idx]
            elems.append(np.array(v, dtype=np.float64))

    assert len(elems) == 120, f"Expected 120 elements in 2I, got {len(elems)}"
    arr = np.stack(elems, axis=0)  # (120, 4)

    # Quantized lookup key for exact matching to 1e-9
    def _key(q: np.ndarray) -> tuple[int, int, int, int]:
        return tuple(int(round(float(x) * 1e6)) for x in q)

    q2i = {_key(q): idx for idx, q in enumerate(arr)}
    assert len(q2i) == 120, "Duplicate elements found in 2I construction!"

    # Build exact 120 x 120 multiplication table & verify closure
    mul = np.zeros((120, 120), dtype=np.int64)
    for i in range(120):
        for j in range(120):
            prod = _qmul(arr[i], arr[j])
            k = _key(prod)
            assert k in q2i, f"2I closure failed for ({i}, {j})!"
            mul[i, j] = q2i[k]

    # Select 6 canonical generators of 2I (covering central -1, order-4 i, order-6 half-int, order-10 golden, + inverse & identity):
    gen_quats = [
        np.array([1.0, 0.0, 0.0, 0.0]),                             # identity (+1)
        np.array([-1.0, 0.0, 0.0, 0.0]),                            # central -1 (order 2; invisible to SO(3)!)
        np.array([0.0, 1.0, 0.0, 0.0]),                             # i (order 4)
        np.array([0.5, 0.5, 0.5, 0.5]),                             # order 6
        np.array([0.5 * phi, 0.5, 0.5 * inv_phi, 0.0]),             # order 10 golden rotation
        np.array([0.5 * phi, -0.5, 0.5 * inv_phi, 0.0]),            # non-commuting golden generator
    ]
    gen_ids = np.array([q2i[_key(g)] for g in gen_quats], dtype=np.int64)

    # Verify by BFS that these 6 generators generate ALL 120 elements of 2I!
    id_idx = q2i[_key(np.array([1.0, 0.0, 0.0, 0.0]))]
    seen = {id_idx}
    frontier = [id_idx]
    while frontier:
        cur = frontier.pop()
        for g in gen_ids:
            nxt = int(mul[g, cur])
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    assert len(seen) == 120, f"2I generators only reached {len(seen)}/120 elements!"
    return gen_ids, mul


def _build_s5_generators_and_mul() -> tuple[np.ndarray, np.ndarray]:
    perms = list(itertools.permutations(range(5)))
    p2i = {p: idx for idx, p in enumerate(perms)}
    mul = np.zeros((120, 120), dtype=np.int64)
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            comp = tuple(p[q[k]] for k in range(5))
            mul[i, j] = p2i[comp]

    # 12 canonical generators of S_5: identity + all 10 transpositions + 5-cycle
    gens = [(0, 1, 2, 3, 4)]
    for i in range(5):
        for j in range(i + 1, 5):
            g = list(range(5))
            g[i], g[j] = g[j], g[i]
            gens.append(tuple(g))
    gens.append((1, 2, 3, 4, 0))
    gen_ids = np.array([p2i[g] for g in gens], dtype=np.int64)
    return gen_ids, mul


def _gen_group_split(n: int, L: int, gen_ids: np.ndarray, mul: np.ndarray, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    tok = rng.integers(0, len(gen_ids), size=(n, L), dtype=np.int64)
    y = np.zeros((n, L), dtype=np.int64)
    cur = gen_ids[tok[:, 0]].copy()
    y[:, 0] = cur
    for t in range(1, L):
        cur = mul[gen_ids[tok[:, t]], cur]  # exact left-multiplication: g_t * g_{t-1} * ... * g_0
        y[:, t] = cur
    return torch.from_numpy(tok), torch.from_numpy(y)


def get_v10_group_dataset(
    task: str = "2i",
    cache_dir: str = "data/v10_cache",
    device: torch.device = torch.device("cpu"),
    n_train: int = 32000,
    n_val: int = 4000,
    n_test: int = 2000,
) -> dict:
    task_l = task.lower()
    assert task_l in ("2i", "s5"), f"Unknown task: {task}"
    cpath = Path(cache_dir) / f"group_{task_l}_v10.pt"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if cpath.exists():
        raw = torch.load(cpath, map_location="cpu", weights_only=True)
    else:
        if task_l == "2i":
            gen_ids, mul = _build_2i_generators_and_mul()
            s_base = 10100
        else:
            gen_ids, mul = _build_s5_generators_and_mul()
            s_base = 10200
        x_tr, y_tr = _gen_group_split(n_train, 12, gen_ids, mul, seed=s_base + 1)
        x_va, y_va = _gen_group_split(n_val, 12, gen_ids, mul, seed=s_base + 2)
        tests = {L: _gen_group_split(n_test, L, gen_ids, mul, seed=s_base + 10 + L) for L in (12, 16, 32, 64, 128)}
        raw = {
            "task": task_l,
            "vocab_size": int(len(gen_ids)),
            "n_classes": 120,
            "train": (x_tr, y_tr),
            "val": (x_va, y_va),
            "tests": tests,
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
