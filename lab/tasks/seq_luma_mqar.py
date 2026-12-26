"""
Benchmark 9B — Luma/Neri Relational Binding Swap + 256 -> 8,192 MQAR Datasets (100% GPU-Resident).

Task 1 (`luma_neri`):
  - 4-8 entity-value bindings + distractors + explicit SWAP(E_a, E_b) operations + trailing distractors + [QUERY] E_q!
  - Evaluates BOTH:
      (a) Prefix-Swap test: early SWAP(E_a, E_b) separated by >20 distractors flips the queried entity's true value!
      (b) Suffix-Only control: queried entity has no active swap (or bound near query) — clean control!

Task 2 (`mqar`):
  - Multi-Query Associative Recall: 16 distinct (K_i, V_i) pairs embedded in filler sequences of length T,
    followed by 8 queries ([Q] K_q -> V_q), split 50/50 between:
      - Long-Range pairs (distance > 64 -> outside Local Window W=64, requires Tier-2 Bragg M_t!)
      - Local pairs (distance <= 64 -> inside Tier-1 Local Window W=64!)
  - Train at T = 256 & 512; zero-shot evaluate at T = 512, 1024, 2048, 4096, 8192!
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


# ---- Luma/Neri Token IDs (Vocab = 52) ----
# 0..7:   Entities (E0=Luma, E1=Neri, ..., E7)
# 8..15:  Values   (V0..V7)
# 16..47: Distractors (D0..D31)
# 48: [BIND], 49: [SWAP], 50: [QUERY], 51: [PAD]
LN_E_BASE, LN_V_BASE, LN_D_BASE = 0, 8, 16
LN_BIND, LN_SWAP, LN_QUERY, LN_PAD = 48, 49, 50, 51
LN_VOCAB = 52


def _gen_luma_neri_split(n: int, T: int, seed: int, mode: str = "mixed") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (x: [n, T], y_val: [n] in 0..7, is_prefix_swap: [n] bool).
    mode in ("mixed", "prefix_swap", "suffix_only").
    """
    rng = np.random.default_rng(seed)
    X = np.full((n, T), LN_PAD, dtype=np.int64)
    Y = np.zeros((n,), dtype=np.int64)
    is_sw = np.zeros((n,), dtype=np.bool_)

    for i in range(n):
        n_pairs = int(rng.integers(4, 9))
        ents = rng.choice(8, size=n_pairs, replace=False)
        vals = rng.choice(8, size=n_pairs, replace=False)
        state = {int(e): int(v) for e, v in zip(ents, vals)}

        seq = []
        # Initial bindings with 0-2 distractors between them
        for e, v in zip(ents, vals):
            seq.extend([LN_BIND, LN_E_BASE + int(e), LN_V_BASE + int(v)])
            if len(seq) < T - 26 and rng.random() < 0.4:
                seq.append(LN_D_BASE + int(rng.integers(0, 32)))

        # Decide whether this example has an active prefix swap on the queried entity
        if mode == "prefix_swap":
            want_swap = True
        elif mode == "suffix_only":
            want_swap = False
        else:
            want_swap = bool(rng.random() < 0.55)

        if want_swap:
            # Perform 1 or 2 early swaps (before a long distractor gap!)
            n_swaps = int(rng.integers(1, 3))
            swapped_ents = set()
            for _ in range(n_swaps):
                ea, eb = rng.choice(ents, size=2, replace=False)
                ea, eb = int(ea), int(eb)
                seq.extend([LN_SWAP, LN_E_BASE + ea, LN_E_BASE + eb])
                state[ea], state[eb] = state[eb], state[ea]
                swapped_ents.add(ea); swapped_ents.add(eb)
                if len(seq) < T - 18:
                    seq.append(LN_D_BASE + int(rng.integers(0, 32)))
            # Query an entity whose value actually changed from its initial binding!
            changed = [int(e) for e, v0 in zip(ents, vals) if state[int(e)] != int(v0)]
            eq = int(rng.choice(changed)) if changed else int(list(swapped_ents)[0])
            is_sw[i] = True
            # Pad remaining slots before final 2-token query with random distractors
            while len(seq) < T - 2:
                seq.append(LN_D_BASE + int(rng.integers(0, 32)))
            seq = seq[:T - 2] + [LN_QUERY, LN_E_BASE + eq]
        else:
            # Suffix-only control: distractors first, optionally 1 irrelevant swap, and query an unswapped entity
            # (or re-bind the queried entity cleanly in the suffix!)
            eq = int(rng.choice(ents))
            others = [int(e) for e in ents if int(e) != eq]
            if len(others) >= 2 and rng.random() < 0.5:
                ea, eb = rng.choice(others, size=2, replace=False)
                ea, eb = int(ea), int(eb)
                seq.extend([LN_SWAP, LN_E_BASE + ea, LN_E_BASE + eb])
                state[ea], state[eb] = state[eb], state[ea]
            while len(seq) < T - 6:
                seq.append(LN_D_BASE + int(rng.integers(0, 32)))
            # Optional suffix refresh on half of suffix_only controls
            if rng.random() < 0.5 and len(seq) <= T - 5:
                new_v = int(rng.integers(0, 8))
                state[eq] = new_v
                seq.extend([LN_BIND, LN_E_BASE + eq, LN_V_BASE + new_v])
            while len(seq) < T - 2:
                seq.append(LN_D_BASE + int(rng.integers(0, 32)))
            seq = seq[:T - 2] + [LN_QUERY, LN_E_BASE + eq]
            is_sw[i] = False

        X[i] = np.array(seq[:T], dtype=np.int64)
        Y[i] = state[eq]

    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(is_sw)


def get_luma_neri_dataset(
    cache_dir: str = "data/v9_cache",
    device: torch.device = torch.device("cpu"),
    T: int = 64,
    n_train: int = 24000,
    n_val: int = 3000,
    n_test: int = 2000,
) -> dict:
    cpath = Path(cache_dir) / f"luma_neri_T{T}_v9.pt"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if cpath.exists():
        raw = torch.load(cpath, map_location="cpu", weights_only=True)
    else:
        tr = _gen_luma_neri_split(n_train, T, seed=9401, mode="mixed")
        va = _gen_luma_neri_split(n_val, T, seed=9402, mode="mixed")
        te_swap = _gen_luma_neri_split(n_test, T, seed=9403, mode="prefix_swap")
        te_suff = _gen_luma_neri_split(n_test, T, seed=9404, mode="suffix_only")
        raw = {
            "vocab_size": LN_VOCAB, "n_classes": 8, "T": T,
            "train": tr, "val": va, "test_prefix_swap": te_swap, "test_suffix_only": te_suff,
        }
        torch.save(raw, cpath)
    return {
        "vocab_size": raw["vocab_size"], "n_classes": raw["n_classes"], "T": raw["T"],
        "train": tuple(t.to(device) for t in raw["train"]),
        "val": tuple(t.to(device) for t in raw["val"]),
        "test_prefix_swap": tuple(t.to(device) for t in raw["test_prefix_swap"]),
        "test_suffix_only": tuple(t.to(device) for t in raw["test_suffix_only"]),
    }


# ---- MQAR Token IDs (Vocab = 161) ----
# 0..63:    Keys (K0..K63)
# 64..127:  Values (V0..V63)
# 128..159: Filler noise tokens (F0..F31)
# 160:      [Q] Query marker
MQ_K_BASE, MQ_V_BASE, MQ_F_BASE, MQ_Q = 0, 64, 128, 160
MQ_VOCAB = 161


def _gen_mqar_split(n: int, T: int, n_kv: int, n_q: int, seed: int, local_w: int = 64) -> dict:
    """
    Generate MQAR sequences of length T with n_kv distinct (K, V) pairs and n_q queries at the tail!
    Half of the pairs are placed in the LONG-RANGE prefix (distance > local_w from queries),
    and half are placed in the RECENT local window (distance <= local_w from queries).
    Returns dict with x [n, T], q_pos [n, n_q], q_tgt [n, n_q] (in 0..63), q_is_long [n, n_q] bool!
    """
    rng = np.random.default_rng(seed)
    X = rng.integers(MQ_F_BASE, MQ_F_BASE + 32, size=(n, T), dtype=np.int64)
    q_pos = np.zeros((n, n_q), dtype=np.int64)
    q_tgt = np.zeros((n, n_q), dtype=np.int64)
    q_is_long = np.zeros((n, n_q), dtype=np.bool_)

    tail_len = 2 * n_q
    q_start = T - tail_len
    loc_start = max(0, q_start - (local_w - tail_len - 4))
    n_long_kv = n_kv // 2
    n_loc_kv = n_kv - n_long_kv

    # Precompute valid non-overlapping 2-slot positions
    long_slots = np.arange(0, max(2, loc_start - 4), 2)
    loc_slots = np.arange(loc_start, q_start - 2, 2)

    for i in range(n):
        keys = rng.choice(64, size=n_kv, replace=False)
        vals = rng.integers(0, 64, size=n_kv)

        p_long = rng.choice(long_slots, size=min(n_long_kv, len(long_slots)), replace=False)
        p_loc = rng.choice(loc_slots, size=min(n_loc_kv, len(loc_slots)), replace=False)
        pos_all = np.concatenate([p_long, p_loc])
        is_long_kv = np.array([True] * len(p_long) + [False] * len(p_loc))

        for j, pos in enumerate(pos_all):
            X[i, pos] = MQ_K_BASE + keys[j]
            X[i, pos + 1] = MQ_V_BASE + vals[j]

        # Select n_q queries: half long-range, half local!
        long_idx = np.where(is_long_kv)[0]
        loc_idx = np.where(~is_long_kv)[0]
        ql = rng.choice(long_idx, size=min(n_q // 2, len(long_idx)), replace=False)
        qr = rng.choice(loc_idx, size=min(n_q - len(ql), len(loc_idx)), replace=False)
        chosen = np.concatenate([ql, qr])
        rng.shuffle(chosen)

        for qi, kv_i in enumerate(chosen):
            p_q = q_start + 2 * qi
            X[i, p_q] = MQ_Q
            X[i, p_q + 1] = MQ_K_BASE + keys[kv_i]
            q_pos[i, qi] = p_q + 1  # predict value right at the queried key position!
            q_tgt[i, qi] = vals[kv_i]
            q_is_long[i, qi] = (q_pos[i, qi] - (pos_all[kv_i] + 1)) > local_w

    return {
        "x": torch.from_numpy(X),
        "q_pos": torch.from_numpy(q_pos),
        "q_tgt": torch.from_numpy(q_tgt),
        "q_is_long": torch.from_numpy(q_is_long),
    }


def get_mqar_dataset(
    cache_dir: str = "data/v9_cache",
    device: torch.device = torch.device("cpu"),
    n_train: int = 16000,
    n_val: int = 2000,
    n_test: int = 512,
    test_lengths: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192),
) -> dict:
    cpath = Path(cache_dir) / "mqar_v9_8k.pt"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if cpath.exists():
        raw = torch.load(cpath, map_location="cpu", weights_only=True)
    else:
        tr256 = _gen_mqar_split(n_train // 2, 256, n_kv=16, n_q=8, seed=9501)
        tr512 = _gen_mqar_split(n_train // 2, 512, n_kv=16, n_q=8, seed=9502)
        va512 = _gen_mqar_split(n_val, 512, n_kv=16, n_q=8, seed=9503)
        tests = {T: _gen_mqar_split(n_test if T <= 2048 else 256, T, n_kv=16, n_q=8, seed=9600 + T) for T in test_lengths}
        raw = {
            "vocab_size": MQ_VOCAB, "n_classes": 64,
            "train_256": tr256, "train_512": tr512, "val_512": va512, "tests": tests,
        }
        torch.save(raw, cpath)

    def to_dev(d):
        return {k: v.to(device) for k, v in d.items()}

    return {
        "vocab_size": raw["vocab_size"], "n_classes": raw["n_classes"],
        "train_256": to_dev(raw["train_256"]),
        "train_512": to_dev(raw["train_512"]),
        "val_512": to_dev(raw["val_512"]),
        "tests": {T: to_dev(d) for T, d in raw["tests"].items()},
    }
