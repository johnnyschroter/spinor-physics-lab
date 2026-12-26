"""
Part A1 & A2 Local Supplement (8-Core Parallel Apple Silicon CPU — NEVER overwrites results/v85_results.json!):
  1. Hex v8.5 7x7 Arena Supplement (200 color-balanced games, 0-ply & 1-ply at locked K_val):
     - HexE19b_V85_1_MeissnerPair (0.5244 7x7 MSE winner) vs HexE19b_CNN_30k_Muon & HexAB_D2
     - HexE19b_V85_3_ComplexWave (54.88% 7x7 Top-1 winner) vs HexE19b_CNN_30k_Muon & HexAB_D2
  2. Hex Probe A2 Local Blockade-Quench Check (200 games on 7x7 vs HexAB_D2):
     - CleanFix & ComplexWave at beta_carry=0.5, K in {2, 3, 4}: unquenched vs local 1-hop blockade quench
       (plus cold K in {2, 3, 4, 8} reference for exact apples-to-apples delta!).
Saves strictly to results/v85_hex_supplement.json.

Speed Engineering:
  Mac CPU LAPACK on tiny 49x49 batches scales flat above 1 thread, so we shard 1-ply matches
  across 8 independent single-thread workers (`torch.set_num_threads(1)`, `ab_threads=1`) to
  saturate all Apple Silicon performance cores (~8x speedup!).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from lab.infra.gpu_queue import atomic_json_save
from run_e7 import wilson_ci
from run_v7_stage2_hex import HexEngine

# Worker-local model cache (loaded once per worker process!)
_W_MODELS: dict = {}
_W_KVALS: dict = {}
_W_ENG7 = None


def _init_worker():
    global _W_MODELS, _W_KVALS, _W_ENG7
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    from experiments.run_v85 import build_v85_model, CKPT_DIR
    v85 = json.loads(Path("results/v85_results.json").read_text())
    hex_e19b = v85["hex_e19b"]
    dev = torch.device("cpu")
    for nm in (
        "HexE19b_V85_0_CleanFix",
        "HexE19b_V85_1_MeissnerPair",
        "HexE19b_V85_3_ComplexWave",
        "HexE19b_CNN_30k_Muon",
    ):
        m, _ = build_v85_model(nm, dev, compile_cuda=False)
        m.load_state_dict(torch.load(CKPT_DIR / f"{nm}_best.pt", map_location=dev, weights_only=True))
        m.eval()
        _W_MODELS[nm] = m
        _W_KVALS[nm] = int(hex_e19b[nm]["K_val"])
    _W_ENG7 = HexEngine(7)


def _run_a1_shard(task: dict) -> dict:
    from batched_arena import BatchedHexAgent, play_hex_match_batched
    dev = torch.device("cpu")
    hero_nm = task["hero_nm"]
    opp_kind = task["opp_kind"]
    mode = task["mode"]
    hk = _W_KVALS[hero_nm]
    ha = BatchedHexAgent(f"{hero_nm}_{mode}", mode, _W_MODELS[hero_nm], hk, dev)
    if opp_kind == "cnn":
        oa = BatchedHexAgent(f"HexCNN_30k_Muon_{mode}", mode, _W_MODELS["HexE19b_CNN_30k_Muon"], _W_KVALS["HexE19b_CNN_30k_Muon"], dev)
    else:
        oa = BatchedHexAgent("HexAB_D2", "cpp_ab", ab_depth=2, ab_threads=1)
    r = play_hex_match_batched(_W_ENG7, ha, oa, task["openings"], seed=task["seed"])
    return {
        "key": task["key"],
        "hero_model": hero_nm,
        "hero": f"{hero_nm}_{mode}",
        "opponent": oa.name,
        "mode": mode,
        "K_val": hk,
        "W": r["W"],
        "L_cnt": r["L_cnt"],
        "sec": r["sec"],
    }


def _run_a2_job(task: dict) -> dict:
    from batched_arena import BatchedHexAgent
    from lab.tasks.hex import play_hex_worldtube_match
    dev = torch.device("cpu")
    hero_nm = task["hero_nm"]
    oa = BatchedHexAgent("HexAB_D2", "cpp_ab", ab_depth=2, ab_threads=1)
    r = play_hex_worldtube_match(
        _W_ENG7,
        _W_MODELS[hero_nm],
        oa,
        task["openings"],
        task["K_wt"],
        task["beta"],
        dev,
        seed=task["seed"],
        quench_blockade=task["quench"],
    )
    r["hero_model"] = hero_nm
    r["order_idx"] = task["order_idx"]
    return r


def main():
    t0 = time.perf_counter()
    eng7 = HexEngine(7)
    op7 = eng7.generate_openings(100, seed=2033)  # Exact same 100 openings (200 color-balanced games) as v8.5!

    # Build sharded A1 tasks (shard 1-ply into 4 x 25 openings so all 8 cores finish evenly!)
    a1_tasks = []
    a1_order = []
    sd = 9700
    for hero_nm in ("HexE19b_V85_1_MeissnerPair", "HexE19b_V85_3_ComplexWave"):
        for mode in ("0ply", "1ply"):
            for opp_kind in ("cnn", "ab2"):
                key = f"{hero_nm}|{mode}|{opp_kind}"
                a1_order.append(key)
                n_shards = 4 if mode == "1ply" else 1
                chunk = len(op7) // n_shards
                for si in range(n_shards):
                    sd += 1
                    a1_tasks.append({
                        "key": key,
                        "hero_nm": hero_nm,
                        "mode": mode,
                        "opp_kind": opp_kind,
                        "openings": op7[si * chunk:(si + 1) * chunk],
                        "seed": sd,
                    })

    # Build A2 tasks (20 total: 2 models x [cold K=8 + 3 K x (cold, warm_raw, warm_quench)])
    a2_tasks = []
    v85 = json.loads(Path("results/v85_results.json").read_text())
    ord_i = 0
    for hero_nm in ("HexE19b_V85_0_CleanFix", "HexE19b_V85_3_ComplexWave"):
        hk = int(v85["hex_e19b"][hero_nm]["K_val"])
        configs = [(hk, 0.0, False)]
        for K_wt in (2, 3, 4):
            configs.append((K_wt, 0.0, False))
            configs.append((K_wt, 0.5, False))
            configs.append((K_wt, 0.5, True))
        for K_wt, beta, qflg in configs:
            sd += 1
            a2_tasks.append({
                "order_idx": ord_i,
                "hero_nm": hero_nm,
                "K_wt": K_wt,
                "beta": beta,
                "quench": qflg,
                "openings": op7,
                "seed": sd,
            })
            ord_i += 1

    n_workers = min(8, os.cpu_count() or 4)
    print(f"=== PART A1 & A2: Running {len(a1_tasks)} A1 shards + {len(a2_tasks)} A2 matches across {n_workers} CPU workers ===", flush=True)

    a1_agg: dict[str, dict] = {}
    a2_results: list[dict] = []

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        futs_a1 = [ex.submit(_run_a1_shard, t) for t in a1_tasks]
        futs_a2 = [ex.submit(_run_a2_job, t) for t in a2_tasks]

        for fut in as_completed(futs_a1):
            r = fut.result()
            k = r["key"]
            if k not in a1_agg:
                a1_agg[k] = {
                    "L": 7, "hero_model": r["hero_model"], "hero": r["hero"],
                    "opponent": r["opponent"], "mode": r["mode"], "K_val": r["K_val"],
                    "W": 0, "L_cnt": 0, "worker_sec_sum": 0.0, "shards_done": 0,
                    "shards_tot": 4 if r["mode"] == "1ply" else 1,
                }
            g = a1_agg[k]
            g["W"] += r["W"]
            g["L_cnt"] += r["L_cnt"]
            g["worker_sec_sum"] += r["sec"]
            g["shards_done"] += 1
            if g["shards_done"] == g["shards_tot"]:
                n = g["W"] + g["L_cnt"]
                wr = g["W"] / max(1, n)
                lo, hi = wilson_ci(g["W"], n)
                g["games"] = n
                g["win_rate"] = round(wr, 4)
                g["ci95"] = [round(lo, 4), round(hi, 4)]
                g["worker_sec_sum"] = round(g["worker_sec_sum"], 2)
                print(
                    f"  [A1 HEX 7x7] {g['hero']:<34} vs {g['opponent']:<22} | "
                    f"{g['W']:3d}W-{g['L_cnt']:3d}L | {wr*100:5.1f}% [{lo*100:4.1f},{hi*100:4.1f}]",
                    flush=True,
                )

        for fut in as_completed(futs_a2):
            r = fut.result()
            a2_results.append(r)
            tag = "COLD" if r["beta_carry"] == 0.0 else ("WARM_QUENCH" if r["quench_blockade"] else "WARM_RAW   ")
            print(
                f"  [A2 {r['hero_model']:<26}] {tag} K={r['K']} β={r['beta_carry']:.1f} -> "
                f"{r['win_rate']*100:5.1f}% [{r['ci95'][0]*100:4.1f},{r['ci95'][1]*100:4.1f}] ({r['boards_per_sec']:.0f} b/s)",
                flush=True,
            )

    arena_rows = [a1_agg[k] for k in a1_order]
    for row in arena_rows:
        row.pop("shards_done", None)
        row.pop("shards_tot", None)
    a2_results.sort(key=lambda d: d.pop("order_idx"))

    out = {
        "device": f"cpu_parallel_{n_workers}w",
        "total_sec": round(time.perf_counter() - t0, 2),
        "openings_seed": 2033,
        "games_per_match": 200,
        "part_a1_hex_7x7_arena": arena_rows,
        "part_a2_hex_blockade_quench": a2_results,
    }
    atomic_json_save(out, "results/v85_hex_supplement.json")
    print(f"\n=== SAVED results/v85_hex_supplement.json in {out['total_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
