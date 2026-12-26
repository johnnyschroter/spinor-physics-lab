"""
15-Second Pre-Flight Hardware & Solver Micro-Benchmark Profiler.

Measures:
  - Optimal batch size (512 / 1024 / 2048) & samples/s, ms/step, peak VRAM GB, live nvidia-smi GPU%.
  - Eager vs torch.compile(mode='default') throughput.
  - Exact ComplexWave solver benchmark: complex64 torch.linalg.solve vs real SPD Schur (R^2 + w^2 I) Cholesky!
  - Saves structured results/gpu_profile.json.
"""
from __future__ import annotations

import time
from typing import Callable

import torch

from lab.infra.gpu_queue import atomic_json_save, configure_runtime, query_gpu_telemetry


def benchmark_callable(fn: Callable[[], None], warmup: int = 2, iters: int = 6) -> dict:
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    tw0 = time.perf_counter()
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    warmup_sec = time.perf_counter() - tw0

    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ms = (dt / max(1, iters)) * 1000.0
    vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if is_cuda else 0.0
    tel = query_gpu_telemetry()
    return {
        "ms_per_step": round(ms, 2),
        "warmup_sec": round(warmup_sec, 2),
        "peak_vram_gb": round(vram_gb, 3),
        "gpu_util_pct": tel["util_pct"],
    }


def benchmark_complex_wave_solvers(device: torch.device, P: int = 8, B: int = 512, N: int = 36) -> dict:
    """Compare complex64 torch.linalg.solve vs real SPD Schur (R^2 + w^2 I) Cholesky for Eq. 155!"""
    torch.manual_seed(0)
    A_raw = torch.randn((P, B, N, N), device=device, dtype=torch.float32) * 0.05
    R = torch.matmul(A_raw, A_raw.transpose(-1, -2)) + 1.2 * torch.eye(N, device=device).view(1, 1, N, N)
    w = torch.linspace(0.2, 1.5, P, device=device).view(P, 1, 1, 1)
    rhs_re = torch.randn((P, B, N, 3), device=device, dtype=torch.float32)
    rhs_im = torch.randn((P, B, N, 3), device=device, dtype=torch.float32)
    eye = torch.eye(N, device=device, dtype=torch.float32).view(1, 1, N, N)

    def run_complex_solve():
        M_c = torch.complex(R, w * eye)
        rhs_c = torch.complex(rhs_re, rhs_im)
        sol = torch.linalg.solve(M_c, rhs_c)
        return sol.real, sol.imag

    def run_real_schur_chol():
        # (R + i w I)^{-1} (a + i b) = (R^2 + w^2 I)^{-1} (R - i w I)(a + i b)
        # = (R^2 + w^2 I)^{-1} [(R a + w b) + i (R b - w a)]
        M_spd = torch.matmul(R, R) + (w * w) * eye
        L = torch.linalg.cholesky(M_spd)
        tr_re = torch.matmul(R, rhs_re) + w * rhs_im
        tr_im = torch.matmul(R, rhs_im) - w * rhs_re
        rhs_cat = torch.cat([tr_re, tr_im], dim=-1)  # (P, B, N, 6)
        sol_cat = torch.cholesky_solve(rhs_cat, L)
        return sol_cat[..., :3], sol_cat[..., 3:]

    # Exact numerical parity check
    r1, i1 = run_complex_solve()
    r2, i2 = run_real_schur_chol()
    max_diff = float(max((r1 - r2).abs().max().item(), (i1 - i2).abs().max().item()))

    res_c = benchmark_callable(lambda: run_complex_solve(), warmup=3, iters=10)
    res_s = benchmark_callable(lambda: run_real_schur_chol(), warmup=3, iters=10)
    winner = "real_schur_chol" if res_s["ms_per_step"] < res_c["ms_per_step"] else "complex_solve"
    return {
        "shape": [P, B, N],
        "max_parity_diff": max_diff,
        "complex_solve": res_c,
        "real_schur_chol": res_s,
        "winner": winner,
    }


def save_profile_section(section: str, payload: dict, path: str = "results/gpu_profile.json") -> None:
    import json
    from pathlib import Path

    p = Path(path)
    data = {}
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except Exception:
            data = {}
    data["hardware"] = query_gpu_telemetry()
    data[section] = payload
    atomic_json_save(data, p)


if __name__ == "__main__":
    dev = configure_runtime(omp_threads=4, compile_threads=4, enable_tf32=True)
    res = benchmark_complex_wave_solvers(dev)
    print("ComplexWave Solver Benchmark:", res, flush=True)
    save_profile_section("complex_wave_solver", res)
