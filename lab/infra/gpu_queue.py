"""
VRAM-Aware Multi-Worker GPU Job Scheduler (RTX 4090 / 5090 / A100 / H100 Ready).

Features:
  - Packs 2-4 independent jobs concurrently onto 1 GPU to hold 85-99% SM utilization.
  - Sets OMP_NUM_THREADS=4 (configurable) BEFORE Python starts (prevents OpenMP futex stalls).
  - Enables shared persistent TorchInductor FX Graph Cache across workers + compile_threads=4 cap.
  - Per-worker hang killer (`max_job_sec`, `max_log_stall_sec`) using `start_new_session=True` +
    `os.killpg(..., SIGKILL)` with automatic 1x retry under `TORCH_COMPILE_DISABLE=1` so a single
    Triton/`torch.compile` deadlock NEVER stalls later waves or leaves a GPU sitting at 0%!
  - Per-job log files, atomic JSON/checkpoint helpers, and automatic skip of completed `.done.json` jobs.
  - Live periodic nvidia-smi GPU%, VRAM, Power, and Temp telemetry.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch


def configure_runtime(
    omp_threads: int = 4,
    compile_threads: int = 4,
    cache_dir: str = ".inductor_cache",
    enable_tf32: bool = True,
) -> torch.device:
    """Configure PyTorch/CUDA/Inductor runtime for maximum training speed (TF32) or float64 gates."""
    cache_abs = str(Path(cache_dir).resolve())
    Path(cache_abs).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", cache_abs)
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", str(compile_threads))

    torch.set_num_threads(omp_threads)
    torch._dynamo.config.cache_size_limit = 64
    try:
        import torch._inductor.config as _ind_cfg
        _ind_cfg.compile_threads = compile_threads
    except Exception:
        pass

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high" if enable_tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = bool(enable_tf32)
        torch.backends.cudnn.allow_tf32 = bool(enable_tf32)
        torch.backends.cudnn.benchmark = bool(enable_tf32)
        return torch.device("cuda")
    return torch.device("cpu")


def atomic_json_save(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, p)


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


def query_gpu_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "free_mb": int(float(parts[1])),
            "used_mb": int(float(parts[2])),
            "total_mb": int(float(parts[3])),
            "util_pct": int(float(parts[4])),
            "power_w": float(parts[5]),
            "temp_c": int(float(parts[6])),
            "summary": (
                f"GPU={int(float(parts[4])):3d}% VRAM={int(float(parts[2]))}/{int(float(parts[3]))}MiB "
                f"Pwr={float(parts[5]):.0f}W T={int(float(parts[6]))}C"
            ),
        }
    except Exception:
        return {
            "name": "cpu", "free_mb": 8192, "used_mb": 0, "total_mb": 8192,
            "util_pct": 0, "power_w": 0.0, "temp_c": 0, "summary": "GPU=n/a",
        }


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass


def run_gpu_queue(
    jobs: list[dict],
    vram_per_job_gb: float = 5.0,
    max_workers: int = 3,
    omp_threads: int = 4,
    compile_threads: int = 4,
    cache_dir: str = ".inductor_cache",
    log_dir: str = "logs/queue",
    stagger_sec: float = 2.0,
    telemetry_sec: float = 45.0,
    max_job_sec: float = 1800.0,
    max_log_stall_sec: float = 240.0,
    poll_interval_sec: float = 1.0,
    force: bool = False,
    exit_on_fail: bool = True,
) -> dict:
    """
    Each item in `jobs` is {"name": str, "cmd": str, "done_file": str | None}.
    Skips jobs whose `done_file` already exists unless `force=True`.

    Watchdog Guarantees:
      - Launches each worker in its own process group (`start_new_session=True`).
      - Tracks wall-clock runtime (`max_job_sec`) and log file `(size, mtime)` progress (`max_log_stall_sec`).
      - If a worker exceeds either limit, kills its entire process group (`SIGKILL`), logs `[WATCHDOG KILL]`,
        and auto-retries that job ONCE with `TORCH_COMPILE_DISABLE=1` so Triton/Inductor deadlocks recover automatically!
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    cache_abs = str(Path(cache_dir).resolve())
    Path(cache_abs).mkdir(parents=True, exist_ok=True)

    pending = []
    skipped = []
    for j in jobs:
        df = j.get("done_file")
        if (not force) and df and Path(df).exists():
            skipped.append(j["name"])
        else:
            pending.append(j)

    tel0 = query_gpu_telemetry()
    vram_cap = max(1, int((tel0["free_mb"] - 1500) // max(512, int(vram_per_job_gb * 1024))))
    n_slots = max(1, min(max_workers, vram_cap, max(1, len(pending))))

    print(
        f"[GPU Queue] {tel0['summary']} | total={len(jobs)} pending={len(pending)} skipped={len(skipped)} | "
        f"slots={n_slots} (OMP={omp_threads}, CompileThreads={compile_threads}, "
        f"max_job={max_job_sec:.0f}s, max_stall={max_log_stall_sec:.0f}s)",
        flush=True,
    )
    if skipped:
        print(f"  [RESUME] Skipping already-completed jobs: {skipped}", flush=True)

    base_env = os.environ.copy()
    base_env["OMP_NUM_THREADS"] = str(omp_threads)
    base_env["MKL_NUM_THREADS"] = str(omp_threads)
    base_env["OPENBLAS_NUM_THREADS"] = str(omp_threads)
    base_env["NUMEXPR_NUM_THREADS"] = str(omp_threads)
    base_env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    base_env["TORCHINDUCTOR_CACHE_DIR"] = cache_abs
    base_env["TORCHINDUCTOR_COMPILE_THREADS"] = str(compile_threads)
    base_env["PYTHONPATH"] = f".:src:{base_env.get('PYTHONPATH', '')}".rstrip(":")

    # Queue entries: (jid, job_dict, retry_count)
    queue: list[tuple[int, dict, int]] = [(jid, job, 0) for jid, job in enumerate(pending, 1)]
    running: list[dict] = []
    completed: list[dict] = []
    failed: list[dict] = []
    killed_retried: list[dict] = []
    util_samples: list[int] = []
    t_all = time.perf_counter()
    last_tel = t_all

    while queue or running:
        while queue and len(running) < n_slots:
            jid, job, retry_count = queue.pop(0)
            log_path = Path(log_dir) / f"{job['name']}.log"
            job_env = base_env.copy()
            mode_tag = ""
            if retry_count > 0:
                job_env["TORCH_COMPILE_DISABLE"] = "1"
                mode_tag = " [RETRY #1 TORCH_COMPILE_DISABLE=1]"
                lf = open(log_path, "a")
                lf.write(f"\n=== [WATCHDOG RETRY #{retry_count} WITH TORCH_COMPILE_DISABLE=1] ===\n")
                lf.flush()
            else:
                lf = open(log_path, "w")

            print(f"  [LAUNCH #{jid:02d}] {job['name']:<32}{mode_tag} -> {log_path}", flush=True)
            p = subprocess.Popen(
                job["cmd"],
                shell=True,
                env=job_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            now = time.perf_counter()
            try:
                st = log_path.stat()
                sz0, mt0 = st.st_size, st.st_mtime
            except OSError:
                sz0, mt0 = 0, 0.0
            running.append({
                "jid": jid,
                "job": job,
                "retry": retry_count,
                "proc": p,
                "lf": lf,
                "log_path": log_path,
                "t_start": now,
                "last_size": sz0,
                "last_mtime": mt0,
                "last_act": now,
            })
            if queue and len(running) < n_slots:
                time.sleep(stagger_sec)

        still: list[dict] = []
        now = time.perf_counter()
        for rec in running:
            jid, job, p, lf, log_path = rec["jid"], rec["job"], rec["proc"], rec["lf"], rec["log_path"]
            rc = p.poll()
            if rc is None:
                # Check log growth (size OR mtime)
                try:
                    st = log_path.stat()
                    if st.st_size != rec["last_size"] or st.st_mtime > rec["last_mtime"]:
                        rec["last_size"] = st.st_size
                        rec["last_mtime"] = st.st_mtime
                        rec["last_act"] = now
                except OSError:
                    pass

                age = now - rec["t_start"]
                stall = now - rec["last_act"]
                kill_reason = None
                if max_job_sec > 0 and age > max_job_sec:
                    kill_reason = f"max_job_sec({age:.1f}s>{max_job_sec:.0f}s)"
                elif max_log_stall_sec > 0 and stall > max_log_stall_sec:
                    kill_reason = f"log_stall({stall:.1f}s>{max_log_stall_sec:.0f}s)"

                if kill_reason is not None:
                    _kill_process_group(p)
                    lf.write(f"\n[WATCHDOG KILL] {job['name']} reason={kill_reason} retry={rec['retry']}\n")
                    lf.flush()
                    lf.close()
                    print(
                        f"  [WATCHDOG KILL] #{jid:02d} {job['name']:<32} reason={kill_reason} (retry={rec['retry']})",
                        flush=True,
                    )
                    if rec["retry"] == 0:
                        killed_retried.append({"name": job["name"], "reason": kill_reason})
                        queue.insert(0, (jid, job, 1))
                    else:
                        failed.append({
                            "name": job["name"], "rc": -9, "log": str(log_path),
                            "tail": f"WATCHDOG KILL after retry: {kill_reason}",
                        })
                else:
                    still.append(rec)
            else:
                lf.flush()
                lf.close()
                dt = now - rec["t_start"]
                tail = ""
                try:
                    lines = log_path.read_text(errors="replace").strip().splitlines()
                    tail = lines[-1] if lines else ""
                except Exception:
                    pass
                status = "OK" if rc == 0 else f"FAIL(rc={rc})"
                rtag = " [AFTER RETRY]" if rec["retry"] > 0 else ""
                print(f"  [DONE   #{jid:02d}] {job['name']:<32} {status}{rtag} ({dt:5.1f}s) | {tail[:120]}", flush=True)
                if rc == 0:
                    completed.append({"name": job["name"], "sec": round(dt, 1), "retried": rec["retry"] > 0})
                else:
                    failed.append({"name": job["name"], "rc": rc, "log": str(log_path), "tail": tail})
        running = still

        now = time.perf_counter()
        if running and telemetry_sec > 0 and (now - last_tel) >= telemetry_sec:
            tel = query_gpu_telemetry()
            util_samples.append(tel["util_pct"])
            names_active = [r["job"]["name"] for r in running]
            print(
                f"  [TELEM  {now - t_all:6.0f}s] {tel['summary']} | active={names_active} queued={len(queue)}",
                flush=True,
            )
            last_tel = now

        if running:
            time.sleep(poll_interval_sec)

    tot_sec = round(time.perf_counter() - t_all, 1)
    mean_util = round(sum(util_samples) / len(util_samples), 1) if util_samples else None
    print(
        f"[GPU Queue] Finished {len(completed)}/{len(pending)} jobs in {tot_sec}s "
        f"(skipped={len(skipped)}, retried={len(killed_retried)}, failed={len(failed)}, mean_gpu_util={mean_util}%)",
        flush=True,
    )
    if failed:
        for f in failed:
            print(f"  [ERROR] {f['name']} rc={f['rc']} log={f['log']} :: {f['tail']}", flush=True)
        if exit_on_fail:
            sys.exit(1)
    return {
        "completed": completed,
        "skipped": skipped,
        "killed_retried": killed_retried,
        "failed": failed,
        "total_sec": tot_sec,
        "mean_gpu_util": mean_util,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vram-per-job-gb", type=float, default=5.0)
    ap.add_argument("--max-workers", type=int, default=3)
    ap.add_argument("--omp-threads", type=int, default=4)
    ap.add_argument("--compile-threads", type=int, default=4)
    ap.add_argument("--max-job-sec", type=float, default=1800.0)
    ap.add_argument("--max-log-stall-sec", type=float, default=240.0)
    ap.add_argument("--log-dir", type=str, default="logs/queue")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("commands", nargs="+")
    args = ap.parse_args()
    jobs = [{"name": f"job_{i:02d}", "cmd": c, "done_file": None} for i, c in enumerate(args.commands, 1)]
    run_gpu_queue(
        jobs,
        vram_per_job_gb=args.vram_per_job_gb,
        max_workers=args.max_workers,
        omp_threads=args.omp_threads,
        compile_threads=args.compile_threads,
        max_job_sec=args.max_job_sec,
        max_log_stall_sec=args.max_log_stall_sec,
        log_dir=args.log_dir,
        force=args.force,
    )
