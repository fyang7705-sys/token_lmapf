from __future__ import annotations

import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


# Always start clean interpreters.  ``fork``/``forkserver`` can inherit
# PyTorch's native thread pools on Linux and crash during recurrent kernels.
WORKER_CONTEXT = mp.get_context("spawn")


def _pipeline_worker_count(config: dict, commands: list[str]) -> int:
    """Compute the shared pool size required by the requested pipeline stages."""
    if str(config.get("device", "auto")).lower() == "cpu":
        return 0
    requested = []
    if "decoder-rl" in commands:
        decoder = config["decoder_rl"]
        envs = max(1, int(decoder["rollout_envs_per_worker"]))
        jobs = max(
            int(decoder.get("rollout_jobs_per_epoch", decoder.get("rollout_workers", 4))),
            int(decoder.get("validation_jobs", 1)),
        )
        requested.append(min(
            int(decoder.get("rollout_workers", 4)),
            (jobs + envs - 1) // envs,
        ))
    if "policy-rl" in commands:
        policy = config["policy_rl"]
        envs = max(1, int(policy["rollout_envs_per_worker"]))
        jobs = max(
            int(policy["rollout_jobs_per_iteration"]),
            int(policy["validation_jobs"]),
        )
        requested.append(min(
            int(policy.get("rollout_workers", 4)),
            (jobs + envs - 1) // envs,
        ))
    if "evaluate" in commands:
        requested.append(int(config["evaluation"].get("workers", 4)))
    return max([1, *requested]) if requested else 0


def create_process_pool(workers: int) -> ProcessPoolExecutor:
    """Create workers without forking the CUDA-owning process."""
    if int(workers) <= 0:
        raise ValueError("workers must be positive")
    return ProcessPoolExecutor(
        max_workers=int(workers),
        mp_context=WORKER_CONTEXT,
    )


def _wait_at_startup_barrier(barrier_dir: str, workers: int, timeout: float) -> int:
    pid = os.getpid()
    Path(barrier_dir, str(pid)).touch()
    deadline = time.monotonic() + float(timeout)
    while len(list(Path(barrier_dir).iterdir())) < int(workers):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"timed out starting {int(workers)} spawn workers"
            )
        time.sleep(0.05)
    return pid


def _context_probe() -> None:
    return None


def warm_process_context(context: mp.context.BaseContext) -> None:
    """Start and join one clean server process before CUDA initialization."""
    process = context.Process(target=_context_probe)
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"process context probe failed with exit code {process.exitcode}")


def warm_process_pool(pool: ProcessPoolExecutor | None, workers: int) -> None:
    """Start every worker before the parent initializes a CUDA context."""
    if pool is None or int(workers) <= 0:
        return
    with tempfile.TemporaryDirectory(prefix="token_lmapf_spawn_barrier_") as barrier_dir:
        futures = [
            pool.submit(
                _wait_at_startup_barrier,
                barrier_dir,
                int(workers),
                120.0,
            )
            for _ in range(int(workers))
        ]
        pids = {future.result() for future in futures}
    if len(pids) != int(workers):
        raise RuntimeError(
            f"spawn pool started {len(pids)} workers, expected {int(workers)}"
        )
