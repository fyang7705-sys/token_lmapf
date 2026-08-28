from __future__ import annotations

import math
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Callable

from tqdm.auto import tqdm

from ...core.parallel import create_process_pool, warm_process_pool
from .multi_env import group_jobs
from .runtime import _rollout_map_key


class RolloutRuntime:
    """Own or reuse rollout workers and run grouped environment jobs."""

    def __init__(
        self,
        config: dict,
        stage_config: dict,
        worker: Callable[[dict], object],
        max_jobs: int,
        *,
        pool: ProcessPoolExecutor | None = None,
        temp_prefix: str = "token_lmapf_rollout_",
    ) -> None:
        self.config = config
        self.stage_config = stage_config
        self.worker = worker
        self.envs_per_worker = max(1, int(stage_config["rollout_envs_per_worker"]))
        required_workers = max(1, math.ceil(int(max_jobs) / self.envs_per_worker))
        self.worker_count = min(
            max(1, int(stage_config.get("rollout_workers", required_workers))),
            required_workers,
        )
        self.external_pool = pool
        self.temp_prefix = temp_prefix
        self.pool: ProcessPoolExecutor | None = None
        self.directory: Path | None = None
        self._stack: ExitStack | None = None

    def __enter__(self) -> "RolloutRuntime":
        self._stack = ExitStack()
        self.directory = Path(self._stack.enter_context(
            tempfile.TemporaryDirectory(prefix=self.temp_prefix),
        ))
        if self.worker_count <= 1:
            self.pool = None
        elif self.external_pool is not None:
            self.pool = self.external_pool
        else:
            self.pool = self._stack.enter_context(
                create_process_pool(self.worker_count),
            )
            warm_process_pool(self.pool, self.worker_count)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        assert self._stack is not None
        self._stack.close()
        self._stack = None
        self.pool = None
        self.directory = None

    def path(self, name: str) -> Path:
        if self.directory is None:
            raise RuntimeError("rollout runtime is not active")
        return self.directory / name

    def payloads(
        self,
        checkpoint: Path,
        jobs: list[tuple],
        seed: int,
        device: str,
        distance_cache: dict[str, Path],
        **extra: object,
    ) -> list[dict]:
        radius = int(self.config["data"].get("patch_radius", 5))
        payloads = []
        offset = 0
        for group in group_jobs(jobs, self.envs_per_worker):
            payloads.append({
                "cfg": self.config,
                "checkpoint": str(checkpoint),
                "jobs": group,
                "seeds": [int(seed) + offset + index for index in range(len(group))],
                "device": device,
                "distance_fields": [
                    str(distance_cache[_rollout_map_key(job, radius)])
                    for job in group
                ],
                **extra,
            })
            offset += len(group)
        return payloads

    def collect(
        self,
        checkpoint: Path,
        jobs: list[tuple],
        seed: int,
        device: str,
        distance_cache: dict[str, Path],
        description: str,
        *,
        flatten_results: bool = False,
        show_progress: bool = True,
        **extra: object,
    ) -> list:
        payloads = self.payloads(
            checkpoint, jobs, seed, device, distance_cache, **extra,
        )
        results = (
            map(self.worker, payloads)
            if self.pool is None else self.pool.map(self.worker, payloads)
        )
        collected = []
        with tqdm(
            total=len(jobs), desc=description, unit="job",
            disable=not show_progress, leave=True, dynamic_ncols=True,
        ) as progress:
            for payload, result in zip(payloads, results):
                if flatten_results:
                    collected.extend(result)
                else:
                    collected.append(result)
                progress.update(len(payload["jobs"]))
        return collected
