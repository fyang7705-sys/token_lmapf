from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def group_jobs(jobs: list[tuple], group_count: int) -> list[list[tuple]]:
    """Partition jobs into at most ``group_count`` balanced worker groups."""
    count = min(max(1, int(group_count)), len(jobs)) if jobs else 0
    base, remainder = divmod(len(jobs), count) if count else (0, 0)
    groups = []
    start = 0
    for index in range(count):
        size = base + int(index < remainder)
        groups.append(jobs[start : start + size])
        start += size
    return groups


def sample_normal_by_env(
    mean: torch.Tensor,
    std: torch.Tensor,
    env_index: torch.Tensor,
    generators: list[torch.Generator],
) -> torch.Tensor:
    epsilon = torch.empty_like(std)
    for index, generator in enumerate(generators):
        rows = torch.nonzero(env_index == index).squeeze(-1)
        if int(rows.numel()):
            epsilon.index_copy_(0, rows, torch.randn(
                len(rows), std.shape[-1], device=std.device,
                dtype=std.dtype, generator=generator,
            ))
    return mean + std * epsilon


def sample_categorical_by_env(
    logits: torch.Tensor,
    slices: list[slice],
    generators: list[torch.Generator],
) -> torch.Tensor:
    probabilities = torch.softmax(logits, -1)
    return torch.cat([
        torch.multinomial(
            probabilities[agent_slice], 1, generator=generators[index],
        ).squeeze(-1)
        for index, agent_slice in enumerate(slices)
    ])


@dataclass
class RolloutEnv:
    job: tuple
    env: object
    observations: list[dict]
    grid: np.ndarray
    num_agents: int
    agent_slice: slice


class RolloutMultiEnv:
    """Follower-style batch of equal-horizon lifelong POGEMA environments."""

    def __init__(
        self,
        cfg: dict,
        jobs: list[tuple],
        seeds: list[int],
        steps: int,
        radius: int,
    ):
        from ...pogema.pogema_benchmark import _load_benchmark, _map_size, wrap_global_guidance
        from ...pogema.pogema_data import _register_maps_once

        benchmark_root = Path(cfg["pogema"]["benchmark_root"])
        create_env_base, Environment, registry = _load_benchmark(benchmark_root)
        self.items: list[RolloutEnv] = []
        offset = 0
        for job, seed in zip(jobs, seeds):
            _, maps, _, scenario, num_agents = job
            _register_maps_once(registry, maps)
            starts = scenario["agents_xy"][:num_agents]
            streams = scenario["targets_xy"][:num_agents]
            env = wrap_global_guidance(create_env_base(Environment(
                name="Environment",
                size=_map_size(maps[scenario["map_name"]]),
                map_name=scenario["map_name"],
                agents_xy=starts,
                targets_xy=[stream[0] for stream in streams],
                possible_targets_xy=sorted({
                    tuple(point) for stream in streams for point in stream
                }),
                num_agents=num_agents,
                max_episode_steps=int(steps),
                obs_radius=int(radius),
                observation_type="POMAPF",
                collision_system="soft",
                on_target="restart",
                seed=int(scenario.get("seed", cfg["seed"])) + int(seed),
                with_animation=False,
            )))
            observations, _ = env.reset()
            agent_slice = slice(offset, offset + int(num_agents))
            self.items.append(RolloutEnv(
                job=job,
                env=env,
                observations=observations,
                grid=np.asarray(observations[0]["global_obstacles"], dtype=np.uint8),
                num_agents=int(num_agents),
                agent_slice=agent_slice,
            ))
            offset += int(num_agents)
        self.total_agents = offset

    def positions_and_goals(
        self,
    ) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int]]]]:
        positions = []
        goals = []
        for item in self.items:
            positions.append([
                tuple(int(value) for value in obs["global_xy"])
                for obs in item.observations
            ])
            goals.append([
                tuple(int(value) for value in obs["global_target_xy"])
                for obs in item.observations
            ])
        return positions, goals

    def step(self, actions: list[int]):
        rewards = []
        terminated = []
        truncated = []
        for item in self.items:
            env_actions = actions[item.agent_slice]
            observations, reward, done, time_limit, _ = item.env.step(env_actions)
            item.observations = observations
            rewards.append(reward)
            terminated.append(done)
            truncated.append(time_limit)
        return rewards, terminated, truncated

    @staticmethod
    def flatten(rows: list[list]) -> list:
        return [value for row in rows for value in row]
