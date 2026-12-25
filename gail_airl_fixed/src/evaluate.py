"""Shared rollout/evaluation utilities for BC now and GAIL later."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from .env import NavEnv


PolicyFunction = Callable[[np.ndarray], np.ndarray]


@dataclass
class EpisodeResult:
    episode: int
    seed: int
    obstacles: int
    outcome: str
    steps: int
    path_length: float
    trajectory: list[list[float]]
    obstacle_geometry: list[list[float]]

    def row(self) -> dict[str, float | int | str]:
        return {
            "episode": self.episode,
            "seed": self.seed,
            "obstacles": self.obstacles,
            "outcome": self.outcome,
            "steps": self.steps,
            "path_length": self.path_length,
        }


def rollout_episode(env: NavEnv, policy: PolicyFunction, *, seed: int, num_obstacles: int, episode: int) -> EpisodeResult:
    observation, info = env.reset(seed=seed, num_obstacles=num_obstacles)
    trajectory = [env.robot_pos.astype(float).tolist()]
    path_length = 0.0
    while True:
        previous = env.robot_pos.copy()
        action = env.clip_action(np.asarray(policy(observation), dtype=np.float32))
        observation, _, terminated, truncated, info = env.step(action)
        path_length += float(np.linalg.norm(env.robot_pos - previous))
        trajectory.append(env.robot_pos.astype(float).tolist())
        if terminated or truncated:
            return EpisodeResult(
                episode=episode,
                seed=seed,
                obstacles=num_obstacles,
                outcome=str(info["outcome"]),
                steps=int(info["steps"]),
                path_length=path_length,
                trajectory=trajectory,
                obstacle_geometry=np.asarray(info["obstacles"], dtype=float).tolist(),
            )


def evaluate_policy(
    policy: PolicyFunction,
    *,
    num_obstacles: int,
    episodes: int | None = None,
    seed_start: int | None = None,
    seeds: list[int] | None = None,
) -> tuple[list[EpisodeResult], dict[str, float | int]]:
    if seeds is not None:
        if episodes is not None or seed_start is not None:
            raise ValueError("Pass either explicit seeds or episodes with seed_start, not both")
        episode_seeds = list(seeds)
    else:
        if episodes is None or seed_start is None or episodes <= 0:
            raise ValueError("episodes and seed_start are required when explicit seeds are not provided")
        episode_seeds = [seed_start + index for index in range(episodes)]
    if not episode_seeds:
        raise ValueError("At least one evaluation seed is required")
    env = NavEnv()
    results = [
        rollout_episode(env, policy, seed=seed, num_obstacles=num_obstacles, episode=index)
        for index, seed in enumerate(episode_seeds)
    ]
    episodes = len(results)
    outcomes = {name: sum(result.outcome == name for result in results) for name in ("success", "collision", "timeout")}
    successful_steps = [result.steps for result in results if result.outcome == "success"]
    summary: dict[str, float | int] = {
        "episodes": episodes,
        "success_rate": outcomes["success"] / episodes,
        "collision_rate": outcomes["collision"] / episodes,
        "timeout_rate": outcomes["timeout"] / episodes,
        "mean_path_length": float(np.mean([result.path_length for result in results])),
        "mean_steps_success": float(np.mean(successful_steps)) if successful_steps else float("nan"),
        **outcomes,
    }
    return results, summary
