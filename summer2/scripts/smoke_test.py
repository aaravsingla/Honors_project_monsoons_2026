"""Run a short expert-only diagnostic for Parts 1 and 2."""

from __future__ import annotations

import argparse

import numpy as np

from src.env import NavEnv
from src.expert import VelocityObstacleExpert


def run_episode(env: NavEnv, expert: VelocityObstacleExpert, seed: int, num_obstacles: int) -> tuple[str, int]:
    env.reset(seed=seed, num_obstacles=num_obstacles)
    while True:
        _, _, terminated, truncated, info = env.step(expert.act(env))
        if terminated or truncated:
            return str(info["outcome"]), int(info["steps"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--obstacles", type=int, default=5)
    args = parser.parse_args()

    env = NavEnv()
    expert = VelocityObstacleExpert()
    outcomes = {"success": 0, "collision": 0, "timeout": 0}
    step_counts: list[int] = []
    for episode in range(args.episodes):
        outcome, steps = run_episode(env, expert, args.seed + episode, args.obstacles)
        outcomes[outcome] += 1
        step_counts.append(steps)

    print("Part 2 smoke-test results")
    print(f"Episodes: {args.episodes} | Obstacles: {args.obstacles} | Seed start: {args.seed}")
    print(f"Outcomes: {outcomes}")
    print(f"Mean steps: {np.mean(step_counts):.1f}")
    print("This is a diagnostic only; Part 3 will define the final expert benchmark.")


if __name__ == "__main__":
    main()
