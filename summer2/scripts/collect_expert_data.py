"""Collect successful RGB image-action demonstrations from the VO expert."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.dataset import EpisodeRecord, write_manifest
from src.env import NavEnv
from src.expert import VelocityObstacleExpert


def collect_episode(env: NavEnv, expert: VelocityObstacleExpert, seed: int, num_obstacles: int):
    observation, _ = env.reset(seed=seed, num_obstacles=num_obstacles)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    trajectory = [env.robot_pos.copy()]

    while True:
        action = expert.act(env)
        observations.append(observation)
        actions.append(action.copy())
        observation, _, terminated, truncated, info = env.step(action)
        trajectory.append(env.robot_pos.copy())
        if terminated or truncated:
            return {
                "observations": np.stack(observations).astype(np.uint8),
                "actions": np.stack(actions).astype(np.float32),
                "trajectory": np.stack(trajectory).astype(np.float32),
                "outcome": str(info["outcome"]),
                "steps": int(info["steps"]),
                "scene": env.privileged_state(),
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        required=True,
        help="Dataset split name, written to data/expert_<split>/ (e.g. train, dev, test, dev200)",
    )
    parser.add_argument("--episodes", type=int, required=True, help="Number of successful demonstration episodes to save")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--obstacles", type=int, default=5)
    parser.add_argument("--max-attempt-multiplier", type=int, default=4)
    parser.add_argument("--safety-margin", type=float, default=0.05,
                        help="VO expert safety margin (default 0.05 = the original expert used for all existing data)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("--episodes must be positive")
    if not args.split.replace("_", "").isalnum():
        raise ValueError("--split must be alphanumeric (underscores allowed) to form a safe directory name")
    if args.max_attempt_multiplier < 1:
        raise ValueError("--max-attempt-multiplier must be at least one")

    root = args.data_dir / f"expert_{args.split}"
    episodes_dir = root / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise FileExistsError(f"{root} already has a manifest; use a new data directory rather than mixing datasets")

    env = NavEnv()
    expert = VelocityObstacleExpert(safety_margin=args.safety_margin)
    records: list[EpisodeRecord] = []
    attempted = 0
    outcomes = {"success": 0, "collision": 0, "timeout": 0}
    maximum_attempts = args.episodes * args.max_attempt_multiplier

    while len(records) < args.episodes and attempted < maximum_attempts:
        seed = args.seed_start + attempted
        episode = collect_episode(env, expert, seed, args.obstacles)
        attempted += 1
        outcome = episode["outcome"]
        outcomes[outcome] += 1
        if outcome != "success":
            continue

        episode_id = len(records)
        filename = f"episodes/episode_{episode_id:05d}.npz"
        scene = episode["scene"]
        np.savez_compressed(
            root / filename,
            observations=episode["observations"],
            actions=episode["actions"],
            trajectory=episode["trajectory"],
            obstacle_positions=np.asarray(scene["obstacles"], dtype=np.float32),
            start=np.asarray([1.0, 1.0], dtype=np.float32),
            goal=np.asarray(scene["goal_pos"], dtype=np.float32),
        )
        records.append(
            EpisodeRecord(
                episode_id=episode_id,
                seed=seed,
                outcome=outcome,
                steps=int(episode["steps"]),
                file=filename,
            )
        )
        if len(records) % 25 == 0 or len(records) == args.episodes:
            print(f"Saved {len(records)}/{args.episodes} successful episodes after {attempted} attempts")

    if len(records) != args.episodes:
        raise RuntimeError(
            f"Only collected {len(records)}/{args.episodes} successful episodes. "
            f"Outcomes: {outcomes}. Increase --max-attempt-multiplier after checking the expert."
        )

    metadata = {
        "split": args.split,
        "requested_successful_episodes": args.episodes,
        "attempted_episodes": attempted,
        "seed_start": args.seed_start,
        "num_obstacles": args.obstacles,
        "outcomes_over_attempts": outcomes,
        "observation": "84x84 RGB uint8 image",
        "action": "2D velocity in world units per second",
        "expert": "VelocityObstacleExpert",
        "expert_safety_margin": args.safety_margin,
    }
    manifest_path = write_manifest(root, records, metadata)
    (root / "collection_summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
