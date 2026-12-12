"""Collect state-based (lidar) expert demonstrations for the IL comparison (Entry 2).

Task: random start/goal (min separation 6), 8 static obstacles. At this density the VO
expert succeeds ~97 % but "drive straight at the goal" only ~32 %, so a learner must
actually avoid obstacles (the old NavWorld task did not require this).

Writes data/il/:
  train.npz       obs (N, 35) float32, act (N, 2) float32, episode (N,) int  -- successful demos only
  manifest.json   seed bands, demo statistics, and the fixed scene lists:
                    dev    100 scenes, 410000+  (model selection only)
                    test   200 scenes, 420000+  (LOCKED: evaluated once per method)
                    sweep  100 scenes per density, 430000+ (OOD density test)

  python -m scripts.il_collect --episodes 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.env import NavEnv
from src.expert import VelocityObstacleExpert
from src.lidar import Lidar

TRAIN_OBSTACLES = 8
BANDS = {"train": 400_000, "dev": 410_000, "test": 420_000, "sweep": 430_000, "dagger": 450_000, "rl": 500_000}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=200, help="successful expert demonstrations to keep")
    parser.add_argument("--output", type=Path, default=Path("data/il"))
    args = parser.parse_args()

    env, lidar, expert = NavEnv(render=False), Lidar(), VelocityObstacleExpert()
    obs_list, act_list, ep_list, attempts, outcomes = [], [], [], 0, {"success": 0, "collision": 0, "timeout": 0}
    kept_seeds = []
    seed = BANDS["train"]
    while len(kept_seeds) < args.episodes:
        env.reset(seed=seed, num_obstacles=TRAIN_OBSTACLES, random_endpoints=True)
        episode_obs, episode_act = [], []
        while True:
            obs = lidar.observe(env)
            action = env.clip_action(expert.act(env))
            episode_obs.append(obs)
            episode_act.append(action)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        attempts += 1
        outcomes[info["outcome"]] += 1
        if info["outcome"] == "success":
            ep_list += [len(kept_seeds)] * len(episode_obs)
            obs_list += episode_obs
            act_list += episode_act
            kept_seeds.append(seed)
        seed += 1

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "train.npz", obs=np.array(obs_list, dtype=np.float32),
                        act=np.array(act_list, dtype=np.float32), episode=np.array(ep_list, dtype=np.int32))
    densities = [3, 5, 8, 10, 12, 15]
    manifest = {
        "task": {"num_obstacles_train": TRAIN_OBSTACLES, "random_endpoints": True, "min_start_goal_distance": 6.0,
                 "observation": f"lidar {lidar.n_rays} rays (max range {lidar.max_range}) + goal vector + goal distance = {lidar.dim}-D",
                 "action": "2-D velocity, ||a|| <= 1"},
        "seed_bands": BANDS,
        "train": {"successful_episodes": len(kept_seeds), "attempts": attempts, "expert_outcomes_over_attempts": outcomes,
                  "pairs": len(obs_list), "seeds": kept_seeds},
        "dev": {"num_obstacles": TRAIN_OBSTACLES, "seeds": list(range(BANDS["dev"], BANDS["dev"] + 100))},
        "test": {"num_obstacles": TRAIN_OBSTACLES, "seeds": list(range(BANDS["test"], BANDS["test"] + 200)), "locked": True},
        "sweep": {"densities": densities, "seeds": list(range(BANDS["sweep"], BANDS["sweep"] + 100))},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Kept {len(kept_seeds)} successful demos ({len(obs_list)} pairs) from {attempts} attempts {outcomes}")


if __name__ == "__main__":
    main()
