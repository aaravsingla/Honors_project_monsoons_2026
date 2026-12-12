"""BC diagnostic test 1: pipeline consistency (train-time vs evaluation-time inputs).

Checks, for both tasks, that the policy sees at evaluation exactly what it saw in training:

* Replay: roll out every saved demonstration through the *evaluation* code path
  (``src.il.run_episode`` for lidar, ``src.evaluate.rollout_episode`` for visual) with a
  "policy" that returns the stored expert action for that step. It must reproduce the
  expert's success on every episode.
* Observation diff: the observation the evaluation path hands to the policy at step t is
  compared element by element with the saved training observation at step t. For visual,
  the training tensor (``VisualEpisodeDataset.__getitem__``: ``/255``, ``permute``) is compared
  with ``benchmark.observation_tensor`` on the same frame.
* Labels: the saved action equals the expert recomputed on the replayed state (catches
  an action that lags its observation by one step), and the action/clipping/dt conventions.

  python -m scripts.diagnose_consistency            # writes runs/diagnostics/consistency.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark import observation_tensor
from src.dataset import VisualEpisodeDataset, read_manifest
from src.env import NavEnv
from src.evaluate import rollout_episode
from src.expert import VelocityObstacleExpert
from src.il import run_episode
from src.lidar import Lidar

OUT = Path("runs/diagnostics")


class Replay:
    """Policy that returns stored actions in order and records what it was shown."""

    def __init__(self, actions: np.ndarray) -> None:
        self.actions, self.t, self.seen = actions, 0, []

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.seen.append(np.array(obs, copy=True))
        a = self.actions[min(self.t, len(self.actions) - 1)]
        self.t += 1
        return a


def lidar_check() -> dict:
    manifest = json.loads(Path("data/il/manifest.json").read_text())
    data = np.load("data/il/train.npz")
    obs, act, ep = data["obs"], data["act"], data["episode"]
    env, lidar, expert = NavEnv(render=False), Lidar(), VelocityObstacleExpert()
    outcomes, max_obs_diff, max_act_diff, len_mismatch, steps_used = {}, 0.0, 0.0, 0, 0
    for i, seed in enumerate(manifest["train"]["seeds"]):
        o, a = obs[ep == i], act[ep == i]
        pol = Replay(a)
        out = run_episode(env, lidar, pol, seed, manifest["task"]["num_obstacles_train"])
        outcomes[out.outcome] = outcomes.get(out.outcome, 0) + 1
        seen = np.stack(pol.seen)
        len_mismatch += int(len(seen) != len(o))
        n = min(len(seen), len(o))
        max_obs_diff = max(max_obs_diff, float(np.abs(seen[:n] - o[:n]).max()))
        steps_used += n
        # label check: re-run and recompute the expert on each replayed state
        env.reset(seed=seed, num_obstacles=manifest["task"]["num_obstacles_train"], random_endpoints=True)
        for t in range(len(a)):
            max_act_diff = max(max_act_diff, float(np.abs(env.clip_action(expert.act(env)) - a[t]).max()))
            env.step(a[t])
    norms = np.linalg.norm(act, axis=1)
    return {
        "episodes": len(manifest["train"]["seeds"]), "replay_outcomes": outcomes, "steps_compared": steps_used,
        "episode_length_mismatches": len_mismatch,
        "max_abs_obs_diff_train_vs_eval": max_obs_diff,
        "max_abs_diff_saved_action_vs_expert_on_same_state": max_act_diff,
        "action_norm_max": float(norms.max()), "actions_above_max_speed": int((norms > 1.0 + 1e-6).sum()),
        "obs_range": [float(obs.min()), float(obs.max())],
    }


def visual_check(root: str) -> dict:
    meta, records = read_manifest(root)
    env, expert = NavEnv(), VelocityObstacleExpert()
    ds = VisualEpisodeDataset(root, records)
    dev = torch.device("cpu")
    outcomes, max_pix, max_tensor, max_act_diff, len_mismatch, steps, idx = {}, 0, 0.0, 0.0, 0, 0, 0
    raw_norm_max, clipped_changes = 0.0, 0
    for rec in records:
        ep = np.load(Path(root) / rec.file)
        o, a = ep["observations"], ep["actions"]
        pol = Replay(a)
        res = rollout_episode(env, pol, seed=rec.seed, num_obstacles=meta["num_obstacles"], episode=0)
        outcomes[res.outcome] = outcomes.get(res.outcome, 0) + 1
        seen = np.stack(pol.seen)
        len_mismatch += int(len(seen) != len(o))
        n = min(len(seen), len(o))
        max_pix = max(max_pix, int(np.abs(seen[:n].astype(int) - o[:n].astype(int)).max()))
        # training tensor (dataset path) vs evaluation tensor (benchmark path), same frames
        for t in range(n):
            train_x, _ = ds[idx + t]
            eval_x = observation_tensor(seen[t], dev)[0]
            max_tensor = max(max_tensor, float((train_x - eval_x).abs().max()))
        idx += len(o)
        steps += n
        env.reset(seed=rec.seed, num_obstacles=meta["num_obstacles"])
        for t in range(len(a)):
            max_act_diff = max(max_act_diff, float(np.abs(expert.act(env) - a[t]).max()))
            raw_norm_max = max(raw_norm_max, float(np.linalg.norm(a[t])))
            clipped_changes += int(np.abs(env.clip_action(a[t]) - a[t]).max() > 1e-6)
            env.step(a[t])
    return {
        "root": root, "episodes": len(records), "replay_outcomes": outcomes, "steps_compared": steps,
        "episode_length_mismatches": len_mismatch,
        "max_abs_pixel_diff_saved_vs_eval_frame": max_pix,
        "max_abs_diff_train_tensor_vs_eval_tensor": max_tensor,
        "max_abs_diff_saved_action_vs_expert_on_same_state": max_act_diff,
        "action_norm_max": raw_norm_max, "actions_changed_by_env_clip": clipped_changes,
    }


def conventions() -> dict:
    env = NavEnv()
    env.reset(seed=0, num_obstacles=0)
    p0 = env.robot_pos.copy()
    env.step(np.array([1.0, 0.0], dtype=np.float32))
    moved = float(env.robot_pos[0] - p0[0])
    # y-axis: world y up must map to image row up (render flips y)
    env.reset(seed=0, num_obstacles=0)
    img = env.render_rgb()
    blue = np.argwhere((img == (74, 140, 225)).all(axis=2)).mean(axis=0)
    size = env.config.image_size
    expected_row = (env.config.world_size - env.robot_pos[1]) / env.config.world_size * (size - 1)
    expected_col = env.robot_pos[0] / env.config.world_size * (size - 1)
    return {
        "dt": env.config.dt, "max_speed": env.config.max_speed,
        "displacement_for_unit_x_action": moved, "displacement_matches_dt": bool(abs(moved - env.config.dt) < 1e-6),
        "clip_is_by_magnitude": bool(np.allclose(np.linalg.norm(env.clip_action(np.array([3.0, 4.0], np.float32))), env.config.max_speed)),
        "robot_pixel_centre_rc": blue.tolist(), "expected_pixel_centre_rc": [float(expected_row), float(expected_col)],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"lidar": lidar_check(), "visual_train": visual_check("data/expert_train"), "conventions": conventions()}
    (OUT / "consistency.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
