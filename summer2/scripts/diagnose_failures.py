"""BC diagnostic test 5: failure-moment analysis of every BC collision.

Runs the real BC checkpoints on the DEV scenes (the locked test set stays untouched):
lidar runs/il/bc_s{0,1,2} on 100 dev scenes (8 obstacles), visual runs/bc_s{42,43,44} on
data/expert_dev200 (5 obstacles). For every collision it looks at the K = 10 steps before
impact and measures:

* per-step error: ||a_BC - a_expert|| with the expert queried on BC's own states, versus
  BC's open-loop error on the expert's own trajectory in the same scene. A large gap means
  BC is fine on expert states but goes wrong once it has drifted (compounding error).
* point of no return: from each of the last 10 states (and earlier, every 5 steps) let the
  expert take over. The latest state from which the expert still succeeds tells how long
  before impact the episode was already lost.
* mode conflict: perturb the robot position (16 samples, sd 0.05) and recompute the expert.
  A "flip" is a spread of more than 90 deg between expert directions; "averaging" is a flip
  where BC's direction lies between the two extreme expert directions and more than 30 deg
  from all of them.
* visibility: (lidar) how many of the 32 rays hit the obstacle that was struck, at each
  step; (visual) the obstacle's radius in pixels (the top-down image always contains it).

Primary label, in priority order: not_seen (lidar: no ray hit it in the last 10 steps),
averaging (any averaging step in the window), compounding (expert recovers from 10 steps
before impact and BC's window error > 2x its error on the expert path's near-obstacle
states, clearance < 1), else other.

  python -m scripts.diagnose_failures --task lidar|visual
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark import load_bc_policy
from scripts.il_train import load_il_policy
from src.dataset import read_manifest
from src.env import NavEnv
from src.expert import VelocityObstacleExpert
from src.lidar import Lidar

OUT = Path("runs/diagnostics/failures")
K, N_PERTURB, SIGMA = 10, 16, 0.05
EXPERT = VelocityObstacleExpert()


def _angle(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


class Task:
    def __init__(self, name: str, seed: int, device, run_pattern: str | None = None):
        self.name, self.lidar = name, Lidar()
        if name == "lidar":
            self.env = NavEnv(render=False)
            self.policy = load_il_policy(Path(f"runs/il/bc_s{seed}/checkpoint_best.pt"))
            self.n_obs = 8
        else:
            self.env = NavEnv()
            pattern = run_pattern or "runs/bc_s{seed}"
            self.policy = load_bc_policy(Path(pattern.format(seed=seed)) / "checkpoint_best.pt", device)
            self.n_obs = 5

    def reset(self, env, scene):
        env.reset(seed=scene, num_obstacles=self.n_obs, random_endpoints=self.name == "lidar")

    def obs(self, env):
        return self.lidar.observe(env) if self.name == "lidar" else env.render_rgb()

    def bc(self, env):
        return env.clip_action(np.asarray(self.policy(self.obs(env)), dtype=np.float32))


def expert_rollout(env) -> str:
    env = copy.deepcopy(env)
    while True:
        _, _, term, trunc, info = env.step(env.clip_action(EXPERT.act(env)))
        if term or trunc:
            return info["outcome"]


def mode_check(env, bc_action, rng) -> dict:
    acts = []
    for _ in range(N_PERTURB):
        e = copy.deepcopy(env)
        e.robot_pos = (env.robot_pos + rng.normal(0, SIGMA, 2)).astype(np.float32)
        if e.in_collision(e.robot_pos):
            continue
        acts.append(EXPERT.act(e))
    acts.append(EXPERT.act(env))
    spread, pair = 0.0, (acts[0], acts[0])
    for i in range(len(acts)):
        for j in range(i + 1, len(acts)):
            a = _angle(acts[i], acts[j])
            if a > spread:
                spread, pair = a, (acts[i], acts[j])
    flip = spread > 90.0
    min_to_expert = min(_angle(bc_action, a) for a in acts)
    between = abs(_angle(bc_action, pair[0]) + _angle(bc_action, pair[1]) - spread) < 10.0
    return {"spread": spread, "flip": flip, "averaging": bool(flip and between and min_to_expert > 30.0),
            "bc_to_nearest_expert_deg": min_to_expert}


def rays_on(lidar, env, j) -> int:
    all_r = lidar.ranges(env.robot_pos, env.obstacles, env.config.world_size)
    only = lidar.ranges(env.robot_pos, env.obstacles[j:j + 1], env.config.world_size)
    walls = lidar.ranges(env.robot_pos, env.obstacles[:0], env.config.world_size)
    return int(np.sum((only < walls - 1e-6) & (np.abs(only - all_r) < 1e-6) & (only < lidar.max_range)))


def analyse_scene(task: Task, scene: int, rng) -> dict:
    env = task.env
    # expert path in the same scene: BC's open-loop error on expert states
    task.reset(env, scene)
    exp_err, exp_near = [], []
    while True:
        a_exp = env.clip_action(EXPERT.act(env))
        exp_err.append(float(np.linalg.norm(task.bc(env) - a_exp)))
        gap = np.linalg.norm(env.obstacles[:, :2] - env.robot_pos, axis=1) - env.obstacles[:, 2] - env.config.robot_radius
        if len(gap) and gap.min() < 1.0:
            exp_near.append(exp_err[-1])
        _, _, term, trunc, info = env.step(a_exp)
        if term or trunc:
            break
    # BC rollout, keeping every pre-step state
    task.reset(env, scene)
    states, errs, bc_acts = [], [], []
    while True:
        states.append(copy.deepcopy(env))
        a_bc, a_exp = task.bc(env), env.clip_action(EXPERT.act(env))
        bc_acts.append(a_bc)
        errs.append(float(np.linalg.norm(a_bc - a_exp)))
        _, _, term, trunc, info = env.step(a_bc)
        if term or trunc:
            break
    row = {"scene": scene, "outcome": info["outcome"], "steps": int(info["steps"]),
           "err_expert_path_mean": float(np.mean(exp_err)), "err_bc_path_mean": float(np.mean(errs)),
           "err_expert_path_near_mean": float(np.mean(exp_near)) if exp_near else float(np.mean(exp_err))}
    if info["outcome"] != "collision":
        return row
    T = len(states)
    clear = np.linalg.norm(env.obstacles[:, :2] - env.robot_pos, axis=1) - env.obstacles[:, 2] - env.config.robot_radius
    j = int(np.argmin(clear))
    window = range(max(0, T - K), T)
    row["err_window_mean"] = float(np.mean([errs[t] for t in window]))
    row["err_early_mean"] = float(np.mean(errs[: max(1, T - K)]))
    # point of no return: expert takeover from steps before impact
    takeover = {}
    for back in list(range(1, K + 1)) + list(range(15, T + 1, 5)):
        if back <= T:
            takeover[back] = expert_rollout(states[T - back]) == "success"
    row["expert_recovers_from_1_before"] = takeover.get(1, False)
    row["expert_recovers_from_10_before"] = takeover.get(min(10, T), False)
    recover = [b for b, ok in sorted(takeover.items()) if ok]
    row["latest_recoverable_steps_before_impact"] = min(recover) if recover else None
    # mode conflict along the window
    modes = [mode_check(states[t], bc_acts[t], rng) for t in window]
    row["flip_steps"] = sum(m["flip"] for m in modes)
    row["averaging_steps"] = sum(m["averaging"] for m in modes)
    row["max_expert_spread_deg"] = max(m["spread"] for m in modes)
    # visibility
    if task.name == "lidar":
        seen = [rays_on(task.lidar, states[t], j) for t in window]
        row["rays_on_hit_obstacle_per_step"] = seen
        row["steps_hit_obstacle_seen"] = sum(s > 0 for s in seen)
        row["hit_obstacle_seen_at_last_step"] = seen[-1] > 0
    size, W = env.config.image_size, env.config.world_size
    row["hit_obstacle_radius"] = float(env.obstacles[j, 2])
    row["hit_obstacle_radius_px"] = max(1, int(round(env.obstacles[j, 2] / W * (size - 1))))
    # primary label
    if task.name == "lidar" and row["steps_hit_obstacle_seen"] == 0:
        label = "not_seen"
    elif row["averaging_steps"] > 0:
        label = "averaging"
    elif row["expert_recovers_from_10_before"] and row["err_window_mean"] > 2 * row["err_expert_path_near_mean"]:
        label = "compounding"
    else:
        label = "other"
    row["label"] = label
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("lidar", "visual"), required=True)
    parser.add_argument("--runs", default=None, help="visual only: run-dir pattern with {seed}, e.g. runs/margin/m0p30_s{seed}")
    parser.add_argument("--expert-margin", type=float, default=0.05,
                        help="safety margin of the expert used for labels and takeover (default: the original 0.05)")
    parser.add_argument("--out-name", default=None, help="output folder name under runs/diagnostics/failures/")
    args = parser.parse_args()
    global EXPERT
    EXPERT = VelocityObstacleExpert(safety_margin=args.expert_margin)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    if args.task == "lidar":
        scenes = json.loads(Path("data/il/manifest.json").read_text())["dev"]["seeds"][:100]
        seeds = (0, 1, 2)
    else:
        scenes = [r.seed for r in read_manifest("data/expert_dev200")[1]]
        seeds = (42, 43, 44)
    out = OUT / (args.out_name or args.task)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        task, rng = Task(args.task, seed, device, args.runs), np.random.default_rng(seed)
        for i, scene in enumerate(scenes):
            row = analyse_scene(task, scene, rng)
            row["training_seed"] = seed
            rows.append(row)
            if row["outcome"] == "collision":
                print(seed, scene, row["label"], f"err win {row['err_window_mean']:.3f} vs exp {row['err_expert_path_mean']:.3f}",
                      "recover@-10", row["expert_recovers_from_10_before"], "avg", row["averaging_steps"], flush=True)
    (out / "episodes.json").write_text(json.dumps(rows, indent=1) + "\n")
    keys = sorted({k for r in rows for k in r if not isinstance(r[k], list)})
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summarise(rows, out)


def summarise(rows, out) -> None:
    col = [r for r in rows if r["outcome"] == "collision"]
    succ = [r for r in rows if r["outcome"] == "success"]
    s = {
        "episodes": len(rows), "outcomes": {k: sum(r["outcome"] == k for r in rows) for k in ("success", "collision", "timeout")},
        "collisions_analysed": len(col),
        "labels": {k: sum(r["label"] == k for r in col) for k in ("not_seen", "averaging", "compounding", "other")},
        "flags": {
            "any_flip_in_window": sum(r["flip_steps"] > 0 for r in col),
            "any_averaging_in_window": sum(r["averaging_steps"] > 0 for r in col),
            "expert_recovers_from_10_before": sum(r["expert_recovers_from_10_before"] for r in col),
            "expert_recovers_from_1_before": sum(r["expert_recovers_from_1_before"] for r in col),
            "never_recoverable_on_bc_path": sum(r["latest_recoverable_steps_before_impact"] is None for r in col),
        },
        "error_means": {
            "bc_on_expert_path_collision_scenes": float(np.mean([r["err_expert_path_mean"] for r in col])),
            "bc_on_expert_path_near_obstacles_collision_scenes": float(np.mean([r["err_expert_path_near_mean"] for r in col])),
            "bc_on_expert_path_success_scenes": float(np.mean([r["err_expert_path_mean"] for r in succ])) if succ else None,
            "bc_own_path_early_collision_scenes": float(np.mean([r["err_early_mean"] for r in col])),
            "bc_own_path_last10_collision_scenes": float(np.mean([r["err_window_mean"] for r in col])),
            "bc_own_path_success_scenes": float(np.mean([r["err_bc_path_mean"] for r in succ])) if succ else None,
        },
        "latest_recoverable_steps_before_impact_median": float(np.median(
            [r["latest_recoverable_steps_before_impact"] for r in col if r["latest_recoverable_steps_before_impact"] is not None])),
        "hit_obstacle_radius_px_median": float(np.median([r["hit_obstacle_radius_px"] for r in col])),
    }
    if col and "steps_hit_obstacle_seen" in col[0]:
        s["visibility"] = {
            "never_seen_in_last10": sum(r["steps_hit_obstacle_seen"] == 0 for r in col),
            "seen_at_last_step": sum(r["hit_obstacle_seen_at_last_step"] for r in col),
            "median_steps_seen_of_10": float(np.median([r["steps_hit_obstacle_seen"] for r in col])),
        }
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
