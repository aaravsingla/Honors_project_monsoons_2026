"""Does a wider expert safety margin make visual BC better? (follow-up to record_work.md)

The VO expert's safety margin (default 0.05, about 0.4 px in the 84x84 image) is changed
only through the --safety-margin flag of scripts.collect_expert_data; the default and all
existing data are unchanged. Margins: 0.05 (existing data and runs) and 0.1 / 0.2 / 0.3.

  python -m scripts.diagnose_margin expert-check          # expert alone on the 200 dev scenes
  python -m scripts.diagnose_margin collect --margin 0.2  # 250 visual demos, seeds 1000+
  python -m scripts.diagnose_margin train --margin 0.2 --seed 42
  python -m scripts.diagnose_margin evaluate              # BC on the 200 dev scenes

Dev scenes only (data/expert_dev200, seeds 40000+); never the locked test set. Collisions
are always judged with the real robot radius, so the task does not change.
Note: the 200 dev scenes are the ones the 0.05 expert solved during collection.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark import load_bc_policy
from src.dataset import read_manifest
from src.env import NavEnv
from src.evaluate import evaluate_policy
from src.expert import VelocityObstacleExpert

MARGINS = (0.05, 0.1, 0.2, 0.3)
NEW = (0.1, 0.2, 0.3)
OUT = Path("runs/diagnostics/margin")
RUNS = Path("runs/margin")
SEEDS = (42, 43, 44)


def tag(m: float) -> str:
    return f"{m:.2f}".replace(".", "p")


def data_root(m: float) -> Path:
    return Path("data/expert_scaling1000_n250") if m == 0.05 else Path(f"data/expert_margin{tag(m)}")


def run_dir(m: float, seed: int) -> Path:
    return Path(f"runs/visual_scaling/n250_s{seed}") if m == 0.05 else RUNS / f"m{tag(m)}_s{seed}"


def dev_seeds() -> tuple[list[int], int]:
    meta, recs = read_manifest("data/expert_dev200")
    return [r.seed for r in recs], int(meta["num_obstacles"])


def clearance(pos: np.ndarray, obstacles: np.ndarray, robot_radius: float = 0.25) -> float:
    return float(np.min(np.linalg.norm(obstacles[:, :2] - pos[None], axis=1) - obstacles[:, 2] - robot_radius))


def expert_check() -> None:
    seeds, n_obs = dev_seeds()
    out = {}
    for m in MARGINS:
        env, expert = NavEnv(render=False), VelocityObstacleExpert(safety_margin=m)
        eps = []
        for seed in seeds:
            env.reset(seed=seed, num_obstacles=n_obs)
            obstacles = np.asarray(env.obstacles, np.float32)
            min_clear, no_safe, steps, length = np.inf, 0, 0, 0.0
            while True:
                s = env.privileged_state()
                robot = np.asarray(s["robot_pos"], np.float32)
                goal = np.asarray(s["goal_pos"], np.float32)
                d = float(np.linalg.norm(goal - robot))
                if d > 1e-8:
                    pref = (goal - robot) / d * min(expert.preferred_speed, 1.0, d / float(s["dt"]))
                    cands = np.stack(expert._candidate_velocities(pref, float(s["max_speed"])))
                    no_safe += int(not expert._safe_mask(robot, cands, obstacles, 0.25,
                                                         np.asarray(s["obstacle_velocities"], np.float32)).any())
                prev = env.robot_pos.copy()
                _, _, term, trunc, info = env.step(expert.act(env))
                steps += 1
                length += float(np.linalg.norm(env.robot_pos - prev))
                min_clear = min(min_clear, clearance(env.robot_pos, obstacles))
                if term or trunc:
                    break
            eps.append({"seed": seed, "outcome": info["outcome"], "steps": steps, "path_length": length,
                        "min_clearance": min_clear, "no_safe_steps": no_safe})
        n = len(eps)
        succ = [e for e in eps if e["outcome"] == "success"]
        out[str(m)] = {
            "success": sum(e["outcome"] == "success" for e in eps) / n,
            "collision": sum(e["outcome"] == "collision" for e in eps) / n,
            "timeout": sum(e["outcome"] == "timeout" for e in eps) / n,
            "mean_path_length_success": float(np.mean([e["path_length"] for e in succ])),
            "mean_steps_success": float(np.mean([e["steps"] for e in succ])),
            "median_min_clearance": float(np.median([e["min_clearance"] for e in eps])),
            "episodes_with_no_safe_step": sum(e["no_safe_steps"] > 0 for e in eps),
            "no_safe_step_fraction": sum(e["no_safe_steps"] for e in eps) / sum(e["steps"] for e in eps),
        }
        print(m, json.dumps(out[str(m)]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "expert_check.json").write_text(json.dumps(out, indent=1) + "\n")


def collect(m: float) -> None:
    cmd = [sys.executable, "-m", "scripts.collect_expert_data", "--split", f"margin{tag(m)}", "--episodes", "250",
           "--seed-start", "1000", "--safety-margin", str(m)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def train(m: float, seed: int) -> None:
    rd = run_dir(m, seed)
    if (rd / "checkpoint_best.pt").exists():
        return
    cmd = [sys.executable, "-m", "scripts.train_bc", "--config", "configs/bc.yaml", "--data-root", str(data_root(m)),
           "--seed", str(seed), "--run-name", rd.name, "--runs-dir", str(rd.parent)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def demo_clearance(m: float) -> dict:
    """Median over demos of the per-episode minimum clearance (from the saved trajectory)."""
    _, recs = read_manifest(data_root(m))
    vals = []
    for r in recs:
        with np.load(data_root(m) / r.file) as e:
            obs = e["obstacle_positions"]
            vals.append(min(clearance(p, obs) for p in e["trajectory"]))
    return {"median_min_clearance": float(np.median(vals)), "mean_steps": float(np.mean([r.steps for r in recs]))}


def evaluate() -> None:
    torch.set_num_threads(4)
    seeds, n_obs = dev_seeds()
    rows = []
    for m in MARGINS:
        for seed in SEEDS:
            policy = load_bc_policy(run_dir(m, seed) / "checkpoint_best.pt", torch.device("cpu"))
            results, summ = evaluate_policy(policy, num_obstacles=n_obs, seeds=seeds)
            mins = [min(clearance(np.asarray(p), np.asarray(r.obstacle_geometry)) for p in r.trajectory) for r in results]
            succ = [r for r in results if r.outcome == "success"]
            rows.append({"margin": m, "seed": seed, "success": summ["success_rate"], "collision": summ["collision_rate"],
                         "timeout": summ["timeout_rate"], "mean_steps_success": summ["mean_steps_success"],
                         "mean_path_length_success": float(np.mean([r.path_length for r in succ])) if succ else None,
                         "median_min_clearance_success": float(np.median([c for c, r in zip(mins, results) if r.outcome == "success"])) if succ else None})
            print(json.dumps(rows[-1]), flush=True)
    summary = {}
    for m in MARGINS:
        r = [x for x in rows if x["margin"] == m]
        summary[str(m)] = {k: {"mean": float(np.mean([x[k] for x in r])), "std": float(np.std([x[k] for x in r])),
                               "per_seed": [x[k] for x in r]}
                           for k in ("success", "collision", "timeout", "mean_steps_success",
                                     "mean_path_length_success", "median_min_clearance_success")}
        summary[str(m)]["demos"] = demo_clearance(m)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bc_results.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("expert-check", "collect", "train", "evaluate"))
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.action == "expert-check":
        expert_check()
    elif a.action == "collect":
        collect(a.margin)
    elif a.action == "train":
        train(a.margin, a.seed)
    else:
        evaluate()


if __name__ == "__main__":
    main()
