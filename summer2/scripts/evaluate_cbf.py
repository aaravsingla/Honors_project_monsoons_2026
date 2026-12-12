"""CBF safety-filter benchmark: learned policies with and without the filter.

For every (policy, training seed, filter mode, obstacle speed) this rolls out the
200 locked test scenes (data/expert_test200, seeds 60000+) and logs, per episode,
the outcome, how often and how much the filter changed the action, how often the
QP had to be relaxed, and the true minimum clearance to any obstacle.

Policies
  bc          visual Behaviour Cloning               runs/bc_s{seed}/checkpoint_best.pt
  gail_dev    BC-reg. PPO-GAIL, dev-selected (RL)    runs/gail_final_s{seed}/checkpoint_best.pt
  gail_final  BC-reg. PPO-GAIL, final iterate (RL)   runs/gail_final_s{seed}/checkpoint_last.pt
  go_to_goal  reference: drive straight at the goal, ignores obstacles (no training seed)

Filter modes
  none              raw policy action
  gt                CBF on simulator geometry + true obstacle velocities (upper bound)
  perceived         CBF on obstacles detected from the RGB frame + tracker velocities, no margin
  perceived_margin  as above, obstacles inflated by the measured perception-error bound

Obstacle speeds 0 (the original static task), 0.25 and 0.5 (x the robot's max speed).
The learned policies were trained on static scenes only and see a single frame.

Example (about 25 min on a 10-core laptop):
  python -m scripts.evaluate_cbf --workers 9
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

POLICIES = ("bc", "gail_dev", "gail_final", "go_to_goal")
MODES = ("none", "gt", "perceived", "perceived_margin")
SPEEDS = (0.0, 0.25, 0.5)
TRAINING_SEEDS = (42, 43, 44)
INTERVENTION_THRESHOLD = 1e-2  # m/s; below this the change is just the speed-polygon rounding


@dataclass
class EpisodeLog:
    policy: str
    training_seed: int
    mode: str
    obstacle_speed: float
    scene_seed: int
    outcome: str
    steps: int
    intervened_steps: int
    mean_intervention: float
    relaxed_steps: int
    min_true_clearance: float
    mean_solve_ms: float


# ----------------------------------------------------------------- worker state

_CACHE: dict = {}


def _load_policy(name: str, seed: int, runs_dir: Path):
    import torch

    from scripts.benchmark import load_bc_policy, load_gail_policy

    key = (name, seed)
    if key not in _CACHE:
        device = torch.device("cpu")
        if name == "bc":
            _CACHE[key] = load_bc_policy(runs_dir / f"bc_s{seed}" / "checkpoint_best.pt", device)
        elif name == "gail_dev":
            _CACHE[key] = load_gail_policy(runs_dir / f"gail_final_s{seed}" / "checkpoint_best.pt", device)
        elif name == "gail_final":
            _CACHE[key] = load_gail_policy(runs_dir / f"gail_final_s{seed}" / "checkpoint_last.pt", device)
        else:
            raise ValueError(name)
    return _CACHE[key]


def _load_perception(path: Path):
    from src.perception import ObstaclePerception

    if "perception" not in _CACHE:
        _CACHE["perception"] = ObstaclePerception.from_checkpoint(path, device="cpu")
    return _CACHE["perception"]


def _go_to_goal(env):
    def policy(_observation):
        direction = env.goal_pos - env.robot_pos
        return direction / max(float(np.linalg.norm(direction)), 1e-9)

    return policy


# ------------------------------------------------------------------- rollouts


def run_episode(env, policy, cbf, mode, speed, scene_seed, perception=None, margin=0.0, record=False):
    """One episode; returns (outcome, steps, stats dict, optional per-step record)."""
    from src.perception import ObstacleTracker

    observation, _ = env.reset(seed=scene_seed, num_obstacles=5, obstacle_speed=speed)
    tracker = ObstacleTracker(dt=env.config.dt) if mode.startswith("perceived") else None
    interventions, relaxed, solve_ms = [], 0, []
    min_clearance = math.inf
    trace = {"position": [env.robot_pos.tolist()], "true_clearance": [], "filter_barrier": [], "intervention": [], "obstacles": [env.obstacles.tolist()]}
    while True:
        nominal = env.clip_action(np.asarray(policy(observation), dtype=np.float32)).astype(float)
        action, barrier = nominal, math.nan
        if mode != "none":
            if mode == "gt":
                obstacles, velocities, use_margin = env.obstacles, env.effective_obstacle_velocities(), 0.0
            else:
                obstacles, velocities = tracker.update(perception(observation))
                use_margin = margin if mode == "perceived_margin" else 0.0
            result = cbf(nominal, env.robot_pos, obstacles, velocities, margin=use_margin)
            action, barrier = result.action, result.min_barrier
            relaxed += result.status == "relaxed"
            solve_ms.append(result.solve_time_ms)
            if result.intervention > INTERVENTION_THRESHOLD:
                interventions.append(result.intervention)
        observation, _, terminated, truncated, info = env.step(action)
        clearance = float(np.min(np.linalg.norm(env.obstacles[:, :2] - env.robot_pos, axis=1) - env.obstacles[:, 2] - env.config.robot_radius))
        min_clearance = min(min_clearance, clearance)
        if record:
            trace["position"].append(env.robot_pos.tolist())
            trace["obstacles"].append(env.obstacles.tolist())
            trace["true_clearance"].append(clearance)
            trace["filter_barrier"].append(barrier)
            trace["intervention"].append(float(np.linalg.norm(np.asarray(action) - nominal)))
        if terminated or truncated:
            stats = {
                "intervened_steps": len(interventions),
                "mean_intervention": float(np.mean(interventions)) if interventions else 0.0,
                "relaxed_steps": relaxed,
                "min_true_clearance": min_clearance,
                "mean_solve_ms": float(np.mean(solve_ms)) if solve_ms else 0.0,
            }
            return str(info["outcome"]), int(info["steps"]), stats, (trace if record else None)


def run_job(job: dict) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    from src.cbf_filter import CBFConfig, CBFSafetyFilter
    from src.env import NavEnv

    env = NavEnv()
    cbf = CBFSafetyFilter(CBFConfig(gamma=job["gamma"]))
    if job["policy"] == "go_to_goal":
        policy = _go_to_goal(env)
    else:
        policy = _load_policy(job["policy"], job["training_seed"], Path(job["runs_dir"]))
    perception = _load_perception(Path(job["perception"])) if job["mode"].startswith("perceived") else None
    margin = job["margin_dynamic"] if job["speed"] > 0 else job["margin_static"]
    logs = []
    for scene_seed in job["scene_seeds"]:
        outcome, steps, stats, _ = run_episode(env, policy, cbf, job["mode"], job["speed"], scene_seed, perception, margin)
        logs.append(asdict(EpisodeLog(job["policy"], job["training_seed"], job["mode"], job["speed"], scene_seed, outcome, steps, **stats)))
    return logs


# ------------------------------------------------------------------- analysis


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a: list[bool], b: list[bool]) -> float:
    """Two-sided exact McNemar p-value for paired booleans."""
    n01 = sum(x and not y for x, y in zip(a, b))
    n10 = sum(y and not x for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5**n)


def summarise(rows: list[dict]) -> dict:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["policy"], r["mode"], r["obstacle_speed"]), []).append(r)
    summary = {}
    for (policy, mode, speed), items in sorted(groups.items()):
        by_seed: dict[int, list[dict]] = {}
        for r in items:
            by_seed.setdefault(r["training_seed"], []).append(r)
        rate = lambda rs, o: sum(r["outcome"] == o for r in rs) / len(rs)  # noqa: E731
        per_seed = {
            o: [rate(rs, o) for rs in by_seed.values()] for o in ("success", "collision", "timeout")
        }
        total_steps = sum(r["steps"] for r in items)
        n = len(items)
        collisions = sum(r["outcome"] == "collision" for r in items)
        summary[f"{policy}|{mode}|{speed}"] = {
            "policy": policy, "mode": mode, "obstacle_speed": speed, "episodes": n, "training_seeds": len(by_seed),
            **{f"{o}_mean": float(np.mean(v)) for o, v in per_seed.items()},
            **{f"{o}_std": float(np.std(v)) for o, v in per_seed.items()},
            "collision_ci95_pooled": wilson(collisions, n),
            "intervention_rate": sum(r["intervened_steps"] for r in items) / total_steps,
            "mean_intervention": float(np.mean([r["mean_intervention"] for r in items if r["intervened_steps"]] or [0.0])),
            "relaxed_step_rate": sum(r["relaxed_steps"] for r in items) / total_steps,
            "episodes_with_relaxation": sum(r["relaxed_steps"] > 0 for r in items),
            "collisions_without_relaxation": sum(r["outcome"] == "collision" and r["relaxed_steps"] == 0 for r in items),
            "min_true_clearance": float(min(r["min_true_clearance"] for r in items)),
            "mean_solve_ms": float(np.mean([r["mean_solve_ms"] for r in items])),
        }
    return summary


def paired_tests(rows: list[dict]) -> list[dict]:
    """Collision: none vs each filter mode, same policy/seed/scene (pooled over seeds)."""
    index = {(r["policy"], r["training_seed"], r["mode"], r["obstacle_speed"], r["scene_seed"]): r for r in rows}
    tests = []
    for policy in sorted({r["policy"] for r in rows}):
        for speed in sorted({r["obstacle_speed"] for r in rows}):
            for mode in MODES[1:]:
                keys = [k for k in index if k[0] == policy and k[2] == "none" and k[3] == speed]
                pairs = [(index[k]["outcome"] == "collision", index[(k[0], k[1], mode, k[3], k[4])]["outcome"] == "collision")
                         for k in keys if (k[0], k[1], mode, k[3], k[4]) in index]
                if not pairs:
                    continue
                a, b = zip(*pairs)
                tests.append({"policy": policy, "obstacle_speed": speed, "mode": mode, "pairs": len(pairs),
                              "collision_none": float(np.mean(a)), "collision_filtered": float(np.mean(b)),
                              "mcnemar_p": mcnemar_exact(list(a), list(b))})
    return tests


def write_markdown(summary: dict, tests: list[dict], meta: dict, path: Path) -> None:
    pct = lambda m, s: f"{m*100:.1f} ± {s*100:.1f}"  # noqa: E731
    lines = [
        "# CBF safety-filter benchmark", "",
        f"- Scenes: locked test set `{meta['manifest']}` ({meta['episodes_per_job']} scenes, 5 obstacles), identical across all rows.",
        f"- Learned policies: 3 training seeds {list(TRAINING_SEEDS)}; numbers are mean ± std over seeds (go_to_goal has no seed).",
        f"- CBF: discrete-time, gamma = {meta['gamma']}, 1 mm numerical buffer. Perception margins from `runs/perception/metrics.json`:"
        f" static {meta['margin_static']:.3f}, moving {meta['margin_dynamic']:.3f} (world units).",
        "- `collisions w/o relaxation` = collisions in episodes where every QP was feasible, i.e. where the guarantee's"
        " assumptions on the *filter's* geometry held. For `gt` this must be 0; for `perceived*` a non-zero value means"
        " the perception error exceeded the margin or an obstacle was missed.", "",
    ]
    for speed in SPEEDS:
        lines += [f"## Obstacle speed {speed}", "",
                  "| Policy | Filter | Success % | Collision % | Timeout % | Intervened steps % | Mean change (m/s) | Relaxed steps % | Collisions w/o relaxation | Min true clearance |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for key, s in summary.items():
            if s["obstacle_speed"] != speed:
                continue
            lines.append(
                f"| {s['policy']} | {s['mode']} | {pct(s['success_mean'], s['success_std'])} | {pct(s['collision_mean'], s['collision_std'])} | "
                f"{pct(s['timeout_mean'], s['timeout_std'])} | {s['intervention_rate']*100:.1f} | {s['mean_intervention']:.3f} | "
                f"{s['relaxed_step_rate']*100:.2f} | {s['collisions_without_relaxation']} | {s['min_true_clearance']:.3f} |")
        lines.append("")
    lines += ["## Paired collision tests (exact McNemar, none vs filter, same scenes, pooled over seeds)", "",
              "| Policy | Speed | Filter | Pairs | Collision none | Collision filtered | p |", "|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['policy']} | {t['obstacle_speed']} | {t['mode']} | {t['pairs']} | {t['collision_none']*100:.1f}% | "
                     f"{t['collision_filtered']*100:.1f}% | {t['mcnemar_p']:.2g} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policies = [p for p in POLICIES if any(s["policy"] == p for s in summary.values())]
    colors = {"none": "#9aa0a6", "gt": "#1a73e8", "perceived": "#f29900", "perceived_margin": "#188038"}
    fig, axes = plt.subplots(2, len(SPEEDS), figsize=(5 * len(SPEEDS), 7.5), sharey="row")
    width = 0.2
    for col, speed in enumerate(SPEEDS):
        for row, metric in enumerate(("collision", "success")):
            ax = axes[row, col]
            for m, mode in enumerate(MODES):
                means = [summary.get(f"{p}|{mode}|{speed}", {}).get(f"{metric}_mean", np.nan) * 100 for p in policies]
                stds = [summary.get(f"{p}|{mode}|{speed}", {}).get(f"{metric}_std", 0) * 100 for p in policies]
                ax.bar(np.arange(len(policies)) + (m - 1.5) * width, means, width, yerr=stds, color=colors[mode], label=mode, capsize=2)
            ax.set_xticks(np.arange(len(policies)), policies, fontsize=8)
            ax.set_title(f"{metric} rate, obstacle speed {speed}", fontsize=10)
            ax.set_ylabel("%" if col == 0 else "")
            ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("data/expert_test200"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--perception", type=Path, default=Path("runs/perception/checkpoint.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cbf_benchmark"))
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--modes", nargs="+", default=list(MODES))
    parser.add_argument("--speeds", type=float, nargs="+", default=list(SPEEDS))
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--episodes", type=int, default=None, help="use only the first N test scenes (debugging)")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()

    from src.dataset import read_manifest
    from src.utils import ensure_directory

    _, records = read_manifest(args.manifest)
    scene_seeds = [r.seed for r in records][: args.episodes]
    needs_perception = any(mode.startswith("perceived") for mode in args.modes)
    metrics = (json.loads((args.perception.parent / "metrics.json").read_text()) if needs_perception
               else {"cbf_margin_static": 0.0, "cbf_margin_dynamic": 0.0})
    output = ensure_directory(args.output_dir)
    jobs = []
    for policy in args.policies:
        for seed in ([0] if policy == "go_to_goal" else TRAINING_SEEDS):
            for mode in args.modes:
                for speed in args.speeds:
                    jobs.append({"policy": policy, "training_seed": seed, "mode": mode, "speed": speed,
                                 "scene_seeds": scene_seeds, "runs_dir": str(args.runs_dir), "perception": str(args.perception),
                                 "gamma": args.gamma, "margin_static": metrics["cbf_margin_static"],
                                 "margin_dynamic": metrics["cbf_margin_dynamic"]})
    print(f"{len(jobs)} jobs x {len(scene_seeds)} scenes on {args.workers} workers")
    start = time.time()
    rows: list[dict] = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, logs in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows.extend(logs)
            j = logs[0]
            print(f"  [{i}/{len(jobs)}] {j['policy']:10s} s{j['training_seed']} {j['mode']:16s} v={j['obstacle_speed']}: "
                  f"collision {np.mean([r['outcome']=='collision' for r in logs]):.2f} "
                  f"success {np.mean([r['outcome']=='success' for r in logs]):.2f} ({time.time()-start:.0f}s)", flush=True)

    with (output / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    tests = paired_tests(rows)
    meta = {"manifest": str(args.manifest), "episodes_per_job": len(scene_seeds), "gamma": args.gamma,
            "margin_static": metrics["cbf_margin_static"], "margin_dynamic": metrics["cbf_margin_dynamic"]}
    (output / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary, "paired_tests": tests}, indent=2) + "\n")
    write_markdown(summary, tests, meta, output / "results.md")
    plot(summary, output / "cbf_benchmark.png")
    print(f"Done in {time.time()-start:.0f}s -> {output}/results.md")


if __name__ == "__main__":
    main()
