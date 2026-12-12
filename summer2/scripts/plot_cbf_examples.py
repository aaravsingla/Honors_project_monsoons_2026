"""Figures from real, logged CBF rollouts (no synthetic data anywhere).

  trajectories.png     same test scene: raw policy vs CBF(ground truth) vs CBF(perception + margin)
  barrier_trace.png    true clearance h(t) along those three episodes (the logged version of
                       the "barrier stays positive" plot)
  clearance_hist.png   distribution of per-episode minimum true clearance over all benchmark
                       episodes, per filter mode (reads runs/cbf_benchmark/episodes.csv)

The example scene is picked automatically as the first locked-test scene in which
the unfiltered policy collides and the perception-based filter reaches the goal;
the scene seed is printed and stored in the figure title.

  python -m scripts.plot_cbf_examples --policy bc --training-seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.benchmark import load_bc_policy, load_gail_policy
from scripts.evaluate_cbf import run_episode
from src.cbf_filter import CBFConfig, CBFSafetyFilter
from src.dataset import read_manifest
from src.env import NavEnv
from src.perception import ObstaclePerception

MODE_STYLE = {"none": ("#9aa0a6", "no filter"), "gt": ("#1a73e8", "CBF, true geometry"), "perceived_margin": ("#188038", "CBF, from pixels + margin")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=("bc", "gail_dev", "gail_final"), default="bc")
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--obstacle-speed", type=float, default=0.0)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--perception", type=Path, default=Path("runs/perception/checkpoint.pt"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("runs/cbf_benchmark"))
    parser.add_argument("--gamma", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cpu")
    if args.policy == "bc":
        policy = load_bc_policy(args.runs_dir / f"bc_s{args.training_seed}" / "checkpoint_best.pt", device)
    else:
        name = "checkpoint_best.pt" if args.policy == "gail_dev" else "checkpoint_last.pt"
        policy = load_gail_policy(args.runs_dir / f"gail_final_s{args.training_seed}" / name, device)
    perception = ObstaclePerception.from_checkpoint(args.perception)
    metrics = json.loads((args.perception.parent / "metrics.json").read_text())
    margin = metrics["cbf_margin_dynamic"] if args.obstacle_speed > 0 else metrics["cbf_margin_static"]
    env, cbf = NavEnv(), CBFSafetyFilter(CBFConfig(gamma=args.gamma))
    _, records = read_manifest(Path("data/expert_test200"))

    chosen = None
    for record in records:
        outcome, *_ = run_episode(env, policy, cbf, "none", args.obstacle_speed, record.seed)
        if outcome != "collision":
            continue
        outcome_f, *_ = run_episode(env, policy, cbf, "perceived_margin", args.obstacle_speed, record.seed, perception, margin)
        if outcome_f == "success":
            chosen = record.seed
            break
    if chosen is None:
        raise SystemExit("No scene where the raw policy collides and the filtered one succeeds.")
    traces = {}
    for mode in MODE_STYLE:
        outcome, steps, stats, trace = run_episode(env, policy, cbf, mode, args.obstacle_speed, chosen, perception, margin, record=True)
        traces[mode] = (outcome, trace)
        print(f"scene {chosen} {mode:16s} -> {outcome} in {steps} steps, min true clearance {stats['min_true_clearance']:.3f}")

    out = args.benchmark_dir
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.policy} seed {args.training_seed}, test scene {chosen}, obstacle speed {args.obstacle_speed}"

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (mode, (outcome, trace)) in zip(axes, traces.items()):
        color, label = MODE_STYLE[mode]
        for x, y, r in trace["obstacles"][0]:
            ax.add_patch(plt.Circle((x, y), r, color="#d93025", alpha=0.35 if args.obstacle_speed else 0.6))
        if args.obstacle_speed:
            for x, y, r in trace["obstacles"][-1]:
                ax.add_patch(plt.Circle((x, y), r, color="#d93025", alpha=0.8))
        path = np.array(trace["position"])
        ax.plot(path[:, 0], path[:, 1], color=color, lw=2)
        ax.plot(*path[0], "o", color="#4a8ce1"); ax.plot(9, 9, "*", color="#1e8e3e", ms=14)
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal")
        ax.set_title(f"{label}\noutcome: {outcome}", fontsize=10)
    fig.suptitle(tag, fontsize=10)
    fig.tight_layout(); fig.savefig(out / "trajectories.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for mode, (outcome, trace) in traces.items():
        color, label = MODE_STYLE[mode]
        style = {"ls": "--", "zorder": 3} if mode == "none" else {"zorder": 2}  # identical until the filter first acts
        ax.plot(trace["true_clearance"], color=color, lw=1.8, label=f"{label} ({outcome})", **style)
    ax.axhline(0, color="black", lw=1)
    ax.axhline(margin, color="#188038", lw=1, ls=":", label=f"perception margin {margin:.2f}")
    ax.set_xlabel("control step (dt = 0.15 s)"); ax.set_ylabel("true clearance h(x) to nearest obstacle")
    ax.set_title(f"Logged barrier value along one episode ({tag})", fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "barrier_trace.png", dpi=130); plt.close(fig)

    csv_path = out / "episodes.csv"
    if csv_path.exists():
        with csv_path.open() as handle:
            rows = [r for r in csv.DictReader(handle) if r["policy"] != "go_to_goal"]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
        for ax, speed in zip(axes, ("0.0", "0.25", "0.5")):
            for mode, (color, label) in {**MODE_STYLE, "perceived": ("#f29900", "CBF, from pixels, no margin")}.items():
                values = [float(r["min_true_clearance"]) for r in rows if r["mode"] == mode and r["obstacle_speed"] == speed]
                if values:
                    ax.hist(np.clip(values, -0.3, 1.5), bins=50, range=(-0.3, 1.5), histtype="step", lw=1.6, color=color, label=label)
            ax.axvline(0, color="black", lw=1)
            ax.set_title(f"obstacle speed {speed}", fontsize=10); ax.set_xlabel("episode minimum true clearance")
        axes[0].set_ylabel("episodes (all learned policies, 3 seeds)"); axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "clearance_hist.png", dpi=130); plt.close(fig)
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
