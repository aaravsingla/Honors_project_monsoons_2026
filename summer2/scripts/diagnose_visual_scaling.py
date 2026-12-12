"""Visual BC data-scaling curve (diagnostic test 3 on the visual task).

Data: data/expert_scaling1000 (1000 VO-expert demos, seeds 1000-2011, 5 obstacles, collected
with the unchanged scripts.collect_expert_data; its first 250 episodes are bit-identical to
data/expert_train). Nested subsets data/expert_scaling1000_n{50,100,250,500} hold only a
manifest that points at the first n episodes.

Training: the unchanged scripts.train_bc with configs/bc.yaml (40 epochs, 20 % episode-level
validation split with split_seed 2026, lowest-validation-MSE checkpoint), seeds 42/43/44.
The n = 250 runs use exactly the original training data and recipe.

Evaluation (never the locked test set):
  dev   the 200 scenes of data/expert_dev200 (5 obstacles)
  own   the training-split scenes of each run (at most the first 200 of them), to measure
        the gap between seen and unseen scenes

  python -m scripts.diagnose_visual_scaling make-subsets
  python -m scripts.diagnose_visual_scaling train --seed 42      # one process per seed
  python -m scripts.diagnose_visual_scaling evaluate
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
from src.dataset import read_manifest, split_records_by_episode
from src.evaluate import evaluate_policy

FULL = Path("data/expert_scaling1000")
SIZES = (50, 100, 250, 500, 1000)
RUNS = Path("runs/visual_scaling")
OUT = Path("runs/diagnostics/visual_scaling")


def root(n: int) -> Path:
    return FULL if n == 1000 else Path(f"data/expert_scaling1000_n{n}")


def make_subsets() -> None:
    raw = json.loads((FULL / "manifest.json").read_text())
    for n in SIZES[:-1]:
        r = root(n)
        r.mkdir(parents=True, exist_ok=True)
        episodes = [dict(e, file=f"../{FULL.name}/{e['file']}") for e in raw["episodes"][:n]]
        meta = dict(raw["metadata"], subset_of=str(FULL), subset_first_n=n)
        (r / "manifest.json").write_text(json.dumps({"metadata": meta, "episodes": episodes}, indent=2) + "\n")
        print("wrote", r)


def train(seed: int) -> None:
    for n in SIZES:
        name = f"n{n}_s{seed}"
        if (RUNS / name / "checkpoint_best.pt").exists():
            continue
        cmd = [sys.executable, "-m", "scripts.train_bc", "--config", "configs/bc.yaml", "--data-root", str(root(n)),
               "--seed", str(seed), "--run-name", name, "--runs-dir", str(RUNS)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def evaluate() -> None:
    torch.set_num_threads(4)
    device = torch.device("cpu")
    meta_dev, dev_recs = read_manifest("data/expert_dev200")
    dev_seeds = [r.seed for r in dev_recs]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in SIZES:
        meta, recs = read_manifest(root(n))
        train_recs, _ = split_records_by_episode(recs, validation_fraction=0.2, seed=2026)
        own_seeds = [r.seed for r in train_recs[:200]]
        for seed in (42, 43, 44):
            ckpt = RUNS / f"n{n}_s{seed}" / "checkpoint_best.pt"
            policy = load_bc_policy(ckpt, device)
            _, dev = evaluate_policy(policy, num_obstacles=meta_dev["num_obstacles"], seeds=dev_seeds)
            _, own = evaluate_policy(policy, num_obstacles=meta["num_obstacles"], seeds=own_seeds)
            best = json.loads((RUNS / f"n{n}_s{seed}" / "summary.json").read_text()) if (RUNS / f"n{n}_s{seed}" / "summary.json").exists() else {}
            row = {"demos": n, "seed": seed, "dev_success": dev["success_rate"], "dev_collision": dev["collision_rate"],
                   "dev_timeout": dev["timeout_rate"], "own_scenes": len(own_seeds), "own_success": own["success_rate"],
                   "train_summary": best}
            rows.append(row)
            print(n, seed, f"dev {dev['success_rate']:.3f}", f"own {own['success_rate']:.3f}", flush=True)
    summary = {}
    for n in SIZES:
        r = [x for x in rows if x["demos"] == n]
        summary[n] = {k: {"mean": float(np.mean([x[k] for x in r])), "std": float(np.std([x[k] for x in r])),
                          "per_seed": [x[k] for x in r]} for k in ("dev_success", "dev_collision", "own_success")}
    (OUT / "results.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("make-subsets", "train", "evaluate"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    {"make-subsets": make_subsets, "train": lambda: train(a.seed), "evaluate": evaluate}[a.action]()


if __name__ == "__main__":
    main()
