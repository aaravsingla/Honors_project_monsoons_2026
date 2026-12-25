"""Locked-test benchmark for visual DAgger v2 and its baselines (3 seeds each).

Arms (all selected checkpoints; nothing here was selected on the test set):
  bc            runs/bc_s{seed}                       250 demos, from scratch (the reference BC)
  bc_shift      runs/bc_shift_s{seed}                 250 demos + random-shift augmentation
  bc_1000       runs/visual_scaling/n1000_s{seed}     1000 demos: equal episode budget to DAgger v2
  dagger_v1_r1  runs/visual_dagger/s{seed}_r1         test 7's fast DAgger (BC-1000 start, round 1)
  control_v2    runs/visual_dagger_v2/control_s{seed} v2 pipeline, demos only
  dagger_v2     runs/visual_dagger_v2/dagger_s{seed}  250 demos + 750 learner rollouts

Paired exact McNemar per seed on identical scenes for: dagger_v2 vs bc, bc_1000, control_v2;
bc_shift vs bc; control_v2 vs bc. Also a density sweep (100 scenes per density, seeds 7000+).

  python -m scripts.benchmark_dagger
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark import evaluate_expert, load_bc_policy, mcnemar_paired_test
from src.dataset import read_manifest
from src.evaluate import evaluate_policy
from src.expert import VelocityObstacleExpert

SEEDS = (42, 43, 44)
ARMS = {
    "bc": "runs/bc_s{s}/checkpoint_best.pt",
    "bc_shift": "runs/bc_shift_s{s}/checkpoint_best.pt",
    "bc_1000": "runs/visual_scaling/n1000_s{s}/checkpoint_best.pt",
    "dagger_v1_r1": "runs/visual_dagger/s{s}_r1/checkpoint_best.pt",
    "control_v2": "runs/visual_dagger_v2/control_s{s}/checkpoint_best.pt",
    "dagger_v2": "runs/visual_dagger_v2/dagger_s{s}/checkpoint_best.pt",
}
PAIRS = [("bc", "dagger_v2"), ("bc_1000", "dagger_v2"), ("control_v2", "dagger_v2"), ("bc", "bc_shift"),
         ("bc", "control_v2"), ("bc_1000", "dagger_v1_r1")]
SWEEP_ARMS = ("bc", "bc_shift", "bc_1000", "control_v2", "dagger_v2")
OUT = Path("runs/benchmark_dagger_v2")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta, recs = read_manifest("data/expert_test200")
    seeds, density = [r.seed for r in recs], int(meta["num_obstacles"])
    cpu = torch.device("cpu")
    _, exp = evaluate_expert(VelocityObstacleExpert(), seeds, density)
    res, store = {"expert": exp["success_rate"]}, {}
    for arm, pat in ARMS.items():
        store[arm], per = {}, {}
        for s in SEEDS:
            r, summ = evaluate_policy(load_bc_policy(Path(pat.format(s=s)), cpu), num_obstacles=density, seeds=seeds)
            store[arm][s], per[s] = r, {k: summ[k] for k in ("success_rate", "collision_rate", "timeout_rate")}
        sr = [per[s]["success_rate"] for s in SEEDS]
        res[arm] = {"per_seed": per, "success_mean": float(np.mean(sr)), "success_std": float(np.std(sr)),
                    "collision_mean": float(np.mean([per[s]["collision_rate"] for s in SEEDS]))}
        print(f"{arm:14s} {np.mean(sr):.3f} ± {np.std(sr):.3f}  {sr}", flush=True)
    res["paired"] = {}
    for a, b in PAIRS:
        res["paired"][f"{b}_vs_{a}"] = {s: mcnemar_paired_test(store[a][s], store[b][s]) for s in SEEDS}
    sweep = {}
    for d in (3, 5, 8, 10):
        sweep[d] = {}
        for arm in SWEEP_ARMS:
            sweep[d][arm] = [evaluate_policy(load_bc_policy(Path(ARMS[arm].format(s=s)), cpu), num_obstacles=d,
                                             episodes=100, seed_start=7000)[1]["success_rate"] for s in SEEDS]
    res["sweep"] = sweep
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")

    lines = [f"# Visual DAgger v2 — locked test ({len(seeds)} scenes, {density} obstacles, seeds {list(SEEDS)})", "",
             f"Expert: {exp['success_rate']:.1%}", "", "| Arm | Success (mean ± std) | Per seed | Collision |", "|---|---|---|---|"]
    for arm in ARMS:
        r = res[arm]
        per_seed = ", ".join("{:.1%}".format(r["per_seed"][s]["success_rate"]) for s in SEEDS)
        lines.append(f"| {arm} | {r['success_mean']:.1%} ± {r['success_std']:.1%} | {per_seed} | {r['collision_mean']:.1%} |")
    lines += ["", "## Paired exact McNemar (per seed: Δ success, p)", "", "| Comparison | s42 | s43 | s44 |", "|---|---|---|---|"]
    for key, per in res["paired"].items():
        cells = []
        for s in SEEDS:
            t = per[s]
            d = res[key.split("_vs_")[0]]["per_seed"][s]["success_rate"] - res[key.split("_vs_")[1]]["per_seed"][s]["success_rate"]
            cells.append(f"{d * 100:+.1f} (p={t['mcnemar_exact_p_value']:.3f}{'*' if t['significant_at_0.05'] else ''})")
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += ["", "## Density sweep (100 scenes per density, seeds 7000+; mean over 3 seeds)", "",
              "| Obstacles | " + " | ".join(SWEEP_ARMS) + " |", "|---" * (len(SWEEP_ARMS) + 1) + "|"]
    for d in sweep:
        lines.append(f"| {d} | " + " | ".join(f"{np.mean(sweep[d][a]):.1%}" for a in SWEEP_ARMS) + " |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
