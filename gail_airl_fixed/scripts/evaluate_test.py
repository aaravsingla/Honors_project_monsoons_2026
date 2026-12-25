"""Evaluate every finished run on the LOCKED test set (200 scenes, 8 obstacles, seeds 420000+).

Walks runs/final, runs/scaling and runs/baselines. Run-name convention: <method>_n<demos>_s<seed>.
Writes results/episodes.csv and results/summary.json, and prints a markdown table.

  python -m scripts.evaluate_test --workers 9
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOTS = ("runs/final", "runs/scaling", "runs/baselines")
NAME = re.compile(r"^(?P<method>[a-z_]+)_n(?P<n>\d+)_s(?P<seed>\d+)$")


def _job(job):
    import torch
    torch.set_num_threads(1)
    from scripts.il_train import load_il_policy
    from src.env import NavEnv
    from src.il import run_episode
    from src.lidar import Lidar
    env, lidar, act = NavEnv(render=False), Lidar(), load_il_policy(Path(job["ckpt"]))
    return [{**{k: job[k] for k in ("method", "n", "seed", "which")}, "scene": s,
             "outcome": run_episode(env, lidar, act, s, job["obstacles"]).outcome} for s in job["scenes"]]


def mcnemar(a, b):
    from math import comb
    n01 = sum(x and not y for x, y in zip(a, b)); n10 = sum(y and not x for x, y in zip(a, b)); n = n01 + n10
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) * 0.5 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=9)
    args = p.parse_args()
    manifest = json.loads(Path("data/il/manifest.json").read_text())
    scenes, obstacles = manifest["test"]["seeds"], manifest["test"]["num_obstacles"]
    jobs = []
    for root in ROOTS:
        for d in sorted(Path(root).glob("*")):
            m = NAME.match(d.name)
            if not m or not (d / "summary.json").exists():
                continue
            for which, f in (("dev-selected", "checkpoint_best.pt"), ("final", "checkpoint_last.pt")):
                if (d / f).exists():
                    jobs.append({"method": m["method"], "n": int(m["n"]), "seed": int(m["seed"]), "which": which,
                                 "ckpt": str(d / f), "scenes": scenes, "obstacles": obstacles})
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = [r for rs in pool.map(_job, jobs) for r in rs]
    Path("results").mkdir(exist_ok=True)
    with open("results/episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    succ = defaultdict(dict)  # (method, n, which) -> seed -> [bool]
    for r in rows:
        succ[(r["method"], r["n"], r["which"])].setdefault(r["seed"], []).append(r["outcome"] == "success")
    summary = []
    print("| demos | method | checkpoint | success % (mean ± std) | per seed | Δ vs BC (pp) | per-seed McNemar p vs BC |")
    print("|---|---|---|---|---|---|---|")
    order = {"bc": 0, "dagger": 1, "gail": 2, "airl": 3}
    for key in sorted(succ, key=lambda k: (k[1], order.get(k[0], 9), k[2])):
        method, n, which = key
        if method in ("bc", "dagger") and which == "final" and method == "bc":
            continue  # BC: best == last
        seeds = sorted(succ[key])
        rates = [100 * np.mean(succ[key][s]) for s in seeds]
        bc = succ.get(("bc", n, "dev-selected"), {})
        deltas = [100 * (np.mean(succ[key][s]) - np.mean(bc[s])) for s in seeds if s in bc]
        ps = [mcnemar(bc[s], succ[key][s]) for s in seeds if s in bc]
        rec = {"method": method, "demos": n, "checkpoint": which, "mean": float(np.mean(rates)), "std": float(np.std(rates)),
               "per_seed": [round(x, 1) for x in rates], "delta_vs_bc": float(np.mean(deltas)) if deltas else None,
               "mcnemar_p": [float(f"{x:.2g}") for x in ps]}
        summary.append(rec)
        dl = "—" if method == "bc" or not deltas else f"{np.mean(deltas):+.1f}"
        pl = "—" if method == "bc" or not ps else ", ".join(f"{x:.2g}" for x in ps)
        print(f"| {n} | {method} | {which} | {np.mean(rates):.1f} ± {np.std(rates):.1f} | {', '.join(f'{x:.1f}' for x in rates)} | {dl} | {pl} |")
    Path("results/summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
