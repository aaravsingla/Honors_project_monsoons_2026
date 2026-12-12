"""Report add-ons (see docs/add_on.md). Extends existing results with the newer policies only.

Already done before (not repeated): density sweep, CBF benchmark and locked-test numbers for
the expert, visual BC (250 demos) and BC-reg PPO-GAIL (runs/benchmark_multiseed, runs/cbf_benchmark).
New policies added here:
  bc1000    runs/visual_scaling/n1000_s{seed}   BC on 1000 demos
  bc_m0p30  runs/margin/m0p30_s{seed}           BC on 250 demos from a 0.3-margin expert
  dagger    runs/visual_dagger/s{seed}_r3       fast visual DAgger, final round (when finished)

  python -m scripts.addon_eval sweep   [--policies ...]   # 1: densities 3/5/8/10, seeds 7000+ (as before)
  python -m scripts.addon_eval test    [--policies ...]   # 4+10: locked test once, CBF none/gt/perceived_margin
  python -m scripts.addon_eval scaling                    # 6: one success-vs-expert-data figure
  python -m scripts.addon_eval gallery [--better bc1000]  # 11: BC crash / expert / better policy, dev scenes
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

OUT = Path("runs/addon")
SEEDS = (42, 43, 44)
RUNS = {"bc250": "runs/bc_s{s}", "bc1000": "runs/visual_scaling/n1000_s{s}",
        "bc_m0p30": "runs/margin/m0p30_s{s}", "dagger": "runs/visual_dagger/s{s}_r3"}
LABEL = {"bc250": "BC, 250 demos", "bc1000": "BC, 1000 demos", "bc_m0p30": "BC, 250 demos, margin 0.3",
         "dagger": "DAgger (BC-1000 + 750 rollouts)", "expert": "VO expert"}
DENSITIES = (3, 5, 8, 10)


def _policy(name, seed):
    import torch
    from scripts.benchmark import load_bc_policy
    torch.set_num_threads(1)
    return load_bc_policy(Path(RUNS[name].format(s=seed)) / "checkpoint_best.pt", torch.device("cpu"))


def _sweep_job(job):
    from src.evaluate import evaluate_policy
    _, s = evaluate_policy(_policy(job["p"], job["s"]), num_obstacles=job["d"], seeds=list(range(7000, 7100)))
    return {**job, "success": s["success_rate"], "collision": s["collision_rate"], "timeout": s["timeout_rate"]}


def sweep(policies, workers):
    jobs = [{"p": p, "s": s, "d": d} for p in policies for s in SEEDS for d in DENSITIES]
    with mp.Pool(workers) as pool:
        rows = pool.map(_sweep_job, jobs)
    old = json.loads(Path("runs/benchmark_multiseed/robustness_multiseed.json").read_text())["methods"]
    path = OUT / "sweep.json"
    prev = json.loads(path.read_text())["rows"] if path.exists() else []
    rows = [r for r in prev if r["p"] not in policies] + rows
    path.write_text(json.dumps({"rows": rows}, indent=1) + "\n")
    lines = ["| Method | " + " | ".join(f"{d} obs" for d in DENSITIES) + " |", "|---" * 5 + "|"]
    ref = {"expert": "VO expert (existing)", "bc": "BC, 250 demos (existing)", "gail_dev_selected": "PPO-GAIL dev-selected (existing)"}
    for k, lab in ref.items():
        if k in old:
            lines.append(f"| {lab} | " + " | ".join(_fmt_old(old[k][str(d)]) for d in DENSITIES) + " |")
    for p in [p for p in RUNS if any(r["p"] == p for r in rows)]:
        cells = []
        for d in DENSITIES:
            v = [r["success"] for r in rows if r["p"] == p and r["d"] == d]
            cells.append(f"{100*np.mean(v):.0f}% ± {100*np.std(v):.0f}")
        lines.append(f"| {LABEL[p]} | " + " | ".join(cells) + " |")
    (OUT / "sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _plot_sweep(old, rows)


def _fmt_old(v):
    a = v.get("aggregate", v)
    return f"{100*a['mean']:.0f}% ± {100*a.get('std', 0):.0f}" if "mean" in a else f"{100*a.get('success_rate', a.get('success', 0)):.0f}%"


def _plot_sweep(old, rows):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, lab, st in (("expert", "VO expert", "k--"), ("bc", "BC, 250 demos", "o-"), ("gail_dev_selected", "PPO-GAIL (dev-sel.)", "s:")):
        if k in old:
            y = [old[k][str(d)].get("aggregate", old[k][str(d)]) for d in DENSITIES]
            y = [100 * (a["mean"] if "mean" in a else a.get("success_rate", 0)) for a in y]
            ax.plot(DENSITIES, y, st, label=lab)
    for p in [p for p in RUNS if any(r["p"] == p for r in rows)]:
        m = [100 * np.mean([r["success"] for r in rows if r["p"] == p and r["d"] == d]) for d in DENSITIES]
        e = [100 * np.std([r["success"] for r in rows if r["p"] == p and r["d"] == d]) for d in DENSITIES]
        ax.errorbar(DENSITIES, m, yerr=e, marker="^", capsize=3, label=LABEL[p])
    ax.set_xlabel("obstacles per scene"); ax.set_ylabel("success % (100 scenes, mean over 3 seeds)")
    ax.set_xticks(DENSITIES); ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_ylim(0, 102)
    fig.tight_layout(); fig.savefig(OUT / "density_sweep_visual.png", dpi=160)


def _test_job(job):
    import torch
    from scripts.evaluate_cbf import run_episode
    from src.cbf_filter import CBFConfig, CBFSafetyFilter
    from src.env import NavEnv
    from src.perception import ObstaclePerception
    torch.set_num_threads(1)
    env, cbf = NavEnv(), CBFSafetyFilter(CBFConfig(gamma=0.5))
    pol = _policy(job["p"], job["s"])
    per = ObstaclePerception.from_checkpoint("runs/perception/checkpoint.pt", device="cpu") if job["mode"] == "perceived_margin" else None
    out = []
    for sc in job["scenes"]:
        o, steps, st, _ = run_episode(env, pol, cbf, job["mode"], 0.0, sc, per, job["margin"])
        out.append({"policy": job["p"], "training_seed": job["s"], "mode": job["mode"], "scene_seed": sc,
                    "outcome": o, "steps": steps, **st})
    return out


def _wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def _mcnemar(a, b):
    n01 = sum(x and not y for x, y in zip(a, b)); n10 = sum(y and not x for x, y in zip(a, b)); n = n01 + n10
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) * 0.5 ** n)


def test(policies, workers):
    from src.dataset import read_manifest
    scenes = [r.seed for r in read_manifest("data/expert_test200")[1]]
    margin = json.loads(Path("runs/perception/metrics.json").read_text())["cbf_margin_static"]
    jobs = [{"p": p, "s": s, "mode": m, "scenes": scenes, "margin": margin}
            for p in policies for s in SEEDS for m in ("none", "gt", "perceived_margin")]
    with mp.Pool(workers) as pool:
        rows = [r for part in pool.map(_test_job, jobs) for r in part]
    path = OUT / "test_episodes.json"
    prev = json.loads(path.read_text()) if path.exists() else []
    rows = [r for r in prev if r["policy"] not in policies] + rows
    path.write_text(json.dumps(rows) + "\n")
    # existing BC-250 / GAIL rows from the CBF benchmark (same scenes, same code)
    with open("runs/cbf_benchmark/episodes.csv") as f:
        old = [r for r in csv.DictReader(f) if float(r["obstacle_speed"]) == 0.0 and r["mode"] in ("none", "gt", "perceived_margin")
               and r["policy"] in ("bc", "gail_dev")]
    allrows = [{**r, "policy": {"bc": "bc250", "gail_dev": "gail_dev"}[r["policy"]], "training_seed": int(r["training_seed"]),
                "scene_seed": int(r["scene_seed"])} for r in old] + rows
    label = dict(LABEL, gail_dev="PPO-GAIL, dev-selected")
    lines = ["Locked test set (200 scenes, seeds 60000+), static obstacles. Mean ± sd over 3 training seeds; "
             "Wilson 95 % CI on the pooled 600 episodes.", "",
             "| Policy | Filter | Success % | Pooled 95 % CI | Collision % | Timeout % |", "|---|---|---|---|---|---|"]
    order = ["bc250", "gail_dev"] + [p for p in RUNS if p != "bc250" and any(r["policy"] == p for r in allrows)]
    for p in order:
        for m in ("none", "gt", "perceived_margin"):
            rs = [r for r in allrows if r["policy"] == p and r["mode"] == m]
            if not rs:
                continue
            per = [np.mean([r["outcome"] == "success" for r in rs if r["training_seed"] == s]) for s in SEEDS]
            col = [np.mean([r["outcome"] == "collision" for r in rs if r["training_seed"] == s]) for s in SEEDS]
            to = [np.mean([r["outcome"] == "timeout" for r in rs if r["training_seed"] == s]) for s in SEEDS]
            k = sum(r["outcome"] == "success" for r in rs); lo, hi = _wilson(k, len(rs))
            lines.append(f"| {label[p]} | {m} | {100*np.mean(per):.1f} ± {100*np.std(per):.1f} | [{100*lo:.1f}, {100*hi:.1f}] | "
                         f"{100*np.mean(col):.1f} | {100*np.mean(to):.1f} |")
    lines += ["", "Paired exact McNemar vs BC-250, no filter, same scenes and training seed:", "",
              "| Policy | Seed | Δ success (pp) | p |", "|---|---|---|---|"]
    def outc(p, s):
        rs = sorted([r for r in allrows if r["policy"] == p and r["mode"] == "none" and r["training_seed"] == s], key=lambda r: r["scene_seed"])
        return [r["outcome"] == "success" for r in rs]
    for p in order[2:]:
        for s in SEEDS:
            a, b = outc("bc250", s), outc(p, s)
            lines.append(f"| {label[p]} | {s} | {100*(np.mean(b)-np.mean(a)):+.1f} | {_mcnemar(a, b):.4f} |")
    (OUT / "test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def scaling():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    lid = json.loads(Path("runs/diagnostics/scaling.json").read_text())
    vis = json.loads(Path("runs/diagnostics/visual_scaling/results.json").read_text())["summary"]
    mar = json.loads(Path("runs/diagnostics/margin/bc_results.json").read_text())["summary"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    n = sorted(int(k) for k in lid)
    ax.errorbar(n, [100 * lid[str(k)]["success_mean"] for k in n], yerr=[100 * lid[str(k)]["success_std"] for k in n],
                marker="o", capsize=3, label="Lidar BC (8 obstacles)")
    n = sorted(int(k) for k in vis)
    ax.errorbar(n, [100 * vis[str(k)]["dev_success"]["mean"] for k in n], yerr=[100 * vis[str(k)]["dev_success"]["std"] for k in n],
                marker="s", capsize=3, label="Visual BC (5 obstacles)")
    m = mar["0.3"]["success"]
    ax.errorbar([250], [100 * m["mean"]], yerr=[100 * m["std"]], marker="*", ms=12, ls="none", capsize=3,
                label="Visual BC, expert margin 0.3")
    dg = Path("runs/diagnostics/visual_dagger/summary.json")
    if dg.exists():
        d = json.loads(dg.read_text())
        rs = sorted(d, key=int)
        xs = [1000] + [d[r]["total_episodes"]["mean"] for r in rs]
        ys = [100 * vis["1000"]["dev_success"]["mean"]] + [100 * d[r]["dev_success"]["mean"] for r in rs]
        es = [100 * vis["1000"]["dev_success"]["std"]] + [100 * d[r]["dev_success"]["std"] for r in rs]
        ax.errorbar(xs, ys, yerr=es, marker="D", capsize=3, label="Visual DAgger (from BC-1000, +250 rollouts/round)")
    ax.axhline(99.0, color="C0", ls=":", lw=1); ax.axhline(100, color="C1", ls=":", lw=1)
    ax.text(26, 95, "experts (99 % lidar, 100 % visual)", fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(20, 2200); ax.set_xlabel("expert-labelled episodes (log scale)"); ax.set_ylabel("success % on dev scenes")
    ax.set_ylim(0, 105); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "scaling_combined.png", dpi=160)
    print("wrote", OUT / "scaling_combined.png")


def gallery(better, k=3):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from src.dataset import read_manifest
    from src.env import NavEnv
    from src.evaluate import rollout_episode
    from src.expert import VelocityObstacleExpert
    import torch
    torch.set_num_threads(4)
    scenes = [r.seed for r in read_manifest("data/expert_dev200")[1]]
    bc, bt = _policy("bc250", 42), _policy(better, 42)
    env, ex = NavEnv(), VelocityObstacleExpert()
    picked = []
    for sc in scenes:
        a = rollout_episode(env, bc, seed=sc, num_obstacles=5, episode=0)
        if a.outcome != "collision":
            continue
        b = rollout_episode(env, bt, seed=sc, num_obstacles=5, episode=0)
        if b.outcome != "success":
            continue
        e = rollout_episode(env, lambda _o: ex.act(env), seed=sc, num_obstacles=5, episode=0)
        picked.append((sc, a, e, b))
        if len(picked) == k:
            break
    fig, axes = plt.subplots(k, 3, figsize=(10, 3.4 * k))
    for row, (sc, *eps) in zip(axes, picked):
        for axx, ep, title, col in zip(row, eps, ("BC, 250 demos", "VO expert", LABEL[better]), ("0.4", "C2", "C0")):
            for x, y, r in ep.obstacle_geometry:
                axx.add_patch(Circle((x, y), r, color="#e57f75"))
            t = np.asarray(ep.trajectory)
            axx.plot(t[:, 0], t[:, 1], color=col, lw=2); axx.plot(1, 1, "o", color="C0"); axx.plot(9, 9, "*", color="g", ms=14)
            if ep.outcome == "collision":
                axx.add_patch(Circle(t[-1], 0.25, fill=False, color="k", lw=1.5))
            axx.set_xlim(0, 10); axx.set_ylim(0, 10); axx.set_aspect("equal")
            axx.set_title(f"{title}\nscene {sc}: {ep.outcome}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / f"failure_gallery_{better}.png", dpi=150)
    print("scenes", [p[0] for p in picked], "->", OUT / f"failure_gallery_{better}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("sweep", "test", "scaling", "gallery"))
    ap.add_argument("--policies", nargs="+", default=["bc1000", "bc_m0p30"])
    ap.add_argument("--better", default="bc1000")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"sweep": lambda: sweep(a.policies, a.workers), "test": lambda: test(a.policies, a.workers),
     "scaling": scaling, "gallery": lambda: gallery(a.better)}[a.action]()


if __name__ == "__main__":
    main()
