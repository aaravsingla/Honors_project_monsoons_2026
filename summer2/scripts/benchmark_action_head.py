"""MSE-regression BC vs classification-head BC, on the locked test sets of both tasks.

  python -m scripts.benchmark_action_head --task visual --workers 9   # -> runs/action_head/visual/
  python -m scripts.benchmark_action_head --task lidar  --workers 9   # -> runs/action_head/lidar/

visual: bc_s{42,43,44} (MSE, configs/bc.yaml) vs bc_cls_s{42,43,44} (configs/bc_cls.yaml) on
        data/expert_test200 (200 scenes, 5 obstacles, seeds 60000+) and the density sweep of
        scripts/benchmark_multiseed (100 scenes per density, seeds 7000+). Same protocol as
        runs/benchmark_multiseed, re-run here on CPU so every row is paired on identical scenes.
lidar:  runs/il/{bc,dagger}_s{0,1,2} vs runs/il_cls/ classifier runs (hard labels, soft labels
        sigma = 0.3 chosen on dev scenes, and the absolute-grid ablation), 3 seeds each, on
        the IL locked test set (200 scenes, 8 obstacles, seeds 420000+) and the IL density sweep,
        with the expert and straight-to-goal rows for reference.

Checkpoints: BC = lowest validation loss; DAgger = dev-selected (best dev success) and final.
Statistics: mean +/- std over training seeds; paired exact McNemar vs MSE BC, per seed and pooled.
Nothing here trains or selects a model; the locked test sets are evaluated once.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

VISUAL_SEEDS = (42, 43, 44)
LIDAR_SEEDS = (0, 1, 2)
LABEL = {
    "expert": "VO expert (privileged)", "straight_to_goal": "Straight to goal",
    "bc": "BC, MSE head", "bc_cls": "BC, classifier, soft labels (σ = 0.3)",
    "bc_cls_hard": "BC, classifier, hard labels", "bc_cls_abs": "BC, classifier, hard labels, absolute grid",
    "dagger": "DAgger, MSE head", "dagger_cls": "DAgger, classifier, soft labels (σ = 0.3)",
    "dagger_cls_hard": "DAgger, classifier, hard labels",
}
LIDAR_RUNS = (  # method label, runs/ subdirectory, run-name prefix
    ("bc", "il", "bc"), ("dagger", "il", "dagger"),
    ("bc_cls", "il_cls", "bc_cls_sig0.3"), ("dagger_cls", "il_cls", "dagger_cls_sig0.3"),
    ("bc_cls_hard", "il_cls", "bc_cls"), ("dagger_cls_hard", "il_cls", "dagger_cls"), ("bc_cls_abs", "il_cls", "bc_cls_abs"),
)


def _visual_job(job: dict) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    from scripts.benchmark import load_bc_policy
    from src.evaluate import evaluate_policy

    policy = load_bc_policy(Path(job["checkpoint"]), torch.device("cpu"))
    results, _ = evaluate_policy(policy, seeds=job["scenes"], num_obstacles=job["obstacles"])
    return [{"split": job["split"], "policy": job["policy"], "checkpoint": job["ckpt_label"], "training_seed": job["seed"],
             "obstacles": job["obstacles"], "scene": r.seed, "outcome": r.outcome, "steps": r.steps,
             "path_length": round(r.path_length, 4)} for r in results]


def _jobs_visual(args) -> list[dict]:
    from src.dataset import read_manifest

    metadata, records = read_manifest(args.data / "expert_test200")
    splits = [("test", int(metadata["num_obstacles"]), [r.seed for r in records])]
    splits += [("sweep", d, list(range(7000, 7100))) for d in (3, 5, 8, 10)]
    jobs = []
    for split, obstacles, scenes in splits:
        for policy, pattern in (("bc", "bc_s{}"), ("bc_cls", "bc_cls_s{}")):
            for seed in VISUAL_SEEDS:
                path = args.runs_dir / pattern.format(seed) / "checkpoint_best.pt"
                jobs.append({"split": split, "obstacles": obstacles, "scenes": scenes, "policy": policy,
                             "checkpoint": str(path), "ckpt_label": "best-val", "seed": seed})
    return jobs


def _jobs_lidar(args) -> list[dict]:
    manifest = json.loads((args.data / "il" / "manifest.json").read_text())
    policies = [("expert", None, "-", -1), ("straight_to_goal", None, "-", -1)]
    for method, root, prefix in LIDAR_RUNS:
        for seed in LIDAR_SEEDS:
            run = args.runs_dir / root / f"{prefix}_s{seed}"
            if method.startswith("dagger"):
                policies.append((method, run / "checkpoint_best.pt", "dev-selected", seed))
                policies.append((method, run / "checkpoint_last.pt", "final", seed))
            else:
                policies.append((method, run / "checkpoint_best.pt", "best-val", seed))
    splits = [("test", manifest["test"]["num_obstacles"], manifest["test"]["seeds"])]
    splits += [("sweep", d, manifest["sweep"]["seeds"]) for d in manifest["sweep"]["densities"]]
    return [{"split": split, "obstacles": obstacles, "scenes": scenes, "policy": policy,
             "checkpoint": str(path) if path else None, "ckpt_label": label, "seed": seed}
            for split, obstacles, scenes in splits for policy, path, label, seed in policies]


def _agg(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std()), "per_seed": [round(float(v), 4) for v in a]}


def summarise(rows: list[dict]) -> dict:
    from src.il import mcnemar_exact, wilson

    keys = sorted({(r["policy"], r["checkpoint"]) for r in rows}, key=lambda k: list(LABEL).index(k[0]))
    densities = sorted({r["obstacles"] for r in rows if r["split"] == "sweep"})

    def pick(split, policy, ckpt, obstacles=None):
        return [r for r in rows if r["split"] == split and r["policy"] == policy and r["checkpoint"] == ckpt
                and (obstacles is None or r["obstacles"] == obstacles)]

    def rate(rs, outcome, seed):
        return float(np.mean([r["outcome"] == outcome for r in rs if r["training_seed"] == seed]))

    summary: dict = {"test": {}, "sweep": {}, "paired_vs_bc": []}
    for policy, ckpt in keys:
        rs = pick("test", policy, ckpt)
        seeds = sorted({r["training_seed"] for r in rs})
        k = sum(r["outcome"] == "success" for r in rs)
        summary["test"][f"{policy}|{ckpt}"] = {
            "policy": policy, "checkpoint": ckpt, "episodes": len(rs),
            **{o: _agg([rate(rs, o, s) for s in seeds]) for o in ("success", "collision", "timeout")},
            "success_ci95_pooled": wilson(k, len(rs))}
        summary["sweep"][f"{policy}|{ckpt}"] = {
            d: _agg([rate(pick("sweep", policy, ckpt, d), "success", s) for s in seeds]) for d in densities}

    bc = {(r["training_seed"], r["scene"]): r["outcome"] == "success" for r in pick("test", "bc", "best-val")}
    for policy, ckpt in keys:
        if policy in ("bc", "expert", "straight_to_goal"):
            continue
        other = {(r["training_seed"], r["scene"]): r["outcome"] == "success" for r in pick("test", policy, ckpt)}
        pairs = sorted(set(bc) & set(other))
        entry = {"method": policy, "checkpoint": ckpt, "pooled_pairs": len(pairs),
                 "pooled_diff": float(np.mean([other[p] for p in pairs]) - np.mean([bc[p] for p in pairs])),
                 "pooled_p": mcnemar_exact([bc[p] for p in pairs], [other[p] for p in pairs]), "per_seed": []}
        for s in sorted({p[0] for p in pairs}):
            sp = [p for p in pairs if p[0] == s]
            a, b = [bc[p] for p in sp], [other[p] for p in sp]
            entry["per_seed"].append({"seed": s, "diff": float(np.mean(b) - np.mean(a)), "p": mcnemar_exact(a, b)})
        summary["paired_vs_bc"].append(entry)
    return summary


def write_markdown(summary: dict, task: str, path: Path) -> None:
    pct = lambda a: f"{a['mean'] * 100:.1f} ± {a['std'] * 100:.1f} %"  # noqa: E731
    title = {"visual": "Visual BC (84×84 RGB), locked test set: 200 scenes, 5 obstacles, seeds 60000+",
             "lidar": "Lidar IL task, locked test set: 200 scenes, 8 obstacles, seeds 420000+"}[task]
    L = [f"# Action head: MSE regression vs classification ({task})", "",
         "Generated by `python -m scripts.benchmark_action_head --task " + task + "`. Do not edit by hand.", "",
         f"## {title}", "",
         "Mean ± std over training seeds. `best-val` = lowest validation loss (MSE or cross-entropy); "
         "`dev-selected` = best success on the dev scenes.", "",
         "| Method | Checkpoint | Success | Collision | Timeout | Pooled 95 % CI |", "|---|---|---|---|---|---|"]
    for s in summary["test"].values():
        lo, hi = s["success_ci95_pooled"]
        L.append(f"| {LABEL[s['policy']]} | {s['checkpoint']} | {pct(s['success'])} | {pct(s['collision'])} | "
                 f"{pct(s['timeout'])} | {lo * 100:.1f}–{hi * 100:.1f} |")
    L += ["", "## Paired vs MSE BC (exact McNemar, same scenes)", "",
          "| Method | Checkpoint | Pooled diff | Pooled p | Per seed: diff (p) |", "|---|---|---|---|---|"]
    for t in summary["paired_vs_bc"]:
        per = "; ".join(f"{e['diff'] * 100:+.1f} ({e['p']:.2g})" for e in t["per_seed"])
        L.append(f"| {LABEL[t['method']]} | {t['checkpoint']} | {t['pooled_diff'] * 100:+.1f} pp | {t['pooled_p']:.2g} | {per} |")
    L += ["", "The pooled test treats seeds × scenes as independent pairs and overstates significance; "
          "the per-seed tests are the conservative view.", "", "## Density sweep (success %)", ""]
    densities = list(next(iter(summary["sweep"].values())).keys())
    L.append("| Method | Checkpoint | " + " | ".join(f"{d} obs" for d in densities) + " |")
    L.append("|---|---|" + "---|" * len(densities))
    for key, sweep in summary["sweep"].items():
        policy, ckpt = key.split("|")
        L.append(f"| {LABEL[policy]} | {ckpt} | " + " | ".join(
            f"{sweep[d]['mean'] * 100:.0f} ± {sweep[d]['std'] * 100:.0f}" for d in densities) + " |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(summary: dict, task: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(summary["test"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.bar(range(len(keys)), [summary["test"][k]["success"]["mean"] * 100 for k in keys],
            yerr=[summary["test"][k]["success"]["std"] * 100 for k in keys], capsize=3,
            color=["#2563eb" if "_cls" in k else "#9ca3af" for k in keys])
    ax1.set_xticks(range(len(keys)), [f"{LABEL[k.split('|')[0]]}\n{k.split('|')[1]}" for k in keys], fontsize=6.5, rotation=20)
    ax1.set_ylabel("test success (%)")
    ax1.set_title(f"{task}: locked test set", fontsize=10)
    for k, sweep in summary["sweep"].items():
        densities = [int(d) for d in sweep]
        ax2.errorbar(densities, [sweep[d]["mean"] * 100 for d in sweep], yerr=[sweep[d]["std"] * 100 for d in sweep],
                     marker="o", capsize=2, label=f"{LABEL[k.split('|')[0]]} ({k.split('|')[1]})",
                     linestyle="-" if "_cls" in k else "--")
    ax2.set_xlabel("obstacles")
    ax2.set_ylabel("success (%)")
    ax2.set_title("density sweep", fontsize=10)
    ax2.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("visual", "lidar"), required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--from-csv", action="store_true", help="recompute statistics from an existing episodes.csv")
    args = parser.parse_args()
    output = args.runs_dir / "action_head" / args.task
    output.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        rows = list(csv.DictReader((output / "episodes.csv").open()))
        for r in rows:
            r["training_seed"], r["obstacles"], r["scene"] = int(r["training_seed"]), int(r["obstacles"]), int(r["scene"])
    else:
        from scripts.il_benchmark import _job as lidar_job

        jobs = _jobs_visual(args) if args.task == "visual" else _jobs_lidar(args)
        for job in jobs:
            if job["checkpoint"] and not Path(job["checkpoint"]).exists():
                raise FileNotFoundError(job["checkpoint"])
        worker = _visual_job if args.task == "visual" else lidar_job
        print(f"{len(jobs)} jobs on {args.workers} workers")
        rows = []
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, result in enumerate(pool.imap_unordered(worker, jobs), 1):
                rows.extend(result)
                print(f"  {i}/{len(jobs)}", flush=True)
        rows.sort(key=lambda r: (r["split"], r["obstacles"], r["policy"], r["checkpoint"], r["training_seed"], r["scene"]))
        with (output / "episodes.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = summarise(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    write_markdown(summary, args.task, output / "results.md")
    plot(summary, args.task, output / "comparison.png")
    print(f"Done -> {output}/results.md")


if __name__ == "__main__":
    main()
