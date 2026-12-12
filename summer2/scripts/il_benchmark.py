"""Benchmark for the IL comparison (Entry 2): BC vs DAgger vs GAIL vs AIRL.

Evaluates, on IDENTICAL scenes for every method:
  * the locked test set (200 scenes, 8 obstacles, seeds 420000+), evaluated once here;
  * an obstacle-density sweep (3, 5, 8, 10, 12, 15 obstacles; 100 scenes each, seeds 430000+).

Rows:
  expert            VO expert with privileged geometry (upper reference)
  straight_to_goal  ignores obstacles (the baseline every learner must beat)
  <method> dev-selected / final  for bc, dagger, gail, airl at training seeds 0/1/2
    (for BC both are the same model: BC is selected by validation MSE)

Statistics: mean +/- std over the 3 training seeds; pooled Wilson 95 % CI; paired exact
McNemar test of each method vs BC and vs straight_to_goal on the same scenes (pooled over seeds).

Outputs: runs/il/benchmark/{results.md, summary.json, episodes.csv, *.png}

  python -m scripts.il_benchmark --workers 9
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

METHODS = ("bc", "dagger", "gail", "airl")
SEEDS = (0, 1, 2)
LABEL = {"expert": "VO expert (privileged)", "straight_to_goal": "Straight to goal (no avoidance)",
         "bc": "BC", "dagger": "DAgger", "gail": "GAIL", "airl": "AIRL"}


def _job(job: dict) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    from scripts.il_train import load_il_policy
    from src.env import NavEnv
    from src.expert import VelocityObstacleExpert
    from src.il import run_episode, straight_to_goal
    from src.lidar import Lidar

    env, lidar = NavEnv(render=False), Lidar()
    if job["policy"] == "expert":
        expert = VelocityObstacleExpert()
        act = None
    elif job["policy"] == "straight_to_goal":
        act = straight_to_goal
    else:
        act = load_il_policy(Path(job["checkpoint"]))
    rows = []
    for scene in job["scenes"]:
        if job["policy"] == "expert":
            out = run_episode(env, lidar, lambda _obs: expert.act(env), scene, job["obstacles"])
        else:
            out = run_episode(env, lidar, act, scene, job["obstacles"])
        rows.append({"split": job["split"], "policy": job["policy"], "checkpoint": job["ckpt_label"], "training_seed": job["seed"],
                     "obstacles": job["obstacles"], "scene": scene, "outcome": out.outcome, "steps": out.steps,
                     "path_length": round(out.path_length, 4)})
    return rows


def _agg(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std()), "per_seed": [round(float(v), 4) for v in a]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=Path("runs/il"))
    parser.add_argument("--data", type=Path, default=Path("data/il"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--from-csv", action="store_true", help="recompute statistics/figures from an existing episodes.csv")
    args = parser.parse_args()
    output = args.output or args.runs_root / "benchmark"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data / "manifest.json").read_text())

    policies = [("expert", None, "-", -1), ("straight_to_goal", None, "-", -1)]
    for m in METHODS:
        for s in SEEDS:
            run = args.runs_root / f"{m}_s{s}"
            policies.append((m, run / "checkpoint_best.pt", "dev-selected", s))
            if m != "bc":
                policies.append((m, run / "checkpoint_last.pt", "final", s))
    for _, path, _, _ in policies:
        if path is not None and not path.exists():
            raise FileNotFoundError(path)

    jobs = []
    splits = [("test", manifest["test"]["num_obstacles"], manifest["test"]["seeds"])]
    splits += [("sweep", d, manifest["sweep"]["seeds"]) for d in manifest["sweep"]["densities"]]
    for split, obstacles, scenes in splits:
        for policy, path, label, seed in policies:
            jobs.append({"split": split, "obstacles": obstacles, "scenes": scenes, "policy": policy,
                         "checkpoint": str(path) if path else None, "ckpt_label": label, "seed": seed})
    rows: list[dict] = []
    if args.from_csv:
        for r in csv.DictReader((output / "episodes.csv").open()):
            r["training_seed"], r["obstacles"], r["scene"] = int(r["training_seed"]), int(r["obstacles"]), int(r["scene"])
            r["steps"], r["path_length"] = int(r["steps"]), float(r["path_length"])
            rows.append(r)
    else:
        print(f"{len(jobs)} evaluation jobs on {args.workers} workers")
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, result in enumerate(pool.imap_unordered(_job, jobs), 1):
                rows.extend(result)
                if i % 20 == 0:
                    print(f"  {i}/{len(jobs)}", flush=True)
        with (output / "episodes.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    from src.il import mcnemar_exact, wilson

    def select(split, policy, ckpt, obstacles=None):
        return [r for r in rows if r["split"] == split and r["policy"] == policy and r["checkpoint"] == ckpt
                and (obstacles is None or r["obstacles"] == obstacles)]

    rows_keys = [("expert", "-"), ("straight_to_goal", "-")] + [(m, "dev-selected") for m in METHODS] + \
                [(m, "final") for m in METHODS if m != "bc"]
    summary = {"test": {}, "sweep": {}, "paired": []}
    for policy, ckpt in rows_keys:
        rs = select("test", policy, ckpt)
        seeds = sorted({r["training_seed"] for r in rs})
        rate = lambda o, s: np.mean([r["outcome"] == o for r in rs if r["training_seed"] == s])  # noqa: E731
        k = sum(r["outcome"] == "success" for r in rs)
        summary["test"][f"{policy}|{ckpt}"] = {
            "policy": policy, "checkpoint": ckpt, "episodes": len(rs),
            **{o: _agg([rate(o, s) for s in seeds]) for o in ("success", "collision", "timeout")},
            "success_ci95_pooled": wilson(k, len(rs)),
            "mean_path_length_success": float(np.mean([r["path_length"] for r in rs if r["outcome"] == "success"] or [np.nan])),
        }
        summary["sweep"][f"{policy}|{ckpt}"] = {
            d: _agg([np.mean([r["outcome"] == "success" for r in select("sweep", policy, ckpt, d) if r["training_seed"] == s])
                     for s in sorted({r["training_seed"] for r in select("sweep", policy, ckpt, d)})])
            for d in manifest["sweep"]["densities"]}

    def outcome_map(policy, ckpt):
        return {(r["training_seed"], r["scene"]): r["outcome"] == "success" for r in select("test", policy, ckpt)}

    bc_map, sg_map = outcome_map("bc", "dev-selected"), outcome_map("straight_to_goal", "-")
    for policy, ckpt in rows_keys[2:]:
        mp_ = outcome_map(policy, ckpt)
        for ref_name, ref in (("bc", bc_map), ("straight_to_goal", sg_map)):
            if policy == ref_name:
                continue
            keys = [k for k in mp_ if (k if ref_name == "bc" else (-1, k[1])) in ref]
            a = [ref[k if ref_name == "bc" else (-1, k[1])] for k in keys]
            b = [mp_[k] for k in keys]
            summary["paired"].append({"method": policy, "checkpoint": ckpt, "vs": ref_name, "pairs": len(keys),
                                      "success_ref": float(np.mean(a)), "success_method": float(np.mean(b)),
                                      "diff": float(np.mean(b) - np.mean(a)), "mcnemar_p": mcnemar_exact(a, b)})
    # per-seed paired tests vs BC (the pooled test treats the same 200 scenes x 3 seeds as
    # 600 independent pairs, which overstates significance; per-seed tests are the conservative view)
    summary["paired_per_seed"] = []
    for policy, ckpt in rows_keys[3:]:
        mp_ = outcome_map(policy, ckpt)
        for s in SEEDS:
            keys = sorted(k for k in mp_ if k[0] == s and k in bc_map)
            a, b = [bc_map[k] for k in keys], [mp_[k] for k in keys]
            summary["paired_per_seed"].append({"method": policy, "checkpoint": ckpt, "seed": s, "pairs": len(keys),
                                               "diff": float(np.mean(b) - np.mean(a)), "mcnemar_p": mcnemar_exact(a, b)})
    (output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    write_markdown(summary, manifest, output / "results.md")
    plot(summary, manifest, args.runs_root, output)
    print(f"Done -> {output}/results.md")


def write_markdown(summary: dict, manifest: dict, path: Path) -> None:
    pct = lambda a: f"{a['mean']*100:.1f} ± {a['std']*100:.1f}"  # noqa: E731
    L = ["# IL comparison — benchmark results", "",
         f"- Task: random start/goal, {manifest['test']['num_obstacles']} static obstacles, lidar observation ({manifest['task']['observation']}).",
         "- Locked test set: 200 scenes (seeds 420000+), identical for every row; never used for training or selection.",
         "- Learned methods: 3 training seeds (0, 1, 2); mean ± std over seeds. Expert and straight-to-goal are deterministic.",
         "- `dev-selected` = checkpoint with the best success on 100 separate dev scenes; `final` = last iterate. BC is selected by validation MSE.", "",
         "## Held-out test set", "",
         "| Method | Checkpoint | Success % | Collision % | Timeout % | Pooled 95 % CI (success) |", "|---|---|---|---|---|---|"]
    for key, s in summary["test"].items():
        lo, hi = s["success_ci95_pooled"]
        L.append(f"| {LABEL[s['policy']]} | {s['checkpoint']} | {pct(s['success'])} | {pct(s['collision'])} | {pct(s['timeout'])} | {lo*100:.1f}–{hi*100:.1f} |")
    L += ["", "## Paired comparisons on identical scenes (exact McNemar, pooled over seeds)", "",
          "| Method | Checkpoint | vs | Pairs | Ref success | Method success | Diff (pp) | p |", "|---|---|---|---|---|---|---|---|"]
    for t in summary["paired"]:
        L.append(f"| {LABEL[t['method']]} | {t['checkpoint']} | {LABEL[t['vs']]} | {t['pairs']} | {t['success_ref']*100:.1f} | "
                 f"{t['success_method']*100:.1f} | {t['diff']*100:+.1f} | {t['mcnemar_p']:.2g} |")
    L += ["", "Caveat: the pooled test treats 200 scenes x 3 seeds as 600 independent pairs, which overstates significance. "
          "The per-seed tests below are the conservative view.", "",
          "### Per-seed paired tests vs BC (exact McNemar, 200 pairs each)", "",
          "| Method | Checkpoint | Seed 0 diff (p) | Seed 1 diff (p) | Seed 2 diff (p) | Significant seeds |", "|---|---|---|---|---|---|"]
    groups: dict = {}
    for t in summary["paired_per_seed"]:
        groups.setdefault((t["method"], t["checkpoint"]), []).append(t)
    for (method, ckpt), ts in groups.items():
        cells = [f"{t['diff']*100:+.1f} ({t['mcnemar_p']:.2g})" for t in sorted(ts, key=lambda t: t["seed"])]
        L.append(f"| {LABEL[method]} | {ckpt} | " + " | ".join(cells) + f" | {sum(t['mcnemar_p'] < 0.05 for t in ts)}/3 |")
    dens = manifest["sweep"]["densities"]
    L += ["", f"## Obstacle-density sweep (success %, 100 scenes per density; trained at {manifest['test']['num_obstacles']})", "",
          "| Method | Checkpoint | " + " | ".join(str(d) for d in dens) + " |", "|---|---|" + "---|" * len(dens)]
    for key, per_d in summary["sweep"].items():
        policy, ckpt = key.split("|")
        L.append(f"| {LABEL[policy]} | {ckpt} | " + " | ".join(f"{per_d[d]['mean']*100:.0f} ± {per_d[d]['std']*100:.0f}" if per_d[d]['std'] > 0
                                                            else f"{per_d[d]['mean']*100:.0f}" for d in dens) + " |")
    path.write_text("\n".join(L) + "\n")


def plot(summary: dict, manifest: dict, runs_root: Path, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"expert": "#202124", "straight_to_goal": "#9aa0a6", "bc": "#1a73e8", "dagger": "#188038", "gail": "#d93025", "airl": "#9334e6"}

    # 1. held-out bar chart
    keys = list(summary["test"])
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, key in enumerate(keys):
        s = summary["test"][key]
        ax.bar(i, s["success"]["mean"] * 100, yerr=s["success"]["std"] * 100, color=colors[s["policy"]], alpha=1.0 if s["checkpoint"] != "final" else 0.5, capsize=3)
    ax.set_xticks(range(len(keys)), [f"{LABEL[summary['test'][k]['policy']]}\n{summary['test'][k]['checkpoint']}" for k in keys], fontsize=7)
    ax.set_ylabel("test success %"); ax.set_ylim(0, 105); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Locked test set (200 scenes, 8 obstacles); bars = mean ± std over 3 training seeds", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "test_success.png", dpi=130); plt.close(fig)

    # 2. density sweep
    dens = manifest["sweep"]["densities"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, per_d in summary["sweep"].items():
        policy, ckpt = key.split("|")
        if ckpt == "final":
            continue
        m = np.array([per_d[d]["mean"] for d in dens]) * 100
        s = np.array([per_d[d]["std"] for d in dens]) * 100
        ax.plot(dens, m, "o-", color=colors[policy], label=LABEL[policy], lw=1.8)
        ax.fill_between(dens, m - s, m + s, color=colors[policy], alpha=0.12)
    ax.axvline(manifest["test"]["num_obstacles"], color="black", ls=":", lw=1, label="training density")
    ax.set_xlabel("number of obstacles"); ax.set_ylabel("success %"); ax.set_ylim(0, 105); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Robustness to obstacle density (dev-selected checkpoints)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "density_sweep.png", dpi=130); plt.close(fig)

    # 3. training curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for s in SEEDS:
        p = runs_root / f"dagger_s{s}" / "metrics.csv"
        if p.exists():
            rows = list(csv.DictReader(p.open()))
            axes[0].plot([int(r["iteration"]) for r in rows], [float(r["dev_success"]) * 100 for r in rows], "o-", color=colors["dagger"], alpha=0.4 + 0.2 * s)
        for method in ("gail", "airl"):
            p = runs_root / f"{method}_s{s}" / "metrics.csv"
            if not p.exists():
                continue
            rows = [r for r in csv.DictReader(p.open())]
            ev = [r for r in rows if r["dev_success"] not in ("", "nan")]
            axes[1].plot([int(r["env_steps"]) / 1e3 for r in ev], [float(r["dev_success"]) * 100 for r in ev], color=colors[method], alpha=0.4 + 0.2 * s,
                         label=LABEL[method] if s == 0 else None)
            axes[2].plot([int(r["env_steps"]) / 1e3 for r in rows], [(float(r["disc_acc_expert"]) + float(r["disc_acc_policy"])) / 2 for r in rows],
                         color=colors[method], alpha=0.4 + 0.2 * s, label=LABEL[method] if s == 0 else None)
    axes[0].set_title("DAgger: dev success per iteration", fontsize=10); axes[0].set_xlabel("iteration"); axes[0].set_ylabel("dev success %")
    axes[1].set_title("GAIL / AIRL: dev success", fontsize=10); axes[1].set_xlabel("env steps (k)"); axes[1].legend(fontsize=8)
    axes[2].set_title("Discriminator balanced accuracy", fontsize=10); axes[2].set_xlabel("env steps (k)"); axes[2].axhline(0.5, color="black", lw=0.8, ls=":"); axes[2].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=130); plt.close(fig)

    # 4. AIRL recovered reward over positions for one test scene
    reward_path = runs_root / "airl_s0" / "reward_model.pt"
    if reward_path.exists():
        import torch

        from src.env import NavEnv
        from src.il import AIRLDiscriminator
        from src.lidar import Lidar

        ck = torch.load(reward_path, map_location="cpu", weights_only=False)
        disc = AIRLDiscriminator(ck["obs_dim"], ck["hidden"])
        disc.load_state_dict(ck["state_dict"]); disc.eval()
        env, lidar = NavEnv(render=False), Lidar()
        scene = manifest["test"]["seeds"][0]
        env.reset(seed=scene, num_obstacles=manifest["test"]["num_obstacles"], random_endpoints=True)
        xs = np.linspace(0.3, 9.7, 80)
        grid = np.full((80, 80), np.nan)
        for i, y in enumerate(xs):
            for j, x in enumerate(xs):
                p = np.array([x, y], dtype=np.float32)
                if env.in_collision(p):
                    continue
                env.robot_pos = p
                with torch.no_grad():
                    grid[i, j] = disc.reward(torch.from_numpy(lidar.observe(env))[None]).item()
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        im = ax.imshow(grid, origin="lower", extent=(0.3, 9.7, 0.3, 9.7), cmap="viridis")
        for x, y, r in env.obstacles:
            ax.add_patch(plt.Circle((x, y), r, color="#d93025"))
        ax.plot(*env.goal_pos, "*", color="white", ms=14, mec="black")
        fig.colorbar(im, ax=ax, label="recovered reward g(s)")
        ax.set_title(f"AIRL recovered reward (seed 0), test scene {scene}", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "airl_reward_map.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
