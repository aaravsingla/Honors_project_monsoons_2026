"""Part 7 benchmark: expert vs visual BC vs BC-regularized PPO-GAIL.

Produces, entirely from measured rollouts:
  1. A three-way held-out comparison table on the exact test-manifest seeds,
     with Wilson 95% confidence intervals on success/collision rates.
  2. A robustness sweep across obstacle densities (default 3/5/8/10).
  3. Plots derived only from the logged results.

Nothing here retrains a model; it evaluates existing checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import read_manifest
from src.env import NavEnv
from src.evaluate import EpisodeResult, evaluate_policy
from src.expert import VelocityObstacleExpert
from src.models import GaussianActorCritic, VisualBCPolicy
from src.run_io import write_json
from src.utils import ensure_directory


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def observation_tensor(observation: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(observation.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (better than normal at small n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_paired_test(bc_results, gail_results) -> dict:
    """Paired comparison of BC vs GAIL success on the SAME seeds.

    Because both policies are evaluated on identical scenes, an unpaired
    comparison of Wilson intervals is not the right test. We report the exact
    (binomial) McNemar test on discordant pairs plus a Wald CI for the paired
    difference in success rate (GAIL - BC).
    """
    bc_by_seed = {r.seed: (r.outcome == "success") for r in bc_results}
    gail_by_seed = {r.seed: (r.outcome == "success") for r in gail_results}
    seeds = sorted(set(bc_by_seed) & set(gail_by_seed))
    n = len(seeds)
    # b: BC success & GAIL fail; c: BC fail & GAIL success.
    b = sum(1 for s in seeds if bc_by_seed[s] and not gail_by_seed[s])
    c = sum(1 for s in seeds if not bc_by_seed[s] and gail_by_seed[s])
    both = sum(1 for s in seeds if bc_by_seed[s] and gail_by_seed[s])
    neither = sum(1 for s in seeds if not bc_by_seed[s] and not gail_by_seed[s])
    discordant = b + c
    # Exact two-sided McNemar: under H0 the smaller count ~ Binomial(discordant, 0.5).
    k = min(b, c)
    p_value = min(1.0, 2.0 * sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5 ** discordant)) if discordant > 0 else 1.0
    diff = (c - b) / n if n else float("nan")  # GAIL success rate minus BC success rate
    se = math.sqrt(max(0.0, b + c - (b - c) ** 2 / n)) / n if n else float("nan")
    ci = [round(max(-1.0, diff - 1.96 * se), 4), round(min(1.0, diff + 1.96 * se), 4)]
    return {
        "n_paired": n, "both_success": both, "both_fail": neither,
        "bc_only_success": b, "gail_only_success": c, "discordant": discordant,
        "success_diff_gail_minus_bc": round(diff, 4), "diff_ci95": ci,
        "mcnemar_exact_p_value": round(p_value, 4),
        "significant_at_0.05": bool(p_value < 0.05),
    }


def load_bc_policy(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = VisualBCPolicy(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    def policy(observation: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model.act(observation_tensor(observation, device))[0].cpu().numpy()

    return policy


def load_gail_policy(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GaussianActorCritic(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["actor_critic"])
    model.eval()

    def policy(observation: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model.deterministic_action(observation_tensor(observation, device))[0].cpu().numpy()

    return policy


def evaluate_expert(expert: VelocityObstacleExpert, seeds: list[int], num_obstacles: int):
    """Roll out the privileged VO expert; mirrors src.evaluate summary format."""
    env = NavEnv()
    results: list[EpisodeResult] = []
    for index, seed in enumerate(seeds):
        env.reset(seed=seed, num_obstacles=num_obstacles)
        path_length = 0.0
        while True:
            previous = env.robot_pos.copy()
            action = env.clip_action(np.asarray(expert.act(env), dtype=np.float32))
            _, _, terminated, truncated, info = env.step(action)
            path_length += float(np.linalg.norm(env.robot_pos - previous))
            if terminated or truncated:
                results.append(
                    EpisodeResult(
                        episode=index, seed=seed, obstacles=num_obstacles,
                        outcome=str(info["outcome"]), steps=int(info["steps"]),
                        path_length=path_length, trajectory=[], obstacle_geometry=[],
                    )
                )
                break
    return results, _summarize(results)


def _summarize(results: list[EpisodeResult]) -> dict[str, float | int]:
    n = len(results)
    outcomes = {name: sum(r.outcome == name for r in results) for name in ("success", "collision", "timeout")}
    steps_success = [r.steps for r in results if r.outcome == "success"]
    return {
        "episodes": n,
        "success": outcomes["success"],
        "collision": outcomes["collision"],
        "timeout": outcomes["timeout"],
        "success_rate": outcomes["success"] / n,
        "collision_rate": outcomes["collision"] / n,
        "timeout_rate": outcomes["timeout"] / n,
        "mean_path_length": float(np.mean([r.path_length for r in results])),
        "mean_steps_success": float(np.mean(steps_success)) if steps_success else float("nan"),
    }


def _with_ci(summary: dict[str, float | int]) -> dict[str, float | int]:
    n = int(summary["episodes"])
    slo, shi = wilson_interval(int(summary["success"]), n)
    clo, chi = wilson_interval(int(summary["collision"]), n)
    summary = dict(summary)
    summary["success_ci95"] = [round(slo, 4), round(shi, 4)]
    summary["collision_ci95"] = [round(clo, 4), round(chi, 4)]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc-checkpoint", type=Path, default=Path("runs/bc_s42/checkpoint_best.pt"))
    parser.add_argument("--gail-checkpoint", type=Path, default=Path("runs/gail_final_s42/checkpoint_best.pt"))
    parser.add_argument("--seed-manifest", type=Path, default=Path("data/expert_test200"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--sweep-seed-start", type=int, default=7000)
    parser.add_argument("--sweep-episodes", type=int, default=100)
    parser.add_argument("--sweep-densities", type=int, nargs="+", default=[3, 5, 8, 10])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    output = ensure_directory(args.output_dir)
    print(f"Device: {device} | output: {output}")

    bc_policy = load_bc_policy(args.bc_checkpoint, device)
    gail_policy = load_gail_policy(args.gail_checkpoint, device)
    expert = VelocityObstacleExpert()

    metadata, records = read_manifest(args.seed_manifest)
    test_seeds = [r.seed for r in records]
    test_density = int(metadata["num_obstacles"])

    # ---- 1. Held-out three-way comparison on the exact test-manifest seeds ----
    print(f"Held-out comparison on {len(test_seeds)} test seeds ({test_density} obstacles)...")
    heldout = {}
    _, expert_summary = evaluate_expert(expert, test_seeds, test_density)
    heldout["expert"] = _with_ci(expert_summary)
    bc_results, bc_summary = evaluate_policy(bc_policy, seeds=test_seeds, num_obstacles=test_density)
    heldout["bc"] = _with_ci(bc_summary)
    gail_results, gail_summary = evaluate_policy(gail_policy, seeds=test_seeds, num_obstacles=test_density)
    heldout["gail"] = _with_ci(gail_summary)
    for name, summ in heldout.items():
        print(f"  {name:7s} success={summ['success_rate']:.2f} ci95={summ['success_ci95']} collision={summ['collision_rate']:.2f}")
    paired = mcnemar_paired_test(bc_results, gail_results)
    print(f"  paired BC vs GAIL: diff={paired['success_diff_gail_minus_bc']:+.3f} ci95={paired['diff_ci95']} "
          f"McNemar exact p={paired['mcnemar_exact_p_value']} (b={paired['bc_only_success']}, c={paired['gail_only_success']})")
    write_json(output / "heldout_comparison.json", {"seed_manifest": str(args.seed_manifest), "num_obstacles": test_density, "methods": heldout, "paired_bc_vs_gail": paired})

    # ---- 2. Robustness sweep across obstacle densities ----
    sweep_seeds = [args.sweep_seed_start + i for i in range(args.sweep_episodes)]
    print(f"Robustness sweep: {len(sweep_seeds)} seeds x densities {args.sweep_densities}...")
    sweep_rows: list[dict] = []
    sweep: dict[str, dict[int, dict]] = {"expert": {}, "bc": {}, "gail": {}}
    # BC and GAIL see identical scenes at each density, so the BC-vs-GAIL contrast
    # is paired here too and gets the same exact McNemar treatment as the primary
    # comparison. Without it, a gap like 84% vs 72% at n=50 reads as a real
    # reversal when it is well inside sampling noise.
    sweep_paired: dict[int, dict] = {}
    for density in args.sweep_densities:
        _, e_sum = evaluate_expert(expert, sweep_seeds, density)
        b_results, b_sum = evaluate_policy(bc_policy, seeds=sweep_seeds, num_obstacles=density)
        g_results, g_sum = evaluate_policy(gail_policy, seeds=sweep_seeds, num_obstacles=density)
        for name, summ in (("expert", e_sum), ("bc", b_sum), ("gail", g_sum)):
            summ = _with_ci(summ)
            sweep[name][density] = summ
            sweep_rows.append({"method": name, "obstacles": density, **{k: summ[k] for k in
                              ("episodes", "success", "collision", "timeout", "success_rate", "collision_rate",
                               "timeout_rate", "success_ci95")}})
        sweep_paired[density] = mcnemar_paired_test(b_results, g_results)
        print(f"  d={density:2d} | expert={e_sum['success_rate']:.2f} bc={b_sum['success_rate']:.2f} gail={g_sum['success_rate']:.2f}"
              f" | paired diff={sweep_paired[density]['success_diff_gail_minus_bc']:+.3f}"
              f" p={sweep_paired[density]['mcnemar_exact_p_value']}")
    with (output / "robustness_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sweep_rows)
    write_json(output / "robustness_sweep.json", {"seed_start": args.sweep_seed_start, "episodes": args.sweep_episodes,
                                                 "methods": sweep, "paired_bc_vs_gail_by_density": sweep_paired})

    # ---- 3. Plots and a markdown table (all from the logged results above) ----
    _plot_heldout(heldout, output / "heldout_comparison.png", test_density)
    _plot_sweep(sweep, args.sweep_densities, output / "robustness_success.png")
    _write_markdown(heldout, paired, sweep, sweep_paired, args.sweep_densities, test_density, output / "comparison_table.md")
    print(f"Benchmark complete. Assets in {output}")


def _fmt(summary: dict) -> str:
    lo, hi = summary["success_ci95"]
    return f"{summary['success_rate']*100:.0f}% [{lo*100:.0f}-{hi*100:.0f}]"


def _plot_heldout(heldout: dict, path: Path, density: int) -> None:
    methods = ["expert", "bc", "gail"]
    labels = ["VO expert", "Visual BC", "BC-reg PPO-GAIL"]
    success = [heldout[m]["success_rate"] for m in methods]
    err = [[heldout[m]["success_rate"] - heldout[m]["success_ci95"][0] for m in methods],
           [heldout[m]["success_ci95"][1] - heldout[m]["success_rate"] for m in methods]]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, success, yerr=err, capsize=6, color=["#6b7280", "#2563eb", "#16a34a"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success rate")
    ax.set_title(f"Held-out success ({density} obstacles, n={heldout['bc']['episodes']})\nerror bars: Wilson 95% CI")
    for bar, s in zip(bars, success):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.02, f"{s*100:.0f}%", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_sweep(sweep: dict, densities: list[int], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    styles = {"expert": ("#6b7280", "VO expert"), "bc": ("#2563eb", "Visual BC"), "gail": ("#16a34a", "BC-reg PPO-GAIL")}
    for name, (color, label) in styles.items():
        rates = [sweep[name][d]["success_rate"] for d in densities]
        los = [sweep[name][d]["success_ci95"][0] for d in densities]
        his = [sweep[name][d]["success_ci95"][1] for d in densities]
        ax.plot(densities, rates, "-o", color=color, label=label)
        ax.fill_between(densities, los, his, color=color, alpha=0.15)
    ax.set_xlabel("Number of obstacles")
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(densities)
    ax.set_title("Robustness to obstacle density (shaded: Wilson 95% CI)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _write_markdown(heldout: dict, paired: dict, sweep: dict, sweep_paired: dict,
                    densities: list[int], density: int, path: Path) -> None:
    lines = []
    lines.append(f"# Part 7 Benchmark\n")
    lines.append(f"## Held-out comparison ({density} obstacles, n={heldout['bc']['episodes']} test-manifest seeds)\n")
    lines.append("| Method | Success (95% CI) | Collision | Timeout | Mean steps (success) |")
    lines.append("|---|---|---|---|---|")
    for m, label in (("expert", "VO expert"), ("bc", "Visual BC"), ("gail", "BC-reg PPO-GAIL")):
        s = heldout[m]
        steps = f"{s['mean_steps_success']:.1f}" if not math.isnan(s["mean_steps_success"]) else "n/a"
        lines.append(f"| {label} | {_fmt(s)} | {s['collision_rate']*100:.0f}% | {s['timeout_rate']*100:.0f}% | {steps} |")
    lines.append("\n> The test manifest contains only seeds the expert solved during collection, so the expert row is ~100% by construction and BC/GAIL are measured against a perfect expert on expert-solvable scenes.\n")
    lines.append("### Paired BC vs GAIL on the held-out set\n")
    lines.append(f"- Paired difference (GAIL - BC): **{paired['success_diff_gail_minus_bc']*100:+.1f} pp**, "
                 f"95% CI [{paired['diff_ci95'][0]*100:+.1f}, {paired['diff_ci95'][1]*100:+.1f}] pp")
    lines.append(f"- Exact McNemar p = **{paired['mcnemar_exact_p_value']}** "
                 f"({'significant' if paired['significant_at_0.05'] else 'not significant'} at alpha=0.05)")
    lines.append(f"- Discordant scenes: BC-only success {paired['bc_only_success']}, "
                 f"GAIL-only success {paired['gail_only_success']}; "
                 f"both {paired['both_success']}, neither {paired['both_fail']}\n")
    lines.append(f"## Robustness sweep (n={sweep['bc'][densities[0]]['episodes']} fresh seeds per density)\n")
    lines.append("Success rate with Wilson 95% CI. BC and GAIL are evaluated on identical scenes at "
                 "each density, so the BC-vs-GAIL row is compared with an exact paired McNemar test.\n")
    header = "| Method | " + " | ".join(f"{d} obs" for d in densities) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(densities) + 1))
    for m, label in (("expert", "VO expert"), ("bc", "Visual BC"), ("gail", "BC-reg PPO-GAIL")):
        cells = " | ".join(
            f"{sweep[m][d]['success_rate']*100:.0f}% [{sweep[m][d]['success_ci95'][0]*100:.0f}-{sweep[m][d]['success_ci95'][1]*100:.0f}]"
            for d in densities
        )
        lines.append(f"| {label} | {cells} |")
    paired_cells = " | ".join(
        f"{sweep_paired[d]['success_diff_gail_minus_bc']*100:+.0f} pp (p={sweep_paired[d]['mcnemar_exact_p_value']:.2f})"
        for d in densities
    )
    lines.append(f"| *GAIL - BC (paired)* | {paired_cells} |")
    significant = [d for d in densities if sweep_paired[d]["significant_at_0.05"]]
    lines.append("")
    if significant:
        lines.append(f"> Densities with a statistically significant BC-vs-GAIL difference at alpha=0.05: {significant}.")
    else:
        lines.append("> **No density shows a statistically significant BC-vs-GAIL difference at alpha=0.05.** "
                     "Apparent reversals across densities (for example BC ahead at low density, GAIL ahead at high "
                     "density) are within sampling noise at this sample size and must not be reported as real effects.")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
