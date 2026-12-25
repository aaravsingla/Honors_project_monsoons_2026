"""Dev-success curves of the diagnosis ablations (seed 0) -> results/ablation_curves.png.
Sources: summer2/runs/il/*_s0/metrics.csv (original recipe) and summer2/scripts/ail_probe/logs/*.log (probes)."""
import csv, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2]
def from_csv(p):
    rows = [r for r in csv.DictReader(open(p)) if r["dev_success"] != "nan" and int(r["iteration"]) <= 200]
    return [int(r["iteration"]) for r in rows], [100 * float(r["dev_success"]) for r in rows]
def from_log(name):
    pts = re.findall(r"it +(\d+) \|.*dev ([0-9.]+)", (R / f"summer2/scripts/ail_probe/logs/{name}.log").read_text())
    return [int(a) for a, _ in pts], [100 * float(b) for _, b in pts]

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
panels = [
    ("GAIL (seed 0)", [("original recipe", from_csv(R / "summer2/runs/il/gail_s0/metrics.csv"), C[0], "o"),
                       ("random reward (control)", from_log("g_random"), C[1], "s"),
                       ("+ BC loss", from_log("g_bc1"), C[2], "^")]),
    ("AIRL (seed 0)", [("original recipe", from_csv(R / "summer2/runs/il/airl_s0/metrics.csv"), C[0], "o"),
                       ("ignore termination only", from_log("a_ign"), C[1], "s"),
                       ("+ BC loss only", from_log("a_bc1"), C[3], "D"),
                       ("ignore termination + BC loss", from_log("a_ign_bc1"), C[2], "^")]),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, (title, series) in zip(axes, panels):
    ax.axhline(59, color=INK2, lw=1, ls="--"); ax.text(203, 59, "BC warm\nstart 59", color=INK2, fontsize=8, va="center")
    for lab, (x, y), c, m in series:
        ax.plot(x, y, color=c, lw=2, marker=m, ms=6, mec="white", mew=1.2, label=lab)
    ax.set_title(title, loc="left", color=INK, fontsize=11); ax.set_xlabel("PPO iteration"); ax.set_xlim(10, 230)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
axes[0].set_ylabel("dev success % (100 scenes)"); axes[0].set_ylim(0, 70)
fig.tight_layout(); fig.savefig(R / "gail_airl_fixed/results/ablation_curves.png", dpi=180); print("ok")
