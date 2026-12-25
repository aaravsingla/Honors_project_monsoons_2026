"""Figures from results/summary.json -> results/*.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.loads(Path("results/summary.json").read_text())
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"bc": "#257de0", "dagger": "#f47230", "gail": "#00b894", "airl": "#f2a600"}
LAB = {"bc": "BC", "dagger": "DAgger", "gail": "GAIL (fixed)", "airl": "AIRL (fixed)"}
MRK = {"bc": "o", "dagger": "s", "gail": "^", "airl": "D"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def get(m, n, ck="dev-selected"):
    return next(r for r in S if r["method"] == m and r["demos"] == n and r["checkpoint"] == ck)


# ---- 1. demo scaling
ns = [5, 10, 25, 200]
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.axhline(95.0, color=INK2, lw=1, ls="--"); ax.text(5.2, 96.5, "VO expert 95 %", color=INK2, fontsize=9)
ax.axhline(33.5, color=INK2, lw=1, ls=":"); ax.text(5.2, 35, "straight-to-goal 33.5 %", color=INK2, fontsize=9)
ends = {}
for m in ("bc", "dagger", "gail", "airl"):
    y = [get(m, n)["mean"] for n in ns]; e = [get(m, n)["std"] for n in ns]
    ax.errorbar(ns, y, yerr=e, color=COL[m], lw=2, marker=MRK[m], ms=8, mec="white", mew=1.5, capsize=3, label=LAB[m])
    ends[m] = y[-1]
ax.text(230, ends["dagger"] + 3, "DAgger 55.5", color=INK, fontsize=9, va="center")
ax.text(230, 47, "BC, GAIL, AIRL\nall 52.0", color=INK, fontsize=9, va="center")
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.set_xlim(4.3, 480)
ax.set_ylim(0, 100); ax.set_xlabel("expert demonstrations (episodes)"); ax.set_ylabel("locked-test success % (mean ± std, 3 seeds)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92), fontsize=9)
ax.set_title("Success vs number of demos (dev-selected checkpoints)", color=INK, fontsize=11, loc="left")
fig.tight_layout(); fig.savefig("results/demo_scaling.png", dpi=180)

# ---- 2. original vs fixed at 200 demos
orig = {("gail", "dev-selected"): 52.0, ("gail", "final"): 31.7, ("airl", "dev-selected"): 45.7, ("airl", "final"): 5.8}
fig, ax = plt.subplots(figsize=(7.4, 3.9))
groups = [("gail", "dev-selected"), ("gail", "final"), ("airl", "dev-selected"), ("airl", "final")]
w = 0.36
for i, g in enumerate(groups):
    fx = get(*[g[0], 200, g[1]])["mean"]
    for j, (v, c, lab) in enumerate(((orig[g], "#b9b9b9", "original recipe"), (fx, COL[g[0]], "fixed recipe"))):
        x = i + (j - 0.5) * (w + 0.03)
        ax.bar(x, v, w, color=c, edgecolor="white", linewidth=2)
        ax.text(x, v + 1.2, f"{v:.1f}", ha="center", color=INK, fontsize=9)
ax.axhline(52.0, color=COL["bc"], lw=1.5, ls="--"); ax.text(3.25, 54.5, "BC 52.0", color=INK, fontsize=9, ha="left", va="center")
ax.set_xticks(range(4)); ax.set_xticklabels([f"{LAB[g[0]].split()[0]}\n{g[1]}" for g in groups])
ax.set_ylim(0, 72); ax.set_ylabel("locked-test success %")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#b9b9b9", label="original recipe (summer2/runs/il)"), Patch(color=COL["gail"], label="fixed recipe (GAIL)"),
                   Patch(color=COL["airl"], label="fixed recipe (AIRL)")], frameon=False, fontsize=8.5, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.0))
ax.set_title("200 demos: original vs fixed (3 seeds each)", color=INK, fontsize=11, loc="left")
fig.tight_layout(); fig.savefig("results/original_vs_fixed.png", dpi=180)
print("ok")
