"""Figures for report/progress_report2.tex: visual GAIL diagnosis/fix and visual DAgger v2."""
import csv, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("../report/figures")
BLUE, ORANGE, AQUA, YELLOW, GRAY, TXT = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 2, "legend.frameon": False, "xtick.color": "#555", "ytick.color": "#555"})

def metrics(run):
    rows = list(csv.DictReader(open(f"runs/{run}/metrics.csv")))
    it = np.array([int(r["iteration"]) for r in rows])
    ev = [(int(r["iteration"]), float(r["eval_success_rate"])) for r in rows if r["eval_success_rate"]]
    return it, np.array([float(r["bc_aux_loss"]) for r in rows]), np.array(ev)

# ---------- Figure 1: visual GAIL ----------
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9), gridspec_kw={"width_ratios": [1.15, 1, 1.05]})
for prefix, col, lab in (("gail_final", ORANGE, "original recipe"), ("gail_fixed", BLUE, "fixed recipe")):
    evs = [metrics(f"{prefix}_s{s}")[2] for s in (42, 43, 44)]
    x = evs[0][:, 0]; y = np.stack([e[:, 1] for e in evs]) * 100
    ax[0].fill_between(x, y.min(0), y.max(0), color=col, alpha=0.15, lw=0)
    ax[0].plot(x, y.mean(0), color=col, label=f"GAIL, {lab}")
    bcs = np.stack([metrics(f"{prefix}_s{s}")[1] for s in (42, 43, 44)])
    ax[1].plot(np.arange(1, bcs.shape[1] + 1), bcs.mean(0), color=col, label=lab)
e = metrics("gail_fixed_randomreward_s42")[2]
ax[0].plot(e[:, 0], e[:, 1] * 100, color=AQUA, ls="--", label="fixed, random reward (s42)")
ax[0].set(xlabel="PPO iteration", ylabel="dev success (%)", ylim=(0, 80), title="(a) Dev success (mean, range of 3 seeds)")
ax[0].legend(loc="lower left", fontsize=7.5)
ax[1].set_yscale("log"); ax[1].set(xlabel="PPO iteration", ylabel="BC loss on expert data",
                                   title="(b) Drift from the BC features"); ax[1].legend(fontsize=7.5)
names = ["as trained\n(160 steps)", "1500 steps", "+ random shift", "state only", "+ shift + GP 10"]
gaps = [1.09, 0.73, 0.33, 0.80, 0.65]; accs = [54.0, 71.7, 61.1, 68.4, 50.5]
yy = np.arange(len(names))[::-1]
ax[2].barh(yy, gaps, color=ORANGE, height=0.55)
for yi, g, a in zip(yy, gaps, accs):
    ax[2].text(g + 0.03, yi, f"+{g:.2f}  (acc {a:.0f}%)", va="center", fontsize=7.5, color=TXT)
ax[2].set_yticks(yy, names); ax[2].set_xlim(0, 1.75); ax[2].axvline(0, color="#999", lw=0.8)
ax[2].set(xlabel="crash gap (reward before crash − elsewhere)", title="(c) Offline pixel discriminator")
ax[2].grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(OUT / "visual_gail_fix.png", dpi=220); plt.close(fig)

# ---------- Figure 2: visual DAgger v2 ----------
res = json.loads(Path("runs/benchmark_dagger_v2/results.json").read_text())
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9), gridspec_kw={"width_ratios": [1, 1.25, 1]})
for mode, col, lab in (("dagger", BLUE, "DAgger v2"), ("control", ORANGE, "control (demos only)")):
    logs = [json.loads(Path(f"runs/visual_dagger_v2/{mode}_s{s}/log.json").read_text()) for s in (42, 43, 44)]
    y = np.array([[l["start_dev_success"]] + [r["dev_success"] for r in l["rounds"]] for l in logs]) * 100
    x = np.arange(y.shape[1])
    ax[0].fill_between(x, y.min(0), y.max(0), color=col, alpha=0.15, lw=0)
    ax[0].plot(x, y.mean(0), color=col, marker="o", ms=4, label=lab)
ax[0].set(xlabel="round (125 learner rollouts each)", ylabel="dev success (%), selection set", ylim=(50, 75),
          title="(a) Per round (mean, range of 3 seeds)"); ax[0].legend(loc="lower right", fontsize=7.5)
arms = [("bc", "BC-250", GRAY), ("bc_shift", "BC-250\n+ shift", AQUA), ("control_v2", "control\n(demos only)", ORANGE),
        ("bc_1000", "BC-1000", YELLOW), ("dagger_v2", "DAgger v2", BLUE)]
m = [res[a]["success_mean"] * 100 for a, _, _ in arms]; sd = [res[a]["success_std"] * 100 for a, _, _ in arms]
xb = np.arange(len(arms))
ax[1].bar(xb, m, yerr=sd, color=[c for *_, c in arms], width=0.62, capsize=3, error_kw={"lw": 1, "ecolor": "#444"})
for xi, v in zip(xb, m):
    ax[1].text(xi, v + 2.2, f"{v:.1f}", ha="center", fontsize=7.5, color=TXT)
ax[1].set_xticks(xb, [l for _, l, _ in arms], fontsize=7.5); ax[1].set_ylim(0, 85)
ax[1].set(ylabel="locked-test success (%)", title="(b) Locked test (200 scenes × 3 seeds)"); ax[1].grid(axis="x", visible=False)
dens = sorted(res["sweep"], key=int)
for a, lab, col in arms:
    ax[2].plot([int(d) for d in dens], [np.mean(res["sweep"][d][a]) * 100 for d in dens], color=col, marker="o", ms=4,
               label=lab.replace("\n", " "))
ax[2].set(xlabel="number of obstacles", ylabel="success (%)", title="(c) Density sweep (100 scenes each)")
ax[2].set_xticks([3, 5, 8, 10]); ax[2].legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "visual_dagger_v2.png", dpi=220); plt.close(fig)
print("ok")
