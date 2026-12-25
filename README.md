# From Pixels to Safe Actions

**Benchmarking, diagnosing and safeguarding visual imitation learning for robot obstacle avoidance**

Honors project, Monsoon 2026 · Aarav Singla (2024122004) · Advisor: Dr. Harikumar Kandath · Robotics Research Center, IIIT Hyderabad

A robot sees only an 84×84 top-down camera image and must reach a goal without hitting obstacles. It learns by imitating a privileged velocity-obstacle (VO) expert. This repository holds a year of work on that problem, from first prototypes to a reproducible codebase. It asks three questions:

1. **Learning:** how well do imitation-learning methods (BC, DAgger, GAIL, AIRL) learn this task, and why do they fall short of the expert?
2. **Safety:** can a control barrier function (CBF) filter make a weak learned policy safe, using only the camera image?
3. **Process:** each result raised the next question. Every failed attempt is kept and explained.

## Headline results

All numbers are on a locked 200-scene test set used once per policy, with 3 training seeds and per-seed paired McNemar tests.

| Result | Number | Source |
|---|---|---|
| CBF filter from pixels, with a calibrated detection-error margin | collisions **42% → 0.2%** | [`summer2/runs/cbf_benchmark/results.md`](summer2/runs/cbf_benchmark/results.md) |
| Best raw vision-to-action policy (equal-budget DAgger v2) | success **57.3% → 72.5%** (3/3 seeds significant) | [`summer2/runs/benchmark_dagger_v2/results.md`](summer2/runs/benchmark_dagger_v2/results.md) |
| Best policy + pixel CBF | **96.5%** success, 0.5% collisions | [`summer2/runs/addon/test.md`](summer2/runs/addon/test.md) |
| Why the policy trails the expert | compounding error in unseen states (58–66% of collisions), not bugs, capacity or the loss | [`summer2/docs/record_work.md`](summer2/docs/record_work.md) |
| Adversarial IL, after diagnosis and repair | GAIL = BC with 200 demos; **+12 pp over BC with 5–10 demos**; DAgger best throughout | [`gail_airl_fixed/README.md`](gail_airl_fixed/README.md) |

<p align="center">
<img src="report/figures/cbf_trajectories.png" width="85%" alt="Same test scene: raw BC collides; CBF with true geometry and CBF from pixels plus margin both reach the goal"><br>
<em>The same test scene: raw BC collides; the CBF filter with true geometry, and from pixels with a calibrated margin, both reach the goal.</em>
</p>

<p align="center">
<img src="report/figures/visual_dagger_v2.png" width="95%" alt="Visual DAgger v2: dev success per round, locked-test bars, density sweep"><br>
<em>Equal-budget DAgger v2 against BC and an identical demos-only control: per round, on the locked test, and across obstacle densities.</em>
</p>

**Honest caveat:** in this 2-D world, a go-straight-to-goal controller with the same CBF filter does as well as a learned policy with it. The filter supplies most of the safety. The learned policy mainly reduces timeouts. Making the policy matter needs a harder robot (see future work in the reports).

## How the work grew

The early stages were learning exercises with real flaws. From July 2026 everything was rebuilt in one codebase (`summer2/`) with a strict protocol: a trivial baseline in every table, a locked test set, 3 seeds, paired tests, and every old number reproduced before a new experiment.

| Stage | When | Work | Outcome | Where |
|---|---|---|---|---|
| 1 | Dec 2025 | RL foundations: PPO, DDPG, TRPO theory | Background for GAIL/AIRL (no logged results) | [`journey/1_rl_foundations/`](journey/1_rl_foundations/) |
| 2 | Spring 2026 | IL comparison v1 (NavWorld) | Flawed: "GAIL" had no RL step, no trivial baseline, one seed. Redone in Stage 6 | [`journey/2_il_comparison_v1_navworld/`](journey/2_il_comparison_v1_navworld/) |
| 3 | May 2026 | Independent study: CBF, YOLO + MiDaS, CNN visual BC | Prototype; some figures were synthetic. Redone in Stages 4–5 | [`journey/3_independent_study/`](journey/3_independent_study/) |
| 4 | Jul–Aug 2026 | Visual BC vs PPO-GAIL, rebuilt properly | GAIL never beats BC (57.3%) and erodes it with training | `summer2/` Parts 1–8 |
| 5 | Oct 2026 | Discrete-time CBF filter driven by a learned detector | Collisions 42% → 0.2% from pixels | [`summer2/docs/CBF_SAFETY_FILTER.md`](summer2/docs/CBF_SAFETY_FILTER.md) |
| 6 | Oct 2026 | IL comparison v2 on a lidar task: BC, DAgger, GAIL, AIRL | All methods plateau 35–45 pp below the expert | [`summer2/docs/IL_COMPARISON.md`](summer2/docs/IL_COMPARISON.md) |
| 7 | Dec 2026 | Seven diagnostics on why BC trails the expert; remedies | Compounding error is the main cause; 4× data and DAgger raise success to 70.7% | [`summer2/docs/record_work.md`](summer2/docs/record_work.md), [`add_on.md`](summer2/docs/add_on.md) |
| 8 | Dec 2026 | Diagnosing and repairing GAIL/AIRL (lidar and pixels); equal-budget visual DAgger v2 | Recipe faults found and fixed; GAIL helps with few demos; DAgger v2 reaches 72.5% | [`summer2/docs/GAIL_AIRL_DIAGNOSIS.md`](summer2/docs/GAIL_AIRL_DIAGNOSIS.md), [`VISUAL_GAIL_DIAGNOSIS.md`](summer2/docs/VISUAL_GAIL_DIAGNOSIS.md), [`gail_airl_fixed/`](gail_airl_fixed/) |

The full story, with every decision, mistake and verified number, is in **[`RESEARCH_JOURNEY.md`](RESEARCH_JOURNEY.md)**. Every failure, retry and fix is told as a short story in [`summer2/docs/BUILD_LOG.md`](summer2/docs/BUILD_LOG.md).

## Repository map

```
research/
├── README.md               this page
├── RESEARCH_JOURNEY.md     the whole story, stage by stage, with verified numbers and owned mistakes
├── report/                 honors report → progress report 1 → progress report 2, and the advisor presentation
├── summer2/                main reproducible codebase (Stages 4–8): env, expert, policies, CBF, perception, tests
│   ├── docs/               results, design docs, diagnoses, build log
│   └── runs/               result tables, summaries, figures and logs (checkpoints stay local)
├── gail_airl_fixed/        Stage 8 follow-up: fixed GAIL/AIRL recipe, 3-seed runs and demo-scaling sweep (self-contained)
├── journey/                Stages 1–4 as they were submitted; kept as a record, numbers superseded
└── slides/                 earlier Beamer talk (Dec 12); superseded by report/honors_presentation_dec2026.pptx
```

## Documents

| Read this | For |
|---|---|
| [`report/progress_report2.pdf`](report/progress_report2.pdf) | The most complete write-up (Phases 1–9, 14 pages); [`report/README.md`](report/README.md) lists every report |
| [`report/honors_presentation_dec2026.pptx`](report/honors_presentation_dec2026.pptx) | Advisor presentation with speaker notes |
| [`RESEARCH_JOURNEY.md`](RESEARCH_JOURNEY.md) | The research story, likely questions, what was low-value or overclaimed |
| [`summer2/docs/RESULTS.md`](summer2/docs/RESULTS.md) | Every current headline number with its source file |
| [`summer2/README.md`](summer2/README.md) | Setup, every command, seed bands, what must be disclosed |
| [`summer2/docs/BUILD_LOG.md`](summer2/docs/BUILD_LOG.md) | Failures, retries and fixes, as stories |
| [`summer2/docs/CODE_GUIDE.md`](summer2/docs/CODE_GUIDE.md) | What each module and script does |

## Quick start

```bash
cd summer2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 52 tests, ~10 s
```

Every experiment's commands are in [`summer2/README.md`](summer2/README.md) and [`gail_airl_fixed/README.md`](gail_airl_fixed/README.md). Checkpoints and demonstration data are not in the repository. The scripts regenerate them, with explicit seeds.

## Which numbers are current

Quote numbers only from `summer2/` and `gail_airl_fixed/`. The files in `journey/` are historical. Their known problems are listed in [`RESEARCH_JOURNEY.md`](RESEARCH_JOURNEY.md) (Stages 1–3):
- the NavWorld "GAIL" and "IRL" were simplified versions without an RL step;
- no trivial baseline was used, and the density sweep truncated the input;
- one seed was used;
- some Independent Study figures were synthetic.

Each was fixed in the rebuilt work.

| Topic | Current source of truth |
|---|---|
| Visual BC vs PPO-GAIL | `summer2/runs/benchmark_multiseed/results.md` (original), `summer2/runs/benchmark_gail_fixed/results.md` (fixed) |
| CBF safety filter | `summer2/runs/cbf_benchmark/results.md`, `summer2/runs/perception/metrics.json` |
| IL comparison (lidar) | `summer2/runs/il/benchmark/results.md` (original), `gail_airl_fixed/results/test_table.md` (fixed recipe, demo scaling) |
| Diagnostics and remedies | `summer2/runs/diagnostics/`, `summer2/runs/addon/test.md`, `summer2/runs/benchmark_dagger_v2/results.md` |
