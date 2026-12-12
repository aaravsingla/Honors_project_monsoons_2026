# Research folder — index

Aarav Singla (2024122004). Imitation learning, visual navigation, perception and
safety-aware control. This file maps the folder: what each project is, where it lives, how
far it got, and which numbers are current.

```
research/
├── slides/     the current talk (Beamer): the whole research story, current numbers only
├── summer2/    the maintained, reproducible codebase: every current result comes from here
└── journey/    earlier work, in the order it was done; kept to show how the work evolved
    ├── 1_rl_foundations/              honors report: RL theory, PPO / DDPG
    ├── 2_il_comparison_v1_navworld/   first IL comparison (flawed; redone in summer2 Part 10)
    ├── 3_independent_study/           CBF, perception and visual-BC prototypes (redone in Part 9)
    └── 4_summer_project_submission/   summer plan + submitted report (numbers superseded)
```

> **Start here:** [`slides/research_talk.tex`](slides/research_talk.tex) for the story, and
> [`summer2/README.md`](summer2/README.md) for the code. Anything in `journey/` is a
> historical record. Quote its numbers only as "what the first version found". Superseded
> and duplicate files are in `~/Desktop/research_archive_2026-10-10/`; its
> `ARCHIVE_MANIFEST.md` says why each was moved.

## The research story, in order

| # | When | Work | Where | Status |
|---|---|---|---|---|
| 1 | Dec 2025 | RL foundations: Silver lectures, TRPO, PPO, DDPG; CartPole (PPO) and Pendulum (DDPG) | `journey/1_rl_foundations/` | finished; PPO is used later inside GAIL |
| 2 | Spring 2026 | IL comparison v1 (NavWorld): BC, DAgger, simplified GAIL and "IRL", VO expert | `journey/2_il_comparison_v1_navworld/` | **superseded by #6**; flaws listed below |
| 3 | May 2026 | Independent study: CBF-QP on a scripted controller, YOLOv8 + MiDaS sensing, stereo calibration, CNN visual BC | `journey/3_independent_study/` | **superseded by #5**; contains synthetic figures |
| 4 | Jul–Aug 2026 | Visual BC vs BC-regularised PPO-GAIL from 84×84 RGB, 3 seeds, locked test set | `summer2/` Parts 1–8 | **current** (the submitted PDF in `journey/4_…` is not) |
| 5 | Oct 2026 | Discrete-time CBF safety layer for the learned policies: learned detector with a measured error bound, moving obstacles, ~11 ms loop | `summer2/` Part 9 | **current, headline result** |
| 6 | Oct 2026 | IL comparison v2: BC / DAgger / GAIL / AIRL, lidar, random start/goal, 3 seeds, all failed attempts kept | `summer2/` Part 10 | **current**; paper draft `summer2/report/il_comparison_paper.tex` |
| 7 | Dec 2026 | Does BC lose because MSE averages the expert's choices? Classification head vs MSE on both tasks | `summer2/` Part 11 | **current**; mostly a negative result |

## Key documents

| Document | Purpose |
|---|---|
| [`slides/research_talk.tex`](slides/research_talk.tex), [`slides/SPEAKER_NOTES.md`](slides/SPEAKER_NOTES.md) | The talk and what to say on each slide |
| [`summer2/README.md`](summer2/README.md) | Setup, every command, seed bands, what must be disclosed |
| [`summer2/docs/record_work.md`](summer2/docs/record_work.md) | Why BC trails the expert: diagnostic tests 1–5 (raw material for the report) |
| [`summer2/docs/RESULTS.md`](summer2/docs/RESULTS.md) | Every current headline number, with its source file |
| [`summer2/docs/CBF_SAFETY_FILTER.md`](summer2/docs/CBF_SAFETY_FILTER.md) | CBF safety layer: design, proofs, assumptions, results |
| [`summer2/docs/IL_COMPARISON.md`](summer2/docs/IL_COMPARISON.md) | IL comparison v2 |
| [`summer2/docs/BUILD_LOG.md`](summer2/docs/BUILD_LOG.md) | Every failure, retry and fix, written as stories |
| [`summer2/docs/INTERVIEW_QA.md`](summer2/docs/INTERVIEW_QA.md), `PRESENTATION_SCRIPT_ENTRY{1,2}.md` | Q&A prep and spoken scripts for the two main projects |
| [`summer2/docs/CODE_GUIDE.md`](summer2/docs/CODE_GUIDE.md), [`summer2/runs/README.md`](summer2/runs/README.md) | What each module, script and run directory is |

## Which numbers are current (read before quoting anything)

| Topic | Current source of truth | Superseded numbers to avoid |
|---|---|---|
| Visual BC vs PPO-GAIL | `summer2/runs/benchmark_multiseed/results.md`: BC 57.3 ± 1.7 %, GAIL dev-selected 56.5 ± 2.9 % (n.s.), GAIL final 10.3 ± 7.6 % | "GAIL 56 % vs BC 51 %, +5 pp" in the submitted summer PDF |
| CBF safety layer | `summer2/runs/cbf_benchmark/results.md`: BC collisions 42 % → 0 % (true geometry), → 0.2 % (pixels + margin) | Independent Study CBF results (scripted controller, single trajectory, h = 0.0402) |
| IL comparison | `summer2/runs/il/benchmark/results.md`: BC 52.0 %, DAgger 55.5 %, GAIL 52.0 %, AIRL 45.7 % (dev-selected), expert 95 %, no-avoidance baseline 33.5 % | Everything from NavWorld: `Comparative_Study_Report.pdf` (expert 74 %, "DAgger 32 %, most consistent") and the notebook's own outputs |
| BC action head | `summer2/runs/action_head/{visual,lidar}/results.md`: visual BC 57.3 → 60.8 % (n.s. per seed), lidar BC 52.0 → 48.7 % (n.s.) | — |
| Perception | `summer2/runs/perception/metrics.json`: precision 100 %, recall 99.5 %, error bound 0.153 | "98.5 % depth rank accuracy" in `VisionToAction.ipynb` (scored against MiDaS itself, no ground truth) |

## Known issues in the older projects (be ready to explain these)

1. **`Independent_Study.pdf` contains plotted values that do not come from experiments.** The
   h(x) "Safety Reliability" curve in Part III was generated from a sine curve plus noise.
   Some collision/timeout values were estimated, and some sweep points were interpolated.
   The PDF restarts figure numbers in each part. The generating notebook (`Untitled0.ipynb`)
   is in the archive. The 100 % audit number itself is logged in `CNNencoderIS.ipynb`; the
   plotted curve is not. Do not present these figures. The logged replacement is
   `summer2/runs/cbf_benchmark/barrier_trace.png`.
2. **NavWorld learners do not clearly beat a no-avoidance baseline.** A straight-to-goal
   policy scores about 22 % at 5 obstacles (measured during the redesign,
   `summer2/docs/BUILD_LOG.md` B1); the learners score 16–22 % there.
3. **NavWorld GAIL and IRL are simplified.** GAIL has no RL step: the policy is trained by
   backpropagating through the discriminator. The "IRL" is a reward model trained against
   uniform noise, followed by reward-weighted BC.
4. **The NavWorld density sweep truncates the input** to 5 obstacles, so at 8, 10 and 15
   obstacles the policy cannot see most of them.
5. **The NavWorld comparison uses one seed**, with a different set of test seeds for each method.
6. **`Comparative_Study_Report.pdf` reports pre-bug-fix numbers** (expert 74 %). The notebook's
   stored outputs come from a later rerun (expert 100 %) and match no report.

Issues 2–6 are fixed by the v2 comparison (summer2 Part 10; `BUILD_LOG.md` B1–B2). Issue 1
is fixed by the CBF work (Part 9); the old PDF itself is left unchanged as a record.
