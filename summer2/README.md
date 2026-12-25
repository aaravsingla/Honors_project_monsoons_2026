# summer2 — visual imitation learning for navigation, with a CBF safety layer

A small, fully reproducible 2-D simulation study:

> A robot sees only an 84×84 RGB image of an obstacle field and must reach a goal. It
> learns from a Velocity-Obstacle (VO) expert by **visual Behaviour Cloning** or
> **BC-regularised PPO-GAIL**. A **discrete-time Control Barrier Function (CBF) filter**,
> fed either by simulator geometry or by a **learned obstacle detector reading the same
> image**, makes the learned policies safe, including around **moving obstacles**.

| Question | Answer (details in [docs/RESULTS.md](docs/RESULTS.md)) |
|---|---|
| Does PPO-GAIL beat visual BC? | No. 56.5 % vs 57.3 % (n.s., 3 seeds), and the final GAIL iterate drops to 10 %. The cause (found in Dec 2026, [docs/VISUAL_GAIL_DIAGNOSIS.md](docs/VISUAL_GAIL_DIAGNOSIS.md)) was critic gradients through the shared CNN encoder. Fixed: final 57.8 ± 2.4 % (≈ BC), but a random-reward control does as well, so the pixel discriminator adds nothing. |
| Does the CBF filter make the learned policies safe? | Yes, under stated assumptions. BC collisions fall from 42 % to 0 % with true geometry, and to 0.2 % from pixels plus a measured error margin. |
| Is it real-time? | The full image → policy → detector → QP loop takes about 11 ms (≈ 90 Hz) on a laptop CPU or GPU. |
| Does a classification head (instead of MSE) fix BC? | Not substantially. Visual BC 57.3 % → 60.8 % (higher in 3/3 seeds, not significant per seed); lidar BC 52.0 % → 48.7 % (n.s.). See [docs/RESULTS.md](docs/RESULTS.md) §6. |
| Then why is BC ~40 points below the expert? | Not a bug, capacity or visibility. Mostly compounding error: BC tracks the expert on expert states, drifts, and fails to steer away 1–2 steps before impact (58–66 % of collisions). Lidar BC solves only 52.8 % of its own training scenes; 4× more demos give only 54 → 63 %; better observations give at most +3. See [docs/record_work.md](docs/record_work.md). |
| BC vs DAgger vs GAIL vs AIRL (lidar, random start/goal)? | BC 52 %, DAgger 55.5 % (small, not robust), GAIL 52 % (≈ BC), AIRL 46 %; expert 95 %, no-avoidance baseline 33.5 %. Adversarial training erodes BC. See [docs/IL_COMPARISON.md](docs/IL_COMPARISON.md). |
| Why did GAIL/AIRL erode BC on lidar, and can it be fixed? | Recipe faults, not bugs: a near-noise discriminator reward (GP 10), no BC anchor, termination bias. Fixed recipe: = BC at 200 demos, +12 pp over BC with 5–10 demos; DAgger still best. See [docs/GAIL_AIRL_DIAGNOSIS.md](docs/GAIL_AIRL_DIAGNOSIS.md) and [`../gail_airl_fixed/`](../gail_airl_fixed/README.md). |
| Does on-policy data (DAgger) help the visual policy? | Yes, with an equal-budget design (DAgger v2): 72.5 ± 1.1 % vs BC 57.3 % and vs the same pipeline on demos only 65.3 % (both 3/3 seeds significant); vs BC-1000 68.3 %, +4 n.s. See [docs/RESULTS.md](docs/RESULTS.md) and BUILD_LOG E8. |

## Documentation

| Document | Read it for |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | Every headline number, with the file it comes from |
| [docs/add_on.md](docs/add_on.md) | Report add-ons: combined scaling plot, density sweep, CBF and locked test for BC-1000 / margin 0.3, failure gallery |
| [docs/record_work.md](docs/record_work.md) | Why BC trails the expert: diagnostic tests 1–5 (no bug; mostly compounding error) |
| [docs/CBF_SAFETY_FILTER.md](docs/CBF_SAFETY_FILTER.md) | The safety layer: math, proofs, assumptions, limitations, results |
| [docs/IL_COMPARISON.md](docs/IL_COMPARISON.md) | IL comparison (BC / DAgger / GAIL / AIRL): task, protocol, results, interpretation |
| [docs/GAIL_AIRL_DIAGNOSIS.md](docs/GAIL_AIRL_DIAGNOSIS.md) | Why lidar GAIL/AIRL failed: probes, literature check, fixes (runs in `../gail_airl_fixed/`) |
| [docs/VISUAL_GAIL_DIAGNOSIS.md](docs/VISUAL_GAIL_DIAGNOSIS.md) | Why visual PPO-GAIL collapsed (shared encoder) and the fixed recipe |
| [docs/BUILD_LOG.md](docs/BUILD_LOG.md) | **Interview prep:** every failure, retry, design change and fix, as short stories |
| [report/il_comparison_paper.tex](report/il_comparison_paper.tex) | Draft paper for the IL comparison (compile on Overleaf) |
| [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) | What each module and script does, and how they connect |
| [runs/README.md](runs/README.md) | What is in each run directory |
| [IMPLEMENTATION_PARTS.md](IMPLEMENTATION_PARTS.md) | Part checklist (Parts 1–11) |
| [`../journey/4_summer_project_submission/plan_summer.md`](../journey/4_summer_project_submission/plan_summer.md) | Original project plan and non-goals |

## Layout

```
summer2/
├── src/            library code (env, expert, models, PPO buffer, CBF filter, perception, ...)
├── scripts/        command-line entry points (collect, train, evaluate, benchmark, plot, time)
├── tests/          pytest suite, 52 tests (incl. numerical checks of every CBF guarantee)
├── configs/        bc.yaml, bc_cls.yaml, gail_ppo_final.yaml + gail_ppo_fixed.yaml (visual), il.yaml (IL comparison)
├── data/           visual demos: expert_train (250), expert_dev200, expert_test200 (locked);
│                   il/ (lidar demos + dev / locked-test / sweep scene lists)
├── runs/           generated results (see runs/README.md); only tables, JSON, figures and logs
│                   are in git, checkpoints and rollout data stay local
├── docs/           documentation (above)
└── report/         il_comparison_paper.tex (draft paper, IL comparison). The submitted
                    summer report is ../journey/4_summer_project_submission/ (PDF); its
                    LaTeX source and development plots were archived (numbers superseded).
```

## Setup

```bash
cd summer2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt   # numpy, torch, matplotlib, pyyaml, pytest, scipy, osqp
python -m pytest -q                         # 52 tests, ~10 s
```

## Reproducing everything

All commands are run from `summer2/` with the virtual environment active. Each step
writes into `runs/` and never overwrites an existing run directory.

```bash
# 1. Expert demonstrations (disjoint seed bands)
python -m scripts.collect_expert_data --split train   --episodes 250 --seed-start 1000
python -m scripts.collect_expert_data --split dev200  --episodes 200 --seed-start 40000
python -m scripts.collect_expert_data --split test200 --episodes 200 --seed-start 60000

# 2. Visual BC + BC-regularised PPO-GAIL at seeds 42/43/44, plus the bc_coef ablation
bash scripts/run_multiseed.sh               # progress in runs/_logs/QUEUE_STATUS

# 3. Multi-seed benchmark: held-out table, paired McNemar tests, density sweep, figures
python -m scripts.benchmark_multiseed       # -> runs/benchmark_multiseed/

# 4. CBF safety layer
python -m scripts.train_perception --epochs 25        # obstacle detector  -> runs/perception/
python -m scripts.evaluate_cbf --workers 9            # filter benchmark   -> runs/cbf_benchmark/
python -m scripts.plot_cbf_examples --policy bc       # logged example figures
python -m scripts.time_cbf_loop --steps 600           # latency on CPU / MPS

# 5. IL comparison (state-based, lidar; Entry 2)
python -m scripts.il_collect --episodes 200           # data/il/
bash scripts/il_run_all.sh runs/il                    # BC, DAgger, GAIL, AIRL x seeds 0/1/2
python -m scripts.il_benchmark --workers 9            # -> runs/il/benchmark/

# 6. BC action head: classification vs MSE (Part 11)
for s in 42 43 44; do python -m scripts.train_bc --config configs/bc_cls.yaml --seed $s --run-name bc_cls_s$s; done
for s in 0 1 2; do
  python -m scripts.il_train --method bc_cls     --seed $s --runs-root runs/il_cls --run-name bc_cls_sig0.3_s$s     --override action_head.sigma=0.3
  python -m scripts.il_train --method dagger_cls --seed $s --runs-root runs/il_cls --run-name dagger_cls_sig0.3_s$s --override action_head.sigma=0.3
done
python -m scripts.benchmark_action_head --task visual --workers 9   # -> runs/action_head/visual/
python -m scripts.benchmark_action_head --task lidar  --workers 9   # needs the hard-label and sigma-sweep runs too (runs/README.md)

# 7. Dec 2026: fixed visual GAIL (+ random-reward control) and equal-budget visual DAgger v2
bash scripts/run_gail_fixed.sh               # -> runs/gail_fixed_s*/ ; benchmark: runs/benchmark_gail_fixed/
bash scripts/run_dagger_v2.sh                # DAgger v2, demos-only control, BC + shift
python -m scripts.benchmark_dagger           # -> runs/benchmark_dagger_v2/
# Lidar GAIL/AIRL fixed recipe and demo-scaling sweep: see ../gail_airl_fixed/README.md
```

Single runs and quick checks:

```bash
python -m scripts.smoke_test --episodes 50 --seed 0                       # expert-only diagnostic
python -m scripts.train_bc --config configs/bc.yaml --epochs 40 --seed 42 --run-name bc_s42
python -m scripts.train_gail --config configs/gail_ppo_final.yaml --seed 42 --train-seed-start 20000 \
  --bc-checkpoint runs/bc_s42/checkpoint_best.pt --run-name gail_final_s42
```

Evaluation of trained checkpoints is done by the benchmark scripts above
(`benchmark_multiseed`, `benchmark_action_head`, `evaluate_cbf`, `il_benchmark`).

Approximate run times on an Apple M-series laptop (from `runs/_logs/QUEUE_STATUS`): BC 40 epochs ≈ 7 min per seed; GAIL 80
iterations ≈ 10–12 min per seed; detector training ≈ 35 min; CBF benchmark ≈ 65 min on 9 cores.

## Seed bands (all disjoint)

| Use | Seeds |
|---|---|
| Expert training demos | 1000+ |
| Density sweep | 7000+ |
| GAIL rollout scenes (seed 42 / 43 / 44 / ablation) | 20000+ / 22000+ / 24000+ / 26000+ |
| Dev set (model selection) | 40000+ |
| **Locked test set** (evaluated once per method; also used by the CBF benchmark) | 60000+ |
| Perception train / val / test images | 100000+ / 200000+ / 300000+ |
| Perception velocity-error rollouts val / test | 250000+ / 350000+ |
| IL comparison: demos / dev / **locked test** / density sweep / DAgger rollouts / RL rollouts | 400000+ / 410000+ / **420000+** / 430000+ / 450000+ / 500000+ |

## Things that must be disclosed when presenting this work

- **The GAIL is BC-regularised.** It is warm-started from BC, and a BC loss
  (`bc_coef = 2.0`) stays on during PPO. Call it *BC-regularised PPO-GAIL*.
- **Dev-set early stopping picks iteration 5 in every seed.** That checkpoint is essentially
  the BC warm-start, which is why "dev-selected GAIL ≈ BC".
- **The CBF guarantee assumes the QP is feasible and the perception error is within the
  measured bound** (a 99th percentile, not a worst case). Missed detections are not covered.
  Safety costs progress: more timeouts.
- **A straight-to-goal controller with the same CBF does as well as filtered BC** on this
  task. The filter, not the learned policy, does most of the safety work.
- **The 20-iteration development runs and the "+5 pp GAIL over BC" claim are superseded.**
  They used a 10k-step budget and a 50-episode dev set. They are archived outside this
  folder (see `../README.md`).
- **IL comparison: the final GAIL/AIRL are warm-started from BC.** The from-scratch
  versions failed within the compute budget (BUILD_LOG B4–B7). Their dev-selected
  checkpoints are early (iterations 20–40) and close to BC. DAgger's gain over BC is
  significant in only 1 of 3 seeds.
- **The visual locked test set is expert-filtered.** It keeps only scenes the expert solved
  (3 of 203 dropped), so "expert 100 %" holds by construction. The IL test set is unfiltered
  (expert 95 %).
- **Classification head: σ was chosen on lidar dev scenes and reused for visual BC.** Hard
  labels and other σ values are kept in `runs/il_cls/` and `runs/action_head_attempts/`.
- **Fixed visual GAIL ≈ BC, and a random-reward control does as well**, so the gain is BC
  fine-tuning, not the discriminator. **DAgger v2 vs BC-1000 (+4 pp) is not significant per
  seed**: do not claim DAgger beats more demonstrations.
- **This is a synthetic 2-D simulation**, with a top-down camera and the robot's own position
  taken from the simulator. It is not a real-robot result.

## Project rules

- RGB images are the only *learner* observation. Simulator geometry is used only by the VO
  expert, by the ground-truth CBF (an upper bound), and for the robot's own position
  (odometry) in the perception-based CBF.
- Every run uses explicit seeds and saves its configuration and raw outcomes.
- Every figure and table is generated from logged CSV/JSON. Nothing is entered by hand.
- Model selection never touches the locked test set.
