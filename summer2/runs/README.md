# runs/ — directory map

Everything here is generated. Every number in the documentation comes from a file in this
directory.

## Trained models

| Directory | Contents |
|---|---|
| `bc_s42/`, `bc_s43/`, `bc_s44/` | Visual BC, training seeds 42/43/44 (40 epochs). `checkpoint_best.pt` (lowest val MSE ≈ 0.0030), `checkpoint_last.pt`, `metrics.csv`, `config.json`, `episode_split.json`. |
| `gail_final_s42/`, `gail_final_s43/`, `gail_final_s44/` | BC-regularised PPO-GAIL, 80 iterations × 1024 steps, warm-started from the BC checkpoint of the same seed (rollout bands 20000+/22000+/24000+). `checkpoint_best.pt` = dev-selected (iteration 5 in every seed), `checkpoint_last.pt` = final iterate, `checkpoint_initial.pt` = warm start. |
| `gail_ablate_bccoef025_s42/` | Same, with `bc_coef = 0.25` (rollout band 26000+). The discriminator still collapses, which rules out the BC weight as the cause. |
| `il/` | IL comparison, final runs: `{bc,dagger,gail,airl}_s{0,1,2}/` (each with `config.json`, `metrics.csv`, `summary.json`, `checkpoint_best.pt` = dev-selected, `checkpoint_last.pt` = final; AIRL also `reward_model.pt`), `_logs/`, and `benchmark/` (see below). |
| `il_attempts/` | **Every abandoned IL attempt**, kept as evidence: `a1_*` (from scratch, 3 seeds), `a2_*` (positive reward / absorbing state), `a3_*` (BC warm start), `a4_*` (3M steps; low learning rate). Each has its exact overrides in `config.json` and a log in `_logs/`. See `docs/BUILD_LOG.md` Part B. |
| `bc_cls_s42/`, `bc_cls_s43/`, `bc_cls_s44/` | Visual BC with the classification head (`configs/bc_cls.yaml`: 1,441 bins, soft labels σ = 0.3), 40 epochs. `checkpoint_best.pt` = lowest validation cross-entropy; `metrics.csv` also logs bin accuracy and decoded-action MSE. |
| `il_cls/` | Lidar BC / DAgger with the classification head (expert's 289 candidates). Final: `bc_cls_sig0.3_s*`, `dagger_cls_sig0.3_s*`. Also kept: hard labels (`bc_cls_s*`, `dagger_cls_s*`), the 1,441-class absolute grid (`bc_cls_abs_s*`), and the σ sweep used for selection on dev scenes (`bc_cls_sig{0.03,0.05,0.1,0.2,0.3,0.5}_s*`). Logs in `_logs/`. |
| `action_head_attempts/` | The visual hard-label run, stopped at epoch 10 (validation cross-entropy was lowest at epoch 2). |
| `perception/` | Obstacle detector for the CBF: `checkpoint.pt` (weights + decode threshold), `metrics.json` (precision/recall, error bounds ε, CBF margins), `training_log.csv`, `detections.png`. |

## Results

| Directory | Produced by | Contents |
|---|---|---|
| `benchmark_multiseed/` | `scripts.benchmark_multiseed` | **Final BC vs GAIL results.** `results.md` (tables + conclusions), held-out JSON, per-seed McNemar tests, density sweep (CSV/JSON/PNG), GAIL collapse and discriminator-mechanism figures. |
| `cbf_benchmark/` | `scripts.evaluate_cbf`, `scripts.plot_cbf_examples`, `scripts.time_cbf_loop` | **CBF safety-layer results.** `results.md`, `summary.json`, `episodes.csv` (one row per episode, 24,000 rows), `cbf_benchmark.png`, `trajectories.png`, `barrier_trace.png`, `clearance_hist.png`, `timing.json`. |
| `action_head/{visual,lidar}/` | `scripts.benchmark_action_head` | **MSE vs classification head.** `results.md`, `summary.json`, `episodes.csv`, `comparison.png`. |
| `il/benchmark/` | `scripts.il_benchmark` | **IL comparison results.** `results.md` (test table, pooled + per-seed McNemar, density sweep), `summary.json`, `episodes.csv`, `test_success.png`, `density_sweep.png`, `training_curves.png`, `airl_reward_map.png`. |
| `diagnostics/` | `diagnose_consistency.py`, `diagnose_overfit.py`, `diagnose_failures.py`, `diagnose_scaling_ceiling.py`, `diagnose_visual_scaling.py`, `diagnose_margin.py`, `visual_dagger.py` | Why BC trails the expert: pipeline check, tiny-set overfit, failure-moment analysis, data scaling (lidar and visual), observation ceiling, expert safety margin, visual DAgger. Written up in `docs/record_work.md`. |
| `visual_dagger/` | `visual_dagger.py run` | Fast visual DAgger: BC-1000 fine-tuned for 3 rounds × 250 learner rollouts (`s{seed}_r{round}`), rollout data in `data/visual_dagger_s*`. |
| `margin/` | `diagnose_margin.py train` | Visual BC trained on 250 demos from experts with safety margin 0.1 / 0.2 / 0.3 (`m0p10_s42` …), data in `data/expert_margin0p*`. |
| `visual_scaling/` | `diagnose_visual_scaling.py train` | Visual BC checkpoints trained on 50–1000 demos (`n{N}_s{S}`), data in `data/expert_scaling1000*`. |
| `_logs/` | all long jobs | stdout of each training/benchmark job and the queue status file. |

## Not here

The 20-iteration development runs, smoke tests and the single-seed benchmark that used to
live in `_archive/` were moved to `~/Desktop/research_archive_2026-10-10/summer2/runs/_archive/`
on 2026-10-10. None of their numbers are reported. See the `ARCHIVE_MANIFEST.md` there for
what each run was.
