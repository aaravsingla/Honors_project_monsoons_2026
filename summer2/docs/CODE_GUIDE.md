# Code guide

How the pieces fit together, and what each file does. All paths are relative to
`summer2/`.

```
            collect_expert_data ──► data/expert_* (RGB frames + expert actions, by episode)
                                          │
      ┌──────────── train_bc ◄────────────┤
      │                                   │
      ▼                                   ▼
  runs/bc_s*  ──(warm start)──►  train_gail (PPO + discriminator) ──► runs/gail_final_s*
      │                                                                     │
      └──────────────► benchmark_multiseed ◄────────────────────────────────┘
                                │                     (locked test set, sweep, stats)
                                ▼
                        runs/benchmark_multiseed/

  train_perception ──► runs/perception/ ──┐
                                          ▼
  policies (bc / gail) ──────────► evaluate_cbf ──► runs/cbf_benchmark/
                                          ▲     plot_cbf_examples, time_cbf_loop
                                 src/cbf_filter.py
```

## `src/` — library

| Module | Key objects | Notes |
|---|---|---|
| `env.py` | `EnvConfig`, `NavEnv` | 10×10 world, single integrator `p += u·dt` (dt = 0.15, ‖u‖ ≤ 1), circular obstacles, fixed start (1,1) / goal (9,9). `render_rgb()` gives the 84×84 learner observation; `privileged_state()` exposes geometry for the expert only. `reset(obstacle_speed=s)` adds constant-velocity obstacles that reflect off walls (static scenes are bit-identical to before). `effective_obstacle_velocities()` gives the exact next-step obstacle displacement, wall clamp included. |
| `expert.py` | `VelocityObstacleExpert` | Samples 289 candidate velocities, keeps those whose straight-line path stays clear of every (extrapolated) obstacle over a 2 s horizon, and scores them by goal progress, deviation and clearance. Privileged; never seen by learners. |
| `dataset.py` | `EpisodeRecord`, `read_manifest`, `write_manifest`, `split_records_by_episode`, `VisualEpisodeDataset` | Episode-sharded `.npz` demonstrations plus a JSON manifest listing exactly which seeds form each split. Validation splits are by episode, not by frame, to avoid leakage. |
| `models.py` | `VisualEncoder`, `VisualBCPolicy`, `GaussianActorCritic`, `StateActionDiscriminator` | Nature-DQN-style CNN encoder (84×84 → 256). BC uses a tanh head. The PPO actor is a tanh-squashed Gaussian with the correct log-prob correction. The discriminator scores (image, action). |
| `buffer.py` | `RolloutBuffer`, `compute_gae` | On-policy storage and GAE for PPO. |
| `evaluate.py` | `rollout_episode`, `evaluate_policy`, `EpisodeResult` | Shared rollout/evaluation used by every evaluation script. |
| `cbf_filter.py` | `CBFConfig`, `CBFSafetyFilter`, `FilterResult`, `solve_2d_qp` | Discrete-time CBF QP: linear sufficient constraints from convexity of the distance barrier, wall rows, an inscribed speed polygon, an exact 2-D active-set solver, and a minimal common slack when infeasible. Full derivation in `docs/CBF_SAFETY_FILTER.md`. |
| `perception.py` | `ObstacleDetector`, `ObstaclePerception`, `ObstacleTracker`, `make_targets`, `decode`, `match_detections`, `render_labelled_scene` | CenterNet-style detector (heatmap + sub-cell offset + radius on a 42×42 grid) that turns an image into `[x, y, r]` circles. Greedy gated matching. A constant-velocity tracker (least-squares slope over 6 frames). Training-data renderer with the robot placed near obstacles and with overlapping obstacles. |
| `action_head.py` | `AbsoluteVelocityBins`, `GoalRelativeCandidates`, `soft_targets` | Discrete action codebooks for BC: a world-frame grid (image-only visual BC) and the expert's own 289 goal-relative candidates (lidar, exact). `soft_targets` gives Gaussian soft labels. `VisualBCPolicy(head="classifier")` and `il.MLPClassifierPolicy` use them. |
| `lidar.py` | `Lidar` | 32-ray range sensor (fixed world angles, range 5) + goal vector + goal distance = 35-D state for the IL comparison. Sees every obstacle at any density. |
| `il.py` | `MLPPolicy`, `MLPActorCritic`, `MLPDiscriminator`, `AIRLDiscriminator`, `run_episode`, `evaluate`, `straight_to_goal`, `wilson`, `mcnemar_exact` | IL comparison models and rollouts. `run_episode(..., record=, expert=)` is also the DAgger labelling step. `AIRLDiscriminator.reward(obs)` is the recovered reward g(s). |
| `plotting.py` | `plot_trajectory_grid` | Trajectory grids from logged rollouts. |
| `config.py`, `run_io.py`, `utils.py` | `load_yaml`, `create_run_directory`, `write_json`, `append_csv_row`, `set_global_seed`, `ensure_directory` | Small helpers. `create_run_directory` refuses to overwrite an existing run. |

## `scripts/` — entry points (run as `python -m scripts.<name>`)

| Script | Does | Writes |
|---|---|---|
| `smoke_test` | Expert-only diagnostic rollouts | stdout |
| `collect_expert_data` | Rolls out the VO expert and saves successful episodes for a split | `data/expert_<split>/` |
| `train_bc` | Visual BC, episode-level validation split. `model.head: regression` (MSE, `configs/bc.yaml`) or `classifier` (cross-entropy over bins, `configs/bc_cls.yaml`) | `runs/<name>/` |
| `train_gail` | BC-regularised PPO-GAIL: rollouts, discriminator update, PPO update with KL early stop, BC auxiliary loss, dev-set selection | `runs/<name>/` |
| `run_multiseed.sh` | The queue that trained every reported model (BC ×3, GAIL ×3, ablation) | `runs/`, `runs/_logs/` |
| `benchmark` | Single-seed benchmark (superseded). Kept because the other scripts import its helpers: `load_bc_policy`, `load_gail_policy`, `mcnemar_paired_test`, `wilson_interval`, `evaluate_expert` | — |
| `benchmark_multiseed` | **Final BC vs GAIL benchmark**: held-out table, per-seed McNemar tests, density sweep, collapse figures | `runs/benchmark_multiseed/` |
| `train_perception` | Generates labelled images, trains the detector, picks the threshold and ε on val, reports on test, measures velocity error on moving-obstacle rollouts | `runs/perception/` |
| `evaluate_cbf` | **CBF benchmark**: 4 policies × seeds × {none, gt, perceived, perceived_margin} × obstacle speeds {0, 0.25, 0.5}, in parallel | `runs/cbf_benchmark/` |
| `il_collect` | 200 lidar expert demos (8 obstacles, random endpoints) and the dev / locked-test / sweep scene lists | `data/il/` |
| `il_train` | One IL run: `--method bc\|dagger\|gail\|airl\|bc_cls\|dagger_cls --seed N` (`*_cls` = classification head, `action_head.{mode,sigma}`), plus `--override section.key=value` for probes. GAIL/AIRL switches: `absorbing`, `reward_type`, `bc_warm_start`, `critic_warmup_iterations`. | `runs/il/<method>_s<seed>/` |
| `il_run_all.sh` | All 4 methods × seeds 0/1/2 in parallel | `runs/il/` |
| `il_benchmark` | Locked test + density sweep for every run and checkpoint, pooled and per-seed McNemar tests, figures, AIRL reward map. `--from-csv` recomputes without re-running. | `runs/il/benchmark/` |
| `benchmark_action_head` | MSE vs classification head on either task's locked test set and density sweep, per-seed and pooled McNemar vs MSE BC | `runs/action_head/<task>/` |
| `plot_cbf_examples` | Trajectories, barrier trace and clearance histograms from real rollouts | `runs/cbf_benchmark/*.png` |
| `time_cbf_loop` | Per-component latency of the full loop on CPU and MPS/CUDA | `runs/cbf_benchmark/timing.json` |

## `tests/` (47 tests, `python -m pytest -q`)

| File | Covers |
|---|---|
| `test_env.py`, `test_env_dynamic.py` | Determinism, collision logic, rendering; moving obstacles stay in bounds, static scenes unchanged, wall-aware velocity predicts motion exactly |
| `test_expert.py` | Expert actions are finite and bounded |
| `test_models.py`, `test_ppo.py` | Model shapes, actor-critic sampling, discriminator and GAE shapes (the PPO update itself has no unit test) |
| `test_cbf_filter.py` | QP solver vs OSQP and brute force; the DT-CBF condition on 2,000 random scenes (static and moving); speed and walls always hold; static scenes are never infeasible; relaxation is reported; robustness to bounded estimation error; closed-loop zero collisions; no collision without relaxation on moving obstacles |
| `test_il.py` | Lidar geometry; default reset unchanged; random endpoints seeded and ≥ 6 apart; straight-to-goal direction; vectorised expert = per-candidate loop; actor log-probs of env actions; AIRL shaping masked at episode end |
| `test_action_head.py` | Bin round trip and quantisation bound; goal-relative candidates reproduce the expert's actions exactly; classifier policies return bounded velocities; old MSE checkpoints still load |
| `test_perception.py` | Coordinate round trip; label encoding decodes to ground truth exactly; detector shapes; matching; tracker velocity |

## Conventions

- **Coordinates:** world units, origin bottom-left. Image row 0 is the top (y = 10).
  1 pixel = 10/83 ≈ 0.12 world units.
- **Actions:** 2-D velocity in world units per second. Every action is clipped by
  magnitude, never per component; per-component clipping rotates the action, which was a
  bug in the old NavWorld code.
- **Seeds:** see the seed-band table in `../README.md`. Every split and benchmark has its
  own disjoint band.
- **Devices:** training uses `--device auto` (CUDA, then MPS, then CPU). The CBF benchmark
  runs policies on CPU with one thread per worker process.
