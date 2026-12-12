# Summer Project Build Parts

Build, review, and commit each part independently. Do not begin a later part until the acceptance check for the current part passes.

| Part | Goal | Main outputs | Acceptance check |
|---|---|---|---|
| 1 | Reproducible project foundation | package layout, dependencies, configuration, utilities, README | fresh setup and import work |
| 2 | Synthetic visual world and VO expert | deterministic RGB navigation environment, collision logic, expert, tests, smoke run | tests pass; expert can produce valid actions |
| 3 | Expert demonstration dataset | collection script, train/test seed manifests, episode-sharded image-action data | data can be collected and replayed |
| 4 | Visual BC baseline | CNN action regressor, episode-level validation split, checkpoint/logging | BC train/evaluate commands work |
| 5 | PPO building blocks | CNN Gaussian actor-critic, rollout buffer, GAE, PPO update tests | PPO metrics/KL/clip fraction log correctly |
| 6 | PPO-GAIL training | image-action discriminator, GAIL rewards, on-policy training loop | GAIL uses rollouts plus PPO, not direct discriminator backprop |
| 7 | Final evaluation and figures | fixed held-out benchmark, robustness sweep, CSV-derived plots | BC/GAIL/expert table can be regenerated |
| 8 | Submission package and optional CBF | report assets, advisor demo, optional action filter | claims match measured evidence |

## Review rule for every part

1. Run its commands from a clean shell.
2. Read the generated logs or tests yourself.
3. Commit only code and small configuration/docs; do not commit generated datasets/checkpoints unless intentionally using Git LFS.
4. Record any changed assumption in `README.md` or a configuration file.

## Current status

- [x] Part 1 - project foundation
- [x] Part 2 - environment and VO expert
- [x] Part 3 - demonstrations: `expert_train` (250 eps), `expert_dev200` (200), `expert_test200` (200)
- [x] Part 4 - visual BC baseline, trained at seeds 42/43/44 (`runs/bc_s4*`)
- [x] Part 5 - PPO components (actor-critic, buffer, GAE, clipped update); shape tests in `tests/test_models.py`, `tests/test_ppo.py`
- [x] Part 6 - BC-regularized PPO-GAIL trained at seeds 42/43/44 for the full
      80-iteration budget (`runs/gail_final_s4*`), plus a `bc_coef=0.25` ablation
- [x] Part 7 - multi-seed benchmark in `runs/benchmark_multiseed/` (held-out table with
      mean +/- std over seeds, per-seed paired McNemar tests, density sweep, collapse and
      mechanism figures). The superseded single-seed `runs/benchmark/` and the development runs were moved to `~/Desktop/research_archive_2026-10-10/`.
- [x] Part 8 - report written
- [x] Part 9 - CBF safety filter on learned policies, learned obstacle perception, moving obstacles (see docs/CBF_SAFETY_FILTER.md)
- [x] Part 10 - IL comparison (BC / DAgger / GAIL / AIRL, lidar, random endpoints, 3 seeds, locked test, density sweep); see docs/IL_COMPARISON.md and docs/BUILD_LOG.md Part B
- [x] Part 11 - BC action head: classification (soft labels) vs MSE regression on both tasks, 3 seeds, locked tests; see docs/RESULTS.md §6 and docs/BUILD_LOG.md Part D

### Result summary (see `runs/benchmark_multiseed/results.md`)

On the locked 200-scene test set, over 3 training seeds:

| Method | Success |
|---|---|
| VO expert (privileged) | 100% |
| Visual BC | 57.3% +/- 1.7 |
| BC-reg PPO-GAIL (dev-selected) | 56.5% +/- 2.9 |
| BC-reg PPO-GAIL (final iterate) | 10.3% +/- 7.6 |

The dev-selected GAIL checkpoint is iteration 5 in every seed, i.e. effectively the BC
warm-start, and is statistically indistinguishable from BC (paired McNemar, all seeds
ns). The final iterate is significantly *worse* than BC in every seed (p < 0.0001).
Cause: the discriminator collapses to a constant classifier, so the GAIL reward is
uninformative. The earlier "+5pp GAIL over BC" was an artifact of a 20-iteration budget
and a 50-episode selection set.
