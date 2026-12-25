# GAIL / AIRL with the fixed recipe: final runs and demo-scaling sweep

This folder is self-contained and separate from `summer2/`. Nothing in `summer2/` was modified.

- **Diagnosis that motivated this:** `../summer2/docs/GAIL_AIRL_DIAGNOSIS.md`.
- **Run date:** 2026-12-17.
- **Compute:** 48 training runs plus 6 pilot runs, about 35 min on 10 cores.

## Layout

| Path | What |
|---|---|
| `src/` | copy of `summer2/src` (env, LiDAR, expert, IL models) |
| `scripts/il_train.py` | unchanged copy of `summer2/scripts/il_train.py`; used for BC and DAgger |
| `scripts/train_fixed.py` | **the fixed GAIL/AIRL trainer**; every fix is a config switch |
| `scripts/train_baseline.py` | BC/DAgger on a demo subset (thin wrapper) |
| `scripts/evaluate_test.py` | locked-test evaluation of every run, plus statistics |
| `scripts/plot_results.py` | figures |
| `scripts/run.sh` | launches one adversarial run |
| `configs/fixed.yaml` | fixed recipe; `FIX` comments mark changes from the original |
| `configs/il_original.yaml` | original config (used for BC/DAgger) |
| `data/il/` | copy of the demos and scene manifest (same 200 demos and locked test scenes) |
| `runs/pilot/` | recipe-selection pilots (dev only) |
| `runs/final/` | 200-demo GAIL/AIRL, seeds 0–2 |
| `runs/scaling/` | 5/10/25-demo GAIL/AIRL, seeds 0–2 |
| `runs/baselines/` | BC and DAgger at 5/10/25/200 demos, seeds 0–2 |
| `logs/` | stdout of every run |
| `results/` | `test_table.md`, `summary.json`, `episodes.csv` (per-scene outcomes), `job_queue.txt` (exact commands), figures |

`.venv` is a symlink to `../summer2/.venv`.

## The fixed recipe (`configs/fixed.yaml`)

All other settings (PPO, BC warm start, critic warm-up, 400 iterations × 2048 steps) are the same as the original.

| Setting | Original | Fixed | Why |
|---|---|---|---|
| BC loss during RL | none | `bc_coef = 1.0`, constant | stops PPO random-walking away from BC (Jena et al. 2020) |
| Termination | terminal → 0 bootstrap | `ignore`: bootstrap V(s′) | removes termination bias (crash-to-escape / loiter) |
| Discriminator input | raw observations | normalised with expert mean/std | Orsini et al. 2021 |
| Discriminator size and lr | 2×256, lr 3e-4 | 1×64, lr 1e-4 | Orsini et al. |
| Gradient penalty | 10, on obs only | 1, on obs + action | 10 flattened D to a constant |
| Action fed to D | pre-clip tanh output | the action the env executes (‖a‖ ≤ 1) | removes a trivial "fake" tell |

### Pilot (seed 0, 200 iterations; dev only)

Values are mean dev success over iterations 100–200. The BC warm start scores 59 %.

| Variant | GAIL | AIRL |
|---|---|---|
| **GP 1 (chosen)** | **55 %** | **52 %** |
| Spectral norm instead of GP | 55 % | 49 % |
| BC weight annealed ×0.99 per iteration | erodes to 39 % | collapses to about 30 % |

The annealing result confirms that the BC anchor is what prevents erosion. The selection used dev scenes only; the locked test set was evaluated once, after all training.

## Results (locked test: 200 scenes, 8 obstacles, 3 seeds)

Full table: `results/test_table.md`. The p-values are per-seed exact McNemar tests against BC trained on the same demos and seed.

### 1. 200 demos: the fix removes the collapse but does not beat BC

| Method | Dev-selected | Final iterate |
|---|---|---|
| BC | 52.0 ± 0.7 | — |
| DAgger | 55.5 ± 1.8 | 54.5 ± 3.9 |
| GAIL, original (`summer2/runs/il`) | 52.0 ± 3.3 | 31.7 ± 2.7 |
| **GAIL, fixed** | **52.0 ± 2.1** (p 0.83 / 0.54 / 0.85) | **43.5 ± 0.4** |
| AIRL, original | 45.7 ± 7.0 | 5.8 ± 1.6 |
| **AIRL, fixed** | **52.0 ± 1.5** (p 0.5 / 1 / 0.7) | **34.8 ± 2.9** |

- **Dev-selected checkpoints:** both fixed methods now equal BC exactly, and seed variance is much lower (AIRL ±7.0 → ±1.5). No seed differs from BC significantly.
- **Final iterates:** much better than the original (GAIL +11.8 pp, AIRL +29 pp), but **still below BC**.
  - Dev curves hold at BC level for about 150–200 iterations, then decline slowly.
  - The BC anchor slows the drift; it does not remove it.
  - The discriminator reward still carries almost no crash information: the logged `crash_gap` has a median of +0.01 to +0.05 (it should be negative), and the GAIL 10–90 % range is 0.00 to 0.03.
- **Selection matters:** in practice, use dev selection or stop early at about 100–150 iterations.

### 2. Few demos: GAIL/AIRL beat BC significantly, but DAgger beats everything

Dev-selected checkpoints, mean ± std over 3 seeds:

| Demos | BC | GAIL (fixed) | AIRL (fixed) | DAgger |
|---|---|---|---|---|
| 5 | 2.0 ± 2.5 | **13.7 ± 2.0** (+11.7, p ≤ 3e-6 all seeds) | 10.5 ± 0.7 (+8.5) | 47.7 ± 0.8 |
| 10 | 5.7 ± 4.0 | **18.3 ± 1.4** (+12.7, p ≤ 9e-4 all seeds) | 14.8 ± 1.0 (+9.2) | 50.3 ± 0.8 |
| 25 | 18.5 ± 2.5 | **25.0 ± 1.1** (+6.5, 2 of 3 seeds p < 0.05) | 23.0 ± 2.9 (+4.5) | 50.8 ± 0.8 |
| 200 | 52.0 ± 0.7 | 52.0 ± 2.1 | 52.0 ± 1.5 | 55.5 ± 1.8 |

- **This is the expected adversarial-IL result:** the advantage over BC shrinks as demonstrations grow. It goes +12 → +6.5 → 0 pp.
  - Ho & Ermon 2016 and Kostrikov et al. 2019 report the same pattern: BC is competitive with full trajectories.
  - The low-data gains hold in every seed at 5 and 10 demos.
- **GAIL is better than AIRL at every data size.** That matches the `imitation` benchmark, where AIRL is the less reliable of the two.
- Final iterates in the low-data regime drop back toward BC; at 25 demos AIRL ends 8.7 pp **below** it. Dev selection is required.
- **DAgger with 5 demos (≈ 48 %) beats GAIL with 200.** An interactive expert is worth far more than any amount of offline adversarial learning here. The ~50–55 % ceiling, reached with 5 demos plus about 200 learner episodes labelled by the expert, is a limit of the observation/policy class, not of data.

Figures:
- `results/demo_scaling.png`: success vs number of demos, all four methods.
- `results/original_vs_fixed.png`: the 200-demo comparison, original vs fixed recipe.

## Claims these runs support

1. The original GAIL/AIRL collapse was a recipe problem: no BC anchor, termination bias and an over-regularised discriminator. With those fixed, dev-selected GAIL and AIRL match BC at 200 demos, and the final-iterate collapse shrinks from −20 / −46 pp to −8.5 / −17 pp.
2. With few demonstrations (5–10), fixed GAIL beats BC by about 12 pp, significant in all seeds. The advantage vanishes at 200 demos, as the literature predicts.
3. DAgger dominates every regime on this task, and all methods share a ceiling of about 55 %, far below the expert's 95 %. Closing that gap needs a better observation or policy class, not a different IL algorithm.

## Not done / caveats

- **A slow decline after about 200 iterations remains.** Untested candidate fixes:
  - DAC with an off-policy learner (SAC) and an absorbing state learned by the critic;
  - a KL-to-BC trust region instead of an MSE anchor;
  - early stopping.
- **The termination fix ("ignore") is the simple bootstrap-through variant**, not a true fixed-horizon environment or a learned absorbing state.
- **The density-shift sweep** from the original study was not re-run for the fixed models.
- **One recipe was used for every demo count** (chosen at 200 demos). The low-data runs were not tuned separately, which is conservative for GAIL/AIRL.

## Reproduce (from this folder)

```bash
tr '\n' '\0' < results/job_queue.txt | xargs -0 -P 9 -I{} bash -c '{}'
.venv/bin/python -m scripts.evaluate_test --workers 9 > results/test_table.md
.venv/bin/python scripts/plot_results.py
```
