# Results — every headline number and where it comes from

All numbers are copied from generated files (the source is named under each table).
If a number is not in this file or in those sources, do not quote it.

Common protocol: locked test set `data/expert_test200` (200 scenes, 5 static obstacles,
seeds 60000+), never used for model selection. Learned policies are trained at seeds
42/43/44 and reported as mean ± std over seeds.

---

## 1. Visual BC vs BC-regularised PPO-GAIL

Source: `runs/benchmark_multiseed/results.md`.

| Method | Success | Collision | Timeout |
|---|---|---|---|
| VO expert (privileged geometry)¹ | 100.0 % | 0.0 % | 0.0 % |
| Visual BC | **57.3 ± 1.7 %** | 42.0 ± 1.2 % | 0.7 % |
| BC-reg. PPO-GAIL, dev-selected | **56.5 ± 2.9 %** | 42.5 ± 2.7 % | 1.0 % |
| BC-reg. PPO-GAIL, final iterate | **10.3 ± 7.6 %** | 64.5 ± 8.2 % | 25.2 % |

¹ 100 % by construction: the locked test set keeps only scenes the expert solved (3 of 203
generated scenes were dropped: 2 collisions, 1 timeout). The IL test set (§5) is not filtered.

- **Paired exact McNemar, BC vs dev-selected GAIL:** not significant in any seed
  (p = 1.00, 0.23, 1.00).
- **BC vs final GAIL:** worse by 37 to 55 points in every seed, p < 0.001.
- **Mechanism:** the discriminator collapses towards a constant classifier. Its loss stays
  within 0.01 of 2 ln 2 until iterations 31–39, and its balanced accuracy is exactly 0.5 for
  the first 6–15 iterations (it later reaches 0.77–0.83). The reward is therefore
  nearly constant, and PPO ends up optimising noise. The `bc_coef = 0.25` ablation shows
  the same collapse.
- **Dev-set selection:** it picks iteration 5 in every seed, which is essentially the BC
  warm start.

**Robustness to obstacle density** (100 fresh scenes per density, seeds 7000+; same source):

| Method | 3 obs | 5 obs | 8 obs | 10 obs |
|---|---|---|---|---|
| VO expert | 100 % | 99 % | 93 % | 91 % |
| Visual BC | 80 ± 2 % | 64 ± 3 % | 30 ± 1 % | 14 ± 1 % |
| PPO-GAIL dev-selected | 77 ± 0 % | 61 ± 4 % | 32 ± 4 % | 17 ± 0 % |
| PPO-GAIL final | 22 ± 11 % | 15 ± 10 % | 5 ± 3 % | 2 ± 2 % |

## 2. Obstacle perception (for the CBF)

Source: `runs/perception/metrics.json`. The detector is trained on 20k images, with the
threshold and error bounds chosen on 2k validation images and reported on 2k test images
(2–10 obstacles each).

| Metric | Test value |
|---|---|
| Precision / recall | 100.0 % / 99.5 % |
| Centre error, mean / 95th / 99th pct | 0.053 / 0.093 / 0.110 world units (1 px = 0.12) |
| Radius error, mean / 99th pct | 0.026 / 0.065 |
| Error bound ε_p (centre + radius, val 99th pct) | 0.153 (held on 98.9 % of test detections) |
| Velocity error (tracker), mean / 99th pct | 0.11 / 0.68 (ε_v = 0.684 from val) |
| CBF margin, static / moving obstacles | 0.153 / 0.256 |

## 3. CBF safety filter on learned policies

Source: `runs/cbf_benchmark/results.md` (600 paired episodes per learned-policy row,
200 for go-to-goal). Modes:
- **none:** raw policy action.
- **gt:** CBF on simulator geometry.
- **pixels:** CBF on detected obstacles, no margin.
- **pixels + margin:** CBF on detected obstacles, inflated by ε.

**Static obstacles**

| Policy | Filter | Success | Collision | Timeout |
|---|---|---|---|---|
| Visual BC | none | 57.3 ± 1.7 % | 42.0 ± 1.2 % | 0.7 % |
| Visual BC | gt | 94.7 ± 1.9 % | **0.0 %** | 5.3 % |
| Visual BC | pixels | 63.0 ± 1.5 % | 35.3 ± 0.9 % | 1.7 % |
| Visual BC | pixels + margin | 89.3 ± 2.8 % | **0.2 ± 0.2 %** | 10.5 % |
| PPO-GAIL dev-selected | pixels + margin | 89.0 ± 3.6 % | 0.3 ± 0.2 % | 10.7 % |
| PPO-GAIL final (RL) | none | 10.3 ± 7.6 % | 64.5 ± 8.2 % | 25.2 % |
| PPO-GAIL final (RL) | pixels + margin | 25.3 ± 10.1 % | **0.3 ± 0.2 %** | 74.3 % |
| Go-to-goal (no learning) | gt / pixels + margin | 96.5 % / 93.0 % | 0.0 % / 0.5 % | 3.5 % / 6.5 % |

**Moving obstacles** (speed relative to the robot's maximum; policies were trained on
static scenes only)

| Policy | Speed | Collision: none → gt → pixels + margin | Success: none → pixels + margin |
|---|---|---|---|
| Visual BC | 0.25 | 53.0 → 1.8 → 4.5 % | 46.5 → 74.5 % |
| Visual BC | 0.5 | 65.5 → 5.5 → 7.2 % | 34.3 → 65.5 % |
| PPO-GAIL final | 0.5 | 73.3 → 13.5 → 15.7 % | 12.7 → 26.7 % |

- **Guarantee check:** "collisions without relaxation" is 0 in every `gt` row. Every
  remaining collision with moving obstacles in the `gt` rows occurs in an episode that had an
  infeasible (relaxed) QP step,
  which the theory excludes.
- **Significance:** every reduction in collisions from none to gt and from none to
  pixels + margin is significant (exact McNemar, p < 1e-40).
- **Not covered by the guarantee:** with pixels + margin, a few moving-obstacle collisions
  happen in episodes with no relaxed step (for example 11 of 600 for BC at speed 0.25). The
  perception bound is a 99th percentile, so it does not cover every estimate.

## 4. Latency

Source: `runs/cbf_benchmark/timing.json` (Apple M-series laptop, batch size 1).

| Device | Full loop mean / p95 | Rate | Largest component |
|---|---|---|---|
| CPU, 1 thread | 11.6 / 17.9 ms | 86 Hz | detector 9.4 ms (QP 0.4 ms) |
| MPS (GPU) | 11.0 / 16.1 ms | 91 Hz | detector 6.7 ms (QP 0.4 ms) |

The simulated control period is 150 ms.

## 5. IL comparison: BC vs DAgger vs GAIL vs AIRL (Entry 2)

Source: `runs/il/benchmark/results.md`.
- **Different task from §1–4:** lidar observation, random start/goal, 8 obstacles.
- **Locked test set:** 200 scenes, seeds 420000+.
- **Seeds:** 3 training seeds per method.
- **Full write-up:** `IL_COMPARISON.md`.

| Method | Test success | Paired vs BC, per seed (significant seeds) |
|---|---|---|
| VO expert (privileged) | 95.0 % | — |
| Straight to goal (no avoidance) | 33.5 % | — |
| BC | 52.0 ± 0.7 % | — |
| DAgger, dev-selected / final | 55.5 ± 1.8 % / 54.5 ± 3.9 % | +6.5 / +1.5 / +2.5 (1/3) ; final +6.5 / −4.0 / +5.0 (2/3) |
| GAIL (BC warm start), dev-selected / final | 52.0 ± 3.3 % / 31.7 ± 2.7 % | n.s. in all seeds ; final worse in 3/3 |
| AIRL (BC warm start), dev-selected / final | 45.7 ± 7.0 % / 5.8 ± 1.6 % | 1/3 worse ; final worse in 3/3 |

Density sweep (trained at 8 obstacles), success % at 3 → 15 obstacles:

| Method | Success % |
|---|---|
| Expert | 100 → 78 |
| BC | 84 → 15 |
| DAgger | 85 → 17 |
| GAIL | 84 → 20 |
| AIRL | 66 → 19 |
| Straight to goal | 70 → 5 |

## 6. BC action head: MSE regression vs classification (Part 11)

Sources: `runs/action_head/visual/results.md`, `runs/action_head/lidar/results.md`.
- **Hypothesis tested:** the VO expert picks one of a fixed set of candidate velocities and
  switches between passing left and passing right on small scene differences; MSE averages
  the two into "straight ahead". A classifier over velocity bins, decoded by argmax, cannot
  average them.
- **Heads** (`src/action_head.py`):
  - **Lidar:** the expert's own 289 goal-relative candidates, so the expert's actions are reproduced exactly.
  - **Visual:** an image-only world-frame grid of 360 headings × 4 speeds + stop (1,441 classes). The 72-heading grid would cost the quantised expert 3.5 points on the test set; 360 headings cost 0.5.
- **Labels:** Gaussian soft labels, σ = 0.3. Hard one-hot labels overfit at once. σ was chosen on the lidar dev scenes from 0.03–0.5; the test sets were evaluated once.
- **Protocol:** same locked test sets and 3 training seeds as §1 and §5. The MSE rows were
  re-evaluated and reproduce 57.3 % and 52.0 % exactly.

| Task | MSE head | Classifier head | Paired diff, per seed (p) |
|---|---|---|---|
| Visual BC (§1 task) | 57.3 ± 1.7 % | **60.8 ± 1.2 %** | +2.0 (0.56); +5.0 (0.13); +3.5 (0.21): 0/3 significant |
| Lidar BC (§5 task) | 52.0 ± 0.7 % | 48.7 ± 0.8 % | −4.0 (0.12); −3.5 (0.23); −2.5 (0.36): 0/3 |
| Lidar DAgger, dev-selected | 55.5 ± 1.8 % | 55.7 ± 2.0 % | vs MSE BC: +7.0 (0.009); +1.5; +2.5: 1/3 |
| Lidar BC, hard labels | — | 40.2 ± 1.6 % | worse than MSE BC in 3/3 seeds |
| Lidar BC, hard labels, 1,441-class grid | — | 12.0 ± 1.6 % | worse in 3/3 |

Visual density sweep, success % at 3 / 5 / 8 / 10 obstacles:

| Head | 3 | 5 | 8 | 10 |
|---|---|---|---|---|
| MSE | 80 ± 2 | 64 ± 3 | 30 ± 1 | 14 ± 1 |
| Classifier | 81 ± 0 | 66 ± 2 | 34 ± 1 | 20 ± 2 |

- **Verdict:**
  - **Visual BC:** a small, consistent gain (+3.5 points, higher in all 3 seeds), largest in dense scenes, but not significant in any single seed.
  - **Lidar BC:** no gain.
  - **Mode-averaging is therefore not the main reason BC trails the expert.** The roughly 40-point gap remains on both tasks.

## 7. How to read these results

1. **GAIL does not beat BC here**, and the reason is diagnosed: discriminator collapse.
   That is a negative result backed by enough data to rule out noise, not an inconclusive
   one.
2. **Visual BC degrades sharply with obstacle density** (80 % at 3 obstacles, 14 % at 10),
   while the privileged expert stays above 90 %. The gap between seeing pixels and knowing
   the geometry is larger than any BC-vs-GAIL difference.
3. **The CBF filter removes almost all collisions**, but only with an explicit perception
   margin, and at the cost of more timeouts.
4. **Most of the safety comes from the filter, not the learned policy.** On this
   fixed-start, sparse-obstacle task, a go-to-goal controller with the same filter does as
   well as filtered BC.

5. **In the IL comparison, BC is a strong baseline.** DAgger adds a few points at best,
   adversarial IL does not beat BC and erodes it with more training, and the gap to the
   expert (about 40 points) dominates every difference between methods.
6. **Changing BC's loss does not close the gap.** A classification head helps visual BC
   by a few points (not significant per seed) and does not help lidar BC (§6).

For the limits of each claim, see `CBF_SAFETY_FILTER.md` §3 ("What is not guaranteed") and
the disclosure list in `../README.md`.
