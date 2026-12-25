# IL comparison — benchmark results

- Task: random start/goal, 8 static obstacles, lidar observation (lidar 32 rays (max range 5.0) + goal vector + goal distance = 35-D).
- Locked test set: 200 scenes (seeds 420000+), identical for every row; never used for training or selection.
- Learned methods: 3 training seeds (0, 1, 2); mean ± std over seeds. Expert and straight-to-goal are deterministic.
- `dev-selected` = checkpoint with the best success on 100 separate dev scenes; `final` = last iterate. BC is selected by validation MSE.

## Held-out test set

| Method | Checkpoint | Success % | Collision % | Timeout % | Pooled 95 % CI (success) |
|---|---|---|---|---|---|
| VO expert (privileged) | - | 95.0 ± 0.0 | 1.5 ± 0.0 | 3.5 ± 0.0 | 91.0–97.3 |
| Straight to goal (no avoidance) | - | 33.5 ± 0.0 | 66.5 ± 0.0 | 0.0 ± 0.0 | 27.3–40.3 |
| BC | dev-selected | 52.0 ± 0.7 | 48.0 ± 0.7 | 0.0 ± 0.0 | 48.0–56.0 |
| DAgger | dev-selected | 55.5 ± 1.8 | 44.5 ± 1.8 | 0.0 ± 0.0 | 51.5–59.4 |
| GAIL | dev-selected | 52.0 ± 3.3 | 46.0 ± 2.7 | 2.0 ± 0.7 | 48.0–56.0 |
| AIRL | dev-selected | 45.7 ± 7.0 | 40.2 ± 0.6 | 14.2 ± 6.7 | 41.7–49.7 |
| DAgger | final | 54.5 ± 3.9 | 45.0 ± 3.6 | 0.5 ± 0.4 | 50.5–58.4 |
| GAIL | final | 31.7 ± 2.7 | 64.2 ± 1.2 | 4.2 ± 1.7 | 28.1–35.5 |
| AIRL | final | 5.8 ± 1.6 | 80.2 ± 5.4 | 14.0 ± 3.9 | 4.2–8.0 |

## Paired comparisons on identical scenes (exact McNemar, pooled over seeds)

| Method | Checkpoint | vs | Pairs | Ref success | Method success | Diff (pp) | p |
|---|---|---|---|---|---|---|---|
| BC | dev-selected | Straight to goal (no avoidance) | 600 | 33.5 | 52.0 | +18.5 | 3.2e-30 |
| DAgger | dev-selected | BC | 600 | 52.0 | 55.5 | +3.5 | 0.0075 |
| DAgger | dev-selected | Straight to goal (no avoidance) | 600 | 33.5 | 55.5 | +22.0 | 2.1e-37 |
| GAIL | dev-selected | BC | 600 | 52.0 | 52.0 | +0.0 | 1 |
| GAIL | dev-selected | Straight to goal (no avoidance) | 600 | 33.5 | 52.0 | +18.5 | 2.3e-24 |
| AIRL | dev-selected | BC | 600 | 52.0 | 45.7 | -6.3 | 0.0022 |
| AIRL | dev-selected | Straight to goal (no avoidance) | 600 | 33.5 | 45.7 | +12.2 | 5.8e-08 |
| DAgger | final | BC | 600 | 52.0 | 54.5 | +2.5 | 0.091 |
| DAgger | final | Straight to goal (no avoidance) | 600 | 33.5 | 54.5 | +21.0 | 5.2e-32 |
| GAIL | final | BC | 600 | 52.0 | 31.7 | -20.3 | 7.4e-24 |
| GAIL | final | Straight to goal (no avoidance) | 600 | 33.5 | 31.7 | -1.8 | 0.35 |
| AIRL | final | BC | 600 | 52.0 | 5.8 | -46.2 | 5.8e-82 |
| AIRL | final | Straight to goal (no avoidance) | 600 | 33.5 | 5.8 | -27.7 | 2.8e-46 |

Caveat: the pooled test treats 200 scenes x 3 seeds as 600 independent pairs, which overstates significance. The per-seed tests below are the conservative view.

### Per-seed paired tests vs BC (exact McNemar, 200 pairs each)

| Method | Checkpoint | Seed 0 diff (p) | Seed 1 diff (p) | Seed 2 diff (p) | Significant seeds |
|---|---|---|---|---|---|
| DAgger | dev-selected | +6.5 (0.011) | +1.5 (0.65) | +2.5 (0.3) | 1/3 |
| GAIL | dev-selected | +4.5 (0.12) | -1.0 (0.86) | -3.5 (0.28) | 0/3 |
| AIRL | dev-selected | -7.5 (0.058) | +2.0 (0.62) | -13.5 (0.00046) | 1/3 |
| DAgger | final | +6.5 (0.011) | -4.0 (0.17) | +5.0 (0.041) | 2/3 |
| GAIL | final | -16.5 (5.4e-07) | -24.5 (5.9e-12) | -20.0 (1.6e-07) | 3/3 |
| AIRL | final | -47.5 (5e-29) | -47.5 (5e-29) | -43.5 (2.9e-25) | 3/3 |

## Obstacle-density sweep (success %, 100 scenes per density; trained at 8)

| Method | Checkpoint | 3 | 5 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|
| VO expert (privileged) | - | 100 | 100 | 99 | 99 | 87 | 78 |
| Straight to goal (no avoidance) | - | 70 | 47 | 29 | 19 | 10 | 5 |
| BC | dev-selected | 84 ± 0 | 66 ± 2 | 48 ± 3 | 36 ± 2 | 26 ± 3 | 15 ± 2 |
| DAgger | dev-selected | 85 ± 0 | 68 ± 2 | 52 ± 2 | 41 ± 1 | 29 ± 1 | 17 ± 1 |
| GAIL | dev-selected | 84 ± 1 | 67 ± 1 | 52 ± 0 | 41 ± 2 | 30 ± 3 | 20 ± 1 |
| AIRL | dev-selected | 66 ± 13 | 58 ± 8 | 48 ± 8 | 39 ± 8 | 29 ± 6 | 19 ± 4 |
| DAgger | final | 85 ± 0 | 69 ± 0 | 51 ± 1 | 42 ± 2 | 33 ± 3 | 20 ± 1 |
| GAIL | final | 67 ± 4 | 46 ± 4 | 32 ± 2 | 23 ± 0 | 12 ± 0 | 9 ± 1 |
| AIRL | final | 12 ± 5 | 10 ± 6 | 7 ± 4 | 4 ± 2 | 1 ± 1 | 1 ± 1 |
