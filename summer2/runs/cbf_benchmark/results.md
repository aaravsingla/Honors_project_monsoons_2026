# CBF safety-filter benchmark

- Scenes: locked test set `data/expert_test200` (200 scenes, 5 obstacles), identical across all rows.
- Learned policies: 3 training seeds [42, 43, 44]; numbers are mean ± std over seeds (go_to_goal has no seed).
- CBF: discrete-time, gamma = 0.5, 1 mm numerical buffer. Perception margins from `runs/perception/metrics.json`: static 0.153, moving 0.256 (world units).
- `collisions w/o relaxation` = collisions in episodes where every QP was feasible, i.e. where the guarantee's assumptions on the *filter's* geometry held. For `gt` this must be 0; for `perceived*` a non-zero value means the perception error exceeded the margin or an obstacle was missed.

## Obstacle speed 0.0

| Policy | Filter | Success % | Collision % | Timeout % | Intervened steps % | Mean change (m/s) | Relaxed steps % | Collisions w/o relaxation | Min true clearance |
|---|---|---|---|---|---|---|---|---|---|
| bc | gt | 94.7 ± 1.9 | 0.0 ± 0.0 | 5.3 ± 1.9 | 17.0 | 0.340 | 0.00 | 0 | 0.001 |
| bc | none | 57.3 ± 1.7 | 42.0 ± 1.2 | 0.7 ± 0.6 | 0.0 | 0.000 | 0.00 | 252 | -0.132 |
| bc | perceived | 63.0 ± 1.5 | 35.3 ± 0.9 | 1.7 ± 0.6 | 7.5 | 0.275 | 0.00 | 212 | -0.048 |
| bc | perceived_margin | 89.3 ± 2.8 | 0.2 ± 0.2 | 10.5 ± 2.5 | 28.0 | 0.378 | 0.00 | 1 | -0.003 |
| gail_dev | gt | 94.5 ± 1.8 | 0.0 ± 0.0 | 5.5 ± 1.8 | 17.1 | 0.352 | 0.00 | 0 | 0.001 |
| gail_dev | none | 56.5 ± 2.9 | 42.5 ± 2.7 | 1.0 ± 0.4 | 0.0 | 0.000 | 0.00 | 255 | -0.140 |
| gail_dev | perceived | 63.2 ± 2.2 | 34.8 ± 1.9 | 2.0 ± 0.4 | 8.5 | 0.288 | 0.00 | 209 | -0.059 |
| gail_dev | perceived_margin | 89.0 ± 3.6 | 0.3 ± 0.2 | 10.7 ± 3.5 | 28.3 | 0.375 | 0.00 | 2 | -0.003 |
| gail_final | gt | 27.8 ± 11.3 | 0.0 ± 0.0 | 72.2 ± 11.3 | 71.3 | 0.849 | 0.00 | 0 | 0.001 |
| gail_final | none | 10.3 ± 7.6 | 64.5 ± 8.2 | 25.2 ± 7.0 | 0.0 | 0.000 | 0.00 | 387 | -0.144 |
| gail_final | perceived | 14.2 ± 9.1 | 51.5 ± 7.4 | 34.3 ± 8.0 | 61.5 | 0.606 | 0.00 | 309 | -0.067 |
| gail_final | perceived_margin | 25.3 ± 10.1 | 0.3 ± 0.2 | 74.3 ± 9.8 | 73.0 | 0.841 | 0.00 | 2 | -0.003 |
| go_to_goal | gt | 96.5 ± 0.0 | 0.0 ± 0.0 | 3.5 ± 0.0 | 24.5 | 0.495 | 0.00 | 0 | 0.001 |
| go_to_goal | none | 29.5 ± 0.0 | 70.5 ± 0.0 | 0.0 ± 0.0 | 0.0 | 0.000 | 0.00 | 141 | -0.148 |
| go_to_goal | perceived | 42.0 ± 0.0 | 58.0 ± 0.0 | 0.0 ± 0.0 | 8.0 | 0.373 | 0.00 | 116 | -0.074 |
| go_to_goal | perceived_margin | 93.0 ± 0.0 | 0.5 ± 0.0 | 6.5 ± 0.0 | 35.0 | 0.518 | 0.00 | 1 | -0.003 |

## Obstacle speed 0.25

| Policy | Filter | Success % | Collision % | Timeout % | Intervened steps % | Mean change (m/s) | Relaxed steps % | Collisions w/o relaxation | Min true clearance |
|---|---|---|---|---|---|---|---|---|---|
| bc | gt | 83.5 ± 1.8 | 1.8 ± 0.2 | 14.7 ± 1.5 | 32.3 | 0.464 | 0.03 | 0 | -0.022 |
| bc | none | 46.5 ± 1.5 | 53.0 ± 1.4 | 0.5 ± 0.4 | 0.0 | 0.000 | 0.00 | 318 | -0.168 |
| bc | perceived | 53.8 ± 0.9 | 44.8 ± 0.5 | 1.3 ± 0.5 | 7.7 | 0.314 | 0.00 | 269 | -0.084 |
| bc | perceived_margin | 74.5 ± 2.7 | 4.5 ± 0.8 | 21.0 ± 3.5 | 44.2 | 0.541 | 0.84 | 11 | -0.066 |
| gail_dev | gt | 86.0 ± 1.2 | 1.7 ± 0.5 | 12.3 ± 0.8 | 29.2 | 0.450 | 0.03 | 0 | -0.013 |
| gail_dev | none | 46.7 ± 2.1 | 53.0 ± 2.2 | 0.3 ± 0.5 | 0.0 | 0.000 | 0.00 | 318 | -0.166 |
| gail_dev | perceived | 52.7 ± 1.5 | 45.2 ± 2.0 | 2.2 ± 0.6 | 9.9 | 0.317 | 0.00 | 271 | -0.070 |
| gail_dev | perceived_margin | 74.5 ± 1.9 | 4.3 ± 0.5 | 21.2 ± 2.2 | 44.2 | 0.538 | 0.83 | 11 | -0.073 |
| gail_final | gt | 29.5 ± 9.2 | 6.2 ± 1.6 | 64.3 ± 7.6 | 68.9 | 0.837 | 0.06 | 0 | -0.033 |
| gail_final | none | 12.2 ± 6.6 | 67.8 ± 6.5 | 20.0 ± 6.7 | 0.0 | 0.000 | 0.00 | 407 | -0.183 |
| gail_final | perceived | 14.8 ± 7.6 | 60.5 ± 7.1 | 24.7 ± 7.3 | 55.5 | 0.592 | 0.06 | 352 | -0.079 |
| gail_final | perceived_margin | 24.2 ± 6.3 | 7.2 ± 0.9 | 68.7 ± 6.4 | 71.6 | 0.841 | 0.76 | 4 | -0.092 |
| go_to_goal | gt | 99.5 ± 0.0 | 0.5 ± 0.0 | 0.0 ± 0.0 | 19.8 | 0.537 | 0.01 | 0 | -0.012 |
| go_to_goal | none | 27.5 ± 0.0 | 72.5 ± 0.0 | 0.0 ± 0.0 | 0.0 | 0.000 | 0.00 | 145 | -0.169 |
| go_to_goal | perceived | 35.5 ± 0.0 | 64.5 ± 0.0 | 0.0 ± 0.0 | 7.6 | 0.404 | 0.00 | 129 | -0.067 |
| go_to_goal | perceived_margin | 98.0 ± 0.0 | 2.0 ± 0.0 | 0.0 ± 0.0 | 32.4 | 0.600 | 0.70 | 1 | -0.097 |

## Obstacle speed 0.5

| Policy | Filter | Success % | Collision % | Timeout % | Intervened steps % | Mean change (m/s) | Relaxed steps % | Collisions w/o relaxation | Min true clearance |
|---|---|---|---|---|---|---|---|---|---|
| bc | gt | 76.3 ± 2.7 | 5.5 ± 0.8 | 18.2 ± 2.2 | 40.7 | 0.583 | 0.11 | 0 | -0.062 |
| bc | none | 34.3 ± 0.9 | 65.5 ± 1.1 | 0.2 ± 0.2 | 0.0 | 0.000 | 0.00 | 393 | -0.212 |
| bc | perceived | 43.5 ± 0.7 | 55.7 ± 0.6 | 0.8 ± 0.5 | 8.4 | 0.418 | 0.03 | 331 | -0.072 |
| bc | perceived_margin | 65.5 ± 2.3 | 7.2 ± 0.6 | 27.3 ± 2.2 | 52.2 | 0.647 | 1.08 | 0 | -0.121 |
| gail_dev | gt | 76.5 ± 1.2 | 5.7 ± 0.6 | 17.8 ± 1.5 | 40.2 | 0.572 | 0.12 | 0 | -0.053 |
| gail_dev | none | 33.8 ± 0.2 | 66.0 ± 0.4 | 0.2 ± 0.2 | 0.0 | 0.000 | 0.00 | 396 | -0.204 |
| gail_dev | perceived | 43.0 ± 1.2 | 56.2 ± 0.8 | 0.8 ± 0.5 | 8.5 | 0.420 | 0.04 | 335 | -0.074 |
| gail_dev | perceived_margin | 65.8 ± 1.8 | 6.8 ± 0.2 | 27.3 ± 1.6 | 52.1 | 0.645 | 1.06 | 0 | -0.075 |
| gail_final | gt | 31.0 ± 13.6 | 13.5 ± 2.9 | 55.5 ± 10.7 | 67.5 | 0.850 | 0.15 | 0 | -0.062 |
| gail_final | none | 12.7 ± 6.2 | 73.3 ± 3.3 | 14.0 ± 6.9 | 0.0 | 0.000 | 0.00 | 440 | -0.217 |
| gail_final | perceived | 16.0 ± 8.4 | 63.2 ± 3.6 | 20.8 ± 7.7 | 52.6 | 0.642 | 0.11 | 352 | -0.080 |
| gail_final | perceived_margin | 26.7 ± 10.1 | 15.7 ± 1.5 | 57.7 ± 8.7 | 70.1 | 0.863 | 1.10 | 2 | -0.092 |
| go_to_goal | gt | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 17.9 | 0.593 | 0.01 | 0 | 0.001 |
| go_to_goal | none | 24.0 ± 0.0 | 76.0 ± 0.0 | 0.0 ± 0.0 | 0.0 | 0.000 | 0.00 | 152 | -0.180 |
| go_to_goal | perceived | 37.0 ± 0.0 | 63.0 ± 0.0 | 0.0 ± 0.0 | 8.1 | 0.517 | 0.00 | 126 | -0.096 |
| go_to_goal | perceived_margin | 98.5 ± 0.0 | 1.5 ± 0.0 | 0.0 ± 0.0 | 27.7 | 0.688 | 0.89 | 1 | -0.126 |

## Paired collision tests (exact McNemar, none vs filter, same scenes, pooled over seeds)

| Policy | Speed | Filter | Pairs | Collision none | Collision filtered | p |
|---|---|---|---|---|---|---|
| bc | 0.0 | gt | 600 | 42.0% | 0.0% | 2.8e-76 |
| bc | 0.0 | perceived | 600 | 42.0% | 35.3% | 1.8e-12 |
| bc | 0.0 | perceived_margin | 600 | 42.0% | 0.2% | 5.5e-76 |
| bc | 0.25 | gt | 600 | 53.0% | 1.8% | 7.7e-93 |
| bc | 0.25 | perceived | 600 | 53.0% | 44.8% | 1.5e-12 |
| bc | 0.25 | perceived_margin | 600 | 53.0% | 4.5% | 9.9e-81 |
| bc | 0.5 | gt | 600 | 65.5% | 5.5% | 8.5e-109 |
| bc | 0.5 | perceived | 600 | 65.5% | 55.7% | 5.4e-17 |
| bc | 0.5 | perceived_margin | 600 | 65.5% | 7.2% | 8.7e-106 |
| gail_dev | 0.0 | gt | 600 | 42.5% | 0.0% | 3.5e-77 |
| gail_dev | 0.0 | perceived | 600 | 42.5% | 34.8% | 2.8e-14 |
| gail_dev | 0.0 | perceived_margin | 600 | 42.5% | 0.3% | 1.4e-76 |
| gail_dev | 0.25 | gt | 600 | 53.0% | 1.7% | 3.8e-93 |
| gail_dev | 0.25 | perceived | 600 | 53.0% | 45.2% | 1.8e-13 |
| gail_dev | 0.25 | perceived_margin | 600 | 53.0% | 4.3% | 5.1e-81 |
| gail_dev | 0.5 | gt | 600 | 66.0% | 5.7% | 2.1e-109 |
| gail_dev | 0.5 | perceived | 600 | 66.0% | 56.2% | 4.4e-16 |
| gail_dev | 0.5 | perceived_margin | 600 | 66.0% | 6.8% | 1.1e-103 |
| gail_final | 0.0 | gt | 600 | 64.5% | 0.0% | 6.3e-117 |
| gail_final | 0.0 | perceived | 600 | 64.5% | 51.5% | 6.6e-24 |
| gail_final | 0.0 | perceived_margin | 600 | 64.5% | 0.3% | 2.5e-116 |
| gail_final | 0.25 | gt | 600 | 67.8% | 6.2% | 8.3e-112 |
| gail_final | 0.25 | perceived | 600 | 67.8% | 60.5% | 1.1e-13 |
| gail_final | 0.25 | perceived_margin | 600 | 67.8% | 7.2% | 7e-105 |
| gail_final | 0.5 | gt | 600 | 73.3% | 13.5% | 1.7e-108 |
| gail_final | 0.5 | perceived | 600 | 73.3% | 63.2% | 1.4e-17 |
| gail_final | 0.5 | perceived_margin | 600 | 73.3% | 15.7% | 5.4e-101 |
| go_to_goal | 0.0 | gt | 200 | 70.5% | 0.0% | 7.2e-43 |
| go_to_goal | 0.0 | perceived | 200 | 70.5% | 58.0% | 6e-08 |
| go_to_goal | 0.0 | perceived_margin | 200 | 70.5% | 0.5% | 1.4e-42 |
| go_to_goal | 0.25 | gt | 200 | 72.5% | 0.5% | 9e-44 |
| go_to_goal | 0.25 | perceived | 200 | 72.5% | 64.5% | 3.1e-05 |
| go_to_goal | 0.25 | perceived_margin | 200 | 72.5% | 2.0% | 7.2e-43 |
| go_to_goal | 0.5 | gt | 200 | 76.0% | 0.0% | 3.5e-46 |
| go_to_goal | 0.5 | perceived | 200 | 76.0% | 63.0% | 3e-08 |
| go_to_goal | 0.5 | perceived_margin | 200 | 76.0% | 1.5% | 2.8e-45 |
