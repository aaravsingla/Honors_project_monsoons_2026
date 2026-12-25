Locked test set (200 scenes, seeds 60000+), static obstacles. Mean ± sd over 3 training seeds; Wilson 95 % CI on the pooled 600 episodes.

| Policy | Filter | Success % | Pooled 95 % CI | Collision % | Timeout % |
|---|---|---|---|---|---|
| BC, 250 demos | none | 57.3 ± 1.7 | [53.3, 61.2] | 42.0 | 0.7 |
| BC, 250 demos | gt | 94.7 ± 1.9 | [92.6, 96.2] | 0.0 | 5.3 |
| BC, 250 demos | perceived_margin | 89.3 ± 2.8 | [86.6, 91.6] | 0.2 | 10.5 |
| PPO-GAIL, dev-selected | none | 56.5 ± 2.9 | [52.5, 60.4] | 42.5 | 1.0 |
| PPO-GAIL, dev-selected | gt | 94.5 ± 1.8 | [92.4, 96.1] | 0.0 | 5.5 |
| PPO-GAIL, dev-selected | perceived_margin | 89.0 ± 3.6 | [86.2, 91.3] | 0.3 | 10.7 |
| BC, 1000 demos | none | 68.3 ± 1.3 | [64.5, 71.9] | 31.3 | 0.3 |
| BC, 1000 demos | gt | 97.8 ± 0.5 | [96.3, 98.7] | 0.0 | 2.2 |
| BC, 1000 demos | perceived_margin | 94.8 ± 0.2 | [92.8, 96.3] | 0.5 | 4.7 |
| BC, 250 demos, margin 0.3 | none | 63.2 ± 1.0 | [59.2, 66.9] | 36.3 | 0.5 |
| BC, 250 demos, margin 0.3 | gt | 97.0 ± 1.5 | [95.3, 98.1] | 0.0 | 3.0 |
| BC, 250 demos, margin 0.3 | perceived_margin | 94.2 ± 1.9 | [92.0, 95.8] | 0.3 | 5.5 |
| DAgger (BC-1000 + 750 rollouts) | none | 70.7 ± 0.9 | [66.9, 74.2] | 29.2 | 0.2 |
| DAgger (BC-1000 + 750 rollouts) | gt | 99.2 ± 0.2 | [98.1, 99.6] | 0.0 | 0.8 |
| DAgger (BC-1000 + 750 rollouts) | perceived_margin | 96.5 ± 0.4 | [94.7, 97.7] | 0.5 | 3.0 |

Paired exact McNemar vs BC-250, no filter, same scenes and training seed:

| Policy | Seed | Δ success (pp) | p |
|---|---|---|---|
| BC, 1000 demos | 42 | +11.0 | 0.0009 |
| BC, 1000 demos | 43 | +14.5 | 0.0000 |
| BC, 1000 demos | 44 | +7.5 | 0.0135 |
| BC, 250 demos, margin 0.3 | 42 | +5.0 | 0.1742 |
| BC, 250 demos, margin 0.3 | 43 | +7.0 | 0.0704 |
| BC, 250 demos, margin 0.3 | 44 | +5.5 | 0.1081 |
| DAgger (BC-1000 + 750 rollouts) | 42 | +12.0 | 0.0000 |
| DAgger (BC-1000 + 750 rollouts) | 43 | +17.0 | 0.0000 |
| DAgger (BC-1000 + 750 rollouts) | 44 | +11.0 | 0.0005 |
