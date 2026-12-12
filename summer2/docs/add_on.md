# Report add-ons (2026-12-12)

Extra results for the report, beyond `docs/record_work.md`. Everything is produced by
`scripts/addon_eval.py`; outputs are in `runs/addon/`.

## What was already done vs what is new

| Item | Already existed | Added here |
|---|---|---|
| 6. Combined scaling plot | separate tables only (`record_work.md` tests 3, 3-visual, 6) | **new figure** `runs/addon/scaling_combined.png` (includes DAgger rounds) |
| 1. Visual density sweep (3/5/8/10 obstacles) | expert, BC-250, PPO-GAIL (`runs/benchmark_multiseed`) | BC-1000, BC-250 with expert margin 0.3, DAgger |
| 4. CBF safety filter | BC-250, PPO-GAIL, go-to-goal (`runs/cbf_benchmark`) | BC-1000, BC margin 0.3, DAgger (static obstacles: none / gt / perceived_margin) |
| 10. Locked test set, CIs, McNemar | expert, BC-250, PPO-GAIL | BC-1000, BC margin 0.3, DAgger, each evaluated **once** |
| 11. Failure gallery | only a CBF trajectory figure | **new figures** `runs/addon/failure_gallery_bc1000.png`, `failure_gallery_dagger.png` |

Policies (3 training seeds each, 42/43/44):
- `bc250`: `runs/bc_s{seed}` (the original visual BC, 250 demos)
- `bc1000`: `runs/visual_scaling/n1000_s{seed}` (BC on 1000 demos, same recipe)
- `bc_m0p30`: `runs/margin/m0p30_s{seed}` (250 demos from a VO expert with safety margin 0.3)
- `dagger`: `runs/visual_dagger/s{seed}_r3`. Fast visual DAgger: starts from BC-1000, then 3 rounds
  of 250 learner rollouts labelled by the default expert, fine-tuned for 10 epochs each round
  (`scripts/visual_dagger.py`). The final round was fixed in advance, not picked on dev.
  - Dev results by round: 64.5 (start) → 68.2 / 66.2 / 66.7 %.
  - Fine-tune-only control (BC-1000 fine-tuned 10 more epochs on the demos alone): about 66.5 %.
  - So on dev, most of DAgger's gain over BC-1000 matches what extra fine-tuning alone gives.
  - Expert-labelled data used: 1000 demos + 750 rollouts = 1750 episodes, about 138k frames
    (DAgger rollouts add about 18k labelled frames per round).

Check: the BC-250 locked-test row below is read from the existing CBF benchmark, and it matches
the multi-seed benchmark (57.3 %), so the old and new rows come from the same scenes and code.

## 6. Success vs amount of expert data (`scaling_combined.png`)

Dev scenes; lidar BC (8 obstacles, 25–800 demos) and visual BC (5 obstacles, 50–1000 demos) on
a log x-axis, plus the margin-0.3 point. Both curves level off at about 63–65 % at the largest
data size, while the experts are at 99–100 %. The margin-0.3 point lies about 4 points above
the visual curve at 250 demos. The DAgger points (1250/1500/1750 episodes) stay within about
2–4 points of BC-1000; extra on-policy data does not break through the plateau.

## 1. Robustness to obstacle density (`sweep.md`, `density_sweep_visual.png`)

100 fresh scenes per density (seeds 7000–7099, same as the existing sweep), mean ± sd over 3 seeds.

| Method | 3 obs | 5 obs | 8 obs | 10 obs |
|---|---|---|---|---|
| VO expert (existing) | 100% ± 0 | 99% ± 0 | 93% ± 0 | 91% ± 0 |
| BC, 250 demos (existing) | 80% ± 2 | 64% ± 3 | 30% ± 1 | 14% ± 1 |
| PPO-GAIL dev-selected (existing) | 77% ± 0 | 61% ± 4 | 32% ± 4 | 17% ± 0 |
| BC, 1000 demos | 87% ± 0 | 73% ± 1 | 40% ± 3 | 25% ± 1 |
| BC, 250 demos, margin 0.3 | 82% ± 2 | 67% ± 2 | 39% ± 1 | 21% ± 1 |
| DAgger (BC-1000 + 750 rollouts) | 86% ± 1 | 73% ± 2 | 43% ± 3 | 27% ± 4 |

- Both new policies beat BC-250 and GAIL at **every** density. BC-1000 gains +7 to +11 points
  and margin 0.3 gains +2 to +9 points.
- DAgger matches BC-1000 at low density and is slightly ahead at 8–10 obstacles
  (43 vs 40 %, 27 vs 25 %). That is within about 1 sd, so it is not a clear gain.
- All of them still fall sharply with density (BC-1000: 87 → 25 %), while the expert stays above 90 %.
  More data or a safer teacher moves the curve up, but its shape stays the same.

## 4 + 10. Locked test set, with and without the CBF filter (`test.md`)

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

Reading:
- **DAgger is the best policy without a filter: 70.7 %** (+11 to +17 points over BC-250, p ≤ 0.0005
  in every seed). Against its own starting point BC-1000 (68.3 %) it is only +1.0 / +2.5 / +3.5
  points, which is **not significant** (McNemar p 0.86 / 0.36 / 0.17). Together with the
  fine-tune-only control on dev, the fair conclusion is: on this task DAgger adds little
  beyond more expert data plus extra training.
- **BC-1000: 68.3 %** (+11 points over BC-250, significant
  in all 3 seeds, p ≤ 0.014). Collisions fall from 42 % to 31 %.
- **Margin 0.3 is +5 to +7 points but not significant per seed** (p 0.07–0.17). The direction
  is consistent across seeds, and the gain is similar to the dev result (+4.5).
- **With the CBF filter, every policy is near collision-free.** The best combination is
  DAgger + CBF from pixels with the perception margin: **96.5 % success, 0.5 % collisions**
  (BC-1000 + same filter: 94.8 %). With true geometry DAgger + CBF reaches **99.2 %**, close to
  the expert's 100 %.
- Better base policies need the filter less: timeouts under the perceived-margin filter
  drop from 10.5 % (BC-250) to 4.7 % (BC-1000) and 3.0 % (DAgger). So the learned policy and the filter
  complement each other.
- Each new policy was evaluated on the locked test set exactly once; no choices were made on it.

## 11. Failure gallery (`failure_gallery_bc1000.png`)

The first 3 dev scenes (seed-42 policies) where BC-250 collides and BC-1000 succeeds: scenes
40010, 40021, 40023. Columns: BC-250 (crash point circled), VO expert, BC-1000. In all three,
BC-250 drives into an obstacle that the expert steers around. BC-1000 follows nearly the
expert's line. Dev scenes only (not the test set). Regenerate with DAgger as the
third column using `--better dagger`.

`failure_gallery_dagger.png`: the same layout with DAgger as the third column (scenes 40005,
40009, 40015, the first 3 where BC-250 collides and DAgger succeeds).

## Reproduce

```bash
python -m scripts.addon_eval scaling
python -m scripts.addon_eval gallery --better bc1000
python -m scripts.addon_eval sweep            # bc1000 + bc_m0p30, ~5 workers
python -m scripts.addon_eval test             # locked test, once per policy
python -m scripts.addon_eval sweep --policies dagger
python -m scripts.addon_eval test --policies dagger
python -m scripts.addon_eval gallery --better dagger
```
