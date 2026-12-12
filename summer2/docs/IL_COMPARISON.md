# Comparative study of imitation-learning algorithms for obstacle avoidance

BC vs DAgger vs GAIL vs AIRL (an inverse-RL method), all imitating the same
Velocity-Obstacle expert, evaluated on identical held-out scenes with 3 training seeds,
plus an obstacle-density distribution-shift test.

This replaces the older `NavWorld.ipynb` study (`../journey/2_il_comparison_v1_navworld/`), whose problems are listed in
[BUILD_LOG.md](BUILD_LOG.md) §B1. The full history of attempts, failures and retries is in
BUILD_LOG Part B. All numbers below come from
[`runs/il/benchmark/results.md`](../runs/il/benchmark/results.md).

## 1. Task

| Item | Setting |
|---|---|
| World | 10 × 10, single integrator `p += u·dt` (dt 0.15 s, ‖u‖ ≤ 1), circular static obstacles (r 0.35–0.70), robot radius 0.25 |
| Episode | **random start and goal** (≥ 6 apart), 8 obstacles, success within 0.35 of the goal, collision ends the episode, timeout after 300 steps |
| Observation | **lidar**: 32 rays (range 5) + goal vector + goal distance = 35-D. Sees every obstacle at any density. |
| Expert | VO expert with privileged geometry (sampling-based velocity obstacle, 2 s horizon). 95 % success on the test set. |
| Demonstrations | 200 successful expert episodes = 11,208 (state, action) pairs |
| Why this design | Random endpoints make "drive straight at the goal" fail (33.5 % success), so a learner must actually avoid obstacles. The lidar observation keeps the input meaningful when the number of obstacles changes. |

## 2. Methods

All policies are MLPs with 2 × 256 tanh hidden layers.

| Method | What it does | Interaction with the environment | Expert queries |
|---|---|---|---|
| **BC** | MSE regression on expert (s, a), 100 epochs, best validation MSE (episode-level split) | none | offline only |
| **DAgger** | Iteration 0 = BC. Then, 10 times: roll out the learner on 20 new scenes, have the expert label **every visited state**, aggregate, retrain from scratch | 200 learner episodes | online, on learner states |
| **GAIL** | PPO policy (tanh-Gaussian) trained on the discriminator logit log D − log(1−D). Discriminator D(s, a) with a zero-centred gradient penalty. | 819k env steps | offline only |
| **AIRL** (inverse RL) | Like GAIL, but the discriminator has the structure f(s,a,s') = g(s) + γh(s') − h(s), so **g(s) is a recovered, state-only reward** | 819k env steps | offline only |

**Final adversarial recipe (identical for GAIL and AIRL):**
- the actor is warm-started from BC, with no BC loss afterwards;
- 10 critic-only warm-up iterations;
- actor learning rate 3e-5, initial log-std −1.5;
- 400 PPO iterations × 2048 steps;
- dev-set selection every 20 iterations.

This recipe was chosen **on dev scenes only**, after the from-scratch versions failed
(BUILD_LOG B4–B7).

**Protocol.**
- **Dev:** 100 scenes (seeds 410000+), used for model selection.
- **Locked test:** 200 scenes (seeds 420000+), evaluated once.
- **Density sweep:** 100 scenes per density (seeds 430000+).
- **Seeds:** training seeds 0/1/2 per method; results are mean ± std over seeds.
- **Checkpoints:** both *dev-selected* and *final* are reported.
- **Statistics:** paired exact McNemar tests on identical scenes, pooled and per seed.

## 3. Results

### 3.1 Locked test set (200 scenes, 8 obstacles)

| Method | Success | Collision | Timeout |
|---|---|---|---|
| VO expert (privileged) | 95.0 % | 1.5 % | 3.5 % |
| Straight to goal (no avoidance) | 33.5 % | 66.5 % | 0 % |
| **BC** | **52.0 ± 0.7 %** | 48.0 % | 0 % |
| **DAgger** (dev-selected / final) | **55.5 ± 1.8 %** / 54.5 ± 3.9 % | 44.5 % / 45.0 % | 0 % / 0.5 % |
| **GAIL** (dev-selected / final) | **52.0 ± 3.3 %** / 31.7 ± 2.7 % | 46.0 % / 64.2 % | 2.0 % / 4.2 % |
| **AIRL** (dev-selected / final) | **45.7 ± 7.0 %** / 5.8 ± 1.6 % | 40.2 % / 80.2 % | 14.2 % / 14.0 % |

**Paired tests vs BC on the same scenes** (difference in success, per-seed exact
McNemar p-value):

| Method | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| DAgger, dev-selected | +6.5 (p 0.01) | +1.5 (0.65) | +2.5 (0.30) |
| DAgger, final | +6.5 (0.01) | −4.0 (0.17) | +5.0 (0.04) |
| GAIL, dev-selected | +4.5 (0.12) | −1.0 (0.86) | −3.5 (0.28) |
| GAIL, final | −16.5 (5e-7) | −24.5 (6e-12) | −20.0 (2e-7) |
| AIRL, dev-selected | −7.5 (0.06) | +2.0 (0.62) | −13.5 (5e-4) |
| AIRL, final | −47.5 | −47.5 | −43.5 (all p < 1e-24) |

Every dev-selected learner beats straight-to-goal by 12–22 points (pooled p < 1e-7).

### 3.2 Distribution shift: obstacle density (trained at 8)

Success %, 100 scenes per density, dev-selected checkpoints:

| Method | 3 | 5 | **8** | 10 | 12 | 15 |
|---|---|---|---|---|---|---|
| VO expert | 100 | 100 | 99 | 99 | 87 | 78 |
| Straight to goal | 70 | 47 | 29 | 19 | 10 | 5 |
| BC | 84 | 66 | 48 | 36 | 26 | 15 |
| DAgger | 85 | 68 | 52 | 41 | 29 | 17 |
| GAIL | 84 | 67 | 52 | 41 | 30 | 20 |
| AIRL | 66 | 58 | 48 | 39 | 29 | 19 |

Figures in `runs/il/benchmark/`:
- `test_success.png`, `density_sweep.png`: the tables above as charts.
- `training_curves.png`: DAgger per iteration; GAIL/AIRL dev success and discriminator
  accuracy.
- `airl_reward_map.png`: the recovered reward g(s) over positions in one test scene.

## 4. What the results say

1. **All learners genuinely avoid obstacles.** On the 8-obstacle test set they beat the
   no-avoidance baseline by 12–22 points. In the density sweep BC and DAgger stay 10–23
   points above it at every density; the exception is AIRL at 3 obstacles (66 % vs 70 %).
   The old NavWorld study could not show this.
2. **The large gap is perception, not the algorithm.** The expert's success is 95 %, while
   every learner is at 46–56 %. All methods share the same observation and the same
   demonstrations, and none closes more than a few points of that gap.
3. **DAgger helps a little, and not reliably.** It improves on BC by +3.5 points pooled,
   but is significant in only 1 of 3 seeds (dev-selected). Its learning curve is flat
   within dev-set noise. A likely reason: 20 learner episodes per iteration add about
   800 relabelled states per iteration to 11k expert states, and BC's errors here look more
   like capacity or partial observability than compounding drift.
4. **Adversarial imitation does not improve on BC, and degrades it if trained longer.**
   - From scratch, GAIL and AIRL barely learn: 4–8 % best dev success after 600k steps; GAIL reaches 17 %
     only after 3M steps.
   - Warm-started from BC, both *erode* the BC policy during training (final iterate: GAIL
     31.7 %, AIRL 5.8 %).
   - Dev-set selection returns an early checkpoint (iteration 20–40), which is close to
     the BC warm start.
   - This reproduces the summer project's visual-GAIL finding with a different
     observation, task and implementation.
5. **AIRL recovers a sensible reward even though its policy fails.** `airl_reward_map.png`
   shows g(s) highest around the goal and lowest far from it. The failure is in turning that
   reward into a policy with PPO under a moving reward, not in learning the reward itself.
6. **Distribution shift hurts every learner about equally.** From 3 to 15 obstacles, BC falls
   from 84 % to 15 % and DAgger from 85 % to 17 %, while the expert falls only from 100 % to 78 %. DAgger's
   on-policy data does not buy extra robustness to *density* shift, which is a different
   kind of shift from the state-distribution drift DAgger targets.

7. **BC's gap is not mainly its loss function.** Replacing BC's MSE head with a classifier
   over the expert's 289 candidates, which cannot average "pass left" and "pass right", gives
   48.7 % (soft labels) vs 52.0 % for MSE, not significant in any seed. Hard labels give
   40.2 %. DAgger with the classifier head matches MSE DAgger (55.7 % vs 55.5 %). Source:
   `runs/action_head/lidar/results.md`.

## 5. Limitations (state these up front)

- **A 2-D point-mass simulator** with an ideal lidar. This is not a real robot.
- **Only static obstacles** in this study (moving obstacles are covered in the CBF study).
- **One expert** and one dataset size (200 demos). There is no data-scaling sweep yet.
- **The final GAIL/AIRL are BC-warm-started**, because the from-scratch versions failed
  within the compute budget (BUILD_LOG B4–B7). A larger budget or other stabilisers (for
  example spectral normalisation or a replay-buffer discriminator) were not tried.
- **Pooled McNemar overstates significance** (the same 200 scenes repeat across 3 seeds), so
  the per-seed tests are the conservative reading.
- **No compounding-error analysis** (action error vs time along trajectories) yet.

## 6. Reproduce

```bash
python -m scripts.il_collect --episodes 200        # data/il/ (demos + scene lists)
bash scripts/il_run_all.sh runs/il                 # 4 methods x 3 seeds (~15 min on 10 cores)
python -m scripts.il_benchmark --workers 9         # locked test + density sweep + stats + figures
python -m scripts.il_benchmark --from-csv          # recompute stats/figures without re-running
```

All abandoned attempts can be re-run from the `--override` flags stored in each
`runs/il_attempts/*/config.json`.
