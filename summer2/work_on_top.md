# Work done on top of the summer project

This file covers technical work only: code, simulations, tests, system fixes and what we learned. It leaves out doc, resume and interview-prep changes.

Starting point: a 2-D navigation environment, a VO expert, visual BC and BC-regularised PPO-GAIL. Visual BC collided in 42% of episodes, and the GAIL discriminator had collapsed.

---

## 1. Additions to the system

### 1.1 CBF safety filter (`src/cbf_filter.py`)
- **Barrier:** discrete-time CBF, h(k+1) ≥ (1−γ)h(k), with γ = 0.5.
  - h = ‖p−c‖ − (r + R + margin + 1 mm buffer).
  - The constraint is linear, n·(u−v)dt ≥ −γh. It is exact because the outside of a disk is convex in the right sense.
- **Recovery:** if h < 0, the filter requires h(k+1) ≥ 0.
- **QP:** min ‖u − u_nom‖².
  - Constraints: one per obstacle, the walls, and a speed limit written as an inscribed 32-gon.
- **Solver:** exact 2-D active-set enumeration. OSQP is used only as a test oracle.
- **Infeasible cases:** the minimal common slack is found by bisection.
- **Properties:**
  1. One-step safety.
  2. Always feasible with static obstacles.
  3. Robust to perception error when the margin is ε_p + ε_v·dt.

### 1.2 Perception (`src/perception.py`, `scripts/train_perception.py`)
- **Detector:** CenterNet-style, 0.17M params.
  - Outputs on a 42×42 grid: heatmap, offset and radius.
  - Trained with focal loss.
- **Tracker:** velocity from a least-squares fit over 6 frames.
- **Error bound ε:** the 99th percentile on validation, with coverage checked on test. It becomes the filter margin.
- **Training data:** the robot is placed near obstacles 50% of the time, and obstacle order is shuffled 30% of the time.

### 1.3 Environment (`src/env.py`)
- **Moving obstacles:** reflect off walls, then clamp. `effective_obstacle_velocities()` gives the exact per-step motion.
- **Random start/goal:** endpoints in [1, 9]², at least 6 apart.
- **No-render mode:** `render=False` for fast lidar experiments.
- Static behaviour is bit-identical to before.

### 1.4 Expert (`src/expert.py`)
- Handles moving obstacles.
- Vectorised safe-mask and scoring, about 10× faster (≈1.8 ms/step).
- Output is identical to before: 0 action disagreements in 8,251 steps, and 0/200 differences on both manifests.

### 1.5 IL comparison stack (`src/lidar.py`, `src/il.py`, `scripts/il_*.py`)
- **Observation:** 32 lidar rays + goal = 35-D.
- **Methods:** BC, DAgger (expert relabelling), PPO-GAIL and AIRL (g(s) + γh(s') − h(s)).
- **GAIL/AIRL options:**
  - DAC absorbing state
  - reward type
  - BC warm start
  - critic warm-up
- **Evaluation:** Wilson CIs, exact McNemar tests both pooled and per seed, `--from-csv` re-analysis, and the runner script `il_run_all.sh`.

---

## 2. Tests
- The test count went from 9 to 43, and all pass.
- **`test_cbf_filter`:** constraint satisfaction, QP optimality against OSQP, feasibility, slack and closed-loop safety.
- **`test_env_dynamic`:**
  - Static behaviour is unchanged.
  - Obstacle motion and wall bounce are correct.
  - Regression test for the wall-bounce collision bug.
- **`test_perception`:** target generation, decode round-trip and tracker velocity.
- **`test_il`:** shapes of the models, lidar, McNemar and Wilson.

---

## 3. Simulations run

### 3.1 CBF benchmark (24,000 episodes)
| Setting | Collision rate |
|---|---|
| Visual BC, no filter | 42% |
| BC + CBF, true geometry | 0% |
| BC + CBF, from pixels, no margin | 35% |
| BC + CBF, from pixels + ε margin | 0.2% |
| Moving obstacles (speed 0.5), BC → BC + CBF | 65.5% → 7.2% |

- **Baseline check:** plain go-to-goal + CBF reaches the goal in 96.5% (static) and 93% (moving) of episodes.
- **Timing:** about 11 ms for detector + filter per step (`time_cbf_loop.py`).
- **Example figures:** `plot_cbf_examples.py`.

### 3.2 Detector
- Precision 100%, recall 99.5%.
- ε = 0.153, with 98.9% test coverage.

### 3.3 IL comparison
Setup: 4 methods × 3 seeds, a locked test set, disjoint seed bands, and a density sweep.

| Method | Test success |
|---|---|
| Expert | 95% |
| Straight-to-goal | 33.5% |
| BC | 52.0 ± 0.7% |
| DAgger | 55.5 ± 1.8% |
| PPO-GAIL (best checkpoint) | 52.0 ± 3.3% (final checkpoint 31.7%) |
| AIRL (best checkpoint) | 45.7 ± 7.0% (final checkpoint 5.8%) |

- DAgger beats BC on the pooled test, but per seed the difference is significant in only 1 of 3 seeds.
- Every GAIL/AIRL attempt is kept:
  - termination bias
  - loitering under a positive reward
  - absorbing-state noise
  - warm-start erosion
  - 3M-step runs that reached only about 17%
- Final recipe: warm start, lr 3e-5, log_std −1.5, 400 iterations, evaluation every 20.

---

## 4. Fixes to the system
| Problem | Cause | Fix |
|---|---|---|
| Active constraint violated | float32 cast of the action | Keep the action in float64 |
| Rare closed-loop collision | Geometric decay plus float rounding | 1 mm numerical buffer |
| Collisions with moving obstacles without any relaxation | Wall-bounce clamping changes the true velocity | `effective_obstacle_velocities()` + regression test |
| Corrupted offset labels | Flip augmentation | Removed flip |
| Crash on the Mac GPU (MPS) | float64 targets | Cast targets to float32 |
| Spurious BLAS warnings | Accelerate matmul | Explicit `row_dot` |
| pip install stalled (OSQP) | Environment | Wrote the exact 2-D solver |
| Numeric overflow in the solver | Near-parallel constraints | Drop vertices with \|v\| > 1e6 |
| Benchmark re-analysis read numbers as strings | CSV load | Cast values on load |
| Shell args not split correctly | zsh doesn't split unquoted variables | Function using `"$@"` |
| Stray debug line, duplicate `plot` stub | Script leftovers | Removed |
| Significance of DAgger over BC overstated | Pooled McNemar only | Added per-seed tests |

---

## 5. What we learned

### Why visual BC collides (42%)
- **Covariate shift:** small errors take the robot into states the expert never visited. There is no recovery data there, so errors compound.
- **No safety signal:** BC copies actions and has no notion of distance to an obstacle.

### Why the CBF works, and its limits
- The CBF is a minimal correction layer: it changes the action only when the safety constraint is active.
- **From pixels:** with no margin, collisions are still 35%. The margin from ε is what makes the guarantee hold (0.2%).
- **Moving obstacles:** 7.2% collisions remain. Causes:
  - one-step lookahead
  - velocity estimation error
  - cases where no feasible action exists (the slack is used)
- **Honest caveat:** go-to-goal + CBF is about as good as BC + CBF. The filter, not the learned policy, provides most of the safety.

### Why GAIL/AIRL underperform
- **Termination bias:** with a positive reward the agent survives by loitering; with a negative reward it ends episodes early.
- **Discriminator wins quickly:** the reward becomes uninformative, and noisy PPO gradients erode the BC warm start.
- **Absorbing-state handling** helped stability but did not close the gap.
- **The best checkpoint is far above the final one.** Adversarial training is unstable, so results depend on checkpoint selection.

### Why DAgger helps only a little
- **Lidar observations already work well for BC:** the remaining errors come from policy capacity and ambiguous states, not distribution shift alone.

### Statistics lesson
- Pooling paired tests across seeds hides seed variance. Report per-seed results as well.
