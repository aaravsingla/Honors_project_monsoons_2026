# Build log — decisions, failures, retries and fixes

This is the honest engineering history of the work in `summer2/`: what was tried, what
broke, how it was diagnosed, and what changed as a result. It is written for interview
preparation. Each entry is a short story with **symptom → diagnosis → fix → lesson**,
and the file or test that proves it.

- Part A covers the CBF safety layer (Part 9 of the project).
- Part B covers the imitation-learning comparison (Entry 2).
- Part C lists the stories most worth telling, ranked.

---

## Part A — CBF safety layer (built 2026-10-09/10)

### Starting point (why this was built at all)

An audit of the older Independent Study work found three problems:

- The CBF filter only ever wrapped a scripted go-to-goal controller, never a learned policy.
- "Vision to safety constraints" was a hand-tuned YOLO + MiDaS pipeline with no ground
  truth.
- The "100 % safety" figure in `Independent_Study.pdf` was synthetic (a sine curve plus
  noise).

The goal of Part 9 was to build the system that the description claims, in the
reproducible `summer2/` codebase, and measure it properly.

### A1. Solver choice: an exact 2-D QP instead of a generic solver

- **Symptom.** Installing `osqp`/`scipy` into the project venv hung for more than 5 minutes
  (slow network).
- **Decision.** The decision variable is a 2-D velocity. The minimiser of a strictly convex
  QP in 2-D is always one of three things: the unconstrained point, a projection onto one
  constraint line, or the intersection of two lines. So I wrote an exact active-set
  enumeration solver (`solve_2d_qp`, vectorised; a full filter call averages 0.4 ms,
  `runs/cbf_benchmark/timing.json`).
- **Bonus.** It is exact (no solver tolerance), so the CBF inequality holds to machine
  precision, which the proof needs. OSQP installed later and is now used *only* in a test
  that cross-checks the exact solver (`test_qp_matches_brute_force_and_osqp`).
- **Lesson.** Exploit problem structure. A general solver's tolerance (~1e-4) can itself
  violate a "provable" constraint.

### A2. The continuous-time CBF is the wrong condition for an Euler-stepped system

- **Issue (caught at design time).** The textbook CBF condition ḣ ≥ −αh only guarantees
  safety as dt → 0. The environment takes 0.15 s Euler steps.
- **Fix.** Enforce the *discrete-time* condition h(k+1) ≥ (1−γ)h(k). The barrier is a
  distance (convex), so its tangent plane is a true lower bound, and the linear constraint
  is *sufficient*, not an approximation. Proof in `CBF_SAFETY_FILTER.md` §3.
- **Lesson.** Match the safety condition to the actual discretisation.

### A3. Speed limit as a disc would make the QP non-linear, and env clipping would undo the filter

- **Issue.** ‖u‖ ≤ 1 is a disc, which turns the QP into a QCQP. Worse, the environment
  clips actions by magnitude. If the filter returned a vector even slightly outside the
  disc, the env would rescale it and silently break the CBF guarantee.
- **Fix.** Use the regular 32-gon *inscribed* in the disc. It is linear, conservative
  (≤ 0.5 % speed loss), and the env's clipping can never change the filtered action
  (`test_env_clipping_never_changes_filtered_action`).

### A4. Wall clipping is a projection, and projections can *reduce* obstacle clearance

- **Issue (caught at design time).** The environment clamps the robot inside the arena.
  Clamping is a projection onto a box, and projecting a point can move it *closer* to an
  obstacle inside that box. A safe action could become unsafe after the env clamps it.
- **Fix.** Add the walls as hard constraints in the QP (`p + u·dt` stays in the arena), so
  clamping never activates.

### A5. A float32 cast destroyed an exactly-active constraint

- **Symptom.** `test_head_on_command_is_slowed_to_satisfy_dt_cbf` failed:
  h(k+1) = 0.074999997 against a required 0.075.
- **Diagnosis.** The filter returned its action as float32. When a constraint is active,
  the optimum sits *exactly* on the boundary, so float32 rounding pushes it 3e-9 over.
- **Fix.** Keep the filter in float64.
- **Lesson.** "Exactly on the boundary" is the normal case for an active constraint, so
  precision matters there.

### A6. Geometric decay plus float32 state gives a collision the theory says cannot happen

- **Symptom.** The closed-loop test (go-to-goal controller + filter, 40 scenes with 8
  obstacles) recorded a collision, which the proposition says is impossible.
- **Diagnosis.** When a policy keeps pushing into an obstacle, the DT-CBF lets h shrink by
  half every step: h_k = 0.5^k·h_0. After about 25 steps h is below the float32
  resolution of the environment's position state (~1e-6), so rounding alone registers a
  contact.
- **Fix.** Add a fixed 1 mm buffer to every obstacle radius (`numerical_buffer = 1e-3`).
  It is physically negligible but far above float32 resolution. Documented as a deliberate
  design parameter.
- **Lesson.** A proof in real numbers still has to survive floating point. The closed-loop
  test is what caught this; the unit tests did not.

### A7. Spurious floating-point warnings from Apple's BLAS

- **Symptom.** Hundreds of `RuntimeWarning: divide by zero / overflow encountered in
  matmul` from the solver.
- **Diagnosis.** A *plain random* 500×2 @ 2×40 matmul produced the same warning on this
  machine. It is a known NumPy 2.0 + Apple Accelerate issue, not a bug in my code.
  Separately, nearly parallel constraint lines *did* produce huge intersection points.
- **Fix.** Compute 2-D dot products explicitly (`row_dot`), and drop intersection points
  with |x| > 1e6. Those lie far outside the speed-bounded feasible set anyway.
- **Lesson.** Reproduce a warning in isolation before deciding whose bug it is.

### A8. A data-augmentation bug caught before training

- **Issue.** I first wrote horizontal-flip augmentation for the obstacle detector. With a
  stride-2 output grid, a flip maps pixel u to 83 − u, which shifts the cell alignment by
  half a cell. The "flipped" offset labels would then be wrong for a large fraction of
  obstacles.
- **Fix.** Removed the augmentation. 20k generated images were plenty.
- **Check.** A new test, `test_perfect_network_output_decodes_to_ground_truth`, encodes the
  labels and decodes them back, and must recover the ground truth to 1e-4.

### A9. MPS does not support float64

- **Symptom.** The first detector training run crashed: "Cannot convert a MPS Tensor to
  float64".
- **Diagnosis.** `np.maximum(float32, float64 Gaussian)` silently upcast the heatmap
  target to float64.
- **Fix.** Cast the targets to float32.

### A10. Moving obstacles: collisions that the proof said were impossible

- **Symptom.** In ground-truth mode with moving obstacles, 17 episodes collided even though
  every QP in them was feasible. Proposition 1 says that cannot happen.
- **Diagnosis.** I inspected 8 of the 17 cases. All 8 collided on a step where an
  obstacle hit a wall. The env reflects the obstacle's velocity *and clamps its position*,
  so its real displacement on that step was shorter than v·dt. It ended up closer to the
  robot than the filter's constant-velocity prediction.
- **Fix.** Add `NavEnv.effective_obstacle_velocities()`, the exact next-step displacement
  including the clamp, and use it in the ground-truth filter. Re-running the same 17
  episodes left **0** collisions without relaxation. In the full benchmark,
  "collisions w/o relaxation" is 0 in every ground-truth row.
- **Regression tests.** `test_effective_velocity_predicts_next_obstacle_position_exactly_incl_walls`
  and `test_ground_truth_filter_has_no_collision_without_relaxation_on_moving_obstacles`.
- **Lesson.** When a guarantee fails, the cheapest place to look is the gap between the
  model in the proof and the simulator's real update rule.

### A11. A result that changed the story: perception without a margin barely helps

- **Observation.** The detector is very accurate (mean error about half a pixel). Even so,
  a CBF fed its estimates *without* a margin only reduced BC collisions from 42 % to 35 %.
- **Explanation.** The DT-CBF lets the robot approach the *estimated* boundary arbitrarily
  closely, so any underestimate of the obstacle becomes a contact.
- **Change.** Inflate by the measured 99th-percentile error ε. Collisions fell to 0.2 %.
  This is why the margin is chosen on validation data and its coverage on test data is
  reported (98.9 %).

### A12. A result I had to report against my own pitch: the filter does most of the work

- **Observation.** A controller that just drives straight at the goal, with the same
  filter, reached 96.5 % success, slightly above filtered BC (94.7 %).
- **Decision.** Report it prominently (`RESULTS.md` §5, `CBF_SAFETY_FILTER.md` §7.5). The
  honest claim is that the CBF makes *any* nominal controller safe on this task, not that
  IL plus CBF beats a simple controller plus CBF.

### A13. Numbers I got wrong in my own docs, caught by re-checking against the files

Before finishing, every number in the docs was re-read from the generated files. This
caught:

- "0 collisions in 2,400 episodes": it is 2,000, because go-to-goal has one seed, not three.
- "p < 1e-70 for all policies": the weakest is about 1e-42.
- "GAIL takes about 1 h per seed": the queue log shows 10–12 min.
- A stray debugging line left in `time_cbf_loop.py`.

All are fixed.

- **Lesson.** Generate numbers from files and re-verify the prose. Memory is not a source.

---

## Part B — Imitation-learning comparison, minimum version (Entry 2, built 2026-10-10)

Code: `src/lidar.py`, `src/il.py`, `scripts/il_collect.py`, `scripts/il_train.py`,
`scripts/il_run_all.sh`, `scripts/il_benchmark.py`, `configs/il.yaml`, `tests/test_il.py`.
Final runs: `runs/il/`. **Every abandoned attempt is kept** in `runs/il_attempts/`
(checkpoints, `metrics.csv`, `config.json`, logs in `runs/il_attempts/_logs/`).

### B1. Why the old comparison (NavWorld) had to be redone

An audit of `NavWorld.ipynb` found five problems:

1. **No learner beat a policy that ignores obstacles.** Straight-to-goal scores 22 % at
   5 obstacles, the same as BC / DAgger / GAIL / IRL. The fixed start (1,1) and goal (9,9)
   meant the diagonal was often clear.
2. **The density "OOD" test truncated the input** to 5 obstacles (14-D absolute state), so
   at 8, 10 and 15 obstacles the policy could not see most of them.
3. **GAIL had no RL step.** The policy was trained by backpropagating through D.
   **"IRL" was a reward net trained against uniform noise**, followed by reward-weighted BC.
4. **One seed, and a different set of test seeds per method.**
5. **Reported numbers were stale.** They came from before the expert bug fix, and DAgger's
   number was its best iteration, not its final one.

### B2. Task design: make obstacle avoidance necessary, and make density shift testable

- **Random start and goal** (uniform in [1, 9]², at least 6 apart), so a straight line is
  not a solution.
- **Lidar observation** (`src/lidar.py`): 32 rays + goal vector + goal distance, 35-D. It
  sees *every* obstacle at any density, which fixes B1.2.
- **Choosing the training density from measurements** (100 scenes each, seeds 900000+;
  a design-time measurement whose output was not saved to `runs/`. On the locked test set
  the expert scores 95 % and straight-to-goal 33.5 %):

  | Obstacles | VO expert success | Straight-to-goal success |
  |---|---|---|
  | 5 | 98 % | 48 % |
  | 8 | 97 % | 32 % |
  | 10 | 92 % | 24 % |
  | 12 | 87 % | 16 % |
  | 15 | 81 % | 10 % |

  8 obstacles keeps the expert near perfect while leaving a 65-point gap that a learner can
  only close by avoiding obstacles.
- **Expert data:** 200 successful demos (11,208 pairs) from 206 attempts. The 3 collisions
  and 3 timeouts were dropped.
- **Disjoint seed bands:**

  | Use | Seeds |
  |---|---|
  | Training demos | 400000+ |
  | Dev (100 scenes) | 410000+ |
  | **Locked test** (200 scenes) | 420000+ |
  | Density sweep | 430000+ |
  | DAgger rollouts | 450000+ |
  | RL rollouts | 500000+ |

### B3. The expert was too slow: a 10× speed-up that changes nothing

- **Symptom.** The VO expert took about 20 ms per step. A Python loop over 289 candidate
  velocities × obstacles made collecting data and labelling DAgger states slow.
- **Fix.**
  - Vectorise the safety check: the same float32 operations, broadcast over candidates.
  - Vectorise the scoring.
- **Proof that nothing changed:**
  - safety masks: 0 disagreements on 300 random states (also a unit test);
  - chosen actions: 0 disagreements over 8,251 states;
  - locked test manifest: 0 / 200 episodes differ in outcome or step count;
  - dev manifest: 0 / 200 differ.
- **Result.** 1.8 ms per step.
- **Lesson.** When you optimise a data generator, prove bit-for-bit equivalence on the
  data that has already been reported.

### B4. Attempt 1 — standard recipes from scratch (all 4 methods × 3 seeds)

- **Settings.**
  - BC: MLP 2×256, MSE, 100 epochs, episode-level validation split.
  - DAgger: 10 iterations × 20 learner rollouts, expert relabelling, retrain from scratch.
  - GAIL and AIRL: PPO (lr 3e-4, 16 envs × 128 steps, 300 iterations ≈ 600k steps).
    Discriminator with a zero-centred gradient penalty (10). Reward = discriminator logit.
    No BC anywhere.
- **Dev success (seeds 0 / 1 / 2):**

  | Method | Dev success |
  |---|---|
  | BC | 61 / 60 / 59 % |
  | DAgger (best) | 67 / 67 / 66 % |
  | GAIL (best) | 5 / 8 / 5 % |
  | AIRL (best) | 5 / 4 / 8 % |

- **Symptom.** Most GAIL and AIRL rollouts ended in **collisions (57–86 % on average per
  run; `runs/il_attempts/a1_*/metrics.csv`)**.
- **Diagnosis: termination bias** (Kostrikov et al. 2019). The logit reward is negative
  while the policy still looks unlike the expert. With negative per-step reward, *ending
  the episode early* maximises return, and crashing ends it early. AIRL seed 1 also showed
  the discriminator **overpowering** the policy (loss 0.007, accuracy 1.00/1.00), which
  makes the reward uninformative.
- **Kept as:** `runs/il_attempts/a1_{gail,airl}_s{0,1,2}`. BC and DAgger from this attempt
  are the final BC and DAgger runs, since nothing about them changed later.

### B5. Attempt 2 — two textbook fixes for termination bias (seed 0, 150 iterations)

| Probe | Change | What happened | Dev |
|---|---|---|---|
| `a2_gail_positive_s0` | reward −log(1−D) ≥ 0 | collisions fell to near 0 (12.5 % at the end), but **timeouts rose to 87.5 % (peak 100 %)**: always-positive reward pays the agent to stay alive, so it loiters and never enters the goal. This is the *opposite* bias. | 0–2 % |
| `a2_gail_absorbing_s0` | DAC absorbing state (episodes continue in an absorbing state whose reward D learns) | V_abs = r_abs/(1−γ) **multiplies discriminator noise by 100**: it swung +106 → −79 → +375 between evaluations, so there was no stable signal | ≤ 3 % |
| `a2_airl_absorbing_s0` | AIRL + absorbing state | the discriminator wins outright (accuracy ≥ 0.99 from iteration 60) | ≤ 3 % |

- **Lesson.** Each fix trades one bias for another or adds variance. With so little signal
  from scratch, the sign of the reward decides the behaviour.

### B6. Attempt 3 — warm-start the actor from BC, then train with GAIL/AIRL (seed 0, 150 iterations)

- **Settings.**
  - The actor mean is initialised from a BC policy. There is **no BC loss** afterwards,
    unlike the summer project's `bc_coef = 2`.
  - Initial log-std −1.5, so exploration does not wipe out the BC behaviour.
  - 10 critic-only warm-up iterations, so V is fitted before the policy moves.
- **Result.** Dev success was 59 % during warm-up (the policy is literally BC), then fell
  quickly once PPO started:

  | Probe | Dev at iterations 30 → 150 |
  |---|---|
  | GAIL | 15 → 35 → 23 % |
  | GAIL + absorbing | 8 → 1 % |
  | AIRL | 27 → 7 % |
  | AIRL + absorbing | 5 → 6 % |

- **Dev-set selection therefore always picks iteration 10, which is BC itself.** This
  independently reproduces the summer finding with a different observation (lidar, not
  pixels), a different task (random endpoints) and a different implementation.

### B7. Attempt 4 — the two remaining explanations (seed 0)

| Probe | Question | Dev success over training |
|---|---|---|
| `a4_gail_long_s0` | Is it just too few samples? GAIL from scratch for **3.07M env steps** (1,500 iterations) | slow climb: 1 % (100k) → 5 % (1M) → 9 % (2M) → 17 % peak (2.8M), 10 % final. It is learning, but after 3M environment interactions it is still far below BC, which needs none. |
| `a4_airl_long_s0` | Same for AIRL | flat at 0–8 % for 3M steps |
| `a4_gail_warm_lowlr_s0` | Is the fine-tuning too aggressive? Warm start, **actor lr 3e-5** (10× lower) | 56 % → 35–50 % → 42 % at iteration 400: slow erosion, never above BC |
| `a4_airl_warm_lowlr_s0` | Same for AIRL | 45 % → 1 %: collapses |

- **Decision (made on dev scenes only, before any test evaluation).** The final
  GAIL and AIRL configuration is the best-on-dev recipe: BC warm start + critic warm-up +
  actor lr 3e-5 + log-std −1.5, 400 iterations. It is frozen in `configs/il.yaml`, with
  every changed value annotated inline. GAIL and AIRL use the same recipe, so the
  comparison between them is fair.
- **Disclosure.** Final GAIL/AIRL are warm-started from BC. Both dev-selected and final
  checkpoints are reported, and the dev-selected checkpoint is close to the warm start.

### B8. Small errors along the way

- **Smoke-test BC looked bad.** 39 % dev success came from a 20-epoch smoke run. The full
  100 epochs gives 61 %, so I checked that before launching anything.
- **Shell quirk.** Passing the overrides through a shell variable made zsh pass them as
  *one* argument, so the run failed at argument parsing. I re-ran with the arguments
  written out, and the queue script now uses a function with `"$@"`.
- **A duplicate stub `plot()` function** (with an unused pandas import) was left in
  `il_benchmark.py` by mistake; removed before the benchmark was run.
- **Config overrides.** The parser was extended to handle booleans and new keys, so
  probes are expressed as explicit `--override section.key=value` flags, saved to each
  run's `config.json`.

### B9. Final results (locked test, evaluated once after all choices were frozen)

| Method | Test success (mean ± std, 3 seeds) |
|---|---|
| VO expert | 95.0 % |
| Straight to goal | 33.5 % |
| BC | 52.0 ± 0.7 % |
| DAgger (dev-selected / final) | 55.5 ± 1.8 % / 54.5 ± 3.9 % |
| GAIL (dev-selected / final) | 52.0 ± 3.3 % / 31.7 ± 2.7 % |
| AIRL (dev-selected / final) | 45.7 ± 7.0 % / 5.8 ± 1.6 % |

Interpretation and density-sweep results: [IL_COMPARISON.md](IL_COMPARISON.md).

### B10. A statistics correction I made to my own results

- **What happened.** The first benchmark reported DAgger vs BC as **+3.5 points,
  p = 0.0075** (exact McNemar, pooled over seeds).
- **Diagnosis.** That pooled test treats the same 200 scenes × 3 seeds as 600 *independent*
  pairs. Scenes repeat across seeds, so the effective sample size is smaller, and the
  p-value is too optimistic.
- **Fix.** The benchmark now also reports **per-seed** tests. DAgger is significant in
  only 1 of 3 seeds (dev-selected: +6.5, +1.5, +2.5).
- **Claim now made.** "A small, not robust improvement," not "DAgger significantly beats
  BC." Both tables are in `results.md`, with the caveat stated.
- **Bug found in the process.** Re-computing statistics from the saved CSV
  (`--from-csv`) first crashed because numeric columns are read back as strings. Fixed by
  casting on load.

---

## Part C — The stories most worth telling (ranked)

1. **A10 (wall bounce):** a guarantee failed, I traced it to a model-vs-simulator mismatch
   and fixed the model; the tests now prove it holds.
2. **A6 (float32 vs geometric decay):** a correct proof still failed numerically, the
   closed-loop test caught it, and the fix is a principled buffer.
3. **A11 (margin):** an accurate detector alone is not enough; the margin is chosen on
   validation data and its coverage is checked on test data.
4. **A12 (go-to-goal + CBF):** I report a result that weakens my own pitch.
5. **A2 / A3 / A4:** design-time reasoning about discretisation, clipping and projection.
6. **B4 → B7 (the adversarial-IL saga):**
   - attempt 1 crashed into obstacles: termination bias;
   - the positive-reward fix made the agent loiter: survival bias;
   - the DAC absorbing-state fix multiplied discriminator noise by 100;
   - warm-starting from BC eroded the BC policy;
   - 3M steps from scratch only reached 17 %.

   Each step had a hypothesis, a one-seed probe and a recorded outcome, and the final
   recipe was chosen on dev data only. It ends in a reproduced negative result, which is
   more convincing than a lucky positive one.
7. **B1 + B2 (redesigning a flawed study):** the old learners tied a no-avoidance
   baseline. The fix was to change the *task* (random endpoints) and the *observation*
   (lidar), so that the comparison means something, and to choose the training density
   from measured expert and baseline success.
8. **B3 (a 10× faster expert with proof of equivalence):** vectorised, then checked to be
   bit-identical on 8,251 states and both locked datasets.
9. **B10 (correcting my own p-value):** pooled vs per-seed tests. I reported the weaker
   claim.
10. **AIRL's recovered reward is sensible while its policy fails:** the problem is in
    optimising the policy, not in learning the reward.
11. **D1–D5 (testing my own explanation for weak BC):** a plausible hypothesis, a measured
    codebook choice, an overfitting failure, a principled fix tuned on dev data, and a
    mostly negative result reported as one.

## Part D — BC action head: classification instead of MSE (built 2026-12-12)

### D1. Hypothesis
BC trails the expert by about 40 points on both tasks, with collisions rather than timeouts.
The VO expert chooses among discrete candidates and flips between passing left and right on
small scene differences. MSE regression averages the two modes into "straight ahead". The
proposal: classify over velocity bins and decode by argmax.

### D2. Choosing the codebook from measurements, not by default
- **First try:** 72 world-frame headings × 4 speeds + stop. Quantising the expert's own actions
  to this grid drops the expert from 100 % to 96.5 % (visual test set) and from 95 % to 88.5 %
  (lidar test set). That is a ceiling the classifier could never pass.
- **144 headings:** 97 % / 92 %. **360 headings:** 99.5 % / 95 %.
- **Lidar:** the goal vector is in the observation, so the head can use the expert's *exact* 289 goal-relative candidates, with zero quantisation error (`test_action_head.py`).
- **Visual:** the image is the only input, so it uses the 360-heading grid (1,441 classes).

### D3. Hard labels overfit immediately
- **Lidar, 289 classes:** validation cross-entropy is lowest at epoch 31 and then rises. Dev success is 44 %, against 60 % for MSE BC.
- **Lidar, 1,441 classes:** 1.5 % validation accuracy; 15 % dev success.
- **Visual, 1,441 classes:** lowest validation cross-entropy at epoch 2. I stopped it at epoch 10 and kept it in `runs/action_head_attempts/`.
- **Diagnosis:** one-hot labels treat headings 5° apart as unrelated classes.

### D4. Fix: Gaussian soft labels, σ chosen on dev scenes only
- **Lidar BC dev success** by σ = 0.03 / 0.05 / 0.1 / 0.2 / 0.3 / 0.5: 43 / 50 / 53 / 56 / **58** / 56 %. MSE BC scores 60 %.
- **Choice:** σ = 0.3, reused unchanged for visual BC and for DAgger.

### D5. Result (locked test sets, evaluated once)
- **Visual BC:** 57.3 → 60.8 % (+2.0 / +5.0 / +3.5 per seed, none significant). At 10 obstacles: 14 → 20 %.
- **Lidar BC:** 52.0 → 48.7 % (n.s.).
- **Lidar DAgger:** 55.5 → 55.7 %.
- **Takeaway:** the hypothesis is mostly refuted. Mode-averaging is at most a small part of BC's gap. I report it as such, with every intermediate run kept.
