# Research journey: Dec 2025 → Dec 2026

This is a study guide. Every number here was checked against result files or saved notebook outputs on 2026-12-16. Where a report PDF disagrees with its own code, the code wins and the disagreement is noted.

- **Verified:** the number matches a result file (path given).
- **Unverifiable:** there is no code or log to check it against.
- **Mistake / wrong direction:** something to own honestly, or to avoid repeating.

---

## 0. The story in one paragraph (memorise this)

> I started from RL foundations (PPO and DDPG), then studied imitation learning for navigation. A first comparison (NavWorld) and an independent study were rushed and had flaws: a fake GAIL, a single seed, and synthetic figures. I then rebuilt everything properly in `summer2/`, with a locked test set, 3 seeds and paired statistics. The main findings:
> 1. Visual BC reaches 57% success but collides 42% of the time. Adversarial IL (GAIL/AIRL) never beats BC with plentiful demos. Diagnosed in Stage 8: recipe faults (no BC anchor on lidar, termination bias, an over-regularised discriminator; on pixels, critic gradients wrecking a shared encoder) made it *erode* BC. Once fixed, it matches BC at 200 demos and beats it by about 12 pp with 5–10 demos, but DAgger beats everything.
> 2. A discrete-time CBF safety filter driven by a learned detector with a calibrated error margin cuts collisions from 42% to 0.2%, using pixels only.
> 3. Diagnostics show that the gap between BC and the expert is mostly compounding error and too little data, not the loss function. Four times more demos (+11 pp) helped far more than DAgger or a classification action head.

---

## Stage 1: RL foundations (Dec 2025)
`journey/1_rl_foundations/ECE-Honors-Project-Report-1.pdf`

- **Goal:** learn RL before working on imitation learning for aerial navigation.
- **Done:**
  - Theory: Silver's lectures, TRPO, PPO, DDPG.
  - PPO on CartPole-v1 (approaches 500 reward within about 10k steps).
  - DDPG on Pendulum-v1 (from about −1500 to about −200).
- **Why:** GAIL and AIRL use PPO internally, so this was needed later.
- **Verdict:**
  - The numbers are **unverifiable**: no code, logs or seeds were kept, and a figure is captioned "PPO/DQN".
  - Treat this stage as background only, not a result. Don't present numbers from it.

---

## Stage 2: IL comparison v1, NavWorld (spring 2026)
`journey/2_il_comparison_v1_navworld/`

**Setup**
- **World:** 10×10, 5 static obstacles, fixed start (1,1) and goal (9,9).
- **Observation:** a 14-D vector of absolute coordinates.
- **Expert:** a velocity-obstacle (VO) planner choosing among 72 candidate velocities.
- **Methods:** BC, DAgger, "GAIL" and "MaxEnt IRL", all using the same MLP.

**Decisions and their reasons**
- Same network and data for every method → a fair comparison.
- VO expert → a well-known geometric planner.

**What the code actually shows** (from `NavWorld.ipynb` outputs; the PDF disagrees)

| | PDF | Notebook |
|---|---|---|
| Expert success | 74% | **100%** |
| BC success | 23% (also 14% elsewhere in the PDF) | 24% |
| DAgger success | 32% | 20% (final) |
| GAIL success | 22–24% | 24% |
| IRL success | 28% | 20% |

**Mistakes, all fixed later in Stage 6**
1. "GAIL" had **no RL step**: the policy was trained by backpropagating through the discriminator. That is not GAIL.
2. "MaxEnt IRL" was a reward network trained against uniform noise, followed by reward-weighted BC. It is not IRL. Its policy loss printed 0.000000 at every epoch, which looks like a bug.
3. A **go-straight-to-goal baseline gets about 22%**, so no learned method clearly beat doing nothing.
4. The density sweep **cut the input to 5 obstacles**, so every "scalability" conclusion is invalid.
5. One seed; different test seeds for each method; the PDF reports a different run from the notebook.

**Lesson:** always include a trivial baseline, use a locked test set with several seeds, and implement each named method for real.

---

## Stage 3: Independent study (May 2026)
`journey/3_independent_study/`

| Part | What was done | Verified result | Problem |
|---|---|---|---|
| I. CBF | Closed-form CBF-QP (α=1), single integrator, scripted PD controller as the nominal policy | min h > 0 on **one** trajectory | Called "guaranteed" from one run. With several obstacles, corrections were applied one at a time, which is not the true multi-constraint QP |
| II. Perception | YOLOv8s + MiDaS depth on 20 driving images, stereo calibration | 86 detections, 83 ms average latency | "98.5% depth accuracy" was scored against MiDaS itself, with no ground truth. 9 of the 20 images had no detections |
| III. Vision → action | CNN BC from 84×84 RGB, potential-field expert | **BC success 5%**; the expert reaches 73–80% | "100% safety" just reflects a policy that mostly times out. **Some figures were synthetic** (sine curve plus noise) |

**Verdict:** this was a prototype. Its value was in showing the pieces (CBF, perception, visual BC) that were rebuilt properly in Stages 4–5. **Never present the figures from this stage.**

---

## Stage 4: Visual BC vs PPO-GAIL, done properly (Jul–Aug 2026)
`summer2/` Parts 1–8

**Setup**
- **Observation:** a top-down 84×84 RGB image.
- **Expert:** a privileged VO expert.
- **Data:** 250 training demos and 200 development (dev) scenes, plus a **locked 200-scene test set** (seeds 60000+). Only scenes the expert solves are kept, so the expert scores 100% by construction.
- **BC:** CNN with MSE loss and an episode-level validation split.
- **GAIL:** PPO-GAIL, warm-started from BC and regularised towards it; 80 iterations × 1024 steps; 3 seeds (42/43/44).

**Decisions and their reasons**

| Decision | Why |
|---|---|
| Locked test set, evaluated once | Avoids tuning on the test set, which is what went wrong in Stage 2 |
| 3 seeds plus paired McNemar tests | Methods are evaluated on the same scenes, so paired tests are the right choice |
| Warm-start GAIL from BC | GAIL from scratch learns nothing in this budget |
| BC regulariser | Stops the RL updates from destroying the BC policy |

**Iteration:** an early claim that "GAIL beats BC by 5 pp" came from a 20-iteration run selected on 50 dev episodes. With the full budget, 200 dev scenes and 3 seeds, **the gain disappeared**. Good: the honest re-run caught it.

**Results** (verified, `runs/benchmark_multiseed/heldout_multiseed.json`)

| Method | Test success |
|---|---|
| Expert | 100% |
| BC | **57.3 ± 1.7** |
| GAIL, checkpoint chosen on dev | 56.5 ± 2.9 (n.s. vs BC) |
| GAIL, final checkpoint | **10.3 ± 7.6** |
| BC collision rate | **42%** |

**Why GAIL failed** (verified from the training CSVs)
- The discriminator loss sits at 2 ln 2, i.e. it cannot tell expert from policy, for the first 31–39 iterations.
- After that it wins (balanced accuracy up to 0.77–0.83). Its reward becomes uninformative, and the PPO updates erode the BC policy.
- Dev success peaks at **iteration 5**, the first evaluated checkpoint. So "dev-selected GAIL" is effectively just BC.

**Weak spots to own**
- The dev-selected GAIL row adds nothing: it is BC.
- The standard deviations are population sd over n=3, which understates the spread.
- One small stale doc: conclusion 4 of `runs/benchmark_multiseed/results.md` says "45 iterations" and "~0.7"; the correct figures are 31–39 and 0.77–0.83.

---

## Stage 5: CBF safety filter from pixels (Oct 2026), the headline result
`summer2/` Part 9 · `src/cbf_filter.py`, `src/perception.py`

**Method**
- **Constraint:** discrete-time CBF, h(k+1) ≥ (1−γ)h(k) with γ = 0.5.
- **Barrier:** h = distance − (radii + margin + a 1 mm buffer).
- **QP:** minimise ‖u − u_nom‖². Constraints: one per obstacle, the walls, and a speed limit written as a 32-sided polygon.
- **Solver:** an exact 2-D solver, about 0.36 ms per call.
- **Perception:** a CenterNet-style detector (0.17M parameters) plus a least-squares velocity tracker.
  - Margin ε = the 99th-percentile detection error on validation data.
  - Coverage is then checked on the test set.

**Decisions and their reasons**

| Decision | Why |
|---|---|
| Discrete-time instead of continuous-time CBF | The environment uses Euler steps, and the continuous-time condition does not hold for discrete steps |
| Speed limit as a polygon, not a disc | Keeps every constraint linear, and the environment's own speed clipping can never undo the filter |
| Hand-written exact 2-D solver | The pip install of OSQP stalled. The solver is also faster and exact; OSQP was kept only to check it in tests |
| Margin taken from measured detection error | Turns "perception is noisy" into a number that can be checked |
| Infeasible steps get a logged slack | Honest: no guarantee is claimed for those steps |

**Bugs found and fixed**
- Casting the action to float32 broke an active constraint → keep the action in float64 and add a 1 mm buffer.
- **17 collisions with moving obstacles even though the QP was feasible.** Obstacles bounce off walls and are clamped, so their real step was shorter than the predicted one → added `effective_obstacle_velocities`.

**Results** (verified, `runs/cbf_benchmark/results.md`; 3 seeds, 200 locked scenes)

| Setting | Collisions |
|---|---|
| BC, no filter | **42.0 ± 1.2%** |
| BC + CBF, true obstacle geometry | **0.0%** |
| BC + CBF from pixels, **no margin** | 35.3% |
| BC + CBF from pixels **+ margin** | **0.2%** |
| Moving obstacles (speed 0.5): BC → BC + CBF from pixels | 65.5% → 7.2% |

- **Detector** (`runs/perception/metrics.json`): precision 100%, recall 99.55%, ε = 0.153, test coverage 98.9%.
- **Speed:** about 11.6 ms per step on average (p95 about 18 ms).

**Key insight:** perception without a margin barely helps (42% → 35%). The **calibrated margin** is what makes the filter work.

**Weak spots to own**
1. **Go-to-goal + CBF does as well as or better than BC + CBF:**
   - Success 96.5% vs 94.7% (true geometry), 93% vs 89% (pixels).
   - With moving obstacles, go-to-goal + CBF gets 98.5% success and 1.5% collisions. BC + CBF is much worse.
   - So **the filter does the work, and the learned policy adds little.** This is the biggest weakness in the whole project.
2. The safety guarantee holds only for true geometry, static obstacles and feasible QPs. From pixels, safety is **high-confidence, not worst-case** (54 obstacles were missed on the test set).
3. With moving obstacles, timeouts rise to 18–27%. Part of the safety comes from the robot freezing.
4. The single-integrator robot makes the CBF easy. The result would not carry over directly to a unicycle or a drone.
5. The CBF table pools 600 non-independent pairs in its McNemar tests. This is the same flaw fixed for the IL comparison but not here.

---

## Stage 6: IL comparison v2, done properly (Oct 2026)
`summer2/` Part 10 · paper draft `summer2/report/il_comparison_paper.tex`

**Setup**
- **Observation:** 32 lidar rays + goal = 35-D.
- **Scenes:** random start and goal.
- **Methods:** BC, DAgger, PPO-GAIL, AIRL; 3 seeds; locked test set; straight-to-goal baseline.

**Why lidar instead of pixels:** training GAIL/AIRL from images is too slow, and lidar removes perception as a confound.
**Cost:** this comparison no longer says anything directly about the visual pipeline.

**GAIL/AIRL attempt history** (all kept, from `docs/BUILD_LOG.md` B4–B7)

| Attempt | Result | Why it failed |
|---|---|---|
| 1. From scratch | 5–8% on dev | Termination bias: the reward is negative, so ending episodes early is rewarded |
| 2. Positive reward / absorbing state | Agent loiters / noisy signal | Survival bias / too much variance |
| 3. BC warm start | Eroded once PPO starts | Same as in Stage 4 |
| 4. 3M steps from scratch | Peaks at 17% | Not enough signal |
| **Final:** warm start, lr 3e-5, log_std −1.5 | Stays near BC | Tuned on seed 0 only |

**Results** (verified, `runs/il/benchmark/results.md`)

| Method | Test success |
|---|---|
| Expert | 95.0% |
| Straight-to-goal | 33.5% |
| BC | 52.0 ± 0.7 |
| DAgger | **55.5 ± 1.8**, significant vs BC in only **1 of 3 seeds** |
| GAIL, best (final) | 52.0 ± 3.3 (31.7) |
| AIRL, best (final) | 45.7 ± 7.0 (5.8) |

**Statistics fix:** pooling the three seeds into one McNemar test gave p = 0.0075, which overstated DAgger's advantage. Testing each seed separately is honest.

**Weak spots to own**
- Every learner is far below the expert (≤ 55.5% vs 95%) and only about 20 pp above straight-to-goal.
- "GAIL = BC" really means "the checkpoint chosen on dev is close to the BC warm start".

---

## Stage 7: Action head and diagnostics (Dec 2026)
`summer2/` Part 11 · `docs/record_work.md` · `docs/add_on.md`

**Question:** why is BC so far below the expert?

**Hypothesis 1: the MSE loss averages pass-left and pass-right into straight ahead**
- Test: replace the MSE head with a classifier over 1,441 classes, trained with soft labels.
- Visual: 57.3 → 60.8 (+2, +5, +3.5 per seed; **n.s.** in every seed).
- Lidar: 52.0 → 48.7 (n.s.).
- → **Mostly refuted.** At most, a small consistent gain on visual.

**Diagnostic tests 1–7**

| Test | Finding |
|---|---|
| 1. Pipeline check | No bug |
| 2. Overfit tiny sets | BC can fit small sets, but full BC solves only 52.8% (lidar) and 81.6% (visual) of its own training scenes |
| 3. Data scaling (visual) | 50 → 1000 demos: **35 → 64.5%** (dev). **The biggest lever found** |
| 4. Observation ceiling | Privileged MLP inputs do *worse* than the image CNN |
| 5. Failure moments | **Compounding error** is the main cause (58% lidar, 66% visual) |
| 6. Expert margin 0.3 | +4.5 on dev |
| 7. Visual DAgger | Round 1 reaches 68.2% on dev; rounds 2–3 add nothing |

**Locked test results** (verified, `runs/addon/test.md`)

| Policy | Test success |
|---|---|
| BC-250 | 57.3 |
| BC-1000 | **68.3** (significant in all seeds) |
| Expert margin 0.3 | 63.2 (n.s. per seed) |
| BC-1000 + DAgger | 70.7 (**n.s. vs BC-1000 in every seed**) |
| DAgger + CBF from pixels | **96.5% success, 0.5% collisions** |
| DAgger + CBF, true geometry | 99.2% success |

**Honest conclusion:** the gain comes from **4× more data**. DAgger and the expert margin did not produce significant gains. On dev, a control that only fine-tunes for longer recovers about 2 of DAgger's 3.7 points.

---

## Stage 8: Diagnosing and fixing adversarial IL (Dec 2026)
`summer2/docs/GAIL_AIRL_DIAGNOSIS.md` · `summer2/docs/VISUAL_GAIL_DIAGNOSIS.md` · `gail_airl_fixed/` · BUILD_LOG Part E

**Question:** is the GAIL/AIRL failure in the setup, the implementation, or the tuning?

**Approach:**
- Read the training curves first.
- Offline discriminator tests, measuring the "crash gap": does D's reward drop on frames just before a crash?
- Single-seed ablations with a random-reward control.
- A literature check: Orsini et al. 2021, DAC, the `imitation` library, PatchAIL, ROT.

**Findings**

| | Lidar (Stage 6) | Visual (Stage 4) |
|---|---|---|
| What the discriminator did | near chance all run (not "winning") | under-trained (2 steps/iter); once trained, wrong-sign reward |
| Why the policy eroded | PPO on near-noise reward, no BC anchor; AIRL termination bias | shared encoder: critic loss (76–240) rewrites BC features |
| Fix that stops erosion | BC loss + ignore termination (+ D normalisation, GP 1) | detach critic from encoder + critic warm-up |
| After the fix (locked test, 3 seeds) | = BC at 200 demos (52 %); +12 pp over BC at 5–10 demos; DAgger ≈ 50 % even at 5 demos | final 57.8 ± 2.4 % vs BC 57.3 % (was 10.3 %); random-reward control as good |

**Mistakes owned:**
- The earlier mechanism ("discriminator collapse / judge wins") was asserted without checking the curves.
- Two code-level faults went unnoticed:
  - the shared actor-critic encoder;
  - timeouts treated as terminals in the visual trainer.

**Direction change:** for vision-to-action, the main method should be privileged-teacher → visual-student distillation (DAgger, as in Learning by Cheating), not AIRL. GAIL stays as an analysis arm.

**Running log** (append new developments here, newest last):
- 2026-12-17: lidar diagnosis done; fixed-recipe runs (3 seeds + demo sweep) done (`gail_airl_fixed/`): GAIL/AIRL = BC at 200 demos, +12 pp at 5–10 demos, DAgger best everywhere.
- 2026-12-17: visual diagnosis done (critic through shared encoder; under-trained, wrong-sign D).
- 2026-12-17: visual fixes implemented behind config switches; 3 seeds re-run. Locked test: fixed GAIL final 57.8 ± 2.4 % vs BC 57.3 % (old final 10.3 %), n.s. per seed. A random-reward control did as well (s42: 64 / 61.5 %), so the discriminator adds nothing; the gain is BC fine-tuning (BUILD_LOG E7).
- 2026-12-17: visual DAgger v2. It starts from BC-250 and adds 6 × 125 rollouts (equal budget to BC-1000), 50/50 demo/learner batches, random shift and closed-loop selection. Locked test: **72.5 ± 1.1 %** vs BC 57.3 % (+15, 3/3 sig.), vs the same pipeline on demos only 65.3 % (+7, 3/3 sig.), and vs BC-1000 68.3 % (+4, n.s.). BC + shift alone gives 65.8 % (+8.5, 3/3 sig.). At 10 obstacles: 32 % vs BC 14 % (BUILD_LOG E8).
- 2026-12-17: `report/progress_report2.{tex,pdf}` written (14 pp). It copies the first progress report and adds Phase 8 (visual GAIL diagnosis and fix) and Phase 9 (DAgger v2), a pixel-AIL literature note (DrQ, PatchAIL), and two figures (`figures/visual_gail_fix.png`, `figures/visual_dagger_v2.png`, from `summer2/scripts/report/plot_progress2.py`). The abstract, timeline, iterations table, discussion and conclusion are updated; the original report is unchanged.
- 2026-12-18: `report/honors_presentation_dec2026.pptx` checked against this work. Phases 7–9 were already on slides 20–23. Two additions: a new slide 24, "Phases 8–9: how the analysis was done", with six effort cards (setup check, log forensics, probes/controls, offline discriminator sweep, method choice, engineering rigour) and speaker notes; and a "Visual GAIL" row in the difficulties table (slide 26). The deck is now 30 slides.
- 2026-12-18: advisor presentation `report/honors_presentation_dec2026.pptx` (29 slides, speaker notes; PDF copy alongside). It follows progress report 2 (Phases 1–9), with the journey timeline, early-stage lessons, iterations table and owned mistakes. Two summary charts are images because Keynote does not render pptxgenjs native charts.
- 2026-12-26: repository prepared for GitHub.
  - The top-level `README.md` was rewritten as the landing page: headline results, two figures, the stage table and a repository map. `report/README.md` was added to index the reports.
  - The mislabelled `report/progress_report_spring.pdf` was renamed to `progress_report2.pdf`.
  - `summer2/.gitignore` now uploads the small evidence in `runs/` (result tables, JSON, figures, logs), so the docs' links work on GitHub. Checkpoints and rollout data stay local.
  - Test counts were updated to 52 (all pass). `summer2/README.md` now covers the Stage 8 work.

---

## 8. What was wrong-direction, low-value or overclaimed

### Wrong direction / low value
1. **The GAIL/AIRL track (Stages 4 and 6)** took the most time and gave a negative result. It is well documented and fine to present as "why adversarial IL fails here". But it should have stopped after attempt 2, and that time would have gone further on data scaling or a harder robot.
2. **The toy setting throughout:** a 2-D single integrator with a privileged expert. Every policy is weak, so the CBF dominates and the policy hardly matters. This is the main reason the work does not yet read as publication-level.
3. **Switching to lidar in Stage 6** split the story: the IL ranking (lidar) and the safety result (pixels) no longer describe the same system.
4. **DAgger rounds 2–3, margin variants 0.1/0.2, the lidar hard-label head and the 1,441-class lidar grid (12%)** were extra runs that changed no conclusion.
5. **Stages 2–3 as reports:** rushed, with fake GAIL/IRL, synthetic figures, and PDFs that disagree with their own code. They are useful only as "how I learned to do this properly".

### Overclaims to avoid when you present
- Saying **"guarantee"** for the pixel-based CBF. Say "high-confidence (99% coverage)"; the guarantee holds only with true geometry.
- **"DAgger improves BC"**: the fast version (test 7) did not, significantly. DAgger v2 does (2026-12-17, E8): +15 over BC and +7 over an equal-compute demos-only control, 3/3 significant. Its edge over BC-1000 (+4) is n.s. per seed. Do not claim it beats more demos.
- **"Margin 0.3 improves"**: n.s.
- **"Loss function isn't the cause"**: say "isn't the *main* cause". The visual gain is small but consistent.
- **"All remaining moving-obstacle collisions are explained"**: 11 of 600 at speed 0.25 had no relaxed step.
- **"~11 ms"**: that is the mean; p95 is about 18 ms.
- **Any number from `journey/`**.

### The real result in one line
> A calibrated-margin CBF makes a weak visual policy safe (42% → 0.2% collisions), and the policy's own gap is mostly compounding error that more data shrinks.

---

## 9. Likely questions, with short answers
- **Why does BC collide 42% of the time?** Covariate shift and compounding error, and the MSE loss has no safety term. Test 5 confirms compounding error is the main failure.
- **Why did GAIL fail?** (Revised in Stage 8; the old answer, "the discriminator wins", was wrong.)
  - **Lidar:** the discriminator stayed near chance. Its per-step reward barely separates BC's failures from expert behaviour, and GP 10 erased even that. PPO on a near-noise reward random-walked away from BC, and AIRL also suffered termination bias.
  - **Pixels:** critic gradients through the shared encoder destroyed the BC features. The discriminator was under-trained, and once trained it rewards states near obstacles (wrong sign).
  - **With these fixed:** GAIL equals BC at 200 demos and beats it with few demos.
- **Does your learned policy matter if CBF + go-to-goal works?** Not much here, which is a limitation. A harder setting (dynamics, clutter, dead ends) is needed for the policy to matter.
- **Why discrete-time CBF?** The environment uses Euler steps, and the discrete condition is exact for that.
- **How is the margin justified?** It is the 99th-percentile detection error on validation, with coverage checked on a separate test set (98.9%).
- **Why lidar in the comparison?** Image-based GAIL is too slow, and lidar removes perception as a confound. The cost is that it is not the visual system.

## 10. Where the evidence lives
- `summer2/runs/benchmark_multiseed/`: Stage 4
- `summer2/runs/cbf_benchmark/`, `summer2/runs/perception/`: Stage 5
- `summer2/runs/il/benchmark/`: Stage 6
- `summer2/runs/action_head/`, `summer2/runs/diagnostics/`, `summer2/runs/addon/`: Stage 7
- Build history: `summer2/docs/BUILD_LOG.md`
- Tests: 52 pass (`summer2/.venv/bin/python -m pytest -q`)
