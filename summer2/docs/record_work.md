# Record of work: why is BC far below the expert? (diagnostic tests 1–7, plus visual data scaling)

Date: 2026-12-12. Written as raw material for the report. Every number below comes from
a file in `runs/diagnostics/`, created by the three scripts listed in each section.

## Background and question

BC reaches 57.3 % (visual, 5 obstacles) and 52.0 % (lidar, 8 obstacles) on the locked test
sets. The expert reaches 100 % and 95 %. Part 11 tested one explanation, that the MSE head
averages the expert's left/right choices, and mostly refuted it: a classifier head moved
BC by +3.5 points (visual, n.s.) and −3.3 points (lidar, n.s.).

So the open question is what else causes the gap. Five tests were proposed, ordered so
that each one rules out a cause before the next:

1. pipeline consistency (bug hunt)
2. overfit a tiny set
3. data-scaling curve
4. observation ceiling with a privileged input
5. failure-moment analysis

**This record covers all five tests.** Tests 1, 2 and 5 were run first; tests 3 and 4 were run afterwards on the same day, and are in their own section after test 5.

The locked test sets were **not** used: test 2 uses training scenes and test 5 uses the
dev scenes. No model, config or dataset was changed. The checkpoints are the same ones
reported in `RESULTS.md`.

| Script | Output |
|---|---|
| `scripts/diagnose_consistency.py` | `runs/diagnostics/consistency.json` |
| `scripts/diagnose_overfit.py` | `runs/diagnostics/overfit.json`, `overfit.log` |
| `scripts/diagnose_failures.py --task lidar\|visual` | `runs/diagnostics/failures/{lidar,visual}/` (`summary.json`, `episodes.json`, `episodes.csv`), `failures_{lidar,visual}.log` |
| `scripts/il_collect.py --episodes 800 --output data/il_scaling` | `data/il_scaling/` (800 lidar demos; the first 200 are bit-identical to `data/il/train.npz`) |
| `scripts/diagnose_scaling_ceiling.py --test scaling\|ceiling\|ceiling_expert_input` | `runs/diagnostics/{scaling,ceiling,ceiling_expert_input}.json`, `scaling.log`, `ceiling.log` |

Run time on the M-series laptop: `diagnose_consistency` 28 s (timed). The others were not
timed; they take minutes (lidar) to tens of minutes (visual).

---

## Test 1: pipeline consistency (is there a bug?)

**Question.** Does the policy see the same inputs at evaluation time that it saw in training?

**Method** (`diagnose_consistency.py`):

1. **Replay through the evaluation path.** Every saved demonstration was rolled out with a
   "policy" that returns the stored expert action for that step. Lidar used `src.il.run_episode`
   and visual used `src.evaluate.rollout_episode`, the exact functions the benchmarks use. The
   check is that the replay reproduces the expert's success.
2. **Observation diff.** The observation the evaluation path gave the policy at step t was
   compared element by element with the saved training observation at step t.
   - Visual: the training tensor (`VisualEpisodeDataset.__getitem__`: `/255`, `permute`) was
     also compared with the evaluation tensor (`benchmark.observation_tensor`) for the same frame.
3. **Label alignment.** The expert was recomputed on each replayed state and compared with
   the saved action. This catches an action that lags its observation by one step.
4. **Conventions.**
   - Displacement equals action × dt.
   - Clipping is by magnitude.
   - The robot's position maps to the right pixel; the render flips the y axis.

**Results.**

| Check | Lidar (200 demos, 11,208 steps) | Visual (250 demos, 21,002 steps) |
|---|---|---|
| Replay success through the evaluation code | 200 / 200 | 250 / 250 |
| Episode-length mismatches | 0 | 0 |
| Max \|train obs − eval obs\| | 0.0 | 0 pixel levels |
| Max \|train tensor − eval tensor\| | — | 0.0 |
| Max \|saved action − expert on same state\| | 0.0 | 0.0 |
| Max action norm / actions changed by env clipping | 1.0 / 0 | 1.0 / 0 |

Conventions:
- A unit x-action moves the robot 0.15 (= dt).
- Clipping is by magnitude.
- The robot's pixel centre is (75, 8). The analytic value is (74.7, 8.3), so the difference is rounding only.

**Conclusion.** No pipeline bug. Training and evaluation inputs are bit-identical. Labels are
aligned with their observations, with no one-step lag. Scaling, clipping, dt and the image
orientation are all consistent. The BC gap is not an artefact of the code.

---

## Test 2: can BC overfit a tiny set, and does BC solve its own training scenes?

**Part A: tiny sets.**
- BC was trained on the first 1, 5 and 20 demonstrations only, with the same architecture,
  loss and optimiser as the real runs. There was no validation split and a fixed budget:
  4,000 Adam steps (lidar, lr 1e-3, batch 256) or 3,000 AdamW steps (visual, lr 3e-4, batch 64).
- Each model was then rolled out on exactly those scenes.
- 3 training seeds per size.

| Demos | Lidar: train MSE | Lidar: success on those scenes (3 seeds) | Visual: train MSE | Visual: success on those scenes (3 seeds) |
|---|---|---|---|---|
| 1 | 0.0006 | 100, 100, **0** % | ≤ 0.00001 | 100, 100, 100 % |
| 5 | 0.0009 | 60, 100, 80 % | 0.0002 | 80, 100, 100 % |
| 20 | 0.0017 | 100, 100, 95 % | 0.0004–0.0006 | 85, 75, 85 % |

Every failure here was a collision.

**Part B: the real BC checkpoints, rolled out on their own training scenes.**

| Task | Checkpoints | Training scenes solved | Locked test (for reference) |
|---|---|---|---|
| Lidar | `runs/il/bc_s{0,1,2}` | 100, 111, 106 of 200 → **52.8 %** | 52.0 % |
| Visual | `runs/bc_s{42,43,44}` | 201, 201, 210 of 250 → **81.6 %** | 57.3 % |

**Conclusion.**
- **The model has enough capacity and the pipeline can learn.** With 1–5 demonstrations it
  usually reproduces the expert exactly, so the pipeline is fine.
- **Near-perfect imitation is still not enough.** In one case a model with training MSE
  0.0006 on a *single* demonstration still collided on that same scene. The 20-demo visual
  models crash on 15–25 % of the scenes they were trained on. Errors far too small to see
  in the loss compound in closed loop until the robot hits an obstacle.
- **Lidar BC does no better on its own training scenes (52.8 %) than on unseen test scenes
  (52.0 %).** So it does not generalise poorly. It fails to *execute* even scenes it has
  seen, which is a closed-loop problem, not a generalisation problem.
- **Visual BC shows a real generalisation gap as well** (81.6 % on training scenes vs 57.3 %
  on test), on top of the same closed-loop failure on about 18 % of its training scenes.
- The validation curves could not have shown any of this, because validation MSE was already low.

---

## Test 5: failure-moment analysis (what happens just before each collision?)

**Setup** (`diagnose_failures.py`):
- The real BC checkpoints were run on dev scenes.
  - Lidar: 3 seeds × 100 scenes (8 obstacles).
  - Visual: 3 seeds × the 200 scenes of `data/expert_dev200` (5 obstacles).
- Dev success was 60.0 % (lidar) and 54.8 % (visual), consistent with the values logged during training.
- Every collision was analysed: 120 lidar and 269 visual. The window is the K = 10 steps before impact.

**Measurements** (all are defined in the script docstring):
- **Per-step error.**
  - ‖a_BC − a_expert‖, with the expert queried on *BC's own* states.
  - Compared with BC's open-loop error on the *expert's own* trajectory in the same scene,
    restricted to near-obstacle states (clearance < 1) so that the comparison is like for like.
- **Point of no return.** From each of the last 10 states, and from every 5th step before that,
  the expert takes over. The latest state from which it still reaches the goal is recorded.
- **Mode conflict.**
  - The robot position is perturbed (16 samples, sd 0.05) and the expert recomputed.
  - *Flip*: the expert directions spread by more than 90°.
  - *Averaging*: a flip where BC's direction lies between the two extreme expert directions
    and more than 30° away from all of them.
- **Visibility.**
  - Lidar: the number of rays that hit the obstacle that was struck, at each step.
  - Visual: the struck obstacle's radius in pixels. The top-down image always contains every obstacle.

**Primary label** for each collision (rules fixed before the full run, applied in this order):
1. `not_seen`: lidar only; no ray hit the obstacle in the last 10 steps.
2. `averaging`: any averaging step in the window.
3. `compounding`: the expert recovers from 10 steps before impact, *and* BC's error in the
   window is more than 2× its error on near-obstacle expert states.
4. `other`: everything else.

### Results

| | Lidar | Visual |
|---|---|---|
| Collisions analysed | 120 (of 300 episodes) | 269 (of 600 episodes) |
| **Primary label: compounding** | **69 (58 %)** | **178 (66 %)** |
| Primary label: averaging | 15 (12 %) | 24 (9 %) |
| Primary label: not seen | 0 (0 %) | 0 (n/a: always in view) |
| Primary label: other | 36 (30 %) | 67 (25 %) |
| Any expert left/right flip in the window | 44 (37 %) | 48 (18 %) |
| ...of which BC was near one of the expert modes (not averaging) | 29 | 24 |
| Expert recovers if it takes over 10 steps before impact | 112 (93 %) | 265 (99 %) |
| Expert recovers if it takes over 1 step before impact | 31 (26 %) | 119 (44 %) |
| Median latest recoverable point | 2 steps (0.3 s) before impact | 2 steps before impact |
| Struck obstacle visible in all 10 final steps (lidar rays) | median 10 / 10; seen at the last step in 120 / 120 | n/a |
| Median radius of struck obstacle | 5 px | 4 px |

Mean action error, ‖a_BC − a_expert‖ (actions have norm ≤ 1):

| | Lidar | Visual |
|---|---|---|
| BC on the expert's path, scenes BC later succeeds in | 0.107 | 0.040 |
| BC on the expert's path, scenes BC later collides in | 0.188 | 0.098 |
| ...near-obstacle expert states only, collision scenes | 0.193 | 0.123 |
| BC on its own path, early part of collision episodes | 0.336 | 0.162 |
| **BC on its own path, last 10 steps before impact** | **0.474** | **0.377** |
| BC on its own path, successful episodes | 0.109 | 0.051 |

### Reading the results

1. **Not seeing the obstacle is ruled out.**
   - Lidar: every struck obstacle was hit by rays in all 10 steps before impact (median
     10 / 10), and was still visible at the last step in all 120 cases.
   - Visual: the image always shows it, at a median radius of 4 px.
   - Two caveats limit this. Test 4 (observation ceiling) could still show that the
     observation is *too coarse* for precise control, which is a separate question from
     visibility. And this test covers the struck obstacle in the last 10 steps only.
2. **Averaging is a minor cause.**
   - It was the primary label for 12 % (lidar) and 9 % (visual) of collisions.
   - Even where the expert flips left/right, BC usually commits to one of the modes
     (29 of 44 lidar cases and 24 of 48 visual cases) rather than averaging them.
   - This agrees with the Part 11 classifier-head result.
3. **Compounding error is the main cause** (58 % lidar, 66 % visual).
   - BC tracks the expert well on expert states. Its error then grows to 2.5× (lidar) and
     3–4× (visual) that level on its own states just before impact.
   - The expert could still save almost every one of these episodes from 10 steps out
     (93 % / 99 %), and usually from 2 steps out.
   - So these crashes are **late, recoverable mistakes made in states the demonstrations
     never covered.** This is the classic covariate-shift failure of BC.
   - The same pattern shows up in the gap between successful and failed scenes. Even on
     expert states, BC's error is about 2× higher in the scenes it later fails, so those
     scenes are harder, and its own drift then amplifies the error.
4. **"Other" (25–30 %)** are collisions where neither rule fires. The window error is below
   2× the expert-path error, or the expert could not recover from 10 steps out (8 lidar
   cases, 4 visual).

### Overall conclusion from tests 1, 2 and 5

- The gap between BC and the expert is **not a bug** (test 1). It is **not a lack of
  capacity** (test 2A). It is **not the obstacle being invisible** (test 5). It is
  **mostly not mode averaging** (test 5, Part 11).
- It is **compounding error from distribution shift**. BC imitates the expert closely on
  expert states. Small deviations take it into states the 200–250 demonstrations never
  covered, and there it fails to steer away in the last few steps. The expert, run from
  the same states, almost always recovers.
- The strongest single fact is that lidar BC solves only **52.8 % of its own training
  scenes**: as many as unseen test scenes.

**What this predicts and suggests (not yet tested):**
- Data that covers off-expert states should help more than more expert data on its own
  path. Examples: DART-style noise injection during collection, or more DAgger iterations
  with more rollouts per iteration.
- The current DAgger gives only +3.5 points (lidar). It uses 10 iterations of 20 rollouts,
  so its on-policy data may simply be too small. Scaling it up is the direct next test.
- Test 3 (data scaling, below) measures how much more plain expert demos help.

### Caveats (state these in the report)

- The labels are rule-based, and their thresholds were chosen by judgement, not fitted:
  - window K = 10;
  - perturbation sd 0.05;
  - 90° flip;
  - 30° / 10° averaging test;
  - 2× error ratio;
  - clearance < 1 for "near obstacle".
  Because the thresholds affect the label counts, the raw per-episode measurements are
  saved in `episodes.csv` so that other thresholds can be tried.
- The compounding rule was changed once, after a 2-scene smoke test and **before** the full
  run. It originally compared against BC's error over the whole expert path. It now
  compares against near-obstacle expert states only, because errors are naturally larger
  near obstacles. This makes the rule stricter, so fewer episodes are labelled compounding.
- The expert queried on BC's states is a privileged reference. "Expert recovers" means
  that a recovery *exists*, not that it is easy to learn.
- Test 5 uses dev scenes, not the locked test scenes. The dev success rates match the
  training-time dev numbers.
- Test 2's tiny-set runs use a fixed step budget rather than the real runs' epoch-based
  schedule with model selection, and a single choice of subset (the first n demos).

---

## Test 3: data-scaling curve (lidar)

**Question.** Is BC simply short of data?

**Setup** (`diagnose_scaling_ceiling.py --test scaling`):
- 800 expert demos were collected with the unchanged collector, using training-band seeds
  400000–400825. 826 attempts were needed: 800 successes, 5 collisions, 21 timeouts.
- The first 200 demos are bit-identical to the original training set, so the subsets are nested.
- Lidar BC was trained on the first 25 / 50 / 100 / 200 / 400 / 800 demos. It used the exact
  recipe of `configs/il.yaml`: 100 epochs, a 10 % episode-level validation split, and the
  lowest-validation-MSE checkpoint. 3 training seeds per size.
- Evaluation: 200 non-test scenes at 8 obstacles (the 100 dev scenes + the 100 sweep scenes
  at density 8). The expert solves 99.0 % of these scenes.

| Demos | Pairs | Success (mean ± sd, 3 seeds) | Per seed | Collision |
|---|---|---|---|---|
| 25 | 1,390 | 18.8 ± 4.2 % | 14.5, 17.5, 24.5 | 69.2 % (+12 % timeouts) |
| 50 | 2,783 | 41.8 ± 1.5 % | 41.0, 40.5, 44.0 | 57.0 % |
| 100 | 5,650 | 51.3 ± 0.8 % | 50.5, 52.5, 51.0 | 48.7 % |
| **200 (current)** | 11,208 | **53.8 ± 1.3 %** | 52.0, 55.0, 54.5 | 46.2 % |
| 400 | 22,250 | 59.3 ± 1.6 % | 61.5, 57.5, 59.0 | 40.7 % |
| 800 | 45,063 | 62.7 ± 1.2 % | 63.5, 63.5, 61.0 | 36.7 % |

The 200-demo row uses the same data, recipe and seeds as the real `runs/il/bc_s{0,1,2}` runs.

**Reading.**
- More data helps, but slowly. Above 100 demos the gain is about **+4 to +5 points per
  doubling**: 51 → 54 → 59 → 63 %.
- With 4× the current data, BC is still **36 points below the expert** on the same scenes (62.7 % vs 99 %).
- If the trend continued, closing the gap would take an impractical number of
  demonstrations. That is an extrapolation and was not tested.
- Data is *a* bottleneck but not the main one. This fits test 5: extra expert demos cover
  the expert's own states better, but BC fails in the states it drifts into, which the
  expert never visits.
- By comparison, DAgger, which adds exactly those states, got +3.5 points with only
  200 extra rollouts (Part 10).

---

## Test 3 (visual): data-scaling curve for vision-to-action BC

**Question.** Is the image-based (CNN) BC policy simply short of data?

**Setup** (`scripts/diagnose_visual_scaling.py make-subsets | train --seed S | evaluate`):
- 1000 visual expert demos were collected with the unchanged collector
  (`collect_expert_data --split scaling1000 --episodes 1000 --seed-start 1000`, saved in
  `data/expert_scaling1000/`). 1012 attempts: 1000 successes, 5 collisions, 7 timeouts.
  The last seed used was 2011, inside the training band (the sweep band starts at 7000).
- The first 250 demos are bit-identical to `data/expert_train` (observations and actions),
  so the subsets are nested and the 250 row is the original training set.
- Subsets of the first 50 / 100 / 250 / 500 / 1000 demos (`data/expert_scaling1000_n{N}/`,
  manifests only; they point to the same episode files).
- Training: the unchanged `scripts.train_bc` with `configs/bc.yaml`, 3 seeds (42, 43, 44)
  per size. Runs in `runs/visual_scaling/n{N}_s{S}/`.
- Evaluation: the 200 `expert_dev200` scenes (expert 100 %), and "own" scenes: up to the
  first 200 scenes of each run's own training split (fewer for n = 50 and 100).
- Results: `runs/diagnostics/visual_scaling/results.json`.

| Demos | Dev success (mean ± sd, 3 seeds) | Per seed | Dev collision | Own training scenes success |
|---|---|---|---|---|
| 50 | 35.0 ± 1.4 % | 36.0, 33.0, 36.0 | 59.5 % | 51.7 % |
| 100 | 42.2 ± 3.0 % | 44.0, 38.0, 44.5 | 51.8 % | 77.5 % |
| **250 (current)** | **54.8 ± 1.3 %** | 56.0, 53.0, 55.5 | 44.8 % | 85.3 % |
| 500 | 62.5 ± 1.2 % | 62.5, 64.0, 61.0 | 36.8 % | 86.5 % |
| 1000 | 64.5 ± 1.8 % | 65.5, 66.0, 62.0 | 35.3 % | 91.0 % |

The 250 row reproduces the original visual BC dev number (54.8 %) exactly, which is a
check that the pipeline is unchanged.

**Reading.**
- **More data helps, then flattens.** 250 → 500 demos gives +7.7 points; 500 → 1000 gives
  only +2.0 (within about one seed sd of noise at 200 scenes). With 4× the current data,
  visual BC is still **35.5 points below the expert** (64.5 % vs 100 %).
- **The same pattern as lidar** (test 3, lidar: 53.8 → 62.7 % at 4× data). Both modalities
  end near 63–65 % at 4× data, which points to a cause shared by both, not to the encoder.
- **Even on its own training scenes, BC does not reach the expert.** At 1000 demos it solves
  91 % of scenes whose exact expert trajectory it was trained on; at 250 demos, 85 %.
  Small errors still take it off the demonstrated path. On unseen dev scenes the rate is
  26–30 points lower.
  - Note: the own-scene number at 250 demos (85.3 %) differs from test 2 (81.6 %) because it
    uses the first 200 training-split scenes, not all 250 scenes.
- **Conclusion for the vision-to-action work:** data is a partial fix with diminishing
  returns. The remaining gap fits compounding error (test 5: 178 of 269 visual collisions
  were late, recoverable errors in states the expert never visited). The fix to test next
  is visual DAgger, compared at an equal sample budget against the 500- and 1000-demo BC
  from this table.

**Caveats.**
- Dev scenes, not the locked visual test set (seeds 60000+). At 200 scenes, the 95 %
  binomial interval on one success rate is about ±7 points; the 500 vs 1000 difference is
  not established.
- Fixed epochs from `configs/bc.yaml` at every size, so larger sets also get more gradient
  steps. Sizes were not tuned separately.
- Training seeds vary initialisation and the validation split only; the subsets are nested.

---

## Test 4: observation ceiling

**Question.** Does a better observation lift BC towards the expert?

**Setup** (`diagnose_scaling_ceiling.py --test ceiling` and `--test ceiling_expert_input`):
- Same MLP (hidden 256), same recipe, same 200 lidar demos.
- The demo states were re-created by replaying the saved actions. This is exact: the
  replayed 32-ray observations equal the saved ones bit for bit.
- Only the observation changes. Evaluation is the same 200 lidar-task scenes as test 3.
- The visual task uses the 250 visual demos and the 200 `expert_dev200` scenes.

Observations tried:
- `lidar32`: the standard input, 32 rays 11.25° apart + goal (35-D).
- `lidar128`: 128 rays 2.8° apart (131-D). The lidar is computed from exact simulator
  geometry, so this is an almost loss-free egocentric view of every obstacle within 5 units.
- `privileged` (sorted): exact geometry. The goal vector and distance, then for every
  obstacle, sorted by surface distance, its relative position, radius and surface distance
  (35-D on lidar, 23-D on visual).
- `expert_input`: the expert's own input. Absolute robot, goal and obstacle (x, y, r) in
  fixed index order (28-D / 19-D).
  - **Added after the sorted version scored below lidar**, to check whether the sorting
    (the input jumps when two obstacles swap order) was the cause. Reported as a follow-up,
    not as a pre-planned arm.

| Task | Observation | Success (3 seeds) | Per seed | Best val MSE (per seed) |
|---|---|---|---|---|
| Lidar task (expert 99.0 %) | lidar32 (current) | 53.8 ± 1.3 % | 52.0, 55.0, 54.5 | 0.018, 0.012, 0.017 |
| | **lidar128** | **56.8 ± 1.9 %** | 59.5, 55.5, 55.5 | 0.019, 0.013, 0.015 |
| | privileged, sorted | 34.2 ± 0.8 % | 34.5, 35.0, 33.0 | 0.022, 0.023, 0.026 |
| | expert input, fixed order | 33.3 ± 0.9 % | 32.0, 34.0, 34.0 | 0.026, 0.024, 0.029 |
| Visual task (expert 100 %) | image, CNN BC (current) | 54.8 % | dev number from test 5 | — |
| | privileged, sorted (MLP) | 37.5 ± 1.1 % | 36.0, 38.0, 38.5 | 0.006, 0.006, 0.007 |
| | expert input, fixed order (MLP) | 24.5 ± 1.2 % | 26.0, 24.5, 23.0 | 0.009, 0.008, 0.011 |

**Reading.**
- **Finer lidar helps only a little.** 128 rays give +3.0 points over 32 rays (56.8 vs
  53.8 %, higher in 2 of 3 seeds). So the gaps between the 32 rays cost a few points at most.
- **Exact geometry as a list of objects makes BC worse, not better.** Both encodings score
  20–30 points below lidar on the lidar task, and 17–30 points below the CNN on the visual
  task. They also reach *higher* validation MSE. With 200–250 demos, an MLP learns the
  expert's mapping less well from an object list than from an egocentric range scan or an
  image, even though the object list contains all the information the expert uses.
  - The sorted encoding has jumps; the fixed-order encoding is not invariant to obstacle
    order. Both make the function harder to learn.
  - The lidar scan and the image are local and smooth, and have the same layout for every
    obstacle count. That is a better inductive bias.
- **So this test does not show an observation-information bottleneck.** The obvious
  observations either help a little (lidar128) or hurt (object lists). Whether an
  architecture built for object lists would do better was not tested. Examples are a
  permutation-invariant set encoder (DeepSets or attention) or a bigger network.
- Together with tests 3 and 5: the remaining gap is not mainly about what the policy can
  see. It is about the states it reaches in closed loop.

---

## Test 6 (visual): does a wider expert safety margin help BC?

**Question.** The VO expert keeps only a 0.05-unit safety margin (`src/expert.py`), about
0.4 px in the 84×84 image, so it skims obstacles. Test 5 found BC's latest recoverable point
is a median 2 steps before impact. Does a teacher that keeps more room make BC better?

**Setup** (`scripts/diagnose_margin.py expert-check | collect | train | evaluate`):
- New flag `--safety-margin` in `scripts/collect_expert_data.py`. The default (0.05) is
  unchanged, so all existing data and results stand. The margin is saved in the manifest.
  Unit test: the chosen action keeps the margin whenever a safe candidate exists
  (`tests/test_expert.py`).
- Margins 0.05 (existing data and runs), 0.1, 0.2, 0.3. Three new margins, to save time.
- 250 visual demos per margin, collected from the same seeds (1000+), so only the margin
  differs. The 0.05 arm is `data/expert_scaling1000_n250` and `runs/visual_scaling/n250_s*`.
- Unchanged `train_bc` with `configs/bc.yaml`, seeds 42/43/44. Runs in `runs/margin/`.
- Evaluation on the 200 `expert_dev200` scenes. Collisions are always judged with the real
  robot radius, so the task does not change.
- Results: `runs/diagnostics/margin/{expert_check,bc_results}.json`.

**Step 1: the expert alone on the 200 dev scenes**

| Margin | Expert success | Collision | Timeout | Median closest gap | Mean steps (success) | Episodes with a step where no candidate is safe |
|---|---|---|---|---|---|---|
| 0.05 (current) | 100 % | 0 % | 0 % | 0.062 | 84.2 | 2 |
| 0.1 | 99.5 % | 0 % | 0.5 % | 0.107 | 84.5 | 5 |
| 0.2 | 95.0 % | 2.5 % | 2.5 % | 0.204 | 85.2 | 9 |
| 0.3 | 91.0 % | 3.0 % | 6.0 % | 0.303 | 85.6 | 12 |

- A bigger margin keeps the expert further from obstacles at almost no path cost (+1.4 steps).
- At 0.2 and 0.3 the expert starts to fail in tight gaps where no move clears the margin.
  By the plan's rule ("discard margins where the expert falls clearly below 100 %") these two
  would be dropped. They were kept on purpose and are reported with their expert ceiling.
  Both ceilings (91–95 %) are still far above BC.
- Note: the 200 dev scenes are the ones the 0.05 expert solved during collection, which
  slightly favours the 0.05 expert in this table.
- Collection (only successes are kept): 0.1 needed 266 attempts, 0.2 needed 259 and 0.3
  needed 255 for 250 demos. Median per-demo closest gap: 0.107 / 0.121 / 0.206 / 0.304 for
  0.05 / 0.1 / 0.2 / 0.3, so the margin really changed the demos (except 0.05 → 0.1 on these
  scenes).

**Step 2: BC trained on each margin's demos (250 demos, 200 dev scenes, 3 seeds)**

| Demo margin | Expert ceiling | BC success | Per seed | Collision | Timeout | Mean steps (success) | Median closest gap (BC successes) |
|---|---|---|---|---|---|---|---|
| 0.05 (current) | 100 % | 54.8 ± 1.3 % | 56.0, 53.0, 55.5 | 44.8 % | 0.3 % | 84.2 | 0.256 |
| 0.1 | 99.5 % | 55.0 ± 0.8 % | 55.0, 56.0, 54.0 | 43.3 % | 1.7 % | 84.6 | 0.299 |
| 0.2 | 95.0 % | 58.8 ± 1.3 % | 59.5, 57.0, 60.0 | 38.7 % | 2.5 % | 84.6 | 0.278 |
| **0.3** | 91.0 % | **59.3 ± 1.0 %** | 58.0, 59.5, 60.5 | 39.3 % | 1.3 % | 85.3 | 0.331 |

Same-scene controls from test 3 (visual), margin 0.05: 500 demos 62.5 %, 1000 demos 64.5 %.

**Step 3: failure analysis on margin 0.3** (`diagnose_failures.py --task visual --runs
'runs/margin/m0p30_s{seed}' --expert-margin 0.3 --out-name visual_m0p30`; same 600 dev
episodes as test 5)

| | Margin 0.05 (test 5) | Margin 0.3 |
|---|---|---|
| Successes / collisions / timeouts | 329 / 269 / 2 | 356 / 236 / 8 |
| Labels: compounding / averaging / not_seen / other | 178 / 24 / 0 / 67 | 112 / 43 / 0 / 81 |
| Expert recovers from 10 steps back | 265 | 188 |
| Expert recovers from 1 step back | 119 | 7 |
| Median latest recoverable point | 2 steps | 4 steps |
| Not recoverable at any point on BC's path | 0 | 34 |
| BC error vs expert labels: expert path near obstacles → own path, last 10 | 0.123 → 0.377 | 0.279 → 0.474 |

Important: in this table the takeover and labelling expert is the **0.3-margin expert**, the
teacher of these policies. That expert is itself worse at tight recoveries (it fails 9 % of
scenes alone). So "recoverable" and the error columns are measured against a different
reference than in test 5 and are **not directly comparable**. The "4 steps" result partly
reflects the more cautious takeover expert, not only BC leaving more room.

**Reading.**
- **A wider margin helps a little: about +4 points** (54.8 → 58.8 / 59.3 % at 0.2 / 0.3;
  collisions 44.8 → 38.7–39.3 %). It is consistent across seeds: every 0.2/0.3 seed beats
  every 0.05 seed. Margin 0.1 changes nothing, which fits its demos barely changing.
- **It is worth less than more data.** Doubling the demos at margin 0.05 gives 62.5 %.
  The margin gain (+4.5) is about half of that (+7.7), and it costs the teacher 5–9 points
  of its own success.
- **The gain flattens between 0.2 and 0.3.** The expert gets worse as fast as BC gets
  better, so pushing the margin further is unlikely to help.
- **It does not remove compounding error.** With margin 0.3, 236 of 600 episodes still end
  in a collision, and 188 of those were recoverable 10 steps before impact. A safer teacher
  gives BC a little more room, but BC still drifts into states the demos do not cover.
- **Caveat:** this changes the teacher, not only the learner. A BC gain here is partly "BC
  copies a more cautious driver", not only "BC imitates better". Path length barely changed
  (+1 step), so the gain is not paid for with much longer paths.
- **Possible follow-up (not run):** combine margin 0.2 with DAgger or with noise injection
  during demo collection, to see whether the gains add up.

---

## Test 7 (visual): fast visual DAgger on top of the 1000-demo BC

**Question.** Tests 3, 5 and 6 point to compounding error. Does DAgger, which labels the
states the learner itself visits, lift visual BC above its data plateau?

**Setup** (`scripts/visual_dagger.py run --seed S`, then `summarise`). Time budget: 1.5 h,
so this is a fine-tuning version, not the textbook retrain-from-scratch DAgger.
- **Start:** the best existing visual BC, `runs/visual_scaling/n1000_s{42,43,44}`
  (1000 demos, margin 0.05, 64.5 % on dev). It was chosen over the 250-demo BC to get the
  highest final accuracy. Consequence: the planned equal-budget comparison (250 demos +
  250 rollouts vs BC-500) was **not** run. The comparison here is against BC-1000.
- **Teacher:** the default VO expert (margin 0.05), the same teacher as the demos. Margin
  0.2/0.3 labels were not used, because they would conflict with the 0.05 demos and test 6
  showed only a small margin gain.
- **Each round:** 250 learner rollouts on CPU. Scene seeds are 30000 + 1000·(seed−42) +
  250·(round−1) + i, a new band disjoint from demos 1000+, sweep 7000+, GAIL 20000–27999,
  dev 40000+ and test 60000+. The expert labels every visited state and the episodes are added
  to the aggregate (1000 demos + all rollouts so far). Then the previous checkpoint is
  fine-tuned for 10 epochs on the whole aggregate on MPS, with the `bc.yaml` settings (AdamW
  lr 3e-4, wd 1e-5, batch 64, grad clip 1.0, 20 % episode-level validation split, split seed
  2026). The checkpoint with the lowest validation MSE is kept; epoch 0 is the unchanged
  previous policy. Finally, evaluation on the 200 `expert_dev200` scenes.
- 3 rounds, seeds 42/43/44 in parallel; 52 min in total. The locked test set was not used.
- **Note:** DAgger fine-tunes; all BC baselines were trained from scratch.
- Results: `runs/diagnostics/visual_dagger/{seed42,seed43,seed44,summary}.json`, checkpoints
  in `runs/visual_dagger/s{seed}_r{round}/`, rollout data in `data/visual_dagger_s{seed}/`.

| Policy | Episodes (demos + rollouts) | Expert-labelled frames | Dev success (3 seeds) | Per seed | Dev collision | Best fine-tune epoch per seed |
|---|---|---|---|---|---|---|
| BC-500 (test 3, from scratch) | 500 | 42,046 | 62.5 ± 1.2 % | 62.5, 64.0, 61.0 | 36.8 % | — |
| BC-1000 (start, from scratch) | 1000 | 84,022 | 64.5 ± 1.8 % | 65.5, 66.0, 62.0 | 35.3 % | — |
| Control: BC-1000 fine-tuned 10 epochs on demos only, selected epoch | 1000 | 84,022 | 66.5 ± 1.1 % | 65.5, 66.0, 68.0 | 33.0 % | 1, **0**, 1 |
| Control, last epoch (10) | 1000 | 84,022 | 65.5 ± 2.9 % | 66.5, 68.5, 61.5 | 34.3 % | — |
| **DAgger round 1** | 1250 | 101,528 (+17,506) | **68.2 ± 0.6 %** | 67.5, 68.0, 69.0 | 31.5 % | 10, 2, 1 |
| DAgger round 2 | 1500 | 119,548 (+18,020) | 66.2 ± 1.9 % | 67.0, 68.0, 63.5 | 33.7 % | 1, **0**, 1 |
| DAgger round 3 | 1750 | 137,981 (+18,434) | 66.7 ± 2.5 % | 67.0, 69.5, 63.5 | 33.3 % | **0**, 7, **0** |

Rollout outcomes are for the policy
that collected them. Learner success on its own rollout scenes was 69.3 % in round 1 (BC-1000),
72.8 % in round 2 and 76.0 % in round 3.

**Fine-tune-only control** (`scripts/visual_dagger.py control --seed S`; results in
`runs/diagnostics/visual_dagger/control_seed*.json`). Same start, same 10 epochs, same
recipe and validation-MSE selection, but trained on the 1000 demos only, with no learner
states. Both the selected and the last checkpoint were evaluated on the same 200 dev scenes.

**Reading.**
- **Most of round 1's gain is from extra fine-tuning, not from the DAgger data.**
  - BC-1000 → control: +2.0 points (64.5 → 66.5 %).
  - Control → DAgger round 1: +1.7 points (66.5 → 68.2 %).
  - Per seed, DAgger beats the control by +2.0, +2.0 and +1.0. The direction is consistent,
    but the gap is small and inside the ±7-point interval of a 200-scene rate.
  - Seed 44's large DAgger gain (+7.0) is almost all fine-tuning: the control alone gives
    +6.0 on that seed (62.0 → 68.0 %), after one epoch.
- **Dev success swings a lot between nearby checkpoints.** With validation MSE almost flat
  (0.0041–0.0046), seed 44 moves from 68.0 % (epoch 1) to 61.5 % (epoch 10). The spread over
  3 seeds therefore understates checkpoint-to-checkpoint noise of ±3–6 points. Small
  differences (< ~4 points) between visual policies in this document should be read with that
  in mind.
- **Rounds 2 and 3 add nothing on dev** (66.2 / 66.7 %), though success on the learner's own
  rollout scenes keeps rising (69 → 73 → 76 %). In 3 of the 6 later fine-tunes the lowest
  validation MSE was at epoch 0, so the "new" policy is just the previous one. Validation MSE
  does not track closed-loop success; the control shows the same (selected 66.5 % vs last
  65.5 %, with seeds moving in opposite directions).
- **What this means for the diagnosis:** in this fast fine-tuning form, DAgger gives at most
  a small gain (≈ +1–2 points) over equally fine-tuned BC. That is similar to the lidar DAgger
  result (+3.5 pooled, Part 10). It does not contradict compounding error as the main cause
  (tests 2, 5): 250–750 rollouts with 10-epoch fine-tunes on an aggregate that is still 70–80 %
  expert demos is a weak dose of on-policy data. It does show that a cheap DAgger is not
  enough to close the 30-point gap.

**Caveats.**
- The fine-tune-only control was run afterwards (above). DAgger's margin over it (+1.7) is
  not statistically established with 3 seeds × 200 scenes.
- The start was BC-1000, not BC-250, so the equal-budget comparison planned at 500/1000
  episodes was not done.
- Dev scenes only (200; ±7-point 95 % interval on one rate). The round-1 gain is consistent
  across the 3 seeds; the round 2/3 differences are within noise.
- Fine-tuning plus validation-MSE selection is not textbook DAgger (retrain from scratch each
  round). Better options to try: select on a small set of closed-loop dev rollouts, or use a
  fixed number of epochs.

---

## Overall conclusion (all five tests)

| Candidate cause | Test | Verdict |
|---|---|---|
| Pipeline bug | 1 | **Ruled out**: training and evaluation inputs and labels are bit-identical |
| Too little capacity | 2 | **Ruled out**: 1–5-demo sets are usually reproduced exactly |
| Obstacle not seen | 5 | **Ruled out**: the struck obstacle was visible in every final step (lidar) |
| Mode averaging (MSE) | 5, Part 11 | **Minor**: 9–12 % of collisions; the classifier head did not help significantly |
| Too little data | 3, 3 (visual) | **Partial**: lidar +4–5 points per doubling, 4× data still 36 points below the expert; visual 54.8 → 62.5 → 64.5 % at 2× / 4× data, still 35.5 points below |
| Expert skims obstacles (0.05 margin) | 6 | **Minor**: margin 0.2–0.3 gives +4 points (54.8 → 59.3 %), less than doubling the data; compounding error remains |
| Observation quality | 4 | **Minor**: 128 rays give +3 points; exact object-list inputs are worse for an MLP |
| **Compounding error (covariate shift)** | 2, 5, 7 | **Main cause**: BC solves only 52.8 % of its *own training scenes*; 58–66 % of collisions are late, recoverable errors in states the expert never visited; the expert recovers from 10 steps before impact in 93–99 % of them |

**For the report, in one sentence:** BC learns the expert's actions well on the expert's
own states, but small errors take it into states the demonstrations never covered, and
there it fails to steer away in the last one or two steps. This is a coverage problem,
not a bug, capacity, loss-function or sensing problem, and more expert data alone fixes it
only slowly.

**Natural next experiments (not run):**
1. Visual DAgger follow-ups (test 7 ran the fast version and its fine-tune control): a stronger dose (more rollouts, more weight on learner states, retraining from scratch), checkpoint selection on closed-loop rollouts instead of validation MSE, and the equal-budget run from the 250-demo BC.
2. Lidar DAgger with a larger on-policy budget, e.g. 4–8× the current 200 rollouts, compared at
   equal total samples against the 400/800-demo BC from test 3.
3. DART-style noise injection while collecting the expert's demonstrations.
4. A permutation-invariant encoder over the object list, to make test 4's privileged arm
   a fair ceiling.

**Extra caveats for tests 3 and 4:**
- They use 200 non-test scenes (dev + sweep at 8 obstacles), not the locked test set.
  At 200 scenes, the 95 % binomial interval on a single success rate is about ±7 points.
  Differences of ~3 points (lidar128 vs lidar32) are therefore suggestive, not established.
- The subsets in test 3 are nested (the first n demos). Training seeds vary only the
  initialisation and the validation split.

---

## Other work done on 2026-12-12 (for the report's history section)

- **Part 11 (BC action head).** Classifier head, soft labels and benchmarks. See `RESULTS.md` §6.
- **Folder cleanup.**
  - Outdated and duplicate files were moved to `~/Desktop/research_archive_2026-10-10/2026-12-12_cleanup/`;
    its `ARCHIVE_MANIFEST.md` says why each was moved.
  - The earlier projects were arranged in `research/journey/`.
- **New talk.** `research/slides/research_talk.tex` (Beamer, 22 frames, current numbers
  only) and `SPEAKER_NOTES.md`. It does not yet include these diagnostic results.
