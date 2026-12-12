# Interview Q&A — Entry 1 (CBF safety layer) and Entry 2 (IL comparison)

Questions grouped by topic, from fundamentals to project-specific to curveballs.

- **★** marks questions you are most likely to get.
- Answers are short enough to say aloud; extend them only if asked.
- All numbers are from the generated results files.

---

## Entry 1: the 60-second pitch

> "I built a navigation system where a robot sees only a camera image and drives using a
> policy learned from expert demonstrations: behaviour cloning, and an RL-trained
> adversarial imitation policy. Learned policies collide a lot. My BC policy hit
> obstacles in 42 % of test episodes. So I wrapped them in a **discrete-time Control
> Barrier Function safety filter**: a tiny quadratic program that minimally changes the
> policy's action so the robot provably stays out of obstacles.
>
> The interesting part is that the filter doesn't get the obstacle geometry for free. A
> **learned detector reads the same image** and outputs obstacle circles, which become the
> CBF constraints. Detection error breaks naive safety, so I **measured the detector's
> error bound on validation data** and inflated the constraints by it. That has a formal
> robustness argument behind it.
>
> Result, on 200 locked test scenes × 3 training seeds: collisions fell from **42 % to 0 %**
> with true geometry, and to **0.2 %** from pixels. It also works with **moving obstacles**,
> and the whole loop runs at about **90 Hz**. Along the way I found and fixed several cases
> where the theory and the simulator disagreed, and those are some of my favourite parts
> of the project."

---

# ENTRY 1 — Visual IL with a CBF safety layer

## A. Fundamentals

**★ Q1. What is a Control Barrier Function?**
A function h(x) that is ≥ 0 exactly on the safe set. If at every state you can choose an
input that keeps h from decreasing too fast, the safe set is *forward invariant*: start safe,
stay safe. A Control Lyapunov Function drives you *to* a goal set; a CBF keeps you *in* a safe
set.

**Q2. What does "forward invariant" mean?**
If the state starts in the set, it stays in the set for all future time under the controller.
That is the formal meaning of "never collides".

**★ Q3. What is a CBF-QP?**
A safety filter. Each step it solves `min ‖u − u_nom‖²` subject to linear CBF constraints:
the action closest to what the policy wanted that still keeps every barrier valid. If the
policy's action is already safe, it passes through unchanged.

**Q4. What is a QP and why is it convenient here?**
A quadratic objective with linear constraints. It is convex, so there is one global
optimum, found quickly. My decision variable is a 2-D velocity, so I solve it exactly in
about 0.4 ms.

**Q5. What is a class-K function, and where is it in your setup?**
A continuous, strictly increasing function with α(0) = 0. In continuous time the condition is
ḣ ≥ −α(h). My discrete version uses the linear choice, h(k+1) − h(k) ≥ −γ·h(k).

**★ Q6. Continuous-time vs discrete-time CBF: why did you use discrete?**
The continuous condition only guarantees safety as dt → 0. My system takes 0.15 s Euler
steps, so a continuous-time CBF can still step into an obstacle between checks. I enforce
h(k+1) ≥ (1−γ)h(k) directly, which matches the real update.

**Q7. What is relative degree, and what is yours?**
How many times you must differentiate h before the input u appears. For a single integrator
(the input is velocity), u appears in the first derivative: relative degree 1. For a double
integrator or unicycle, a position barrier has relative degree 2, and you need a High-Order
CBF (or an exponential CBF).

**Q8. CBF vs MPC?**
- **MPC** optimises over a horizon: better at avoiding deadlocks, but heavier and with
  nonconvex obstacle constraints.
- **The CBF-QP** is one-step and myopic: tiny, fast, with a clean invariance proof.
- **They combine:** MPC-CBF uses DT-CBF constraints inside MPC.
- **Myopia** is why my filtered robot sometimes stops.

**Q9. Why not just add a collision penalty to the RL reward?**
That gives soft, statistical safety. The policy may still collide if it pays off, and nothing
certifies it. A filter gives a per-step guarantee under stated assumptions, works with any
policy without retraining, and only intervenes when needed.

## B. Your design choices

**★ Q10. Derive your constraint.**
- **Relative position:** d = p − c. One step gives d' = d + (u − v)dt.
- **Barrier:** h = ‖d‖ − ρ is convex, so h(d') ≥ h(d) + n·(u − v)dt, with n = d/‖d‖.
- **Enforcing** n·(u − v)dt ≥ −γh therefore guarantees h(d') ≥ (1−γ)h.
- The constraint is linear in u and **exact**: the tangent of a convex function is a lower
  bound, so nothing is approximated.

**Q11. Why a distance barrier instead of squared distance?**
- Distance is convex, so the tangent bound is valid.
- Its gradient has unit norm, which keeps the constraints well conditioned.
- It is in metres, so a perception margin just adds on.
- Squared distance also works, but mixes units and scales badly with distance.

**Q12. What does γ do? Why 0.5?**
γ ∈ (0, 1] is the largest fraction of clearance you may lose per step. γ = 1 allows reaching
the boundary in one step; a small γ brakes early and conservatively. 0.5 means "lose at most
half the gap per step". It was fixed in advance, not tuned on test data. A γ sweep is a
natural extension.

**★ Q13. Why model the speed limit as a polygon?**
- ‖u‖ ≤ 1 is a disc, which would make the problem a QCQP.
- More importantly, the environment clips speed by magnitude. If my output were slightly
  outside the disc, the env would rescale it and *silently void the guarantee*.
- The 32-gon inscribed in the disc is linear, costs at most 0.5 % of speed, and the env can
  never change the filtered action.

**Q14. Why are walls constraints and not just clipping?**
Clipping is a projection onto the arena. Projecting a point can move it *closer* to an
obstacle inside the arena, so a safe action could become unsafe after the env clips it. With
walls as constraints, clipping never activates.

**Q15. How do you solve the QP? Why not OSQP?**
- **Exact enumeration.** For a strictly convex 2-D QP, the optimum is the target itself, a
  projection onto one constraint line, or the intersection of two. I evaluate all candidates
  vectorised and take the closest feasible one.
- **Why not OSQP:** OSQP has a ~1e-4 tolerance that could itself violate a "provable"
  constraint. Mine has none.
- **Checks:** OSQP and a brute-force grid search are used only in the tests, as cross-checks.

**★ Q16. Can the QP be infeasible? What then?**
- **Static obstacles:** never. If the robot is in the safe set, u = 0 satisfies every
  constraint (proved).
- **Moving obstacles:** yes. An obstacle can drive into a robot pinned against a wall, and no
  bounded-speed controller can escape.
- **Then:** I relax all obstacle rows by the smallest common slack (found by bisection),
  keep walls and speed hard, log the step, and claim nothing for it. Relaxed steps were about
  0.1 % with true geometry and about 1 % from pixels at speed 0.5.

**Q17. What is the 1 mm buffer for?**
- A policy that keeps pushing into an obstacle makes h decay geometrically, (1−γ)^k·h₀.
- After about 25 steps h is below float32 resolution of the position (~1e-6), and rounding
  alone registers a contact.
- A 1 mm buffer is physically negligible but far above that resolution.
- A closed-loop test found this; the unit tests didn't.

**Q18. What happens when the robot is already inside the inflated region (h < 0)?**
Recovery mode: the constraint becomes h(k+1) ≥ 0, "get back to safety within one step". This
happens with perception, when the estimated obstacle suddenly appears bigger or closer.

## C. Guarantees and their limits

**★ Q19. What exactly do you guarantee?**
1. **True geometry, feasible QP:** h(k+1) ≥ (1−γ)h(k) for every obstacle, hence forward
   invariance.
2. **Static obstacles:** the QP is always feasible, so (1) holds unconditionally.
3. **Bounded perception error** (‖ĉ − c‖ + |r̂ − r| ≤ ε_p, ‖v̂ − v‖ ≤ ε_v): with margin
   ε_p + ε_v·dt, the *true* next state is collision-free. This follows from the triangle
   inequality.

**★ Q20. What do you NOT guarantee?**
- missed detections (recall 99.5 %);
- errors above ε (ε is a 99th percentile, so the guarantee is high-confidence, not worst-case);
- relaxed steps;
- reaching the goal (liveness);
- model mismatch on real hardware.

**Q21. How did you verify the theorem in practice?**
A metric: "collisions without relaxation", i.e. collisions in episodes where every QP was
feasible. Theory says it must be 0 with true geometry, and it is 0 in every true-geometry row
of the 24,000-episode benchmark. Unit tests also check the DT-CBF inequality numerically on
2,000 random scenes, static and moving.

**★ Q22. Tell me about a time your guarantee failed.**
- **Symptom:** with moving obstacles and true geometry, 17 episodes collided even though every
  QP was feasible, which is impossible by my proposition.
- **Diagnosis:** I traced 8 cases, and every one collided on a step where an obstacle bounced
  off a wall. The simulator clamps the obstacle's position there, so it moved less than v·dt
  and ended up closer than my model predicted.
- **Fix:** I gave the filter the exact one-step obstacle motion including the clamp. All 17
  collisions were resolved, and two regression tests guard it.
- **Lesson:** when a guarantee fails, compare the proof's model with the simulator's real
  update rule.

## D. Perception

**★ Q23. Why a learned detector? Thresholding red pixels would work.**
In this renderer, yes. The detector stands in for real perception. The contribution is the
*pipeline*: a learned estimate with a measured error turned into a margin in a robust CBF.
That transfers to a real camera; thresholding doesn't.

**Q24. Describe the detector.**
- CenterNet-style, fully convolutional, 0.17M parameters.
- On a 42×42 grid it predicts a centre heatmap, a sub-cell offset and a radius.
- Peaks (3×3 max-pool) are decoded to [x, y, r].
- Loss: focal loss on the heatmap, L1 on offset and radius.
- Trained on 20k simulator-labelled images.

**Q25. Any data decisions that mattered?**
- **Robot near obstacles:** half the images put the robot within 0.4 of an obstacle, because
  the robot sprite partially hides obstacles exactly when the constraint is active.
- **Overlap:** in 30 % of images the obstacles are shuffled to overlap, as moving obstacles do.
- **No flip augmentation:** with a stride-2 grid it would have corrupted the offset labels. I
  caught that before training and added an encode → decode round-trip test.

**Q26. How accurate is it, and what limits it?**
- Precision 100 %, recall 99.5 %, mean centre error 0.053.
- The renderer snaps shapes to pixels (1 px = 0.12), so roughly 0.06 is the information floor:
  the detector is near the limit of what the image contains.

**★ Q27. How did you choose the margin? Is it valid?**
- ε_p = 0.153: the 99th percentile of (centre + radius) error on a **validation** split.
- Evaluated once on **test**: it held for 98.9 % of detections.
- This is the empirical-quantile idea behind split conformal prediction. A formal conformal
  bound is the natural upgrade.

**Q28. How do you get velocities?**
- A tracker with gated nearest-neighbour association, and a least-squares slope over the last
  6 positions.
- Error: mean 0.11, 99th percentile 0.68. The tail is from new tracks, which start at v = 0
  because one frame shows no motion.
- The margin adds ε_v·dt, giving a total of 0.256.

**Q29. Where does the robot's own position come from?**
From the simulator, acting as odometry. That is a stated assumption. A real system would
estimate it, and its error would add to the margin.

## E. Results

**★ Q30. Headline numbers?**

| Filter (visual BC, static) | Collision |
|---|---|
| None | 42 % |
| CBF, true geometry | 0 % |
| CBF, pixels, no margin | 35 % |
| CBF, pixels + margin | 0.2 % |

- **Moving obstacles at 0.5:** collisions 66 % → 7 %.
- **Latency:** about 11 ms per step (90 Hz).
- **Significance:** p < 1e-40 on paired McNemar tests for the true-geometry and pixels + margin
  filters (without the margin the reductions are smaller, p between 3e-5 and 1e-24).

**★ Q31. Why does pixels-without-margin barely help?**
The DT-CBF lets the robot approach the *estimated* edge arbitrarily closely, so any
underestimate becomes a contact. Accuracy isn't safety; a calibrated bound is.

**Q32. Why do timeouts increase?**
Safety vs liveness. The filter removes the unsafe component of the action, and the robot can
stop in front of an obstacle (a deadlock). BC timeouts went from 0.7 % to 5–10 %.

**★ Q33. Doesn't go-to-goal + CBF matching BC + CBF undermine the project?**
It clarifies the claim. On this sparse, fixed-endpoint task a reactive filter is enough, so the
value shown is that the filter is policy-agnostic and certifiable. Showing that learning adds
value on top needs harder layouts. I report it because the stronger claim wouldn't survive
scrutiny.

**Q34. Why do moving obstacles still cause collisions with true geometry?**
Only on infeasible steps, where the robot is trapped. "Collisions without relaxation" is 0, so
the theorem holds exactly where its assumptions hold.

**Q35. Why is BC's 42 % collision rate so high?**
- compounding error;
- MSE averaging of left/right avoidance modes into the obstacle;
- an expert that grazes obstacles with a 0.05 margin using exact geometry;
- a single frame with 0.12 / px resolution;
- only 250 demos.

It's typical of plain BC, and it's why the filter is needed.

**Q36. How do you know the differences are real?**
- Identical locked 200 scenes for every row, never used for tuning.
- 3 training seeds.
- Paired exact McNemar tests (the right test for paired binary outcomes) and Wilson
  intervals.

## F. Curveballs

**Q37. How would this change on a real robot?**
- **Dynamics:** unicycle or double integrator, which needs a High-Order CBF.
- **Camera:** a perspective camera with depth estimation, which means larger and correlated
  errors, so a conformal or covariance-based margin.
- **Robot state:** odometry error.
- **Timing:** actuation latency (constrain against the predicted state at actuation time).

**Q38. What if obstacles are non-convex?**
- Decompose them into convex pieces (one barrier each).
- Or use a signed-distance-field barrier, accepting that the tangent bound no longer holds
  globally. That needs smaller steps or a different sufficient condition.

**Q39. Could you learn the barrier itself?**
Yes, neural CBFs, trained so the CBF conditions hold on sampled states. Useful when the safe set
is hard to write down. The cost is that the guarantee then depends on verifying the network.

**Q40. Can the filter hurt a good policy?**
It only changes actions that violate constraints, so the cost is minimal-norm changes and some
lost progress (timeouts), not lost safety. A conservative γ or a large margin increases the cost.

**Q41. What would you do next?**
- High-Order CBF for unicycle dynamics;
- conformal margins;
- MPC-CBF for liveness;
- training the policy with the filter in the loop;
- harder layouts;
- sim-to-real.

---

# ENTRY 2 — Comparative study of imitation-learning algorithms

## G. Fundamentals

**★ Q42. What is imitation learning, and the main families?**
Learning a policy from expert demonstrations instead of a hand-designed reward.
- **BC:** supervised copying.
- **DAgger:** interactive, the expert labels the learner's own states.
- **Adversarial IL (GAIL):** match the expert's state–action distribution via a discriminator
  and RL.
- **Inverse RL (AIRL, MaxEnt IRL):** recover the reward, then optimise it.

**★ Q43. Why does BC suffer from compounding errors?**
It trains only on expert states. A small mistake leads to a state never seen in training, where
mistakes are bigger, and errors accumulate. In theory the error grows quadratically with the
horizon, versus linearly for DAgger (Ross et al. 2011).

**Q44. How does DAgger fix that?**
Roll out the learner, have the expert label *the states the learner actually visits*, aggregate
with the existing data, retrain, and repeat. The training distribution converges toward the
learner's own state distribution. It needs an expert you can query.

**★ Q45. How does GAIL work?**
- **Discriminator D(s, a):** tries to separate expert from policy pairs.
- **Policy:** trained with RL (PPO here) on a reward from D: high when its actions look
  expert-like.
- **The game:** at equilibrium the policy's occupancy measure matches the expert's. It is the
  GAN idea with RL as the generator.

**Q46. What is PPO, briefly?**
- An on-policy policy-gradient method.
- It collects rollouts, estimates advantages (GAE), and updates the policy with a clipped
  probability ratio so one update can't move it too far.
- I also stop each update early when the KL divergence exceeds a target.

**★ Q47. How is AIRL different from GAIL?**
- The discriminator has a structured form, D = exp(f) / (exp(f) + π(a|s)) with
  f = g(s) + γh(s') − h(s).
- g(s) is a state-only reward and h a shaping term, so g is a *recovered reward*, which is
  inverse RL.
- In principle that reward transfers to new dynamics; GAIL's discriminator doesn't give you a
  reusable reward.

**Q48. What is the occupancy measure?**
The distribution over (state, action) pairs that a policy visits. GAIL minimises a divergence
(Jensen–Shannon) between the policy's and the expert's.

## H. Study design

**★ Q49. Why did you redo the comparison?**
- No learner beat a no-avoidance baseline.
- The density test truncated the input, so the policy couldn't see most obstacles.
- GAIL had no RL step and the "IRL" wasn't inverse RL.
- One seed, with different test scenes per method.
- Stale numbers.

**★ Q50. How did you make the task meaningful?**
- Random start and goal (≥ 6 apart), so straight lines fail.
- A lidar observation that sees every obstacle.
- The training density picked from measurements: at 8 obstacles, expert 97 % vs straight-line
  32 %.

**Q51. Why lidar instead of images?**
- It sees any number of obstacles with a fixed-size input, which makes density shift testable.
- Training is cheap enough for 3 seeds and many retries of GAIL/AIRL.
- Image-based BC and GAIL are covered in the summer project.

**Q52. Describe your evaluation protocol.**
- 200 demos;
- 100 dev scenes for every choice;
- a 200-scene **locked test set evaluated once**;
- a density sweep of 100 scenes per density;
- 3 training seeds;
- identical scenes for all methods;
- paired McNemar tests, pooled and per seed;
- best-on-dev and final checkpoints both reported.

**Q53. Why report both the dev-selected and the final checkpoint?**
- Reporting only the best checkpoint hides instability.
- Reporting only the final one misrepresents a legitimate selection protocol.
- For GAIL the gap is large (52 % vs 32 %), which is exactly the information an interviewer
  should see.

**Q54. Did you change the expert? How do you know it didn't affect the data?**
I vectorised it for a 10× speed-up and verified bit-identical behaviour:
- 0 / 8,251 action disagreements;
- 0 / 200 on each locked visual dataset;
- 0 / 300 on safety masks (also a unit test).

## I. The adversarial saga

**★ Q55. GAIL from scratch mostly crashed (57–86 % of rollouts per run). Why?**
Termination bias. The logit reward is mostly negative while the policy looks unlike the expert,
and with negative per-step reward the return-maximising move is to end the episode, i.e. crash.

**★ Q56. What did you try, in order?**
1. **Always-positive reward:** collisions dropped to near 0, but timeouts rose to 88 % (peak
   100 %). It's a survival bias, so the agent loiters.
2. **DAC absorbing state:** r_abs/(1−γ) amplified noise 100× (swinging between −79 and +375).
3. **BC warm start:** the policy starts at 59 % and erodes once PPO updates begin.
4. **3M steps from scratch:** GAIL climbs slowly to 17 %; AIRL stays flat.
5. **Warm start + 10× lower learning rate:** slower erosion (56 % → 42 %). Best on dev, so it
   was frozen for both methods.

All chosen on dev data; every attempt is kept with its config and logs.

**Q57. Why did the absorbing state fail when the DAC paper says it works?**
I used the closed-form absorbing value r_abs/(1−γ), which multiplies discriminator noise by 100.
DAC learns that value with an off-policy critic and replay buffer, which smooths it. A proper
off-policy DAC is on my next-steps list.

**Q58. Isn't warm-starting from BC cheating?**
No; it's standard practice (e.g. "Augmenting GAIL with BC", Jena et al. 2020). But I disclose
it, and note that the dev-selected checkpoint (iterations 20–40) is close to BC, which is why
"best GAIL ≈ BC".

**★ Q59. Why does adversarial training erode a good BC policy?**
- The reward is noisy and non-stationary: D changes every iteration.
- PPO follows that noisy gradient, and each update moves the policy toward the discriminator's
  current quirks, not toward better driving.
- Small expert data (200 demos) lets D separate the two on irrelevant details.

**Q60. Is it safe to say GAIL failed?**
It failed to beat BC in two independent setups (visual and lidar), with 3 seeds each and
several documented fixes. Say: "it didn't beat BC within this budget and these fixes", not
"GAIL doesn't work". Spectral norm, a replay-buffer discriminator and off-policy DAC weren't
tried.

## J. Results and interpretation

**★ Q61. Final numbers?**

| Policy | Test success |
|---|---|
| Expert | 95.0 % |
| Straight to goal | 33.5 % |
| BC | 52.0 % |
| DAgger | 55.5 % |
| GAIL | 52.0 % (final 31.7 %) |
| AIRL | 45.7 % (final 5.8 %) |

Every learner beats straight-to-goal by 12–22 points.

**★ Q62. Is DAgger significantly better than BC?**
- The pooled test gives +3.5 points, p = 0.0075.
- But the pooled test treats 200 scenes × 3 seeds as 600 independent pairs, which overstates
  significance.
- Per seed, it is significant in 1 of 3 (+6.5, +1.5, +2.5).
- So: a small, not robust improvement. I corrected this in my own analysis.

**Q63. Why is DAgger's gain small?**
- Each iteration adds about 800 relabelled states to 11,000 expert states.
- BC's errors here look more like capacity and partial observability (lidar vs exact
  geometry) than state-distribution drift.
- More on-policy labels don't fix a sensing limit.

**★ Q64. Why the ~40-point gap between the expert and every learner?**
An information gap. The expert plans with exact geometry 2 s ahead over 289 candidate
velocities, while learners see 32 range readings of the current moment. All methods hit the
same ceiling, so it is not an algorithm issue.

**Q65. What did the density sweep show?**
- Trained at 8 obstacles.
- From 3 to 15 obstacles: BC 84 % → 15 %, DAgger 85 % → 17 %, GAIL 84 % → 20 %; the expert
  only falls from 100 % to 78 %.
- All learners degrade alike, so DAgger's on-policy data doesn't buy robustness to *density*
  shift, which is a different kind of shift from the one DAgger targets.

**★ Q66. What did AIRL learn?**
- Its recovered reward g(s) peaks around the goal and decreases away from it, a sensible
  reward.
- The policy failed because PPO struggles to optimise a moving, noisy reward.
- So IRL learned *what* the expert wants, but not *how* to act on it.

**Q67. Why does BC win overall?**
It gets a direct, stable, dense signal: the exact expert action for each state. GAIL gets that
signal indirectly, through a second network that is itself learning, plus the cost and variance
of on-policy RL.

**Q67b. Why is BC so far below the expert? Is MSE averaging the expert's choices?**
I tested exactly that (Part 11): a classifier head that picks one of the expert's 289 candidate
velocities and so cannot average "left" and "right".
- **Lidar:** 48.7 % vs 52.0 %, no gain.
- **Visual:** 60.8 % vs 57.3 %, higher in all 3 seeds but not significant per seed; the gain grows with density.
- Hard one-hot labels overfit badly. Soft labels (σ chosen on dev scenes) were needed just to match MSE.
- So mode-averaging is at most a small part of the gap. Data, compounding error and (visually) perception matter more.

## K. Statistics

**Q68. Why McNemar?**
The outcomes are paired (same scene, two methods) and binary (success or not). McNemar uses only
the discordant pairs (one method succeeds, the other fails). An unpaired comparison would ignore
the pairing and waste power.

**Q69. Why 3 seeds? Is that enough?**
It shows the training variance (e.g. AIRL ±7 points vs BC ±0.7). It is the minimum for "mean ±
std". More seeds would tighten the conclusions, especially for DAgger's small gain.

**Q70. Why a locked test set?**
Every choice (thresholds, recipes, checkpoints) is made on dev, so the test result is an
unbiased estimate. Tuning on test would inflate the numbers.

## L. Curveballs

**Q71. What would you try to make IL beat BC?**
- **Off-policy, non-adversarial methods:** SQIL (reward 1 for expert transitions, 0 for the
  agent's) or IQ-Learn.
- **Better BC:** DART noise-injected demos, which contain recoveries, and a multimodal policy
  (mixture or diffusion) that doesn't average left/right avoidance.
- **For GAIL itself:** a KL penalty to the BC policy instead of an MSE anchor, and spectral
  norm on D.

**Q72. If you had 10× more compute, what would you run?**
- Off-policy DAC and IQ-Learn at 3+ seeds;
- a demonstration-count scaling study (10 → 1,000 demos);
- compounding-error curves along trajectories (BC vs DAgger);
- moving obstacles in the IL study.

**Q73. How do Entry 1 and Entry 2 connect?**
- Entry 2 shows learned imitation policies plateau well below the expert and still collide,
  and that more sophisticated IL doesn't fix it.
- Entry 1 takes that as given and adds a certifiable safety layer that works regardless of
  the policy's quality.
- Together: improve the policy where you can, and guarantee safety where you can't.

**Q74. What was the hardest part?**
Keeping the comparison honest while the adversarial methods kept failing: resisting tuning on
test data, reporting the final iterate as well as the best one, and correcting my own p-value.
The engineering was easier than the discipline.

---

## Quick numbers (both entries)

| Entry 1 | | Entry 2 | |
|---|---|---|---|
| BC collisions, none → CBF (true geometry) → CBF (pixels + margin) | 42 → 0 → 0.2 % | Expert / straight / BC | 95 / 33.5 / 52 % |
| Pixels, no margin | 35 % | DAgger / GAIL / AIRL | 55.5 / 52 / 45.7 % |
| Moving obstacles at 0.5 (collisions) | 66 → 7 % | GAIL / AIRL final | 31.7 / 5.8 % |
| Detector precision / recall / ε | 100 % / 99.5 % / 0.153 | DAgger significant seeds | 1 of 3 |
| ε coverage on test | 98.9 % | Density 3 → 15, BC | 84 → 15 % |
| Latency | ~11 ms (90 Hz) | Demos / test scenes | 200 / 200 |

---

# Entry 1: phrasing, pitfalls and files to have open

### Phrases that land well

- "Discrete-time CBF, because the simulator takes finite Euler steps."
- "The constraint is linear but exact: a convex barrier lies above its tangent."
- "Margin from the validation 99th percentile; coverage checked once on test."
- "Collisions without relaxation is zero: the theorem holds exactly where its assumptions
  do."
- "Safety, not liveness: the cost shows up as timeouts."
- "Policy-agnostic: the same filter wraps BC, RL and a scripted controller."

### Do NOT say

- **"It's provably safe"** without "under stated assumptions". Always add: feasibility,
  bounded perception error, no missed detections.
- **"Real-world" or "real camera"**: it's a top-down simulated render.
- **"The learned policy plus CBF beats a simple controller"**: it doesn't on this task.
- **Anything about the old Independent Study CBF figures**, in particular Figure 7, which
  was synthetic. If asked about earlier work, say: "The earlier version only filtered a
  scripted controller and I wasn't satisfied with its evaluation, so I rebuilt it
  properly. This is that version."

### Files to have open in the interview

- `docs/CBF_SAFETY_FILTER.md`: math, proofs, results.
- `runs/cbf_benchmark/trajectories.png`: the same scene with no filter, true geometry and
  pixels.
- `runs/cbf_benchmark/barrier_trace.png`: the logged h(t) along an episode.
- `runs/cbf_benchmark/cbf_benchmark.png`: collision and success bars for all modes.
- `runs/perception/detections.png`: detector output vs ground truth.
- `src/cbf_filter.py`: about 300 lines, clean enough to walk through.
