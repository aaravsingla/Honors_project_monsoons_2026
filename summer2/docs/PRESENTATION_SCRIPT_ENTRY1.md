# Presentation script — Entry 1 (about 12–15 min + questions)

Spoken-style script. **[SHOW]** = what to put on screen. Times are rough targets.
Every number is from the generated results files (see `RESULTS.md`; phrasing tips at the end of `INTERVIEW_QA.md`).

---

## 1. The problem (1.5 min)

**[SHOW]** nothing yet, or one sentence on a slide: *"Learned policies are useful but they
collide. Can we make them safe without retraining them, using only what the robot sees?"*

> "Imitation learning lets a robot learn to navigate from demonstrations, without
> hand-designing a reward. In my earlier work I trained visual policies: a CNN takes a
> camera image and outputs a velocity. The best one, behaviour cloning, reaches the goal
> in 57 % of held-out scenes, but it **collides in 42 %**. An adversarially trained RL
> policy, PPO-GAIL, collides even more once trained to the end (65 %).
>
> So the question I set myself was: can I add a safety layer that
> (1) works with *any* learned policy, without retraining it,
> (2) gives a guarantee I can actually state and check, and
> (3) runs from the *same camera image* the policy sees, not from privileged simulator
> state?
>
> The tool for this is a Control Barrier Function safety filter. The hard part is making
> its guarantee survive three realities: discrete time steps, perception error, and moving
> obstacles."

---

## 2. Setup (1 min)

**[SHOW]** one rendered 84×84 frame, or `runs/perception/detections.png`.

> "Everything is in a controlled, seeded 2-D simulator. A point robot with velocity
> control, `p ← p + u·dt` with dt = 0.15 s and a speed limit of 1, circular obstacles,
> and a top-down 84×84 RGB image as the only learner input. A Velocity-Obstacle expert with
> full geometry generates the demonstrations.
>
> Evaluation is strict from the start. A **locked set of 200 test scenes** is never used for
> training or tuning, **every method is run on the identical scenes**, there are **3 training
> seeds**, and I use paired statistical tests. The benchmark totals **24,000 episodes**."

---

## 3. System overview (1 min)

**[SHOW]** the pipeline diagram:

```
image ─► policy CNN (BC / PPO-GAIL) ─► u_nom ──────────────┐
     └─► obstacle detector ─► circles ─► tracker ─► CBF-QP ─► safe u ─► robot
```

> "Two parallel paths from the same image. The **policy** proposes an action. A **learned
> detector** finds obstacles and a **tracker** estimates their velocities; these become
> constraints in a **small quadratic program** that returns the action closest to the
> policy's proposal that is still provably safe. The policy is never modified, so the same
> filter wraps BC, RL, or even a hand-written controller."

---

## 4. The safety filter: theory, and the decisions that matter (3 min)

**[SHOW]** three equations, written live:

```
h_i(p)   = ||p − c_i|| − (r_i + R + margin)                 # safe iff h ≥ 0
n_i·(u − v_i)·dt ≥ −γ·h_i                                    # per obstacle
u*       = argmin ||u − u_nom||²   s.t. constraints, walls, speed
```

> "A barrier function h is positive when the robot is clear of an obstacle. The filter
> forces h to shrink by at most a fraction γ per step, so it can approach zero but never
> cross it. I used γ = 0.5, fixed in advance.
>
> Four design decisions turn this from textbook into something correct:
>
> **One, discrete time.** The textbook condition ḣ ≥ −αh only guarantees safety as the step
> size goes to zero. My system takes 0.15-second steps, so I enforce the *discrete-time*
> condition h(k+1) ≥ (1−γ)h(k) directly.
>
> **Two, a distance barrier.** I used distance, not squared distance. Distance is convex,
> and a convex function lies above its tangent plane. So the *linear* constraint I enforce
> is a mathematically sufficient condition, not an approximation. The QP stays linear, and
> nothing is lost in the proof.
>
> **Three, don't let the environment undo the filter.** The simulator clips speed and clamps
> the robot inside the walls. If the filter's action got rescaled or clamped afterwards, the
> guarantee would silently break; clamping is a projection and can actually move the robot
> *closer* to an obstacle. So I model the speed limit as a polygon *inscribed* in the speed
> disc and the walls as explicit constraints. The env then never changes the filtered action.
>
> **Four, an exact solver.** The decision variable is a 2-D velocity. The optimum of a 2-D
> convex QP is always either the original action, a projection onto one constraint, or a
> corner where two meet. So I enumerate those exactly: no solver tolerance that could itself
> violate a 'provable' constraint, and about 0.4 ms per solve. The tests check it against
> OSQP and a brute-force search.
>
> What's guaranteed: with true geometry and a feasible QP, the robot never collides. With
> static obstacles I proved the QP is *always* feasible, because stopping is always safe. With
> moving obstacles it can be infeasible: an obstacle can pin the robot against a wall, and no
> controller can avoid that. The filter then relaxes the obstacle constraints by the smallest
> common amount, logs the step, and I claim no safety for it."

---

## 5. Making it work from pixels (2.5 min)

**[SHOW]** `runs/perception/detections.png` (ground truth vs detector).

> "The filter needs obstacle centres, radii and velocities. Instead of giving it simulator
> state, I trained a **small CenterNet-style detector**, 0.17 M parameters. It predicts a
> heatmap of obstacle centres plus a sub-cell offset and a radius, and that is exactly a
> circle per obstacle. Two data choices mattered. Half the training images put the robot
> right next to an obstacle, because the robot is drawn on top and hides part of it exactly
> when safety matters. And some images have overlapping obstacles, because moving obstacles
> overlap.
>
> On held-out images: **100 % precision, 99.5 % recall, mean error 0.053**. That is about
> half a pixel, which is essentially the limit, because the renderer snaps shapes to pixels.
>
> Then the key step. **Perception error breaks a naive CBF.** So I measured the error bound:
> the 99th percentile of centre + radius error on a *validation* split, **ε = 0.153**. I
> inflate every obstacle by ε. By the triangle inequality, if the true error is within ε,
> the *true* next state is safe; that is my third proposition. I then checked the bound once
> on *test* data: it held for **98.9 %** of detections.
>
> Velocities come from a tracker: nearest-neighbour association and a least-squares slope
> over 6 frames. Its error goes into the margin too: 0.256 when obstacles move."

---

## 6. Results (3 min)

**[SHOW]** `runs/cbf_benchmark/trajectories.png` first (same scene: collision vs two safe
paths), then `cbf_benchmark.png`.

> "Same test scene, three runs: the raw policy crashes; with the filter, on true geometry or
> from pixels, it goes around.
>
> Across all 200 locked scenes × 3 seeds, for visual BC:
>
> | | Collision | Success |
> |---|---|---|
> | No filter | 42 % | 57 % |
> | CBF, true geometry | **0 %** | 95 % |
> | CBF from pixels, *no* margin | 35 % | 63 % |
> | CBF from pixels + measured margin | **0.2 %** | 89 % |
>
> Three things I want to point out.
>
> **First, the margin row.** The detector is accurate to half a pixel, yet *without* a margin
> collisions only drop to 35 %. The filter lets the robot approach the *estimated* edge
> arbitrarily closely, so any small underestimate becomes contact. The calibrated margin is
> what takes it to 0.2 %. Accuracy alone isn't safety; you need a measured bound.
>
> **Second, moving obstacles.** The policies were never trained on motion. At obstacle speed
> 0.5, BC collisions go from 66 % to 7 %, and success roughly doubles, from 34 % to 66 %.
> And I verified the theory holds: with true geometry, *every* remaining collision happens
> in an episode where the QP was infeasible. The 'collisions without relaxation' count is
> exactly zero.
>
> **Third, it's real-time.** The whole loop (render, policy, detector, tracker, QP) takes
> about 11 ms, roughly 90 Hz on a laptop CPU or GPU, against a 150 ms control period."

**[SHOW]** `runs/cbf_benchmark/barrier_trace.png`.

> "This is the logged barrier value along one episode: without the filter it hits zero
> (collision); with it, it bottoms out just above zero, or just above the margin in the
> perception version."

---

## 7. What the results do *not* show (1.5 min)

> "I want to be precise about the limits.
>
> **Safety costs progress.** Timeouts rise from under 1 % to 5–10 %. A CBF guarantees
> safety, not reaching the goal, so it can stop the robot in front of an obstacle. For the
> collapsed RL policy it removes collisions, 65 % down to 0.3 %, but the robot mostly stalls.
> A filter makes a bad policy safe, not good.
>
> **On this task the filter does most of the work.** A controller that just drives straight
> at the goal reaches 93–97 % with the same filter, as good as filtered BC. So the honest
> claim is that the CBF makes *any* nominal controller safe here. Showing that a learned
> policy adds value on top needs harder layouts, with dense clutter and dead ends.
>
> **The guarantee has assumptions.** Error within the bound, which is a 99th percentile and
> not a worst case; no missed detections; a feasible QP; and a simulator, with a top-down
> camera and the robot's own position given."

---

## 8. Engineering lessons (2 min): pick two, keep the rest for questions

> "Two moments I learned the most from.
>
> **When the proof and the simulator disagreed.** With moving obstacles and true geometry I
> saw collisions in episodes where every QP was feasible, which my proposition says is
> impossible. I inspected 8 of the 17: every one happened on a step where an obstacle bounced off a
> wall. The simulator clamps the obstacle's position there, so it moved less than my
> constant-velocity model predicted and ended up closer to the robot. I gave the filter the
> exact one-step obstacle motion, and those collisions went to zero. Two regression tests now
> guard it. The lesson: when a guarantee fails, compare the model in the proof with the
> simulator's real update rule.
>
> **When floating point broke a correct proof.** A closed-loop test collided. The cause was
> that when a policy keeps pushing into an obstacle, the barrier halves every step, and after
> about 25 steps it is smaller than float32 resolution, so rounding alone registers contact.
> A 1 mm buffer fixes it. Only the closed-loop test caught it; the unit tests didn't."

(Backups if asked:
- a float32 cast broke an exactly-active constraint;
- the flip augmentation would have corrupted the detector's labels, caught before training;
- I re-verified every number in my write-up against the result files and caught three of my
  own mistakes.)

---

## 9. Close: learning and next steps (1 min)

> "The broader lesson across my work: learned components are useful but imperfect, so I
> measure their errors and design around them. Here that meant a calibrated margin, a
> discrete-time guarantee that matches the system, and an evaluation that checks the
> theorem rather than just reporting success rates.
>
> Next I would: move to unicycle dynamics with a High-Order CBF; replace the empirical
> margin with a conformal-prediction bound; add MPC-CBF so the robot routes around
> obstacles instead of stopping; and test on harder layouts, where a learned policy should
> beat a simple controller under the same filter."

---

## Delivery notes

- **Write the three equations by hand.** It signals real understanding.
- **Say "under stated assumptions" every time you say "provably safe".**
- **Raise the limitations (§7) yourself.** It turns the obvious attacks into evidence of
  rigour.
- **If time is short,** cut §2 and §8 to one sentence each. Never cut §4, the margin result
  in §6, or §7.
- **Keep the pitch to the numbers in the tables.** Don't round 0.2 % to 0.
