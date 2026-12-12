# Vision-to-action navigation with a CBF safety filter

This document describes the safety layer added on top of the visual imitation-learning
policies in this repository: what it does, why it is designed the way it is, the exact
guarantee it provides (and under which assumptions), and how it was evaluated.

```
 RGB frame ──► policy CNN (BC or PPO-GAIL) ──► u_nom ──┐
     │                                                  ▼
     └──► obstacle detector ──► tracker ──► [c_i, r_i, v_i] ──► CBF-QP ──► u ──► robot
          (learned, pixels)     (velocity)    safety constraints   (exact)
```

| Piece | File | One-line description |
|---|---|---|
| Environment | `src/env.py` | 2-D single integrator, 84×84 RGB observation; obstacles static or moving at constant velocity |
| Expert | `src/expert.py` | Velocity-Obstacle expert (privileged geometry), also handles moving obstacles |
| Policies | `src/models.py`, `runs/bc_s*`, `runs/gail_final_s*` | visual BC and BC-regularised PPO-GAIL (an RL-trained policy), 3 training seeds each |
| Perception | `src/perception.py`, `scripts/train_perception.py` | CenterNet-style CNN: image → obstacle circles; tracker: detections → velocities |
| Safety filter | `src/cbf_filter.py` | discrete-time CBF quadratic program, exact 2-D solver, slack fallback |
| Benchmark | `scripts/evaluate_cbf.py` | policies × {no filter, CBF on true geometry, CBF from pixels, CBF from pixels + margin} × obstacle speed |
| Timing | `scripts/time_cbf_loop.py` | per-component latency of the full loop on CPU and GPU (MPS) |
| Figures | `scripts/plot_cbf_examples.py` | trajectories, logged barrier trace, clearance histograms |
| Tests | `tests/test_cbf_filter.py`, `tests/test_perception.py`, `tests/test_env_dynamic.py` | every guarantee below is checked numerically |

---

## 1. Model

Robot position $p\in\mathbb{R}^2$, velocity command $u$, step $\Delta t = 0.15$ s (exactly the
environment's Euler update):

$$p_{k+1} = p_k + u_k\,\Delta t, \qquad \|u_k\| \le u_{\max} = 1.$$

Obstacle $i$ is a disc with centre $c_i$, radius $r_i$ and constant velocity $v_i$
($v_i = 0$ for the original static task): $c_{i,k+1} = c_{i,k} + v_i\,\Delta t$.
The robot is a disc of radius $R = 0.25$.

**Barrier function** (one per obstacle, distance form):

$$h_i(p, c_i) = \|p - c_i\| - \rho_i, \qquad \rho_i = r_i + R + m + \delta,$$

with $m \ge 0$ an inflation margin (used for perception error) and $\delta = 10^{-3}$ a fixed
numerical buffer (Section 4). The safe set is $\mathcal{S} = \{p : h_i \ge 0\ \forall i\}$.

The distance form (rather than $\|p-c\|^2-\rho^2$) is used because it is convex in $p$, has a
unit-norm gradient (well-conditioned constraints), and has units of metres, so the
perception margin enters additively.

## 2. The filter

At every step, given the policy's nominal action $u_{\text{nom}}$:

$$
\begin{aligned}
u^\star = \arg\min_u \;& \|u - u_{\text{nom}}\|^2 \\
\text{s.t. }\;& n_i^\top (u - v_i)\,\Delta t \;\ge\; -\gamma\, h_i(k) && \text{if } h_i(k) \ge 0 \quad (\text{DT-CBF})\\
& n_i^\top (u - v_i)\,\Delta t \;\ge\; -h_i(k) && \text{if } h_i(k) < 0 \quad (\text{recovery})\\
& R \le p_k + u\,\Delta t \le W - R && (\text{walls, per axis})\\
& a_j^\top u \le u_{\max}\cos(\pi/32), \; j = 1..32 && (\text{speed polygon})
\end{aligned}
$$

where $n_i = (p_k - c_{i,k})/\|p_k - c_{i,k}\|$ and $\gamma = 0.5$.

Design decisions:

* **Discrete-time condition, not the continuous one.** The continuous CBF condition
  $\dot h \ge -\alpha h$ only guarantees safety in the limit $\Delta t \to 0$. The environment takes
  finite Euler steps, so the filter enforces the discrete-time condition
  $h(k{+}1) \ge (1-\gamma)h(k)$ directly.
* **Linear, but still exact.** $h_i$ is convex in the relative position $d = p - c_i$, so
  it lies above its tangent plane: $h_i(k{+}1) \ge h_i(k) + n_i^\top (u - v_i)\Delta t$.
  The linear constraint is therefore a *sufficient* condition, not an approximation.
* **Speed limit as an inscribed polygon.** $\|u\|\le u_{\max}$ would make the problem a
  QCQP. The regular 32-gon inscribed in the disc keeps everything linear, is conservative
  (≤0.5 % speed loss), and guarantees the environment's own speed clipping never changes
  the filtered action — which would silently break the guarantee.
* **Walls are constraints, not clipping.** The environment clips the robot to the arena.
  Clipping is a projection and can *reduce* the distance to an obstacle, so the filter
  keeps the next position inside the walls instead.
* **Exact solver.** The variable is 2-D, so the QP is solved exactly by active-set
  enumeration (unconstrained optimum, projection onto each constraint line, every pairwise
  vertex). It is exact and deterministic and needs no solver tolerance; a full filter call
  averages 0.4 ms (§7.4).
  The tests check it against OSQP and a brute-force grid search.
* **Infeasibility.** If the QP is infeasible, all obstacle rows are relaxed by the
  *smallest common slack* $s^\star$ (found by bisection), then the QP is re-solved. Walls and
  the speed limit stay hard. Such steps are logged as `relaxed`, and no guarantee is claimed
  for them.

## 3. What is guaranteed

**Proposition 1 (one-step safety, exact geometry).** Let the filter use the true obstacle
centres, radii and velocities, and suppose the QP at step $k$ is feasible without
relaxation. Then for every obstacle $i$:

1. if $h_i(k) \ge 0$, then $h_i(k{+}1) \ge (1-\gamma)\,h_i(k) \ge 0$;
2. if $h_i(k) < 0$, then $h_i(k{+}1) \ge 0$.

*Proof.* Let $d_k = p_k - c_{i,k}$. Under the model,
$d_{k+1} = d_k + (u - v_i)\Delta t$. The function $f(d)=\|d\|$ is convex with gradient
$n_i = d_k/\|d_k\|$ at $d_k$, so
$\|d_{k+1}\| \ge \|d_k\| + n_i^\top (u - v_i)\Delta t$. Subtracting $\rho_i$ gives
$h_i(k{+}1) \ge h_i(k) + n_i^\top (u - v_i)\Delta t$. In case 1 the constraint gives
$n_i^\top(u - v_i)\Delta t \ge -\gamma h_i(k)$, so $h_i(k{+}1) \ge (1-\gamma)h_i(k)$. In case 2
it gives $\ge -h_i(k)$, so $h_i(k{+}1) \ge 0$. The speed polygon lies inside the disc, and the
wall rows keep $p_{k+1}$ inside the arena, so the environment applies $u$ unchanged and the
model holds exactly. ∎

**Corollary (forward invariance).** If $p_0 \in \mathcal{S}$ and every QP along a trajectory is
feasible without relaxation, then $p_k \in \mathcal{S}$ for all $k$: the robot never collides.

**Proposition 2 (feasibility for static obstacles).** If all $v_i = 0$, $p_k$ is inside the
arena and $h_i(k) \ge 0$ for all $i$, then $u = 0$ satisfies every constraint. So the QP is
*always* feasible on the static task, and the corollary applies without further
assumptions. *Proof:* with $u=0$, the left-hand sides are $0 \ge -\gamma h_i(k)$, the wall
bounds are non-negative, and $0$ lies inside the polygon. ∎

With moving obstacles, $u=0$ is no longer necessarily feasible: an obstacle can drive into a
robot that is pinned against a wall, or two obstacles can close in from opposite sides.
A single integrator with bounded speed cannot always escape, so **no controller** can
guarantee safety there. The filter detects this case and relaxes, and the benchmark reports
how often it happens.

**Proposition 3 (robustness to bounded perception error).** Suppose the filter only has
estimates $\hat c_i, \hat r_i, \hat v_i$ with

$$\|\hat c_i - c_i\| + |\hat r_i - r_i| \le \varepsilon_p, \qquad \|\hat v_i - v_i\| \le \varepsilon_v,$$

and inflates every obstacle by $m = \varepsilon_p + \varepsilon_v\Delta t$. If the QP is feasible
and $\hat h_i(k) \ge 0$, then the *true* next state is collision-free.

*Proof.* By the triangle inequality,
$\|p_{k+1} - c_{i,k+1}\| \ge \|p_{k+1} - \hat c_{i,k+1}\| - \|\hat c_{i,k+1} - c_{i,k+1}\|$, with
$\hat c_{i,k+1} = \hat c_i + \hat v_i\Delta t$ and
$\|\hat c_{i,k+1} - c_{i,k+1}\| \le \varepsilon_p' + \varepsilon_v\Delta t$, where $\varepsilon_p'$ is the
centre part of the error. Adding the radius error gives
$h_i^{\text{true}}(k{+}1) \ge \hat h_i(k{+}1)$, where $\hat h$ uses the inflated radius
$\hat r_i + R + m + \delta$. Proposition 1 applied to the estimated geometry gives
$\hat h_i(k{+}1) \ge 0$. ∎

The two bounds $\varepsilon_p, \varepsilon_v$ are **measured**, not assumed. They are the 99th
percentiles of the detector's errors on a validation split (`runs/perception/metrics.json`).
The benchmark then reports how often the bound held on unseen test data.

### What is *not* guaranteed (say this before the interviewer does)

* **Missed detections.** A margin cannot protect against an obstacle the detector does not
  see at all. The recall of the detector is reported separately.
* **Errors above the bound.** $\varepsilon$ is a 99th percentile, so roughly 1 % of matched
  detections exceed it. The guarantee is therefore *high-confidence*, not worst-case.
* **Relaxed steps.** No claim is made for steps where the QP was infeasible.
* **Model mismatch at walls (perception mode only).** An obstacle that reaches a wall is
  clamped and reflected, so its displacement on that step is not $v\,\Delta t$. The
  ground-truth filter uses the exact next displacement (`NavEnv.effective_obstacle_velocities`),
  so Proposition 1 holds exactly. An earlier version used the raw velocity and produced a
  handful of collisions on bounce steps, which is how this was found. The perception tracker
  only sees a constant-velocity fit, so in perception mode a wall bounce is an unmodelled
  error that the margin has to absorb.
* **Between-step collisions.** Collisions are only checked at step boundaries. The relative
  displacement per step (≤0.23) is well below the smallest combined radius (0.6), so the
  robot cannot pass through an obstacle between steps.
* **Liveness.** A CBF guarantees *safety*, not *progress*. The filter can make the robot stop
  in front of an obstacle (a deadlock), which shows up as **timeouts**, not collisions.
* **Simulation only.** The guarantee is for this simulator's dynamics. A real robot adds
  actuation lag, odometry error (the robot's own position is taken from the simulator here)
  and a non-top-down camera.

## 4. Two non-obvious implementation details

1. **Why a 1 mm numerical buffer.** Under the DT-CBF condition, a policy that keeps pushing
   into an obstacle drives $h$ to zero geometrically, $h_k \approx (1-\gamma)^k h_0$. After
   ~25 steps, $h$ falls below the float32 resolution of the environment's state (~1e-6), and
   rounding alone registers a contact. The first closed-loop test caught exactly this. A
   fixed buffer of $\delta=10^{-3}$ is physically negligible but sits far above float32
   resolution.
2. **Why the perception detector is trained with the robot near obstacles.** The robot
   sprite is drawn on top of obstacles. It partially hides them exactly when the CBF
   constraint is active. Half of the detector's training images therefore put the robot
   within 0.4 of an obstacle.

## 5. Results

See [`runs/cbf_benchmark/results.md`](../runs/cbf_benchmark/results.md) for the full tables
(generated by `scripts/evaluate_cbf.py`; nothing in them is entered by hand). The summary is
in Section 7 below.

## 6. Reproduce

```bash
cd summer2 && source .venv/bin/activate
python -m pytest -q                                    # 47 tests, incl. every guarantee above
python -m scripts.train_perception --epochs 25         # ~35 min on an M-series laptop (MPS)
python -m scripts.evaluate_cbf --workers 9             # full benchmark (~65 min on 9 cores)
python -m scripts.plot_cbf_examples --policy bc        # logged example figures
python -m scripts.time_cbf_loop --steps 600            # latency on CPU / MPS
```

## 7. Summary of measured results

All numbers come from generated files: `runs/perception/metrics.json`,
`runs/cbf_benchmark/results.md` and `runs/cbf_benchmark/timing.json`. Policies are evaluated
on the 200 locked test scenes × 3 training seeds (600 paired episodes per row), reported as
mean ± std over seeds.

### 7.1 Perception (held-out test images, 2–10 obstacles each)

| Metric | Value |
|---|---|
| Precision / recall | 100.0 % / 99.5 % (54 of 11,980 obstacles missed, mostly overlapping obstacles) |
| Centre error, mean / 99th pct | 0.053 / 0.110 (1 pixel = 0.12; the renderer itself snaps to pixels) |
| Centre + radius error bound ε_p (val 99th pct) | **0.153**; held on 98.9 % of test detections |
| Velocity error (tracker), mean / 99th pct | 0.11 / 0.68 (the tail is new tracks, which start at v = 0) |
| CBF margin, static / moving | 0.153 / 0.256 (= ε_p + ε_v·Δt) |

### 7.2 Static obstacles (the original task)

| Policy | Filter | Success | Collision | Timeout |
|---|---|---|---|---|
| Visual BC | none | 57.3 ± 1.7 % | 42.0 ± 1.2 % | 0.7 % |
| Visual BC | CBF, true geometry | 94.7 ± 1.9 % | **0.0 %** | 5.3 % |
| Visual BC | CBF, from pixels, no margin | 63.0 ± 1.5 % | 35.3 ± 0.9 % | 1.7 % |
| Visual BC | CBF, from pixels + margin | 89.3 ± 2.8 % | **0.2 ± 0.2 %** | 10.5 % |
| PPO-GAIL (RL, final iterate) | none | 10.3 ± 7.6 % | 64.5 ± 8.2 % | 25.2 % |
| PPO-GAIL (RL, final iterate) | CBF, from pixels + margin | 25.3 ± 10.1 % | **0.3 ± 0.2 %** | 74.3 % |

PPO-GAIL dev-selected behaves like BC (see `results.md`). Every reduction in collisions
from the true-geometry filter and from the pixels + margin filter is significant: exact
McNemar, p < 1e-40 for every policy (p < 1e-75 for every learned policy). The pixels filter
without a margin gives smaller reductions (p between 3e-5 and 1e-24).

### 7.3 Moving obstacles (policies were trained on static scenes only)

| Policy | Speed | none: collision | CBF true geometry: collision | CBF pixels + margin: collision | CBF pixels + margin: success |
|---|---|---|---|---|---|
| Visual BC | 0.25 | 53.0 % | 1.8 % | 4.5 % | 74.5 % (vs 46.5 % unfiltered) |
| Visual BC | 0.5 | 65.5 % | 5.5 % | 7.2 % | 65.5 % (vs 34.3 %) |
| PPO-GAIL final | 0.5 | 73.3 % | 13.5 % | 15.7 % | 26.7 % (vs 12.7 %) |

With true geometry, **every** remaining collision on moving obstacles occurs in an episode
where the QP was infeasible and had to be relaxed. "Collisions w/o relaxation" is 0 in all
`gt` rows, which is Proposition 1 holding in closed loop. This does not carry over to the
pixels + margin rows: there a few collisions occur in episodes without any relaxed step
(for example 11 of 600 for BC at speed 0.25), because the error bound ε is a 99th
percentile, not a worst case.

### 7.4 Latency (Apple M5 laptop, batch 1, `timing.json`)

| Device | Full loop (mean / p95) | Rate | Breakdown (mean) |
|---|---|---|---|
| CPU, 1 thread | 11.6 / 17.9 ms | 86 Hz | detector 9.4, policy 0.9, tracker 0.5, QP 0.4, render 0.4 ms |
| MPS (GPU) | 11.0 / 16.1 ms | 91 Hz | detector 6.7, policy 2.9, tracker 0.5, QP 0.4, render 0.4 ms |

The simulated control period is 150 ms, so the full loop uses under 10 % of the budget. The
QP itself costs about 0.4 ms.

### 7.5 Honest reading of these results

1. **The guarantee does what it says, and only that.** On ground truth, static scenes:
   0 collisions in 2,000 episodes (3 learned policies × 3 seeds × 200 scenes, plus go-to-goal × 200). With moving
   obstacles and true geometry, every remaining collision is in an episode with an
   infeasible step, which is the case the theory excludes.
2. **The perception margin is what makes pixels work.** Using the detector's estimates
   *without* a margin removes only ~7 points of collisions (42 → 35 %), even though the mean
   error is only half a pixel. The DT-CBF lets the robot approach the estimated boundary
   arbitrarily closely, so any underestimate becomes a contact. Inflating by the measured
   99th-percentile error brings collisions to 0.2 %. The few that remain are detector
   errors above the bound (Proposition 3 assumes the bound holds).
3. **Safety costs liveness.** Filtered policies time out more (BC: 0.7 % → 5–10 %), because
   the filter stops the robot rather than finding a way around. The collapsed GAIL policy is
   kept safe but mostly stalls (74 % timeouts). The filter cannot make a bad policy good.
4. **On this task the filter, not the learned policy, does most of the work.** A
   "drive straight at the goal" controller with the same filter reaches 96.5 % (true
   geometry) / 93.0 % (pixels + margin) success, slightly above filtered BC. The
   environment has a fixed start and goal and only 5 sparse obstacles, so a reactive safety
   layer is enough. A fair conclusion is that the CBF makes *any* nominal controller safe
   here. It does not show that imitation learning plus a CBF beats a simple controller plus
   a CBF. Harder layouts (dense clutter, dead ends) would be needed for that.
5. **Moving obstacles are only partly handled.** Even with perfect geometry, 0–14 % of
   episodes still collide at speed 0.5 (5.5 % for BC, 13.5 % for collapsed GAIL). These are scenes where no bounded-speed action can
   avoid contact, so the QP is infeasible.
