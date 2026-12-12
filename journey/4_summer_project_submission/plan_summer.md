# Summer Project Execution Plan

## Project

**Title:** GAIL-Based Direct Vision-to-Action Framework for Safe Autonomous Navigation

**Core objective:** Build a reproducible synthetic navigation project in which a robot receives only an RGB image, predicts a 2D movement action, and learns from expert demonstrations without a hand-designed task reward. Compare a visual Behavioural Cloning (BC) baseline against a CNN-based GAIL policy trained with PPO. The expert is the upper-performance reference.

**Submission claim:**

> In a controlled 2D visual navigation simulator, evaluate whether on-policy CNN-GAIL improves robustness over visual Behavioural Cloning when both imitate the same collision-avoiding expert.

The work is a simulation study. It is **not** a real UAV, autonomous-driving, or real-camera deployment project.

---

## 1. Scope and success criteria

### Required deliverables from the project brief

| Brief objective | Concrete implementation | Completion evidence |
|---|---|---|
| Synthetic environment and expert data | Rendered 2D `NavEnv`, Velocity Obstacle (VO) expert, saved image-action demonstration episodes | Dataset manifest, sample scenes/trajectories, expert evaluation |
| GAIL architecture via PPO | CNN Gaussian actor-critic, state-action discriminator, rollout buffer, discriminator reward, GAE, PPO updates | Training logs, checkpoints, source code, GAIL curves |
| Benchmark against BC and expert | Same held-out seeds and metrics for expert, visual BC, and visual PPO-GAIL | Results CSV, summary table, plots, trajectories |

### Minimum acceptance criteria

- One command can train BC; one command can train GAIL; one command can evaluate a checkpoint.
- All policies consume an RGB image, not the privileged numerical state vector.
- Expert demonstrations, BC, and GAIL use the same environment rules and action limits.
- Evaluation uses held-out fixed seeds and reports **success, collision, timeout, mean path length, and mean steps**.
- Results are produced from raw saved logs, never manually entered chart values.
- A report can honestly state whether GAIL beats BC. GAIL does not have to win for the project to be valid.

### Explicit non-goals

- No real UAV/hardware deployment.
- No real driving claims, YOLO/MiDaS integration, stereo reconstruction, DAgger, or IRL in the core submission.
- No claim of formal CBF safety guarantees for the learned policy.
- No claim of PPO-GAIL unless the actual PPO rollout/update implementation below is present.

---

## 2. Scientific question and experimental design

### Research question

Does on-policy adversarial imitation learning (PPO-GAIL) learn a more robust visual navigation policy than supervised Behavioural Cloning when both use demonstrations from the same VO expert?

### Hypotheses

1. BC will obtain a low action regression loss but suffer from trajectory-level distribution shift.
2. GAIL may improve collision avoidance or success under shifted obstacle layouts because it trains on states visited by its own policy.
3. Both learned methods will remain below the hand-coded VO expert, especially in dense scenes.

### Controlled setup

- **World:** 10 x 10 continuous 2D plane.
- **Robot:** circular, fixed radius; starts near bottom-left.
- **Goal:** fixed or randomly sampled safe position near top-right.
- **Obstacles:** circles with random safe placements and optionally variable radii.
- **Observation:** 84 x 84 RGB render containing robot, goal, and obstacles. Do not feed coordinates to BC or GAIL.
- **Action:** continuous 2D velocity, clipped to one shared maximum magnitude.
- **Expert:** Velocity Obstacle controller. If the existing VO implementation is unstable, fix/document it rather than silently replacing it with another controller.
- **Training distribution:** five obstacles, fixed list of train seeds.
- **Held-out IID evaluation:** five obstacles, separate test seeds.
- **Robustness evaluation:** 3, 5, 8, and 10 obstacles with unseen fixed seeds.

### Repetitions

- Minimum: one published training seed for a time-constrained first result.
- Target: three independent training seeds for BC and GAIL.
- Evaluation: 100 held-out episodes per model/configuration. If too slow, use 50 during development and rerun final tables at 100.

---

## 3. Repository layout to create

```text
summer-gail-navigation/
├── README.md
├── requirements.txt
├── configs/
│   ├── base.yaml
│   ├── bc.yaml
│   └── gail_ppo.yaml
├── src/
│   ├── __init__.py
│   ├── env.py
│   ├── expert.py
│   ├── dataset.py
│   ├── models.py
│   ├── buffer.py
│   ├── bc.py
│   ├── gail_ppo.py
│   ├── evaluate.py
│   ├── plotting.py
│   ├── utils.py
│   └── cbf_filter.py             # optional final extension only
├── scripts/
│   ├── collect_expert_data.py
│   ├── train_bc.py
│   ├── train_gail.py
│   ├── evaluate_all.py
│   └── make_figures.py
├── tests/
│   ├── test_env.py
│   ├── test_observation.py
│   └── test_cbf.py               # optional extension only
├── data/
│   ├── expert_train/             # generated; do not commit large files
│   ├── expert_test_manifest.json
│   └── README.md
├── runs/                         # generated; ignored by git
│   └── <run_id>/
│       ├── config.yaml
│       ├── metrics.csv
│       ├── episodes.csv
│       ├── checkpoint.pt
│       └── plots/
└── report_assets/
```

Keep notebooks only for exploration/demo. The submitted result must be reproducible from scripts.

---

## 4. Implementation plan

### Phase A - lock down the simulator and expert

#### A1. Implement `src/env.py`

Required API:

```python
obs, info = env.reset(seed=seed, num_obstacles=5)
next_obs, reward, terminated, truncated, info = env.step(action)
image = env.render_rgb()
```

Requirements:

- Use `numpy.random.default_rng(seed)` so the exact scene can be regenerated.
- Reject obstacle placements that overlap each other, robot start, or goal.
- Make termination causes explicit: `success`, `collision`, `timeout`.
- Store each episode's obstacle geometry in `info` for later trajectory plotting.
- Check collision **after applying an action**, not only before it.
- Use one action convention everywhere: e.g. `(vx, vy)` in world units/sec, clipped to `max_speed`.
- Add a `privileged_state()` helper for the expert and debugging only. Never use it as a learner input.

#### A2. Implement `src/expert.py`

- Port and clean the VO expert from `NavWorld.ipynb`.
- It receives privileged geometry and returns a valid action.
- Test it over 200 episodes before collecting data.
- Record its success/collision/timeout rate. Do not promise 100% success; report the measured value.
- Save 10 example expert trajectories.

#### A3. Add minimal tests

- Seed reproducibility: same seed creates the same scene.
- Generated start/goal are collision free.
- Collision is detected when the robot enters an obstacle.
- Render output shape is `(84, 84, 3)` and values are uint8 or documented float range.

**Phase A done when:** `python scripts/collect_expert_data.py --episodes 20 --seed 0` runs without errors and saves replayable episodes.

---

### Phase B - dataset and visual BC baseline

#### B1. Collect demonstrations

- Generate 500 successful/attempted expert episodes for training, or as many as time permits while preserving stable training.
- Store at each step: RGB observation, expert action, episode ID, step index, seed, termination outcome.
- Use a compact shard format such as `.npz` or `.pt`; write a JSON manifest describing all shards.
- Preserve train/test separation by seed. Do not evaluate on expert trajectories used for training.

#### B2. Implement `src/models.py`

Shared visual encoder:

- Three convolutional layers followed by a small MLP.
- Input: `(batch, 3, 84, 84)` RGB image normalized to `[0, 1]`.
- Keep architecture modest enough to train quickly on Colab GPU.

BC head:

- Two continuous action outputs.
- Tanh or explicit clipping to shared action bounds.

#### B3. Implement `src/bc.py`

- Train with MSE on expert actions.
- Split by **episode**, not individual image frames, to avoid nearly identical frames in both train and validation sets.
- Save model checkpoint, epoch-level training/validation losses, and config.
- Log to `runs/<run_id>/metrics.csv`.

#### B4. Evaluate BC

- Evaluate on 100 held-out 5-obstacle episodes.
- Save each rollout outcome in `episodes.csv`.
- Save 10 trajectory plots: successful, collision, and timeout examples when available.

**Phase B done when:** a BC result table exists and can be regenerated from a checkpoint plus test manifest.

---

### Phase C - implement correct PPO-GAIL

This is the central contribution. Do not reuse the old direct discriminator-backprop update as the final algorithm.

#### C1. CNN Gaussian actor-critic

Implement in `src/models.py`:

- Shared CNN encoder.
- Actor mean head: two action means.
- Trainable or state-independent log standard deviation: enables stochastic action sampling.
- Critic head: scalar state value.
- Methods: `sample_action(obs)`, `log_prob(obs, action)`, `entropy(obs)`, `value(obs)`.

Actions during rollout must be sampled from the policy distribution, then clipped/transformed consistently. Store the exact sampled action and its old log probability.

#### C2. State-action discriminator

Input:

- CNN image features from observation;
- action vector.

Output:

- probability that `(observation, action)` comes from the VO expert rather than the policy.

Training:

- Positive examples: expert dataset batches.
- Negative examples: current policy rollout batches.
- Binary cross entropy, logged separately for expert and policy examples if possible.
- Use small regularization/label smoothing only if discriminator collapse becomes visible; document any changes.

#### C3. Discriminator reward

Choose one convention and document it. For discriminator `D(s,a) = P(expert | s,a)`, a common reward is:

```python
reward = -log(1 - D(s, a) + eps)
```

Clip or normalize rewards only if needed for stable PPO; log raw and processed reward statistics.

#### C4. Rollout buffer and GAE

Implement `src/buffer.py` to store:

- image observation;
- sampled action;
- old action log probability;
- critic value;
- discriminator reward;
- terminated/truncated flag;
- environment outcome.

After each rollout, compute discounted returns and Generalized Advantage Estimates (GAE):

```text
delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
A_t = discounted_sum(delta_t, gamma * lambda)
```

Normalize advantages per PPO update.

#### C5. PPO update

For multiple epochs/minibatches, optimize:

```text
ratio = exp(new_log_prob - old_log_prob)
policy_loss = -mean(min(ratio * advantage,
                        clip(ratio, 1-epsilon, 1+epsilon) * advantage))
value_loss = mean((value - return)^2)
loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
```

Log:

- policy loss;
- value loss;
- entropy;
- approximate KL divergence;
- clip fraction;
- discriminator loss;
- mean discriminator reward;
- rollout success/collision/timeout.

#### C6. Training loop sequence

For each iteration:

1. Roll out the current stochastic policy in newly seeded environments.
2. Train discriminator on expert batch versus rollout batch.
3. Recompute GAIL rewards for rollout transitions.
4. Compute returns/GAE.
5. Run PPO updates on the policy/critic.
6. Periodically evaluate deterministically on held-out seeds.
7. Save best checkpoint using a pre-declared metric, preferably held-out success rate and collision rate as a tie-breaker.

**Phase C done when:** the code demonstrably performs environment rollouts, trains from discriminator-derived rewards, and executes PPO updates with logged KL/clip metrics.

---

## 5. Final experiments

### Experiment 1 - primary comparison

Train/evaluate each method with the same 5-obstacle visual environment:

| Method | Training signal | Policy input |
|---|---|---|
| VO expert | hand-coded geometric controller | privileged state |
| Visual BC | supervised expert actions | RGB image |
| Visual PPO-GAIL | discriminator reward + PPO | RGB image |

Report on 100 held-out episodes:

- success rate;
- collision rate;
- timeout rate;
- mean path length;
- mean steps to successful goal;
- standard deviation or 95% binomial confidence interval for success/collision.

### Experiment 2 - robustness to obstacle density

Evaluate the already-trained models at 3, 5, 8, and 10 obstacles. Do not retrain separately per density.

Purpose: quantify whether GAIL generalizes better than BC beyond the training condition.

### Experiment 3 - training stability

Plot, against training iteration:

- held-out GAIL success/collision;
- discriminator loss;
- PPO policy loss/value loss;
- mean rollout reward;
- entropy and approximate KL.

Explain instability if it happens. A collapse is a valid result if it is visible in raw logs.

### Experiment 4 - qualitative trajectories

For one shared set of 10 held-out seeds, plot the expert, BC, and GAIL trajectories in comparable panels. Include a mixture of successes and failures; do not cherry-pick only successful GAIL runs.

---

## 6. Outputs required for advisor submission

### Code and reproducibility

- Git repository with the layout above.
- `requirements.txt` with pinned/minimum versions.
- README with setup, collection, training, evaluation, and figure commands.
- One fixed final configuration file for each model.
- Saved test-seed manifest.
- Raw metrics and checkpoints corresponding to every final figure.

### Results package

1. `table_primary_results.csv` and a corresponding publication-style table.
2. `plot_success_by_density.png`.
3. `plot_training_stability.png`.
4. `plot_trajectory_comparison.png`.
5. `plot_bc_training_curve.png`.
6. Optional `plot_gail_cbf_comparison.png` only if the CBF extension is complete.
7. A short 4-6 page report or advisor slide deck.

### Final report structure

1. Problem and motivation.
2. Prior work: state-based IL comparison, visual BC finding, and CBF exploration.
3. Synthetic visual environment and VO expert.
4. BC baseline.
5. PPO-GAIL method.
6. Evaluation protocol and seed separation.
7. Results and failure cases.
8. Limitations: synthetic world, no real perception/hardware, CBF not yet fully integrated.
9. Future work: CBF action filter and real visual transfer.

---

## 7. Optional CBF extension - only after core results

Implement `src/cbf_filter.py` only after BC/GAIL experiments are saved.

### Required behavior

- Input: current privileged simulator geometry and candidate GAIL action.
- Compute safe action by solving/projection onto the CBF constraint.
- Apply the filtered action to the environment.
- Log action correction magnitude and post-action barrier value.
- Evaluate GAIL alone versus GAIL+CBF on the same test seeds.

### Honest claim boundary

Use: “CBF filtering improves safety in this known-geometry simulator.”

Do not use: “guaranteed safe autonomous navigation from raw images.”

The CBF uses simulator geometry in this extension, so it is not a camera-only safety guarantee.

---

## 8. Priority order when time is short

### Non-negotiable

1. Clean visual environment and VO expert.
2. Saved expert demonstrations with train/test seed split.
3. Reproducible visual BC baseline.
4. Correct PPO-GAIL implementation.
5. Fair BC-vs-GAIL-vs-expert evaluation with raw logs.
6. One clear results table and three truthful plots.

### Good if time remains

7. Three training seeds.
8. Robustness sweep across obstacle density.
9. Polished trajectory visualizations and report.

### Defer

10. CBF action-filter extension.
11. Real-image perception, stereo, YOLO/MiDaS, DAgger, IRL, hardware.

---

## 9. Advisor-ready status language

### Say

> I previously established state-based imitation-learning baselines and a visual BC prototype. This summer I am converting the adversarial imitation idea into a reproducible, on-policy CNN-GAIL system trained with PPO and evaluating it fairly against visual BC and a VO expert.

### Do not say

- “I already have a safe autonomous UAV.”
- “I have real-world safety guarantees.”
- “I measured perception precision/recall” without labelled ground truth.
- “My previous simplified adversarial model was PPO-GAIL.”
- “GAIL is better than BC” until the final logged comparison establishes it.

---

## 10. Final pre-submission checklist

- [ ] Fresh environment install reproduces a short run.
- [ ] A fixed seed recreates the same scene.
- [ ] BC and GAIL use RGB input only.
- [ ] GAIL uses stochastic rollout actions, discriminator rewards, GAE, and PPO clipping.
- [ ] Expert, BC, and GAIL evaluation uses identical held-out episodes.
- [ ] Final metrics originate from `episodes.csv` files.
- [ ] Every figure can be regenerated by `scripts/make_figures.py`.
- [ ] Report uses only measured metrics and accurately states limitations.
- [ ] Repository has no duplicate notebooks or manually fabricated result figures in the final submission path.
- [ ] Optional CBF work is clearly separated from the core GAIL contribution.
