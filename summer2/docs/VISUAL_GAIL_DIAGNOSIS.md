# Visual GAIL (PPO): is the setup right, why it fails, and what to run instead

Written 2026-12-17. Companion to `GAIL_AIRL_DIAGNOSIS.md` (the LiDAR study).

**Scope:**
- `scripts/train_gail.py`
- `src/models.py`
- `configs/gail_ppo_final.yaml`
- results in `RESULTS.md` §1: BC 57.3 %; GAIL dev-selected 56.5 %, final 10.3 %

**Probe code:** `scripts/ail_probe/visual/`
- `gail_probe.py` is `train_gail.py` plus switches. Defaults are unchanged.
- `offline_vdisc.py` is the offline discriminator test.
- Logs and metrics are in `logs/`.

**Probe protocol:**
- seed 42, BC warm start `runs/bc_s42`
- 40 iterations × 1024 steps
- 100 dev scenes; BC starts at 53 % on these
- a single seed, so read the probes as directional evidence

---

## 1. Is the current system the right one for visual GAIL?

**Mostly yes. No new simulator, sandbox or model family is needed to *diagnose* visual GAIL.** One thing is out of line with the literature: the training budget and the RL algorithm.

| Component | Ours | Adequate? | Notes |
|---|---|---|---|
| Simulator | custom 2D renderer, top-down 84×84 RGB, fixed start/goal, 5 static obstacles | **Yes** for a controlled study | A custom renderer is an advantage: you can ablate rendering confounds (§3.3), which is how papers test discriminator shortcuts (TRAIL, Zolna et al. 2020). Habitat, DMC-pixels or CARLA only add external validity, and need a Linux GPU. |
| Observation | single global frame, no frame stack | Yes for static obstacles | The task is Markov in one frame (single integrator, static obstacles). Stack 3 frames if moving obstacles are added (the CBF part has them). |
| Encoder | Nature-DQN CNN (3 conv + FC 256) | Yes | Standard for 84 px (DrQ, PatchAIL use similar). Bigger models are not the bottleneck: BC plateaus at ~65 % with 4× data (record_work test 3). |
| Discriminator | separate CNN, (image, action), no augmentation, no regulariser | **No** | See §2. The literature uses random-shift augmentation plus a gradient penalty or spectral norm, and either a detached shared encoder or a patch discriminator. |
| RL algorithm | on-policy PPO, 1 env, 1024 steps/iter | Weak | Every successful pixel-AIL result uses off-policy DrQ-v2/SAC with replay (PatchAIL, ROT, OPIfVI, V-MAIL). PPO-GAIL from pixels is the configuration the literature reports as unstable. |
| Budget | 80 × 1024 ≈ **82k env steps** | **No: 6–12× too small** | Pixel AIL reports use 0.5–1M steps on *easy* DMC tasks. |
| Hardware | Apple M-series, MPS | Yes | The final runs did 82k steps in ~10 min on MPS, so 1M PPO steps ≈ 2 h. Off-policy DrQ-style runs are ~5–10× more compute per step, which means overnight runs. That is possible, but not quick. |

**Verdict.** The sandbox is fine. The failure comes from the GAIL recipe inside it (§2), and with a correct recipe the budget would need to grow. The setup also limits how much any IL method can gain (§4).

---

## 2. What actually goes wrong (with evidence)

### 2.1 The critic destroys the BC features (primary cause of the collapse to 10 %)

- **Mechanism.** `GaussianActorCritic` shares one CNN encoder between actor and critic.
  - The critic head starts random, and its value loss is **76–240** in the logged runs.
  - The BC loss is ~0.001 × `bc_coef` 2.
  - All gradients pass through one `clip_grad_norm_(…, 0.5)`, so the encoder update is almost entirely the critic's.
  - The BC-learned features are rewritten. The BC error rises 60–100× (0.001 → 0.06–0.11 in `gail_final_s42/s44`), even though `bc_coef = 2` was meant to prevent this.
- **Why the value loss is so large.** The discriminator is near-constant (§2.2), so its reward drifts slowly within a rollout. Per-rollout standardisation turns that drift into a **temporally correlated** ±1 signal, and the returns sum it over ~80 steps. With a random reward (i.i.d.), the value loss is only ~7.
- **Probe (critic detached from the encoder, 5 critic-only warm-up iterations):**

| Run | dev @10 | @20 | @30 | @40 | BC error @40 |
|---|---|---|---|---|---|
| Original recipe | 49 | 44 | 32 | **22** | 0.031 (30×) |
| **Critic detached** | 50 | 49 | 51 | **48** | 0.002 (flat) |

The collapse is a **representation-sharing bug in the recipe**, not something inherent to GAIL. Standard fixes:
- separate actor and critic encoders (common for PPO from pixels; PPG);
- a stop-gradient on critic features (DrQ-v2 does the reverse: the critic owns the encoder and the actor is detached);
- critic warm-up before policy updates.

### 2.2 The discriminator is not "collapsing"; it is barely trained

- **Mechanism.** `discriminator_updates: 2` means **2 gradient steps of 128 samples per iteration**, so 160 steps over the whole run, at lr 1e-4.
  - Its loss sits at 2 ln 2 for the first 30–40 iterations because it has not learned anything yet.
  - Accuracies of 1.0/0.0 mean only that the logit's sign is constant near 0.
  - `RESULTS.md` calls this "collapse to a constant classifier". It is under-training.
- **Offline confirmation** (`offline_vdisc.py`, same D architecture):
  - D trained for the run's actual budget of 160 steps reaches **54 %** held-out accuracy.

### 2.3 Even a trained pixel discriminator rewards the wrong thing

**Offline test.**
- Expert frames (8k) vs BC-initialised stochastic rollouts (70 scenes, 4.9k frames, 66 % success).
- **Crash gap** = mean logit on frames ≤ 5 steps before a collision, minus the mean on safe frames. A useful reward needs a clearly negative gap.

| D variant | Held-out acc | Crash gap | Logit std |
|---|---|---|---|
| 160 steps (as trained) | 0.540 | **+1.09** | 2.05 |
| 1500 steps | 0.717 | **+0.73** | 10.3 |
| 1500 + random shift (±4 px) | 0.611 | +0.33 | 14.1 |
| 1500, state-only | 0.684 | +0.80 | 10.6 |
| 1500, action-only | 0.536 | −0.05 | 0.14 |
| 1500 + shift + GP 10 | 0.505 | +0.65 | 1.16 |

**Reading:**
- **The sign is wrong.** At every training length, D rates the frames just before a crash as *more* expert-like. The expert skims obstacles (VO margin 0.05 ≈ 0.4 px), so "close to an obstacle" looks expert-like in pixels.
  - GAIL therefore rewards approaching obstacles: the opposite of what BC needs to fix.
  - The LiDAR study found the same thing, weaker: there the gap was ≈ 0.
- **D separates expert from policy mainly by state, not action.** State-only scores 0.68, action-only 0.54.
- **Part of its accuracy comes from exact pixel patterns.** Random shift costs 11 points of accuracy. That is the shortcut the augmentation literature warns about.
- **It becomes very over-confident.** A logit std of 10–14 gives a reward that is huge and noisy once standardised.
- **Shift + gradient penalty 10 (finished later):** accuracy 0.505 (flattened to chance), crash gap still **+0.65**. A gradient penalty does not fix the sign.

### 2.4 With the critic fixed, the GAIL reward adds nothing over a random reward

| Run (critic detached + warm-up) | dev @10 | @20 | @30 | @40 |
|---|---|---|---|---|
| GAIL reward | 50 | 49 | 51 | 48 |
| **Random reward (control)** | 52 | 48 | 50 | 49 |
| GAIL reward, 32 D steps/iter (D now trains: acc 0.95/0.78) | 53 | 51 | 49 | 48 |

- Once the erosion is fixed, the BC anchor plus KL early-stop pins the policy at BC.
- The discriminator reward has no measurable effect, which is consistent with §2.3.
- A properly trained D does not help either.

### 2.5 Smaller issues (fix them, but they are not the main story)

- **Timeouts are treated as terminals** (`done = terminated or truncated` in `collect_rollout`). Truncation should bootstrap V(s'). The LiDAR code does this correctly.
- **Termination bias is not handled.**
  - `softplus` (= −log(1−D)) gives a survival bonus, which is the source of the 25 % final timeouts.
  - Per-rollout centring then makes the sign arbitrary.
  - Needs either a DAC absorbing state with a learned V, or a fixed horizon.
- **Action tell.** D sees the pre-clip `tanh` action: 35 % of policy actions have ‖a‖ > 1, and the expert's never do. It is a weak cue (action-only accuracy 0.54), but feed the clipped action.
- **`entropy` stays at −1.16 throughout.** log-std never moves, because its gradient is swamped inside the clipped joint norm.

---

## 3. What standard practice says for pixel AIL

Sources are listed at the end.

1. **Off-policy learner** (DrQ-v2/SAC + replay) instead of PPO. All of PatchAIL, ROT, OPIfVI and V-MAIL do this.
2. **Discriminator design.** Choose one:
   - a discriminator on the RL encoder's features **with stop-gradient**;
   - a **patch discriminator** (PatchAIL: 4-layer FCN, 4×4 kernels, outputs a patch map; +13–44 % over shared/independent-encoder AIL at 500k steps);
   - a world-model latent (V-MAIL).

   Fully independent pixel discriminators "often decline after reaching near-expert performance" and attend to background (PatchAIL).
3. **Random-shift augmentation (pad 4) on expert *and* agent frames**, plus a gradient penalty (λ ≈ 10) or spectral norm. Removing augmentation dropped OPIfVI to ~25 % on cartpole.
4. **BC regularisation that decays** when the policy beats BC (ROT's soft Q-filter), not a fixed `bc_coef`.
5. **Absorbing states** for termination (DAC).
6. **Budget:** 0.5–1M steps on easy tasks; more for hard ones.

**Expected outcome even if all of this is done.**
- With 250 full demos and a queryable expert, visual GAIL would at best match BC or DAgger here.
- Two of our measurements point this way:
  - The task-relevant signal in pixels has the wrong sign (§2.3).
  - BC and DAgger plateau at ~65–68 % for a reason that more on-policy reward does not obviously address.

---

## 4. Should vision-to-action research use AIRL or something else?

### AIRL from pixels: no

- No benchmark-scale paper trains AIRL on raw pixels. Published AIRL is state-based (Fu et al. 2018).
- Pixel IRL work puts the reward on a low-dimensional embedding.
- AIRL adds a shaping network and a log π term: more variance on top of a discriminator that already has the wrong sign here.
- On LiDAR, our AIRL was the least stable method (5.8 % final).
- **Report it as a negative or diagnostic result if at all.** If you want a recovered reward, learn g(s) on *detached* BC-encoder features, not on pixels.

### What fits this project: privileged-teacher → visual-student distillation

The expert reads ground-truth geometry and can be queried at any state. That is exactly the setup of:
- Learning by Cheating (Chen et al. 2019: privileged teacher → vision student via DAgger, 100 % on the original CARLA benchmark);
- legged-locomotion teacher-student work (Lee et al. 2020, RMA 2021, Miki et al. 2022).

Theory (Ross et al. 2011; Swamy et al. 2021): with a queryable expert, interactive methods remove compounding error. Adversarial and IRL methods only *estimate* what DAgger gets for free.

**Recommended method set, in priority order:**

| Role | Method | Why |
|---|---|---|
| Main method | **DAgger distillation, done properly** | The current visual DAgger is a weak dose: 3 rounds × 250 rollouts, 10-epoch fine-tunes, data still 70–80 % expert, selection by validation MSE (which does not track success). Do: retrain or fine-tune longer, weight learner states equally, select checkpoints by closed-loop dev success, run 5–10 rounds, compare at equal expert-label budget vs BC-500/1000. Variants: HG-DAgger, DART noise injection during demos. |
| Cheap strong baseline | **BC + random-shift augmentation** (DrQ-style, pad 4) | Not tried yet; often closes much of a visual BC gap; one config flag. |
| Strong offline baseline | **Diffusion Policy** or an action-chunking (ACT-style) head | The standard 2023–26 visual-IL baseline. Caveat: our classifier-head test showed multimodality is a minor cause here (+3.5 pts visual, n.s.), so expect a modest gain. Action chunking may help more with late, compounding errors. |
| Analysis / ablation | Visual GAIL done right: separate or detached encoders, D with augmentation + GP, absorbing state, ROT-style decaying BC; ideally DrQ-v2/SAC, ≥ 500k steps | Framed as "why adversarial IL underperforms when the expert is queryable" (§2.3 is a clean, novel mechanism to show). |
| Optional | IQ-Learn or SQIL from pixels | Non-adversarial, easier to train than GAIL. Only if time allows. |

**Publishable angle:**
- The expert-query-budget curve: BC vs BC + augmentation vs DAgger variants vs visual GAIL, all against the privileged teacher.
- The CBF filter as the student's safety shield.
- The discriminator-sign result (§2.3) as the mechanistic explanation of the AIL failure.

---

## 5. Concrete next steps

1. **Fix the recipe bugs in `train_gail.py`, cheap and needed for any fair claim:**
   - separate or stop-gradient critic encoder + critic warm-up;
   - truncation bootstrapping;
   - clipped action into D;
   - more D steps (16–32/iter) with random-shift augmentation + GP or spectral norm.

   Then re-run 3 seeds. Expected: no collapse, ≈ BC. That replaces "GAIL collapses" with the correct story.
2. **Run BC + random shift** at 250 and 1000 demos (3 seeds).
3. **Strengthen visual DAgger** as described in §4 and make it the headline comparison.
4. **Optional:** a pixel-AIL arm on DrQ-v2 + patch or detached discriminator, ≥ 500k steps (overnight on MPS).
5. **Update `RESULTS.md` §1.** The "discriminator collapse" mechanism is incomplete. The collapse comes from critic gradients through the shared encoder (§2.1); the discriminator was under-trained (§2.2) and, when trained, rewards the wrong states (§2.3).

## 6. Outcome of the fixes (2026-12-17, locked test)

- **Fixes applied:** steps 5.1 critic detach + warm-up, timeout bootstrap, clipped D action, 16 D steps/iter with random shift. GP was **not** used: offline, shift + GP 10 flattened D to 50.5 %.
- **Result:** final iterate **57.8 ± 2.4 %** vs BC 57.3 ± 1.7 % (original: 10.3 %); dev-selected 57.3 ± 2.9 %. n.s. per seed; density sweep equal to BC.
- **Random-reward control (s42):** 64.0 / 61.5 %, i.e. no worse.
- **Conclusion:** the collapse was the recipe bug, and with it fixed GAIL ≈ BC; the discriminator signal adds nothing here. Full record: BUILD_LOG E7.
- **Follow-up (§4 recommendation done):** visual DAgger v2 reaches 72.5 ± 1.1 % on the locked test. That is +15 over BC and +7 over a demos-only control (both 3/3 sig.). BC + random shift alone gives 65.8 %. See BUILD_LOG E8 and RESULTS §6b.

## Sources

- PatchAIL (Liu et al., ICLR 2023): https://arxiv.org/abs/2302.00965
- TRAIL (Zolna et al., CoRL 2020): https://arxiv.org/abs/1910.01077
- OPIfVI (Cheng et al. 2021): https://arxiv.org/abs/2111.04345
- V-MAIL (Rafailov et al., NeurIPS 2021): https://arxiv.org/abs/2107.08829
- DrQ-v2 (Yarats et al. 2021): https://arxiv.org/abs/2107.09645
- ROT (Haldar et al. 2022): https://arxiv.org/abs/2206.15469
- DAC (Kostrikov et al. 2019): https://arxiv.org/abs/1809.02925
- What Matters for AIL (Orsini et al. 2021): https://arxiv.org/abs/2106.00672
- AIRL (Fu et al. 2018): https://arxiv.org/abs/1710.11248
- Learning by Cheating (Chen et al. 2019): https://arxiv.org/abs/1912.12294
- RMA (Kumar et al. 2021): https://arxiv.org/abs/2107.04034
- Lee et al. 2020, legged locomotion: https://arxiv.org/abs/2010.11251
- Swamy et al. 2021, moment-matching IL theory: https://arxiv.org/abs/2103.03236
- HG-DAgger: https://arxiv.org/abs/1810.02890
- Diffusion Policy (Chi et al. 2023): https://arxiv.org/abs/2303.04137
- ACT (Zhao et al. 2023): https://arxiv.org/abs/2304.13705
- IQ-Learn: https://arxiv.org/abs/2106.12142
- SQIL: https://arxiv.org/abs/1905.11108
