# Why GAIL and AIRL underperform here: diagnosis, evidence and fixes

Written 2026-12-17. Scope: the LiDAR IL comparison (Entry 2: `scripts/il_train.py`, `configs/il.yaml`).

Probe code: `scripts/ail_probe/`.
- `il_probe.py` is `il_train.py` plus ablation switches. All defaults are unchanged.
- `offline_disc.py` is the offline discriminator test.
- `logs/` holds every probe run.

**How to read the probe numbers.** All probes use seed 0 unless noted, with 200 iterations and success measured on 100 dev scenes. One dev measurement has about ±10 pp of noise, so treat the probes as directional evidence, not final results. The BC warm start scores 59 % on dev.

---

## 1. Verdict

It is not one problem. Each item below is labelled with its kind.

| # | Cause | Type | Evidence |
|---|---|---|---|
| 1 | **The task gives a per-step discriminator almost nothing to detect.** BC's actions are near-expert at almost every state. Its failures (crashes) come from a few critical decisions, and the states just before a crash look like expert states. | Setup (fundamental) | Offline test (§2): even an unregularised D reaches only 65 % held-out accuracy. |
| 2 | **GP = 10 on unnormalised observations flattens D completely.** The reward then carries zero information about crashes. | Tuning / implementation | Offline: with GP = 10, accuracy is 55 % and the crash gap is **0.00**. Online: D loss stays near 1.386 (chance) for all 400 iterations of the final GAIL runs. |
| 3 | **PPO on a near-noise reward random-walks the policy away from BC.** Nothing anchors it to the warm start. Reward and advantage standardisation guarantee full-size steps whatever the signal strength. | Recipe | A random-reward control erodes 57 → 17 %, and GAIL erodes 56 → 44 %. Adding a BC loss holds 52–61 % for the whole run. |
| 4 | **Termination bias (AIRL especially).** The AIRL reward is clearly negative (about −0.8 per step), so crashing early increases the return. Collision rate rose 46 → 80 %. | Setup + recipe | Removing the termination signal **and** adding a BC loss lifts AIRL to 55 % at iteration 200 (baseline 18 %). Either one alone does not. |
| 5 | **Ceiling: the expert is not fully imitable from this observation.** DAgger with only **10** demonstrations gets 56 % on dev, the same as with 200. No IL method passes about 60 %, so GAIL had little room to win. | Setup | §3.3 |
| 6 | Smaller implementation issues: action tell, analytic V_abs, AIRL log-prob clamp, D size and learning rate. | Implementation | §4 |

**The side-chat answer was partly wrong.** "The judge wins too fast" does **not** describe the final GAIL runs: there the judge is at chance. It describes only some from-scratch and absorbing-state attempts (B4/B5). "More training didn't help" is correct, and the reason is items 1–3.

---

## 2. Offline test: is there a signal to learn?

**Method.**
1. Roll out the BC-initialised stochastic policy, exactly as GAIL starts: 300 scenes, 12.7k transitions, 54 % success.
2. Train D against the 11.2k expert pairs.
3. Measure held-out accuracy.
4. Measure the **crash gap**: mean logit reward on states ≤ 5 steps before a crash, minus the mean on safe states. A useful reward needs a large negative gap.

| Discriminator | Held-out acc | Crash gap | Reward std |
|---|---|---|---|
| **GP = 10 (as used)** | 0.555 | **+0.00** | 0.22 |
| GP = 1 | 0.573 | −0.01 | 0.26 |
| GP = 0.1 | 0.620 | −0.03 | 0.34 |
| GP = 0 | 0.655 | −0.22 | 0.77 |
| GP = 10 + obs normalisation | 0.591 | −0.02 | 0.22 |
| GP = 0, state-only | 0.637 | −0.03 | 0.64 |
| GP = 10, state-only | 0.511 | 0.00 | 0.00 |

**What this shows.**
- **Even at best (GP = 0), the gap is −0.22 against a reward std of 0.77.** The reward barely tells pre-crash states from safe ones.
- This is the core setup reason: occupancy matching per step cannot see the mistake that matters. The VO expert also drives close to obstacles, so "near an obstacle" is not a non-expert feature. The difference between a pass that works and a crash is a small, late action difference.
- **GP = 10 removes even that remainder.** On 35-D inputs in [0, 1] (per-dimension std about 0.3), the penalty makes D almost constant. That explains why the final runs logged D loss ≈ 2 ln 2.

---

## 3. Online ablations (`scripts/ail_probe/logs/`)

### 3.1 GAIL: dev success at iterations 20 → 100 → 200

| Run | 20 | 100 | 200 | Reading |
|---|---|---|---|---|
| Final recipe (`runs/il/gail_s0`) | 56 | 45 | 44 | erodes |
| **Random reward (control)** | 57 | 24 | **17** | PPO alone wrecks BC |
| GP = 0 | 55 | 47 | 44 | same as baseline |
| GP = 1 | 56 | 47 | 48 | same |
| No reward std normalisation | 58 | 42 | 46 | same |
| Ignore termination | 58 | 35 | 22 | worse |
| **+ BC loss (coef 1)** | 59 | 55 | 52 | **holds** |
| **GP = 0 + BC loss** | 58 | 58 | 55 | holds |
| GP = 0 + BC loss, seed 1 | 57 | 56 | 57 (best 61) | holds |
| GP = 0 + BC loss + ignore termination | 55 | 57 | 56 (best 61) | holds |

**Reading.**
- GAIL's reward does carry *some* signal: it beats random, 44 vs 17.
- That signal is too weak to improve on BC.
- Only the BC anchor stops the erosion. No reward or discriminator knob alone does.

### 3.2 AIRL: dev success at iterations 20 → 100 → 200

| Run | 20 | 100 | 200 | Reading |
|---|---|---|---|---|
| Final recipe (`runs/il/airl_s0`) | 45 | 35 | 18 | collapses; collisions → 80 % |
| Fixed log-std (no entropy growth) | 34 | 35 | 14 | rising std is not the cause |
| Reward = f (no −log π) | 40 | 9 | 3 | loiters: timeouts up to 83 % |
| + BC loss | 53 | 44 | 37 | partial |
| Ignore termination | 44 | 7 | 19 | partial |
| **Ignore termination + BC loss** | 60 | 59 | **55** | **holds** |

**Reading.**
- AIRL has an *active* bias, not just noise: the reward sign interacts with episode endings.
- Making the reward more negative (the −log π term) drives crashes. Making it positive (plain f) drives loitering.
- Only removing the termination signal **and** anchoring to BC works.

### 3.3 Few-demo regime (10 demos ≈ 560 pairs, seed 0)

| Method | Dev success |
|---|---|
| BC | 20 % |
| GAIL (GP = 0 + BC loss) | 27 % final, 31 % best |
| GAIL (GP = 0 + BC loss + ignore termination) | 22 % final, 31 % best |
| **DAgger** (10 demos + expert queries) | **56 %** |

**Reading.**
- GAIL does gain over BC when demonstrations are scarce, by about 7–11 pp. That is one seed, so it is not yet a result.
- DAgger with 10 demos matches 200-demo performance. Two conclusions follow:
  - an interactive expert beats any amount of offline adversarial learning here;
  - the ~55–60 % ceiling is an observation/representation limit, not a data limit.

---

## 4. Implementation audit against standard practice

Standard practice: Orsini et al. 2021; DAC (Kostrikov et al. 2019); the `imitation` library; Jena et al. 2020; ROT (Haldar et al. 2022).

| Item | Ours | Standard | Impact here |
|---|---|---|---|
| D regulariser | zero-centred GP **10**, wrt obs only | spectral norm, or GP λ ≈ 1; dropout 50/75 %; obs normalised first | **High**: GP = 10 zeroes the signal (§2) |
| Observation normalisation | none (raw [0, 1]) | (x − μ)/max(σ, 1e-3) into policy, critic and D (Orsini: often matters more than the reward choice) | medium |
| D architecture and learning rate | 2×256 tanh, lr 3e-4, 4 passes (32 steps per iteration) | 1×64, lr 3e-5 with a regulariser | low now (D is not saturating), but matters once GP is lowered |
| Action fed to D | pre-clip `tanh` output; **28 %** of policy actions have ‖a‖ > 1, expert never | the action the env actually executes (clipped) | a free tell for D; medium once D is stronger |
| BC warm start | yes, then **no BC loss** | annealed BC loss (Jena: α_t = 0.933^t) or a BC/Q-filter term (ROT); otherwise a known collapse mode (Orsini, Jena, Sasaki) | **High**: the main GAIL fix (§3.1) |
| Termination | logit reward on variable-length episodes, no absorbing state (dropped) | DAC absorbing state with V **learned through the critic**, or a fixed horizon (`imitation` refuses variable horizons by default) | **High for AIRL** |
| Absorbing-state attempt (B5) | analytic `V_abs = r_abs/(1−γ)` | DAC bootstraps through s_a in the critic; the paper reports the analytic version as "much less stable" | explains why B5 blew up (×100 noise); the idea itself was not refuted |
| AIRL expert log π | `atanh(clamp(a, ±0.999))` on a tanh-box policy; 3 % of expert samples hit the clamp, 21 % have a component > 0.95 | log π in a matching action parameterisation | adds variance to the AIRL logit |
| RL algorithm | on-policy PPO, 2048 steps per iteration | off-policy SAC/TD3 (DAC; Orsini's best config) | sample efficiency; explains why from-scratch needs > 3M steps |
| Critic warm-up | 10 iterations | ✓ standard | fine |
| GAE, timeouts, shaping γ, h(s_T) = 0 | ✓ correct | ✓ | fine; no bugs found |

**No correctness bugs** were found in GAE, truncation handling, AIRL shaping or the PPO loss. The problems are recipe choices and one over-strong regulariser.

---

## 5. What to do, in priority order

1. **Adopt "GAIL + BC loss" as the adversarial recipe.** It is standard (Jena et al. 2020; the summer project already used `bc_coef = 2`).
   - Use `bc_coef ≈ 1`, ideally annealed.
   - For AIRL, also remove termination bias (step 3).
   - This turns "GAIL/AIRL erode BC" into "GAIL/AIRL ≈ BC". That is the honest expected result with 200 full demos (DAC: "with full trajectories, BC is competitive with GAIL").
2. **Fix the discriminator.**
   - Normalise observations.
   - Use spectral norm or GP ≈ 1 instead of 10.
   - Shrink D to 1×64 with lr 3e-5.
   - Feed it the clipped action.
   - Log the crash gap as a diagnostic: is D's reward lower before crashes?
3. **Handle termination properly**, in one of two ways:
   - a fixed horizon: after a collision, freeze the robot until step 300; at the goal, stay there; or
   - DAC absorbing state with the absorbing value learned by the critic, not computed analytically.

   Then re-test AIRL.
4. **Run the experiment where AIL should win:** 5 / 10 / 25 demos × 3 seeds, BC vs GAIL+BC vs DAgger. The probe suggests a GAIL > BC gap at 10 demos.
5. **Optional, if time permits:**
   - an off-policy DAC (SAC + absorbing state);
   - a non-adversarial baseline: SQIL or IQ-Learn (stable), or PWIL (fixed reward, no discriminator).
6. **Report the ceiling honestly.** DAgger at 10 demos ≈ at 200 demos, so the 95 % → 55 % gap is observability or representation. Candidate causes:
   - the VO expert uses exact geometry and argmin discontinuities;
   - 32 static rays and no velocity history.

   GAIL cannot fix that. Next levers are richer observations (ray history, more rays), a multimodal or larger policy, or an expert whose decisions are a smoother function of the LiDAR.

### Claims safe to make in the report

- "Plain GAIL/AIRL fine-tuning erodes a BC warm start. We traced this to a near-zero discriminator signal (GP over-regularisation; per-step indistinguishability of BC failures) plus termination bias for AIRL. Adding a BC loss (and, for AIRL, removing termination bias) prevents the erosion, but does not beat BC with 200 full demonstrations, consistent with Ho & Ermon 2016 and Kostrikov et al. 2019."
- The 10-demo result can be mentioned only as preliminary until it is run over multiple seeds.

### Sources

- Orsini et al. 2021, *What Matters for Adversarial Imitation Learning?*: https://arxiv.org/abs/2106.00672
- Kostrikov et al. 2019, DAC: https://arxiv.org/abs/1809.02925
- `imitation` library, variable-horizon warning: https://imitation.readthedocs.io/en/latest/main-concepts/variable_horizon.html; benchmark paper: https://arxiv.org/abs/2211.11972
- Jena et al. 2020, BC-regularised GAIL: https://arxiv.org/abs/2001.07798
- Haldar et al. 2022, ROT ("Watch and Match"): https://arxiv.org/abs/2206.15469
- Fu et al. 2018, AIRL: https://arxiv.org/abs/1710.11248
- Ho & Ermon 2016, GAIL: https://arxiv.org/abs/1606.03476
- SQIL https://arxiv.org/abs/1905.11108; IQ-Learn https://arxiv.org/abs/2106.12142; PWIL https://arxiv.org/abs/2006.04678
