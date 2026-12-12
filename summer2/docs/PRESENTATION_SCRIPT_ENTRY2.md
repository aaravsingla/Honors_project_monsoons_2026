# Presentation script — Entry 2: comparative study of IL algorithms (about 12–15 min)

Spoken-style script. **[SHOW]** = what to put on screen. All numbers are from
`runs/il/benchmark/results.md`; the attempt history is in `BUILD_LOG.md` Part B; the full
write-up is in `IL_COMPARISON.md`.

---

## 1. The question (1 min)

> "There are four main families of imitation learning. **BC** copies the expert's actions
> offline. **DAgger** also asks the expert to label the states the learner itself visits.
> **GAIL** uses RL to match the expert's behaviour through a discriminator. **Inverse RL**,
> here AIRL, recovers the expert's reward and then optimises it.
>
> They trade off differently: expert queries, environment interaction, stability. The
> question was simple: **on a continuous-control obstacle-avoidance task, with the same
> expert and the same data, which of these actually works better, and why?** And I wanted an
> answer I'd trust, which turned out to require redesigning the study."

---

## 2. Why I redid my first version (1.5 min)

> "My first version of this comparison had results, but when I audited it, five things were
> wrong:
>
> 1. **No method beat a policy that ignores obstacles.** With a fixed start and goal, driving
>    straight at the goal scored 22 %, the same as every learner.
> 2. **The distribution-shift test was broken.** The input held exactly 5 obstacles, so at
>    10 or 15 obstacles the policy couldn't see most of them.
> 3. **GAIL had no RL step, and the 'IRL' wasn't really inverse RL.**
> 4. **One seed, and a different set of test scenes for each method.**
> 5. **Stale numbers,** including a best-iteration figure reported as the result.
>
> So I rebuilt it with a rule: the comparison has to *mean* something before I compare
> anything."

---

## 3. Designing a task where the comparison means something (2 min)

**[SHOW]** the difficulty table:

| Obstacles | Expert | Straight to goal |
|---|---|---|
| 5 | 98 % | 48 % |
| **8** | **97 %** | **32 %** |
| 10 | 92 % | 24 % |
| 15 | 81 % | 10 % |

> "Three design changes.
>
> **Random start and goal**, at least 6 apart, so a straight line usually hits something.
>
> **A lidar observation:** 32 range rays plus the goal direction. It sees *every* obstacle
> however many there are, so a density-shift test is valid.
>
> **Choosing the difficulty from data.** I measured the expert and the straight-line baseline
> at several densities and trained at 8 obstacles. The expert is near perfect, and there's a
> 65-point gap that a learner can only close by genuinely avoiding obstacles.
>
> The expert is a Velocity-Obstacle controller with exact geometry. I vectorised it for a 10×
> speed-up, and verified it was **bit-identical** on 8,251 states and on both previously
> saved datasets, because you never change a data generator without proving it.
>
> Protocol: 200 expert demonstrations; a dev set of 100 scenes for any choice I make; a
> **locked test set of 200 scenes, evaluated once**; 3 training seeds per method;
> identical scenes for everyone; paired McNemar tests."

---

## 4. The four methods (2 min)

**[SHOW]** one line each:

```
BC      : MSE on expert (state, action)                        offline
DAgger  : BC → learner drives → expert labels its states → retrain (×10)
GAIL    : PPO policy, reward = discriminator "looks expert" score
AIRL    : like GAIL, but discriminator = g(s) + γh(s') − h(s)  → g is a recovered reward
```

> "All four share the same network size, a 2 × 256 MLP, and the same demonstrations.
>
> DAgger does 10 rounds of 20 learner episodes, with every visited state labelled by the
> expert. GAIL and AIRL use PPO with 16 parallel environments, and a discriminator with a
> gradient penalty to keep it from overpowering the policy. AIRL's discriminator is
> structured so that part of it, g(s), is a reward function, so this is genuine inverse RL."

---

## 5. The adversarial methods failed, and how I worked through it (3 min)

> "BC and DAgger worked on the first try. GAIL and AIRL didn't, and how I handled that is
> probably the most useful part of this project.
>
> **Attempt 1, from scratch:** about 5 % success, and most rollouts ended in **collisions
> (57–86 % on average per run)**. That pattern pointed to a known issue: the discriminator's reward is
> mostly negative early on, and when every step costs you, the best strategy is to end the
> episode, so the agent learns to crash. This is *termination bias*.
>
> **Attempt 2, two textbook fixes, one seed each.** First, an always-positive reward:
> collisions dropped to near zero but **timeouts rose to 88 %, peaking at 100 %**. Now staying alive pays, so it
> loiters and never enters the goal. That's the opposite bias. Second, the DAC absorbing
> state: the absorbing value is the reward divided by 1 − γ, which amplified the
> discriminator's noise a hundredfold. It swung from −79 to +375.
>
> **Attempt 3, start from BC instead:** the policy starts at 59 % and **decays as soon as
> training starts**. The noisy, moving reward erodes a good policy.
>
> **Attempt 4, test the two remaining explanations.** Is it just sample size? GAIL from
> scratch for 3 million steps climbs to 17 %: it learns, but very slowly. Is the
> fine-tuning too aggressive? A 10× lower learning rate slows the erosion, from 56 % down to
> about 42 %. That was the best on the dev set, so I froze it as the final recipe for both
> GAIL and AIRL. **The choice was made on dev data only, before touching the test set.**
>
> Every attempt is kept with its exact config and logs."

---

## 6. Results (2.5 min)

**[SHOW]** the test table, then `density_sweep.png`.

| Method | Test success | Final iterate |
|---|---|---|
| VO expert | 95.0 % | |
| Straight to goal | 33.5 % | |
| **BC** | **52.0 ± 0.7 %** | |
| **DAgger** | **55.5 ± 1.8 %** | 54.5 % |
| **GAIL** | **52.0 ± 3.3 %** | 31.7 % |
| **AIRL** | **45.7 ± 7.0 %** | 5.8 % |

> "Four findings.
>
> **One: every learner genuinely avoids obstacles.** They are 12 to 22 points above the
> straight-line baseline, which my first version couldn't show.
>
> **Two: DAgger helps only a little.** +3.5 points. The pooled test gave p = 0.0075, but that
> test treats the same 200 scenes across 3 seeds as 600 independent pairs. **Per seed, it's
> significant in only one of three**, so I report it as small and not robust. I caught that
> in my own analysis.
>
> **Three: adversarial imitation doesn't beat BC.** GAIL's best checkpoint ties BC, but only
> because dev selection picks an early iteration that is still basically BC; train longer
> and it falls to 32 %. AIRL falls to 6 %. This independently reproduces what I found in my
> visual GAIL work, with a different observation, task and implementation.
>
> **Four: distribution shift hurts everyone the same.** From 3 to 15 obstacles, BC goes from
> 84 % to 15 % and DAgger from 85 % to 17 %, while the expert only falls from 100 % to 78 %."

**[SHOW]** `airl_reward_map.png`.

> "And one positive surprise. AIRL's *recovered reward* makes sense: it peaks around the goal.
> So inverse RL did learn *what* the expert wants. The failure is in turning that reward into
> a policy with PPO."

---

## 7. Why these results (1.5 min)

> "**The 40-point gap to the expert is an information gap.** The expert plans with exact
> geometry two seconds ahead, and every learner sees only 32 range readings. All methods hit
> the same ceiling.
>
> **DAgger's gain is small** because each round adds about 800 relabelled states to 11,000
> expert ones, and BC's errors here look more like limited capacity and sensing than drift
> away from the expert's states. More on-policy data doesn't fix those.
>
> **GAIL and AIRL fail for structural reasons.** The discriminator is hard to keep balanced: it
> either collapses or dominates. The reward's sign biases episode endings: negative makes the
> agent crash, positive makes it loiter. The reward keeps moving, which erodes a good start.
> And on-policy PPO is very sample-hungry.
>
> **BC wins** because it gets a direct, stable signal, the exact expert action for each
> state, while GAIL gets that signal indirectly, through a second network that is itself
> learning."

---

## 8. Limitations and next steps (1 min)

> "Limits: a 2-D point-mass simulator with an ideal lidar, static obstacles, one dataset size,
> and adversarial methods tuned within a modest compute budget. GAIL and AIRL are BC
> warm-started, which I disclose.
>
> Next: off-policy, non-adversarial imitation such as SQIL or IQ-Learn, which avoid both the
> discriminator and PPO's sample cost; fixing BC directly with noise-injected demos (DART) and
> a multimodal policy that doesn't average 'go left' and 'go right'; a demonstration-scaling
> study; and measuring compounding error along trajectories."

---

## 9. Close (30 s)

> "What I took away: **the experiment design mattered more than the algorithms.** My first
> version's results were meaningless until the task required avoidance and the observation
> survived distribution shift. Within a sound design, BC is a strong baseline, DAgger adds a
> little, and adversarial imitation is fragile, and I can show exactly where and why it
> broke."

---

## Delivery notes

- **The emotional centre is §5.** Hypothesis, probe, result, next hypothesis. Tell it as a
  story, not a list.
- **Say "best checkpoint is basically BC"** before they ask why GAIL ties BC.
- **Mention the per-seed correction yourself.** It signals statistical honesty.
- **Never say "GAIL doesn't work".** Say "it didn't beat BC within this budget and these
  fixes."
- **If time is short,** compress §2 and §4. Never cut §3, §5 or §7.
