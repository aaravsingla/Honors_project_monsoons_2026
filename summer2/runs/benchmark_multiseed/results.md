# Final multi-seed benchmark

- Locked test set: `data/expert_test200`, **200 scenes**, 5 obstacles, evaluated once.
- Training seeds: **[42, 43, 44]**. GAIL budget: 80 iterations x 1024 rollout steps (~82k env steps).
- Model selection for GAIL used the 200-episode dev set (`data/expert_dev200`); the test set was never used for selection.

## Held-out success

| Method | Success (mean +/- std over seeds) | Per-seed | Collision | Timeout |
|---|---|---|---|---|
| VO expert | 100.0% (deterministic) | - | 0.0% | 0.0% |
| Visual BC | **57.3% +/- 1.7** | 58%, 55%, 59% | 42.0% +/- 1.2 | 0.7% +/- 0.6 |
| BC-reg PPO-GAIL (dev-selected) | **56.5% +/- 2.9** | 57%, 52%, 60% | 42.5% +/- 2.7 | 1.0% +/- 0.4 |
| BC-reg PPO-GAIL (final iterate) | **10.3% +/- 7.5** | 21%, 6%, 4% | 64.5% +/- 8.2 | 25.2% +/- 7.0 |

> `dev-selected` is the checkpoint chosen by dev-set early stopping. In every seed that is **iteration 5**, i.e. essentially the BC warm-start before adversarial training has changed the policy. `final iterate` is the policy after the full 80-iteration budget.

## Paired BC vs GAIL (identical scenes, exact McNemar)

| Comparison | Seed | Diff (GAIL - BC) | 95% CI | p | Significant |
|---|---|---|---|---|---|
| BC vs BC-reg PPO-GAIL (dev-selected) | 42 | -0.5 pp | [-3.1, +2.1] pp | 1.0000 | no |
| BC vs BC-reg PPO-GAIL (dev-selected) | 43 | -2.5 pp | [-5.7, +0.7] pp | 0.2266 | no |
| BC vs BC-reg PPO-GAIL (dev-selected) | 44 | +0.5 pp | [-3.0, +4.0] pp | 1.0000 | no |
| BC vs BC-reg PPO-GAIL (final iterate) | 42 | -37.0 pp | [-43.7, -30.3] pp | 0.0000 | **yes** |
| BC vs BC-reg PPO-GAIL (final iterate) | 43 | -49.5 pp | [-56.6, -42.4] pp | 0.0000 | **yes** |
| BC vs BC-reg PPO-GAIL (final iterate) | 44 | -54.5 pp | [-61.4, -47.6] pp | 0.0000 | **yes** |

### Conclusion

1. **The dev-selected GAIL policy is statistically indistinguishable from visual BC** on the locked test set, in every seed. This is expected: dev-set selection returns the iteration-5 checkpoint, which is barely changed from the BC warm-start. With early stopping, BC-regularized PPO-GAIL effectively reduces to BC.
2. **The final iterate is dramatically worse than BC in every seed.** Adversarial training over the full budget actively destroys the imitation policy rather than improving it.
3. The earlier reported "+5pp GAIL over BC" came from a 20-iteration run selected on a 50-episode dev set. Both the budget and the selection set were too small; the effect does not survive either fix.
4. Mechanism (see `discriminator_mechanism.png`): the discriminator **collapses to a constant classifier**. Its loss sits at $2\ln 2 \approx 1.386$ for roughly the first 45 iterations, and its balanced accuracy, (expert acc + policy acc)/2, is *exactly* 0.5 early on and never reliably exceeds ~0.7 thereafter. The collapse direction is seed-dependent: seeds 42 and 43 label every pair 'expert' (accuracies 1.0/0.0) while seed 44 labels every pair 'policy' (0.0/1.0). Either way the output is constant, so the reward is nearly constant (~0.69) and carries almost no information. Per-rollout reward normalisation then rescales what is essentially noise into unit variance, PPO optimises that noise, and the policy random-walks away from its BC initialisation.
5. The `bc_coef=0.25` ablation rules out the BC anchor strength as the cause: the discriminator stays degenerate and the policy still collapses. The problem lies in the discriminator/reward formulation itself, not in the regularisation weight.

## Robustness to obstacle density (n=100 fresh seeds per density)

Success rate, mean +/- std over training seeds.

| Method | 3 obs | 5 obs | 8 obs | 10 obs |
|---|---|---|---|---|
| VO expert | 100% | 99% | 93% | 91% |
| Visual BC | 80% +/- 2 | 64% +/- 3 | 30% +/- 1 | 14% +/- 1 |
| BC-reg PPO-GAIL (dev-selected) | 77% +/- 0 | 61% +/- 4 | 32% +/- 4 | 17% +/- 0 |
| BC-reg PPO-GAIL (final iterate) | 22% +/- 11 | 15% +/- 10 | 5% +/- 3 | 2% +/- 2 |

> The privileged VO expert degrades gently with density while both visual policies degrade sharply. That gap -- visual partial observability versus privileged geometry -- is a larger effect than any BC-vs-GAIL difference measured here.

## Reproduce

```bash
bash scripts/run_multiseed.sh          # trains BC + GAIL at seeds 42/43/44 and the ablation
python -m scripts.benchmark_multiseed  # regenerates every number and figure above
```
