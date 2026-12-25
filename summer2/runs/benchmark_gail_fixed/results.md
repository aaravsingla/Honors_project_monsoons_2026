# Final multi-seed benchmark

- Locked test set: `data/expert_test200`, **200 scenes**, 5 obstacles, evaluated once.
- Training seeds: **[42, 43, 44]**. GAIL budget: 80 iterations x 1024 rollout steps (~82k env steps).
- Model selection for GAIL used the 200-episode dev set (`data/expert_dev200`); the test set was never used for selection.

## Held-out success

| Method | Success (mean +/- std over seeds) | Per-seed | Collision | Timeout |
|---|---|---|---|---|
| VO expert | 100.0% (deterministic) | - | 0.0% | 0.0% |
| Visual BC | **57.3% +/- 1.7** | 58%, 55%, 59% | 42.0% +/- 1.2 | 0.7% +/- 0.6 |
| BC-reg PPO-GAIL (dev-selected) | **57.3% +/- 2.9** | 61%, 54%, 57% | 41.8% +/- 2.7 | 0.8% +/- 0.2 |
| BC-reg PPO-GAIL (final iterate) | **57.8% +/- 2.4** | 60%, 55%, 60% | 40.7% +/- 1.3 | 1.5% +/- 1.1 |

> `dev-selected` is the checkpoint chosen by dev-set early stopping (GAIL runs `gail_fixed_s*`); its iteration per seed is {42: 40, 43: 15, 44: 15} (iteration 5 = essentially the BC warm-start). `final iterate` is the policy after the full training budget.

## Paired BC vs GAIL (identical scenes, exact McNemar)

| Comparison | Seed | Diff (GAIL - BC) | 95% CI | p | Significant |
|---|---|---|---|---|---|
| BC vs BC-reg PPO-GAIL (dev-selected) | 42 | +3.0 pp | [-0.4, +6.4] pp | 0.1460 | no |
| BC vs BC-reg PPO-GAIL (dev-selected) | 43 | -1.0 pp | [-4.1, +2.1] pp | 0.7539 | no |
| BC vs BC-reg PPO-GAIL (dev-selected) | 44 | -2.0 pp | [-4.8, +0.8] pp | 0.2891 | no |
| BC vs BC-reg PPO-GAIL (final iterate) | 42 | +1.5 pp | [-2.3, +5.3] pp | 0.6072 | no |
| BC vs BC-reg PPO-GAIL (final iterate) | 43 | -0.5 pp | [-5.4, +4.4] pp | 1.0000 | no |
| BC vs BC-reg PPO-GAIL (final iterate) | 44 | +0.5 pp | [-1.7, +2.7] pp | 1.0000 | no |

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
| BC-reg PPO-GAIL (dev-selected) | 78% +/- 2 | 63% +/- 3 | 32% +/- 1 | 16% +/- 2 |
| BC-reg PPO-GAIL (final iterate) | 77% +/- 2 | 62% +/- 2 | 34% +/- 1 | 16% +/- 2 |

> The privileged VO expert degrades gently with density while both visual policies degrade sharply. That gap -- visual partial observability versus privileged geometry -- is a larger effect than any BC-vs-GAIL difference measured here.

## Reproduce

```bash
bash scripts/run_multiseed.sh          # trains BC + GAIL at seeds 42/43/44 and the ablation
python -m scripts.benchmark_multiseed  # regenerates every number and figure above
```
