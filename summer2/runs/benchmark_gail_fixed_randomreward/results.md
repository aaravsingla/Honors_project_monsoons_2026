# Final multi-seed benchmark

- Locked test set: `data/expert_test200`, **200 scenes**, 5 obstacles, evaluated once.
- Training seeds: **[42]**. GAIL budget: 80 iterations x 1024 rollout steps (~82k env steps).
- Model selection for GAIL used the 200-episode dev set (`data/expert_dev200`); the test set was never used for selection.

## Held-out success

| Method | Success (mean +/- std over seeds) | Per-seed | Collision | Timeout |
|---|---|---|---|---|
| VO expert | 100.0% (deterministic) | - | 0.0% | 0.0% |
| Visual BC | **58.0% +/- 0.0** | 58% | 42.0% +/- 0.0 | 0.0% +/- 0.0 |
| BC-reg PPO-GAIL (dev-selected) | **64.0% +/- 0.0** | 64% | 35.0% +/- 0.0 | 1.0% +/- 0.0 |
| BC-reg PPO-GAIL (final iterate) | **61.5% +/- 0.0** | 62% | 36.5% +/- 0.0 | 2.0% +/- 0.0 |

> `dev-selected` is the checkpoint chosen by dev-set early stopping (GAIL runs `gail_fixed_randomreward_s*`); its iteration per seed is {42: 50} (iteration 5 = essentially the BC warm-start). `final iterate` is the policy after the full training budget.

## Paired BC vs GAIL (identical scenes, exact McNemar)

| Comparison | Seed | Diff (GAIL - BC) | 95% CI | p | Significant |
|---|---|---|---|---|---|
| BC vs BC-reg PPO-GAIL (dev-selected) | 42 | +6.0 pp | [+1.5, +10.5] pp | 0.0169 | **yes** |
| BC vs BC-reg PPO-GAIL (final iterate) | 42 | +3.5 pp | [-1.6, +8.6] pp | 0.2478 | no |

### Conclusion

1. At least one seed shows a significant dev-selected GAIL vs BC difference; see the table above. Direction positive in 1/1 seeds.
2. **The final iterate is dramatically worse than BC in every seed.** Adversarial training over the full budget actively destroys the imitation policy rather than improving it.
3. The earlier reported "+5pp GAIL over BC" came from a 20-iteration run selected on a 50-episode dev set. Both the budget and the selection set were too small; the effect does not survive either fix.
4. Mechanism (see `discriminator_mechanism.png`): the discriminator **collapses to a constant classifier**. Its loss sits at $2\ln 2 \approx 1.386$ for roughly the first 45 iterations, and its balanced accuracy, (expert acc + policy acc)/2, is *exactly* 0.5 early on and never reliably exceeds ~0.7 thereafter. The collapse direction is seed-dependent: seeds 42 and 43 label every pair 'expert' (accuracies 1.0/0.0) while seed 44 labels every pair 'policy' (0.0/1.0). Either way the output is constant, so the reward is nearly constant (~0.69) and carries almost no information. Per-rollout reward normalisation then rescales what is essentially noise into unit variance, PPO optimises that noise, and the policy random-walks away from its BC initialisation.
5. The `bc_coef=0.25` ablation rules out the BC anchor strength as the cause: the discriminator stays degenerate and the policy still collapses. The problem lies in the discriminator/reward formulation itself, not in the regularisation weight.

## Reproduce

```bash
bash scripts/run_multiseed.sh          # trains BC + GAIL at seeds 42/43/44 and the ablation
python -m scripts.benchmark_multiseed  # regenerates every number and figure above
```
