# Retained-knowledge control for newcomer adaptation

2026-12-06. Goal active. This control revises interpretation of the prior newcomer study; it does not introduce social reward.

The prior 72 adaptation runs reset one actor's Q function. The new 72 controls retain all source Q functions, pairing source seed, role, training-world seed, RNG seed, learning mask, exploration schedule, duration and evaluation worlds exactly. Source policies are the same 120k checkpoints. The only intervention difference is focal initialization. Both arms start new worlds and restart epsilon at 0.6, decaying to 0.05; neither is ordinary continuous low-epsilon learning. Once trajectories differ, random-number consumption may diverge.

The primary comparison is reset minus retained knowledge within a pair. Comparisons against original source performance are also shown but do not isolate the reset effect. When all actors update in the retained condition, the nominal focal role only indexes another training seed, not a distinct learning mask. Actor/run replicates and evaluation worlds are not additional independent source training seeds.

Run with `PYTHONPATH=src`:

```powershell
python scripts/directed_retained_control.py
python scripts/verify_directed_retained.py
python scripts/directed_retained_report.py
python scripts/private_reward_index.py
```

All source learning code is unchanged. Validation checks all accounting records and source hashes, exact frozen-partner policies, identical source evaluation data and paired training-world seeds, and all reported reward deltas. Raw outputs, learned Q functions, paired differences and a readable Hebrew report are in `examples/directed_retained_control_v1/`.

This addresses an explicit confound in the prior report. It still does not distinguish exploration restart from ordinary continuing learning or world restart. A low-exploration continuation control is the next priority before attributing deterioration to social dynamics, or introducing more complex partner models. No claim of reciprocity, stability, novelty or internal altruistic preference follows from the control alone.

## Results and validation

| Selection / partner updates | Source | Retained | Reset |
|---|---:|---:|---:|
| Random / frozen exploring | 2325.7 | 2271.8 | 2327.6 |
| Random / adapting | 2325.7 | 1545.2 | 2000.3 |
| Learned / frozen exploring | 1833.5 | 1794.2 | 1699.5 |
| Learned / adapting | 1833.5 | 1242.9 | 957.6 |

Resetting knowledge has no uniform direction across selectors. Deterioration under joint updating also occurs with knowledge retained. These results qualify the previous replacement interpretation rather than demonstrating punishment or reciprocity.

5040 accounting records, 36 frozen-policy comparisons and all 72 payoff deltas passed, alongside paired source evaluations/training seeds and six browser checks. The accounting verifier uses absolute tolerance 1e-8 to accommodate accumulated floating-point residuals near zero (one observed residual was 5.55e-16); this is far below the 0.4 service cost. No production learning code changed.
