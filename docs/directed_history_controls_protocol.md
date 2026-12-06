# Training duration and self-service capability with own history

2026-12-06; goal active. Two comparisons are separated rather than pooling different budgets/capabilities.

**Duration:** ten history-enabled sources (two recipient selectors, five seeds) are trained continuously to 240k. At 120k their Q arrays must exactly equal the previously saved history policies. The full 120k training-metrics prefix is also checked. World, memory, RNG and option accumulators are not reset at the checkpoint. Exploration stays .05 after 24k.

**Capability:** ten matched-seed models are trained from scratch to 120k with self-service permitted. Compare these only against no-self-service 120k, not against the 240k continuation. Reward stays own delivery income minus own service cost. Adding self-service changes feasible recipients, travel geometry and dependency; it is not a pure preference intervention. Random selection still randomizes the recipient after learning whether to serve, so other-service does not demonstrate a learned preference for another agent over self.

All three conditions are evaluated on the same five fresh worlds 4700000–4700004, 3840 steps each. Record own/other service separately, all service decisions, and strict service-decision margins when personal work is feasible. Counts do not themselves measure benefit or cumulative cost. No checkpoint or condition is selected by group return.

Run with `PYTHONPATH=src`:

```powershell
python scripts/directed_history_controls.py
python scripts/verify_directed_history_controls.py
python scripts/directed_history_controls_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Outputs: `examples/directed_history_controls_v1/`. The 120k memory-aware action-cost classifications cannot be carried over to 240k without new counterfactuals. More training is not proof of convergence or corrected value estimates. Even if self-service reduces other-service, this establishes sensitivity to this capability change, not a universal statement about robots or altruism.

## Results

| Selector / condition | Mean return | Other-service starts | Self-service starts | Strict feasible other-service |
|---|---:|---:|---:|---:|
| Random, no self, 120k | 1862.2 | 2892 | 0 | 100 |
| Random, no self, 240k | 1385.7 | 2144 | 0 | 139 |
| Random, self allowed, 120k | 4934.4 | 8197 | 1616 | 138 |
| Learned, no self, 120k | 659.3 | 916 | 0 | 83 |
| Learned, no self, 240k | 1003.8 | 2664 | 0 | 18 |
| Learned, self allowed, 120k | 5613.2 | 101 | 8293 | 0 |

Service counts aggregate five seeds, five worlds and all six actors; returns average worlds and seeds. With learned recipient selection and self-service enabled, all 101 other-service starts occurred in initial unknown-memory context with zero service-decision margin. No positive-margin other-service was observed in any of the five seeds. Random-recipient other-service remains partly imposed by the random routing mechanism, so it cannot support a claim of learned choice to prefer another beneficiary.

Longer no-self training has mixed effects: strict feasible other-service rises for random selection but appears in fewer source seeds (3 to 2), and falls for learned selection while remaining in 4 of 5 seeds. Do not infer monotonic convergence, improvement, or persistence of the earlier action-cost signs.

Validation: 103 regression tests passed; all ten 120k Q arrays and full training-metric prefixes matched the prior experiment exactly; 7350 accounting records and 26,823 service events checked; six responsive browser checks passed. All source hashes matched. No social reward or group-based checkpoint selection was introduced.
