# Newcomer versus experienced-partner exploration

2026-12-06; goal active. Own material reward only, all agents learn, no social weight or team-based policy selection.

Two new mixed schedules complete the reset-newcomer 2x2 factorial: newcomer restart/partners low (`new_high`), and newcomer low/partners restart (`partners_high`). Restart means epsilon 0.6 declining to 0.05 over 24k steps; low means constant 0.05. Both-high data come from `directed_adaptation_v1` (adapting only); both-low from `directed_low_exploration_v1` (reset only). The 72 new and 72 existing runs share source policies, focal roles, training world/RNG seeds, 30k durations, and five 1920-step evaluation worlds. Each selector still has only three independent source training seeds.

The new per-agent schedule module leaves older source modules unchanged. Tests verify exact equivalence of all-high and all-low masks to existing scalar schedules, mixed-mask reproducibility and shape validation. Accountants check own rewards, recipient transfers, paired source/world data and payoff summaries.

Run with `PYTHONPATH=src`:

```powershell
python scripts/directed_asymmetric_pilot.py
python scripts/verify_directed_asymmetric.py
python scripts/directed_asymmetric_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

The report includes group income, useful newcomer service (actual route-load removal), own income changes and every source-seed mean. Own change compares against the original trained actor, not against a unilateral no-help alternative. Useful service with immediate cost does not establish a cumulative sacrifice or internal preference. Factorial schedule effects diagnose learning conditions, not reciprocity or task realism.

Remaining limits: world restarts before adaptation, trajectories can desynchronize random-number streams, ideal public route gauges, abstract self-service exclusion, no partner identity/help history, no collision/manipulation/flight physics, and discounted training versus undiscounted reporting. Next evidence must address fresh source seeds and help-specific counterfactual returns, rather than selecting the highest team-return schedule as the answer.

## Results

| Selector | Newcomer restart | Partners restart | Mean total return | Useful newcomer service / 18 |
|---|---|---|---:|---:|
| Random | No | No | 1751.4 | 0 |
| Random | No | Yes | 1858.4 | 3 |
| Random | Yes | No | 1613.9 | 6 |
| Random | Yes | Yes | 2000.3 | 14 |
| Learned | No | No | 872.7 | 4 |
| Learned | No | Yes | 878.8 | 3 |
| Learned | Yes | No | 1412.5 | 3 |
| Learned | Yes | Yes | 957.6 | 8 |

The learning environment produced by partners matters, and task return is not a proxy for newcomer helping. In the learned-selector case, the higher-return newcomer-only restart condition produces fewer useful helpers than both-restart. This does not itself identify free-riding incentives; a help-specific counterfactual is still required. These counts are correlated role/run interventions within only three source seeds, not independent population estimates.

91 regression tests passed, including uniform schedule-mask equivalence. 5040 new accounting records, 72 payoff deltas and paired source/world checks passed, with six browser layout checks. All cases remain available; no schedule or checkpoint was selected by group return for an emergence claim.
