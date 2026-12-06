# Memory-preserving counterfactuals with feasible personal work

2026-12-06. Goal active. All ten history-enabled 120k source checkpoints, five fresh worlds each. No outcome-based source selection.

Within 3840 search steps, take the first service per actor that is both personally work-feasible and has service-decision Q margin above WORK/WAIT greater than 1e-8. Search returns 59 eligible states out of 300 actor-world opportunities (30 random-selector, 29 learned-selector). Missing cases are retained. The criterion concerns the policy's choice, not the action's eventual benefit.

Clone the entire world and pre-decision memory. Compare SERVICE, WORK and one-step WAIT. Update memory to the actual forced action in each branch, then resume frozen policies. Three continuation replicates per state use common time/actor RNG keys across alternatives. Record raw and gamma .99 discounted returns at 1/100/500/1920/3840 steps. Each case is averaged over its three continuations before classification; also record cases with the same sign pattern in every continuation. These are descriptive signs, not confidence intervals.

## Outcomes at 3840 steps versus WORK

| Selector | States | Mutual raw mean | Costly raw mean | Costly in all 3 raw | Mutual discounted mean | Costly discounted mean | Costly in all 3 discounted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 30 | 4 | 9 | 2 | 3 | 19 | 7 |
| Learned | 29 | 6 | 14 | 8 | 2 | 24 | 17 |

Thus 23/59 states show costly benefit to others on mean raw returns, and 10 retain that pattern in all three continuations. Discounted counts are 43 and 24. No raw mutual-benefit case retains both positive signs in all three continuations. Three samples are insufficient to establish expected values precisely, and states share source policies/seeds.

This is stronger behavioral evidence than blocked-work service: the alternative WORK is feasible, the chosen action reflects a strict learned value preference, and the state includes memory. It does not establish internal altruistic preference, convergence, optimality, or robust reciprocity. Value approximation, state aggregation and nonstationary training remain explanations. For the random selector, the Q service decision averages recipients, while the intervention fixes the actually drawn recipient, further limiting per-state calibration claims.

## Video

`replay_comparison/index.html` renders native ground-robot motion side by side for SERVICE and WORK. Source selection is the first declared method (random), first source seed (1301), first world (4500000), lowest eligible actor (1), continuation 0. Selection is not based on outcome. The video shows 500 seconds at 40x, with absolute state and personal/other return increments. Both endpoints exactly match stored experiment branches. It is an abstract ground service model, not flight or contact/repair physics.

Validation: 101 tests passed, including natural-rollout search equivalence, memory updates under forced actions and exclusion of tied values. All source/policy hashes, 2655 branch metric records, 177 continuation replicates, feasible-work checks and reported payoff deltas passed. Nine browser report/video checks passed; video endpoints match numerical branches.

Run with `PYTHONPATH=src`:

```powershell
python scripts/directed_history_probe.py
python scripts/verify_directed_history_probe.py
python scripts/directed_history_probe_video.py
python scripts/directed_history_probe_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Outputs: `examples/directed_history_probe_v1/`. Next evidence should distinguish poor value estimation from persistent behavioral contribution and test dependence/information controls with memory. No social reward is introduced and no thesis or originality claim is selected.
