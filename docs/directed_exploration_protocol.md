# Exploration schedule control

2026-12-06. Goal active; no social reward or team-return checkpoint selection.

72 new runs cross two recipient selectors, three 120k source seeds, six focal-role/run seeds and retained/reset focal Q. Every actor updates for 30k steps. All use constant epsilon 0.05. Each run is paired with the previously saved all-updating run having the same initialization, source, role, training world/RNG seed and evaluation worlds, but epsilon restarted at 0.6 and decayed to 0.05. The schedule is the only paired intervention change. Fresh worlds remain a common limitation; RNG streams can diverge after different trajectories.

The original adaptation module remains pinned so older artifact hashes remain valid. `directed_schedule.py` is a schedule-control variant. Tests verify exact equality with the legacy implementation when no schedule override is supplied, plus reproducibility, update masks and personal accounting for fixed epsilon. Training continues to use own discounted return only, gamma 0.99. Reporting uses undiscounted return over five 1920-step evaluations.

Run with `PYTHONPATH=src`:

```powershell
python scripts/directed_low_exploration.py
python scripts/verify_directed_exploration.py
python scripts/directed_exploration_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Outputs are in `examples/directed_low_exploration_v1/`. Three source seeds per method remain the independent source training units; role/run replicas and evaluation worlds do not increase that count. The intervention does not identify whether exploration influences task experience, visiting informative states or value-function drift. Evaluation itself is greedy, so differences measure learned-policy outcomes rather than immediate random-action costs at evaluation time. No finding alone establishes reciprocity or altruistic preference.

## Results

| Selector / initialization | Source | Restart exploration | Constant 5% |
|---|---:|---:|---:|
| Random / retained | 2325.7 | 1545.2 | 1851.1 |
| Random / reset | 2325.7 | 2000.3 | 1751.4 |
| Learned / retained | 1833.5 | 1242.9 | 1194.1 |
| Learned / reset | 1833.5 | 957.6 | 872.7 |

Low exploration is not a universal stability fix. Its mean effect reverses between retained and reset knowledge for the random selector, and is negative in both learned-selector cases. Source-level values are retained in the report; no significance or general population ranking is claimed. These results motivate separating newcomer exploration from experienced-partner exploration rather than optimizing a shared schedule on team return.

Validation: 89 tests passed, 5040 accounting records checked, 72 paired source/world checks and summary deltas verified, source hashes matched, six responsive browser checks passed. Tests include exact legacy-schedule equality so the added schedule module did not silently change update semantics.
