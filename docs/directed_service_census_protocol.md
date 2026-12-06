# Complete service-decision census

2026-12-06. Goal active. This audit changes the characterization of learned behavior; it does not add reward shaping or force service.

All 144 reset-newcomer factorial policies were evaluated on the same three worlds used for the prior first-action study, extended to 3840 steps. Every idle decision of all six agents is counted. Every service records actor, recipient, own load, recipient load and whether personal work was feasible immediately before action selection. The first focal service with feasible work would trigger matched SERVICE/WORK/WAIT branches using the prior counterfactual machinery. None was found, so no counterfactual was fabricated.

## Findings

432 world rollouts contained 4,274,840 decisions and 131,337 service starts. All service starts occurred with own route load at least 6, so own delivery was blocked.

| Role | Decisions with work feasible | Service with work feasible | Service while blocked |
|---|---:|---:|---:|
| Reset newcomers | 61,237 | 0 | 15,059 |
| Experienced partners | 1,110,923 | 0 | 116,278 |

Newcomers chose WORK in every observed feasible-work decision. Experienced partners sometimes waited, but never chose service when work was feasible. This is an empirical property of these frozen policies on these trajectories, not a theorem about all states or all agents. Large event counts share only three source training seeds per selector and are not independent trials.

The environment permits service before own blockage. A hand-set-Q mechanics test reaches that condition and verifies the WORK counterfactual starts a job; it is only a validity test, not learned-help evidence. Therefore the observed absence is not a service-action eligibility rule hidden in the environment.

The supported description is **learned service to others while own work is blocked**. It still has a monetary cost and can affect future rewards, as the previous matched-state probe shows. It is not yet evidence for foregoing an available personal delivery, foresighted reciprocity, or an internal altruistic preference. Service starts can also be unproductive; they are not all labeled beneficial help.

Validation: 95 regression tests, 144 checkpoint hashes, all event-to-counter and per-actor accounting checks, decision partitions, 432 material-accounting records, and six responsive browser checks passed. Data includes an empty `eligible_probes.json` to explicitly record absence rather than silently omitting the planned test.

Reproduction with `PYTHONPATH=src`:

```powershell
python scripts/directed_service_census.py
python scripts/verify_directed_census.py
python scripts/directed_census_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Outputs: `examples/directed_service_census_v1/`. Before attributing this to task design versus the learner, independent source seeds and an information/history control are needed. Useful next hypotheses distinguish blocked-state activity, delayed personal incentives, and anticipatory contribution. No thesis or originality claim is selected, and no social coefficient should be introduced to manufacture the desired outcome.
