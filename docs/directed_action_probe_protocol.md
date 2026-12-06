# Action-specific personal cost and recipient benefit

2026-12-06. Goal active. All 144 reset-newcomer factorial policies retained; no outcome-based model selection.

Three fresh worlds per policy (432 searches) locate the first focal service action within 1920 steps. If absent, no action is imposed. At the first observed action, copy the complete world and joint action. Compare service versus WORK versus one-step WAIT; after that all agents use their frozen learned policy. Common per-relative-time/per-actor RNG seeds align stochastic choices without shifting everyone's stream when one agent makes fewer decisions. No learning occurs in these branches.

Measure undiscounted reward increments and gamma=.99 discounted reward from the intervention, at 1/100/500/1920/3840 steps. Record recipient, actor, all others, full metrics, source policy hashes and absent-event searches. Service is not selected for positive downstream outcome.

## Critical discovered sampling limitation

106 searches found a first service (69 random-selector, 37 learned-selector). Every one occurred when the focal route was already blocked. WORK therefore could not start a delivery, and WORK and WAIT produced exactly equal rewards at all measured horizons. Their blocked-attempt counters differ; they are not independent evidence. Eight selected recipients had zero load at the decision instant (later load may differ).

This probes helping while personal work is unavailable, not giving up a currently feasible delivery. The selection rule must not be generalized to all possible service states. A follow-up must enumerate all service decisions and explicitly seek states where own work remains feasible; if no such decisions occur, report that absence.

At 3840 steps, service versus blocked work/wait yielded:

| Selector | Events | Mutual benefit, raw | Costly benefit to others, raw | Mutual, discounted | Costly, discounted |
|---|---:|---:|---:|---:|---:|
| Random | 69 | 7 | 25 | 9 | 22 |
| Learned | 37 | 0 | 9 | 1 | 13 |

Signs use 1e-6 tolerance, not significance tests. Changing metrics can change cases as well as counts. Costly contributions do not establish an internal altruistic preference: imperfect value estimates, nonconvergence and suboptimal behavior remain explanations. A single-action deviation is not a best response, suppression of all future helping, or a test of adaptive partner response. The 106 events share three original training seeds, policies and worlds; they are not independent replicates.

Validation: 93 regression tests passed; all 144 policy hashes and module hashes matched; 1590 branch metric records satisfy own-reward and transfer accounting, and all reported deltas were recomputed. Immediate cost difference is -.4, others' immediate difference zero. Six responsive browser checks passed. Source Q is unchanged by probing.

Reproduce with `PYTHONPATH=src`:

```powershell
python scripts/directed_action_probe.py
python scripts/verify_directed_action_probe.py
python scripts/directed_action_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Outputs: `examples/directed_action_probe_v1/`. Existing native-motion, ideal-observation and abstract-dependency limits still apply. No thesis or novelty claim is selected.
