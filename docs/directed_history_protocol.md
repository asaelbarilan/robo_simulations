# Fresh-source bounded local-history experiment

2026-12-06; goal active. Twenty new source-team trainings: five seeds 1301–1305, random/learned recipient selection, with/without bounded own history. Six robots, self-service excluded, identical private rewards and fixed exploration decay to .05 at 24k steps, continuous training to 120k. All 30k and 120k checkpoints retained.

History is previous own action kind (work/wait/service/unknown) crossed with the sign of observed own load-bin change since the last decision, giving 12 contexts. No partner identity, peer reward, help attribution or messages are introduced. Candidate load/distance gauges stay identical to baseline. A 12-fold Q-table expansion changes capacity and sample demand, so this is not a pure information comparison.

Five new evaluation worlds (4400000–4400004) per checkpoint run for 3840 steps with no learning/exploration. Every service decision records whether personal work was feasible. Exact no-history equivalence against the pinned baseline is tested. Source training seeds, evaluation worlds and repeated decisions are distinguished; only five independent source seeds per method/history.

A separate action-value audit replays each evaluation exactly, checking saved metrics and every feasible service count. It compares the service-decision value against WORK and WAIT. For the random selector, the service-decision value is the mean over eligible recipient values; for the learned selector, it is the chosen recipient value. Margin above 1e-8 is called strict preference, larger than the 1e-9 tie-breaking noise. This is an algorithmic preference only, not a causal benefit or altruistic motive. Zero-valued or tied decisions must not be described as learned preference for helping.

Reproduce with `PYTHONPATH=src`:

```powershell
python scripts/directed_history_pilot.py
python scripts/verify_directed_history.py
python scripts/directed_history_values.py
python scripts/directed_history_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Outputs: `examples/directed_history_v1/`. If meaningful feasible-work service appears, counterfactual replay must clone the memory state as well as the physical world; the previous memoryless probe is not valid for that comparison. No checkpoint or schedule is selected by group return. No thesis or novelty claim follows from this pilot.

## Findings

At 120k, no-history policies again selected zero feasible-work service actions across five fresh seeds per selector. History policies selected 167 such actions for random recipients and 196 for learned recipients. Of these, 103 and 84 respectively had strict service-decision value preference; the remaining 64 and 112 had all action values exactly zero. Thus counting all feasible service as learned preference would be incorrect.

Strict feasible service occurred in random-selector seeds 1301/1304/1305 (9/12/82 actions) and learned-selector seeds 1302/1303/1304/1305 (4/3/5/72). Seed 1305 supplies 154 of the 187 strict events across both methods, so event totals overstate replication if treated as independent.

Mean personal-return totals over 3840 evaluation steps at 120k were 3569.9 without history versus 1877.0 with history for random recipients, and 2919.8 versus 676.2 for learned recipients. History introduces feasible-work service but does not reliably improve task performance. Values can be misestimated; neither positive service Q margin nor raw service count proves a beneficial or costly contribution.

Validation: 98 regression tests passed; 5000 accounting records and 44,413 service events checked; every one of 200 evaluation worlds replayed with exactly matching metrics while inspecting decision values; six responsive browser checks passed. Source modules are hash-pinned; no peer reward or social coefficient entered training.
