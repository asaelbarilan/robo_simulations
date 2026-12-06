# Directed-service newcomer learning — 2026-12-06

Goal remains active. This is an adaptation study, not evidence of internal altruistic preferences or stable reciprocity.

All six 120k source policies from the stability study were used. Each of six actor roles was reset to zero Q and trained for 30k steps in a new continuous world, with either all actors updating or only the newcomer updating. All actors use the same exploration schedule in both conditions; frozen partners still explore. This gives 72 runs, but only three independent source training seeds per selection method. Personal reward remains own delivery income minus own service costs. No scripted reciprocal partner, social coefficient, or team-return model selection.

Five matched fresh worlds, each 1920 steps, evaluate source and adapted policies greedily. Mean total returns:

| Recipient selection | Source | Frozen exploring partners | Updating partners |
|---|---:|---:|---:|
| Random | 2325.7 | 2327.6 | 2000.3 |
| Learned | 1833.5 | 1699.5 | 957.6 |

Useful service by the newcomer appeared in 15/18 and 14/18 random-recipient interventions, and 9/18 and 8/18 learned-recipient interventions, respectively. Own-gain/others-loss signs appeared in 3/18 and 2/18 random cases, and 7/18 and 7/18 learned cases. These are descriptive correlated intervention counts, not independent trials or significance tests. Per-source results and all outcomes are retained in the report.

Limits: source-versus-adapted changes compare the newcomer to the original trained actor, not to an untrained actor that remains frozen. No matched continued-training-without-replacement arm yet. The environment restarts before adaptation; this is not replacement during motion. Gamma .99 training and undiscounted finite-horizon reporting are different criteria. Service cost is immediate, but useful service does not establish net lifetime sacrifice. No identity/help history is observed, so changing partner learning cannot automatically be interpreted as reciprocity. Ideal gauges, abstract self-service exclusion and absent collision/repair/flight physics persist.

Validation: 87 tests passed, including full-schedule equality to original training for both selectors and a mask/input immutability test. 5040 accounting records verified; 36 frozen-partner policies exactly match source; all 72 reported payoff changes recomputed. Six browser layout checks passed. Useful-service summary was derived from stored recipient removal after the run; no model or evaluation was changed.

Reproduce with `PYTHONPATH=src`:

```powershell
python scripts/directed_adaptation_pilot.py
python scripts/verify_directed_adaptation.py
python scripts/directed_adaptation_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Report and raw results: `examples/directed_adaptation_v1/`. Next priority: isolate ordinary continuing-learning instability from replacement effects, then test information/history mechanisms and travel-cost controls with additional seeds. Do not treat more partner learning as a guaranteed fix.
