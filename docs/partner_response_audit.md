# Causal probe of partner-learning response

2026-12-06; goal remains active. Uses existing native persistent facility and
five learned local-history source teams. No objective or world-rule change.

For each source1101–1105, each of6focal identities and two worlds3400000/1,
cross an initial CLEAN-versus-WORK intervention with partner Q updates on/off.
60matched cases,240branches,10000seconds each. Initial dirt is3or1. The focal Q
is frozen in both conditions. All actors retain epsilon=.05 and matched random
streams. When enabled, partner updates use their own material reward only.
No rule programs gratitude, reciprocity or partner altruism.

Compare discounted/undiscounted personal income, others' income and others'
maintenance starts at100/1000/10000seconds. The difference of the intervention
effects under updating versus frozen partners isolates the presence of those
updates in this simulated comparison. It is not a trained causal predictor,
opponent-aware RL algorithm, best-response calculation, or mediation proof.

At100and1000seconds the intervention effects on income and partner maintenance
are identical in all60cases whether partners update or not. At10000seconds,
only5cases differ on these metrics; source-level signs vary. Mean own-income
effect at10000s is-9.15with frozen partners and-8.87with updating partners;
others gain2.59and2.66respectively. The imposed initial maintenance is therefore
not even team-beneficial on average. These are not states selected because the
learned policy chose to maintain. Do not generalize to all helping actions.

The action changes a common resource, not a benefit targeted to one recipient.
Even identity observability alone would not grant the ability to selectively
reward/withhold service from a particular partner. Aggregate contingent behavior
remains possible; no general impossibility of reciprocity is inferred.

Reproduction with PYTHONPATH=src:

```
python scripts/partner_response_audit.py
python scripts/partner_response_report.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Three CPU workers, no GPU/cloud. Tests verify personal immediate cost,
focal/frozen Q invariance, reproducibility, and no mutation of source policies.
Raw branch records, final Q hashes and protocol accompany the report. Remaining
questions include decision-state coverage, stronger modeling of partner updates,
and the distinction between shared-infrastructure externalities and directed aid.
