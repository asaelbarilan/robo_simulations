# Directed service: continuous learning and partner mixing

2026-12-06. Goal active; exploratory evidence, not a convergence or altruistic-preference claim.

Six paths continue the directed-service pilot: random/learned recipient selection crossed with seeds 1201–1203, six robots, self-service excluded. Worlds and option updates remain continuous through 120,000 steps. Exploration retains the pilot schedule (decay through 24,000, then 0.05). All six 30,000-step Q checkpoints exactly match the original pilot. Personal reward only; no selection by team return.

Checkpoints at 30k/60k/120k are each evaluated on five fresh worlds for 1,920 steps. Three deterministic cyclic mixtures per checkpoint preserve each robot's role while sourcing its Q function from different independently trained teams. All mixtures are retained. Policies are frozen during evaluation, so this tests compatibility, not adaptation. Source teams were additionally evaluated on the exact same five worlds as mixtures; this follow-up is recorded separately in `matched_sources.json`. The protocol retains the original launch hash; `audit.json` records the final script hash after adding this evaluation to the reproduction script.

At 120k, average source versus mixed return on matched worlds was 2296.6 versus 2251.6 for random recipients, and 1756.9 versus 1340.5 for learned recipients. At earlier checkpoints, mixing helped the learned-selector average. The failed seed recovered, while other paths deteriorated temporarily or later. This is not evidence for a universal ranking: only three training seeds, correlated mixtures, different value representations, ideal public gauges, and abstract exclusion of self-service. No physical flight, threat, collision or repair model is claimed.

Validation: six exact checkpoint comparisons, 1,800 stored accounting records (including duplicate summaries) matching own delivery reward minus own service cost; transfer totals and zero self-transfers checked. Six browser layout checks passed. No production environment code changed.

Run from repository root with `PYTHONPATH=src`:

```powershell
python scripts/directed_facility_stability.py
python scripts/directed_stability_report.py
python scripts/private_reward_index.py
```

Outputs: `examples/directed_stability_v1/`. Next tests remain fresh seeds, partner adaptation after replacement, and travel/opportunity-cost controls. No thesis question or novelty claim is selected.
