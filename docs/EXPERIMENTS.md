# Initial continuous-world experiments

Date: 2026-11-29. Six conditions × ten matched development seeds (1060–1069),
six drones, six tasks requiring two drones, 75 seconds per episode. The injected
loss disables drone 0 at 18 seconds. Parameters and raw per-seed metrics are in
`examples/experiments/manifest.json` and `runs.csv`. Runs are exploratory, not
held-out validation; no models were trained.

| Condition | Mean rescues / 6 | Mean survivors / 6 |
|---|---:|---:|
| Radio, no scheduled loss | 5.6 | 4.4 |
| Radio, scheduled loss | 6.0 | 3.9 |
| No radio, no scheduled loss | 6.0 | 5.2 |
| No radio, scheduled loss | 6.0 | 4.6 |
| Radio, no reservations, scheduled loss | 6.0 | 5.0 |
| Radio, mixed skills, scheduled loss | 6.0 | 5.0 |

![Measured comparison](../examples/experiments/comparison.png)

The task count is largely saturated. These results do **not** establish that
communication is useless, loss is beneficial, or an altruistic policy emerged.
The reservation heuristic and local avoidance interact; collisions remain
possible, and agents continue moving after completing the rescue set until the
fixed episode horizon. Survivors therefore include post-completion exposure.
The plot uses marginal bootstrap intervals, not paired significance tests.
Ten development seeds and a ceiling-limited task provide weak evidence for
ranking policies. A harder map, deadlines and time-to-completion metrics would
make a subsequent study more informative.

The included demo (seed 1061, 50 s) rescues all six tasks with five survivors and
zero collisions. Drone 0 fails at 18 s; the final rescue is completed at 29 s by
drones 1 and 2. This verifies collective operation after a failure in this run;
it is not a general resilience guarantee. The event log identifies the actual
participants in every rescue.

Validation: nine unittest cases pass, including reset/RGB observation for all
36 retained native scenes. The original equation is checked independently of
its refactored shared integrator. This is not an exhaustive equivalence proof
for all old benchmark trajectories. No original paper files were modified.
