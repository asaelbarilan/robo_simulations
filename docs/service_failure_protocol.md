# Frozen-policy failure stress test — 2026-12-04

This protocol is recorded after training of the public and private conditions,
before reading failure-stress outcomes. It does not modify or retrain the policies.

Use the n=6 checkpoints in all four service conditions, alpha 0/.5/1 and training
seeds 71/72/73. Evaluate seeds 920000..920019, distinct from training and the first
evaluation. Compare no failure, loss of drone 0 at the start of round 2 (24 seconds),
and loss of drone 5 at that same time. These identities are fixed, not selected by
which loss hurts most. The event disables movement, work and service permanently.
Station lamps continue to report infrastructure availability, not drone health.
There are no messages or privileged failure flags in the deployed observation.

Measure material team return, successful inspections, services, and the difference
between losing the two predetermined identities. The two failure conditions have
equal surviving-agent-time; comparing them helps identify role dependence. A drop
relative to no loss is not itself evidence of failed adaptation because productive
capacity is also reduced. Report the service counts of each drone in the no-loss
rollout so role dependence can be inspected without relabelling it altruism.

This is a new exploratory distribution shift. Models were not trained on failures.
The test cannot establish impossibility of adaptation, optimal fault tolerance,
or the quality of an explicit failure-belief model. The limited observation may
hide a failure until infrastructure changes; that limitation is part of this test.

No new optimum or strongest-possible robustness claim is needed: this is a
diagnostic for the next task/observation design. Do not select a different failing
agent or tune the policies after seeing these results and report that as held-out.
