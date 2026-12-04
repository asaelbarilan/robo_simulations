# Native 3D maintenance pilot — version 1, 2026-12-04

Predeclared before pilot outcomes. Four dependency conditions: service restores all
other stations (public), own station (private), the next station (neighbor), or is
unnecessary (stations always available). This is one task family with four
conditions, NOT four independently validated physical applications.

Eight 12-second rounds; native first-order 3D velocity dynamics, fixed controller,
separate flight lanes, 2-second service/inspection dwell, ideal station lamps.
An inspection gives its operator 4 material units. Service costs .8 and forgoes
inspection in that round. Restored availability lasts this round and the next.
No radio messages; public lamps are common visual information. Policies use clock,
own lamp, binned mean of other lamps and their previous action. They do not use
onboard images, hidden agent status, peer intentions or live peer rewards.

Independent tabular Q learners have separate tables; fixed alpha in {0,.5,1}
weights others' material rewards during training. Reward scale is normalized by
1+alpha*(n-1); alpha=1 equals mean team reward. There is no intrinsic reward for
service, no learned alpha and no neural perception/control. Training data include
others' reward only for alpha>0: decentralized execution, not fully local training.
State aggregation and multi-agent nonstationarity preclude a convergence guarantee.

CPU, 600 episodes per model; training seeds 71,72,73; n=3,6,10; 20 held-out seeds
910000..910019. Evaluation seed variation changes initial positions and tie breaks,
not task geometry. Separate tables for every task/population; not size transfer.
Reference: feasible predetermined service schedule, not an optimal planner.
Every evaluation also disables the service effect; first held-out seed additionally
removes each agent's help actions. Those interventions estimate whole-episode
effects under frozen policies, including downstream policy responses. They do not
identify intention or prove altruism across all possible alternatives.

Report training-seed means separately from environment seeds; do not treat the
latter as independent training replications. No significance claim from this pilot.
If a reference succeeds but learning fails, report a learning gap. Negative control
should expose unnecessary service. Positive effects are conditional on the chosen
dependency and rewards, not evidence of novelty or real UAV performance.

Ball games, charging queues, genuine partial observability, failure adaptation,
learned social weights and larger neural policies remain subsequent experiments.

## Exploratory analysis addition after the public-condition results

An exact centralized finite-horizon reference was added after observing a gap to
the predeclared feasible schedule. It enumerates joint binary actions and station
availability, and is limited to n<=10, default 12-second rounds and no failures.
Its chosen actions are replayed through the native dynamics and the material
return is checked against the dynamic-programming value. This additional baseline
does not change rewards, training budgets, checkpoints or evaluation seeds. The
solver is an upper reference for this simplified option game, not for arbitrary
UAV navigation or partial-observation control. Counterfactual analysis additionally
holds other agents' actions fixed, alongside the predeclared frozen-policy
interventions that permit their responses.
