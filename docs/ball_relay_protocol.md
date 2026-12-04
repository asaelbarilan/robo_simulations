# Aerial ball relay: distinct task family, version 1

Recorded before outcomes. This is a cooperative ball-handling drill, not a full
football match. The football literature motivates separating motor primitives
from team decisions (Liu et al., arXiv:2105.12196). No novelty is claimed for
passing, hierarchical control, or learning with team reward.

Three drones start at staggered positions toward a circular goal in the plane
x=21 m, centered at y=6,z=3 with radius1 m. IDs are randomly assigned to the three
positions each episode. The rear drone initially holds the ball. Native first-order
flight dynamics control motion. The ball follows constant-gravity 3D projectiles;
launch speed is capped at10 m/s. Catching uses swept-segment proximity, not a
teleport. A fixed gripper/catch primitive is assumed and is not physically modeled.

Carrier actions: advance toward the goal, pass to the nearest visible forward
teammate, shoot toward the goal, hold. Off-ball drones hover under fixed control.
The local sensor provides ideal teammate positions within8 m, not image features.
No messages or hidden teammate intentions are supplied. A failed ball reaching the
floor ends the episode; timeout is24 s. Passing is not mandatory in the rules.

Two conditions: each drone has6 m of movement budget, or18 m. This is a virtual
range budget, not a calibrated battery model. At6 m, the rear drone cannot reach
or shoot into the goal alone; reachable teammates can complete the relay. At18 m
it can finish alone. Verify both statements using native scripted rollouts before
training, and retain failures rather than tuning evaluation conditions afterward.

Material return: +10 for the scoring/last-throwing drone, -.03 per flown metre,
-.1 per launch. This intentionally creates a conflict between personal scoring
credit and team success; it is not the natural reward of a single-owner team.
Compare individual, fixed-social-alpha .5, and shared-team objectives with the
same observations/budget. Team passing is coordination, not proof of altruism.
Measure helper material cost against an explicit no-pass intervention.

The high-level policy will be learned; motor control, reception and aiming remain
fixed. Do not claim learned receiver coordination or realistic ball contact.
Record goals, passes, launches, movement, individual material returns and failure
causes. Use fresh train/evaluation seeds and matched budgets; publish scripted,
random, no-pass and learned baselines, plus preselected native replays.

Initial implementation gate: ballistic integration, speed/range bounds, catch
ordering, scoring, ownership, reward accounting, deterministic resets, observation
limits and scripted playability must pass before training. Training protocol and
seeds will be appended before the first pilot.

## Training plan (recorded before pilot training)

Independent tabular softmax policies, 168 aggregated local states and four
options, trained by episodic Monte Carlo policy gradient with a state baseline.
Parameters are separate per drone; IDs are permuted across starting positions.
No shared-policy gradient or demonstrations. Fixed-alpha social return is
(r_i + alpha*sum(other rewards))/10, using the same scale10 in every condition.
Actor learning rate .03; baseline EMA .1; epsilon mixture anneals .15 to .03 over
80% of600 episodes. The gradient accounts for this epsilon mixture.

Budgets6 and18; alpha0,.5,1; training seeds111,112,113. Episode world seed is
10000*training_seed+episode. Evaluate seeds970000..970099, with greedy policies
and fixed random tie-breaking. No-pass ablation uses the same evaluation seeds.
Scripted relay, scripted solo and uniform-random valid-action baselines use the
same seeds. First replay uses training seed111/evaluation seed970000.

This is another small non-neural pilot. State aggregation and a fixed low-level
controller limit conclusions. A negative learned result with a successful scripted
reference indicates a learning gap; do not tune this evaluation set to create a
preferred effect. Training a neural policy or learned social coefficient remains
a separate experiment, not an interpretation of this one.

## Post-pilot diagnostic (not a change to the primary test)

After noticing that a greedy policy can succeed despite nearly uniform logits,
evaluate stochastic sampling with epsilon0 on fresh seeds980000..980099. Report
initial maximum action probability as policy concentration, not epistemic
confidence. Keep these results separate from the predeclared greedy evaluation.
Also report the initial carrier's material return against always holding, which
returns zero for everyone under the fixed off-ball hovering primitive.

The no-pass ablation removes the dedicated PASS option. It does not turn off
physical catching of a shot. Inspect transfer counts before interpreting it as
the absence of every possible ball transfer. The scripted solo reference and the
limited-range bound concern completion by the initial carrier alone.
