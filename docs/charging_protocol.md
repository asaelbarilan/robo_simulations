# Shared charging and civilian delivery

Exploratory third family. Unlike the service switch and passing drill, agents
compete for one finite recharge resource while repeatedly doing delivery work.
Related work and inspection limits are in the parent research package's
charging_sources.json. This task is not novel and is not a paper reproduction.

Native 3D first-order flight controller and per-tick energy accounting. A
delivery is an outbound trip from a depot staging position to a destination;
returning to staging reloads the next package. These are fixed navigation
options, not learned motor skills. Agents choose work, charge or wait when
at staging/charger. One dock reserves admission mechanically; rejected requests
wait at distinct staging positions. No strategic central scheduler is assumed.
The order of admission is randomized per episode, fixed for that episode.

Own material reward is delivery value minus energy use cost and a depletion
penalty. Personal and group interests can differ when one agent occupies the
charger while another has a higher-value job or less battery. This is a
hypothesis, not a guaranteed dilemma: comparisons must show the private cost
and group gain of yielding. A social weight is not an extra reward for waiting.

Controls: one dock versus one dock per robot; homogeneous versus heterogeneous
job values; locally visible low-battery lamps versus no peer battery signal.
No-radio does not mean no social information. Lamps are ideal public physical
signals, not a realistic vision system. No hidden battery or job value enters
an agent observation. Initial roles and admission priorities are randomized.

First validate playability and energy/resource invariants with scripted
threshold and centralized-priority references before training. Then compare
matched personal/social/team training over independent seeds. Report failed
learning and starvation, not just deliveries. Keep learned policy, fixed social
weight and any future learned social-weight mechanism distinct.

Limitations: abstract energy units, fixed routes and loading, no battery
electrochemistry, rotor aerodynamics or collision-contact model. Dock reservation
is infrastructure, not learned negotiation. Deadline scheduling and emergency
loss will be added only after the base resource model is checked; they are not
implemented merely because they motivate the task.

Pilot fixed before training: 3 and 6 agents; one shared versus dedicated per-agent docks; alpha 0/.5/1; seeds 311/312/313; 600 episodes; independent tabular Monte Carlo policy gradient with Adam .03, return scale 30 and epsilon .2 to .03. Evaluate stochastic and greedy on 50 seeds 1010000-1010049. No checkpoint selection by these evaluation outcomes. The yield intervention uses separate seeds 1011000-1011019 and compares only the focal threshold .9 versus .25, others .4. It is scripted evidence of possible incentive conflict, not learned help. A development version with interchangeable no-scarcity docks was archived after it revealed a route-allocation confound; final controls use dedicated docks.

Metric note: blocked_time currently measures time spent at staging requesting charge, including the remainder of a decision interval after arrival. It is request waiting time, not pure contention time. Do not interpret a positive value at a dedicated dock as competition. The base pilot is validated at capacity=12; arbitrary battery-capacity changes require initialization-range checks.
