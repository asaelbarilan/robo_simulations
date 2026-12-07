# Local-information learning adapter — 7 December 2026

This is preparation for robotic transfer after the literature reproductions,
not an additional successful experiment or a reproduction of a published method.
The active long-running reproduction source files were not changed.

`src/uavsim/local_facility.py` now connects the existing directed-service native
world to independent observation-only tabular Q learners. Policy methods accept
an immutable percept, never a world object. Reward updates accept one scalar:
the learner's own delivery reward or service-start cost. There is no group reward,
help bonus, social coefficient, scripted reciprocator or group-based selection.
Updates accumulate discounted private rewards across each variable-duration
action and bootstrap when the agent next becomes idle.

Known information: own position, phase and route load; static station map and
identities; station gauges within an ideal sensing radius. Own route load is
assumed locally instrumented even when its service station is out of view.
Other agents' payoffs and commands never enter the learner. Hidden gauge values
are represented as unknown, distinct from zero. Optional last-seen gauge memory
has fixed expiry and distinguishes current from remembered values. This is
engineered memory, not learned memory. Peer service observations are available
in the sensor type but not yet used by the learner.

Six learner tests and six sensor tests pass. These include hidden-world
invariance of action/features, exact private discounted reward accounting,
frozen-Q behavior, and a 200-step six-agent native training smoke test. The smoke
run establishes execution only; its performance was not used to choose settings.
The frozen-evaluation wrapper copies Q values into fresh learners and checks
that no value changes. A 100-step recorded test verifies that poisoning old
training memory and advancing training RNG cannot change the evaluation trace,
and that recorded personal rewards sum to the measured returns. Its exact
measured native trace is available to the renderer; no replay rerun is needed.

No long training, outcome comparison or video was produced for this adapter.
Recipient identity is encoded here, unlike the old shared recipient-feature
table; comparisons to old runs would therefore confound information, identity
and model capacity. A proper experiment needs matched local/global observation
conditions using this same architecture, memory controls, multiple independent
seeds, frozen evaluation and continued-learning partner replacements. The last
unfinished action at a training cutoff is not updated. Frozen evaluation uses
a fresh learner memory and private RNG with copied Q values and random tie
breaking only. This is distinct from exploration during training.

This remains a ground logistics abstraction with native velocity dynamics:
no flight mechanics, collision avoidance, sensing occlusion or agent-loss model.
It does not yet fulfill the UAV/no-communication/risk portion of the goal.
