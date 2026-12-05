# Persistent common facility — preregistered local pilot

2026-12-05. This extends the persistent public-good mechanism of Cleanup; it is
not a new social-dilemma class or a physical warehouse validation. Unlike the
previous donation encounters, positions, jobs and facility obstruction persist.

Mobile robots pick up parcels at home positions, travel to delivery locations,
and return. Each admission increases obstruction by1. At obstruction>=6 new
loading is blocked. A robot can instead travel to a service point and spend6
seconds cleaning at0.75 units/sec, paying0.4 when committing to the option.
It earns4 for its own completed delivery; no reward is given for cleaning.
Time spent servicing also prevents simultaneous delivery. Routes are separated
by construction; original native first-order dynamics determine arrival and
dwell. No reset after a job, no teleport, no substituted prerecorded trajectory.
Debris, manipulation, contact dynamics, battery and collision avoidance remain
abstract or absent. This family is ground-mobile robotics, not aerial repair.

Control worlds: one shared obstruction variable; private obstruction per robot;
always-clear facility where servicing cannot improve access. Threshold service
scheduler is a feasible reference with global phase access, NOT an optimal or
information-matched baseline. Never-clean reference verifies eventual blockage.

Independent tabular Q learners have separate parameters. Observation: own phase
and progress bin, own/shared obstruction gauge, optional ideal public service
activity lamp. No radio messages, but these ideal observations are social
information. No clock, peer reward, identity-specific reputation or partner
policy is provided. This is not a raw-camera learner.

3/6 robots; alpha0 own return versus alpha1 normalized team material reward;
gamma0.99; seeds801/802/803;30000 continuous seconds each run; lr0.08; epsilon0.6
to0.05. Shared-world ablations use gamma0.8 or remove activity observation.
Shorter discount also affects credit for delivery travel, so is not a pure
intervention on reciprocal motivation.48 models total. No outcome-based seed
selection or parameter tuning within this version. Source hashes pinned.

Evaluation:20 fresh layouts/initial obstruction levels,480sec each;5 additional
1920sec runs test sustained operation; replace agent0 with a scripted always-work
agent on the same evaluation layouts. These are narrow robustness tests, not
generalization to an arbitrary partner population or new group size.

Counterfactual: six independent environment seeds; for each identity, replace
only its requested clean actions by work, keep its other choices and all other
policies responsive. Compare entire480sec private and others' material returns.
A costly contribution means learned-policy return lower for the contributor and
higher for others relative to THIS intervention. It is not a best-response proof,
inferred internal preference or proof that the learned behavior is optimal.

World seeds change route lengths and initial obstruction; evaluation layouts
are not independent training replications. Report all three training outcomes,
not just means or successful videos. Native3D videos use seed801 and the first
evaluation layout1600000, predetermined before results.

The private-resource control removes physical resource dependence. With the
activity lamp enabled, other agents' servicing is still observable and can alter
policy responses; this is not a proof of complete informational independence.

## Exploratory capacity and preference follow-up

Following primary3-robot success and6-robot failure under own rewards, a separate
18-model grid checks6 robots, cleaning rates0.75/1.5, fixed alpha0/0.5/1, seeds
901/902/903, same30000-step budget and fresh evaluation worlds1900000–1900019.
Doubling cleaning rate changes service productivity, not all facility capacity.
All cells retained. This is exploration prompted by the first results, not an
independent confirmatory study or tuned optimum. Social weights are supplied,
not learned. A later frozen-policy diagnostic uses2000000–2000005 and replaces
each robot's clean choices with work, as above. Videos use seed901/world1900000.
