# Personal-return-only pilot — 2026-12-05

This is a preliminary mechanism screen, not a reproduction of LOLA/LOQA and not
a full warehouse-navigation or visual-SLAM benchmark. Two task-inspired
realizations share an alternating donation-game structure. They must not be
counted as independent evidence of real-world generalization.

Two agents alternate being able to help. Each opportunity lasts10 seconds in
the native3D option renderer. A new encounter is initialized between opportunities;
flight between encounters is not simulated. Fixed reachable trajectories are
integrated with the original first-order velocity controller and cached for
training. Learned actions select work or help; flight control is not learned.

- Passage: the scheduled priority holder can complete its own small delivery
  for1, or occupy a waiting bay at cost0.2, allowing the other's urgent delivery
  worth4. If priority is retained the other's slot expires. This is a stipulated
  deadline/resource rule, not a result of simulated congestion or collisions.
- Mapping: the reference-capable robot can scan its own patch for1, or hold a
  pre-surveyed reference station at cost0.2. The recipient's useful map value is
  then4 rather than1. Reference position is assumed known; simply hovering at
  an unknown position cannot establish an absolute reference. Perception,
  covariance, occlusion, camera calibration and SLAM are not implemented.

Own reward is personal completed work minus personal help operating cost.
No social coefficient, help bonus, team-fitness optimizer, shared weights or
partner reward is used to update an agent. Helping costs1.2 relative to the
alternative NOW, but future partner response may recover that cost.

Conditions:12 encounters with the same partner; one encounter with no future
opportunity;12 independent opportunities where recipients receive4 regardless
of help. The independent control removes benefit to others, not just scarcity.
Clock/horizon are known. Initial acting identity is randomized. Observations
include an ideal visual classification of the partner's previous action, not
messages. History is reset at episode boundaries. No real visual inference.

Each condition uses three independent training seeds, independent tabular
softmax REINFORCE, Adam0.03, undiscounted own future return divided by10, state
baseline EMA0.1, exploration0.2 to0.03.12-round models receive2400 episodes;
single-round models receive28800 so total opportunities match, not optimizer
updates. A no-memory ablation and a single learner facing a SCRIPTED reciprocal
partner are added. The latter explicitly inserts a responsive partner and is
NOT evidence that two learners independently discovered reciprocity.

Evaluation uses100 new random streams with stochastic execution. Training
seed variability is primary; evaluation episodes are not training replications.
Cross-partner tests use fixed never-help, always-help and reciprocal policies.
These are novel scripted partners, not a broad population-generalization test.
A separate100-stream paired intervention forces first action help versus work,
leaving later frozen policies responsive. It measures lifetime personal cost
and others' benefit, not motivation or a global best response.

Scripted benchmarks: always work; alternating help; reciprocal last-action
response. No claim of equilibrium/convergence or calibrated flight physics.
No evaluation outcomes may be used to tune the current run; extensions require
a new declared version and fresh evaluation seeds.

## Continuing extension (separate output and fresh seeds)

The finite known horizon has backward-induction defection under these task
rules. Following this structural diagnosis, a second declared experiment uses
termination probability0.1 after each opportunity, no clock in the observation,
and a hidden computational cap120 (tail probability0.9**119). Native task rules
and private rewards are unchanged. Separate module/protocol/checkpoints in
personal_help_continuing_v1 preserve the original experiment.

Seeds611/612/613; budgets2400 and12000 episodes; independent learners versus
the explicitly scripted reciprocal partner; no-memory control at12000. Final
evaluation uses200 new streams1300000–1300199; interventions1400000–1400199.
The additional budget is not a convergence proof. Both budgets were declared
before this extension ran. Cross-partner diagnostics use the same new streams.
Baseline values are frozen within each continuing trajectory before updates,
because states can recur in this version.

Video world1300001 is the first evaluation stream lasting at least6 encounters;
selection uses only exogenous horizon (1300000 lasts1), not policy success.
Training seed611 is used for all four videos. Replays explicitly identify the
scripted partner; they do not claim full autonomous navigation or localization.
