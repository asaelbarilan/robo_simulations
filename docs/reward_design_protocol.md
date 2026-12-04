# Learning a reward coefficient, not spontaneous altruism

This pilot adds a distinct level of learning. Existing service, ball and charging
policies learn actions with a fixed alpha. Here an offline outer procedure learns
alpha from the performance of newly trained policies. The outer objective is
explicitly designed team material return; it is not a robot's discovered moral
preference. This is reward-design / hyperparameter optimization, not LIO, social
evolution, decentralized preference formation, or a novel algorithm.

Literature context: LIO (Yang et al., arXiv:2006.06051) learns incentives that
account for recipient learning. Humanoid football (Liu et al., arXiv:2105.12196)
uses population-based optimization of reward weights under an outer fitness.
Our much smaller diagnostic reproduces neither algorithm. It asks whether
learning a scalar reward coefficient offers anything over direct team reward
in a setting where the latter already performs well.

Prespecified design: native ball relay budgets 6 and 18, outer seeds411/412/413,
initial alpha .5, four projected finite-difference updates. At each update train
two fresh independent-policy-gradient/Adam policies for200 episodes, at
clip(alpha-.25,0,1) and clip(alpha+.25,0,1). Pair the inner seed and validation
worlds for the two candidates. Fitness is mean team material return /10 from
20 stochastic validation episodes. Update alpha by .2 times the estimated
gradient, clipped to [0,1]. No endpoint selected by final-test outcomes.

Train a fresh final policy for600 episodes at the learned alpha. Compare fixed
alpha0/.5/1 with600 episodes and with2200 episodes (matching the outer design's
1600 inner-training episodes plus600 final episodes). The design also spends160
validation episodes; report that extra cost rather than claiming equal total
environment samples. All final policies use paired seed labels and50 fresh
worlds1030000–1030049, with stochastic and greedy execution. Validation worlds
1020000+100*iteration through +19 do not overlap final tests or inner training.

Each context gets its own learned coefficient; this is not a learned contextual
network or transfer to unseen tasks. Final alpha is frozen during deployment.
Three independent outer seeds, not50 independent learned preferences. Report
coefficient trajectories, all candidates, final performance and negative results.
A positive alpha demonstrates response to our external team fitness only.
No advantage over fixed team reward is an informative outcome, not a failed
attempt to generate a desired altruism result. Flat/noisy finite differences
and incomplete inner training are important alternative explanations.
