# Ball optimizer comparison, V2

Specified before running V2. V1 is preserved at commit 740547c.
Question: does the personal/social/team gap persist when the small-gradient
optimization problem is addressed? This is a diagnostic, not a novelty claim.

Same native world, observations, policy table, baseline, epsilon schedule,
reward scale and 600-episode budget as V1. Compare dense SGD and Adam ascent
at learning rate .03 (not equivalent effective step sizes, and not a tuned
comparison). Adam beta1=.9, beta2=.999, epsilon=1e-8, one update per episode.
Reference: Kingma and Ba, https://arxiv.org/abs/1412.6980.

Factorial: movement budgets 6 and 18; fixed alpha 0, .5, 1;
optimizers SGD and Adam; independent training seeds 211, 212, 213: 36 models.
Paired seed labels share starting randomness but trajectories diverge.
Evaluate all models on 100 fresh world seeds 990000–990099 with BOTH greedy
and stochastic (epsilon=0) action selection. Report each training seed;
100 evaluation episodes are not 100 independent training replicates.
Report initial action concentration, success, material return, and passes.
Do not select checkpoints or hyperparameters using evaluation outcomes.

Interpretation: a smaller reward gap could reflect optimization; a persistent
gap alone does not prove convergence or an inherent incentive limitation.
Adam can also fail. Fixed alpha is not a learned preference. This remains a
relay with fixed off-ball hovering and automatic catches, not full football.
No human-safety inference follows. Preserve all positive and negative results.
