# Learned partner adaptation: preliminary, goal active

Date: 2026-12-06. Follows the strict personal-return facility studies.
Three independently trained six-agent source teams, each at120000 seconds.
For every source and all six actor identities, clear the focal actor's Q table
and train for30000 seconds against either frozen or adapting learned partners.
No action is constrained to be helpful or unhelpful. Only own material reward.
Each run starts a new continuous world; it does not resume the source world.

The comparison initially confounded partner exploration and updating. A focused
follow-up therefore adds18 exploration-matched frozen-partner runs. The follow-up
was designed after initial outputs, not falsely treated as initially preregistered.
Its protocol, code and results live in `examples/private_partner_exploration_v1`.
The matched control holds exploration probabilities equal; realized trajectories
diverge as learned policies change. Evaluation is greedy for every condition.

All54 adaptation runs and all actors are reported; none is selected by collective
welfare or by apparent exploitability. Five matched evaluation worlds per run,
1920 seconds each. The three source teams, not the270 evaluation trajectories,
are the independent source-training units. Adaptation RNG differs across actor
identities but is matched between conditions for a given source/actor.

Results: focal-income gain with others' income loss in9/18 frozen cases,
6/18 adapting cases (all six in source seed1003), and9/18 exploration-matched
frozen cases. Counts describe this small screen, not population estimates.
Neither exploitation nor reciprocal punishment is established as a motive.
The agents have no identity-specific memory. More exploration, partial-state
aliasing and optimization instability remain plausible mechanisms. This is not
a best-response solver or equilibrium test. Undiscounted evaluation income is
also distinct from the gamma=.99 discounted training objective.

Run with PYTHONPATH=src:

```
python scripts/private_partner_adaptation.py
python scripts/private_partner_exploration.py
python scripts/private_partner_report.py
python -m unittest discover -s tests
```

Next: bounded local observation history and partner-response modeling, while
maintaining personal rewards and explicit information-access controls. The
broader research goal remains active; no thesis or originality claim is chosen.
