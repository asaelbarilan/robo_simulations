# Does local memory protect learned helping?

Status2026-12-06: ongoing, strict personal rewards throughout.

Paired source seeds1101–1105, all six actor identities, with/without bounded
local history, frozen-exploring/adapting partners:120 adaptation runs, five
independent source seeds per history condition. Sources are the120000-step
checkpoints from the history study. Every focal actor starts with a blank Q
table; every partner retains its learned table. All actors explore with the
same epsilon schedule in both partner conditions. Only the learning mask
changes. All interactions use personal material reward, never peer reward.

Adaptation lasts30000 seconds in a fresh continuous world. Evaluation is greedy
on five new matched worlds for1920 seconds. The source histories and resource
state are not resumed. Report all seeds and roles, including the previously
collapsed source without memory. That source provides little opportunity for
exploitation of existing helping; its recovery should be distinguished from
stable cooperation. No best-model or actor selection by team performance.

The diagnostic counts focal-income gain plus others-income loss. This does not
establish intent or optimal exploitability. Absolute income, per-seed patterns,
losses to both parties, unequal initial performance, and the gap between
undiscounted evaluation and discounted training must also be reported. Agents
have the same history capability as their source team; asymmetric-capability
challengers are not covered. No reputation or explicit reciprocity policy.

Run with PYTHONPATH=src:

```
python scripts/private_history_adaptation.py
python scripts/private_history_adaptation_report.py
python -m unittest discover -s tests
```

Uses three CPU processes; no GPU/cloud spending. New modules preserve the
previous published experiments. Tests verify equivalence of the all-learning
trajectory to the history trainer and immutability of frozen partner Q values.

Remaining research question: distinguish task-efficient resource scheduling
from strategically stable reciprocal helping. A behavioral predictor of local
resource changes is not automatically a model of partner learning; a future
comparison should label those mechanisms separately and control additional
updates, observation access and partner populations. The goal stays active.
