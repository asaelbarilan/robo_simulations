# Strict personal rewards: ongoing exploration

Status on 2026-12-06: **active research goal, not completed**.

This supersedes using prescribed social weights as evidence for spontaneously
learned helping. The world is the existing native3D persistent logistics task:
ground robots, prescribed lanes, personal deliveries and shared maintenance.
It is not a simulation of flight, attack or realistic repair mechanics.

All runs below use own material reward only. No social coefficient, incentive
transfer, scripted reciprocal training partner, or selection by team fitness.
The sum of returns is an evaluation metric, never a training reward.

Reproduction from repository root, with Python dependencies from pyproject:

```powershell
$env:PYTHONPATH='src'
python scripts/strict_private_pilot.py
python scripts/strict_private_diagnostics.py
python scripts/strict_private_report.py
python scripts/strict_private_stability.py
python scripts/strict_private_action_audit.py
python scripts/strict_private_stability_report.py
python -m unittest discover -s tests
```

The first report is `examples/strict_private_v1/index.html`, and the continuation
is `examples/strict_private_stability_v1/index.html`. Saved policies and raw
evaluation records accompany both. The original pilot's report links a native3D
video of seed1001, the first predefined seed, not a selected best seed.

The first comparison uses ordinary primitive-step Q updates versus updates at
the end of a ready-to-ready action. The latter accumulate discounted personal
rewards during transit/maintenance and bootstrap using gamma raised to elapsed
duration. This is standard temporal credit assignment, not a new cooperation
algorithm. Reference: Sutton, Precup & Singh (1999),
https://doi.org/10.1016/S0004-3702(99)00052-1 . No convergence guarantee is claimed
for our partially observed, nonstationary multi-agent setting.

The continuation keeps exploration's original decay schedule and follows one
world for120000 seconds. Checkpoints at30000 exactly match the original three
shared-resource option policies. Controls remove the public service lamp,
remove physical interdependence, or remove obstruction entirely. Removing the
lamp does not remove the shared obstruction gauge. Private-resource control
still exposes the lamp, so it removes physical, not all informational coupling.

Frozen partner mixing and clean suppression are preliminary robustness and
causal probes. Whole-policy suppression is different from skipping one action.
The single-action audit uses the first cleaning decision per actor in a fixed
480-second window and follows matched branches for96/960/3840 seconds. Reports
include undiscounted income and the gamma=.99 discounted training objective.
These correlated intervention cases are not independent training seeds.

Open requirements: adaptation to exploitative learned partners, history and
memory ablations, stronger observation realism, broader seeds and environments,
and distinctions between stable reciprocity, exploitable behavior and internal
altruistic preferences. This pilot does not choose a thesis or establish novelty.
