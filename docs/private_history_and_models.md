# Local memory and opponent models: ongoing, preliminary

2026-12-06. Focused extension of the existing literature review and strict-private
protocol, not a systematic-review replacement or novelty claim.

Experiment: five fresh seeds1101–1105, six robots, shared facility, no activity
lamp, personal material reward only. Compare current observation alone against
the same observation plus last own action and sign of obstruction change since
the previous decision. The initial history has a separate unknown-action code.
No partner reward, identity, message or internal state is supplied. This is not
an opponent model. State table grows12-fold, so equal interaction budget is not
equal training coverage per state. Train120000 continuous seconds with the same
exploration schedule; report30000 and120000 without best-checkpoint selection.
Five fresh evaluation worlds per checkpoint. Mixing uses fixed cyclic assignment
of the five independently learned policies to the same physical roles; all five
offsets and both methods are reported. Mixing world seeds2800000–2800004 are
separate from training and ordinary evaluation; it does not retrain partners.

Reproduction with PYTHONPATH=src:

```
python scripts/private_local_history.py
python scripts/private_history_mixing.py
python scripts/private_history_report.py
```

## Literature access audit

LOQA (2024): https://arxiv.org/html/2405.01035v1 , method5.1–5.3 and algorithms1–2
inspected on2026-12-06. The learning objective is individual utility. Its
opponent-policy approximation uses action values estimated from opponent
rewards; the paper replaces direct opponent-Q access with an estimate for
decentralization. This does not automatically solve our restricted-observation
problem. It requires an explicit account of how peer actions/rewards become
observable or inferred. Its replay buffer contains past agents; ordinary replay
of local transitions is not the same mechanism. No local reproduction yet.
Official code: https://github.com/MiladInk/loqa ; license not reverified here.

POLA (NeurIPS2022):
https://proceedings.neurips.cc/paper_files/paper/2022/file/a882dab38011264d2ca8dba3cca9faf1-Paper-Conference.pdf
Abstract/introduction and published paper accessed; full implementation audit
still pending. It addresses sensitivity of LOLA updates to policy
parameterization. The exact ideal formulation's invariance and empirical
approximation performance must not be conflated. Official repository
https://github.com/Silent-Zebra/POLA lists MIT licensing and recommends its JAX
implementation over older PyTorch code. Code not imported or reproduced.

Decision: bounded history is a transparent diagnostic of available information,
not a replacement for a verified opponent-aware baseline. Next comparisons must
separate behavioral prediction, opponent-learning influence, and privileged
training information. No social-reward shaping may be inserted under the name
of memory or opponent modeling. The broader goal remains active.
