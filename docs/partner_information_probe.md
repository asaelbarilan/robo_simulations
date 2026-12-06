# Information audit before opponent-aware learning

2026-12-06. Goal active. This is an offline diagnostic, not a new RL algorithm
or evidence that a predictor causes cooperation.

Constructed counterexample: fixed learned focal policy, two otherwise symmetric
histories with scripted helper1 or helper2. Focal observation, bounded history,
action, personal reward, shared dirt and activity lamp are identical for600
steps, although service identity differs for401steps. This establishes an
ambiguity in these histories, not a general impossibility of cooperation or
identity inference in every possible history. Scripted helper trajectories are
information probes, not training partners or evidence of spontaneous helping.

Prediction: use the five learned history teams1101–1105 with frozen policies.
For each actor at each ready state, predict another agent starting CLEAN at
t+1 through t+5, excluding simultaneous choices at t. Collect800seconds of
decision opportunities plus5seconds for labels. Inputs are categorical current
observation and chosen own action, optionally bounded local context; a privileged
control also sees counts of the other agents' current phases. Labels are logged
offline from the simulator and never supplied to an RL objective or controller.

Fit one-hot logistic regression C=1,max_iter=1000. Five leave-one-source-team-out
folds; training worlds3100000–3100004 and test worlds3200000–3200004 never overlap.
No model selection by team performance.20430decision records are correlated;
the five source teams are the meaningful replication units. Brier error averaged
equally across held-out teams: prevalence.2243, local.2075, history.2058,
privileged phases.1785. This is modest prediction, not causal response modeling.
Saved coefficients are diagnostic records, not a packaged deployable estimator;
the dataset and deterministic fitting script reproduce encodings and estimators.

The privileged signal is not claimed to be available from current sensors.
Passive visual detection would require an explicit sensor/occlusion model.
Future partner-learning models must distinguish objective privacy from access
to peer behavior/reward, and observational prediction from intervention effects.

Reproduction, optional scikit-learn dependency (used1.5.1, NumPy2.2.6):

```powershell
pip install -e ".[prediction-probe]"
$env:PYTHONPATH='src'
python scripts/partner_information_audit.py
python scripts/partner_prediction_probe.py
python scripts/partner_information_verify.py
python scripts/partner_information_report.py
python scripts/private_reward_index.py
```

Verifier checks source hash, nonoverlapping splits, valid observation features,
exact regeneration of a world, and all20saved Brier scores. No change to the
previously published learned policies, private material reward or dynamics.
