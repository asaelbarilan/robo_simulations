# Robo Simulations

A runnable UAV simulation environment: a shared 3D world with multiple drones,
local communication, cooperative search and rescue, agent failures and replay.
Extracted from the existing UAV architecture simulator, with its 36 native
single-drone scenes retained. See [extraction provenance](docs/EXTRACTION.md).

## Paper reproduction first (6 December 2026)

The [paired horizon study](examples/socialjax_horizon_study_v1/index.html)
compares gamma=0.99 and 0.999 across three training seeds, with individual
rewards and all other settings matched. Resource extinction occurs in 23/24
and 24/24 evaluation episodes respectively; extending gamma alone did not
produce persistent resource preservation at this budget. All six final policies
and all individual-return traces are retained, without checkpoint selection.

The [partner-selection source audit](examples/graph_ipd_source_audit_v1/index.html)
prepares reproduction of Son, Hailes and Musolesi's graph-IPD study. Six effective
paper configs use learned players/selectors and own payoffs. Observable opponent
histories and operator/buffer-order concerns are documented; full actor-level
verification and reproduction have not yet been performed.

The [800k-step private-reward baseline report](examples/socialjax_private_800000_seed30_v1/index.html)
adds two trained tasks, seven separate networks, one training seed, and eight
fixed evaluation seeds. Clean Up remains at zero return. Harvest Open depletes
its resource in all eight trained-policy episodes (none at initialization),
with 31% lower undiscounted return but higher mean discounted return for every
agent at the training discount gamma=0.99. These are adapted-budget findings,
not full paper replication or evidence of learned altruism. Exact trajectory
replays verify the resource-stock diagnostic without altering actions/rewards.

The [anchor reconstruction](examples/anchor_reconstruction_pilot_v1/index.html)
is explicitly partial; it does not reproduce the published figures.
The [SocialJax execution audit](examples/socialjax_official_smoke_v1/index.html)
runs the authors' unchanged IPPO loops in Clean Up and Harvest Open, with seven
agents and individual rewards. Four smoke checks and two 4,000-step independent
network checks completed; these budgets do not reproduce paper training curves.

The [author-checkpoint report](examples/socialjax_author_checkpoints_v1/index.html)
evaluates published shared-policy weights on two fresh seeds. Clean Up team
return is 4,004 / 4,802 and falls to zero when every cleaning action is replaced
with staying still. This establishes useful cleaning in those episodes, not
altruistic preferences or independently learned cooperation: checkpoint training
provenance is unresolved. **The files are excluded from strict private-reward
emergence evidence:** their latest modification is commit `7102d032` ("fix
transfer"), and both TRANSFER and SVO save to the same `reward_individual`
filenames. The TRANSFER configs actually mix others' rewards. The provenance
audit and effective-reward gate are linked in the report; all six of our executed
training configs separately pass the private-reward gate. Twenty evaluation
episodes retain all-agent traces.

Use a separate environment, not the simulator's dependencies. The scripts expect
the author source at `../research/external/SocialJax_v1_1_0` relative to this repo:

```bash
git clone --depth 1 --branch socialjax_v1.1.0 https://github.com/cooperativex/SocialJax.git ../research/external/SocialJax_v1_1_0
# Required commit: ac976f2911a2831760b53ac89a5c4229b1c6e12d
# Install examples/socialjax_official_smoke_v1/requirements-cpu-lock.txt
# in an isolated Python 3.12 environment, then use that interpreter:
python scripts/socialjax_official_smoke.py --independent --episode-check
python scripts/socialjax_checkpoint_inventory.py
python scripts/socialjax_frozen_eval.py cleanup
python scripts/socialjax_frozen_eval.py harvest_open
python scripts/socialjax_frozen_eval.py cleanup --official
python scripts/socialjax_frozen_eval.py harvest_open --official
python scripts/socialjax_frozen_eval.py cleanup --official --disable-clean
python scripts/verify_socialjax_evaluations.py
python scripts/socialjax_checkpoint_report.py
```

The authors designate this release for reproduction and warn that later versions
fix agent overlap. The paper's IPPO table uses 300 million steps, while the pinned
repository defaults to 100 million. Neither budget has been reproduced here.
See the [compute audit](examples/socialjax_official_smoke_v1/compute_audit.json).

## Aerial ball relay pilot

The [ball-game report](examples/ball_relay_v1/index.html) adds a distinct task
family: three native 3D drones, a ballistic ball, catches and a goal ring. It is a
passing drill, not full football. Independent tabular policy-gradient learners
choose advance/pass/shoot/hold; off-ball hover, aiming and gripper primitives are
fixed. Eighteen models compare individual, fixed-social and team reward under
movement budgets that do or do not permit solo completion.

Greedy evaluation and stochastic sampling give substantially different results.
The report includes both, policy concentration, random and scripted references,
and the dedicated-pass-action ablation. Do not interpret a successful greedy
replay as convergence or learned social preferences. See the
[protocol and limitations](docs/ball_relay_protocol.md).

```bash
python scripts/ball_pilot.py --out examples/ball_relay_v1
python scripts/ball_policy_audit.py examples/ball_relay_v1
python scripts/ball_report.py examples/ball_relay_v1
python -m uavsim.ball_replay examples/ball_relay_v1/ball_budget6_alpha0.5_seed111.json outputs/ball_replay
```

## Learned service-game pilot (December 2026)

The new [service pilot](examples/service_pilot_v1/index.html) trains independent
tabular Q policies in four conditions of one maintenance-task family: service
benefits others, oneself, a neighbor, or is unnecessary. It uses the existing
3D kinematics and native camera. High-level choices are learned; flight control,
separated lanes and ideal station-lamp sensing are fixed. Social reward weights
are specified, **not learned**. No radio messages are exchanged; social training
does use others' rewards. This is not a visual policy or an aerodynamic simulator.

```bash
python scripts/service_pilot.py --out examples/service_pilot_v1
python scripts/service_report.py examples/service_pilot_v1
python scripts/service_failure_stress.py examples/service_pilot_v1 examples/service_failure_v1
python scripts/service_deviations.py examples/service_pilot_v1 examples/service_pilot_v1/unilateral_deviations.json
python -m uavsim.service_replay examples/service_pilot_v1/public_n6_alpha0.5_seed71.json outputs/service_replay
```

Install the package first as described below. See the [predeclared pilot protocol](docs/service_pilot_protocol.md),
[failure protocol](docs/service_failure_protocol.md) and [deviation diagnostic](docs/service_deviation_protocol.md).
The report explicitly marks partial versus complete results. A completed pilot
contains 108 models (four conditions × three population sizes × three objectives
× three training seeds), raw evaluation records and saved Q tables. Error bars
are training-seed ranges, not confidence intervals. An exact centralized reference
is checked against the native trajectories for the supported default setting.
The separate failure test evaluates frozen policies; they were not trained on loss.
These experiments do not establish novelty, stable altruism, real-world drone
performance, or safety of general AI.

![Six-drone search and rescue](examples/demo/swarm.gif)

## Run

Python 3.10+; CPU only. No model weights, GPU, accounts or rendering server needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e .
python run.py demo
```

Open `outputs/demo/index.html`: a playable recording with a timeline, a projected
3D observer camera, a radio-link map and an onboard camera. `swarm.gif`, PNGs and
`trace.json` are also exported. Drones act in one shared world, not separate
environments juxtaposed for display. Replay speed is approximately 8x simulation
time. The observer sees ground truth; policies do not see the observer view.

```bash
python run.py demo --agents 8 --scene clutter --heterogeneous
python run.py demo --no-radio --no-loss --out outputs/no_radio
python run.py experiment --seeds 10
python run.py list
python run.py native --scenario closing_passage
python -m unittest discover -s tests -v
```

## What is implemented

* One clock and joint integration of every drone, sharing the original
  first-order velocity dynamics and pinhole RGB renderer.
* Range/line-of-sight beacon detection; unknown task positions are not disclosed.
* Local radio with range, packet loss, delay, task-memory exchange and stale
  teammate intentions. No instantaneous team-wide knowledge or death broadcast.
* Tasks requiring simultaneous nearby, slow-moving drones for a configurable
  dwell interval. Optional medic requirement and heterogeneous speeds.
* Scripted agent failure, spatial environmental hazard probability, exact swept
  inter-drone collision detection and conservative box collision detection.
* Local heuristic search, task reservations and collision avoidance. The world
  evaluates collisions independently; avoidance is not guaranteed safe.
* Seeded experiments, full configuration manifests, CSV metrics and plots.

Native task scenes remain single-drone tasks with their original scoring; the
new `open` and `clutter` SAR scenes have collective scoring. This release does
not convert all 36 legacy objectives into collective objectives.

## Extend

`Config` in `src/uavsim/swarm.py` controls team/task size, coalition size,
communication, losses, sensing, heterogeneity and timing. `World.observations()`
defines the information boundary. A policy needs only `act(observation)` returning
`{"velocity": [vx,vy,vz], "intent": task_id_or_null}`. Use `rollout(config,
policy_factory, record=True)` to compare policies without changing the world.

```python
from uavsim.swarm import Config, rollout
from uavsim.policies import LocalRescuer
from uavsim.replay import export

world = rollout(Config(agents=6, coalition=2, loss_agent=0, loss_time=18),
                lambda i: LocalRescuer(i, coordinate=True, social_weight=1),
                record=True)
export(world, "outputs/custom")
print(world.metrics())
```

The social weight changes a heuristic task-selection preference, not a learned
reward or a demonstrated measure of altruism. Task credit is evaluator output.
Learned MARL policies, reward-training loops and pixel-based perception are
extension points, not implemented claims. This is a kinematic screening simulator,
not a rigid-body flight simulator. Disabled agents are removed from active flight
and drawn on the ground; wreckage physics is not simulated. Radio uses distance
only; beacon sensing additionally tests obstacle occlusion.

## Evidence

[Higher-load SAR study](examples/sar_stress/index.html) contains 160 predeclared
factorial runs (radio, scheduled loss, environmental hazard and one/two-agent
tasks), paired scenario checks, mission-end metrics, and two predetermined
rendered examples. Run `python experiments_sar_stress.py`,
`python experiments_counterfactual.py`, then `python render_sar_stress_report.py`.
With two-agent tasks, radio improved mean rescues by 1.4–1.8 of 12 across the four
loss/hazard settings; one-agent tasks remained ceiling-limited. Messages bundle
discoveries and intentions, so this is not a mechanism-isolating result. An
additional 18 participation interventions show that contribution and any label
of costly helping depend on the counterfactual and declared private cost.

An additional [anchor mechanism diagnostic](examples/anchor_diagnostic/index.html)
compares private utility, value-ratio social utility and weighted team welfare
using identical finite trajectory candidates. Run `python experiments_anchor.py`.
The last two objectives produced identical decisions in five development seeds,
as expected algebraically. This is a shared-information, planar planner diagnostic,
not a reproduction of the paper's gradient planner, a no-message policy, or a
trained UAV controller. Its reconstruction choices and raw trajectories are saved
with the results. It is separate from the rendered SAR environment below.

`ExplorationModel.projected_round(...)` additionally provides sequential projected
ascent using central differences, Dykstra projection and backtracking. It uses the
same explicitly declared utility, rather than assuming the paper's printed hand
gradients are consistent. Its initial step, iteration budget and quadrature are
reconstruction choices. See [numerical checks](examples/anchor_diagnostic/projected_checks.json):
projection was compared with independent constrained quadratic minimization, and
five initial-planning seeds checked social versus scaled-welfare updates. These
are optimizer checks, not repeated-horizon performance results or the original
paper's figures. The CLI experiment above still uses finite candidates.

[Projected-planner sensitivity results](examples/projected_sensitivity/index.html)
contain 60 repeated-horizon runs crossing global value scale, self-overlap and
private/social utility. Reproduce with `python experiments_projected.py`, then
`python render_projected_report.py`. Mean coverage improved slightly in all six
paired settings, while fixed-asset exposure increased in four and decreased in two.
These small development-seed results support a parameter-dependent tradeoff, not
a general risk-reduction claim or a reproduction of the authors' experiments.

For SAR, `world.mission_metrics()` separates completion/deadline losses from
post-completion losses; unfinished completion times remain `None`. The original
`metrics()` retains full-horizon metrics for compatibility. `LocalRescuer`'s
social weight acts on received reservation claims, so it has no effect in a
no-radio episode starting with empty peer memory. Those runs do not test learned
altruism; they use local sensing and preprogrammed search conventions.

[Exploratory results](docs/EXPERIMENTS.md), [raw runs](examples/experiments/runs.csv)
and [demo event log](examples/demo/trace.json) are included. Experiments use matched
development seeds 1060–1069. Original held-out paper seeds 1–40 are not used.
These runs port the factors of the earlier abstract SAR experiments into continuous
motion; their scores are not interchangeable with the grid-world results.

Tests cover information boundaries, delayed one-hop communication, coalition and
skill requirements, one-time rescue credit, disabled agents, swept collisions,
determinism, action order, dynamics and reset/render of all 36 native scenes.


### Ball optimizer diagnostic (V2)

The original ball pilot is preserved. `docs/ball_optimizer_protocol.md` specifies
an optimizer-only comparison with 36 fresh training runs and greedy plus sampled
policy evaluation. Social weights remain fixed. Run from this repository with
`PYTHONPATH=src`:

```powershell
$env:PYTHONPATH='src'
python scripts/ball_optimizer_pilot.py --out examples/ball_optimizer_v2
python scripts/ball_optimizer_report.py examples/ball_optimizer_v2
python scripts/ball_optimizer_audit.py examples/ball_optimizer_v2
```

This is a diagnostic at one learning rate per optimizer, not a claim of
convergence, a tuned algorithm comparison, or learned social preferences.


### Shared charging and delivery (third task family)

`examples/charging_v1/index.html` contains scripted controls, a unilateral
charging-duration audit, and native 3D videos with six drones. The 36-model
learning pilot is separate from these scripted findings; the report states its
completion count. See `docs/charging_protocol.md` for information assumptions,
fixed admission priority, dedicated-dock control and battery-model limitations.

```powershell
$env:PYTHONPATH='src'
python scripts/charging_pilot.py --out examples/charging_v1
python scripts/charging_report.py examples/charging_v1
python scripts/charging_replay.py --out examples/charging_v1/replay_scripted_n6_p1
```

No result from a scripted threshold controller is labeled learned altruism.


### Offline learning of a social reward coefficient

`examples/reward_design_v1/index.html` reports six outer-learning runs and42
final policies. The outer objective explicitly maximizes team material return;
this is reward-design optimization, not spontaneous altruism. Fixed personal,
social and team baselines include600- and2200-episode budgets. The learned
coefficient had no mean advantage over the2200-episode direct-team baseline in
these two contexts; three outer seeds do not establish equivalence.

```powershell
$env:PYTHONPATH='src'
python scripts/reward_design_pilot.py --out examples/reward_design_v1
python scripts/reward_design_report.py examples/reward_design_v1
python scripts/reward_design_audit.py examples/reward_design_v1
python scripts/reward_design_replay.py examples/reward_design_v1
```

See `docs/reward_design_protocol.md` for validation cost and inference limits.
