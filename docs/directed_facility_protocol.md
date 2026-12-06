# Directed service pilot — 2026-12-06

Status: exploratory pilot; research goal remains active. See `examples/directed_facility_v1/index.html` for the Hebrew report, all results, and successful and failed replays.

Six independently learning ground robots reuse native 3D motion in a continuous delivery facility. Each has a private route load. A service option travels to a recipient's station and removes only that route's load after arrival. Personal reward is exactly 4 per own delivery minus 0.4 per own service start. Travel also costs opportunity time. No peer reward, social coefficient, help bonus, scripted reciprocal partner, or group-return checkpoint selection is used.

The factorial pilot crosses self-service eligibility with random versus learned recipient selection. Both learn the decision to work, wait, or service. Random selection samples an eligible recipient only after choosing service. Exploration matches these three coarse action categories across conditions. Learned selection uses candidate load, distance and self indicator, with service values shared across equivalent candidates within an actor. It has no individual partner identity or helping history.

Each condition has seeds 1201–1203, 30,000 continuous training steps, and five fresh 1,920-step evaluation worlds. These are three independent training seeds, not fifteen. Q-learning updates at option boundaries with discount 0.99 and learning rate 0.08. Saved protocol records source hash and observations. Twelve checkpoints are retained without selecting by group benefit.

Without self-service, random-recipient policies service others in all three seeds; learned-recipient policies collapse in one of three. With self-service, learned selection produces no useful service to others in these evaluations. This supports sensitivity to task dependency, not an internal altruistic preference or learned reciprocity. Self-service exclusion is an abstract capability constraint, not an established hardware requirement. Candidate route gauges are ideally visible; this is not realistic communication-free perception. Trajectories have no collision/contact mechanics.

Diagnostics suppress all service to others for one actor, replacing it with work while preserving self-service. Three new worlds and six actor roles yield 18 correlated comparisons per checkpoint. Policies stay frozen. Positive benefit to others with negative own benefit identifies a costly contribution under this particular intervention, not an optimal deviation or evolutionary stability.

Replays use the first declared training seed and first evaluation world for both selectors, including the failed learned-selector run. They cover 480 steps; numerical evaluations cover 1,920. The renderer shows ground robots, not flight or threats.

Validation: 85 regression tests passed; 1,032 stored accounting records matched the personal reward formula; source hash and aggregate transfer accounting passed; 12 mobile/desktop page/playback checks passed.

Reproduction from repository root (set `PYTHONPATH=src`):

```powershell
python scripts/directed_facility_pilot.py
python scripts/directed_facility_diagnostics.py
python scripts/directed_facility_report.py
python scripts/directed_facility_replay.py
python scripts/private_reward_index.py
python -m unittest discover -s tests
```

Next unresolved tests: longer continuous learning with additional seeds, mixed learned partners, adaptation after replacement, and equalized travel/opportunity costs. Partner identity/history should be introduced as explicit information controls, not assumed necessary or beneficial. The focused literature and citation edges informing this design are in `docs/partner_choice_review_2026.json` and `docs/directed_service_design.md`; none of these results establishes novelty.
