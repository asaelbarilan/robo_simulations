# Exploratory unilateral-deviation diagnostic

Recorded after observing occasional cooperation with individual reward. Test all
n=6 checkpoints (four tasks, three social weights, three training seeds). Use the
original first evaluation seed 910000; this is post-hoc mechanism analysis, not a
new held-out performance claim. Keep every other policy frozen but allow it to
respond to changed station lamps. Fix the action tie-breaking random field.

For each focal drone, enumerate all 2^8 open-loop binary action sequences. Select
the sequence maximizing its MATERIAL return, regardless of its training reward.
An improving deviation is a lower bound on exploitability; failure to find one is
not proof of Nash equilibrium because history-dependent deviations are excluded.
For social/team checkpoints, private exploitability is not failure to optimize
their specified social objective. It measures the cost of replacing that objective.

The batched transition evaluator uses the same exact macro reduction as the
finite-horizon reference (default travel time makes every option feasible).
Replay each selected deviation in the native 3D dynamics and verify its material
return. Compare the baseline to native rollout too. Publish the sequence, focal
gain, resulting team change and checkpoint hash, not only a favorable example.
