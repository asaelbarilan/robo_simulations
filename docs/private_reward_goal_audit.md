# Evidence audit for the active private-reward research goal

Living research status, 2026-12-06. The goal remains active. No thesis or novelty claim is selected. This is an evidence map, not a new definition of success.

## Current status, 7 December 2026

Anchor **v4 terminated with exit1** after138 completed cases, before completing
profile1/private/seed1720. Exact failing input was captured in a separate
deterministic rerun: physical projection violation1.7805459884279173e-10 exceeded
the unchanged1e-10 tolerance. Failure status and exact exploration/projection
source snapshots are retained with v4. No case was discarded.

Prepared **v5** preserves the complete successful solver body. A wrapper only
catches its infeasibility rejection, reruns the same solver, projects onto the
box and contracts uniformly toward the fixed start if an edge exceeds its
bound, then recomputes the original feasibility and dual-gap certificates.
No tolerance or scientific setting changed. The captured case has certified
gap1.7101081835e-11 after repair. All103 previously passing diagnostic outputs
and certificates are exactly unchanged; the fourth captured failure is repaired.
Eight exploration tests pass. The runner verifies source equivalence, SciPy
version and all138 inherited row hashes, with separate v5 outputs. The new batch
is now live (session80832), and the complete previously failing seed1720/private
rollout finished successfully. Independent path-derived metrics verified all139
available rows, including that new case. Provenance SHA256 is
94cb6d1595f8f4565def6727570e5578e572f1e0aa1236604dbb31bc84807a4e.
Full-study robustness and aggregate effects remain unverified.
Historical v4 progress below predates this numerical failure.

The all-seed Graph-IPD report renderer is prepared in
`scripts/graph_ipd_all_seeds_report.py`. It refuses partial batches before
reading outcomes or writing artifacts. Once all18 populations are audited,
it checks raw-summary hashes, seed identities and summary statistics, then
shows every seed and mean +/-1SE for mutual CC and C-action fractions separately.
Compilation and the current incomplete-study refusal passed. No full report
has been generated; visual QA and scientific interpretation await completed data.
This change does not touch active trainers or evaluators.

The previous anchor reconstruction revision was **v4**. v2 stopped after50 complete
cases at profile0/private/seed1726; v3's200000 projection cap also failed later
within that case. Both failures and all completed rows are preserved. The v4
module retains v2 Dykstra behavior and replaces only its failure branch with
SLSQP on the same convex Euclidean projection problem, checking physical
feasibility and a quadratic Lagrangian dual-gap certificate. Three captured
failure inputs,100 random inputs and seven exploration regression tests pass.
The final solver's maximum absolute diagnostic dual gap was1.49e-11. All50
v2 completed rows are inherited with hashes and exact source equivalence
outside the previously unreached failure branch. A versioned protocol records
the numerical adaptation; it is not an author implementation or evidence of
the scientific effect. The full seed1726/private rollout has now completed,
and independent path-derived metrics verified all97 rows available at the latest
check, with provenance SHA256316d1a537bf6aef5e016ce1fc82ece156dc4dbd0f796c39dc809e03317b3b086.
Full-study robustness and
aggregate effects remain unverified. Earlier v2/v3 descriptions below are historical.

Scope clarification: the paper-derived learning environments run so far are
CleanUp, Commons Harvest and Graph-IPD, trained separately. The native robotic
facility is an additional task family. Seeds, history lengths and reward/control
conditions are not additional tasks. The anchor exploration task has no RL and
is not counted among the trained environments. No multi-task policy has been
demonstrated. Paper reproduction takes priority over adding invented tasks.

The predeclared CleanUp300M batch is now live on the local GPU, with seeds30/31/32
scheduled sequentially. The first seed has passed32.8M environment steps;
none of these300M runs has completed. See
`socialjax_cleanup_300m_protocol.json` for the source commit and deviations.
The nominal horizon matches paper Table8, but8 environments/16 minibatches and
independent parameters differ from its256 environments/500 minibatches and
shared policy. This is a paper-horizon private-reward experiment, not an exact
replication of the main paper figure. It also changes the linear learning-rate
schedule relative to8M. No outcome or convergence conclusion follows from
training progress, and no best-seed selection is allowed.

The saved seed30 executed configuration was checked directly: `REWARD=individual`,
`PARAMETER_SHARING=false`, and effective `shared_rewards`, `svo`, `interest`,
`inequity_aversion`, `cf` flags are all false. Source tracing in pinned
`algorithms/IPPO/ippo_cnn_cleanup.py` lines147-178 shows the independent
transition receives `reward[:,i]`; the grouped-reward transformation at
lines151-153 is commented out. Thus the retained `SHAPING_BEGIN` and
`REW_SHAPING_HORIZON` configuration fields do not activate social shaping in
this path. The environment's default branch at
`socialjax/environments/cleanup/clean_up.py` lines1454-1456 gives the agent's
apple-collection indicator multiplied by `num_agents` (7); terminal reset
steps zero this reward at lines1501-1505. Cleaning has no direct bonus in
this branch. The factor7 is a reward scale, not a sum of teammates' rewards;
it must be retained when comparing absolute returns to the source. These
checks establish the implemented reward path, not learned altruistic motives.

Figure 2's five value profiles have now been visually recovered from PDF page10:
`[1,1,1,1]`, `[10,10,10,10]`, `[50,50,50,50]`, `[10,10,1,1]`, and
`[50,50,10,10]`. The existing anchor reconstruction uses `[40,40,15,15]`
from Figure1; it matches none of the Figure2 configurations. See
[the configuration audit](anchor_figure2_configuration_audit.json). This closes
a specification gap, not the missing parameter or full reproduction gaps.

The five-profile reconstruction is now running under the predeclared
`anchor_five_profiles_protocol.json`: 50 paired seeds per profile, 500 rollouts
total, with the unresolved reconstruction settings explicitly retained. It is
an anchor reference comparison with prescribed social utility, not private-reward
learning. Version1 stopped after four completed rollouts: profile0/private/seed1703
hit the2000-iteration Dykstra projection cap. Its failure and completed outputs
are retained. A captured-input diagnosis converged at unchanged1e-10 tolerance
with a20000 cap and matched independent SLSQP within8.8e-9 in coordinates.
Five exploration tests, including the captured boundary-case regression, pass.
Version2 reruns every case with the larger cap and checks exact equality against
all four completed v1 rollouts. This numerical repair changes neither utilities
nor profiles; full-run robustness and aggregate results remain unverified.
Independent reconstruction from saved paths has now verified all37 completed
v2 cases available at the check: uncertainty, raw and value-weighted exposure,
minimum separation, movement limits, bounds and case identities. No partial
effect comparison was computed; this verifies data integrity, not reproduction
of the paper's conclusions.

History1/history10 rep0 checkpoints at20k passed integrity checks across all64
actors and224 input layers per condition. Input dimensions are2 and20 as required;
all tensors are finite, and the effective configs have no initial cooperation
bias option enabled. See `graph_ipd_history20k_integrity.json`. This is model
integrity evidence, not a performance comparison or convergence result.

Completed frozen200k training-regime comparisons and frozen20k cross-population
compatibility are documented below. Cross-population effects depend on composition;
all player signs persist when measured per encounter. Continued adaptation in
the graph game remains untested. Additional training seeds and paper history1/10
conditions are running; repeated-future causal action study is incomplete.
CleanUp8M produced positive returns in one of three training seeds, and disabling
all cleaning removed those returns for that population. This is useful cleaning
in one population, not replicated personal sacrifice or intrinsic preference.
The anchor exploration reconstruction and all full statistical paper reproductions
remain incomplete. No fresh paper-mechanism transfer to native3D has been demonstrated.

## Historical reproduction evidence added on 6 December 2026

The table below this section records the earlier robotic facility work. It must
not be read as a completed audit of the later paper reproductions.

- **Anchor exploration paper:** partial reconstruction only. Its prescribed
  altruistic weights and trajectory sharing do not demonstrate learned helping
  from private rewards without communication. Published-figure reproduction is
  still incomplete.
- **SocialJax CleanUp and Harvest:** private-reward configurations were trained,
  at budgets much smaller than the paper's. CleanUp did not establish useful
  helping; Harvest often exhausted the resource. These are bounded findings,
  not evidence that cooperation cannot be learned. See
  [the discount study](../examples/socialjax_horizon_study_v1/index.html).
- **Graph-IPD:** original source and an explicitly corrected variant were run
  through a documented synchronous adapter. At the fixed20k checkpoint, frozen
  learned partner choice produced .3868/.7048 cooperative-action fractions
  (original/corrected), versus .1217/.3186 with random partners for the same
  player weights. Every player improved cumulative private return in every one
  of eight evaluation worlds per condition. This is **one trained population
  per condition**, not eight training replications. The original's cooperation
  declined from its5k checkpoint; stability is not established. See
  [the20k evaluation](../examples/graph_ipd_eval20000_comparison_v1/index.html).
- The global history input is material: shuffling its candidate association
  produces behavior close to uniform matching, as expected analytically from
  the selector's permutation equivariance. This is a consistency control, not
  independent evidence of emergence. See
  [information control](../examples/graph_ipd_information_control5000_v1/index.html).
- A **random-matching-trained baseline** has passed initialization, reward,
  valid-partner, and training-update checks. Its frozen5k evaluation is complete:
  original cooperation LL/LR/RR=.5541/.2798/.2470; corrected
  .5207/.2514/.2844 (first letter is learned/random training matching, second
  is evaluation matching). LL improves every player's mean cumulative return
  versus RR in these populations. Under common random matching, LR minus RR
  changes sign across source/corrected conditions, so there is no consistent
  transfer advantage of the learned-selection-trained player population at
  this checkpoint. See [training-regime comparison](../examples/graph_ipd_training_control5000_v1/index.html).
  Long training, additional checkpoints and independent training seeds remain
  incomplete; this is not a generalization or convergence result.
- A **single-action counterfactual instrument** passed exact identity replay,
  all64 prefix action/selection hashes, immediate material effects, and
  per-player reward accounting. The declared20k mechanism study is running.
  Instrument validation is not evidence of long-run sacrifice or reciprocity.

### Remaining requirements and the evidence needed

| Requirement | Evidence still needed |
|---|---|
| Learning-regime effect | Completed matched random-trained versus learned-selection-trained comparisons, with all declared seeds/checkpoints retained |
| Stable private-reward helping | Later fixed checkpoints, independent training populations, and continued learning with changing partners; frozen evaluation alone is insufficient |
| Personal cost versus future return | Completed paired action study, then repeated stochastic continuations from the same states where variability requires them; one realized future is not an expected value |
| No-communication robotic relevance | Explicit local sensing and memory during training, with visibility and information constraints; both matrix-game global histories and facility recipient gauges are currently idealized |
| Physical task dependence | Travel, service capacity, battery/risk/agent-loss mechanisms and valid self-service/dependency controls in the existing3D simulator; unlimited simultaneous invitations do not establish this |
| Cross-population cooperation | Frozen20k compatibility completed with composition-dependent individual effects; actual adaptation to new learning partners remains needed |
| Reviewable demonstration | An honest3D trace/video of the tested learned policies and conditions, linked to results; a matrix-game plot cannot stand in for this |

The current matrix-game evidence supports useful learned partner choice under
the tested information and interaction rules. It does not complete the robotic
goal, establish an intrinsic altruistic objective, or settle a thesis question.

| Requirement | Current evidence | What it does not establish |
|---|---|---|
| Personal reward only | Source and accounting audits: own deliveries minus own service costs; all actors learn | Internal motivation cannot be read from reward bookkeeping alone |
| No prescribed reciprocator or group-based policy selection | All declared source seeds/checkpoints retained; random recipients are random, service decisions learned | Random recipient selection is not learned beneficiary choice |
| Persistent task and native 3D motion | Continuous facility, actual travel to stations, videos and traces | Ground service abstraction, not realistic aerial repair or threat dynamics |
| Behavior before personal work becomes impossible | Memoryless census found none; bounded-history controls produce strict-value feasible service | Sparse contexts and tied zero values also produce service; those must be excluded from learned-preference claims |
| Immediate and accumulated personal cost | Memory-preserving SERVICE/WORK/WAIT interventions, gamma .99 and raw returns, three continuations per eligible state | Conditional finite-state evidence, not all-state optimality or precise expected values |
| Benefit to others | Positive counterfactual other-agent returns in a subset; 23/59 raw-mean costly contributions at 120k, 10 consistent across three continuations | Does not prove internal altruistic preference or robust reciprocity |
| Multiple independent sources | Five fresh source seeds per selector/history; earlier source seeds and all outcomes documented | Many events share few source seeds; one seed dominates several history findings |
| Information controls | Memoryless versus bounded own-action/load-trend history; no peer reward or identity in inputs | Twelve-fold table capacity/sample demand changes; ideal route gauges remain |
| Dependency controls | Memoryless self-service comparison; history self-service control completed: learned selector prefers self-service, no positive-margin other-service in five seeds | Capability changes action set and geometry, not only dependence |
| Stability | Continuous memoryless training, mixed partners, replacement/exploration controls; history extension to 240k completed with exact 120k policy/trajectory prefixes; mixed persistence results | No convergence proof; 120k action-cost results cannot be carried over to later checkpoints |
| Changing learned partners | Memoryless replacement studies plus20 balanced frozen history-policy mixtures,100 matched-world evaluations; source hashes and120 role-policy equalities verified | Frozen compatibility only; history-enabled adaptation with learning replacement partners remains untested |
| Literature alignment | Existing evidence ledger and focused 2026 partner-choice review linked from the entry page | Findings are not a demonstrated literature gap or original algorithm |
| Reviewable artifacts | Code, policies, raw results, readable Hebrew reports and paired native rendering published | A long experiment log is not a completed paper or validated physical demonstration |

## Remaining distinctions that matter

1. **Instrumental mutual benefit:** helping is worthwhile in the actor's own expected return. A social reward is unnecessary for this behavior.
2. **Costly contribution under the tested deviation:** a policy chooses an action that benefits others but loses own return compared with a defined alternative. This is observed in some probes, but imperfect estimates or nonconvergence remain explanations.
3. **Internal altruistic preference:** a policy objective or preference gives weight to others independent of personal return. The current personal-reward experiments do not identify this, and such a weight must not be inserted to satisfy the goal.

## Decision discipline for the next steps

Do not select the highest team-return schedule as evidence of spontaneous helping. Do not call a positive Q margin evidence of correct value estimation. Do not call zero-valued tie-breaking learned helping preference. Do not transfer a counterfactual classification across policies, horizons, information states or self-service capabilities.

Use the duration/capability controls to decide the next targeted test. If costly candidates remain after more learning, re-probe the declared later checkpoints rather than cherry-picking earlier events. If self-service removes other-service preferences, describe task dependence explicitly. If history-enabled policy behavior is fragile under partner changes, report that as a limitation rather than introducing a social bonus.

Completion remains unproven while these mechanisms and limits are unresolved. This audit should be updated with observed results, not with intentions or a narrower success criterion.

## Reviewed robotic follow-ups previously outside the main index

The saved240k action probe and history-policy mixing study were revalidated on
6 December; no new training was performed for this review. Source/code hashes,
policy identities and material reward accounting passed. See
[the combined report](../examples/directed_history_mix_v1/index.html).

At240k,33 eligible service states generated99 continuation replicates. Against
working,16 states had negative mean own return and positive summed others'
return at3840 steps;6 retained these signs in all three continuations. These
are conditional sampled states, concentrated in a few source seeds, not33
independent training populations. No state showed positive mean own and
others-total undiscounted differences at that horizon. This does not establish
expected-value optimality or an intrinsic altruistic motive.

The20 frozen mixtures varied strongly, with no consistent direction of mean
change across selection methods/checkpoints. Mixing can change compatibility
without demonstrating learning-based adaptation to a new partner. The robotic
requirement remains incomplete.

## Matched 20k random-training control completed

The fixed rep0 20k checkpoints were evaluated for eight worlds of 1000 rounds
with frozen policies. Source and corrected conditions each retain one trained
population per regime. LL/LR/RR cooperation is .3868/.1217/.1154 in the source
and .7048/.3186/.0902 with both corrections. LL improves mean cumulative private
return for all32 identities relative to RR in each condition. Under common
random evaluation (LR versus RR), the corrected population improves all32
identities' mean returns (+182.71 on average), while the original improves7
and reduces25 (+5.04 overall average). Thus an aggregate gain does not imply
every actor gains. Unlike the corrected5k result, the corrected20k checkpoint
shows a transfer advantage under this matching rule. This is not a convergence,
causal-mediation, intrinsic-preference or cross-seed generalization claim.

All stored actor hashes remained unchanged; evaluation protocols and material
payoff accounting passed. See [the20k training comparison](../examples/graph_ipd_training_control20000_v1/index.html).

## Frozen 50k milestone evaluation completed

All four predeclared source/corrected by learned/random selection evaluations
completed (eight worlds each,1000 rounds,rep0). Cooperation source=.7411/.5267,
corrected=.7238/.3485. All32 players gain cumulative private return in every
evaluation world in each condition; all32 also improve mean payoff per
interaction. Average cumulative gains are171.53 and300.30 respectively.
Source random-selection performance increased substantially since20k, and the
source/corrected ranking changed. This is one population per condition and
does not support monotonicity or a general effect of the code corrections.
The50k random-trained baseline is not ready, so no50k LL/LR/RR claim is made.
All actor hashes and material-payoff accounting passed. See
[the50k evaluation](../examples/graph_ipd_eval50000_comparison_v1/index.html).

## CleanUp action-sampling control: three short-budget seeds

All three800k seeds30/31/32 completed independent/shared action-key evaluation
for both initial and trained policies over the same eight worlds. Instrumented
independent evaluation exactly reproduced48 stored baseline traces. Shared
action sampling retained all seven RNG splits and matched all48 external
environment-key sequences. No reward or policy weights changed.

Independent sampling returned zero in all cases. Shared sampling mean team
return was17.2083 before training and3.7917 after training. Initial seed means
were10.5/16.625/24.5; trained2.625/1.75/7.0. Every short-budget trained policy
underperformed its initialization under shared sampling in mean team return.
All three positive initial runs used world27007; trained positive runs used
27007 plus one27006 occurrence. These are24 runs over eight repeated worlds,
not24 independent world designs or training seeds. High action agreement
under shared sampling is not evidence of useful learned helping.

Training agent0 metrics did contain positive material rewards in each seed,
so an explanation of literally no reward discovery is ruled out. Aggregate
logged metrics cannot identify every actor or successful episode. The longer
budget study and its sampling control remain incomplete. See
[the sampling control](../examples/socialjax_rng_control_800000_v1/index.html).


## Complete 20k single-action mechanism study

Both fixed batches completed all16 cases, eight identities by two forced actions,
over four worlds each. The analyzer verified all64 matched state contrasts,
unchanged policy hashes, matched prefixes and material payoff accounting.
Original policy-selected helping occurs in8/32 states; corrected15/32.
At1000 rounds and gamma1, costly-to-actor/beneficial-to-others-total counts
are1/8 and8/15; mutually positive counts are2/8 and4/15. Mean actor effects
are+4.5625 and-2.3667 respectively. With gamma.99 these means become
-.9962 and+.0242; category counts also change. These are finite sampled
continuations, not conditional expected values. One trained population per
condition, one continuation per state/action, and frozen partners prevent
inference of stable sacrifice, intrinsic preferences or adaptive reciprocity.
All forced contrasts, including states where policies did not select helping,
remain in the artifact. Repeated-future design is documented but not run.
See [the report](../examples/graph_ipd_action_study20k_analysis_v1/index.html).


## Complete CleanUp training-budget study

All six runs and frozen independent-sampling evaluations completed. The analyzer
verified private reward flags, config differences, checkpoint hashes, raw reward
and action traces, and identical initial-policy traces across paired budgets.
At800k all three seeds return zero. At8M mean team returns by seeds30/31/32
are0/209.125/0. Seed31 private means are32.375,13.125,30.625,58.625,
16.625,30.625,27.125; the other two are zero for every player.
This is one successful training seed, not consistent cooperation. Budget also
changes learning-rate annealing; training batch/budget still differ from paper.
The all-three-seed8M RNG control has launched; cleaning availability control
is ready but not yet run. No inference of useful cleaning or altruistic motive.
See [budget report](../examples/socialjax_cleanup_budget_study_v1/index.html).


## Complete 8M CleanUp sampling control

All3 long-budget seeds completed exact independent replay and shared-key
evaluation. All48 baseline traces and48 paired environmental key sequences
passed. Trained independent seed means are0/209.125/0; shared0/166.25/0.
The only positive trained seed remains31, with8/8 positive worlds under
independent sampling and7/8 under shared sampling. Untrained shared means
remain10.5/16.625/24.5, each positive only in world27007.
Shared randomness does not rescue the two unsuccessful long runs.
This is not a causal attribution to cleaning or intrinsic altruism.
All-six-checkpoint cleaning ablation is now active; no outcomes claimed yet.
See [long sampling report](../examples/socialjax_rng_control_8000000_v1/index.html).


## Complete 50k training-regime comparison

Random-trained baselines reached the fixed50k snapshot and completed frozen
evaluation in all eight worlds. LL/LR/RR cooperation is .741109/.526699/.054371
in source and .723850/.348471/.057125 in corrected code. Mean personal
cumulative returns are192.8875/21.359375/-356.503125 and
179.0796875/-121.2234375/-354.3 respectively.
All32 identities improve mean personal return in each of LL-RR, LR-RR and
LL-LR, in both source conditions. The LR-RR gains are377.8625 and233.0765625.
Thus transfer under common random matching is now positive for all players
in both conditions, unlike the mixed original20k result. This remains one
training population per regime/condition, not cross-seed convergence.
All evaluation protocols, actor hashes, checkpoint hashes and material
accounting passed. Global history and unlimited interactions remain robotics gaps.
See [matched50k report](../examples/graph_ipd_training_control50000_v1/index.html).


## Complete all-six-checkpoint cleaning-availability control

All96 paired initial/trained world records were retained and validated.
The one successful8M seed31 falls from mean team return209.125 to0 when
all requested cleaning actions are replaced by stay; all seven private
means fall to0. All other trained and all initial policies remain0.
This supports dependence of the successful frozen policy on cleaning
availability. It does not isolate an individual's helping cost, recipient
benefit, conditional expected sacrifice, reciprocity or intrinsic preference.
The all-agent action substitution changes downstream states and policies
were not retrained. One successful seed out of3 remains a robustness gap.
Raw reward sums, requested/executed action mapping, checkpoint/source
hashes and fixed protocols passed. Mobile report and plot checked.
See [cleaning report](../examples/socialjax_cleaning_ablation_v1/index.html).


## Anchor initialization sensitivity completed

All12 declared runs completed:3seeds x private/social x cold/warm.
Same first executed step and motion/domain constraints verified; all raw
records and metric contrasts audited. Cold social-minus-private minimum
separation is+.012990/+.037209/+.046712. Warm shift-plus-Gaussian.02
gives-.111590/-.048151/+.122335. Weighted exposure differences are
+.138033/+1.644540/-.059452 cold and+.288917/+.052768/+.734123 warm.
The reconstructed separation advantage is not robust to this initialization
change. This is not a refutation or full reproduction of the paper: only
3seeds,15steps,one value profile,assumed parameters and4optimizer iterations.
Warm shift/noise details are our convention; social utility remains prescribed.
Historical pilot report now explicitly directs readers to current results.
See [initialization report](../examples/anchor_warm_start_study_v1/index.html).


## Verified benchmark visualization

A25second video shows allthree8M CleanUp seeds in the first predefined
evaluation world27001. Stored actions replayed with the exact RNG split
schedule. GPU replay matched all1000 per-agent reward vectors and terminal
flags for all3seeds. CPU replay failed seed31 equality; cause not established.
The original slow renderer was stopped, partial files preserved. A shallow
render-only copy with NumPy agent IDs/colours produced an identical first
frame and all250 frames. MP4 metadata and mobile browser video loading passed.
This is action replay in the official2D benchmark, not new policy evaluation,
statistical evidence or the required native3D robotics demonstration.
See [replay](../examples/socialjax_saved_replay_v2/index.html).


## Fixed100k training prefix

Both rep0 learned-matching checkpoints reached100k. Last1000 cooperation
is .692109375 original and .76190625 corrected; last100 is .32875 and
.8821875, respectively. Training remains visibly variable, not proven
convergence. Every100-round action count and checkpoint hash validated.
Frozen eight-world self/random evaluations are live, not complete.
The report passed mobile/desktop checks and its plot was visually inspected.
See [100k prefix](../examples/graph_ipd_milestone100000_v1/index.html).


## Complete frozen100k matching evaluation

All32 worlds completed; sessions25231 and93488 exited0. All64 actor
parameter hashes unchanged in every world and matched between self/random.
Original cooperation .55794921875 versus .257662109375, mean personal
returns46.359375 versus-193.8703125. Corrected cooperation .84409765625
versus .707037109375, returns275.278125 versus165.6296875. All32 players
improve mean return and mean payoff per interaction in each condition.
Original cooperation fell from50k, corrected rose: no convergence claim,
no general correction effect from one population. Random-trained100k
control is still pending. Raw material accounting, checkpoint hashes,
mobile/desktop layout and plot inspection passed.
See [frozen100k report](../examples/graph_ipd_eval100000_comparison_v1/index.html).


## Complete anchor optimizer budget sensitivity

Session15810 exited0 after2913.55s; all18 predeclared runs complete.
All six4-iteration runs exactly reproduced prior warm-start data.
At16 and64 iterations, social-private minimum separation is positive
in all3 seeds; at4 only1/3. At64 the differences are .117147,.077380,.194811.
All9 contrasts have lower uncertainty but higher raw and value-weighted
exposure under social utility. Larger inner budgets change the separation
finding but do not establish an overall safety benefit or Nash convergence.
One sequential sweep,3 previously seen seeds,15 steps,assumed parameters;
not author-figure reproduction or learned altruism. All raw paths, reconstructed
exposure/coverage/separation and contrasts passed verification; mobile QA
and plot inspection passed. Exploration source edit claim released.
See [budget sensitivity](../examples/anchor_optimizer_budget_v1/index.html).


## Complete frozen100k training-regime comparison

Sessions52443/88562 exited0; both random-trained fixed100k evaluations
finished8 worlds with unchanged policies. LL/LR/RR cooperation original
.557949/.257662/.023475, corrected .844098/.707037/.023475.
Mean private returns original46.359/-193.870/-381.220, corrected
275.278/165.630/-381.220. All32 identities improve mean private return
in LL-RR,LR-RR and LL-LR in each condition. LR-RR gains187.35 and546.85.
This supports a learning-regime effect in these populations beyond online
selection, not intrinsic altruism, cross-seed robustness or convergence.
Raw payoff accounting, provenance, checkpoint and policy hashes passed;
mobile/desktop report and plot verified.
See [100k regimes](../examples/graph_ipd_training_control100000_v1/index.html).


## Exhaustive100k player response diagnostic

Probe session74250 exited0. Learned-matching original player categories
5 alwaysC,17 alwaysD,10 conditional; corrected6C,5D,21 conditional.
Both random-trained populations have32 alwaysD. Saved epsilon=.05 for
all players, so greedy-D policies still sampleC with probability.025.
All32 legal five-bit histories were encoded/verified, parameters unchanged.
All80 single-bit D-to-C history replacements per player were then inspected.
All10/21 conditional players are monotone nondecreasing in partner-history
cooperation:192/415 upward and0 downward edges out of2560 per population.
Random-trained policies have only unchanged edges. This is exploratory
input-output monotonicity, not visitation-weighted evidence, independent
replicates, causal long-run reciprocity or intrinsic preference.
See [player diagnostic](../examples/graph_ipd_player_probe100000_v1/index.html).


## Same-checkpoint20k response diagnostic

Probe session87314 exited0. Learned original1C/18D/13conditional;
corrected4C/8D/20conditional. Of conditional players,9/13 and18/20
are only-positive. Original has1 only-negative and3 mixed; corrected2mixed.
Random-trained original3C/26D/3conditional,corrected1C/22D/9conditional;
responses have mixed signs. Contrast with100k monotonicity is within
training trajectories, not independent populations or monotone improvement.
Repeated-future intervention uses20k policies and cannot be explained
using100k action rules. All32 legal histories retained, no policy updates.
See [20k versus100k](../examples/graph_ipd_player_probe20000_v1/index.html).


## Prespecified200k training milestone

Both learned-matching rep0 checkpoints reached200000 rounds.
All2000 action-count blocks verified; last1000 cooperation original
.649859375 and corrected.7781875; last100 .65265625/.89125.
The full curves remain variable; one population/condition does not
establish convergence, a general correction benefit or intrinsic altruism.
Frozen self/random evaluation launched using unchanged existing evaluator,
eight worlds10000..10007 and1000 rounds each, no learning.
Handles16645/2541 recorded in workspace research/graph_ipd_eval200000_handles.json.
Training repetitions, random-training controls and repeated-future study
remain unfinished. Plot inspected; mobile390 light/dark and desktop1280
passed layout QA. See [200k milestone](../examples/graph_ipd_milestone200000_v1/index.html).


## Complete frozen200k learned versus random matching

Sessions16645/2541 exited0. Four conditions, each8 fixed worlds x1000
rounds, unchanged policies. Cooperation original .613150390625 versus
.346849609375; corrected .861896484375 versus .72616015625.
Mean private returns90.5203125 versus-122.5203125, and289.5171875
versus180.928125. All32 identities improve both mean private return and
mean per-interaction payoff in each condition. Checkpoint hashes, matched
policy hashes, world identities and raw material accounting verified.
Plot inspected, mobile390 light/dark and desktop1280 layout passed.
One trained population/condition, global histories, no convergence or
intrinsic altruism claim; random-trained200k controls still pending.
See [frozen200k comparison](../examples/graph_ipd_eval200000_comparison_v1/index.html).


## Exhaustive200k player response diagnostic

Session44177 exited0. Learned original9 alwaysC/18 alwaysD/5 conditional;
corrected3C/4D/25conditional. Random original0C/31D/1conditional;
corrected0C/32D/0conditional. All conditional players in these four
populations are monotone nondecreasing under D-to-C history replacements.
Up/down edges: learned original102/0, corrected448/0; random14/0 and0/0,
out of2560 each. No policy changes; saved epsilon.05 retained.
This is an exploratory finite input-output property, not visitation-weighted
evidence or causal reciprocity. Repeated-future study still uses20k policies.
Generic report generator validates source hash, population counts and epsilon.
Initial layout check preceded HTML creation and failed FILE_NOT_FOUND; after
generation,390 light/dark and1280 light passed. No result was changed.
See [200k player diagnostic](../examples/graph_ipd_player_probe200000_v1/index.html).


## Complete200k training-regime comparison

Random-trained evaluation sessions56928/45202 exited0;8 fixed worlds each.
LL/LR/RR cooperation original .613150/.346850/.023475, corrected
.861896/.726160/.023475. LR-RR mean private gain258.7/562.1484375;
all32 player means positive in all three contrasts, both conditions.
Provenance, checkpoint hashes, unchanged policies, eight worlds and raw
material accounting verified. Plot inspected;390 light/dark and1280 passed.
One population/regime, no convergence/intrinsic-preference claim.
The random-original diagnostic has one conditional player(id16), choosingC
on four highly cooperative histories; equal aggregate evaluation cooperation
does not establish identical policies or history visitation.
All four trainers now on repetition1. Repeated-future study still incomplete.
See [200k regimes](../examples/graph_ipd_training_control200000_v1/index.html).

## Paper metric alignment: mutual cooperation, not individual C frequency

The paper's Section4.2/Figure6 reports mutually cooperative encounters in
the final100 training rounds, aggregated over20 independent training runs.
Our existing charts label cooperative action fraction correctly, but that
quantity must not be compared directly to the paper's mutual-cooperation rate.
The new `scripts/graph_ipd_paper_metric_audit.py` reads completed repetition0
records without touching trainers. It verifies all64000 unique step/player
rows, all2000 block totals, symmetric DC/CD counts and material rewards.

| Training regime | Code | Mutual cooperation, last100 | Individual C actions, last100 |
|---|---|---:|---:|
| Learned matching | Original | 47.375% | 65.265625% |
| Learned matching | Corrected | 83.78125% | 89.125% |
| Random matching | Original | 0.03125% | 2.953125% |
| Random matching | Corrected | 0.03125% | 2.765625% |

These are training observations from one population per condition, not frozen
evaluation,20-seed estimates, convergence or intrinsic altruism. The final100
window is taken from the paper, not selected for a favorable outcome. The
private-reward conclusions still require multiple populations and causal
individual-cost tests. Source-file hashes are saved in
[metric audit](../examples/graph_ipd_paper_metric200k_v1/result.json).

Remaining replication gaps: graph study has one history length/noidentity
setting and three planned seeds versus six settings and20 seeds in the
partner-selection paper experiment; SocialJax runs are shorter and use fewer
parallel environments than the publication; anchor reconstruction still lacks
verified optimizer parameters and the full five-profile/50-trial study.
Existing3D facility work is an original exploratory environment, not a paper
reproduction. No successful benchmark run by itself closes the active goal.

## Completed20k cross-population frozen compatibility

Sessions44151/6402 exited0, all3 new cases each completed. Analysis verified
64 evaluation worlds including reused source0 baselines, both source1 baselines
and both mixtures. Every player and selector matched its declared source hash;
all policy weights unchanged, selection counts and private payoff accounts passed.
Two populations/condition, fixed20k checkpoint,8 worlds x1000 rounds per case.

Original source0/source1 cooperative-action fractions .386803/.609145;
mixtures low1/high0 .482457 and low0/high1 .548533. Against each player's own
source-population baseline, each mixture has16 positive and16 negative player
mean private-return changes; population mean changes -1.075781/+29.110156.
Corrected source0/source1 .704834/.695779; mixtures .628773/.767650.
Corrected low1/high0 has6 positive/26 negative player mean changes, mean-31.960938;
low0/high1 has28 positive/4 negative, mean+28.609375.
Cross-origin selection fractions .513297/.515793 original and .515270/.516156
corrected. For context, uniform choice among31 candidates would cross origin
with probability16/31=.516129; these fractions alone do not show a preference
for unfamiliar partners. Origins are not an explicit observed group label.

Interpretation: cooperation persists in these mixtures, but composition changes
who benefits and can reduce individual returns. This is not a universal failure
or success of transfer, and not costly helping: the intervention changes the
whole partner population, not a single help action. We did not test continued
learning, mid-episode partner replacement, local sensing or3D robots here.
Only two training populations at an early checkpoint;8 evaluation worlds are
not8 training replicates. Graph inspected;390 light/dark and1280 layout passed.
See [complete cross-population report](../examples/graph_ipd_cross_population20k_analysis_v1/index.html).

## Post-hoc decomposition of cross-population private returns

Exact paired-world accounting verified for1024 player/world comparisons:
DeltaR = DeltaN * mean(payoff rate) + mean(N) *
(-.1 Delta ownC + .5 Delta receivedC). Average only after individual
decomposition. This is descriptive symmetric accounting, not causal mediation.
Every player's sign of mean return change matches its mean payoff-rate change
in all four mixtures. Thus the findings are not only a change in contact counts.
Corrected low1/high0 mean components: contacts+11.759590,
own-cost+6.916972,received-benefit-50.637499,total-31.960938.
Corrected low0/high1: contacts-14.189669,own-cost-6.745773,
received-benefit+49.544817,total+28.609375.
A positive own-cost component means reduced cooperation expenditure, not more
help. More encounters can be costly if average payoff is negative. Own-source
baselines combine population subsets; their aggregate contact counts need not
equal a complete32-player population. No losses of agents were simulated here.
Same two populations, same20k snapshot; no new independent evidence or experiment.
Mobile390 light/dark and1280 layout passed.
See [return decomposition](../examples/graph_ipd_cross_return_decomposition_v1/index.html).

## Author history-length conditions: validated and launched

The source paper tests histories1/5/10 with/without identity. Existing long
runs cover history5/noidentity. Added isolated configuration wrapper without
editing any active trainer. It loads actual author configs and asserts only
the declared history/identity fields differ from history5. No reward changes.
Length1/10 smoke100 sessions73302/95606 exited0; length5 regression1000
session9647 exited0. Validator initially encountered a missing legacy trace
field (not an outcome mismatch). Final validation uses both the legacy pilot
raw CSV/arrays and existing long-harness trace baseline: exact equality of
all recorded64-actor trace hashes, initial hashes, counts, raw summaries and
outcome arrays. All checkpoint parameters finite and personal payoff accounts
verified. Validation session40372 exited0.

Then launched source-as-written history1 session8128 and history10 session39378,
each200000 rounds x3 repetitions, outputs `graph_ipd_history1_long_original_v1`
and `graph_ipd_history10_long_original_v1`. Live polls and effective configs
verified both running with dimensions2/20 and no explicit identity. Main
comparators are existing original-code history5 runs, not corrected-code runs.
The primary metric is final100-round mutual cooperation, from the paper; report
all seeds without outcome selection. Long curves and personal returns remain
secondary diagnostics. Three rather than20 repetitions, no identity-condition
or graph-topology replication yet. Longer supplied histories are not learned
recurrent memory and still require globally available candidate information.
These are additional conditions of the same task, not new robot tasks.
See [protocol](graph_ipd_history_replication_protocol.json) and
[validation record](../examples/graph_ipd_configuration_validation_v1/result.json).

## Native3D information audit before transferring paper mechanisms

Read current `src/uavsim/directed_history.py` and `directed_facility.py`.
`Memory.context` encodes previous own action kind and own discretized load trend
into12 contexts. It does not retain recipient identity, observed helper identity,
partner behavior history, or a learned prediction of any partner. `Memory.start`
stores only own load bin and action kind. The Q-table's twelve-fold expansion
changes sample demand as well as information. It is not recurrent-model training.

`keys_and_values` adds current own load, recipient need bin, distance bin and
self-recipient flag. All eligible recipient gauges are available directly from
world state; there is no occlusion/range model for that information. Recipient
index chooses the physical target but is not an identity-specific Q-table key.
Metrics contain actor-recipient transfer counts, but those counts are not fed
to the policy. Adding them to observations would be a new information treatment,
not harmless logging or proof of communication-free behavior.

Consequently, the existing native3D bounded-history experiments do not reproduce
the graph paper's accessible partner-action histories. This does not prove that
cooperation is impossible: own-resource dependence can still favor helping.
It does mean they cannot isolate an identity-specific reciprocal strategy or
credit a learned partner model that is absent from the implementation.

Next transfer experiment must specify what events are physically observable
(range/visibility, actor and recipient attribution, observation age), preserve
unknown observations as unknown rather than defection, and keep personal reward
unchanged. Compare current own-history control, observable partner history and
matched hidden-identity/history controls with memory/parameter-capacity caveats.
Current historical return improvements cannot substitute for that experiment.
No new robotic experiment launched or safety/AGI conclusion inferred in this audit.

### Executed counterfactual observation-boundary probe

`scripts/native_information_boundary_probe.py` now demonstrates the dependency
with two six-agent world states. For observer0, only station5's obstruction
changes (0 to5), at distance10.4403m. Own state and a proposed5m-range gauge
observation remain identical, as does the existing own-history context.
The current service action's Q lookup key changes from(1,0,2,0,2) to(1,2,2,0,2).
Only the input for servicing station5 changes. This is input dependence, not
evidence that an actual trained policy chooses a different action. Five meters
is an explicit candidate boundary, not an existing sensor or calibrated camera.
No training, physical occlusion, perception or messaging was added. A local
observation adapter remains necessary before a local-information claim.
Source hashes and the executed probe are in
`examples/native_information_boundary_probe_v1/result.json`.

### Isolated local observation interface, not yet used by learners

Added `src/uavsim/facility_observation.py` without changing existing world,
trainer or evaluator sources. It returns immutable own-state, static-map,
range-limited gauge and peer-detection fields. Missing gauges/peers are None.
Visible service attribution uses proximity to visible static stations, never
the actor's private recipient command. This reports observable service activity,
not verified material transfer. Static map/team roster, ideal visual identity,
omnidirectional range and readable gauges are explicit assumptions; occlusion,
camera perception and noisy identification remain absent.

The separate last-observation memory records timestamps, preserves them during
non-observation, and expires stale entries at query time. It is a fixed memory
mechanism, not learned memory or an opponent model. Tests cover hidden-state
invariance, visible zero versus unknown, recipient-command non-leakage, stale
memory, observer/time separation and invalid range. Six tests pass with
`PYTHONPATH=src python -m unittest discover -s tests -p test_facility_observation.py`.
An initial invocation without PYTHONPATH failed to import the package; the
configured test run passed. No training result changes and no local-only learned
policy claim follow: policy integration and information-matched trials remain.

### Offline sensing coverage on saved showcase trajectories

`scripts/native_replay_visibility_audit.py` applied the new range-only sensor
to all four branches in the three existing directed-service showcase trace
files, at radii1/3/5/10m. No policy or physical rollout was rerun. All numerator
bounds and monotonicity with range passed. At5m, service observer-frame coverage
was760/1310 (58.0%) for the random-recipient replay,437/830 (52.7%) and383/755
(50.7%) for the two saved history-action branches. The learned-recipient replay
had no service frames, hence null rather than zero service coverage.

These are observer-frame opportunity counts, not independent repetitions or
distinct service episodes. The original policies had their original information;
masking saved traces cannot establish local-policy performance. Showcase selection,
ideal sensing, no occlusion and omission of the final dwell frame after phase
transition limit interpretation. All source hashes and all radii are preserved in
`examples/native_replay_visibility_v1/result.json`. The rendered report passes
390px light/dark and1280px layout checks and visual inspection.

### 7 December continuation: local policy integration and frozen evaluation

The earlier "not yet used by learners" observation-interface status is now
superseded for a new experimental adapter, not for historical experiments.
Commits0464efd/a52b06c add `src/uavsim/local_facility.py`: independent tabular
learners consume immutable percepts and scalar personal rewards. Unknown remote
gauges remain unknown. Static station identities and map coordinates, own route
instrumentation, ideal range sensing and optional expiring last-seen gauges are
explicit inputs. No group reward, social coefficient, help bonus, partner reward
or scripted reciprocator enters training. Peer activity is not yet encoded.

Six learner tests and six sensor tests passed, including a200-step native
six-agent execution check. A100-step frozen evaluation test confirms source Q,
memory and RNG remain untouched, deliberately corrupted old training history
does not affect evaluation, and replay reward sums equal measured returns.
Evaluation copies Q values into fresh-memory agents and records the same native
trajectory that is measured. These are technical checks, not evidence of useful
helping, convergence or generalization. No long local training was launched.

The new table encodes recipient identity, unlike the old recipient-feature
table, so direct old/new comparisons would confound architecture and information.
Matched controls using this same architecture are still required. Last-seen
gauge storage is engineered memory, not learned recurrence or a partner model.
This remains ground logistics with native velocity dynamics, not simulated UAV
flight, sensor occlusion, hazard exposure or agent loss. Full status and limits:
`docs/local_facility_learning_status.md`.

### Complete-population evaluation prepared, not yet executed

Commits65798c8/e045686/5d38cea prepare fixed final-checkpoint evaluation,
raw-data analysis and a readable report for all six Graph-IPD conditions, three
training populations each:30cases/240worlds. All declared training batches must
finish before evaluation. Each learned-selector population is evaluated with
its learned selection and with evaluation-time random selection; random-trained
controls use random selection only. No checkpoint or population is selected by
cooperation or group return. The independent unit is the training population.

The report preserves all three population values and individual private-return
changes rather than hiding losses behind a population mean. It distinguishes
selection effects from single-action causal sacrifice, and notes the algebraic
dependence between aggregate payoff and cooperative actions. Compilation and
refusal to render incomplete data passed. Actual full-data rendering and visual
QA remain pending; no new outcomes are implied by prepared report code.

Latest verified-wait boundary: all ten long-running job handles were live.
Anchor reconstruction reached250/500cases; independent path-derived validation
had passed249cases. Repeated-future batches reached461/512 and459/512; independent
prefix/hash/private-payoff validation passed455+453=908completed branches.
The CleanUp300M run and all six Graph-IPD training batches were still running.
These counts are a dated operational snapshot, not statistical results or a
completion claim. The active goal remains incomplete.


## 2026-12-07: completed repeated-future intervention study

Both batch processes exited successfully: 512 branches per condition, 1,024
total. The complete report command validated all branch checkpoint/prefix/RNG
and private-payoff invariants and summarized 64 fixed states. Each state has
eight paired C-versus-D futures. Source populations are repetition0 at20k,
not the200k checkpoints; this is one training population per code condition.
Policies remain frozen while responding to changed histories. No social reward
or further partner learning was introduced.

Among policy-selected/preferred helping states (original8, corrected15),
counts with mean actor effect negative and others-total positive, and counts
with both means positive, respectively:

|Condition|Horizon|Discount|Costly helping|Mutual gain|
|---|---:|---:|---:|---:|
|Original|10|1|7|0|
|Corrected|10|1|0|7|
|Original|1000|1|1|0|
|Corrected|1000|1|5|1|
|Original|1000|0.99|6|0|
|Corrected|1000|0.99|3|6|

These are signs of eight-future sample means, not significance tests or
proof of expected sacrifice. Remaining states may harm others or have zero
effects; the two columns do not partition all states. The plotted uncertainty
is one Monte Carlo standard error, not a confidence interval. Horizon and
discount dependence preclude a single categorical altruism conclusion.

Artifact: examples/graph_ipd_repeated_future_analysis_v1/index.html, with all
raw summarized futures in result.json and four plots. Mobile390 light/dark
and desktop1280 overflow/image-load checks passed. Broader training continues;
the active goal remains incomplete.
