# Project review and fix plan: Selfless Traffic Routing

Date: 2026-12-17. Branch: `revision-2026-07-braess` at `9185f64` (same commit as `origin`).
Scope: the paper in `Selfless_routing/`, the training and evaluation code, and the scripts that
turn runs into paper numbers.

Status: plan only. No code, paper, artifact or git state has been changed.

How to read this:

- **Confirmed** means it was checked against the code, the artifacts or a read-only recomputation.
- **Suspected** means the code allows it but it has not been shown to have happened.
- Severity is about consequences. **Critical** = a main claim is contradicted by the evidence, or unique evidence is lost or has no second copy. **High** = a supporting claim is wrong,
  or a likely mistake would destroy or silently corrupt evidence. **Medium** = misleading or fragile, with a limited or unknown effect. **Low** = cleanup.

Assumptions: one author, one Linux machine, a local disk, and runs started by hand. This is a plan, so details such as file formats are left to the implementation. It does not try to cover
network file systems, several users or hostile input.

## 1. Summary

The Braess headline survives the checks made here. All 177 macros in `numbers.tex` and all 37 in
`numbers_two_route.tex` recompute from the artifacts with no drift (a macro can still carry the wrong meaning, see P2), MAPPO beats the replanner on 20/20 seeds, its worst seed
(358.5 s) beats the replanner's best (404.9 s), and all vehicles finish.

The sacrifice numbers also match their source trips on all 20 seeds, but see P13 for what they mean.

Six things do not survive:

1. The two-route section explains its results by "defection" that the trip records contradict (P1, P2).
2. In the NYC runs, 2.5% of MAPPO trips end after about 3 seconds on the road where they started and are counted as completed (P12). On the same vehicles MAPPO is about 3 s slower than the replanner, not 10.6 s faster.
   The paper's conclusion (no reliable gain on NYC) stands and gets stronger; the NYC MAPPO rows and "all arms complete 100%" do not.
3. The log behind the NYC training figure has been overwritten. It is not on disk, in git history or in unreferenced git objects (D1).
4. The bottleneck optimum and equilibrium references were measured on mismatched demand (B1). The controller results on that map are not affected.
5. The NYC table mixes one-sided and two-sided tests without saying so (P3).
6. "Individually costly restraint" is not established for live drivers, because the regret audit describes replayed routes (P8). The "harmed" shares are a correct description of the recorded trips, but nothing separates them from run-to-run noise yet (P13).

The common cause of the data risks is that runs write to fixed, shared file names, and the paper
folder has no version history in the current tree.

## 2. Architecture and where it can fail

```
train_rl.py / train_two_route.py
   -> configurations/rou/*.rou.xml          (shared, rewritten every episode and every eval)
   -> configurations/rl_episode_metrics.csv (shared, truncated at the start of every run)
   -> configurations/model/*.pt + .meta.json
eval_*.py, scratch_*/eval_*.py
   -> same route files, trips.trips.xml
   -> Selfless_routing/reproduce/artifacts/*.csv (fixed names, truncated on write)
braess_numbers.py, two_route_numbers.py -> numbers*.tex -> main.pdf
make_*_figure.py -> Images/*.pdf
```

Invariants the plan has to establish:

- I1. One run never reads a file that another run is writing.
- I2. An accepted artifact is never replaced by a partial, smaller or different-protocol run.
- I3. Every paper number traces to one artifact, one checkpoint hash and one protocol.
- I4. Every step can be undone from a verified copy.

## 3. Findings

### 3.1 Paper claims that the evidence does not support

| ID | Severity | State | Problem |
|---|---|---|---|
| P1 | Critical | Confirmed | "Replanning AVs do defect" is false in the recorded runs |
| P2 | Critical | Confirmed | "Most vehicles keep defecting" and the "defect %" column are both wrong |
| P3 | High | Confirmed | One-sided and two-sided p-values are mixed without saying so |
| P4 | High | Confirmed | NYC table says all arms complete 100%; one arm does not |
| P5 | High | Confirmed | "Every reported number regenerates from released artifacts" is not true today |
| P6 | Medium | Confirmed | NYC hyperparameters in the table differ from the checkpoint used |
| P7 | Medium | Confirmed | The equilibrium band depends on hand-picked burn-in cutoffs that are not disclosed |
| P8 | High | Confirmed, effect unknown | The deviation audit does not reproduce the individual trips it draws conclusions about |
| P9 | Low | Confirmed | Setup describes a MAPPO-off arm on NYC that is missing from table and artifact |
| P10 | Low | Confirmed | Paper says ten price-of-anarchy scenarios; the CSV has nine |
| P11 | High | Confirmed | The "6,000-episode" two-route rows use much earlier checkpoints |
| P12 | High | Confirmed, cause not proven | NYC MAPPO trips that never reach their destination are counted as completed |
| P13 | Medium | Suspected | The "harmed" shares have no noise reference |
| B1 | High | Confirmed, effect small where checked | The bottleneck references do not use the demand they claim to |

**P1. The replanner's harm to humans is not caused by defection.**
`discussion.tex` (third regime) says that at ten-AV penetration "the replanning AVs do defect and
reproduce the harm with no learning, costing the humans 18.9%". In
`scratch_two_route/tripinfo/dijkstra_dyn_mixed_70*.xml` all 440 vehicles over 20 seeds drove
the shorter, yielding route (route length 295 m; the priority route is 311 m). Zero of 200 AV trips defected.
Humans still went from 41.3 s to 49.2 s while AVs went from 43.8 s to 34.5 s, and the fleet mean did not move.
Likely cause (inference): `write_training_routes` gives humans the full yielding route and AVs only the start edge `E0`. On `E0`, lane 0 leads only to the priority
branch and lane 1 only to the yielding branch (`two_route_yield.net.xml:72-73`), so the two groups start in different lanes and AVs must change lane. All other
vehicle attributes are already identical. That is a harness effect, not routing.
Knock-on: the 39.9% MAPPO harm is measured against the all-controlled run (41.3 s), so it includes the same effect. Against the matching mixed run (49.2 s) it
is about 17%. The policies were trained with the same stub route, so how far the negative result generalizes is open.
*Fix:* define one insertion protocol (initial route, lane, speed, departure time) and use it for training, full-fleet, mixed, control and deviation runs. Add a "mixed, everyone
holds" control arm and compute harm against it. The deviation experiment now uses other departure settings (baseline 43.4 s against 42.5 s here), so it must be redone or reported
separately. Until then, remove the 18.9% and 39.9% claims.
*Verify:* per vehicle, check intended departure, actual lane, insertion delay and route. In the control arm, AV and human times match the all-hold run.

**P2. The defection numbers measure the wrong thing.**
The table column is `route_choice_nonzero_rate`, which counts decisions, not vehicles
(`controller/MAPPOController.py:708`). With a decision at every edge, one defecting vehicle adds
several later "stay on route" decisions and dilutes the rate to 7.8%. From the trip records of the last run (`marg6k`), 110
of 440 vehicles (25%) took the priority route at full control, and 62 of 200 AVs (31%) in the mixed arm.
So the column is too low and the text ("most vehicles keep defecting", "defect-heavy") is too strong.
*Fix:* add a per-vehicle route share to `eval_two_route.py` and report that. Rewrite the sentence.
*Also check:* `two_route_eval_marg6k.csv` and `two_route_eval_merge6k.csv` are byte-identical. The
checkpoints do differ, so this can be two policies making the same greedy choices, but the text should say so,
because it is not independent evidence. Trip records are overwritten by each run, so `merge6k` and `shared6k` need a rerun.

**P3. The NYC table mixes test conventions.** The p-values below use the published trip times, which P12 shows are wrong for the MAPPO rows. They are listed only to show the mixed convention.
Recomputed from `results/attribution_eval.csv`:

| Comparison | Mean difference | Wins | One-sided p | Two-sided p | Paper prints |
|---|---|---|---|---|---|
| Replanner vs static | -73.6 s | 15/20 | .004 | .008 | .004 (one-sided) |
| MAPPO vs static | -84.2 s | 15/20 | <.001 | .002 | <.001 (one-sided) |
| Untrained vs static | -12.5 s | 14/20 | .12 | .25 | .12 (one-sided) |
| MAPPO vs replanner | -10.6 s | 13/20 | **.041** | **.083** | .08 (two-sided) |

The printed .08 is two-sided while the rest of the table is one-sided; one-sided, the same comparison gives .041. That apparent advantage comes from the P12 trips: without them MAPPO is slower on average
and neither test is close to significant. What remains is the undisclosed convention.
*Fix:* choose one convention for all primary comparisons (recommended: two-sided everywhere), correct for
the number of comparisons, state it in captions, and report effect size with a confidence interval. The two-regime claim should
rest on effect size (none on NYC against about 19% on Braess), not on a threshold.

**P4.** `mappo_untrained` left 23 vehicles unfinished in 15 of its 100 runs, all ending at the step cap. Those vehicles
are dropped from the mean (`penetration_sweep.py:318-335`), so the 589.4 s is biased low. All other arms record every vehicle as finished, but see P12 for what "finished" means.
*Fix:* correct the caption, report completion per arm, and fix the rule for capped runs in advance: keep them, and charge each unfinished vehicle its time so far (a
lower bound). Recompute means, tests and intervals under that rule.

**P5.** Known breaks: D1, B1, R1, R2, R4, the hand-typed NYC table, and hard-coded values in prose (359 s, 405 s, 12.2%, 10.6 s).
No script in the repository writes `braess_duaiterate.csv`, which `braess_numbers.py:69` reads; its 40 iterations match the length of the run in
`scratch_braess/duaiterate/` (not `duaiterate_fine/`, which has 60 and other settings).
*Fix:* close those items, or narrow the claim to the results that do regenerate.

**P6.** `tab:hyper` gives NYC entropy as 0.15 to 0.10. The checkpoint behind the table
(`mappo_policy_nyc_r3.best.pt`) stores 0.15 to 0.05. The 0.10 value belongs to the older `phase2b` model.
*Fix:* store the full effective settings (reward mode, marginal-cost scale, training budget, two-route pricing) next to each new checkpoint, since the checkpoint config holds only the learner's settings. Generate the table from that record. For frozen checkpoints, fill it from the launch
scripts and mark anything that cannot be recovered as unknown. Add the two-route settings, which are not reported.

**P7.** `braess_numbers.py` drops the first 15 rounds for one start and 18 for the other. With 15 for both, the band
becomes 327 to 376 s instead of 327 to 363 s, which would include Resv-Dijkstra (369.1 s) and break "the only
adaptive controller to reach the band". Cutoffs of 16 or more for both give the published band, and round 15 of the static start still has
a median regret of 53.5 s, so dropping it is defensible. It needs a stated rule.
*Fix:* define burn-in by a regret threshold fixed in advance, disclose it, and soften the "only" claim to the numbers.

**P8. The regret audit does not track individual drivers.** Over all 4,800 vehicle trips, the replayed time differs from the live time by a median of 31 s and by more than 125 s for one trip in ten. The correlation per seed is 0.32 to 0.63. The median regret reported is 26.8 s, smaller than that typical error.
Example: vehicle 9 of seed 7001 took 224.5 s live, 308.5 s in the replay, and its "regret" is 17 s. As a rough sensitivity check that mixes the two simulations, using live instead of replayed times moves 25% of vehicles across the 5 s line, although the overall share barely
changes (80% against 81%). So the audit describes the frozen route assignment as a whole, not what a given live driver gave up by not switching.
Even a perfect replay could not show the latter: the audit freezes every other vehicle, while live controllers would react to the switch (`MAPPOController.py:1362-1423`).
The sacrifice audit compares outcomes under two controllers, not a driver's choices, so it does not fill this gap (see also P13).
The audit replays frozen routes in a separate simulation. Replayed means differ from the live runs by 9.5 s on average (range -4 to +38 s), which the paper does not mention.
The replay settings are deliberate: the script documents that reusing the live seed makes seed 7000 jump to 538 s against 337.6 s live. So do **not** "match the live options"
on the policy side only; that would also break comparability with the equilibrium reference. Two further weaknesses: the 13.6 s threshold is hard-coded in `braess_mappo_regret.py:62` but
recomputed from the burn-in choice in `braess_numbers.py` (P7), and regret is a minimum over nine noisy runs, which pushes it up even at a true equilibrium.
*Fix:* describe the regret as a property of the frozen route assignment, whatever the fidelity, in the abstract, introduction, results and conclusion. Report the per-vehicle replay error next to it. A claim about live drivers needs a different experiment: change one vehicle's route in a live run with all
other controllers active, and repeat it over simulator seeds. Keep the current replay settings for both the reference and the policy. Derive the threshold from the settled reference, repeated under several simulator seeds. Cached deviations are invalid once any input changes.

**P9.** Run and report the missing NYC arm, or delete its description.

**P10.** Two consumers use different scenario sets. `poa_measurements.csv` has nine; `analyze_revision.py:146` reads ten folders. The tenth, seed 4020, has a 12-iteration budget in both
assignments, while the other nine have 15 (gap about 1.01, all 596 vehicles finish). `measure_poa.py:136` also ignores the exit code of `duaIterate` and takes the highest iteration folder present, so a failed or shorter
rerun can reuse old output.
The assignment also leaves out trips whose start and destination road are the same (`measure_poa.py:85`), 43 of 5,964 vehicles, while the controller runs include them.
*Fix:* use one rule for same-road trips in references and controllers, or disclose the difference. Check the exit code, start from an empty folder, apply one iteration rule and one scenario list to every consumer, and check that both assignments finish the same vehicles. Rerun 4020 with 15 iterations or exclude it everywhere and say nine.

**P11.** The table caption says "matched 6,000-episode budget". The evaluated files are the best-scoring checkpoints, from episodes 299 (same-edge), 699
(merge) and 5449 (shared), according to their `.meta.json` files. The training budget was matched; the trained policies were not. Selection also used
only three evaluation seeds. For `marg6k` all three gave the same 46.59 s, because the demand is fixed and the seed is never passed to SUMO, so selection rested on one
scenario. *Fix:* state the selected episode per row and also report the final checkpoints. Use more than one training seed before
claiming that learning "stays stuck".

**P12. NYC trips that never reach their destination count as completed.** Found by Codex in round 2 and recomputed here from the 100 trip files per arm (20 scenarios, 5 repeats, 45,000 trips).

| Arm | Trips ending on the wrong road | Published mean | Without those trips |
|---|---|---|---|
| Static Dijkstra | 0 | 601.9 s | 601.9 s |
| Replanner | 0 | 528.4 s | 528.4 s |
| MAPPO | 1,143 (2.5%) | 517.7 s | 531.0 s |
| MAPPO, first candidate only | 1,150 (2.6%) | 541.3 s | 555.2 s |
| MAPPO, untrained | 1,150 (2.6%) | 589.4 s | 605.2 s |

All of these trips end on their starting road after 2.6 s on average, and none of the MAPPO ones was ever rerouted. Vehicles are inserted with a one-road route, SUMO reports an arrival at the end of it, and the code accepts any arrival as success
(`core/STR_SUMO.py:221-232`, `penetration_sweep.py:314-347`, `rl_training_pipeline.py:1708-1717`). The failure happens before learning matters: 1,127 trips fail in all three MAPPO arms.
On vehicles that reach their destination in every compared arm, MAPPO is 3.3 s slower than the replanner (12 of 20 scenarios faster, two-sided p = .47) and 69 s faster than static (p = .027).
These are **not** replacement values. The missing vehicles also caused no congestion, so MAPPO's true figure is probably worse. Only a rerun gives a number to print.
Why no route was set is not proven. Three starting roads cause 1,107 of the 1,143 cases and fail in 1,107 of 1,110 trips. Shorter roads never fail, so road length alone does not explain it.
Affected: every MAPPO row of the NYC table, its completion claim, and probably the held-out panel of the training figure and the choice of the NYC checkpoint, which use the same arrival rule. Training would also have rewarded such trips; no surviving log shows how often.
Not affected: Braess, bottleneck and two-route. No trip there ends on its starting road, and the few that end elsewhere are equally many in every arm, which is consistent with background traffic (the scan could
not separate controlled vehicles). Differences between the MAPPO arms barely change either (about 24 s between trained and first-candidate, before and after), because the same trips fail in each. The published penetration sweep is not in the paper, but it uses the same harness.
*Fix:* find the cause on the three roads first and fix it. Save each run's controlled vehicles and destinations. Count an arrival only on the destination road, in training, checkpoint selection and evaluation. Then rerun every NYC arm.
Trips whose destination **is** the starting road (305 in every arm) are valid arrivals.
*Verify:* a test vehicle bound for another road whose one-road route is never replaced must be reported as "ended elsewhere", not as arrived. After the routing fix, the three roads should show zero such trips; if any remain they are
reported, not hidden.

**P13. The "harmed" shares have no noise reference.** Found here after Codex round 4, so no Codex round has reviewed it. The paper counts a vehicle as harmed if it arrives later under the policy than under the replanner: 46.6%, and 29.7% by more than 30 s. The counts match the recorded trips. But single trips change between runs
anyway, and the paper gives no comparison of one controller with itself, so it is not known how much of this is noise. (The replanner's two recorded runs are identical, because the simulator seed was the same.)
A rough check suggests that noise is **not** the whole story. Between the production policy and other training seeds of the same recipe, per-vehicle differences have a standard deviation of about 70 s. With that spread and the same 80 s mean gain, only about 10% of vehicles would arrive later and 6% by more than 30 s.
The observed spread is 184 s. That fits real redistribution between drivers, or simply more variable traffic under the replanner; this check cannot tell which.
*Fix:* repeat each controller over several simulator seeds per demand seed, compare per-vehicle averages, and report harm beyond the spread between repeats of the same controller. Until then, call the shares descriptive.

**B1.** `eval_bottleneck_so_grid.py:128` generates demand for all three seeds before running any of them. Each generation overwrites the same route file, so every run uses seed 7002's traffic. Comparing
departure time and origin per vehicle with the correct controller runs, the grid's "7000" and "7001" runs match seed 7002's demand for 204 and 216 of 348 vehicles and their own seed's for only 12 and 20. The grid's "7002"
run matches its own demand on all 348. The paper says demand and metric "match the controller arms exactly"; they do not.
Measured effect on the two cells that also exist in the correct harness: all-on-A is 312.1 s in the grid against 317.4 s, and the 40/30/30 split is 194.3 s against 196.7 s. The effect on the best split and on the equilibrium
estimate is unknown. Affected: `\BneckTSO`, `\BneckTDUE`, `\BneckTSTATIC`, the band, both gaps, and "inside the near-equilibrium band". Not affected: the controller arms and the 20/20 result. No other caller of that generator has this pattern. The Braess references do not use it: they
route one fixed set of 240 vehicles with no seed, which the paper discloses.
A second error in the equilibrium step: `bottleneck_ue_from_grid.py:32-45` recognises controlled vehicles by start road and route length, and some background vehicles match. With nobody assigned to path A, the grid artifact still reports a path-A time of 241.56 s. In the mixed
splits checked, this adds 9 such trips to about 460 to 640 on path A, so the effect there is small.
*Fix:* mark both grids as not citable, generate each seed's demand immediately before its runs from its own route file, check vehicle IDs, origins and destinations against what SUMO loaded, and rerun both grids.
Save each seed's controlled vehicles and assigned paths, and compute path times from those only (all road users stay in the fleet mean).
*Verify:* the all-on-C split has zero controlled vehicles on A and B, and assigned counts match exactly in every split.

### 3.2 Data loss and rollback

| ID | Severity | State | Problem |
|---|---|---|---|
| D1 | Critical | Confirmed | The 300-episode NYC training log is gone |
| D2 | Critical | Confirmed | Paper and artifacts have no current version history, and are now exposed to cleanup commands |
| D3 | High | Confirmed | A quick test run overwrites the 20-seed artifact |
| D4 | Medium | Confirmed | Training overwrites the production checkpoint in place |
| D5 | High | Confirmed | Files are truncated before the new content is ready |

**D1.** Every training run truncates `configurations/rl_episode_metrics.csv` and
`rl_frozen_eval_metrics.csv` (`core/rl_training_pipeline.py:2338`, `:2725`). The July 14 two-route runs replaced the NYC log. The current file
has 6,000 two-route episodes. The search covered the disk, the trash folder, all committed versions, stashes and unreferenced git objects. What survives: the
episode-259 summary in `mappo_policy_nyc_r3.best.pt.meta.json` (326.8 s against 367.5 s, five seeds) and the figure itself.
**Do not run `make_nyc_training_figure.py`:** it would read the two-route data and overwrite `Images/nyc_training.pdf`, the only
surviving record. The script also now draws two panels while the caption describes three.
*Fix:* copy the figure somewhere safe first. It is a vector PDF, so its plotted points can probably be extracted; label any such data as recovered from the figure. Then
retrain NYC with a recorded seed, or drop the figure and the "first thirty episodes" claim. A retrain gives a new run, not the old one.

**D2.** `Selfless_routing/` is untracked (0 tracked files). An older copy exists in commit `d143a65`, so it is not a
complete loss, but no copy of the current text, `numbers*.tex` or artifacts was found elsewhere. While the folder is visible to git (the current `.gitignore`
leaves it visible), `git clean -fd` would delete about 4,100 untracked files and `git add -A` would stage about 122 MB, including the anonymous paper, on a
branch that is pushed to GitHub.
*Fix:* see Phase 0. Keep the paper in a private repository until review ends.

**D3.** Artifact names do not include the number of seeds (`eval_braess_inference.py:219`, `eval_braess_baselines.py:166`,
`eval_braess_ablations.py:172`). `run_baselines.sh 1.5 2` replaces 20 seeds with 2. Downstream, `braess_numbers.py` pairs rows with
`zip`, which silently shortens to the smaller file, and the text hard-codes "20".
*Fix:* write to a run folder, publish only runs that match the full manifest (Phase 1), and pair by seed, never by row order.

**D4.** `reproduce/run_train.sh` writes to `mappo_policy_braess.best.pt`, the file `run_eval.sh` evaluates. The checkpoint and its
`.meta.json` are separate writes (`rl_training_pipeline.py:2405`, `:2412`), so a crash between them pairs a new model with old metadata. `train_rl.py`
defaults to the NYC production name. The current checkpoints are committed, pushed and have identical named copies, so this is recoverable today. The
live risk is R1: the paper silently keeps old numbers after a retrain.
*Fix:* unique output folder per run, model hash stored in the metadata, and publication only through a release (Phase 1).

**D5.** `torch.save` and the CSV and `.tex` writers open the final path directly. Only `braess_mappo_regret.py` uses a temporary file and
`os.replace`. *Fix:* one shared atomic-write helper (temporary file in the same folder, flush, fsync, `os.replace`).

### 3.3 Race conditions

| ID | Severity | State | Problem |
|---|---|---|---|
| C1 | High | Confirmed by code and by earlier incidents noted in the README | Training and evaluation share route files |
| C2 | High | Confirmed | Sweep scripts can be started twice on the same CSV and run files |
| C3 | Medium | Confirmed | Audit scripts use fixed temporary names in the repo root |

**C1.** Vehicle generation rewrites `configurations/rou/<map>.rou.xml` (`core/target_vehicles_generation_protocols.py:505`, `:668`) and
`randomTrips.py` writes `trips.trips.xml` in the working directory. `<map>.fast.sumocfg` is also rewritten at start-up. The only guard is a sentence in the README.
*Fix:* a run directory per process holding its own routes, config and trip files. Add a lock file as a second guard.

**C2.** `attribution_eval.py`, `penetration_rep.py` and `penetration_sweep.py` read finished rows, then append without a lock. Two
copies duplicate work, interleave rows and overwrite each other's trip files. `generate_scenarios` also rewrites the scenario JSON on every launch.
There is a trace of real corruption: in the July 12 NYC sweep (`results/attr_run.log:392`, `:446`) two runs failed on malformed XML. Two writers on one trip file would explain it, but the cause is not proven.
*Fix:* exclusive lock on the output, and scenario files that are written once and then only read.

**C3.** `braess_br_due.py` writes `_br_<name>.rou.xml` in the repo root, with the same names for both starts. Running both starts at once would corrupt both.
*Fix:* per-run temporary directory.

### 3.4 Failure modes that stay silent

| ID | Severity | State | Problem |
|---|---|---|---|
| R1 | High | Confirmed | The documented pipeline does not update the files the paper reads |
| R2 | High | Confirmed | Resumed sweeps can mix checkpoints |
| R3 | High | Confirmed by code | A crash inside a simulation can be recorded as a normal result |
| R4 | Medium | Mismatch confirmed, impact suspected | Braess and bottleneck runs are not pinned to CPU, though the paper says they are |
| R5 | Medium | Confirmed by code, impact unknown | Failed sensor reads become plausible values, in every arm |
| R6 | Medium | Confirmed | A fresh install cannot build the numbers |
| R7 | Medium | Suspected | Checkpoint selection runs without a SUMO seed |
| R8 | Medium | Confirmed | Failed sweep tasks do not fail the sweep |
| R10 | Medium | Suspected for one vehicle (code path exists), effect on training unknown | A teleporting vehicle is scored as lost before its trip is over |
| R9 | High | Confirmed by code, not seen in logs | A crash during training can still update and save the policy |

**R1.** `run_eval.sh` writes `braess_eval_mappo_policy_braess.best.csv`; `braess_numbers.py:22` reads
`braess_eval_mappo_policy_braess_marginal_noskip.best.csv`. The checkpoints are identical today (same SHA-256), but after a retrain the paper would keep the old numbers with
no warning. The `sacrifice` audit has a similar trap: its default folder holds 80 trip files from a different run (seed 7001 averages 341.4 s there against 358.5 s in production), it pairs whatever vehicle IDs overlap, and
its default output name is not the one the paper reads. The published sacrifice file was checked and does come from the production trips. `run_figures.sh` never runs `two_route_numbers.py`.
*Fix:* every consumer, including the sacrifice and regret audits, reads its inputs from the current release (Phase 1). No default folders. Unequal vehicle sets are an error.

**R2.** Finished rows are keyed by seed, arm and SUMO seed, not by model (`attribution_eval.py:153-159`). Changing `--model`, or the default, skips old rows and reports the old model's results as new.
A truncated last row also counts as finished or crashes the reader. The
analysis has the same gap: `analyze_revision.py:25-48` keeps the last row per seed, arm and repeat whatever its model, and averages whichever repeats exist. `eval_braess_ablations.py:141` drops an arm if its checkpoint is missing.
*Fix:* one experiment has one manifest. Readers reject mixed models, duplicates, unexpected rows and missing cells.

**R3.** `StrSumo.run` catches `ValueError`, prints only when `verbose` is on, and returns the partial statistics (`core/STR_SUMO.py:261`). Evaluators pass `verbose=False`. Timeout rate and step-limit
flag stay 0, so the "gridlock" count misses it. *Fix:* re-raise in evaluation. Reject a run only for a simulator error or for missing or duplicate vehicles. A run that reaches the step cap is a valid result and is kept (P4).

**R4.** `reproduce/env.sh` sets the hash seed but not `CUDA_VISIBLE_DEVICES`. The controller picks CUDA when available (`MAPPOController.py:42`), and it is available on this machine. Only `run_deterministic.sh` (NYC) forces CPU. MAPPO's mean is identical in three separate artifact files, so
results look stable on this machine. Whether CPU gives the same values is untested.
*Fix:* pin the device in code and record it in each artifact. Then rerun the 20 Braess seeds on CPU and compare.

**R5.** Occupancy and halting counts fall back to 0.0 on any exception (`MAPPOController.py:312`, `:326`, `rl_training_pipeline.py:1484`, `:1498`), so an unreadable road looks like a free road.
The baselines have it too: `DijkstraController.py:31` returns the road length in metres where a travel time in seconds is expected, and the toll router skips or zeroes failed reads (`SplitAndTollControllers.py:222`, `:234`). A degraded baseline would flatter the
learned policy. *Fix:* for every arm, catch only the expected SUMO
exception, count it, and fail the run above a small threshold.

**R6.** `requirements.txt` omits `scipy` (needed by `braess_numbers.py`) and `matplotlib` (needed by every figure). Evaluators skip the significance test silently when `scipy` is missing. *Fix:* add both, pinned to the installed versions.

**R7.** `_run_frozen_inference_eval` starts SUMO without `--seed`, while `eval_braess_inference.py` documents that state carries over between runs in one process. Ranking of checkpoints may depend on order. Only the best and latest candidates are kept, so
discarded ones cannot be re-scored. *Fix:* pass the evaluation seed, keep every candidate with its episode and scores, then retrain, or limit the claims to the surviving weights.
The ranking order is also undisclosed. The code puts p90 before mean on purpose (`rl_training_pipeline.py:2366-2388`), while `AGENTS.md` still lists mean first and the NYC figure script labels the lowest-mean episode as best. It matters: in the zero-weight ablation, episode 4 was chosen (p90 415.1, mean 338.3 s) over
episode 34 (416.7, 335.6 s). *Fix:* state the order in the paper, take figure labels from the checkpoint's metadata, and keep the order that was really used for frozen weights.

**R8.** Sweep workers print `FAILED` and continue, then print `complete` and exit 0. This happened on July 12 (two cells). The July 14 rerun behind the current table has all 500 rows. *Fix:* non-zero exit and a missing-cell report.

**R10.** Training treats a vehicle that leaves the live list during a teleport as finished: it writes a final transition and clears the vehicle's route record (`rl_training_pipeline.py:4263-4380`). If the vehicle returns, it can be processed again. The Braess log shows one terminal teleport and one arrival after a teleport in episode 0, but these
are two different vehicles, so the same-vehicle failure is inferred from the code. Evaluation and checkpoint selection are not affected, because they score SUMO arrivals. *Fix:* a teleport is not an end state. Keep the route record open until the vehicle arrives or the run ends. The test must inspect the training buffer and find exactly
one final reward and one final transition per vehicle.

**R9.** The end-of-episode block is inside `finally` (`rl_training_pipeline.py:4404-5094`). If an episode crashes, the code still updates the policy, writes a normal metrics row, runs the frozen evaluation and may save a new best
checkpoint before the error appears. `r5_chain.sh` then continues to evaluation. The R5 and R6 ablation and reliability logs, the bottleneck log and the Braess logs show no crash and full episode counts; no training logs were found for the two-route and NYC runs.
*Fix:* keep only cleanup in `finally`. Update, record and evaluate only after a normal end. Chains stop at the first failure.

## 4. Fix plan

Each phase has a gate. Do not start a phase until the previous gate passes.

### Phase 0. Protect what exists (no code changes, do first)

1. Stop all training and evaluation. Until Phase 1 is done, run nothing that writes under `artifacts/`, `results/`, `Images/`, `configurations/` or to `numbers*.tex`. That includes every `reproduce/run_*.sh`; `run_audits.sh` with no
   arguments rewrites the regret artifacts.
2. Copy `Selfless_routing/`, `configurations/`, `scratch_braess/`, `scratch_two_route/` and the untracked notes to a dated folder on a **different disk or machine**.
3. Write a SHA-256 manifest of the source, verify the copy against it, and do one test restore into an empty folder.
4. Make the copy read-only.
5. Decide where the paper is versioned (question Q1). Until then avoid `git add -A`, `git stash -u` and `git clean` in this repository. Once this review is finished, ignore the paper folder here again.

*Gate:* the test restore matches the manifest and the paper builds from it.
*Undo:* nothing to undo; the originals are untouched.

### Phase 1. Make writes safe (D3, D4, D5, C1, C2, C3, R1, R2)

1. **Run folders.** Each process gets its own folder for routes, configuration, trips, checkpoints and results. Nothing shared is written, and every file is
   written to a temporary name and then renamed (D5). A run folder is never reused. Run folders that a release cites are kept. Within a process, demand is generated per seed and checked against what SUMO loaded (B1).
2. **Releases.** Releases, the run folders they cite, and the pointer live in one data folder outside the git repository, so git cleanup cannot reach them. A release never changes after it is published. It holds every artifact the paper reads, the **generated outputs**
   (`numbers*.tex`, figures), a snapshot of the matching paper source, and one manifest: the full list of arms, demand seeds, repeats and training seeds, the model hashes, the protocol, the code commit, and for each audit the hash of the run it was computed from.
   **Roster rule:** every run saves one line per vehicle: ID, controlled or background, origin, destination, assigned path and final state. Every producer, reference and audit checks its vehicles against that roster, and a mismatch is an error. Each run is checked against its **own** roster: the Braess
   references use their own 240 vehicles, which the paper discloses, while NYC references and controllers share one demand source. A carried artifact needs its original per-case evidence (routes and trips); without it, it is rerun.
3. **Candidate, then publish.** A new release starts as a candidate with its own ID. Deployment runs go in first and are then locked. Audits and generators are given that candidate ID explicitly and read only from it, so they never need an unfinished release to be public.
   When everything is in, the candidate is **sealed** under the same lock that every writer must take; after that no audit, generator or edit can change it. Building, checking and copying all use this sealed snapshot.
   One command, under that exclusive lock, checks the complete candidate against its manifest, copies it and its cited runs to a second disk or machine, verifies the hashes, and only then switches the pointer with one atomic replace. It refuses if the pointer is
   not the release the candidate started from.
4. **Carrying forward.** An artifact may be copied from an earlier release if its inputs and protocol have not changed and its original per-case evidence is still on disk. The manifest marks it as carried, with its hash and origin. Artifacts with wrong data cannot be carried (the bottleneck grids of B1, the NYC MAPPO runs of P12, price-of-anarchy seed 4020). Artifacts whose data is sound but whose interpretation,
   threshold or missing script is at fault (P5, P7, P8) can be carried once that fault is fixed.
5. **Release 0.** Today's artifacts and outputs are stored first as a release marked "legacy", pinned by hash and exempt from the completeness checks. Its manifest lists every finding of section 3 against the artifact it affects. Its outputs are stored as files and
   never regenerated, because the NYC figure no longer can be. Only release 0 may use this exemption.
6. **Reading.** Outside a candidate, every script resolves the pointer once at start and reads only that release. The paper build fails if its inputs do not match the hashes of the current release.

*Gate:* interrupt publishing at each step and confirm readers see either the old release or the new one, never a mix. Start two publishers and confirm one is refused. Start a slow audit, publish meanwhile, and confirm its late write is refused. Run two evaluations at once and compare each with a run in a fresh process on verified demand
(not with today's serial output, which can itself be wrong, see B1).
*Undo:* point back to the previous release and restore the whole bundle, paper source and outputs together, into an empty folder. Nothing is regenerated. Edits made since then are saved first. Published releases are not deleted. Build the first candidate from release 0 as a test.
Test the undo once from a new release back to release 0 and compare the paper inputs with the Phase 0 manifest, including a case where prose was changed and a figure removed.

### Phase 2. Make failures loud (P12, R3, R4, R5, R6, R8, R9, R10)

Every controlled vehicle ends in exactly one of three states: arrived at its destination, ended elsewhere (including vehicles SUMO removes on the way), or **capped**: scheduled but not arrived or removed when the run stops, including vehicles never inserted and teleports still open. The intended demand, not the live vehicle list, is the reference. A simulator error fails the whole run, not one vehicle. The state is assigned once, when the run ends; a teleport in between is recorded but is not an end state.
Only the first counts as completed. "Ended elsewhere" and "step cap" are valid results, are
reported per arm, and are never silently dropped. A capped vehicle is charged the time from its scheduled departure to the cap, which is a lower bound. A vehicle that ended elsewhere, or disappeared, is **never** charged its short elapsed time, because that is the P12 error. The main travel-time comparison uses
vehicles that arrive in every compared arm, always printed next to each arm's completion rate, and a second version charges every non-completed trip a penalty fixed in advance.

*Gate:* these must **fail**: a simulator error, missing or duplicate vehicles, a missing arm, seed or repeat, mixed models, a partial row, an unreadable sensor above the limit in any arm, and an unexpected device. This must **pass and be kept**: a run with
vehicles that end elsewhere or reach the step cap, as long as every vehicle is accounted for. Reported completion must drop accordingly. A crash injected in the middle of a training episode that is due for evaluation must leave weights, best checkpoint and metrics unchanged. The generators, writing to a temporary folder, must reproduce every macro value in `numbers.tex` and `numbers_two_route.tex` from release 0.
Tests also cover a teleport followed by arrival, a teleport still open at the cap, a vehicle that never gets inserted before the cap, and a vehicle that really disappears.
*Undo:* revert the commit; releases are unaffected.

### Phase 3. Rerun the affected experiments

The order matters, because each step fixes the inputs of the next.

1. **Protocols.** Write down the two-route insertion protocol (P1), the regret noise check (P8), the number of repeats for per-vehicle harm (P13), the checkpoint ranking order (R7), burn-in rule (P7), rule for unfinished and misplaced vehicles (P4, P12), test convention (P3) and device (R4) before running anything.
2. **Selection.** Fix arrival counting (P12) and checkpoint selection (R7), then retrain two-route (P1, P11). For NYC see question Q5: either retrain, or keep the current weights and say how they were selected. Then freeze the model hashes.
   The Braess and bottleneck checkpoints, including the ablation and reliability seeds, are **not** retrained. They are frozen now as they are. They were chosen on seeds 6000 to 6008 and tested on 7000 to 7019, so the held-out results stand even if the selection step
   cannot be repeated exactly.
3. **References, then deployment, then audits**, as listed here. Deployment runs record the routes actually driven, so the regret audit does not have to simulate them again.

| Paper input | Producer | Action | Reason |
|---|---|---|---|
| Braess head-to-head (marginal and difference reward), baselines at five demand levels, ablations, five training seeds | `eval_braess_inference.py`, `eval_braess_baselines.py`, `eval_braess_ablations.py` | Rerun | R4, record routes |
| Braess optimum grid | `so_grid_fine.py` | Rerun and keep routes and trips | The script deletes its trip files (`diag_braess_due_so.py:73-77`) |
| Braess duaIterate results and their regret | `due_regret.py`, `due_iter_regret.py`; none for `braess_duaiterate.csv` | Carry the iterations (routes and trips are on disk), write the missing script and check it reproduces the file. Rerun the regret where no per-case files exist | P5 |
| Braess best-response runs, both starts | `braess_br_due.py` | Rerun, saving every round's routes and trips; add the noise check | P7, P8. Only one assignment per start was kept, and the one for the static start is round 15, which the band excludes |
| Braess sacrifice and policy regret | `braess_sacrifice.py`, `braess_mappo_regret.py` | Rerun from the new deployment runs, with repeats of each controller | R1, P8, P13 |
| Bottleneck optimum and equilibrium grids | `eval_bottleneck_so_grid.py`, `bottleneck_ue_from_grid.py` | Rerun | B1 |
| Bottleneck controllers | `eval_bottleneck_baselines.py` | Rerun | R4 |
| Two-route references and deviation | `two_route_references.py`, `two_route_deviation.py` | Rerun | P1 |
| Two-route controllers, all reward forms, new control arm | `eval_two_route.py` | Rerun with the new checkpoints | P1, P2, P11 |
| NYC demand | `results/scenarios/` **and** `results/routes/base_s*.rou.xml` (all 20 exist), hashed together | Carry. If a file is missing, stop; never regenerate | `penetration_sweep.py:146` recreates demand when either is missing |
| NYC price of anarchy | `measure_poa.py` | Rerun seed 4020 or exclude it | P10 |
| NYC attribution table, all arms | `attribution_eval.py` | Rerun, generate the table | P12, P4, P9 |
| NYC training figure | `make_nyc_training_figure.py` | New figure if retrained, otherwise remove its held-out panel or mark it as uncorrected | D1, P12 |
| Braess figure, NYC map, hyperparameter table | `make_braess_figure.py`, `make_nyc_map_figure.py`, checkpoint configs | Regenerate figure and table, carry the map | P6 |

Order: references (optimum, equilibrium, price of anarchy), then deployment (all controller rows), then audits (sacrifice, regret), then figures and tables.
A carried row needs the same network, demand, simulator version and protocol, plus its original per-case files. One case per carried row is also rerun, only to confirm that the simulator still behaves the same.
Frozen checkpoints are carried as weights, with their selection rule disclosed. The NYC checkpoint was selected under the P12 arrival rule.

*Gate:* every row above is in the candidate. Nothing is published yet. Every result is kept and reported whether or not it supports the current text. Differences from the Phase 0 values are listed with their cause where known. An unexplained difference blocks the affected claim, not the rest.
*Undo:* discard the candidate. The published release has not changed.

### Phase 4. Correct the paper, then publish once (P1 to P13, B1)

Edit the paper against the candidate, add the final source and outputs to it, build it from the candidate alone, and only then publish. This is the only publication after release 0.

*Gate:* every number comes from a macro or a generated table of one release, captions state the test used, the paper builds within the page limit, and the reproducibility checklist matches what was done.
*Undo:* before publishing, private repository history. After publishing, as in Phase 1.

## 5. If only a little time is available

This path only withdraws claims. It runs no experiments, because a safe rerun needs Phases 0 to 2 first. Keep every withdrawn claim consistent across tables, figures, abstract, introduction, results, conclusion and supplement.

1. Do Phase 0, steps 1 to 4. Do not edit the paper before the copy is verified: the paper has no history, so that copy is the only undo. To undo an edit, restore the file from it.
2. Two-route (P1, P2, P11): remove the 18.9% and 39.9% harm figures and the "defect %" and "human harm" columns. Also withdraw "the replanning AVs do defect" and its harm claim (`discussion.tex:161-162`), the explanation of the harm and "stays stuck" (`:165-174`), and the matching sentence in `conclusion.tex:9-12`. Limit "cannot sustain" in the abstract
   to the runs reported. Give the lone-defector numbers (`:157-160`) their own 43.4 s baseline, or remove them. What can stay: fleet times and wins against the replanner at full control, with the selected episodes stated.
3. NYC: remove all MAPPO rows, the 14% gain and its significance, the attribution to candidates and training, the training figure with the early-saturation claim, and the MAPPO half of the "two regimes" contrast (`main.tex`, `intro_background.tex:53-55`, `discussion.tex:14-55`, `:71`, `:88`, `:134`, `conclusion.tex:3-6`). What can
   stay: replanner against static with a stated two-sided test (P3), and the measured gap with the corrected scenario count (P10).
4. Bottleneck: remove the optimum, static and equilibrium values, both gaps, the band, "match exactly" and "close to the optimum" (`architecture.tex:227-231`, `discussion.tex:125-133`). What can stay: the controller comparison, including 20/20 against the replanner (B1).
5. Braess: keep the headline. Remove "individually costly restraint" from the abstract, introduction, results and conclusion, and present the regret numbers as a property of the replayed route assignment (P8). Keep the harmed shares, described as recorded outcomes without a noise reference (P13). Whether "sacrifice" stays in the title and section heading is question Q6.
6. Narrow the reproducibility claim, including the checklist (P5). Remove "force CPU inference" for Braess and bottleneck, and do not claim byte-identical results across devices (R4, `architecture.tex:248-250`).
7. Text corrections that need no run: the NYC entropy value 0.15 to 0.05 (P6), the burn-in rule and a softer "only" for the band (P7), the missing MAPPO-off arm (P9), and nine instead of ten scenarios, with the median and spread recomputed from the nine (P10).

## 6. Questions for the author

- Q1. Where should the paper be versioned privately while it is under anonymous review? Is the GitHub repository public? Commit `d143a65`, which contains the paper source, is already on the remote.
- Q2. Has the paper already been submitted? If so, P1 to P4 may need a correction rather than an edit.
- Q3. Is there a copy of the NYC training log on another machine?
- Q4. Which test convention was planned before the results were seen?
- Q5. For NYC: retrain with the corrected arrival rule, or keep the current weights, rerun the evaluation and disclose how they were selected? Keeping them is enough for the paper's current conclusion.

- Q6. Should "sacrifice" stay in the title and in the section heading before the repeats of P13 exist?

## 7. Review log

| Iteration | Advisor | Codex result | Change to this plan |
|---|---|---|---|
| Draft | Consulted on approach before drafting | Not run | First version |
| 1 | Corrected severities of P3, D4 and R4, asked for a full search for D1, and found P11 | 1 critical, 10 high | All 11 checked and accepted, see below |
| 2 | Asked for a release 0, a location and second copy for releases, frozen Braess checkpoints, and stated assumptions | 1 critical, 4 high | All 5 checked and accepted, see below |
| 3 | Asked for a charging rule that does not repeat P12, a safe order for the short path, and a workable carry rule | 0 critical, 6 high, 2 medium | All 8 checked and accepted, see below |
| 4 | Found that the carry and roster rules contradicted each other, and asked for text-only fixes in the short path | 0 critical, 5 high, 2 medium | All 7 checked and accepted, see below. **These last fixes and finding P13 have not been reviewed by Codex** |

### Response to Codex round 1

| # | Codex finding | Check | Where it is handled |
|---|---|---|---|
| 1 | Bottleneck grid mixes demand (critical) | Confirmed. Rated High here: effect 1 to 2% on the two cells measured | B1, Phase 1.1, Phase 3.3 |
| 2 | Publishing is not atomic across files | Confirmed | Phase 1.2 to 1.4 |
| 3 | A training crash can still save a best checkpoint | Confirmed by code, not seen in the available logs | R9, Phase 2 gate |
| 4 | Re-scoring cannot recover discarded checkpoints | Confirmed | R7, P11, Phase 3.2 |
| 5 | The gate would reject valid capped runs | Confirmed, the draft contradicted itself | P4, R3, Phase 2 gate |
| 6 | Hashing the resume key is not enough | Confirmed | R2, Phase 1.2, Phase 2 gate |
| 7 | The P1 fix would not work | Confirmed, the draft fix was wrong | P1, Phase 3.1 |
| 8 | The sacrifice audit can read stale trips | Confirmed as a risk. The published file is correct on 20/20 seeds | R1, Phase 3.5 |
| 9 | The P8 fix would break the comparison | Confirmed, the draft fix was withdrawn | P8, Phase 3.1 |
| 10 | Seed 4020 has a different budget | Confirmed (12 against 15 iterations) | P10, Phase 3.3 |
| 11 | Sensor failures also affect the baselines | Confirmed by code, impact unknown | R5, Phase 2 gate |

### Response to Codex round 2

| # | Codex finding | Check | Where it is handled |
|---|---|---|---|
| 1 | NYC trips that end on the wrong road count as arrivals (critical) | Confirmed, 1,143 of 45,000. Rated High here because the paper's NYC conclusion survives and the main Braess result is not affected | P12, P3, Phase 2, Phase 3 |
| 2 | Audits cannot read a release that is not published yet | Confirmed, the design had a cycle | Phase 1.3 |
| 3 | Phase 3 left out required reruns | Confirmed | Phase 3 table |
| 4 | Background vehicles enter the equilibrium estimate | Confirmed, small effect in the mixed splits checked | B1 |
| 5 | Rolling back to release 0 by rebuilding is impossible | Confirmed | Phase 1.2, 1.5 and its undo step |

### Response to Codex round 3

| # | Codex finding | Check | Where it is handled |
|---|---|---|---|
| 1 | A fleet-mean limit hides wrong individual replays (high) | Confirmed and larger than reported: median error 31 s over 4,800 trips. P8 raised to High | P8, Phase 3.1 |
| 2 | Publishing comes before the paper is corrected (high) | Confirmed | Phase 3 gate, Phase 4, Phase 1 undo |
| 3 | Teleports are missing from the end states (high) | Confirmed for training by code and log; checkpoint selection and evaluation use a different loop and are not affected, so Medium here | R10, Phase 2 |
| 4 | The short path allows an incomplete sweep (high) | Confirmed | Section 5 no longer runs anything |
| 5 | The short path leaves dependent claims in the paper (high) | Confirmed by a search of all `.tex` files | Section 5 |
| 6 | Carrying NYC scenarios does not carry the demand (high) | Confirmed. All 20 base files exist; 43 same-road trips are missing from the reference | Phase 3 table, P10, P12 |
| 7 | Wrong source folder for `braess_duaiterate.csv` (medium) | Confirmed, 40 against 60 iterations | P5 |
| 8 | Checkpoints do not store all settings (medium) | Confirmed | P6 |

### Response to Codex round 4

| # | Codex finding | Check | Where it is handled |
|---|---|---|---|
| 1 | A spot rerun cannot supply missing rosters (high) | Confirmed. The optimum grid and best-response runs keep too little | Phase 1.2, 1.4, Phase 3 table |
| 2 | No replay fidelity can prove a live claim (high) | Confirmed | P8, section 5 |
| 3 | A late writer can change a candidate during publishing (high) | Confirmed as a design gap | Phase 1.3 and gate |
| 4 | The short path leaves the defection story in the text (high) | Confirmed in `discussion.tex` and `conclusion.tex` | Section 5 |
| 5 | Vehicles never inserted have no end state (high) | Confirmed | Phase 2 |
| 6 | The teleport log does not show one vehicle counted twice (medium) | Confirmed, the wording here was too strong | R10 |
| 7 | Checkpoint ranking differs from the documented order (medium) | Confirmed. The code's order is deliberate; `AGENTS.md` is out of date | R7 |

The loop ended at its limit of four rounds, not on a clean review. Codex's last verdict was "needs attention".

Note on how Codex was run: the review was limited to uncommitted changes against `HEAD`, with the relevant files named in the request, because the default scope would have included several megabytes of untracked output.
