# Project review and fix plan: Selfless Traffic Routing

Date: 2026-12-17, updated 2026-12-19. Branch: `revision-2026-07-braess` at `08c4139` (same commit as `origin`). Since the first version, the author committed and pushed the paper, its artifacts, the NYC trip files and the logs (`27699bb`, `08c4139`).
Scope: the paper in `Selfless_routing/`, the training and evaluation code, and the scripts that
turn runs into paper numbers.

Status: plan only. No code, paper, artifact or git state has been changed. Rounds 5 to 7 also ran code, only in throwaway copies of the commit made with `git archive` (section 8); nothing was written to the working tree.

How to read this:

- **Confirmed** means it was checked against the code, the artifacts or a read-only recomputation.
- **Suspected** means the code allows it but it has not been shown to have happened.
- Severity is about consequences. **Critical** = a main claim is contradicted by the evidence, or unique evidence is lost or has no second copy. **High** = a supporting claim is wrong,
  or a likely mistake would destroy or silently corrupt evidence. **Medium** = misleading or fragile, with a limited or unknown effect. **Low** = cleanup.

Assumptions: one author, one Linux machine, a local disk, and runs started by hand. This is a plan, so details such as file formats are left to the implementation. It does not try to cover
network file systems, several users or hostile input.

## 1. Summary

The Braess headline survives the checks made here. All 177 macros in `numbers.tex` and all 37 in
`numbers_two_route.tex` recompute from the artifacts with no drift (a macro can still carry the wrong meaning, see P2, and six Braess macros start from two typed-in reference values, see P5), MAPPO beats the replanner on 20/20 seeds, its worst seed
(358.5 s) beats the replanner's best (404.9 s), and all vehicles finish.

The sacrifice numbers also match their source trips on all 20 seeds, but see P13 for what they mean.

Eight things do not survive:

1. The two-route section explains its results by "defection" that the trip records contradict (P1, P2).
2. In the NYC runs, 2.5% of MAPPO trips end after about 3 seconds on the road where they started and are counted as completed (P12). On the same vehicles MAPPO is about 3 s slower than the replanner, not 10.6 s faster.
   The paper's conclusion (no reliable gain on NYC) stands and gets stronger; the NYC MAPPO rows and "all arms complete 100%" do not.
3. The log behind the NYC training figure has been overwritten. It is not on disk, in git history or in unreferenced git objects (D1).
4. The bottleneck optimum and equilibrium references were measured on mismatched demand, and the "equilibrium" is a path-balance diagnostic, not an audited one (B1). Corrected, the values move enough that "MAPPO lands inside the near-equilibrium band" is not robust. The controller results on that map are not affected.
5. The NYC table mixes one-sided and two-sided tests without saying so (P3).
6. "Individually costly restraint" is not established for live drivers, because the regret audit describes replayed routes (P8). Single-run "harmed" labels are not repeatable: a vehicle harmed in one run is harmed again in another only about half the time (P13).
7. The NYC "no headroom" reading compares two unconverged solver outputs; in six of nine scenarios the supposed optimum is slower than the assignment (P16).
8. The paper says reservations never change the reward; through the candidate features and the route-balance shaping they do, so the reservation ablation shows only what removing them at inference does (P17).

The common cause of the data risks is that runs write to fixed, shared file names.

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
| P1 | Critical | Confirmed, cause shown by a run | "Replanning AVs do defect" is false in the recorded runs |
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
| P12 | High | Confirmed; cause confirmed by a run | NYC MAPPO trips that never reach their destination are counted as completed |
| P13 | High | Confirmed by a run; size of persistent harm open | Single-run "harmed" labels are not repeatable |
| P14 | Medium | Confirmed | The two Braess reward forms were trained and selected under different protocols |
| P15 | Medium | Confirmed | The two-route "all-defect" reference is mislabelled |
| P16 | High | Confirmed | The NYC "no headroom" reading rests on unconverged solver outputs |
| P17 | High | Confirmed | Reservations do change the training reward, contrary to the paper |
| P18 | Medium | Confirmed | The replanner does not replan at the policy's cadence |
| P19 | Medium | Confirmed in code, frequency unknown | "Candidate 0" is the first feasible candidate, not the shortest route |
| B1 | High | Confirmed; a corrected rerun moves the references | The bottleneck references do not use the demand they claim to |

**P1. The replanner's harm to humans is not caused by defection.**
`discussion.tex` (third regime) says that at ten-AV penetration "the replanning AVs do defect and
reproduce the harm with no learning, costing the humans 18.9%". In
`scratch_two_route/tripinfo/dijkstra_dyn_mixed_70*.xml` all 440 vehicles over 20 seeds drove
the shorter, yielding route (route length 295 m; the priority route is 311 m). Zero of 200 AV trips defected.
Humans still went from 41.3 s to 49.2 s while AVs went from 43.8 s to 34.5 s, and the fleet mean did not move.
Cause, confirmed by a run (section 8, run 2): `write_training_routes` gives humans the full yielding route and AVs only the start edge `E0`. On `E0`, lane 0 leads only to the priority
branch and lane 1 only to the yielding branch (`two_route_yield.net.xml:72-73`), so the two groups start in different lanes and AVs must change lane. All other
vehicle attributes are already identical. That is a harness effect, not routing: with AVs starting on the full route, humans take 42.7 s, exactly as when nobody is controlled; with the stub they take 49.2 s,
even when static Dijkstra drives the AVs.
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

**P5.** Known breaks: D1, B1, R1, R2, R4, the hand-typed NYC table, and hard-coded values in prose (359 s, 405 s, 12.2%, 10.6 s). `braess_numbers.py:24-25` also types in `T_DUE = 406` and `T_STATIC = 409`, which feed `\TDUE`, `\TSTATIC`, `\CoordGapDevice`, `\InfoGap`, `\InfoGapDevice` and `\InfoGapBR` (`discussion.tex:72`). They come from `diag_braess_due_so.py 240 1.5`, which deletes its route and trip files (`:73-77`). Rerunning it in a copy gives 408.9 s and 406.3 s (run 15), so the values hold today, but no artifact backs them.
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
The policy audit and the reference are not even replayed the same way: the best-response runs insert vehicles with `departLane="best"` and `departSpeed="max"` (`braess_br_due.py:70-76`), the policy replay uses neither (`braess_mappo_regret.py:157-176`), the horizons differ, and only the policy run
contains background traffic. So the 13.6 s threshold from the reference does not transfer to the policy: "about twice the residual at equilibrium" is not a valid comparison, and neither are the quantities that use the threshold (the gainer share, the mean own gain and the fleet-worse share, `braess_numbers.py:153-159`).
*Fix:* describe the regret as a property of the frozen route assignment, whatever the fidelity, in the abstract, introduction, results and conclusion. Report the per-vehicle replay error next to it. A claim about live drivers needs a different experiment: change one vehicle's route in a live run with all
other controllers active, and repeat it over simulator seeds. Use **one** replay protocol (insertion, horizon, traffic) for the reference and the policy; the best-response runs are rerun anyway (Phase 3). Derive the threshold from that reference under several SUMO seeds, and drop the cross-protocol comparison until then. Cached deviations are invalid once any input changes.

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
Cause, from tracing one run and confirmed by a second (section 8, runs 1 and 8; which branch inside the controller drops the vehicle is inferred from per-step counters): vehicles are inserted with a one-road route and no lane, so SUMO puts them in lane 0. The controller only considers moves that are possible from the current lane. On `1268207914#0` lane 0 has no outgoing connection, so the controller has no move;
on `1027181004#0` and `1266830891#0` lane 0 only goes straight, the loop and distance filter rejects that move, and the fallback route cannot be applied. Vehicle 183 is passed to the controller on three consecutive steps and gets no decision each time. Before a fourth chance, it reaches the end of its
one-road route and SUMO records an arrival. The Dijkstra arms do not have this problem because they set a full route the first time they see a vehicle.
Inserting with `departLane="best"` does not help (run 6): with a one-road route every lane is equally "best", so SUMO still uses lane 0 and 19 of 20 such trips remain. Giving every controlled vehicle its full shortest-path route at insertion removes all of them (run 8: 0 wrong-destination trips). P1 has the same root cause: controlled vehicles start on a one-road stub.
Affected: every MAPPO row of the NYC table, its completion claim, and probably the held-out panel of the training figure and the choice of the NYC checkpoint, which use the same arrival rule. Training uses the same arrival rule, so it may have credited such trips; no surviving log shows how often.
Not affected: Braess, bottleneck and two-route. No trip there ends on its starting road, and the few that end elsewhere are equally many in every arm, which is consistent with background traffic (the scan could
not separate controlled vehicles). Differences between the MAPPO arms barely change either (about 24 s between trained and first-candidate, before and after), because the same trips fail in each. The published penetration sweep is not in the paper, but it uses the same harness.
*Fix:* give every controlled vehicle a full initial route (verified by run 8), or let the controller plan beyond the current lane when no lane-feasible move exists, and never let a controlled vehicle finish its insertion stub. Save each run's controlled vehicles and destinations. Count an arrival only on the destination road, in training, checkpoint selection and evaluation. Then rerun every NYC arm.
Trips whose destination **is** the starting road (305 in every arm) are valid arrivals.
*Verify:* a test vehicle bound for another road whose one-road route is never replaced must be reported as "ended elsewhere", not as arrived. After the routing fix, the three roads should show zero such trips; if any remain they are
reported, not hidden.

**P13. Single-run "harmed" labels are not repeatable.** Found after Codex round 4, tested by runs in round 5 (section 8, run 3) and corrected after Codex round 5. The paper counts a vehicle as harmed if it arrives more than 1 s later under the policy than under the replanner
(`braess_sacrifice.py:52-65`): 46.6%, and 29.7% by more than 30 s, from one run per controller.
Repeating both controllers under three SUMO seeds on demand seeds 7000 to 7004:
- A vehicle's policy-minus-replanner difference correlates only 0.23 between two independent repeats (range 0.12 to 0.35).
- Of the vehicles harmed in one repeat, 50.1% are harmed again in another, against a base rate of 45.7%. So the label is only slightly better than chance at picking the same drivers.
- On the same five seeds and the same 1 s threshold, one run gives 45.7% harmed (28.7% by more than 30 s); the average over three repeats gives 31.3% (15.4%). The mean gain is unchanged (about -82 s).
So some harm persists, but how much is not known from three repeats on five seeds, and the published single-run shares cannot be read as identifying sacrificing drivers. The section "The Gain Rests on Individual Sacrifice" is not supported as written.
The fleet means are stable across seeds (MAPPO 331 to 359 s, replanner 408 to 440 s), so the headline is not affected.
*Fix:* fix in advance the number of repeats, the threshold, the paired statistic with its interval, and a rule for "persistent harm" (for example, harmed in most repeats). Run it on all 20 demand seeds. The Gini comparison needs the same treatment. Until then, report the shares as single-run descriptions
and remove the sacrifice reading.

**P14. The difference-reward checkpoint was trained and selected differently.** Found by Codex in round 5. `mappo_policy_braess.best.pt.bak_difference` is the same file (blob `b96ab7ea`) as `mappo_policy_braess.best.pt` in commit `6e8e003`, whose metadata says it was selected at episode 39 on seeds 6000 to 6004 at spawn 0.5.
`scratch_braess/braess_train.log` confirms an 80-episode run (best at episode 39). The marginal-cost model ran 50 episodes and was selected on seeds 6000 to 6008 (even) at spawn 1.5. The paper says 50 episodes for every constructed network, and the backup's metadata also says 50.
Each policy's held-out result stands. What does not follow is "the result does not depend on which of the two reward forms we use" (`discussion.tex:91-93`, `intro_background.tex:51`), because budget and selection differ as well as the reward.
*Fix:* restore the historical metadata from commit `6e8e003`, state both budgets and selection rules, and either train both forms under one protocol or say the comparison is between two differently trained policies.

**P15. The two-route "all-defect" reference is the ten-AV case.** Found by Codex in round 5. `\TRDefectAll` (54.9 s) is the case where the ten AVs take the priority route (`two_route_numbers.py:39-46`); all 22 vehicles on it give 62.0 s (`two_route_references.csv`). The table caption calls it "all-defect". `two_route_references.py` also tests one assignment
per count, so "optimum" means the best tested assignment.
*Fix:* label the reference by population and insertion protocol, and say "best tested assignment" unless a full optimum search is done.

**P16. The NYC "no headroom" reading rests on unconverged solver outputs.** Found by Codex in round 6. In six of the nine rows of `poa_measurements.csv` the supposed optimum is slower than the ordinary assignment (for example 641.0 s against 614.4 s on seed 4011). `measure_poa.py:153-169` compares the last iteration of each solver, with no
convergence or best-response check, while the paper promises such an audit for every reference (`architecture.tex:215-219`) and admits NYC was not audited (`discussion.tex:259-262`). A ratio near 1 between two such estimates does not show that equilibrium already sits at the optimum (`discussion.tex:60-66`).
*Fix:* report the two values as approximate assignment costs, or establish convergence, best-response residuals and sensitivity to the solver settings first. Withdraw the no-headroom reading in the abstract, discussion and appendix.

**P17. Reservations do change the training reward.** Found by Codex in round 6. The paper says reservations change "what candidates look like but never the reward" (`architecture.tex:135-138`). Training passes the reservation-adjusted density to the candidate generator (`rl_training_pipeline.py:3925-3933`), the generator writes it into the candidate
features (`route_candidate_generator.py:518-536`), and the route-balance shaping turns those features into reward (`rl_training_pipeline.py:542-595`). `_effective_edge_density` adds the reservation bonus (`rl_training_pipeline.py:1247-1258`; its docstring says reward keeps true density, which holds for the density term but not for this shaping), and the shaping is added to the reward at `:4054-4060`. Braess training ran with that shaping on (default scale 3.0, no tracked Braess script passes `--disable-route-balance`, and the log prints `balance=1.0` each episode) and with reservations on. The ablation removes reservations only at inference on the same weights
(`eval_braess_ablations.py:132-136`).
*Fix:* correct the sentence, and limit the ablation claim to removing reservations at inference from a policy trained with them. A claim that the gain comes from communication alone needs a matched training ablation, with the reservation setting stated separately for training, checkpoint selection and deployment: frozen evaluation builds its policies without the flag (`rl_training_pipeline.py:2465-2472`, `:2488-2496`) and the controller defaults to reservations on (`MAPPOController.py:39`, `:48`), so a run trained without them would still be selected with them. Verify zero reservation bookings in all three stages. No tracked script has used `--disable-route-reservations`, so published results are not affected.

**P18. The replanner does not replan at the policy's cadence.** Found by Codex in round 6. The paper says the dynamic replanner replans "at the policy's cadence" (`architecture.tex:183-187`). Both Dijkstra arms recompute a path at every edge change and execute it through local targets (`DijkstraController.py:34-81`, `RouteController.py:47-66`), while MAPPO commits five-edge route epochs on NYC
(`MAPPOController.py:38-40`) and two on the bottleneck. The static arm weights edges by length, so its path should not change (inferred from the code, not measured); `rerouteNo` is non-zero for it because routes are applied in pieces of about 140 m (`RouteController.py:47-66`). How often each arm actually changes path has not been measured.
*Fix:* describe each arm's actual cadence and execution. The comparison stays a comparison between the implemented controllers.

**P19. "Candidate 0" is the first feasible candidate, not the structural shortest route.** Found by Codex in round 7. The paper calls candidate 0 the structural shortest route and counts "non-short" choices against it (`architecture.tex:20`, `:194`, `discussion.tex:40`). The controller first filters candidates by allowed first edges (`MAPPOController.py:1373-1376`), then pins and
counts the filtered index (`:1394-1395`, `:670-672`); the filter can remove the shortest route (`test_route_candidate_generator.py:64-66`). So a detour can be counted as shortest, in the "non-short" share and in the index-0 arms on NYC and Braess. How often is not measured.
*Fix:* record the original index, whether the shortest route was feasible, and the executed route; rename the index-0 arm to "first feasible" or pin the structural shortest route; add a regression case where the original candidate 0 is filtered out.

**B1.** `eval_bottleneck_so_grid.py:128` generates demand for all three seeds before running any of them. Each generation overwrites the same route file, so every run uses seed 7002's traffic. Comparing
departure time and origin per vehicle with the correct controller runs, the grid's "7000" and "7001" runs match seed 7002's demand for 204 and 216 of 348 vehicles and their own seed's for only 12 and 20. The grid's "7002"
run matches its own demand on all 348. The paper says demand and metric "match the controller arms exactly"; they do not.
Measured effect on the two cells that also exist in the correct harness: all-on-A is 312.1 s in the grid against 317.4 s, and the 40/30/30 split is 194.3 s against 196.7 s. The effect on the best split and on the equilibrium
estimate is unknown. Affected: `\BneckTSO`, `\BneckTDUE`, `\BneckTSTATIC`, the band, both gaps, and "inside the near-equilibrium band". Not affected: the controller arms and the 20/20 result. No other caller of that generator has this pattern. The Braess references do not use it: they
route one fixed set of 240 vehicles with no seed, which the paper discloses.
A second error in the equilibrium step: `bottleneck_ue_from_grid.py:32-45` recognises controlled vehicles by start road and route length, and some background vehicles match. With nobody assigned to path A, the grid artifact still reports a path-A time of 241.56 s. In the mixed
splits checked, this adds 9 such trips to about 460 to 640 on path A, so the effect there is small.
A corrected rerun on the published 74 cells (section 8, run 5; per-seed demand, path times from controlled vehicles only) gives optimum 196.3 s (published 192.4), static 317.4 s (312.1), equilibrium 257.3 s (231.9), band 234.4 to 257.3 s (210.6 to 238.6) and gap 1.31 (1.21).
Single cells moved by 2.8 s on average, but the lowest-residual splits lie on a flat stretch (residuals 3.9 to 6.9 s span 227 to 257 s), so the equilibrium estimate is fragile. On those 74 cells, recomputing the same trips with the original classifier gives identical values (run 10), so there the shift comes from the demand fix alone.
MAPPO's 218.3 s falls outside the corrected band, so "inside the near-equilibrium band" is not robust; it does not show that MAPPO beats the equilibrium either. With 8 more cells around (0.7, 0.2) (82 in all) the band widens to 227.5 to 257.3 s, and with the original classifier the equilibrium moves to (0.75, 0.15) at 249.7 s (gap 1.27), so on the extended grid the classifier matters. MAPPO's 218.3 s (20 seeds; 216.4 s on the grid's three seeds 7000 to 7002) is outside the band in all four variants. These are diagnostic values from 3 seeds, not replacements; report each grid with its cell list.
The grid method itself is not an equilibrium audit: `bottleneck_ue_from_grid.py:76-96` compares mean durations of the drivers on each path and uses free-flow times for unused paths, without moving any single driver (Codex round 7). So the "equilibrium" and "band" values above, published or corrected, are aggregate path-balance diagnostics, not audited equilibria, although the paper promises a best-response audit of every reference (`architecture.tex:215-219`).
*Fix:* mark both grids as not citable, and call their values path-balance diagnostics unless a unilateral-deviation audit (one driver moved, others fixed, across origins, departure times and seeds) is run on the selected splits. Generate each seed's demand immediately before its runs from its own route file, check vehicle IDs, origins and destinations against what SUMO loaded, and rerun both grids.
Save each seed's controlled vehicles and assigned paths, and compute path times from those only (all road users stay in the fleet mean).
*Verify:* the all-on-C split has zero controlled vehicles on A and B, and assigned counts match exactly in every split.

### 3.2 Data loss and rollback

| ID | Severity | State | Problem |
|---|---|---|---|
| D1 | Critical | Confirmed | The 300-episode NYC training log is gone |
| D2 | Medium | Confirmed, narrowed twice on 2026-12-19 | 289 ignored files have no copy in git history |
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

**D2.** The paper, its artifacts, the NYC trip files and the logs are now committed and pushed. The folders still excluded by `.gitignore` (`/scratch_braess/*/`) mostly do have a copy in history: commit `90370d1`, an ancestor of the pushed branch, holds byte-identical copies of the production trips and all regret files.
Hashing all 2,798 files in `tripinfo/`, `mappo_regret/` and the three `duaiterate*` folders against every blob reachable in the repository leaves **289 files (14 MB)** with no copy: the 140 trip files of `tripinfo/baselines_spawn1.5/` and the SUMO log files of the three `duaiterate*` runs.
The commit `08c4139` holds none of these 2,798 files (they are ignored there), so restoring it alone leaves them absent.
*Fix:* archive all five folders whole to a second disk or machine, with a manifest of all 2,798 files, and verify the copy.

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
| R4 | Low | Mismatch confirmed; no effect in the case run | Braess and bottleneck runs are not pinned to CPU, though the paper says they are |
| R5 | Medium | Confirmed by code, impact unknown | Failed sensor reads become plausible values, in every arm |
| R6 | Medium | Confirmed | A fresh install cannot build the numbers |
| R7 | Medium | Suspected | Checkpoint selection runs without a SUMO seed |
| R8 | Medium | Confirmed | Failed sweep tasks do not fail the sweep |
| R10 | Medium | Code defect confirmed by runs 13 and 14; buffer retention confirmed in the bottleneck checkpoint's training; contamination not shown, and that log's signature points against it. Medium because the effect on any paper checkpoint is unknown | Training can credit one episode's outcome to another episode's transitions |
| R9 | High | Confirmed by code and by a run; not seen in logs | A crash during training can still update and save the policy |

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
A run of seed 7000 on CUDA and on CPU gave identical trip files (section 8, run 3), and the five CPU runs at the published SUMO seed reproduce the published means exactly. *Fix:* pin the device in code and record it in each artifact, or correct the text.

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
A second path, found by Codex in round 5: the map from vehicle to its last buffer position (`rl_training_pipeline.py:445`, `:821`) is keyed by vehicle ID only and is never reset between episodes, so if the buffer survives an episode boundary, a reused ID could patch an earlier episode's transition (`:1795-1801`). Two two-route runs did not show it (section 8, runs 7 and 9). With the update threshold raised to 200, the buffer did carry over three episodes, and each of the 22 reused IDs had one final transition per episode; advantages reset at each final transition
(`mappo.py:481-487`), so grouping by ID was harmless there. But the patch branch was never reached in either run, because the map entry is removed before finalization (`rl_training_pipeline.py:4321`), so this path remains untested.
Codex round 6 found a third path: GAE groups policy transitions by vehicle ID only (`mappo.py:462-487`) and leaves critic-only transitions out, while a route transition can close with `done=False` (`rl_training_pipeline.py:3977-3995`) and a later critic-only decision carry the terminal flag (`:4109-4129`). If the buffer keeps two episodes with the same ID, the first episode's last policy step would then bootstrap from the second. Runs 9, 11 and 12 found every vehicle-episode group closed by a terminal step and nothing patched across episodes, but none of them kept a buffer across episodes with critic-only transitions present. The production logs do: `r7_bottleneck_marginal_train.log` carries 900 transitions into the next episode in 25 of 50 episodes, and `archive/phase2b_train.log` in 24 of 150. Run 13 settles it: NYC training with the update threshold raised to 4,000, so that two episodes share one buffer, wrote 9 terminal rewards onto transitions of the previous episode (`patch_earlier_episode`), and one of 328 vehicle-episode groups chained into the next episode without a terminal step.
A bottleneck run with the buffer kept every other episode, as in the production log, wrote 47 terminal rewards onto the previous episode's transitions (run 14). That run did not match the production settings (about 180 actor decisions per episode with one valid candidate, against 600 with two), so it shows the path fires on this map, not that the checkpoint was affected.
Exposure, in three levels: the code defect is confirmed; buffer retention is confirmed for `mappo_bottleneck_marginal.best.pt` (the paper's bottleneck checkpoint, episode 29), whose run kept a buffer in 25 of 50 episodes; contamination of that checkpoint is not shown, and its log points against it: every kept episode carries exactly 900 transitions for 300 vehicles (300 forced and 600 actor decisions, 300 opened and 300 finalized, none pending), so each vehicle wrote new transitions every episode, which replaces a stale map entry and leaves no open trajectory. Run 14 fired because only about 180 of 300 vehicles reached the actor. `archive/phase2b_train.log` (24 of 150) belongs to an earlier NYC checkpoint, not the paper's. Every Braess training log shows `buffered=0` after each episode, and two-route empties its buffer each episode, so the Braess headline and the two-route runs are not exposed. The NYC checkpoint `mappo_policy_nyc_r3.best.pt` has no surviving log (D1). A trained checkpoint's held-out evaluation still measures that checkpoint, so the bottleneck controller comparison stands as a result for that checkpoint. Per Phase 3 step 2 it is not retrained; the paper states that its training may have mixed episodes and makes no claim about the training method from it. Raw GAE values, before the batch normalization at `mappo.py:532-539`, are what the regression test compares.
*Fix, in addition:* key buffer positions and GAE trajectories by episode and vehicle, and close each policy trajectory at its own last step. Count outcomes per intended vehicle separately from terminal transitions, which exist only for real trajectories, and test two consecutive episodes with reused IDs, a retained buffer, a route decision followed by a critic-only decision, and an arrival without any decision; changing the second episode's rewards must not change the first episode's advantages.

**R9.** The end-of-episode block is inside `finally` (`rl_training_pipeline.py:4404-5094`). If an episode crashes, the code still updates the policy, writes a normal metrics row, runs the frozen evaluation and may save a new best
checkpoint before the error appears. `r5_chain.sh` then continues to evaluation. The R5 and R6 ablation and reliability logs, the bottleneck log and the Braess logs show no crash and full episode counts; no training logs were found for the two-route and NYC runs.
A short Braess training run with a crash injected at the 20th arrival (8% of trips done) still updated the policy once, wrote a normal metrics row, ran the frozen evaluation and saved `m.best.pt` with its metadata before the error appeared (section 8, run 4).
*Fix:* keep only cleanup in `finally`. Update, record and evaluate only after a normal end. Chains stop at the first failure.

## 4. Fix plan

Each phase has a gate. Do not start a phase until the previous gate passes.

### Phase 0. Protect what exists (no code changes, do first)

1. Stop all training and evaluation. Until Phase 1 is done, run nothing that writes under `artifacts/`, `results/`, `Images/`, `configurations/` or to `numbers*.tex`. That includes every `reproduce/run_*.sh`; `run_audits.sh` with no
   arguments rewrites the regret artifacts.
2. Archive all five ignored evidence folders of D2 whole (2,798 files, of which 289 have no copy in git) to a dated folder on a **different disk or machine**, with a manifest of every file. Everything else is in the pushed commit `08c4139`.
3. Write a SHA-256 manifest of the source, verify the copy against it, and do one test restore into an empty folder.
4. Make the copy read-only.
5. The paper is now versioned in this repository (Q1 asks whether that is safe for anonymous review). Avoid `git clean -x` (with `-d`, `-f`), which deletes ignored files, including the folders of D2.

*Gate:* check out `08c4139` into an empty folder, add the archived folders, verify the result against one combined manifest covering all tracked files and all 2,798 evidence files, and build the paper and rerun one regret calculation (`braess_mappo_regret.py`) from that folder.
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

Every controlled run, baselines included, reports decision opportunities, attempted and successful route applications, failures, and vehicles that kept their initial route. Full initial routes (P12) make a run complete even if the controller does nothing, so these counts are part of the result. Each arm needs evidence that its actor ran at known eligible forks, checked against the routes applied, during checkpoint selection as well as evaluation. A run with unexplained missing coverage is rejected or marked degraded. Run 12 shows why: a bottleneck run finished 300 of 300 vehicles with no policy transitions at all.

Every controlled vehicle ends in exactly one of three states: arrived at its destination, ended elsewhere (including vehicles SUMO removes on the way), or **capped**: scheduled but not arrived or removed when the run stops, including vehicles never inserted and teleports still open. The intended demand, not the live vehicle list, is the reference. A simulator error fails the whole run, not one vehicle. The state is assigned once, when the run ends; a teleport in between is recorded but is not an end state.
Only the first counts as completed. "Ended elsewhere" and "step cap" are valid results, are
reported per arm, and are never silently dropped. A capped vehicle is charged the time from its scheduled departure to the cap, which is a lower bound. A vehicle that ended elsewhere, or disappeared, is **never** charged its short elapsed time, because that is the P12 error. The main travel-time comparison uses
vehicles that arrive in every compared arm, always printed next to each arm's completion rate, and a second version charges every non-completed trip a penalty fixed in advance.

*Gate:* these must **fail**: a simulator error, missing or duplicate vehicles, a missing arm, seed or repeat, mixed models, a partial row, an unreadable sensor above the limit in any arm, an unexpected device, and and three runs with full initial routes in place: a route-application failure injected, the actor disabled, and the candidate generator returning nothing (each must fail or be marked degraded, not pass as a policy result). This must **pass and be kept**: a run with
vehicles that end elsewhere or reach the step cap, as long as every vehicle is accounted for. Reported completion must drop accordingly. A crash injected in the middle of a training episode that is due for evaluation must leave weights, best checkpoint and metrics unchanged. The generators, writing to a temporary folder, must reproduce every macro value in `numbers.tex` and `numbers_two_route.tex` from release 0.
Tests also cover a teleport followed by arrival, a teleport still open at the cap, a vehicle that never gets inserted before the cap, and a vehicle that really disappears.
*Undo:* revert the commit; releases are unaffected.

### Phase 3. Rerun the affected experiments

The order matters, because each step fixes the inputs of the next.

1. **Protocols.** Write down one insertion protocol for every map, with a full initial route for controlled vehicles (P1, P12), the regret noise check (P8), the number of repeats for per-vehicle harm (P13), the checkpoint ranking order (R7), burn-in rule (P7), rule for unfinished and misplaced vehicles (P4, P12), test convention (P3) and device (R4) before running anything.
2. **Selection.** Fix arrival counting (P12) and checkpoint selection (R7), then retrain two-route (P1, P11). For NYC see question Q5: either retrain, or keep the current weights and say how they were selected. Then freeze the model hashes.
   The Braess and bottleneck checkpoints, including the ablation and reliability seeds, are **not** retrained. They are frozen now as they are. They were tested on 7000 to 7019, disjoint from their selection seeds, so the held-out results stand even if the selection step cannot be repeated exactly. Selection differed between them (P14), which the paper must state. The bottleneck checkpoint's training kept buffers across episodes (R10), which the paper must also state.
3. **References, then deployment, then audits**, as listed here. Deployment runs record the routes actually driven, so the regret audit does not have to simulate them again.

| Paper input | Producer | Action | Reason |
|---|---|---|---|
| Braess head-to-head (marginal and difference reward), baselines at five demand levels, ablations, five training seeds | `eval_braess_inference.py`, `eval_braess_baselines.py`, `eval_braess_ablations.py` | Rerun; label the reservation ablation as inference-time only, and add a matched training ablation for any causal claim | R4, P17, record routes |
| Braess static and rerouting-device references | `diag_braess_due_so.py 240 1.5` | Rerun, keep routes and trips, and have `braess_numbers.py` read them instead of the typed-in values | P5 |
| Braess optimum grid | `so_grid_fine.py` | Rerun and keep routes and trips | The script deletes its trip files (`diag_braess_due_so.py:73-77`) |
| Braess duaIterate results and their regret | `due_regret.py`, `due_iter_regret.py`; none for `braess_duaiterate.csv` | Carry the iterations (routes and trips are on disk), write the missing script and check it reproduces the file. Rerun the regret where no per-case files exist | P5 |
| Braess best-response runs, both starts | `braess_br_due.py` | Rerun, saving every round's routes and trips; add the noise check | P7, P8. Only one assignment per start was kept, and the one for the static start is round 15, which the band excludes |
| Braess sacrifice and policy regret | `braess_sacrifice.py`, `braess_mappo_regret.py` | Rerun from the new deployment runs, with repeats of each controller | R1, P8, P13 |
| Bottleneck optimum and equilibrium grids | `eval_bottleneck_so_grid.py`, `bottleneck_ue_from_grid.py` | Rerun | B1 |
| Bottleneck controllers | `eval_bottleneck_baselines.py` | Carry, unless the insertion protocol changes them; record routes if rerun | R4 showed no device effect |
| Two-route references and deviation | `two_route_references.py`, `two_route_deviation.py` | Rerun | P1 |
| Two-route controllers, all reward forms, new control arm | `eval_two_route.py` | Rerun with the new checkpoints | P1, P2, P11 |
| NYC demand | `results/scenarios/` **and** `results/routes/base_s*.rou.xml` (all 20 exist), hashed together | Carry. If a file is missing, stop; never regenerate | `penetration_sweep.py:146` recreates demand when either is missing |
| NYC price of anarchy | `measure_poa.py` | Rerun seed 4020 or exclude it, with convergence and best-response checks, or report as approximate costs | P10, P16 |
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

1. Do Phase 0, steps 1 to 4. The paper is in git, so an edit is undone with `git checkout` or `git revert`; commit or push only with the author's approval.
2. Two-route (P1, P2, P11): remove the 18.9% and 39.9% harm figures and the "defect %" and "human harm" columns. Also withdraw "the replanning AVs do defect" and its harm claim (`discussion.tex:161-162`), the explanation of the harm and "stays stuck" (`:165-174`), and the matching sentence in `conclusion.tex:9-12`. Limit "cannot sustain" in the abstract
   to the runs reported. Give the lone-defector numbers (`:157-160`) their own 43.4 s baseline, or remove them. What can stay: fleet times and wins against the replanner at full control, with the selected episodes stated. Relabel or remove the "all-defect" reference (P15).
3. NYC: remove all MAPPO rows, the 14% gain and its significance, the attribution to candidates and training, the training figure with the early-saturation claim, the "non-short" share (P19), and the MAPPO half of the "two regimes" contrast (`main.tex`, `intro_background.tex:53-55`, `discussion.tex:14-55`, `:71`, `:88`, `:134`, `conclusion.tex:3-6`). What can
   stay: replanner against static with a stated two-sided test (P3), with the solver values reported only as approximate assignment costs; withdraw the no-headroom reading in the abstract, discussion and appendix (P10, P16).
4. Bottleneck: remove the optimum, static and equilibrium values, both gaps, the band, "lands inside the near-equilibrium band", "match exactly" and "close to the optimum" (`architecture.tex:227-231`, `discussion.tex:125-133`). What can stay: the controller comparison, including 20/20 against the replanner (B1), stated as a result for that checkpoint, whose training kept buffers across episodes and so may have mixed them (R10).
5. Braess: keep the headline. Present the regret numbers as a property of the frozen route assignment, remove "about twice the residual at equilibrium", and withdraw the gainer share, the mean own gain and the fleet-worse share, which all use the transferred threshold (P8, `braess_numbers.py:153-159`, `discussion.tex:209-213`). Report the harmed shares as single-run descriptions and remove the sacrifice reading, "individually costly restraint" and the section heading (P13). State that the two reward forms were trained and selected differently, and drop "does not depend on the reward form" (P14). Correct "never the reward" and limit the reservation ablation to inference-time removal (P17). Describe each baseline's actual replanning cadence (P18). Describe the index-0 ablation arm as "first feasible candidate" (P19). Whether "sacrifice" stays in the title is question Q6.
6. Narrow the reproducibility claim, including the checklist (P5). Remove "force CPU inference" for Braess and bottleneck, and do not claim byte-identical results across devices (R4, `architecture.tex:248-250`).
7. Text corrections that need no run: the NYC entropy value 0.15 to 0.05 (P6), the burn-in rule and a softer "only" for the band (P7), the missing MAPPO-off arm (P9), and nine instead of ten scenarios (P10). Do not report the NYC equilibrium-to-optimum gap or its median as a finding (P16).

## 6. Questions for the author

- Q1. The paper and its source comments are now pushed with the repository. Is the GitHub repository private, and is that acceptable for anonymous review? Commit `d143a65`, which contains the paper source, is already on the remote.
- Q2. Has the paper already been submitted? If so, P1 to P4 may need a correction rather than an edit.
- Q3. Is there a copy of the NYC training log on another machine?
- Q4. Which test convention was planned before the results were seen?
- Q5. For NYC: retrain with the corrected arrival rule, or keep the current weights, rerun the evaluation and disclose how they were selected? Keeping them is enough for the paper's current conclusion.

- Q6. Should "sacrifice" stay in the title and in the section heading before the repeated runs of P13 exist?

Answers from the author, 2026-12-19:
- Q1. The repository is public, and the paper does not link to it. Anonymity still depends on nobody finding it: the commit author name and the paper source are in its history.
- Q2. Not submitted yet, so P1 to P4 are fixed by editing the paper.
- Q3. No other copy of the NYC training log exists, so D1 stands: the NYC training figure must be regenerated or removed.
- Q4. Not decided yet. Fix one convention (one- or two-sided, with its reason) before any rerun is analysed (P3).
  Decided 2026-12-19: **one-sided** paired Wilcoxon for every primary comparison. The direction is fixed before any rerun is analysed and stated per comparison: the named controller has the lower travel time (MAPPO vs replanner, MAPPO vs static, replanner vs static, MAPPO vs untrained/first-feasible). Captions say "one-sided", and each comparison also reports its effect size with a confidence interval. Where the paper argues for no effect (NYC), a one-sided non-significant result does not show equivalence, so the text rests on the effect size and its interval.
- Q5. Retrain NYC with the corrected arrival rule: a full initial route for controlled vehicles (P12), the arrival check against the destination, and the R10 fix, then rerun the NYC evaluation.
- Q6. Keep "sacrifice" in the title for now; the sacrifice reading in the body is still withdrawn (P13).

## 8. Runs made in rounds 5 to 7

Scripts, raw outputs and the Codex review outputs are kept in `tmp_review_2026-12/` (ignored by git; the scripts still name the original scratchpad paths). All runs used throwaway copies of commit `08c4139` made with `git archive` in a temporary folder (the NYC configuration files hold absolute paths, so runs 1 and 6 read the original network and route files without writing to them; run 6 used edited copies), the project's own virtual environment, `PYTHONHASHSEED=0`, and CPU unless stated. Nothing was written to the working tree. Scripts and outputs were temporary, so the results are recorded here. They are diagnostic: they explain or size a finding, and they are not values to print in the paper.

| # | Question | What was run | Result |
|---|---|---|---|
| 0 | Does the test suite pass? | `pytest test/` | 54 passed, 2 failed. One is the known baseline failure. The other (`test_saturated_alt_vetoed_when_network_saturated`) tests the old saturation veto that `coordination_throttle.py:84-113` removed on purpose, so the test is stale. Neither was fixed. |
| 1 | Why do NYC trips end on their start road (P12)? | NYC scenario 4010, MAPPO, SUMO seed 1, with the controller traced | Fleet mean 750.362 s, identical to the published row. On the three start roads, vehicles inserted in lane 0 get no usable move: no connection from that lane, or a straight move rejected by the loop and distance filter. They reach the end of the one-road route and SUMO counts an arrival. |
| 2 | Is the two-route harm an insertion effect (P1)? | 20 seeds each: no controller; replanner AVs on the stub route; replanner AVs on the full route; static Dijkstra AVs on the stub | Humans 42.7, 49.2, 42.7 and 49.2 s. No AV ever took the priority route. The harm appears exactly when AVs start on the stub, which puts them in lane 0. |
| 3 | How repeatable are per-vehicle outcomes (P13), and does the device matter (R4)? | Braess seeds 7000 to 7004, MAPPO and replanner, SUMO seeds +0, +100, +200; seed 7000 also on CUDA | Policy-minus-replanner differences correlate 0.23 between repeats; a vehicle harmed in one repeat is harmed again in 50.1% of cases (base rate 45.7%). With the 1 s threshold, harmed shares are 45.7% for one run and 31.3% for the three-repeat average (28.7% and 15.4% beyond 30 s). The +0 runs reproduce the published means exactly. CUDA and CPU trip files are identical. |
| 4 | Does a crash during training leave a trace (R9)? | Braess, 1 episode, evaluation after every episode, exception injected at the 20th arrival | One policy update, one metrics row (completion 8%), one frozen evaluation and a saved best checkpoint with metadata; the error surfaced only afterwards. |
| 5 | How far do the bottleneck references move (B1)? | The published 74 splits plus 8 around (0.7, 0.2), x 3 seeds, with per-seed demand; path times from controlled vehicles only | On the 74 cells: optimum 196.3 s, static 317.4 s, equilibrium 257.3 s, band 234.4 to 257.3 s, gap 1.31. On all 82 the band is 227.5 to 257.3 s. The all-on-C split has 0 controlled vehicles on A or B. |
| 6 | Does best-lane insertion avoid P12? | Run 1 repeated with `departLane="best"` added to every vehicle, using copies of the route and configuration files | No: 19 wrong-destination trips (20 before), all on the three roads, because a one-road route makes every lane equally "best". The fleet means changed (MAPPO 907 s, replanner 957 s), but by less than the five published repeats of this cell vary (MAPPO 659 to 813 s, replanner 687 to 1,536 s), so nothing follows from that. |
| 7 | Does training patch earlier episodes' transitions (R10)? | Two-route training, 6 episodes, update threshold 48, with the patch path instrumented | Not tested: the buffer was emptied after every episode (72 to 79 transitions each), and the patch branch was never reached (the map entry is removed first). |
| 8 | Does a full initial route remove P12? | Run 1 with every controlled vehicle given its shortest path from start to destination at insertion | Yes: 0 wrong-destination trips for MAPPO and the replanner (450 routes set, none missing). Fleet means for this single cell: MAPPO 1,433.6 s, replanner 1,351.1 s; one cell at one seed, so not comparable with the published table. |
| 9 | Is a buffer carried across episodes handled correctly (R10)? | Run 7 with the update threshold raised to 200 | The buffer carried 77, 149 and then 227 transitions over three episodes. Each of the 22 reused IDs had 3 final transitions, one per episode, and advantages reset at each. The patch branch was again never reached. |
| 10 | Which correction moves the bottleneck references (B1)? | Run 5's trips reclassified with the original route-length rule and per-seed averaging; no new simulation (`b1_recompute.py`) | On the 74 published cells identical to run 5, so there the demand fix alone explains the shift. On all 82 cells the original classifier moves the equilibrium to (0.75, 0.15), 249.7 s, gap 1.27. |
| 11 | Do trajectories chain across episodes on two-route (R10)? | Run 9 repeated, grouping buffered transitions by vehicle and episode | 0 critic-only transitions; all 44 vehicle-episode groups followed by a later episode end with a terminal step. |
| 12 | The same on NYC and the bottleneck (R10)? | `train_rl.py` with the patch and GAE paths instrumented: NYC defaults (3 episodes) and the bottleneck map with 300 vehicles (4 episodes) | The buffer was emptied every episode (2,213 to 5,334 transitions each), so retention was not exercised. No open-ended group and no cross-episode patch. The bottleneck run produced only critic-only transitions, so it did not reproduce the production settings. |
| 13 | Does a kept buffer mix episodes (R10)? | NYC `train_rl.py` defaults, 3 episodes, update threshold 4,000, patch and GAE paths instrumented | Yes: the first update held two episodes (5,108 transitions, 2,248 critic-only). 9 terminal rewards were written to the previous episode's transitions, and 1 of 328 vehicle-episode groups had no terminal step before the next episode. |
| 14 | Does the patch path fire on the bottleneck map? | Bottleneck, 300 vehicles, two-edge epochs, fast mode, update threshold 1,024 (buffer kept every other episode, as in the production log), instrumented | Yes: 47 terminal rewards written to the previous episode's transitions; no open trajectory. Settings did not match production (about 180 actor decisions per episode with one valid candidate, against 600 with two). |
| 15 | Do the typed-in Braess references reproduce (P5)? | `diag_braess_due_so.py 240 1.5` in a fresh copy of `08c4139` | Yes: static 408.9 s, rerouting device 406.3 s (typed-in 409 and 406). |

## 7. Review log

| Iteration | Advisor | Codex result | Change to this plan |
|---|---|---|---|
| Draft | Consulted on approach before drafting | Not run | First version |
| 1 | Corrected severities of P3, D4 and R4, asked for a full search for D1, and found P11 | 1 critical, 10 high | All 11 checked and accepted, see below |
| 2 | Asked for a release 0, a location and second copy for releases, frozen Braess checkpoints, and stated assumptions | 1 critical, 4 high | All 5 checked and accepted, see below |
| 3 | Asked for a charging rule that does not repeat P12, a safe order for the short path, and a workable carry rule | 0 critical, 6 high, 2 medium | All 8 checked and accepted, see below |
| 4 | Found that the carry and roster rules contradicted each other, and asked for text-only fixes in the short path | 0 critical, 5 high, 2 medium | All 7 checked and accepted, see below. **These last fixes and finding P13 have not been reviewed by Codex** |
| 5 | Asked to run code only in throwaway copies, refresh the git-state text, and use runs to close the open causes (P12, P1, P13, R4, R9, B1) | 0 critical, 5 high, 2 medium (first attempt failed: Codex login expired) | All 7 checked and accepted, see below |
| 6 | Withdrew three earlier pieces of advice (only copies, shared replay settings, common selection seeds), and asked for a full-route NYC run, a buffer run that keeps transitions across episodes, and a split of the B1 corrections | 0 critical, 5 high, 3 medium | 6 confirmed, 1 confirmed in code but untested in runs, 1 narrowed (P18); see below |
| 7 | Asked to archive the evidence folders whole, to test chaining with a kept buffer (run 13), to check five claims against code, and to report both B1 grids | 0 critical, 4 high, 2 medium | All 6 checked: 5 confirmed, 1 rated lower (see below) |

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

### Response to Codex round 5

| # | Codex finding | Check | Where it is handled |
|---|---|---|---|
| 1 | P13 overstated that most harm is noise (high) | Confirmed. Persistence measured: correlation 0.23, repeat-harm 50.1% against 45.7% | P13, summary, section 5 |
| 2 | The difference-reward checkpoint had another protocol (high) | Confirmed: same blob as `6e8e003`, 80 episodes, best at 39, spawn 0.5. Rated Medium here: per-policy results stand | P14, Phase 3.2, section 5 |
| 3 | Run 5 used 82 cells, not 74 (high) | Confirmed. On the 74 published cells the results are the same | B1, section 8 run 5 |
| 4 | The two replay protocols differ (high) | Confirmed: lane, speed, horizon and background traffic differ | P8, section 5 |
| 5 | Buffer patches can cross episodes (high) | Confirmed in code; a two-route run showed it does not happen there. Rated Medium | R10, section 8 run 7 |
| 6 | D2 ignored history (medium) | Confirmed: 2,509 of the files are in `90370d1`; 289 have no copy | D2, Phase 0 |
| 7 | "All-defect" reference is the ten-AV case (medium) | Confirmed: 54.9 s, while all 22 give 62.0 s | P15, section 5 |

### Response to Codex round 6

| # | Codex finding | Check | Where it is handled |
|---|---|---|---|
| 1 | GAE can chain policy steps across episodes (high) | Code defect confirmed by run 13 (9 cross-episode patches, 1 chained group); the bottleneck checkpoint's training kept buffers, contamination not shown | R10, Phase 2, section 5 |
| 2 | Full routes can hide a controller that does nothing (high) | Accepted as a gate. In run 8, 256 of 450 MAPPO vehicles had a route applied after insertion; the controller's own counters were not read | Phase 2 |
| 3 | NYC gap unsupported (high) | Confirmed: 6 of 9 "optima" slower than the assignment | P16, section 5 |
| 4 | Reservations enter the reward (high) | Confirmed through features and route-balance shaping, which was on in training | P17, section 5 |
| 5 | Baselines misdescribed (high) | Narrowed: the static path should be fixed (length weights; inferred from code); the cadence claim is wrong. Rated Medium | P18, section 5 |
| 6 | Restore omits 2,509 files (medium) | Confirmed: `08c4139` holds none of them | D2, Phase 0 |
| 7 | Run 10 holds only on 74 cells (medium) | Confirmed by recompute | B1, section 8 |
| 8 | Threshold-based regret shares kept (medium) | Confirmed | P8, section 5 |

### Response to Codex round 7

| # | Codex finding | Check | Where it is handled |
|---|---|---|---|
| 1 | The controller gate passes a policy that never acts (high) | Confirmed: run 12 finished 300/300 with no policy transitions | Phase 2 |
| 2 | B1 treats path averages as an audited equilibrium (high) | Confirmed in `bottleneck_ue_from_grid.py:76-96` | B1, summary |
| 3 | Typed-in Braess references (high) | Confirmed in code; run 15 reproduces both values. Rated Medium: the values hold, the gap is provenance | P5, Phase 3 |
| 4 | The reservation ablation would select with reservations on (high) | Confirmed: frozen-eval policies do not receive the flag. Affects only the proposed experiment | P17 |
| 5 | Candidate 0 is the first feasible, not the shortest (medium) | Confirmed in code and test | P19, section 5 |
| 6 | R10 overstated production contamination (medium) | Accepted: three levels now; the production log's signature points against contamination; R10 lowered to Medium (unknown effect on paper checkpoints) | R10, section 5, Phase 3 |

The second loop (rounds 5 to 7) also ended at its limit, not on a clean review: round 7's verdict was "needs attention", with 4 high findings, all handled above.

The first loop ended at its limit of four rounds, not on a clean review; Codex's verdict was "needs attention". On 2026-12-19 the author asked for three more rounds (5 to 7), with permission to run code.

Note on how Codex was run: the review was limited to uncommitted changes against `HEAD`, with the relevant files named in the request, because the default scope would have included several megabytes of untracked output.
