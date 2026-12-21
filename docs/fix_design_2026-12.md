# Fix design for plan.md step 2 (routing and MAPPO code fixes)

Date: 2026-12-19. Branch `revision-2026-07-braess`, base commit `6fd185c`.
Scope: the code fixes in "Next steps 2" of the plan.md hand-off, plus guards that protect the NYC retrain
(R7, R8, R9, R3, run isolation). Not in scope: the release system (plan.md Phase 1), paper edits, reruns.
Evidence archived first: `old_runs/2026-12-19_pre_fix_snapshot/` (manifest of 7,460 files verified, read-only).

Status: **design v3 (final)**, after review rounds 1 and 2 (advisor + Codex). Section "v3 amendments" overrides
anything above it that it contradicts. Review log and probe results at the end.

Guiding rule (from both reviewers): these are **isolation and accounting fixes**. They must not change the
learning algorithm, reward semantics or authority rules of the policy, except where a change is unavoidable
and then it is named here. Legacy behaviour that is questionable but not a bug is kept, recorded and disclosed.

## F1. Insertion protocol: full initial route for every controlled vehicle (P1, P12)

Change (unchanged from v1):
- `target_vehicles_generation_protocols.generate_vehicles` (all maps that build demand through
  `RLTrainingPipeline.generate_episode_vehicles`: NYC training, frozen selection, Braess, bottleneck):
  controlled `<route edges>` = sumolib length-shortest path `net.getShortestPath(start, dest)`; fail loudly if none.
  IDs, departures, O/D and RNG call order unchanged, so a seed yields the same demand.
- `penetration_sweep._patch_routes_for_seed`: controlled subset also gets `shortest_edges(start, dest)`.
  Base files and scenario JSON untouched (carried demand); abort if a base file is missing.
- Two-route `write_training_routes`: AVs get `ROUTE0` (`E0 E1 E7 E2`), identical to humans.
- departLane / departSpeed unchanged (unset).

Authority, stated explicitly (Codex R1 #5). Legacy rules are **kept** for comparability and recorded:
- First actor epoch: the epoch counter counts first sight as edge 1 (`MAPPOController.py:1236-1240`,
  pipeline `:3333-3355`), so the actor first acts on the `reroute_epoch_edges`-th observed edge
  (NYC: 5th edge; bottleneck: 2nd; Braess and two-route: 1st). Before that, the junction decision engine
  routes forced/open decisions exactly as before; the only difference is that a vehicle the engine does not
  route now continues on its shortest path instead of ending at the stub. `train_rl.py:238-241` help text is corrected.
- No explicit keep-route candidate; the initial route is not passed as `previous_actor_route` and seeds no
  reservation (same as the stub, which seeded none).
- New per-vehicle records: `first_actor_edge_index`, `pre_actor_junction_applications`,
  `completed_without_actor_decision`, insertion lane.

Probe (round 1, Braess frozen checkpoint, seeds 7000-7002, stub -> full): MAPPO 344.6 -> 339.0 s, replanner
416.9 -> 411.3 s, gap 72.3 -> 72.3 s; mean valid candidates 2.81 -> 2.78, non-shortest share 43.6% -> 42.9%;
insertion lane changes (on `in2` all 122 vehicles start in lane 1 instead of mostly lane 0). Choices do not
collapse, so the "plan beyond the current lane" alternative is not needed on Braess. Stub runs reproduce the
published values (337.6, 358.5 s). The two-route MAPPO checkpoints were trained on the stub and are retrained
per plan.md, so they were not probed.

## F2. Per-vehicle outcome contract and arrival evidence (P12, P4, R3)

One contract for every consumer, in a new module `core/vehicle_outcomes.py`. Every **intended** controlled
vehicle (from the demand, not the live list) gets exactly one final state, assigned once at run end:
- `arrived`: arrival evidence below holds;
- `arrived_via_teleport`: SUMO arrival while the vehicle was in a teleport (route ended during the jump);
  counted as arrived **and** reported separately;
- `ended_elsewhere`: SUMO arrival without destination evidence;
- `capped`: not arrived when the run stops (still driving, still teleporting, or never inserted;
  `never_inserted` is reported as a sub-count);
- `vanished`: left the simulation without an arrival and not teleporting. With the shipped configurations
  this cannot happen; it is an integrity failure (F4), not a result.

Removal guard: SUMO 1.27 emits ARRIVED for removals too (Codex R1 #1). No shipped sumocfg sets
`time-to-teleport.remove` or a removing `collision.action` (defaults: collisions teleport, jams never remove);
both run paths assert this at start-up (config + command line) and refuse to run otherwise.

In-loop arrival evidence (StrSumo and the libsumo training loop, one shared helper `RouteEndTracker`):
- subscribe `tc.VAR_ROUTE_ID`; on first sight and whenever the route ID changes, read `getRoute(vid)` and
  cache `(route_end, route_penultimate)`. Probe A (traci and libsumo): a different `setRoute` and any
  `changeTarget` create a new ID (`!a!var#1`, `#2`), an identical `setRoute` keeps it.
- refresh is also forced for every vehicle that received a decision, after decisions are applied and before
  `simulationStep` (advisor R1: the subscription result is read before the controller acts);
- track the last observed **normal** edge per vehicle (internal `:` edges ignored) and a persistent
  `teleporting` set (added on starting teleport, removed on ending teleport or arrival);
- `arrived` iff the vehicle is in `getArrivedIDList`, `route_end == destination`, and the last observed normal
  edge is `route_end` or `route_penultimate` (a short final edge crossed within one step). If it was in
  `teleporting`: `arrived_via_teleport` when `route_end == destination`. Anything else: `ended_elsewhere`.
- every arrival is processed from the arrived list directly (not via a live-set difference), so a vehicle that
  arrives while off-road is not missed (Codex R1 #2).

Tripinfo evidence (post-hoc consumers): `arrival >= 0`, `vaporized` empty, `arrivalLane` edge == destination.
Reconcile tripinfo IDs against the intended IDs: missing or duplicate controlled IDs fail the run.

Sites:
- `core/STR_SUMO.py:StrSumo.run`: uses the tracker; travel times only from `arrived` (+ via teleport);
  returns `final_state_by_vehicle` and counts; `completion_rate = arrived / intended`. The `except ValueError`
  swallow (`:261`) is replaced by: record `aborted=True`, re-raise. Callers never score an aborted run.
- Training loop (`rl_training_pipeline.py`): `_classify_terminal_outcome` uses the tracker; new outcome
  `ended_elsewhere` (penalty = `stale_disappeared_penalty`, counter `fail_ended_elsewhere`).
- Tripinfo consumers: `penetration_sweep._metrics_from_tripinfo` (and `attribution_eval.py`),
  `eval_braess_inference.py` / `_baselines` / `_ablations`, `scratch_two_route/eval_two_route.py` call
  `vehicle_outcomes.from_tripinfo(path, intended={id: dest}, cap_step=...)`.
- Reported per arm: completion and state counts; main comparison on **common completers** (vehicles `arrived`
  in every compared arm); secondary comparison charging each non-completed trip a penalty fixed in advance
  (capped: time to cap as a lower bound; ended_elsewhere: the cap time, never its short elapsed time).
  Existing fleet metrics (e.g. Braess all-road-user mean) are kept as additional columns, with the counts.

## F3. Training buffer keyed by episode and vehicle (R10)

- Stamp `episode_id` into `metadata` at the single choke point `_record_immediate_mappo_transition`
  (all 17 recording sites go through it). An unstamped transition in a training update raises.
- Two position maps, both `{vid: (buf_idx, generation, episode_id)}`: last entry of any kind (existing patch
  target) and last policy entry (for the invariant check only). Both cleared at episode start; the patch checks
  generation, episode and `buffer[buf_idx].metadata["vehicle_id"] == vid`.
- GAE groups by `(episode_id, vehicle_id)` (`mappo.py:462-487`).
- **Terminal credit semantics unchanged** (advisor and Codex R1 #3): the terminal reward still goes to the
  vehicle's last buffer entry of the same episode, whatever its kind; a policy trajectory whose last step has
  `done=False` keeps bootstrapping from its own next value. The v1 proposal to patch the last policy step is
  withdrawn: it would turn a failed-apply transition (`:4066-4082`, reward -6) into a positive one, drop
  rewards between epoch close and arrival, and change credit relative to every checkpoint.
  Known legacy inconsistencies kept and disclosed, not changed: the patch path clips the combined reward to
  ±20 (`:1795-1801`) while trace finalisation does not; terminal paths with a pending forced decision or an
  open decision with `selection=None` (`:1916-1932`, `:4237-4250`) close only critic-only targets.
- Teleport is not an end state (advisor R1): a vehicle becomes terminal only when it is in the arrived list or
  the run ends; leaving the live list while in `teleporting` keeps all state. Pending decisions of a
  teleporting vehicle are not aged or timed out while it is off-road; on reinsertion the normal edge-change
  path resolves them (route mismatch if the reinsertion edge differs). At the run end every intended vehicle not
  finalized gets `capped` and the timeout penalty, including teleporting and never-inserted ones (the current
  cap loop sees only live vehicles, `:4405-4409`).
- Outcome bookkeeping (`final_outcome_by_vehicle`) counts each intended vehicle once, independently of
  terminal transitions.
- Pre-update invariant check: every transition has an episode stamp; no patch crossed an episode; each
  `(episode, vehicle)` policy group is contiguous in time order.
- Tests (plan.md R10): two consecutive episodes with reused IDs and a retained buffer, containing a route
  decision followed by a critic-only decision, and an arrival with no decision; perturbing episode-2 rewards
  must leave episode-1 **raw** advantages (before batch normalisation) unchanged; the patch never targets
  an episode-1 entry from episode 2.

## F4. Controller integrity: hard failures and a degraded flag (Phase 2 subset)

Both reviewers showed the v1 ratio checks pass a do-nothing controller. v2 separates exact invariants
(hard failure) from coverage shares (reported, with a degraded flag), and counts executed routes, not
invocations.

Counters (StrSumo, arm-independent, per vehicle and total): `decision_requests` (vehicle passed to
`make_decisions`), `decisions_returned`, `apply_attempts`, `apply_success`, `apply_failures` for StrSumo's
own `setRoute`/`setVia`/`changeTarget`, `route_replacements` (route-ID changes after first sight), the driven
edge sequence (from last-observed normal edges), and `kept_initial_route` = driven edges equal the initial
route (route-ID changes are not used for this: Dijkstra reapplies the same path in pieces).
Independent eligible-fork marker: a visit to an edge with at least two outgoing edges from which the
destination is reachable (reverse reachability per destination, cached).

MAPPO counters (controller and training route actor): per decision the raw actor choice (filtered and
original index), overrides (`force_index0`, Layer A), valid-candidate count, distinct first edges, requested
route, apply result, confirmation (`route_replacements` changed, or route already identical = reaffirm),
and the reason when an epoch boundary at an eligible fork produced no applied route
(`no_feasible_candidates`, `apply_failure`, `ownership`). Junction-engine applications get their own
attempt/failure counters (failures are currently hidden in `distance_overrides`, `MAPPOController.py:1172-1181`).
Dijkstra: count decisions and sensor fallbacks to length (`DijkstraController.py:26-32`).

Hard failures (raise; the run is not scored, cached or ranked):
- simulator abort; `vanished` vehicles; missing or duplicate intended IDs;
- any arm: `decision_requests > 0` and `decisions_returned == 0`; `apply_failures / apply_attempts > 2%`;
- dynamic and static Dijkstra arms (both actively apply paths): `decisions_returned / decision_requests < 0.99`;
  dynamic arm: sensor fallbacks `> 1%` of reads;
- MAPPO arms: an epoch boundary at an eligible fork with no applied route and no recorded reason (must be 0);
  `actor_applied_epochs == 0`; `multi_candidate_applied_epochs == 0` on a map that has eligible forks.
Degraded flag (reported in every artifact row; selection ranks degraded candidates after clean ones;
evaluation keeps the row): MAPPO share of eligible-fork epoch boundaries with an applied actor route, share
with at least two valid candidates, share overridden. Floors per map from a calibration run of the frozen
production checkpoint under F1 (stored in one config file with the calibration run ID), not a fixed 50%.
A true no-control arm (fixed initial routes) is labelled as such and exempt.

Where checked: every evaluation episode, frozen checkpoint selection (before baseline caching and ranking),
and training rollouts (logged per episode, never raised there).

Negative tests, all with full initial routes in place so the run completes:
1. MAPPO `make_decisions` returns `{}` -> hard failure; 2. `setRoute` raises for controlled vehicles -> hard
failure; 3. candidate generator returns `[]` -> hard failure (reason recorded but zero applied epochs);
4. actor runs but the generator returns one candidate only -> hard failure (`multi_candidate_applied_epochs == 0`);
5. Dijkstra controller returns `{}` -> hard failure; 6. eligible fork skipped without reason -> hard failure.
Positive tests: vehicles that end elsewhere or reach the cap are kept and accounted for; a map where most
vehicles never reach an eligible fork is not failed.

## F5. Reservation setting through to selection and deployment (P17)

The pipeline keeps the constructor flag as `self.route_reservations` (today it lives only in
`_reservation_field.enabled`). Frozen selection passes `route_reservations=self.route_reservations` to both the
greedy and the stochastic policy. `detour_throttle` is **not** touched (the stochastic diagnostic turns it off on
purpose; greedy stays on). The flag goes into the checkpoint `.meta.json`; evaluation scripts read it from the
meta when present and print it. Test: with reservations off, zero bookings in training, selection and deployment.

## F6. Record what was chosen and what executed (P19)

Each candidate carries `orig_index` and `is_structural_shortest` (equals the generator's structural shortest
path for that call). Per decision: raw choice, override, requested route, apply result, confirmed route,
observed next edge; metrics `route_choice_structural_shortest`, `route_structural_shortest_infeasible`, and
executed-route attribution only from confirmed commitments. `force_index0` is labelled "first feasible candidate".
Legacy baselines kept and disclosed (Codex R1 #9): ETA deltas and relief are computed against the unfiltered
structural shortest (`route_candidate_generator.py:163-178`, `:523-538`), the congestion gate in the reward against
`feasible_candidates[0]` (`rl_training_pipeline.py:542-570`), and Layer A exempts filtered index 0
(`coordination_throttle.py:101-113`). Changing these would change training; the new counters measure how often
the structural shortest is infeasible, which sizes the issue. Regression test: structural shortest filtered out.

## F7. Guards and isolation for the NYC retrain (R3, R7, R8, R9, D1, D4)

- R9: `episode_completed_normally` flag at the end of the try body. Step-cap finalisation stays on the normal
  path. On an abnormal end the `finally` block only cleans up, truncates the buffer to its length at episode
  start, skips update / metrics row / selection / save, and re-raises.
- R7: frozen selection passes `--seed <eval_seed>`; Python, NumPy and Torch RNG states are saved before
  selection and restored after (policy construction draws from the training RNG, `mappo.py:683-695`).
- R8: `attribution_eval.py` and `penetration_sweep.py` exit non-zero on any worker error and print missing cells.
- Run isolation: `train_rl.py --run-dir` (default `configurations/model/runs/<timestamp>_<tag>/`) derives the
  model, best model, frozen candidate, metrics CSVs and logs from it; explicit paths still override. Every
  evaluated candidate is kept (`candidates/ep<N>.pt`) with its per-seed scores, ranking key and the ranking order
  actually used (p90 before mean, `rl_training_pipeline.py:2366-2388`). The checkpoint meta stores the full
  invocation and effective settings (reward mode and scale, epoch edges, episodes, seeds, spawn, reservations,
  device, hash seed, torch seed, git commit). Atomic writes (temp file + `os.replace`) for checkpoints and meta.

## NYC retrain protocol (after the fixes land)

- Recipe recovered from the r3 checkpoint config and the paper table (`architecture.tex:60-80`, `:174`):
  `train_rl.py` defaults (actor lr 3e-4, critic lr 1e-3, gamma 0.995, lambda 0.95, clip 0.05, entropy 0.15 -> 0.05,
  4 epochs, minibatch 512, min transitions 2048, target KL 0.015, hidden (256,128), difference reward kappa 0.30,
  5-edge epochs, reservations on), 300 episodes, spawn 0.5, 450 controlled + 150 background, pattern 2.
  The paper table's NYC entropy "0.15 -> 0.10" is wrong for r3 (P6); 0.05 is used.
- Selection: eval every 10 episodes (the training figure has 30 evenly spaced points), seeds 6000-6008 even,
  spawn 0.5, `--eval-stochastic-samples 0` (r3 meta records 0), greedy, p90-before-mean ranking (as r3).
- Determinism: `PYTHONHASHSEED=0`, CPU (`CUDA_VISIBLE_DEVICES=""`, as `run_deterministic.sh`), recorded
  `--torch-seed`, training episode SUMO seeds recorded per episode.
- Note for the paper: r3 shows `update_steps = 219` at episode 259; one update per call with the buffer cleared
  (`mappo.py:645-647`), so about 40 of 260 episodes carried their buffer into the next. r3 was R10-exposed.
- Evaluation of the new checkpoint: `attribution_eval.py` on the carried 20 scenarios x 5 repeats, all arms,
  F2 outcome contract, **one-sided** paired Wilcoxon (author decision 2026-12-19, Q4), direction fixed in
  advance per comparison (the named controller has the lower travel time), with effect size and CI.

## v3 amendments (after round 2; these override F1-F7 above where they differ)

**A1. Arrival rule simplified (advisor R2 #2, Codex R2 #3, #4, #10).** With the removal guard asserted, every
entry in SUMO's arrived list reached the end of its route (normally, or by a teleport arrival). So:
`arrived` iff arrived-list member and tracked `route_end == destination`; teleport arrival (in `teleporting`,
or tripinfo `vaporized="teleport"`) -> `arrived_via_teleport`, counted as arrived and flagged. The last-normal-edge
test becomes a reported cross-check only. `route_end` is seeded from the demand roster so a vehicle that is never
observed still classifies. Any other `vaporized` value is an integrity failure. Every harness writes
`--tripinfo-output.write-unfinished` **and** `--tripinfo-output.write-undeparted`; an intended ID absent from
tripinfo is `never_inserted` only if its scheduled departure is after the last simulated step, otherwise the
run fails. Clocks: scheduled departure is immutable (`scheduled_depart` kept separately; StrSumo's legacy overwrite
of `start_time` on first sight stays for the actor's observation, disclosed); the primary outcome time is
scheduled departure -> arrival (`duration + departDelay`, as Braess and two-route already use), duration alone is
reported too; the cap instant is the last simulated step and is recorded (StrSumo runs to step 4001, training to
4000: disclosed). Gate before the retrain: on one NYC cell and one Braess seed with tripinfo on, the live tracker
and tripinfo agree per vehicle on both backends; forced teleports (low `--time-to-teleport`, real SUMO) cover
reinsertion, arrival while off-road, and open at the cap.

**A2. Integrity (advisor R2 #3, Codex R2 #1, #7, #8).** MAPPO applies routes itself and returns `{}`; StrSumo's
returned/applied counts are not used for MAPPO. Only zero-count invariants raise:
simulator abort; `vanished`; missing or duplicate intended IDs; any non-teleport `vaporized`;
MAPPO: `epoch_boundaries > 0` and (`candidate_epochs == 0` or `multi_candidate_epochs == 0` or
`actor_applied_epochs == 0`); Dijkstra (both weight modes): `decision_requests > 0` and `decisions_returned == 0`;
Dijkstra travel-time mode: zero successful dynamic weight reads. The 2% / 0.99 / 1% ratio limits of v2 are dropped
until a calibration run measures them. Everything else is reported per run (degraded flag included) and is **not**
a selection rule (r3 had none). "Opportunity" is counted on the same visits as the decision (epoch boundary reached,
number of lane-feasible non-cycling first edges, number of valid candidates, distinct first edges, applied or not
and why), including the branches that `continue` before the epoch block (pending, observe, missing snapshot).
Negative tests updated: (1) actor never applies -> fail; (2) setRoute raises -> fail (zero applied);
(3) generator returns `[]` -> fail; (4) generator returns one candidate -> fail; (5) Dijkstra returns `{}` -> fail;
(6) Dijkstra replaced by "return the destination" (no weight reads) in travel-time mode -> fail.
Positive tests with the real MAPPO and Dijkstra interfaces must pass.

**A3. Execution evidence (Codex R2 #9).** Subscribe `tc.VAR_ROUTE_INDEX`; with the cached route tuple, the
traversed edges are reconstructed exactly (every index between two observations on the same route), including
short edges and the destination edge. Executed-route attribution compares a commitment with the edges traversed
until it is replaced, the vehicle arrives, or it teleports; superseded suffixes are recorded separately.
Report-only.

**A4. Terminal credit (Codex R2 #5).** Unchanged semantics, plus one eligibility rule: a buffer entry flagged
`apply_failed` (`rl_training_pipeline.py:4066-4082`) never receives a terminal reward; if it is the vehicle's last
entry the terminal reward is not assigned and `terminal_credit_unassigned` is counted (with the stub, such a vehicle
would have ended at the stub and been credited, i.e. P12 inside training). The record of where each terminal reward
went is kept per vehicle. Correction to v2: an open decision with `selection=None` records no transition at all.

**A5. Teleports (advisor R2 #1, Codex R2 #6). Named reward change.** A teleport start is a non-terminal event:
the vehicle's open pending decision and open actor trace are closed at that moment through the existing
non-terminal recording path with reward = accumulated + `teleport_penalty` (counter `fail_teleport` kept), `done=False`,
next state from the last snapshot, discount by elapsed steps; they are removed from `pending_decisions`, so no
off-road commitment enters coordination. The penalty is applied once per teleport start (legacy applied it once as a
terminal). On reinsertion the vehicle starts a fresh epoch as at first sight. An arrival while off-road or after a
teleport goes through A1 and keeps the legacy -8 teleport-assisted penalty. Open at the cap -> `capped`, timeout penalty.

**A6. Separate commits with exact targets (advisor R2 #4).**
1. Instrumentation and outcome contract only (A1 report path, A2, A3, F6 records, removal guard, ValueError re-raise):
   stub-protocol Braess trip files for 7000-7002 identical to the probe-B stub files (337.6, 358.5, 337.7 for MAPPO)
   apart from the added undeparted entries.
2. F3 keying + R9 + F5 + run isolation: a short training run whose buffer empties every episode gives identical
   metrics and weights before and after.
3. F1: probe-B full-route values reproduce (MAPPO 329.6, 344.3, 343.0).
4. Expected behaviour changes, each in its own commit: training arrival rule + A4; A5 teleports; RNG save/restore
   and per-episode training SUMO seed.
R10 acceptance: rerun the run 13 and run 14 scripts on the fixed code; expect 0 cross-episode patches and 0 chained groups.

**A7. Evaluation isolation and statistics (Codex R2 #2, #13).** `attribution_eval.py` requires an explicit
`--model` and a fresh `--out-dir` (refuses a non-empty one); every row and trip file records the checkpoint SHA-256,
demand hashes and a protocol version, and resume accepts only rows matching all of them. Per-vehicle outcomes are
written per (scenario, repeat, arm). A new analysis script averages repeats within a scenario, builds the common-
completer set per contrast, and runs the pre-specified **one-sided** paired Wilcoxon over the 20 scenarios for the
primary contrasts (MAPPO < replanner, MAPPO < static, replanner < static) and secondary ones (MAPPO < untrained,
MAPPO < first-feasible), reporting raw and Holm-adjusted p, effect size and a scenario-bootstrap 95% CI. Missing
scipy is an error. Whether the paper uses raw or Holm-adjusted p is left to the author (not covered by the Q4 answer).
F5 precedence: explicit ablation flag > checkpoint meta > default, printed.

**A8. Training randomness and isolation (Codex R2 #11, #12; advisor R2).** Each training episode passes an explicit
SUMO `--seed` derived from its demand seed; both are recorded. Torch seed 0 and `torch.set_num_threads(1)` are
recorded for the NYC run. `randomTrips.py` checks the duarouter exit codes. The retrain runs from its own `git
worktree` checkout (route files, trips and runtime sumocfg are still shared paths within one checkout), and nothing
else runs in that checkout meanwhile.

**A9. Recipe status (advisor R2).** No launch line for r3 exists (bulk commit `9185f64`, no script, no log). Known
from the checkpoint and its meta: learner settings, entropy 0.15 -> 0.05, selection seeds 6000-6008 even, spawn 0.5,
stochastic samples 0 (non-default, so the launch was not all defaults). Assumed defaults, marked unknown in the
paper: reward mode (difference, as the paper states), kappa 0.30, epoch edges 5, route balance on, skip-forced off,
eval cadence (10, from the figure). The final r3 checkpoint has 254 updates over 300 episodes.

**Declined, with reason.** Codex R2 #10 asked to make the actor's elapsed-time observation use scheduled
departure in deployment: that changes the inputs of the frozen Braess and bottleneck checkpoints; kept and disclosed.
Codex R2 #8's waypoint verification for Dijkstra is reduced to reporting the computed path, local target and fallback
reason, plus the zero-read hard failure; full waypoint checking is deferred to the release work (Phase 1/2).

**Gates that block only the two-route retrain (advisor R2):** an AV inserted on `ROUTE0` must be able to execute
`ROUTE1` (pin a controller to it and count driven routes).

## Review log

| Round | Reviewer | Findings | Changes |
|---|---|---|---|
| 1 | Advisor | F1 changes lane/action set (probe it); F4 passes do-nothing controllers; F3 keep bootstrap, teleport terminal only on arrival/run end, add R10 tests; F2 needs shared helper, post-decision refresh, probe route-ID semantics, ValueError swallow; F5 only reservations; R9 cap finalisation and buffer truncation; r3 update count; ask test convention | All accepted. Probes A and B run. Test convention asked: one-sided |
| 1 | Codex | 1 critical, 12 high, 1 medium: removals reported as arrivals; off-road arrivals missed; policy-step patch corrupts credit; terminal paths bypass patch; initial authority unspecified; MAPPO and Dijkstra integrity pass do-nothing; executed route not proven; F6 mixed baselines; destination filter missing in Braess/two-route consumers; F5 attributes do not exist; partial sims scored; eval RNG coupled to training; run isolation incomplete | All 14 checked against code and accepted; #3 and #4 resolved by keeping legacy credit semantics; #9 by keeping and disclosing legacy baselines |

## Probe results (round 1, throwaway copy of `6fd185c`)

- A. Route ID (traci and libsumo, SUMO 1.27): identical `setRoute` keeps `!a`; a different `setRoute` gives
  `!a!var#1`; `changeTarget` to the same destination gives `!a!var#2`; `changeTarget` on a stub builds the full route.
- B. Braess, see F1.
| 2 | Advisor | teleport penalty silently dropped; last-edge test rejects real arrivals; F4 limits uncalibrated and MAPPO returns `{}`; no enforcement of "no algorithm change"; recipe partly assumed; worktree isolation; record test convention; two-route ROUTE1 executability | All accepted (A1, A2, A5, A6, A8, A9); test convention recorded in plan.md Q4 and memory |
| 2 | Codex | 2 critical, 11 high: MAPPO fails F4; NYC eval reuses 500 old rows; tripinfo vs live disagree on teleport arrivals; never-inserted vs missing IDs; failed apply can still earn arrival credit; frozen teleport pending leaks into coordination; fork marker; Dijkstra substitutes; execution not proven; mixed clocks; training SUMO RNG; shared demand files; statistics not reproducible | 11 accepted (A1-A8), 2 partly declined (see Declined). Loop ends at its 2-round cap |

## Implementation log (2026-12-19)

Code bundle for the NYC retrain: `tmp_review_2026-12/stages/bundle_2026-12-19/` (tracked patch
against `6fd185c` plus a tar of the new files; `SHA256SUMS`). The retrain worktree
`../STR-nyc-retrain-2026-12-19` was built from that bundle and compared byte for byte with the
main tree before launch. `.pyc` files are excluded (they are tracked but are build output).

Stage targets and what was run (all in throwaway copies, never in the main tree):

| Stage | Target | Result |
|---|---|---|
| 1 instrumentation | Braess stub-protocol tripinfo identical to pre-change | identical (all `<tripinfo>` lines) |
| 2 F3 keying, R9, F5, run dir | short Braess training with the buffer emptied every episode: identical metrics and weights | episode CSV, frozen CSV and weights identical (3 episodes, torch seed 0) |
| 3 F1 | Braess MAPPO 329.6 / 344.3 / 343.0 with generator-built full routes | identical tripinfo to probe B full-route files, both arms, 3 seeds |
| 3 F1 two-route gate | AV inserted on ROUTE0 can execute ROUTE1 | 10/10 switched, route 311 m, no teleport |
| 4 behaviour | training loop with tracker, A4, A5, cap loop, seeds | Braess and NYC smoke runs complete; see forced-branch run |
| R10 retained buffer | buffer kept across episodes, no cross-episode patch | Braess, min transitions 5000: update over 3 buffered episodes, 240 IDs repeated, invariant and patch-target checks passed |
| R9 | crash mid-episode in an eval-due episode changes nothing | run folder, weights, `update_steps` unchanged; buffer back to the episode-start length (1863) |
| forced branches | cap with open teleport and never-inserted, ended elsewhere, apply failure | 232 capped (4 teleporting, 67 never inserted), 1 ended elsewhere, A4 credit withheld once after 194 injected failures, 0 vanished |
| F1 demand | every training and selection seed of the retrain gives valid routes | seeds 0-299 and 6000-6008 at the retrain configuration (pattern 2, 450 + 150): all routes end at the destination, connected, passenger-allowed, load in SUMO |
| Stage 5 eval guard | guarded Braess eval path unchanged | seed 7000, both arms: identical tripinfo |

Tests: 76 pass; the 2 failures are the known baseline failures
(`test_coordination_throttle::test_saturated_alt_vetoed_when_network_saturated`,
`test_mappo::test_route_epoch_step_reward_accumulates_elapsed_time`). New:
`test/test_fix_design_2026_12.py` (R10 GAE keying fails on the old code, integrity negatives, Holm,
test direction) and `test/test_controller_integrity_real_sumo.py` (a real do-nothing controller
completes 100% on full routes and fails the integrity check; real Dijkstra passes; a forced
teleport is accounted for).

Notes from implementation:
- `terminal_credit_no_entry` counts arrivals with no open trace, no pending decision and no
  buffered transition: vehicles too short to reach an actor epoch. Not an error.
- `teleport_penalty_unassigned` counts off-road teleports before a vehicle's first transition.
- The selection score key orders p90 before mean (as the code always did); AGENTS.md lists mean
  first and is out of date.
- Real SUMO teleport semantics (probe C, traci and libsumo identical): a vehicle off-road in a
  teleport is not in `getIDList`; start and end in the same step is an on-road jump; an arrival
  while off-road is reported in the arrived list and tripinfo marks `vaporized="teleport"` only
  for arrivals that happen at the end of a teleport.
- Undeparted vehicles in tripinfo (`write-undeparted`) have duration 0 and departDelay equal to
  the wait until the end, so duration + departDelay charges them scheduled departure to cap.
- `scratch_two_route/train_two_route.py` replaces `traci` with libsumo at import; tests must not
  import it.
- Implementation review by Codex did not run (workspace out of credits); both design rounds did.
  The advisor reviewed the implementation and its blocking items were closed as listed above.

## NYC retrain and evaluation (2026-12-19)

Run folder: `/home/anh/Code/STR/STR-nyc-retrain-2026-12-19/runs/nyc_retrain_2026-12-19/`
(worktree at 6fd185c plus bundle 1 for training; eval-side files synced from the main tree
afterwards, hashes in `PROVENANCE_eval.json`, code archived in
`tmp_review_2026-12/stages/bundle2_2026-12-19_eval/`).

Training (300 episodes, PYTHONHASHSEED=0, CPU, torch seed 0, 1 thread):
- 100% completion every episode; ended_elsewhere 0; arrival cross-check mismatches 0;
  terminal_credit_unassigned 0; 58 episodes kept a buffer across an update, handled by the
  R10 keying.
- Selection: every 10 episodes on seeds 6000-6008 (even), 0.5 s. Greedy mean wanders
  336-356 s around static Dijkstra 354.9 s with no trend; median approx. KL 0.0022.
  Selected episode 289 (score_key p90 633.6, mean 336.3).
- Zero actor decisions in SIX episodes (corrected after Codex impl review round 1; the first
  pass found four): 88, 159, 204, 212 (destination 36806659) and 160, 239 (destination
  1041018377#0, immediately downstream on the same isolated corridor). A probe (scratch copy,
  seed 88) shows 252 controlled vehicles inserted ON the destination edge and 198 on the edge just
  upstream (one forced decision), so no route decision exists; 160 and 239 have 665 and 687
  forced critic-only transitions and terminal_credit_no_entry 0. Degenerate pattern-2 demand from
  the generator, not an accounting bug. Their critic-only transitions entered later updates
  (they train the critic, not the actor); episodes 159 and 239 were followed by a selection
  evaluation without a fresh update, and neither checkpoint was selected.
- terminal_credit_no_entry otherwise: median 10 per episode (vehicles that arrive before any
  decision).
- None of the 20 test scenarios uses either destination. Minimum actor epochs per run in the
  test evaluation: 973 for deployed MAPPO (seed 4018), 560 over all MAPPO arms (mappo_index0,
  seed 4012).

Evaluation (attribution_eval.py, 20 scenarios x 5 repeats x 6 arms, 600/600 cells, reservations
on from checkpoint meta). analyze_attribution.py, penalized version (identical to
common-completers except for the untrained arm), one-sided Wilcoxon, Holm over 6:

| comparison | mean diff (s) | 95% CI | named faster | p_holm |
|---|---|---|---|---|
| MAPPO vs static | -67.1 | [-118.6, -25.9] | 14/20 | 0.018 |
| MAPPO vs replanner | +27.2 | [-13.4, +83.9] | 10/20 | 0.985 |
| replanner vs static | -94.3 | [-191.4, -27.0] | 15/20 | 0.018 |
| MAPPO vs first feasible | -68.8 | [-122.3, -24.7] | 14/20 | 0.018 |
| MAPPO vs untrained | -67.8 | [-118.4, -28.3] | 16/20 | 0.006 |
| Layer A on vs off | +17.7 | [+3.6, +38.0] | 4/20 | 0.988 |

Per-arm penalized means: static 605.9, replanner 511.6, index0 607.6, untrained 606.6
(24 of 45,000 trips capped), MAPPO-off 521.1, MAPPO 538.8. Untested follow-up: MAPPO-off vs
replanner +9.5 s (10/20).

Notes: `route_choice_nonzero_rate` counts filtered index != 0, not "not structural
shortest"; the paper no longer reports it. `make_nyc_training_figure.py` now takes
`--run-dir` and refuses to overwrite without `--force`; the paper dropped the NYC training
figure (Images/nyc_training.pdf is left as it was, unused).

## Codex implementation review, round 1 (2026-12-19) and resolutions

Review of e758d4b against 6fd185c; full text in `tmp_review_2026-12/codex_impl/out_r1.txt`.
Codex confirmed: the NYC comparison (600 cells, demand hashes, paired seeds, reservation
setting), the generated table, the one-sided Holm statistics, the selected episode, R9, R10
keying in this run, the A4 exclusion and CPU RNG restoration. Findings and what was done:

1. Teleport starts escaping the A5 penalty (high). Confirmed: only off-road teleports were
   handled; same-step jumps got no penalty and kept their pending decision. Fixed: every
   controlled teleport start that is not an arrival in the same step is handled once
   (`onroad_teleport_jumps` counted next to `offroad_teleports`); `fail_teleport` in the CSV now
   reports the A5 counter. Smoke: 10 teleported vehicles -> 10 events (2 off-road, 8 jumps).
   The -40 penalty is clipped to -20 by the reward clip (also before the fixes); the paper now
   says -20. **The retrained NYC checkpoint was trained before this fix**: it charged only
   off-road teleports (595 over 300 episodes; about 2,100 teleported vehicle-episodes).
2. Integrity gate accepting all-failed applications and missing subclasses (high). Fixed:
   all-failed harness applications fail Dijkstra, assigned-route and MAPPO arms;
   `arm_kind_for` follows the class hierarchy (Toll/Resv-Dijkstra -> travel-time Dijkstra, split
   policies -> assigned_route) and honours `integrity_arm_kind`.
3. MAPPO gate rejecting valid short demand (high). Fixed: opportunity is measured from the
   driven edges (`vehicles_with_choice_opportunity`: two distinct edges before the destination);
   no epoch is a failure only if some vehicle had an opportunity; single-candidate epochs are a
   note.
4. Inference keeping teleport-interrupted commitments (high). Fixed: `StrSumo` calls
   `on_teleport_start` for controlled teleports that do not arrive in the same step;
   `MAPPOPolicy.on_teleport_start` clears pending, ownership and epoch state (non-terminal).
   Not active in the NYC evaluation already run.
5. Penetration sweep reusing pre-fix rows (high; not used by the paper). Fixed: rows carry
   `outcome_protocol` and `model_sha256`; a results file with any other row is refused; runs
   pass `check_controller_integrity` and refuse ended-elsewhere vehicles.
6. Failed route refresh keeping stale destination credit (high). Fixed: a failed re-read marks
   the route uncertain; such an arrival counts only with direct evidence (last normal edge is the
   destination). Initial route ends are seeded from the running simulation's route files in
   both `StrSumo` and training, so an arrival never observed live is classified correctly.
7. Fleet scripts scoring unreconciled tripinfo (medium). Fixed: `guard_fleet_eval_run` takes
   the tripinfo path and intended roster, requires per-vehicle parity with live outcomes and no
   ended-elsewhere trip; Braess and two-route parsers reject duplicate IDs; Braess inference
   rows export the outcome columns.
8. Timeout counting and selection clock (medium). Fixed: StrSumo's timeout/unfinished counts
   come from the final outcomes (capped = still driving, off-road, on the final edge or never
   inserted). Selection still ranks the first-sight clock; the paper now compares selection and
   test static means on that clock (355 vs 565 s).
9. Zero-actor episodes (medium). Corrected above: six episodes, test minimum 973 epochs.
10. attribution_eval resume (medium). Fixed: resume needs the manifest, drops vehicle rows of
    cells without a complete summary row and truncated lines, refuses rows from another
    checkpoint, and renames a stale FAILED_CELLS.json once every cell is present.
11. Analysis provenance (medium). Fixed: `PROVENANCE_analysis.json` in the run folder (script,
    input and output hashes, versions; table hash equals the paper's rows file); reproduce
    README documents the current NYC commands.
12. Paper overstatement (medium). Fixed: attribution limited to this stack and one random
    initialization; guard reported as a failed prespecified test (Holm p=0.99) plus a
    descriptive, unadjusted interval; the KL-versus-target inference removed (also in
    limitations); static Dijkstra described as replanning with fixed length weights; NYC solver
    convergence described as unestablished.
13. duarouter failures and background count (medium). Fixed: the vendored randomTrips.py exits
    non-zero when duarouter fails, and the generator deletes the old route file first; the
    paper says about 150 background vehicles (142-149 after routing).

Tests: `test/test_impl_review_round1.py` (new), two real-SUMO tests added; full suite 88 passed,
2 known failures.

## Codex implementation review, round 2 (2026-12-19) and resolutions

Verdict: needs-attention. Round-1 items 2, 8, 9 and 11 closed; the rest partly closed. Codex:
the historical NYC comparison stands with disclosure; results for the revised teleport reward
need a retrain.

| # | Finding | Resolution |
|---|---|---|
| 1 | Teleport fallback re-clipped an accumulated reward (−45 could rise to −20) | Penalty added unclipped to the recorded transition; no re-clip |
| 2 | Interrupted transitions bootstrapped from the pre-teleport state; discount from `last_credit_step` | Discount now from `decision_step` (as at every other call site). The bootstrap target is **open**: cutting the trajectory (`done=True`) was implemented and reverted, because the NYC selection window has undiscounted returns of −85 to −1,138 per vehicle (about −0.5 per simulated second in congestion), so a congested continuation is worth far less than the −20 penalty and a cut would reward being teleported. Kept non-terminal with the pre-jump bootstrap as a documented approximation; the proper fix (defer the bootstrap to the first post-jump observation, truncate at episode end) needs a design decision before any retrain. `teleport_protocol` = `teleport-start-nonterminal-v2` |
| 3 | Two-edge opportunity rule rejected corridor demand and admitted inactive controllers | `RouteEndTracker.choice_opportunities(successors)`: a vehicle counts only if seen on an edge with two or more successors that still reach its destination. Computed in `StrSumo` from `connection_info`. Selection on seeds 88, 160 and 239 now passes the gate |
| 4 | Failed first observation then reroute could earn completion from the seeded end; unobserved arrivals counted as never inserted | `StrSumo` and the training loop skip control of an unobserved vehicle (`control_skipped_unobserved`); `arrived_unobserved` keeps such a vehicle out of `never_inserted` |
| 5 | Paper and README describe a reward the NYC checkpoint never used | Protocol versions bumped (`teleport-start-nonterminal-v2`, `outcomes-v2-2026-12-19`, `attribution-eval-v3-2026-12-19`); architecture.tex states that the single NYC run charged only off-road teleports and that its evaluation predates the commitment-release fix; README pins the published run to `e758d4b` and states file by file how its training and evaluation sources compare; architecture.tex discloses the 8-point cut for an arrival after a teleport |
| 6 | Fleet parity covered only controlled vehicles; no `scheduled_depart`; bottleneck harness bypassed the guard | `StrSumo` exports `demand_roster` (every vehicle and trip in the route files, None if flows) and `scheduled_depart_by_vehicle`; the guard requires every vehicle departing before the end in tripinfo exactly once, none removed. `scratch_braess/eval_bottleneck_baselines.py` calls the guard and writes undeparted vehicles; its split policy declares `integrity_arm_kind = "assigned_route"` |
| 7 | Resume accepted incomplete or duplicate vehicle groups; manifest ignored dirty code; files rewritten before the manifest check | A cell survives resume only with exactly one summary row and exactly the expected vehicle IDs; `code_sources_sha256` over the eval, `core/` and `controller/` sources; the manifest (minus demand) is checked before `prepare_scenario` writes |
| 8 | Sweep `--phase run` used stale legacy route files | A cell refuses to run unless every controlled vehicle's initial route ends at its destination |
| 9 | Non-terminal cleanup dropped lifetime telemetry; reservations survive a teleport | `_edges_observed` is kept on non-terminal cleanup. Reservations: Layer B bookings are aggregate edge weights that decay (0.85 per step); documented, not retracted (same in training) |
| 10 | Seeding omitted flows and additional files; cwd tried first | `route_files_of_sumo` refuses an ambiguous relative path (both config-relative and cwd copies exist and differ); `initial_route_unseeded` counter in the summary; the demand roster is None when flows are present |
| 11 | Paper wording | Heading "The Policy Does Not Beat Replanning"; "a random actor initialization (one per scenario) … within 2 s"; "as on the grid" removed; detour-refund sentence now matches the code (relief bonus above a threshold, 60% refund of estimated extra time cost, other detours penalized); NYC added to single-run evidence |
| 12 | Shared `trips.trips.xml` | randomTrips writes `<route file>.trips.xml`; generated vehicles are identical (checked on two seeds; only the header comment differs) |

Checks: 93 tests pass (2 known failures); 2-episode NYC training smoke with selection seeds
88, 160, 239 and 6000, rc 0; one-scenario attribution smoke (seed 4018), rc 0. Dijkstra,
replanner, MAPPO-off and MAPPO reproduce the published cells to the millisecond. The index0
and untrained arms differ (390.7 to 379.8 s, 403.1 to 405.2 s): those runs had 10 and 2
teleport interruptions, which now reset the vehicle's epoch (deployed MAPPO had 0). Unobserved
skips and route-refresh failures were 0; 445 of 450 vehicles had a choice opportunity.

### Full evaluation of the published checkpoint on current code (2026-12-19)

All 600 cells of the published NYC checkpoint, rerun with the post-round-2 code
(`attribution-eval-v3`) in a scratch copy; outputs saved to `tmp_review_2026-12/head_eval_2026-12-19/`.
Static Dijkstra (605.9 s) and the replanner (511.6 s) reproduce exactly. The MAPPO arms move
because teleport interruptions now reset epochs: deployed MAPPO 538.8 → 535.3 s, MAPPO-off 521.1 → 527.1,
index0 607.6 → 597.9, untrained 606.6 → 591.6.

| Comparison (one-sided, Holm) | Published | Current code |
|---|---|---|
| MAPPO vs static | −67.1 s, 14/20, p .018 | −70.6 s, 14/20, p .021 |
| MAPPO vs replanner | +27.2 s, 10/20, p .985 | +23.7 s, 10/20, p 1.00 |
| Trained vs index0 | −68.8 s, p .018 | −62.6 s, p .021 |
| Trained vs untrained | −67.8 s, p .006 | −56.2 s, p .009 |
| Guard on vs off | +17.7 s, CI [3.6, 38.0] | +8.2 s, CI [−25.2, 40.3] |

All conclusions survive. The guard's descriptive cost does not hold up, and "within 2 s of static"
holds only for the published harness. discussion.tex now reports the rerun in one sentence.

## Round 3 design (2026-12-19): deferred teleport bootstrap, terminal patch, NYC retrain v2

Status: BLOCKED, not implemented (revision 3 after advisor reviews 1-2 and Codex design reviews
1-2, both needs-attention). Awaiting the user's choice of scope; see "Codex design review 2" at
the end of this section. The user approved both open decisions (implement the deferred bootstrap;
retrain NYC).

### Facts this design rests on (checked in code and by instrumented runs)

- Loop order per step: observe live vehicles (tracker, `step_snapshots`), decide, then
  `simulation_step()`, then arrivals, teleport starts (`_handle_offroad_teleport_start`) and
  the terminal set. A post-teleport observation is first available in the observation phase
  of a later iteration (the next one for a same-step jump).
- Off-road vehicles are not in `getIDList`: no dense reward accrues while off-road, although
  tripinfo duration counts that time.
- Two transition kinds per vehicle in route-epoch mode (NYC): the route trace (the policy
  trajectory; step-based time cost via `_accumulate_route_epoch_step_reward`, fields
  `route_last_credit_step`, `route_elapsed_steps`, used as its discount) and junction pending
  decisions (forced ones recorded `critic_only`, solo in GAE; heuristic ones carry no MAPPO
  trace and are not recordable; time cost via `pending.last_credit_step`).
- `_handle_offroad_teleport_start` today closes the open pending and trace immediately with
  `done=False` and `next_state` from the last pre-teleport snapshot.
- Terminal credit paths, measured on 3 instrumented NYC training episodes (scratch copy):
  arrivals with an open trace (84-94%) get the outcome reward through the trace, unclipped;
  arrivals without one (6-13%: 35, 57, 27 per episode) patch the last recorded transition with
  `t.reward = _clip_reward(t.reward + reward)`, which clipped 112 of 119, losing 21-32 reward
  units each; arrivals with an open pending: 0. The rest had no transition at all.
- Reward clip: per-step [-20, +20]; terminal outcome [-20, 55]. Teleport penalty -40 -> -20.

### Codex design review 1 (verdict needs-attention) and what changed

Revision 2 parked the trace and pending and flushed them at the first post-teleport
observation. Codex (tmp_review_2026-12/codex_design_r3/out_r1.txt) showed, with code
references: (1) junction pendings are not uniformly recordable (heuristic decisions pass
`selection=None`; fallback pendings can lack MAPPO metadata), so penalties could be lost;
(2) the first valid snapshot is not a route-policy state: route features are zero before
candidate generation, and the trace's next policy state is the next epoch boundary;
(3) a saturating time charge plus discounting lets a long deferral beat driving; (4) a
direct arrival flush would bypass the outcome classification (ended_elsewhere); (5) the
pending-None arrival already charges one step, and the -8 assisted-arrival term uses the
narrow clip (52.9 - 8 -> 20); (6) an aggregate invariant cannot prove exactly-once credit, and
cap processing sits outside the R9 rollback; (7) the regression gate could pass a broken
implementation; (8) the reporting plan claimed a cause the run cannot identify; (9) D-T2 also
changes timeout and ended_elsewhere patches and does not change the recipient. All accepted.
Also found in code: after a teleport, `vehicle_edges_since_reroute` is popped and the first
edge change sets it to 1 (core/rl_training_pipeline.py ~3619), so today a reinserted vehicle
drives up to 5 edges with no trace and no accrued time cost.

### D-T1 (revision 3). Keep the route trace open through a teleport (switch `teleport_keep_trace_open`, default on)

1. Route trace: at a controlled teleport start (off-road or same-step jump, not arriving in
   that step) the open trace is NOT closed. Its accumulator gets the clipped penalty (-20) and
   `trace["teleport_penalties"] += 1`. Ownership (`vehicle_actor_owned_route`) is kept: SUMO
   keeps the vehicle's route through a teleport and reinserts it on a later edge of it.
2. Forced epoch boundary: `vehicle_edges_since_reroute[vid]` is set to
   `reroute_epoch_edges` instead of popped, and the edge-change increment must not reset it,
   so the first eligible decision point after reinsertion runs the normal epoch boundary
   (core/rl_training_pipeline.py ~4184-4263). That existing code closes the trace with the
   candidate-populated state, the matching central observation, `reward=0` plus accumulator,
   `done=False`, step-based `route_elapsed_steps` discount, and opens the next epoch. No new
   bootstrap code; the next policy state is a real policy state.
3. Off-road accrual: every step while the vehicle is off-road (in `outcome_tracker.teleporting`)
   with an open owned trace, call the existing `_accumulate_route_epoch_step_reward` with the
   last on-road edge, so each off-road step costs what a step standing on that edge at the
   current density costs (the "still stuck" counterfactual), in one-step chunks (no
   saturation), also added to `episode_return_total`. Same-step jumps stay live and accrue
   normally.
4. Terminal outcomes: unchanged code. Arrival, ended_elsewhere and cap already record an open
   trace with the classified outcome reward (~4656-4680, ~4775-4795); off-road vehicles at the
   cap are in the cap set already.
5. Junction pending at the teleport start: popped and discarded, never recorded (critic-only
   value targets or unrecordable heuristic decisions; one interrupted sample per teleport).
   Counters `teleport_pending_discarded_critic_only`, `_unrecordable`.
6. No open trace (e.g. before the first epoch): add the clipped penalty to the vehicle's last
   recorded POLICY transition of this episode (tracked separately from critic-only entries:
   `_vehicle_last_policy_buffer_pos`) if not done and not apply-failed, without re-clipping;
   otherwise `teleport_penalty_unassigned` += 1.
7. Exactly-once accounting, per (episode, vehicle): the teleport-start denominator is the set
   of controlled teleport starts in steps where the vehicle did not arrive. Each start gets one
   disposition: `open_trace`, `fallback_policy_entry`, or `unassigned`, logged per vehicle.
   Pre-update audit (IntegrityError): for every vehicle, starts = recorded traces'
   `teleport_penalties` + fallbacks + unassigned; each (episode, vehicle) policy trajectory has
   at most one `done=True`, as its last entry; consecutive policy transitions chain
   (`next_observation[k] == observation[k+1]`) unless `done[k]`. Measured on real pre-update
   buffers of the current code (scratch copy): episode 0 (no teleports) 0 breaks in 1,037
   pairs; episode 1 exactly 4 breaks, all on `teleport_interrupted` transitions. The invariant
   holds on normal data, and the current code fails it exactly where expected.
8. Incentive statement. This relaxes the constraint given to Codex ("being teleported must
   never beat driving on"), which no discounted reward can guarantee state by state: comparing
   paths of different duration, any delay discounts a negative continuation (driving slowly
   too). What revision 3 guarantees: an off-road step costs the same dense cost as a stuck step
   on the last edge, with the same discounting, plus -20 per teleport start. For equal elapsed
   time a teleport is therefore exactly 20 worse; it wins only if its landing state is worth
   more than staying stuck by 20 / gamma^k (gamma 0.995 per step):

   | off-road steps k | per-step cost | V after (stay) | teleport, same landing | break-even dV |
   |---|---|---|---|---|
   | 1 | 0.07 | -10.02 | -30.02 | 20.1 |
   | 1 | 0.3 | -79.90 | -99.90 | 20.1 |
   | 400 | 0.07 | -13.46 | -33.46 | 148.5 |
   | 400 | 0.3 | -62.69 | -82.69 | 148.5 |

   A jump that shortens travel by that much is also credited by the tripinfo metric. Unit test:
   off-road accrual per step equals stuck accrual per step at the same edge and density.
9. Inference parity (`MAPPOController.on_teleport_start`): today it pops the epoch counter and
   the owned route, and both training and inference wait 5 edges after reinsertion (the same
   delay a new vehicle gets, since a first observation sets the counter to 1). With D-T1 on,
   inference sets `_vehicle_edges_since_reroute[vid] = reroute_epoch_edges` and keeps
   `_vehicle_actor_owned_route[vid]`, clearing the rest as today, so both re-decide at the first
   eligible point after reinsertion. Frozen selection and the 600-cell eval use this controller.
10. Checked premises: (a) the only `process_selected_action` call with a selection is the
   forced, critic-only one (core/rl_training_pipeline.py ~4394), so discarding a pending never
   loses a policy transition; (b) while a route is owned the junction branch is skipped
   (~4356), so owned vehicles have no junction pendings; (c) readers of state the handler
   still clears: `prev_edge_by_vehicle` (mismatch/loop bookkeeping; no pending survives to
   compare), `recent_edge_history` (loop detection; jumped edges are not a loop),
   `_episode_route_obs` (regenerated at the forced boundary before encoding).

### D-T2 (revision 3). Terminal credit arithmetic (switch `terminal_additive_credit`, default on)

- Patch: `t.reward = t.reward + outcome_reward` for every patched outcome (arrival, timeout,
  ended_elsewhere), each outcome reward clipped once in its own range. Recipient unchanged
  (the last recorded transition, possibly critic-only); dispositions logged as
  `terminal_patch_policy`, `_critic_only`, `_apply_failed`, `_no_entry`.
- Assisted arrival: `reward - 8` clipped to the terminal range [-20, 55], not [-20, 20].
- With D-T1 on, an open trace carries arrival credit far more often, so patches get rarer.

### D-T4. R9 boundary

Cap processing, the pre-update audit and the metrics-row write move inside the rollback
boundary: any exception there drops the episode's transitions and re-raises, as in the loop.
The boundary ends before `trainer.update()`; an update cannot be rolled back, so nothing that
can fail an integrity check runs after it.

### D-T3 (revision 3). NYC retrain v2, gate, reporting

- Provenance: worktree at 83d35b1 plus a hashed bundle of the diff (no new commit needed);
  run dir `runs/nyc_retrain_v2_2026-12-19/`; PROVENANCE.json; same command, environment and
  hyperparameters as the published run, checked field by field against its `settings.json`.
- Gate (real SUMO, scratch copy):
  (a) all switches off: 2 episodes; the common CSV columns (wall time excluded) and the final
      `model.pt` tensors equal a run of 83d35b1 exactly;
  (b) switches on, 1 episode, buffer captured before the first update: audit 7 passes; every
      teleported vehicle's trace spanning the teleport has `teleport_penalties` >= 1 and a
      discount covering the off-road steps; each D-T1/D-T2 counter is reported;
  (c) positive control: the same audit on the switches-off buffer must report chain breaks
      for teleported vehicles (proves the audit can fail);
  (d) unit tests: open-trace teleport, double teleport, no open trace (fallback and
      unassigned), discarded critic-only and unrecordable pendings, forced boundary after
      reinsertion, off-road accrual parity, terminal patch dispositions, assisted-arrival clip,
      R9 rollback on a cap-stage exception with an earlier episode retained.
- Evaluation: 600 cells, same analysis; the penalized family is primary.
- Reporting, fixed now: v2 replaces Table 2 whatever it shows; the test scenarios were already
  seen with v1, disclosed; the v1 same-harness numbers stay as a descriptive comparison whose
  cause is unidentified (one training seed; reward, teleport and terminal changes together);
  the paper names each network's training protocol version.

### Questions for the reviewers (revision 3)

1. Is closing the interrupted trace at the next real epoch boundary (forced at the first
   eligible point after reinsertion) correct for the actor and critic, including when that
   point is a no-choice epoch or the vehicle ends first?
2. Is the off-road accrual (item 3) free of double counting and omissions, and is the
   incentive statement (item 8) honest and sufficient?
3. Are training (items 1-3) and inference (item 9) now identical after a teleport?
4. Is anything in the exactly-once audit, the gate or D-T4 unable to catch a real mistake?
5. Does D-T2 (additive patch, terminal-range assisted clip) change anything beyond what is
   stated, and is the reporting plan honest?

### Codex design review 2 (verdict needs-attention): why revision 3 is not implemented

Output: tmp_review_2026-12/codex_design_r3/out_r2.txt. Round-1 findings 1, 4 and 9 closed;
2, 5, 6, 7 and 8 partly closed; 3 (incentive) not closed. New high findings, each with code
references and, where marked, a reproduction:
1. Reward inversion under NYC's difference reward (reproduced with the existing reward code):
   an off-road vehicle is absent from the live slowness cache and defaults to fleet-average
   slowness, so its team charge is zero, while a stopped vehicle pays it (0.07 vs 0.22 per step
   at fleet slowness 0.5); after 134 steps a teleport scores -29.38 vs -29.48 for staying stuck.
   The incentive table also used off-road duration where GAE discounts the whole epoch.
2. The existing epoch boundary closes the trace unconditionally, even when no successor policy
   decision follows (no feasible candidate: 43 epochs in the published 300 episodes; route
   application failures self-bootstrap). Pre-existing for every vehicle, not only teleported ones.
3. No settled terminal clock for off-road accrual (pre- vs post-advance membership, cap step
   vs tracker finalize step, internal-edge gaps, arrival's built-in one-step charge).
4. The count-based audit can certify missing or doubled penalties; the trace field is not
   persisted at closure; the chain check ignores the central observation.
5. D-T4 is impossible as written: the metrics row needs optimizer results from the update.
6. The enabled gate can pass with no teleport in the captured episode.
Medium: a forced re-decision after reinsertion can select a cyclic route (reproduced on the NYC
map); inference wake-up, cleanup and no-choice handling still differ from training; the saved
v1 rerun is no longer a same-harness comparison once the controller changes.

Assessment: the teleport-specific part concerns about 2 off-road teleports and a few jumps per
450-vehicle episode, but a correct fix requires redesigning pre-existing credit assignment
(no-choice epochs, the team charge for absent vehicles, an explicit interval clock, staged
metrics publication). D-T2's arithmetic (additive terminal patch; assisted clip in the terminal
range at both sites, ~1912 and ~2022) was judged defensible in review 2.
