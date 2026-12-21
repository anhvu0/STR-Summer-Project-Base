# Adversarial design review of the NYC RL system (2026-12-19)

Scope: the NYC map only (`configurations/maps/simple_nyc.net.xml`, 450 controlled vehicles,
142–149 background vehicles after routing, spawn interval 0.5 s, `target_pattern` 2,
difference team reward, route epochs of 5 edges). Areas: RL policy, reward design, network,
state, traffic handling (lane choice, guards, SUMO behaviour, teleports, loops), multi-agent
collaboration, and the RL pipeline.

Process: three rounds, each a draft, an advisor review and a Codex adversarial review against
the code; refuted claims are corrected, with reasons in the round log (section 7).
Status: FINAL after three rounds. Advisor reviews 1-4 and Codex reviews 1-3 applied (Codex
round 2 was rerun in full after a credit stop). Codex evidence is labeled [CX], [CX2], [CX3]
by round. Codex's last verdict was still "needs attention"; its round-3 corrections are
applied, and what remains open is listed in section 6.

Severity: **H** changes or undermines a reported result, or contradicts or materially
misleads about the paper's description of the method (marked H-claim when only the
description is affected and no travel-time effect is measured); **M** weakens learning or evaluation validity and should be
fixed before the next run; **L** minor or unproven.

Evidence labels (Codex review 1 asked to keep protocols apart):
- **[PUB]** the published run: training on 6fd185c + `tmp_review_2026-12/stages/bundle_2026-12-19/`
  (off-road-only teleport interruption, no inference teleport callback), checkpoint
  `runs/nyc_retrain_2026-12-19/train/model.best.pt` (episode 289), its `train/settings.json`,
  `train/rl_episode_metrics.csv` (last 50 episodes unless stated) and `eval/` (20 scenarios ×
  5 SUMO seeds × 6 arms).
- **[HEAD]** code at 83d35b1 (same-step jumps interrupt too; controller teleport callback).
- **[PROBE-T]** two instrumented training episodes of HEAD in a scratch copy (reward
  components, pre-update buffer dumps). **[PROBE-E]** two instrumented evaluation cells of
  HEAD with the published checkpoint: scenarios 4018 and 4024, SUMO seed 1, arm `mappo_on`.
  Codex reproduced both PROBE-E cells and added its own re-scoring probes **[CX]**.
No product code was changed for this review.

## Summary

- No corrected design has been shown to change the published NYC headline comparison.
  Measured so far: S-1 parity fix +9 s (95% CI −9 to +33) and +8 s (−8 to +26) for
  `mappo_on`, not significant and not excluded; the guard on/off comparison already in the
  paper (T-2); and protocol sensitivity to the teleport callback (T-7: disabling it in cell
  4024/1 reproduces the published result exactly [CX3]).
- Four findings bear on the paper's description of the method: route epochs commit looped
  routes although the paper says loops are pruned (T-1, contradicted: 102 cyclic commits in
  two cells, all avoidable); the detour guard's predicate is a whole-route maximum that is
  nearly always saturated plus a signed relief test that vetoes clearly negative relief, not
  "near capacity and within noise" (T-2, contradicted in part); detours with negative relief
  can be accepted and refunded because the threshold falls with congestion (R-4, the paper
  sentence is underspecified and misleading rather than literally false); delivered terminal
  credit differs from the nominal "+50 (8 less after a teleport)" (R-7, nominal constants
  right, delivered credit contradicted). A fifth: the paper says advantages stay in real
  reward units, but PPO standardizes them (P-5).
- The main design weaknesses are in what the policy is trained on and sees: about half the
  dense reward is edge density and a third tail delay, base time 16–19% (R-2); candidate
  density features saturate at 1 vehicle per 100 lane-m and candidate ETAs are free-flow
  (S-6); training and inference differ in about ten places (section 3); route decisions are
  sensitive to vehicle order within a step (C-1).
- The proposed fixes have traps: a cycle filter that also avoids recent history empties
  about 2% of epochs, so it needs a fallback hierarchy (T-1); rescaling density changes the
  route-balance reward and the guard because they read the same features (S-6); bundled
  retrains cannot attribute anything, and the statistics must handle training seeds and
  scenarios as crossed factors (section 5).

## 1. System as built

- **Actor**: shared-parameter candidate scorer; one MLP (256, 128) scores each of up to 4
  candidates from [113 base features, 11 candidate features] (157-dim input incl. 44
  candidate features); masked softmax (core/mappo.py:152-212). **Critic**: MLP on [157-dim
  observation, 18-dim central observation] (core/rl_training_pipeline.py:698-740).
- **Action**: at a route epoch choose one of up to 4 candidates and apply it with `setRoute`.
  Epochs fire when a per-vehicle counter of observed edge changes reaches 5; the first
  observation sets it to 1, so the first actor decision is normally on the 5th observed edge
  ([PROBE-E] `mean_first_actor_edge_index` 5.00 and 5.01).
- **Candidates**: up to 4 routes chosen BEFORE first-edge feasibility filtering from
  structural k-shortest, density-aware and allowed-first-edge paths; features are deltas
  against unfiltered candidate 0 (core/route_candidate_generator.py:145-184).
- **Ownership**: while a route is owned, junction handling is skipped
  (core/rl_training_pipeline.py:4355). Owned steps / (450 × mean travel time) = 49–73% [PUB
  CSV]; this ratio is not a partition (Codex: numerator and denominator count different
  intervals), so the remainder is not all junction-layer time.
- **Junction layer** (vehicles without an owned route): heuristic ranking, loop prefilter,
  lane-change observe/cooldown (a defer limit and observe timeout are defined but never read,
  T-5), pending decisions (active route pendings time out at 32
  steps, a 60-step hard limit, passive lane-now releases after ≥ 64 stalled steps;
  core/junction_decision_engine.py:99-112, core/shared_decision_policy.py:101-108,1651-1697);
  forced decisions recorded as critic-only samples, open ones not recorded.
- **Reward reaching a route trace** [HEAD]: (a) dense step cost via
  `_accumulate_route_epoch_step_reward` → `compute_pending_step_reward`
  (core/rl_training_pipeline.py:763-794, 2402-2436); (b) route-balance shaping at choice
  time; (c) the terminal outcome (arrival includes the speed bonus, the tail-arrival deduction
  and up to −0.7 for accumulated hard brakes, :1891-1910, 2371-2384); (d) teleport penalty;
  (e) a separate −6 policy sample for a failed route application (:4334-4350). Progress,
  loop, mismatch and coordination charges do not reach normal owned traces.
- **Dense reward composition on route traces** [PROBE-T] (signed totals; 128k and 205k
  route vehicle-steps): time 15.5–18.7%; three density terms 51% (rate 0.005d +
  0.04·max(d − mean, 0) + 0.015·max(d − 0.005, 0)); tail delay 30.8–35.6%; team term
  −1.4 to −2.1% (net slightly positive). Signed totals omit terminal and shaping rewards and
  do not measure gradient influence (Codex).
- **PPO** [PUB]: 242 updates in 300 episodes; per-minibatch KL early stopping (core/mappo.py:
  569-574, 623-651) cut the final checkpoint's Adam steps to 5,138 of 5,728 scheduled and the
  selected checkpoint's to 4,986 of 5,528 [CX]; the CSV reports the mean minibatch KL (0.0033),
  which hides this; clip fraction 0.19 at clip 0.05; entropy 0.66 vs mean log valid-count 0.97.
- **Coordination**: Layer B reservations (next 4 edges, spatial decay 0.7, weight 0.5, time
  decay 0.85 per step) inflate the density the candidate generator sees; junction-layer
  coordination features (4 global + 12 directional, from pending junction reservations) sit
  in the observation; Layer A detour veto at inference only.
- **Background traffic**: generated by randomTrips/duarouter with shortest routes, never
  rerouted (all 14,620 background tripinfo records per arm have rerouteNo=0 [CX]); counted in
  density (so in the observation and the critic's global density slots,
  core/rl_training_pipeline.py:714-716) but not in team slowness or the NYC welfare metric.
- **Selection and evaluation** [PUB]: greedy; every 10 episodes on 5 fixed seeds lighter than
  test; ranking completion, timeouts, p90, mean, tail gap, ratio, deadline misses
  (core/rl_training_pipeline.py:2544-2555); selection uses detected-release durations while
  the paper metric includes insertion delay (static: 565.2 vs 605.9 s on the test set).

## 2. Findings

### State and observation parity

- **S-1 (M) Inference encodes time features on a different scale and clock than training.**
  Training builds `SharedDecisionPolicy(max_simulation_steps=4000)`
  (core/rl_training_pipeline.py:365-372); the controller omits it and gets the default 2000
  (controller/MAPPOController.py:165-171, core/shared_decision_policy.py:76), doubling the
  elapsed-time, remaining-ETA and directional ETA features (:633-637, 696-704). Training uses
  scheduled release as `start_time`; StrSumo overwrites it with first detection
  (core/STR_SUMO.py:219-223). Re-scoring identical HEAD states with the training scale and
  clock changed 38/918 and 58/1,451 multi-candidate argmax choices [CX]. Verified: the
  controller passes the step and its own `Vehicle.start_time` to `encode_state`
  (MAPPOController.py getState), and the StrSumo overwrite reaches it because both share the
  same `Vehicle` objects. Frozen selection builds the same controller
  (core/rl_training_pipeline.py:2680-2688), so the checkpoint was also selected under the
  mismatch. End-to-end effect, measured on all 100 cells (20 scenarios × 5 SUMO seeds,
  published checkpoint, HEAD code, scratch copies), fix minus HEAD, scenario means, paper
  clock: variant A (denominator 4000) `mappo_on` +9.1 s (8/20 scenarios better, one-sided p
  for improvement 0.73), `mappo_off` −0.4 s (p 0.88); variant B (denominator 4000 and the
  scheduled clock) `mappo_on` +8.0 s (7/20, p 0.86), `mappo_off` −5.0 s (p 0.83); completion
  1.0 throughout. Scenario bootstrap 95% CIs (10,000 resamples, all 100 pairs matched):
  A `mappo_on` [−9.2, +32.9] s, B [−8.0, +25.5] s; scenario 4010 worsens by 186.9 and 129.0 s.
  MAPPO vs static Dijkstra moves from −70.6 s (HEAD) to −61.5 / −62.6 s and stays clearly
  negative. So the published static comparison survives the fix, but a one-sided test for
  improvement cannot show the mismatch is harmless; harm up to about 30 s is not excluded.
  Caveat: the checkpoint was selected through the mismatched controller, so the result does
  not transfer to a retrained policy (the same caveat applies to every Stage A test). Fix: pass the same constant; keep scheduled and actual
  departure separately; store the observation schema in the checkpoint; a test that compares
  full training and inference tensors on captured snapshots; re-evaluate the checkpoint.
- **S-6 (M) Density observations saturate far below congestion, while the reward charges
  unsaturated density.** Density is vehicles per 100 lane-m (core/rl_training_pipeline.py:
  1274-1277), so 1.0 is about 7.5% of jam density (13.3 at 7.5 m per vehicle). The candidate
  features clip each edge at 1.0 before taking mean, max and first-edge values
  (core/route_candidate_generator.py:476-478), and the base state clips the current-edge
  density at 1.0 (core/shared_decision_policy.py:704). On NYC one vehicle already reaches 1.0
  on 30 of 132 edges (≤ 100 lane-m), and every candidate had max density exactly 1.0 in 2,632
  of 2,638 probed epochs [CX]. Measured by Claude on the policy transitions of the two
  [PROBE-T] buffer dumps (2,868 route decisions): candidate max density at the clip 96–99%
  (a dead feature), first-edge density 51–52%, mean density 14–18%, the clipped base
  current-edge slot (index 48) 62–66%; but the mean-relief feature still varies among valid
  candidates (median spread 0.16–0.21, zero spread in 0.4–6% of multi-candidate decisions),
  and the base state also carries the raw current-edge density (index 49; index 48 equals
  min(index 49, 1) exactly; above 1 in 879 and 951 decisions, up to 12.3, verified) and
  uncapped directional corridor means (core/shared_decision_policy.py:397-421, 481-496).
  So the actor sees current-edge congestion unclipped; what it cannot resolve is congestion
  per candidate route (hence M). The dense reward uses raw density (mean around 4 on route
  traces [PROBE-T]). Consequence: Layer A and the per-candidate relief work in a saturated
  range; the Layer B reservation bonus is added before the candidate clip, so on saturated
  edges it is invisible to the candidate features.
  The candidate time features are free-flow (length / speed limit, features 1 and 7,
  core/route_candidate_generator.py:520-529), so the actor has no congested travel-time
  estimate per candidate; per-candidate congestion enters only through the density features,
  of which max is dead, first-edge half saturated and mean saturated 14–18% of the time
  (script: tmp_review_2026-12/codex_rl_review/probes/s6_saturation.py, with the dumps).
  Fix: the same `RouteCandidate.features` vector feeds the actor, the route-balance reward
  (features 2, 7, 9, 10, :567-628) and Layer A (features 3, 4, 9, 10,
  core/coordination_throttle.py:52-64, 105-113), and the path search caps density at 2
  (core/route_candidate_generator.py:243-255, 329-342, 389-399); rescaling the vector after
  the clip recovers nothing and silently changes the reward and the guard [CX2]. So: compute
  raw route metrics before clipping; derive (a) a versioned legacy view for reward and guard,
  kept identical in any encoder-only experiment, and (b) the actor encoding (jam-density or
  log scale); test on captured congested states that candidate identities, payments and veto
  decisions are unchanged; store the encoding version in the checkpoint and reject mismatched
  ones. Use diverging-segment statistics.
- **S-2 (M) Density cadence differs.** Training refreshes every 4 steps (fast mode default,
  :114, 233); inference every step on counts StrSumo refreshes every step
  (core/STR_SUMO.py:184-187). Fix: same cadence.
- **S-3 (M) Mixed baseline in candidate features.** Deltas are against unfiltered candidate 0;
  Layer A falls back to filtered index 0; route balance uses filtered index 0 for the
  congestion gate and original deltas for detour classification and refund, so even a chosen
  filtered index 0 can earn a detour reward (:567-604, MAPPOController.py:1455-1470); top-4
  truncation precedes feasibility and can discard reachable alternatives (a same-state shadow
  selection changed the candidate set in 1/1,001 and 36/1,637 epochs and recovered all three
  empty epochs in scenario 4016 [CX2]; the [PUB] 1,371 structural-shortest-infeasible epochs
  count removals of the structural route, not lost alternatives). Fix: solve explicitly for
  the shortest feasible simple reference with deterministic ties, diversify the remaining
  feasible pool, keep the structural reference separately with stable route identities;
  this changes the action set, novelty, guard substitution, shaping and the index-0 control,
  so it needs a retrain and reruns of the index-0 and untrained arms.
- **S-4 (M) The base observation matters but is mis-specified for route choice.** Zeroing the
  base changed 389/918 and 646/1,451 argmax choices [CX], so it is not negligible; but its
  direction masks, lane and branch features are not linked to candidates (no first-turn
  identity per candidate). Fix: per-candidate first-turn, lane-shift, spillback and
  reservation features.
- **S-5 (L) Edge identity = fixed seeded random 8-dim vectors in edge-list order** (:1298-1306,
  MAPPOController.py:263-268). Fix: key by stable edge ID; learned or geometric embeddings.

### Reward design

- **R-1 (M) Ablation switches do not disable what they name.** `--disable-route-balance`
  only zeroes `route_balance_reward_scale` (train_rl.py:371-372); the 60% detour refund and
  both penalty branches (:616-628) stay active. `--disable-tail-delay-penalty` leaves the
  arrival tail deduction. The published NYC run used neither (its argv has no such flag),
  but README.md:79,91 (Arm C) use them, and docs/selfless_routing_analysis.md:73-77 says the
  flag zeroes "the positive relief incentives" (partly disclosed) while its arm table (:256)
  labels Arm C as route balance off and tail-delay penalty off, which overstates both. Fix: gate each whole
  term; unit tests that a disabled term contributes exactly 0 in every branch.
- **R-2 (M) The dense reward is mostly density and tail, not base time.** Signed shares
  [PROBE-T]: density terms ~51%, tail 31–36%, base time 16–19%. AGENTS.md states the time
  cost is dominant; the paper discloses density shaping (architecture.tex:84-93) but frames
  the reward as "in travel-time units". Signed totals do not establish gradient dominance.
  Fix: report per-component magnitude, variance and advantage contribution; retrain
  time-only and density-off variants; state the objective as built.
- **R-3 (M) The team term is small on average but not negligible per step.** Its signed mean
  is ~1–2% of the dense reward, but it is centred: at relative slowness 0.5 it is 0.15 per
  step, twice the base time cost [CX]. Slowness is normalized by 13.89 m/s while 131 of 132
  NYC passenger edges have 11.18 m/s, so free-flow vehicles look slow; the mean covers
  controlled snapshots only. The paper discloses its zero-sum form (architecture.tex:96-108);
  the name "difference reward" still suggests a counterfactual; and the zero-sum identity
  holds for equally weighted snapshots, while recorded credit charges selected recipients
  over unequal gaps, so recorded team credit is not zero-sum [CX3]. Fix: log snapshot and
  charged membership, elapsed weights and recorded team cost; per-edge free-flow
  normalization; rename; measure its advantage contribution; alpha-0 retrain.
- **R-4 (H-claim) Route-balance shaping pays detours that do not relieve.** The paper says a
  detour "whose density relief clears a threshold" earns the bonus and the 60% refund and
  "any other detour is penalized" (architecture.tex:89-92). In code, under a congested
  baseline the acceptance test uses `density_relief + diversion_weight × congestion_gate`
  (:577-596, verified), i.e. a threshold that falls with congestion and can be negative, so
  detours with negative relief are accepted and refunded (published function, baseline
  density 0.8, +30 s, relief −0.05: accepted, +1.42 [CX3]). The paper sentence is literally
  true for such a threshold but implies genuine relief; it should state the effective
  threshold, the separate congestion penalty and the ±5 clip, and distinguish gross refund
  from net payment. applying the function to the buffer scorecards gives 791 positive
  payments available for candidates with nonpositive blended relief, 576 with negative
  relief [CX2] (available incentives, not executed payments; the buffer dumps do not record
  the chosen action, so executed payments need the Stage 0 instrumentation;
  `route_balance_diversion_weight` = 0.15, :270). It is a deterministic
  function of (state, action) with a positive mean: +1.56 per decision while chosen routes
  are +26.8 s longer on estimate [PUB CSV];
  ETA deltas are clipped to ±120 s against the unfiltered structural candidate, and the route
  may be replaced after 5 edges. This shows incentive exposure, not measured harm. Fix:
  outcome-based or potential-based shaping; a working ablation (R-1).
- **R-5 (M) Discounting is semi-Markov but inconsistent.** Rewards inside an epoch are
  accumulated undiscounted, then GAE discounts by gamma^elapsed per transition and applies
  lambda once per transition (core/mappo.py:489-497); identical delays get different weights
  depending on where epoch boundaries fall. Fix: within-epoch discounting cannot be computed
  from the aggregate (the accumulator charges one clipped chunk per elapsed gap, gaps up to
  102 and 352 steps, :779-794 [CX2]), so interval accounting (T-3) comes first; then specify
  event timing, gap treatment and whether lambda is per decision or per step; test
  discounted-return invariance separately from GAE behaviour.
- **R-6 (M) Tail-delay threshold is cached from the first reward reference edge** (shortest
  distance / 8 × 1.35, clipped 180–320 steps, :2125-2194, 315-321), not the origin, and is
  unobserved by the actor; linear + quadratic increment plus a capped arrival deduction.
  Fix: initialize from scheduled O/D; expose it; document both charges.
- **R-7 (H-claim) Terminal credit differs from the paper's "+50 (8 less after a
  teleport)".** The terminal patch re-clips the sum (112 of 119 patched arrivals in 3 scratch
  episodes); a patch can target a critic-only transition (all 35 and 57 terminal critic-only
  entries in the two dumps were forced samples [CX2]); the −8 assisted deduction uses the
  narrow ±20 clip on both paths (:1912-1914, 1958-1967, 2022-2024); in [PUB] the assisted
  deduction tracks every teleport start/end independently of the off-road interruption and
  2,116 arrivals came after a teleport [CX2]; 5,713 `terminal_credit_no_entry` events. The
  [PUB] interruption fallback clips the whole accumulated reward after subtracting 20, so an
  existing −35 transition becomes −20, a 15-point improvement from being teleported
  (core/rl_training_pipeline.py:1750-1760 in the published bundle; changed in [HEAD]
  :1771-1773; incidence unknown) [CX3]. The nominal constants in the paper are right; the
  delivered credit is not; off-road-only charging is disclosed (architecture.tex:191-193). Fix: clip each outcome once, add
  it to the intended transition, log dispositions by recipient class.
- **R-8 (L) Arrival speed bonus uses absolute simulation time** (:2382-2383).
- **R-9 (L) Hard brakes are charged at arrival** to the final epoch rather than the epoch
  that incurred them.

### Policy, network and PPO

- **P-1 (M) Per-minibatch KL stopping removes about 10% of optimizer steps, and the logs
  hide it.** Checkpoint Adam counters (verified): 5,138 steps in `model.pt`, 4,986 in
  `model.best.pt`, against 5,728 and 5,528 scheduled [CX]; 25 of 30 ten-episode intervals lost
  steps [CX]. (The 0.05 clip limits the surrogate, not the optimizer step.) Fix: log minibatches run, max KL,
  the stopping minibatch and the stop fraction; compare clip settings at matched optimizer
  budgets before changing them.
- **P-5 (H-claim) Advantages are standardized, contrary to the paper.** The paper says
  "advantages stay in real reward units" (architecture.tex:53-54); the code standardizes
  policy advantages before the surrogate (core/mappo.py:540-547), enabled in the published
  checkpoint metadata [CX3, paper text verified]. Fix: correct the paper sentence.
- **P-2 (M) Stochastic rollouts, greedy deployment.** Selection is greedy, so it executes the
  deployed policy; the run has no stochastic evaluation to compare. Fix: matched greedy and
  sampled evaluations; entropy conditional on valid-candidate count.
- **P-3 (M) One critic and one return normalizer for two granularities.** Critic-only
  junction samples (889/805 per episode, median 7–8 steps) and route samples (1,415/1,453,
  median 76–95 steps) share the critic and running return moments (core/mappo.py:378-384,
  464-498, 522-547). Fix: separate value heads and moments. Dropping forced samples is not a
  clean ablation: the 2,048-transition update threshold would schedule about 146 updates
  instead of 242, and forced samples are the recipients of patched terminal credit (R-7)
  [CX2]; match optimizer budgets and audit recipients. Measure value bias and explained
  variance by transition class and duration (route durations reach 380 and 780 steps).
- **P-4 (M) Singleton epochs (13.9% of choices) enter policy statistics** (advantage
  normalization, entropy, KL, clip fraction). Fix: keep their rewards in the trajectory, mask
  them from actor statistics.

- **N-1 (M) Candidates are scored independently.** The scorer sees [base, own features]
  (core/mappo.py:182-200); comparison with siblings is only through deltas against unfiltered
  candidate 0 (S-3), so a candidate's score cannot depend on how good the alternatives are.
  Fix (a hypothesis until a matched ablation shows a deficit): set context (masked mean/min
  of sibling features, or attention across candidates) with explicit validity masks; tests
  for permutation equivariance and padding invariance.
- **N-2 (M) No observation normalization.** Inputs mix one-hot direction masks, embeddings,
  clipped [0,1] densities, raw densities up to about 12 (index 49) and deltas clipped to ±1;
  only value targets are normalized (core/mappo.py:251). Fix: fixed per-group scaling stored
  in the checkpoint; a running normalizer must exclude padding and stay frozen across
  collection, update and deployment.
- **N-3 (L) `value_coef` is nearly inert.** Actor and critic have separate parameters and
  separate Adam optimizers (core/mappo.py:241-248, 612-624); scaling the value loss by 0.5 only
  rescales critic gradients, which Adam normalizes away, apart from its interaction with the
  gradient-norm clip (10) and Adam epsilon. Fix: drop it or tune the critic learning rate.
- **N-4 (M, latent) The all-masked path differs between training and inference** (the
  inference fallback is unreachable through the non-empty route branch today). `_masked_logits`
  restores all logits when a mask is empty (core/mappo.py:76-94); inference returns index 0
  (MAPPOController.py:1662-1666); 81 and 84 forced critic-only entries have all-zero masks,
  and direction actions outside the 4-route vocabulary reach `select_action`
  (core/rl_training_pipeline.py:4377-4398) [CX2]. They escape the actor loss today, but set
  pooling (N-1), normalization or strict mask checks would break on them. Fix: a value-only
  interface for forced samples; require non-empty masks and valid actions for policy samples;
  handle no-choice before calling the actor.
- **N-5 (M) The untrained-actor control uses a different initialization** (a control-design
  limitation; the paper describes random actor weights, one initialization per scenario,
  architecture.tex:211-212, not the network before training). Training uses
  default `nn.Linear` init with random biases (core/mappo.py:64-73); the untrained arm
  re-initializes weights and zeroes every bias (MAPPOController.py:65-73). Zeroing biases
  alone changed 315/1,271 and 334/1,299 multi-candidate greedy choices [CX2], so the paper's
  trained-vs-untrained control depends on an initialization the trained policy never had.
  Fix: build the untrained arm with the training factory; save each seed's initial actor and
  evaluate it on the same scenarios.

### Traffic handling

- **T-1 (H-claim) Committed routes contain loops, and route epochs bypass loop pruning.** The
  allowed-first-edge generator prepends the current edge to a suffix that can traverse it
  again (core/route_candidate_generator.py:257-266); both route branches skip the junction
  prefilter (core/rl_training_pipeline.py:4184-4207, 4298-4332; MAPPOController.py:1404-1428,
  1483-1501). [CX] reproduced all 71 and 285 revisit events as owned, with 19 and 83 cyclic
  committed routes, 10 and 49 returning to the source within 5 edges (example prefix
  420598366#0 → 396444294#15 → 1021124545#0 → 420598327#0 → −420598407#2 → 420598366#0).
  Claude re-ran both cells: in all 102 cyclic commits (19 + 83) at least one acyclic feasible
  candidate was available, so every cyclic commit was avoidable and chosen by the policy
  (tmp_review_2026-12/codex_rl_review/probes/cyclic_commits_4018_4024.txt). The
  inference loop window is effectively 5–9 edges; training records loop signals only on
  pending transitions. The paper's route-pruning description (architecture.tex:132-136) is
  contradicted for route epochs. Fix, with care. A within-candidate simple-path filter
  would have emptied no epoch in 4018/4024 (every cyclic commit had an acyclic feasible
  sibling, PROBE4 `no_acyclic_feasible=0`), so that part is safe in these two cells. The
  risky part is history avoidance: some NYC lanes can only reach the destination by
  revisiting the current edge, and in the same cells avoiding the previous nine observed
  edges left no acyclic feasible path in 15 of 1,001 and 50 of 1,637 epochs (2.5% combined);
  checking only the next five route edges, 15 and 32 (1.8%) [CX3, correcting this review's
  earlier reading of the round-2 numbers as fractions]. The published code gives 19 and 84
  cyclic commits in the same cells, all avoidable [CX3]; an emptied epoch closes the trace and resets the counter (T-3), so a naive
  filter adds trajectory breaks, and excluding the source during suffix generation destroys
  the escape. Use a fallback hierarchy: (1) simple paths with a clean executable prefix,
  (2) relax history avoidance but keep simplicity, (3) allow a necessary revisit with
  telemetry, (4) otherwise keep the installed route and credit continuity. Keep an
  unrestricted reachable escape separately. Apply in training and inference together. Test
  forced-revisit lanes, exhausted filters and repeated fallback across epochs.
- **T-2 (H-claim) Layer A's predicate differs from the paper's "near capacity and relief
  within noise".** The code tests a whole-route maximum density against 0.5 and signed
  relief < 0.01 (core/coordination_throttle.py:73-77, 101-113; verified: the code tests signed
  `route_relief(feats) < relief_deadband` although its own comment speaks of magnitude). In published 4018/4024
  replays 32 of 91 vetoes had relief below −0.01, down to −0.298, so vetoes are not confined
  to a noise band; and the capacity part is nearly unconditional [CX3]. Candidate max density
  is clipped at 1 vehicle per 100 lane-m and includes the current edge and shared suffix
  (core/route_candidate_generator.py:465-483); in 2,632 of 2,638 epochs of the two probes
  every candidate had max density exactly 1 [CX], so the 9 and 93 vetoes [PROBE-E] were
  effectively relief tests; in 4024 two vetoed alternatives were below 0.5 on every edge off
  the reference route, triggered by shared edges alone. It is not universal: scenarios 4016
  and 4020 had 3 and 2 epochs with a feasible detour below 0.5, and the buffers hold 55
  nonzero-index candidates below 0.5 [CX2]. The
  first-edge clause is redundant and network p95 is ignored (core/coordination_throttle.py:
  73-81, 101-113). Layer A is inference-only (training never sees the substitution); its
  effect is not established ([PUB] +17.7 s, [HEAD] +8.2 s, CI −25 to 40). The paper's
  "near-capacity alternative" description (architecture.tex:136-141) is unsupported. Fix:
  measure spare capacity on the diverging segment only; log each predicate by demand and
  candidate class. Removing the guard and masking before sampling are different policies:
  the guard substitutes filtered index 0 (MAPPOController.py:1451-1471), a mask
  redistributes probability (on replayed logits it changed 2 and 17 greedy decisions and
  turned 26 and 137 multi-candidate epochs into singletons [CX2]). Removal matches the
  training rule and can be tested on the existing checkpoint, but frozen selection runs with
  the guard on by default while the stochastic selection pass turns it off
  (core/rl_training_pipeline.py:2679-2714), so removal also needs guard-off reselection; a
  mask is a new training algorithm (retrain, stored effective masks, singleton and
  empty-mask handling). Configure the guard identically in selection, greedy and sampled
  evaluation.
- **T-3 (M) Trajectory integrity breaks at interruptions** (rare: 0 and 4 broken
  observation chains among about 1,400 policy transitions per episode [PROBE-T], all four at
  teleports; 43 no-candidate epochs in 300 episodes; its weight is the incentive it creates,
  see the blocked teleport design, not its frequency). No-candidate epochs close the
  prior trace on an empty-candidate state and reset the counter before checking for a
  successor (:4225-4267; 43 events [PUB]); failed applications self-bootstrap (:4334-4350);
  teleport interruptions bootstrap from the pre-jump state and release ownership; internal-
  edge gaps accrue elapsed cost on the next observed edge in one clipped chunk (:779-794,
  1563-1564); off-road time costs nothing ([PUB] 595 off-road events, 52 unassigned
  penalties). GAE still chains the next same-vehicle samples (core/mappo.py:464-497). Fix:
  separate credit ownership from route ownership; an interval ledger; close against the next
  genuine policy observation or a classified terminal outcome; audits of elapsed time,
  observation chains and event IDs (see blocked design, docs/fix_design_2026-12.md).
- **T-4 (M) Junction state machines differ between training and inference.** Training pops
  any pending on edge change (:3635-3636); inference skips finalization for observe-phase
  pendings and can evaluate the old turn on a new edge (MAPPOController.py:881-883,
  1288-1305); after a timeout training continues while inference can reopen at once; an
  outstanding pending can block the epoch trigger. Fix: one shared pending transition
  function with tests per phase.
- **T-5 (M) Lane choice: feasibility and execution use different target lanes, and lane
  commands outlive their phase** (shared by training and inference: both call
  `try_request_lane_change`, core/rl_training_pipeline.py:3254, MAPPOController.py:1192).
  Owned vehicles change lanes by SUMO's own model after `setRoute`; non-owned vehicles get
  explicit `changeLane` requests, so the paper's "SUMO handles all low-level dynamics
  (... lane changing ...)" (architecture.tex:6-7) overstates SUMO-only lane control. Feasibility uses the
  minimum shift to any compatible lane (core/junction_decision_engine.py:160-169, 236-279),
  but execution picks the first compatible lane (:628-645): unnecessarily distant targets on
  8/33 requests in 4014 and 5/32 in 4029 [CX2]. Requests last 70 s and can remain active after
  observe success or abort; the nominal defer limit and observe timeout (:100-106) are unused
  [CX2]. In 4018/4024: 32 requests, 28 successes, 4 aborts; all 254 actor commits that needed
  an immediate lane shift exited onto the intended edge; only 24 of 2,077 brake events fell
  within 70 s of a request [CX2]. So no causal link to brakes or loops is shown. The two
  [PUB] non-teleport execution-prefix mismatches are audit errors: both vehicles followed
  all five committed edges, then junction routing replaced their routes after ownership was
  released; the audit compares through the next actor commit and ignores intervening
  replacements (core/vehicle_outcomes.py:325-354) [CX3]. [HEAD]'s audit reports 123
  mismatches in `mappo_on`, unclassified. Fix the audit to end at ownership release, route
  replacement, teleport or terminal outcome. Fix: nearest compatible lane
  for the actual next edge, same target for feasibility and execution; bound requests to the
  observe phase and reconcile them on abort, edge change and ownership transfer; remove or
  wire the unused defer controls; report brakes per owned vehicle-km.
- **T-6 (M) At least 10–20% of vehicles never reach an actor decision** (85 and 40 of 450
  [PROBE-E] plus 5 single-edge trips per probe cell that the counter skips; [PUB] 5,171 of
  45,000 counted, at least 5,476 with the 305 single-edge trips [CX3]); the first 4 edges of
  every multi-edge trip are heuristic-routed;
  65 and 222 pending hard-timeout releases [PROBE-E], all 287 passive lane-now releases. They
  look like queueing, not lane-choice failure: all had a connection to the intended edge from
  the current lane, 286 had speed below 0.1 m/s, 268 a leader within 10 m, one began as
  proactive [CX2]; the passive release tests stalled age and speed independently of any
  lane change (core/shared_decision_policy.py:1666-1699). Static Dijkstra uses a different
  executor (controller/DijkstraController.py:48-98). Fix: partition each trip's time by
  controller state; log release origin, lane connection, leader gap, signal and downstream
  blockage; test earlier activation and passive-release changes separately (earlier
  activation may only transfer control of the same queues).
- **T-8 (L) The revisit-without-progress test is unreachable.** It compares an edge's static
  distance to the destination against itself, so its positive-slack branch never fires
  (core/route_loop_safety.py:56-78, core/junction_decision_engine.py:113) [CX2]. Fix: compare
  against the best progress since the earlier visit.
- **T-7 (M) Teleports.** SUMO 1.27 defaults apply (jam and collision teleport after 300 s;
  no option in the configs). [PUB] training: about 11 teleports per episode, 7.3 controlled
  vehicles teleported and 7.3 arrivals after a teleport (last 50 episodes), 595 off-road
  events and 52 unassigned penalties over the run. Credit: an interrupted route transition
  bootstraps from the pre-jump state and releases ownership; cutting it with `done=True` was
  implemented and reverted because congested continuation values (undiscounted −85 to
  −1,138 per vehicle) sit far below the −20 penalty, so a cut would reward being teleported
  (docs/fix_design_2026-12.md, row 2 of the implementation log); off-road time has no dense
  cost and no team charge, while a stopped vehicle pays, so a teleport can score slightly
  better than waiting (reproduced in the blocked design review: −29.38 vs −29.48 after 134
  steps); the [PUB] fallback clip can turn −35 into −20 (R-7). Protocol: [PUB] interrupts
  only off-road cases and has no inference callback; [HEAD] also interrupts same-step jumps
  and calls the controller cleanup; disabling only [HEAD]'s callback block
  (core/STR_SUMO.py:323-329) in cell 4024/1 reproduces the published 673.630 s and 1,621
  epochs instead of [HEAD]'s 675.183 s and 1,637 [CX3]. Reinsertion waits 5 edges before the
  next epoch in both. Fix: the deferred-bootstrap design (blocked by its own review) or, at
  minimum, an off-road counterfactual charge equal to a stopped vehicle's, one clip per event,
  and a pinned teleport protocol version for every comparison.

### Multi-agent collaboration

- **C-1 (M) Reservations are short-lived forecasts and order-dependent.** Changing only the
  controller's iteration to TraCI order moved detected-duration means from 297.1 to 288.4 s
  (4018/1) and 667.5 to 681.3 s (4024/1); 481/1,001 and 740/1,637 route decisions followed
  another route decision in the same step and saw its booking [CX3]. Junction coordination
  bookings are not replaced: a route pending books 1.0, an observing vehicle 0.5, and
  promotion or fallback adds another booking without removing the old one
  (core/shared_decision_policy.py:342-365, core/rl_training_pipeline.py:3824-3836,
  3950-3955), so one vehicle can appear as 1.5 or as competing intents; Layer B has no
  vehicle identity (core/coordination_throttle.py:145-181) [CX3]. Time decay 0.85 per
  step and pruning below 0.02; training iterates the TraCI list while inference iterates a
  set (core/rl_training_pipeline.py:3451-3453, core/STR_SUMO.py:180, 214); training filters
  open actions before priority sorting, inference after (:4430-4492, MAPPOController.py:
  1553-1590). Fix: one replaceable booking per vehicle and phase, with release on progress
  and cancellation and self-exclusion; deterministic or seeded order, compared fixed,
  reversed and permuted with and without Layer B and with a frozen within-step snapshot;
  one filtering sequence.
- **C-2 (M) Two coordination channels, not one.** Junction coordination features (nonzero in
  973/1,001 and 1,274/1,637 route states; zeroing them changed 130 and 90 choices [CX]) read
  pending junction reservations; route commitments seed only Layer B. Fix: route-level
  reservation features per candidate; ablate each channel separately.
- **C-3 (M) Background traffic is static and outside the welfare and team signals.** It
  never reroutes; it enters density (hence the observation and the critic's density slots)
  but not team slowness or the NYC metric. Fix: document; report all-user welfare as secondary; a background-routing
  sensitivity arm.
- **C-4 (L) The critic's central vector has a dead slot** (route open count always 0,
  :3534-3543, 4271) and no spatial queue or route-demand aggregates. Fix: add them.

### Pipeline and evaluation

- **E-1 (M) Selection optimizes a different statistic, clock and load than the test.** The
  key is lexicographic: completion, timeouts, then p90, then mean
  (core/rl_training_pipeline.py:2528-2555). With completion 100% and no timeouts, and p90
  continuous, selection is decided by p90 alone, while the paper's headline is the mean (the
  paper discloses the p90-first ranking, architecture.tex:190-194; AGENTS.md lists the mean
  first and is contradicted). Selection uses 5 fixed seeds lighter than test and
  detected-release durations; the deployed checkpoint is the best of 30 noisy evaluations.
  Checked: completion is 1.0 and timeouts 0.0 in all 30 selection rows, and episode 289 wins
  under both p90-first and mean-first keys, so the inconsistency did not change the
  published pick. Fix: a prespecified scalar (the reported mean, or a stated mean/p90 blend)
  on a fresh test-load block, computed from the same per-vehicle tripinfo endpoint and
  intended roster as confirmation, not StrSumo's live statistic: StrSumo records arrival one
  step late (311.086 vs tripinfo 310.086 s) and the horizon differs by one step between
  training (`range(4000)`) and inference (stops at step > 4000), which can decide whether a
  trip gets the 4,000 s penalty [CX3]; then re-score the 30 saved candidates.
- **E-2 (M) One training seed** (disclosed, discussion.tex:247-249). Fix: ≥ 3 seeds.
- **E-3 (M) Parallel rollouts would race on shared demand files** (route file from the shared
  config, removed and rewritten per episode; fast-mode config rewritten;
  core/rl_training_pipeline.py:2866-2881, core/target_vehicles_generation_protocols.py:
  499-511, core/STR_SUMO.py:48-59). Fix: worker-private paths and demand hashes first.

## 3. Training vs inference parity

| aspect | training | inference | status |
|---|---|---|---|
| time-feature denominator | 4000 | 2000 | **mismatch (S-1)** |
| `start_time` | scheduled release | first detection | **mismatch (S-1)** |
| action | sampled | argmax | by design (P-2) |
| Layer A veto | absent | on in `mappo_on` | mismatch (T-2) |
| density refresh | every 4 steps | every step | mismatch (S-2) |
| vehicle order | TraCI list | set | mismatch (C-1) |
| open-action filtering | before priority sort | after | mismatch (C-1) |
| pending on edge change | always popped | observe-phase kept | mismatch (T-4) |
| loop history | length 12, all observed edges; loop signals recorded on pending transitions only | length 10 deque incl. new edge (effective window 5–9) | mismatch (T-1) |
| guard in selection | n/a | greedy selection on, stochastic selection off | mismatch (T-2, P-2) |
| lane target | feasibility nearest, execution first compatible | same | shared defect (T-5), not a parity gap |
| all-masked rows | logits unmasked (critic-only only) | index 0 (unreachable today) | latent (N-4) |
| SUMO options | fast mode only strips `<output>` (core/STR_SUMO.py:48-59); explicit `--seed`; defaults | same net, begin/end, defaults; explicit `--seed` | same launch options. Effective model [CX3]: 1 s steps, departLane best_prob, departSpeed avg, unlimited insertion delay, lane-change mode 1621, speed mode 31, LC weights 1, collision and jam teleport 300 s; insertion delay 40.7 s static vs 13.7 s `mappo_on` |
| step horizon | `range(4000)` | stops at step > 4000 (untrained arm reaches 4001) | off-by-one (E-1) |
| live arrival clock | n/a | StrSumo records arrival one step after tripinfo (311.086 vs 310.086 s) | off-by-one (E-1) |
| teleport cleanup [HEAD] | keeps cooldowns, last seen edge | clears both | mismatch |
| teleport protocol [PUB] | off-road only | no callback | see T-7 |

## 4. Code vs paper / docs

| statement | finding | status |
|---|---|---|
| "dominant reward terms are in travel-time units" (architecture.tex:84) | base time 16–19% of signed dense totals; density 51% (disclosed as shaping) | partly supported |
| "explicit cooperative credit-assignment term" | small signed mean, not small per step | not a contradiction |
| "+50 (8 less after a teleport)" | nominal constants right; delivered credit clipped (assisted −8 on the ±20 clip, patch re-clip, [PUB] fallback inversion) | delivered credit contradicted |
| route candidates pruned of loops (architecture.tex:132-136) | route epochs bypass pruning; cyclic commits measured | contradicted |
| guard reverts a detour "near capacity" whose "relief is within noise" (architecture.tex:136-138) | whole-route max nearly always saturated; 32/91 vetoes with relief < −0.01 | capacity unsupported; noise band contradicted |
| detour bonus and 60% refund only if relief clears a threshold, other detours penalized (architecture.tex:89-92) | threshold falls with congestion and can be negative | underspecified, misleading |
| "advantages stay in real reward units" (architecture.tex:53-54) | standardized before the surrogate | contradicted (P-5) |
| "SUMO handles all low-level dynamics (... lane changing ...)" (architecture.tex:6-7) | junction layer issues `changeLane` for non-owned vehicles | overstated (T-5) |
| untrained control: random actor weights (architecture.tex:211-212) | zeroed biases, unlike training init | control-design limitation (N-5) |
| AGENTS.md: tune `lane_change_defer_limit` per network | defined (junction_decision_engine.py:100) but never read; same for `observe_timeout_steps` (:106) | contradicted (T-5) |
| AGENTS.md: per-step time cost dominant | see first row | contradicted |
| AGENTS.md best-checkpoint priority (mean before p90) | code ranks p90 before mean, so p90 decides | contradicted (the paper itself discloses p90-first) |
| "dominant" reward terms | equal signed shares do not show gradient dominance | qualify by the statistic used |

## 5. Recommended order of fixes

Rules. (1) Every shipped fix changes training and inference together; an inference-only fix
(as Layer A is today) is a new mismatch. (2) Each experiment changes one mechanism; a
combined release is labeled a package comparison. (3) Variants are judged against a matched
baseline, not against Dijkstra. (4) Training reseeds demand and SUMO by episode
(core/rl_training_pipeline.py:2970-2987), so varying only the torch seed measures
initialization and sampling variation on one curriculum; say so or vary the curriculum.

Stage 0, reference and measurement (before anything else):
1. Pin the reference harness: the 600-cell [HEAD] rerun (tmp_review_2026-12/
   head_eval_2026-12-19/) with manifest and hashes, a pinned teleport version (T-7 changes
   results), and the guard setting stated.
2. Selection harness: per-vehicle tripinfo endpoint, intended roster, 4,000 s penalty, one
   step horizon (E-1); disjoint training, selection, development and confirmation blocks.
3. Ownership-aware execution audit (T-5): prefix checks end at ownership release, route
   replacement, teleport or terminal; classify [HEAD]'s 123 mismatches.
4. Passive instrumentation (no credit changes): optimizer logging (P-1); reward components
   by magnitude, variance and advantage contribution, executed route-balance payments by
   relief sign (R-2, R-3, R-4); terminal and interruption credit before/after per event and
   recipient (R-7); a complete on-road clock including internal-edge gaps, terminal and cap
   reconciliation (T-3); coverage from the intended roster (T-6); loops by ownership and arm
   (T-1); guard predicates (T-2); booking membership (C-1).

Stage A, existing checkpoint, frozen weights (diagnostics with the selection caveat of S-1;
each reported with estimate and CI):
1. S-1 parity: done (section 2).
2. S-2 density cadence, C-1 iteration order (fixed, reversed, permuted; with and without
   Layer B) and filtering sequence, T-4 pending state machine, matching training behaviour.
3. T-2 guard: score all 30 saved candidates with the guard on and off on identical selection
   scenarios with the Stage 0 harness, then cross-evaluate both winners under both settings
   on a separate block. Pre-sampling masking is not a Stage A item.
4. T-1 cycle fallback hierarchy: diagnostic only; it changes action support, so it cannot
   show the value of a trained policy.

Stage B, retraining, with an arm-by-switch matrix published before any run:
- Common baseline: published configuration + parity fixes (S-1, S-2, C-1, T-4) + N-4
  value-only interface + guard off everywhere (training has no guard) + pinned teleport
  version. Every behaviour-changing prerequisite belongs in this named baseline.
- Single-switch arms against it: (1) cycle filtering (T-1) alone; (2) feasible reference and
  filter-then-diversify (S-3) alone, with index-0 and untrained arms rerun (N-5 factory);
  (3) raw-metric actor encoding with the legacy reward/guard view frozen (S-6) alone;
  (4) per-candidate first-turn features (S-4); (5) fixed input scaling (N-2); (6) terminal
  single clip (R-7), patch and assisted clip switchable; (7) reward: working switches (R-1),
  then route balance off or relief-only (R-4), alpha 0 (R-3), density-off (R-2), time-only
  labeled "observed owned-time cost" (R-2); (8) separate value heads at matched optimizer
  budget (P-3); (9) singleton masking (P-4). (10) Discount fix (R-5) only after the Stage 0
  clock is complete, and its claim restricted to audited uninterrupted segments while the
  teleport redesign stays blocked.
- When an arm's winner is folded in, build a new matched baseline, or label the result a
  package comparison.

Statistics, frozen before confirmation demand is generated: the full list of
variant-minus-baseline contrasts and their directions; alpha and the Holm family (exactly
those contrasts); safety margins (completion, teleports, loops) as gates; seed schedules;
a complete paired training-seed × scenario × SUMO-repeat grid; a crossed-effects analysis or
a bootstrap that resamples training seeds and scenarios independently, with per-seed
results and an explicit small-seed limitation. Selfless_routing/reproduce/
analyze_attribution.py has no training-seed dimension and cannot be reused as is. The
existing 20 scenarios are development data; confirmation uses a new block untouched until
the arms are locked.

Paper corrections independent of code (section 4): delivered terminal credit vs "+50 (8
less after a teleport)"; the detour-shaping threshold; loop pruning for route epochs; the
guard predicate; advantages standardized; lane control not SUMO-only; the untrained control's
initialization.

## 6. What this review does not show, and what stays open

- Effects: S-1 is the only full parity experiment (not significant, not excluded); T-2 has
  the paper's existing guard ablation; T-7 has one-cell protocol sensitivity. No other
  finding has a measured travel-time effect. Perturbation counts measure sensitivity, not
  performance; R-4 counts are available payments, not executed ones.
- Re-verified by Claude: S-1 mechanics, effect and CI; T-1 cyclic counts and avoidability;
  the raw-density slot; the R-4 acceptance rule; P-1 Adam counters; E-1 selection tie; R-1
  flag usage; the unused defer controls; SUMO launch options; the paper text for R-4, T-1,
  T-2, E-1, P-5 and T-5. Other [CX]/[CX2]/[CX3] numbers are Codex's and not re-run.
- Open after round 3 (no fourth round was run): the coordination-feature audit (four global
  and twelve directional features, saturation and stale intent); the effective SUMO model
  beyond launch options (vehicle types, junction keep-clear, signals) and insertion delay by
  arm and origin; internal-edge `setRoute` validity (not established as a failure); the
  incidence of the [PUB] interruption-fallback inversion; classification of [HEAD]'s 123
  prefix mismatches. Codex's final verdict was "needs attention"; its blocking factual
  corrections are applied above, and the protocol items are written into section 5 as
  requirements, not yet implemented.

## 7. Round log

- Round 0 → 1 (advisor review 1): reward map corrected; first actor decision on the 5th edge;
  Layer A downgraded; PPO claims re-based on CSV; R-1 rewritten after the paper's disclosure;
  traffic layer measured; parity and code-vs-paper tables added.
- Round 1 → 2 (Codex review 1, tmp_review_2026-12/codex_rl_review/out_r1.txt; key claims
  re-verified in code by Claude: the 2000 vs 4000 denominator, start-time overwrite and the
  partial ablation switch): P-1 reversed (KL stopping binds per minibatch); evaluation has 5
  SUMO seeds per scenario, not 30; protocols labeled [PUB]/[HEAD]; new H findings S-1
  (time-feature parity), R-1 (broken ablation switches), T-3 (trajectory integrity); Layer A
  capacity test shown vacuous; R-1/R-2 of round 1 softened (signed totals ≠ gradient
  influence; team term large per step); R-5 and R-6 corrected; ownership ratio is not a
  partition; pending timeout is 32 steps first; T-4/T-5/C-1/C-2/C-3/E-3 added; S-1 of round 1
  replaced by S-4 (base matters).
- Round 2 draft (advisor review 2): S-1 measured end to end (no effect, downgraded to M);
  T-1 counts re-verified; R-1 and T-3 downgraded to M under the severity rule (published
  run did not use the flags; integrity breaks are rare); P-1 quantified (about 10% of steps);
  E-1 tie checked (no effect on the pick); S-6 density saturation and free-flow candidate ETA
  added as H (later M); network findings N-1 to N-3 added; fix order (section 5) drafted.
- Round 2, Claude checks after the advisor review of the partial round: S-6 measured from buffer dumps (relief
  features still vary; downgraded to M); T-1 cyclic commits all avoidable (acyclic feasible
  candidate always present); S-1 selection caveat; R-1 disclosure read; section 5 rewritten
  (prerequisites E-1/E-3 first, inference-matches-training rule, encoder-only density
  rescale, one baseline retrain then variants, teleport design excluded).
- Round 2, Codex (partial, out of credits): hard timeouts are all passive lane-now [CX2];
  forced-revisit lanes exist on NYC, so cycle rejection needs a fallback [CX2].
- Round 2, Codex rerun in full (tmp_review_2026-12/codex_rl_review/out_r2.txt; the truncated
  first attempt is out_r2_truncated.txt): severity rule clarified (H-claim); T-2, R-4, R-7
  raised to H-claim (paper descriptions contradicted; R-4 rule verified in code); S-1
  neutrality claim replaced by CI (re-verified); S-6/N-2/C-3 corrected for the raw density
  slot (verified); T-1 fix replaced by a fallback hierarchy (history-avoiding filter empties
  15/50 epochs [read as a fraction; corrected in round 3 to 15/1,001 and 50/1,637]); T-5/T-6
  rewritten (hard timeouts look like queueing; lane target mismatch;
  unused defer controls); N-4 all-masked path, N-5 untrained-control init, T-8 unreachable
  revisit test added; P-1 clip wording and P-3/R-5 fix caveats; E-1 paper disclosure noted;
  section 5 rewritten (reference harness, one family per experiment, baseline contrasts,
  crossed seeds, fresh confirmation block, guard removal vs masking).
- Round 3 prep (advisor review 4): H-claim applied uniformly (T-1); N-5 severity justified;
  T-1 fix narrowed with PROBE4; Stage 0 cites the existing reference rerun; unused defer
  controls confirmed by grep; SUMO option parity checked; round log reordered.
- Round 3, Codex (tmp_review_2026-12/codex_rl_review/out_r3.txt): history-filter failure
  corrected to about 2% (15/1,001 and 50/1,637), not a third; summary no longer says only S-1
  was measured (T-2 ablation, T-7 sensitivity); [PUB] prefix mismatches explained as audit
  errors; paper verdicts qualified (T-2 noise band contradicted, capacity unsupported; R-4
  underspecified and misleading; R-7 delivered credit, plus a [PUB] fallback inversion); P-5
  advantage standardization and the lane-control overstatement added (paper text verified);
  T-5 marked shared; T-6 lower bound raised; C-1 order sensitivity and duplicate bookings
  added; R-3 recorded credit not zero-sum; E-1 clock and horizon off-by-one; section 5
  rewritten again (selection harness before guard reselection, single-switch arms with a
  guard-off common baseline, complete on-road clock before R-5, frozen statistics spec with
  crossed seeds and a fresh confirmation block). Stopped after round 3 as planned.
