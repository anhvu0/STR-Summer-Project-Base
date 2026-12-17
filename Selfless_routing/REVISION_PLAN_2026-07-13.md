# Revision plan, round 2 — post-external-review (2026-07-13)

Successor to `EXPERIMENT_PLAN.md` (round 1, E0–E6; E5 delivered the Braess result).
This round repairs the soundness issues found by two external reviews (both
fact-checked against the code — every claim below marked "verified" was confirmed
by direct inspection) and adds the experiments needed to attribute the Braess gain
to MARL and to measure sacrifice. Work items are R0–R7.

## 1. State snapshot

- **Branch**: `revision-2026-07-braess`. Paper: `Selfless_routing/main.tex` +
  `Content/*.tex`, AAAI-27 format, 7 pp content + refs on p.8 (compliant).
- **Production model**: `configurations/model/mappo_policy_braess_marginal_noskip.best.pt`
  (marginal-cost reward, `--team-reward-mode marginal`, 50 ep; CORRECTED 2026-07-13:
  the head-to-head behind Table 3 used the *noskip* checkpoint, not
  `mappo_policy_braess_marginal.best.pt`, which is a weaker run).
  Difference-reward model: `mappo_policy_braess.best.pt.bak_difference`. Head-to-head
  script: `scratch_braess/eval_headtohead.py`.
- **Current headline (Table 3)**: Braess MAPPO-marginal median 345.1 s vs
  Dijkstra-dynamic 423.2 s, 19/20 seeds, p<0.001; "59% of coordination gap"
  with T_DUE=406, T_SO=303 from `diag_braess_due_so.py 240 1.5`.
- **Environment**: run everything with `SUMO_HOME=<sumo> PYTHONPATH=. .venv/bin/python`.
  Braess eval: `eval_braess_inference.py [model.pt] [n_seeds]` (held-out seeds
  7000–7019, spawn 1.5 s, 240 vehicles, seed-pinned). NYC attribution: 20 scenarios,
  seeds 4010–4029, 5 SUMO-seed replications (`Selfless_routing/reproduce/`).
- Do NOT use `--skip-forced-route-epochs` on Braess (verified: hurts, starves
  diamond-2 learning).

## 2. Verified issues ledger (all confirmed in code)

Soundness (these make the current headline number invalid as stated):
1. **Metric mismatch**: T_DUE/T_SO references use tripinfo `duration + departDelay`
   (`diag_braess_due_so.py:46`); all eval arms measure harness "detected release →
   arrival", i.e. exclude departDelay (`eval_braess_inference.py` docstring,
   `core/STR_SUMO.py:~231`). The "gap captured" fraction mixes the two.
2. **Mean/median mislabel**: paper says "−66 s median"; `eval_braess_inference.py:102`
   computes `mean(diffs)`. With means and fixed refs: (406−358)/(406−303) ≈ **46–47%**,
   not 59%.
3. **SO reference loose**: grid pb∈{0,.1,…,.5}, up/down forced even, fixed interleave
   (`diag_braess_due_so.py:~94`). SO estimate is an upper bound on SO cost ⇒ reported
   captured-fraction is an upper bound on the true fraction.
4. **Welfare metric counts controlled vehicles only** (`core/STR_SUMO.py:224`).
   NYC (450 controlled + 150 background): externality displacement onto background
   traffic is unruled-out. Braess (240 controlled, no background): unaffected.

Manuscript/implementation mismatches (text is wrong, code is fine):
5. **Candidate 0** is the *structural* shortest route with *free-flow* ETA
   (`core/route_candidate_generator.py:~397–466`), not "congestion-aware shortest"
   as `architecture.tex` claims. Also weakens the NYC `MAPPO-index0` interpretation.
6. **Actor observes global info**: network-wide density stats
   (`core/shared_decision_policy.py:378`), route-level densities, reservation
   features (passed at deployment via `controller/MAPPOController.py:~1582`).
   "The actor never peeks" is false; it is decentralized *action selection* over
   centrally aggregated summaries + communicated intents.
7. **Marginal-cost reward is a shaped proxy**: VAR/bottleneck edges found by a
   topological rule (1-lane, ≥150 m — `core/rl_training_pipeline.py:~183`) that the
   code comment admits was chosen to select f_up*/g_dn* and exclude the 50 m CROSS
   connectors; `vehicles_behind` counts controlled followers; background omitted;
   per-step cap 0.6; plus other shaping terms (base step cost, arrival +50,
   teleport −40, congestion-gated detour refund). Not an exact Pigouvian externality.
8. **Figure hard-coded**: `Selfless_routing/reproduce/make_braess_figure.py` has
   `tt=[421.1,423.2,345.1]`, `coord=[1.00,1.34]`, `T_SO=303` as literals.
9. Hyperparameter provenance: verify paper Table 1 (κ=12 s, η=0.015, B=30,
   "detour refund 0.6") against executed configs / `.meta.json` — note the code's
   `marginal_cost_per_step_cap=0.6` is a different 0.6 than the detour refund.
10. `ReproducibilityChecklist.tex` unfilled; checkpoint metadata inconsistencies.

What SURVIVES (do not concede these):
- The 19/20 paired Wilcoxon vs Dijkstra-dynamic is internally valid (all arms,
  identical harness, identical metric). The qualitative two-regime result stands.
- Information asymmetry favors MAPPO on Braess: the policy wins while its
  candidates carry only free-flow ETAs vs the replanner's live travel times.
- NYC cross-check stands: solver-measured 12% info gap ≈ replanner's measured 12.2%.

## 3. Claims policy (until the corresponding R-item lands)

| Never say | Say instead |
|---|---|
| "recovers most of the gap" / 59% | "roughly half (upper bound; see R1/R2)" |
| "−66 s median" | "−66.5 s mean paired difference" (or recompute the median) |
| "candidate 0 is the congestion-aware shortest" | "structural shortest, free-flow ETA; live densities enter via candidate features" |
| "the actor never sees global information" | "decentralized action selection over centrally aggregated density summaries and communicated route intents" |
| "exactly the same information as the replanner" | "no more cost information than the replanner (coarser: free-flow ETAs)" |
| "Pigouvian marginal-cost price" (unqualified) | "marginal-cost-inspired externality proxy" |
| "selfless" as demonstrated | "coordinated"; selfless only after R3 measures sacrifice |

## 4. Work items

### R0 — Manuscript alignment (text-only, ~1 day, do first, no compute)
Apply the claims policy to `Content/architecture.tex` (cand-0 ~l.50; CTDE claim
~l.63–80; reward §; guardrails §), `Content/discussion.tex` (−66 s; "most of");
`Content/conclusion.tex` ("most of it"); abstract + intro (59% → "about half",
info-parity wording). Add a short explicit communication-model paragraph (what is
aggregated globally, update cadence, V2X feasibility — this also gives the stray
802.11bd paragraph a job). Disclose controlled-only welfare metric + NYC caveat.
State the SO-upper-bound direction. Fix item 9 (verify Table 1 values vs configs).
**Acceptance**: no sentence in the paper contradicts the code.

### R1 — One welfare metric everywhere (small code + eval reruns, ~1 day)
- Enable tripinfo output in the eval harness path; parse `duration + departDelay`
  over ALL road users for every arm in `eval_braess_inference.py`; keep the harness
  metric as a secondary column.
- Recompute Table 3 on the consistent metric: means + bootstrap CI primary;
  medians, p90, gridlock count secondary. Recompute gap-captured (expect ~45–50%).
- Generate a `numbers.tex` macro file from raw eval artifacts; rewrite
  `make_braess_figure.py` to read those artifacts (kill the literals).
**Acceptance**: every number in Table 3/Fig 2 derives from one metric definition
and regenerates from raw outputs.

### R2 — Validate the references + NYC all-user welfare (hours of compute)
- Tighter SO: pb step 0.05 over [0,0.6], per-diamond independent pb, allow uneven
  up/down; report the grid curve. Expect T_SO to drop a little (fraction drops —
  report honestly).
- DUE residual: quantify how far the rerouting-device proxy is from equilibrium —
  sampled one-vehicle best-response deviations (or shortest path on realized
  time-varying costs); report median/max regret; show stationarity vs rerouting
  period.
- NYC: recompute attribution deltas over all road users (tripinfo) to test
  background-displacement (issue 4). Expected small, but must be shown.
**Acceptance**: DUE has a stated equilibrium residual; SO from a ≥3× finer, less
restricted search; NYC Δ holds under all-user welfare.

### R3 — Sacrifice accounting on Braess (adapts round-1 E4; logging + analysis, days)
- Per-decision log: chosen index, predicted ETA delta vs candidate 0 (predicted
  private sacrifice), executed route; per-vehicle realized TT.
- Same-seed vehicle pairing MAPPO vs Dijkstra-dynamic: harmed fraction, sacrificed
  seconds per harmed vehicle, beneficiary gains, net fleet gain, max/p95 sacrifice,
  fairness (Gini). Altruism efficiency = fleet-seconds saved per sacrificed second.
- Game-theoretic sacrifice: best-response regret under MAPPO's realized flows
  (sampled deviation sims); fraction with positive regret.
- Expected honest outcome: nearly everyone beats their DUE time — coordination
  without net individual harm relative to equilibrium; sacrifice exists only vs
  unilateral deviation. Either outcome serves the title; define
  selfless = individually costly ∧ socially beneficial, then report the measurement.

### R4 — Learning-necessity baselines (MAKE-OR-BREAK; eval-only + demand sweep)
Identical protocol (same harness, seeds 7000–7019, R1 metric):
1. **Fixed-split controller** — deploy R2's best split as routes.
2. Random/hash split (uniform assignment, no tuning).
3. Toll-based Dijkstra-dynamic — live travel time + queue-proportional penalty on
   VAR edges (non-learning marginal-cost router; uses the same 1-lane≥150 m rule).
4. (Optional) STR-style heuristic (Dai et al. 2019).
5. **Demand-shift sweep**: spawn ∈ {1.2, 1.35, 1.5, 1.8, 2.1} s × arms
   {MAPPO@1.5-trained, fixed-split@1.5-tuned, toll router, Dijkstra-dynamic,
   static}; optionally one OD-pattern variation.
**Decision point D1**: fixed split ≥ MAPPO everywhere incl. shifts ⇒ reframe
(apparatus + cautionary result, learning not yet necessary). MAPPO ≥ fixed split
off-nominal ⇒ strong claim: "learned coordination recovers ~half the measured gap
AND adapts where fixed assignments break."

### R5 — MARL attribution ablations on Braess (training: ~4–6 × 50 ep)
Braess analogue of NYC Table 2, all through the standard protocol:
α=0 (selfish reward, trained); shared team reward (expected weak per round-1
bottleneck diagnosis — still tabulate); untrained actor; index0-only (eval-only);
no-route-reservation; optional no-guardrails.
**Acceptance**: a table attributing the gain across stack / training /
cooperative-term / reservation.

### R6 — Learning reliability (training: 5 × 50 ep; start early in background)
5 independent training seeds of the production config; distribution of held-out
performance, best-epoch location, gridlock/timeout rates. Make the three-way seed
split explicit in the paper: training seeds / checkpoint-selection block /
final test block (7000–7019 untouched until last). Tail metrics (p90/p95,
gridlock probability, CVaR-90) in every table.

### R7 — Dose–response third point (optional this cycle)
The bottleneck map (measured true coordination gap ~1.07, between NYC 1.00 and
Braess 1.34) is a cheap third point for a "MARL advantage vs measured coordination
gap" plot — needs a trained policy there (two prior reward modes failed; the
marginal reward was designed for exactly this — timebox one attempt). A realistic
high-PoA network is next-cycle work.

## 5. Order

```
Week 1   R0 (text)  +  R1 (metric)  +  R2 (references)     [start R6 training in bg]
Week 2   R3 (sacrifice)  +  R4 (baselines + demand sweep)  -> Decision D1
Week 2-3 R5 (ablation trainings)  +  R6 evals
Week 3   rewrite per D1; regenerate all numbers via numbers.tex; fill
         ReproducibilityChecklist.tex; fix checkpoint .meta.json
```

Rationale for the order (agreed with both reviews): definitions and measurement
before references, references before baselines, baselines before ablations,
reliability throughout, new networks last. R1+R2 share compute; R3 reuses R1's
runs with extra logging; R4 is eval-only except the sweep.

## 6. Progress ledger (2026-07-13)

- **R0 DONE**: claims policy applied to all tex; kappa corrected to 0.30 (executed
  value; "12 s" was untraceable); communication-model paragraph added; welfare and
  SO-bound disclosures in. Final page-budget trim deferred until numbers freeze.
- **R1 DONE**: `eval_braess_inference.py` reports tripinfo duration+departDelay over
  all users (primary) + harness metric (secondary), hard-requires PYTHONHASHSEED=0,
  writes per-seed artifacts; `reproduce/braess_numbers.py` -> `numbers.tex`;
  figure reads artifacts. Production result on unified metric: MAPPO-marginal
  mean 342.2 / median 340.6, beats Dijkstra-dynamic 20/20, p~1e-6, -79.7 s.
- **R2 DONE**: tightened T_SO = 289.4 (per-diamond pb step 0.05, uneven split; best
  pb=0, 45/55); duaIterate DUE = 391.7 (device proxy 406 kept secondary);
  coordination gap 1.35; gap captured 48% mean / 50% median. Device-proxy
  best-response residual: median 130.5 s (85% > 5 s) -> quote duaIterate as DUE.
- **R3 half-done**: `scratch_braess/braess_sacrifice.py` (pairing). Difference model:
  48% harmed (mean 62 s), 51% gain (mean 211 s), efficiency 3.6, Gini 0.10 vs 0.22.
  Production version + per-decision predicted-sacrifice log (STR_DECISION_LOG)
  running via `scratch_braess/post_r6.sh`.
- **R4 in flight**: `controller/SplitAndTollControllers.py` + `eval_braess_baselines.py`
  (FixedSplit = R2 best, RandomSplit, TollDijkstra); nominal + demand sweep
  {1.2,1.35,1.8,2.1} queued in post_r6.sh -> decision D1.
- **R6 DONE** (5 seeds, ~13 min each, `--torch-seed` added): all 5 reach
  win-rate 1.0 checkpoints on the selection block (frozen TT 329.8-337.4); best
  epochs 4-19. Held-out (7000-7019, unified metric): every seed 20/20 vs
  Dijkstra-dynamic, mean paired d in [-79.6, -82.2] s, p~1e-6. Learning is
  reliable across training seeds. Determinism: deterministic arms reproduce
  byte-identically run-to-run (stoch arm now also seeded).
- **R3 DONE (production)**: 46.6% of vehicles harmed vs own Dijkstra-dynamic time
  (29.7% by >30 s; mean sacrifice 56.4 s, max 380 s), 51.5% beneficiaries (mean
  gain 205.9 s), net fleet gain 79.7 s/veh, altruism efficiency 4.04 gained-s per
  sacrificed-s, Gini 0.102 vs 0.219 (MAPPO fairer). Sacrifice is REAL: the
  "selfless = individually costly and socially beneficial" definition is met for
  ~47% of the fleet. Per-decision predicted-sacrifice log:
  artifacts/braess_decisions_marginal_noskip.csv.
- **R4 DONE -> DECISION D1 = REFRAME BRANCH**: at nominal demand FixedSplit
  (R2's tuned split deployed through the harness) reaches mean 301.6 s, BEATING
  MAPPO (342.2) on 20/20 seeds; and it stays ahead across the whole demand sweep
  (spawn 1.2/1.35/1.8/2.1: 320.5/309.8/290.8/284.0 vs MAPPO 378.2/365.7/310.7/296.3).
  MAPPO beats every ADAPTIVE selfish arm 20/20 (RandomSplit 419.3, TollDijkstra
  386.0, Dijkstra-static 419.0, Dijkstra-dynamic 421.9) but not the tuned fixed
  assignment. Ordering: replanning < toll heuristic < learned coordination <
  tuned fixed split ~= SO. Caveats for the write-up: the fixed split is tuned by
  an oracle grid search on the test network/metric (it is essentially the SO
  reference deployed), and the sweep varies demand level only, not OD pattern.
  Paper framing per D1: apparatus + honest attribution; learned coordination
  recovers ~half the gap and dominates all adaptive baselines, but a cheaply
  tuned static assignment recovers ~all of it on this network, so learning is
  not yet NECESSARY here (OD-shift robustness is the open question R7/next cycle).
- **R5 DONE** (`eval_braess_ablations.py`, artifacts/braess_ablations.csv; alpha0 +
  shared checkpoints in configurations/model/r5/). Attribution on Braess, unified
  metric, vs Dijkstra-dynamic 421.9:
  MAPPO 342.2 (20/20, p~1e-6) | index0 419.0 (n.s.) | untrained 412.0 (n.s.) |
  no-reservation 378.6 (17/20) | no-guard 336.2 (20/20) | alpha0 345.8 (20/20) |
  shared 354.2 (19/20).
  Pairwise vs production: alpha0 -3.6 s n.s. (p=0.33 two-sided), shared n.s.,
  no-guard +6.1 s n.s. (guard mildly hurts here), no-reservation -36.4 s,
  20/20, p~1e-6 (the ONLY significant stack component).
  READ: the gain = trained density-aware candidate scoring + route reservations
  (coordination via communicated intents); the EXPLICIT cooperative reward term
  (marginal-cost or difference) is not the driver. Combined with D1, the honest
  story: apparatus + trained coordination-by-communication captures ~half the
  gap; Pigouvian-style pricing adds nothing measurable; a tuned static split
  still captures ~all of it.
- **R7**: not started (optional this cycle).
## 7. Round-3 review (2026-07-13, post-rewrite) — verified issues -> R8

All checkable claims CONFIRMED against code/artifacts (score moved 3-4 -> 5/10,
"borderline"; 6/10 reachable with fixes). Paper text NOT yet edited for these.

- **R8.1 alpha=0 is NOT purely selfish** (`core/rl_training_pipeline.py`:
  `_team_congestion_cost` returns 0 at alpha<=0, but compute_reward keeps:
  0.005*edge-density, system_congestion_scale=0.04 above-mean pressure,
  externality_pressure_scale=0.015, selfless_delta reward (scale 0.35, clip 3.0
  = the congestion-gated 60% relief refund!), coordination_pressure_penalty=0.35,
  tail shaping). Fix wording ("removes the explicit team term"; NOT "purely
  selfish") + optionally train a true-selfish arm (all social shaping zeroed).
- **R8.2 demand mismatch**: harness arms = 240 controlled + 5 random background
  (tripinfo_n 241-245; `eval_braess_inference.py` num_random_vehicles=5); refs
  (duaIterate trips = exactly 240, SO grid, static) = 240, no background. ~2%
  extra demand in arms; partly explains FixedSplit 302.6 vs T_SO 289.4. Fix:
  disclose now; for exact parity rerun either refs or all eval arms matched.
- **R8.3 sacrifice is regime-level**: pairing shows allocation-level sacrifice,
  not that harmed vehicles = those who took predicted-costly detours. Data to
  close this EXISTS: join artifacts/braess_decisions_marginal_noskip.csv
  (predicted ETA delta + chosen index per decision) with the per-vehicle
  pairing. Analysis-only, no new sims. Until then soften "genuinely selfless".
- **R8.4 efficiency aggregation**: 4.21 = mean of per-seed ratios; pooled
  sum(gain)/sum(sacrifice) = 4.04. Quote pooled or label as mean per-seed.
- **R8.5 Table 1 is NYC-only**: Braess production + all R6 seeds used
  --actor-lr 1e-3, --update-epochs 8, --min-transitions-per-update 1024,
  entropy end 0.05 (train_rl default; r6_train_seeds.sh passes no entropy flag).
  Table 1 says 3e-4 / 4 / 512 / 0.10. Needs NYC and Braess columns.
- **R8.6 non-significance != equivalence**: alpha0/shared = ONE training run
  each; p=.33/.67 does not show equivalence. Reword ("no significant difference
  detected in single-training-run ablations"); optionally rerun both reward
  ablations across the 5 torch-seeds (~2.2 h + evals).
- **R8.7 reward-units overclaim**: "no arbitrary conversion factor"
  (architecture.tex ~l.86) vs many heuristic coefficients. Soften.
- **R8.8 DUE/SO language**: due_regret.py validated (rejected) only the DEVICE
  proxy, not the duaIterate solution; SO search is coarse-to-fine (stage-1 pb
  step 0.1 x u in {.4,.5,.6}, stage-2 +-0.05 at 0.05 step), not exhaustive.
  Say "estimated coordination gap"; optionally run best-response probe on the
  duaIterate routes.
- **R8.9 related work**: add + verify RouteRL, Markov-routing-games MARL
  (Shou & Di), scalable MARL traffic assignment, Sharon et al.
  self-interested+compliant; position novelty as the evaluation/attribution
  apparatus (needs web verification of exact citations).

Order: wording fixes (R8.1/3-soften/4/5/6/7/8) are page-budget-neutral-ish and
pre-submission mandatory; experiments (R8.1b true-selfish, R8.2 parity rerun,
R8.3 decision-level join, R8.6 seed-replicated ablations) before/with R7.

- **R7 DONE (2026-07-13 evening)**: bottleneck map (from mappo_benchmark_map,
  files checked out into this branch) trained with the MARGINAL reward
  (braess production hypers, cadence 2, 300+100 veh, spawn 1.0, 50 ep,
  PYTHONHASHSEED=0): FIRST policy to learn on this map (prior difference/shared
  runs flat). Best ckpt ep29 (configurations/model/mappo_bottleneck_marginal.best.pt).
  20 test seeds (7000-7019, scratch_braess/eval_bottleneck_baselines.py):
  MAPPO 218.3 mean beats Dijkstra-dynamic 297.3 on 20/20 (paired -79.0 s,
  p~1e-6), TollDijkstra 233.9 on 19/20 (p=7e-5); FixedSplit(40/30/30 untuned)
  196.7 still ahead 20/20. References DEMAND-MATCHED through the harness
  (348 road users, tripinfo metric, seeds 7000-7002):
  T_SO=192.4 (50/30/20, coarse-to-fine grid, eval_bottleneck_so_grid.py),
  T_static=312.1 (all-on-A), T_DUE=231.9 (empirical Wardrop split 70/20/10,
  residual 10.5 s on trip duration, bottleneck_ue_from_grid.py; duaIterate
  FROZE at all-on-A: the queue is insertion backlog, invisible to edge costs).
  Coordination gap 1.21, info gap 1.35; MAPPO captures 34-37%, lands below the
  equilibrium. Dose-response now monotone: 1.00 -> 0%, 1.21 -> ~1/3,
  1.35 -> ~1/2. \Bneck* macros emitted by braess_numbers.py.
- **R8 wording pass + REFRAME DONE (2026-07-13 evening)**: user directive:
  center the paper on MARL's significant role in selfless routing + the three
  research questions; novelty positioning relaxed (R8.9 citations deferred).
  Applied R8.1 (alpha=0 = "explicit team term removed", base social shaping
  disclosed in reward section + ablation), R8.2 (demand asymmetry disclosed in
  welfare paragraph; bottleneck refs demand-matched by construction),
  R8.3 (sacrifice = allocation-level, per-decision attribution left open),
  R8.4 (SacEfficiencyPooled=4.04 macro added; both quoted), R8.5 (Table 1 now
  NYC/Braess columns, verified from train_rl defaults + r6 script + phase2b
  handoff: NYC 3e-4/4/2048/0.15->0.10/150ep, Braess 1e-3/8/1024/0.15->0.05/50ep),
  R8.6 (single-run non-significance wording), R8.7 (reward-units softened),
  R8.8 (estimated coordination gap; coarse-to-fine SO; iterated DUE not
  best-response-checked). Table 4 (sweep) dropped to fund R7 content (numbers
  kept inline + artifacts); intro rewritten around Q1-Q3; contributions
  reordered (MARL result first, honesty+protocol last). Content ends p.7,
  references on p.8, 0 errors, no em dashes.
- **REWRITE DONE (2026-07-13)**: paper fully rewritten under D1. `main.tex` now
  `\input{numbers}`; every Braess number in the text/tables is a
  `\Braess*` macro from `reproduce/braess_numbers.py` (which now also emits
  sweep, ablation-delta, and exact Wilcoxon p-value macros). Table 3 rebuilt
  with all 7 arms + gap-captured + wins/p; new Table 4 (demand sweep) and
  Table 5 (ablations); new subsections: necessity (D1), sacrifice (R3),
  ablations (R5), reliability (R6). Fig 2 regenerated from artifacts with
  FixedSplit bar. Legacy removed: tikz pipeline figure, RQ quote block,
  synthesis subsection, stale heavy-tail/gridlock claims (unified metric has
  100% completion, no gridlock). 7 pp content + references on p.8, 0 build
  errors, no em dashes. `ReproducibilityChecklist.tex` filled (31 answers).
  Checkpoint `.meta.json` provenance fixed: production + weaker-marginal +
  default-name copy annotated; `.bak_difference.meta.json` created
  (`mappo_policy_braess.best.pt` is a byte-identical copy of production,
  md5 54abcacb...; its old ep-39 meta preserved under `superseded_meta`).
