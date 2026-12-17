# Chained-Braess map: a high price-of-anarchy regime where selfless routing wins

_Created 2026-07-13. Companion to [bottleneck_map_design.md](bottleneck_map_design.md)
and Selfless_routing/EXPERIMENT_PLAN.md (Gate G2)._

## 1. Why this map exists

Every earlier map failed the test that actually matters for the paper, the
**coordination gap** `T_DUE / T_SO` (the _true_ price of anarchy: how far a
congestion-aware *selfish equilibrium* sits above the system optimum):

- **NYC grid**: dense parallel paths, measured true PoA ~= 1. Selfish
  congestion-aware routing already approximates the optimum; selflessness buys
  the fleet ~0.
- **Pigou "bottleneck" map** (`configurations/maps/bottleneck.net.xml`): its
  recorded "PoA 1.49" is `T_static / T_split`, i.e. *naive all-on-A* vs a split.
  That is an **information gap** any replanner captures. Because A/B/C are
  disjoint parallel roads, a congestion-aware equilibrium (DUE) already spreads
  across them, so the true coordination gap is only ~1.07.

A **Braess** network is structurally different: an added **cross link** makes the
*selfish equilibrium itself* suboptimal. The DUE still herds onto the cross-link
route because it is individually rational; only coordination (avoiding the cross
link) reaches the optimum. That gap survives full congestion information, so it is
exactly the headroom that a `dijkstra_dynamic` baseline provably cannot capture
and selfless routing can. This map is a medium-size, chained Braess built to sit
in that regime.

The topology is **authored here** from the classic Braess paradox (see §6), not
copied from any online network file.

## 2. Topology

Two Braess "diamonds" in series (west to east, one-way), 12 nodes / 15 edges,
9 distinct source-to-sink paths (3 route choices per diamond). Built from
[configurations/maps/braess/](../configurations/maps/braess/)
(`braess.nod.xml`, `braess.edg.xml`, `braess.con.xml`) via
`netconvert -c braess.netccfg`; output at
[configurations/maps/braess.net.xml](../configurations/maps/braess.net.xml).

```
 in1 \                     diamond 1                         diamond 2
       nS =stage= nE1 --f_up1--> U1 --g_up1-->\        --f_up2--> U2 --g_up2-->\
 in2 /                \                         nX1 =link1= nE2 \                nX2 =out= nOUT
                       \--f_dn1--> D1 --g_dn1-->/                \--f_dn2--> D2 --g_dn2-->/
                    (cross1: U1 -> D1)                        (cross2: U2 -> D2)
```

Per diamond, three routes:
- **Up**   = `f_up`(VAR) + `g_up`(FIX)
- **Down** = `f_dn`(FIX) + `g_dn`(VAR)
- **Braess** = `f_up`(VAR) + `cross` + `g_dn`(VAR)   <- uses BOTH variable edges

### Edge latency classes (travel time decoupled from geometry via explicit `length`)

| class | lanes | length | free flow | role |
|---|---|---|---|---|
| VAR (`f_up*`, `g_dn*`) | 1 | 450 m | ~32 s | bottleneck; long enough to hold a real on-edge queue (convex latency) |
| FIX (`g_up*`, `f_dn*`) | 2 | 750 m | ~54 s | high capacity, ~flow-independent (the "constant 45" edges of classic Braess) |
| CROSS (`cross*`) | 1 | 50 m | ~3.6 s | cheap connector that creates the paradox |
| sources/stage/link/out | 2-4 | 200 m | - | high intake capacity so the ONLY constraints are the VAR edges |

Per-diamond free-flow route times: Braess 68.4 s < Up/Down 86.4 s, so the Braess
route is selfishly best at low flow; under fleet load its two VAR edges queue and
it becomes the worst. The system optimum splits the fleet up/down (avoids the
cross link) so each VAR edge carries only ~half the fleet.

### Design decisions that carry the experiment

- **VAR edges are long (450 m), not short.** A short single-lane edge only caps
  *throughput* (delay shows up as insertion backlog) and does not make the Braess
  route individually worse. A 450 m edge develops an on-edge queue, so its travel
  time rises with load (convex latency), which is what makes herding onto two VAR
  edges genuinely bad and is required for the paradox to appear.
- **Wide sources / stage (2-4 lanes).** If intake is limited (1-lane sources) it
  adds a *common* insertion delay to every route and shrinks the relative gap.
  Wide sources isolate all congestion to the VAR edges.
- **Conflict-free exit merges (`braess.con.xml`).** At each `nX` the FIX edge
  (`g_up`, 2 lanes) and the VAR edge (`g_dn`, 1 lane) merge into a 3-lane `link`/
  `out` on **disjoint lanes**, so the VAR stream never yields to the FIX stream.
  Without this the merge (not the Braess structure) becomes the bottleneck and
  the coordinated split crawls at ~2 m/s at 3% occupancy, hiding the paradox
  (same failure mode documented for the Pigou map).
- **Every vehicle faces both forks.** Sources feed the single sink through both
  diamonds, so credit assignment is clean: two macro route decisions per vehicle.

## 3. Measured price of anarchy (`diag_braess_due_so.py`)

Pure SUMO, no RL stack. Fleet travel time = `duration + departDelay` (insertion
backlog counts), mean over the fleet, teleports disabled. 300 vehicles.

- **T_static**: whole fleet on the free-flow-shortest route (double-Braess) =
  naive static Dijkstra / selfish herding.
- **T_DUE**: congestion-aware selfish equilibrium, via SUMO's rerouting device
  (every vehicle greedily re-plans on live edge travel times). This is also the
  paper's `dijkstra_dynamic` arm, so information parity with MAPPO is explicit.
- **T_SO**: best coordinated fixed split found by a grid over the per-diamond
  braess fraction (upper bound on system optimum; the optimum is `p_braess=0`).

| demand | T_static | T_DUE | T_SO | info gap `T_static/T_DUE` | **coordination gap `T_DUE/T_SO` (true PoA)** |
|---|---|---|---|---|---|
| 0.56 veh/s (spawn 1.8) | 407.6 | 394.2 | 292.5 | 1.03 | **1.35** |
| 0.67 veh/s (spawn 1.5) | 445.4 | 426.3 | 305.1 | 1.04 | **1.40** |
| 0.83 veh/s (spawn 1.2) | 489.2 | 469.0 | 332.0 | 1.04 | **1.41** |

The profile is the mirror image of the Pigou map: the information gap is ~0 (a
dynamic replanner barely helps), while the coordination gap is 35-41 %. That is
the regime the paper's thesis requires -- ~120-140 s/vehicle is on the table for
coordination that a congestion-aware *selfish* replanner cannot reach. The SO is
`p_braess=0` (avoid the cross links), the textbook Braess result.

Reproduce: `SUMO_HOME=.venv/lib/python3.14/site-packages/sumo .venv/bin/python
diag_braess_due_so.py 300 1.5`. Companion `diag_braess_poa.py` reports the fixed
assignments (all-braess / all-up / all-down / split).

_Pending cross-check:_ an independent DUE from `duaIterate.py` (the build here has
a config-path quirk to work around) to corroborate the rerouting-device DUE.

## 4. How to run on the RL pipeline

The map plugs into the existing MAPPO pipeline with three additions (all on the
`revision-2026-07-braess` branch):

1. **Demand pattern 4** (`core/target_vehicles_generation_protocols.py`): all
   topological source edges (`in1`, `in2`) -> the single sink (`out`). Topology-
   derived, no hardcoded IDs; errors out on strongly connected nets. Background
   trips use randomTrips `--validate` so counts do not silently collapse on the
   directed map.
2. **`--reroute-epoch-edges 1`** (threaded through `train_rl.py`,
   `core/rl_training_pipeline.py`, `controller/MAPPOController.py`): the policy
   re-decides at every edge so it hits BOTH forks (on `stage` before diamond 1
   and on `link1` before diamond 2) with the freshest state. The NYC study keeps
   the legacy value 5.
3. **`configurations/braess.sumocfg`** (+ `.fast`) point at the Braess net and
   `rou/str_sumo_braess.rou.xml` (regenerated each episode).

Demand used (balanced for speed and significance): 240 controlled + ~5 background
(background collapses to 1-edge routes on the funnel, so it is negligible; the
controlled fleet is the demand), spawn 1.5 s, pattern 4. At this demand
T_static 409 / T_DUE 406 / T_SO 303 (gap 1.34). The success bar is a policy whose
eval fleet TT approaches **T_SO (~303 s)** from the selfish floor **T_DUE (~406 s)**
-- i.e. it must beat `dijkstra_dynamic`, not just static Dijkstra.

## 5. Training command and RESULTS (updated 2026-07-13, marginal-cost reward)

The production policy uses **marginal-cost (externality) pricing** (`--team-reward-mode
marginal`, EXPERIMENT_PLAN E5): while on a congestible single-lane VAR edge an agent pays
a per-step charge for the vehicles queued *behind* it, scaled by its own slowness (0 at
free flow). This is the delay it imposes on its followers -- the true externality of
taking a route that congests a bottleneck. The charge is non-negative and largest exactly
when the fleet herds onto the Braess route (both VAR edges jam), so it prices the
coordination externality directly. It **supersedes the earlier difference-mode reward**.

```bash
SUMO_HOME=.venv/lib/python3.14/site-packages/sumo PYTHONPATH=. .venv/bin/python train_rl.py \
    --sumocfg ./configurations/braess.sumocfg \
    --target-pattern 4 --reroute-epoch-edges 1 \
    --num-target-vehicles 240 --num-random-vehicles 5 --spawn-interval 1.5 \
    --team-reward-alpha 1.0 --team-reward-mode marginal --marginal-cost-scale 0.015 \
    --actor-lr 1.0e-3 --update-epochs 8 --min-transitions-per-update 1024 \
    --episodes 50 --eval-every 5 --eval-spawn-interval 1.5 --eval-stochastic-samples 0 \
    --eval-seeds "6000,6002,6004,6006,6008" \
    --model-output ./configurations/model/mappo_policy_braess.pt \
    --best-model-output ./configurations/model/mappo_policy_braess.best.pt
```

Note `--eval-spawn-interval 1.5`: the pipeline frozen eval now runs at the *paradox*
demand, so the best-checkpoint selection is meaningful (the CLI default 0.5 is ~2 veh/s,
3x the ~0.65 veh/s VAR capacity, and gridlocks the map). The best checkpoint emerges
early (ep9); the policy drifts (over-detour) after, so best-checkpoint early-stopping is
essential. `eval_braess_inference.py` runs the paper-ready held-out eval; all arms
(MAPPO + both Dijkstra baselines) run through the same StrSumo harness so per-seed times
are apples-to-apples for the paired Wilcoxon, and each SUMO run is `--seed`-pinned to the
held-out seed so numbers are reproducible run-to-run (libsumo otherwise leaks RNG state
across the many start/close cycles; an earlier unpinned eval drifted up to ~60 s on a seed).

**Held-out eval (20 seeds 7000-7019, spawn 1.5, greedy, --seed pinned, s/veh):**

| arm | mean TT | median TT | gap (median) | vs Dijkstra-dynamic (DUE) |
|---|---|---|---|---|
| Dijkstra-static (naive selfish) | 421.8 | 421.1 | -15% | -- |
| **Dijkstra-dynamic** (congestion-aware selfish eq = `dijkstra_dynamic`) | 424.6 | 423.2 | -17% | -- |
| MAPPO difference-mode (previous) | 365.5 | 350.1 | 54% | -59 s, 17/20, p=5e-4 |
| **MAPPO marginal-cost (production)** | **358.1** | **345.1** | **59%** | **-66 s, 19/20, p=4e-4** |
| T_SO (optimum, ref) | 303 | 303 | 100% | -- |

Gap capture = `(T_DUE - t) / (T_DUE - T_SO)`, T_DUE 406 / T_SO 303 (§3). Per-seed times are
heavy-tailed (occasional gridlock seeds), so the median is the more stable central statistic
and the paired test is rank-based (Wilcoxon).

Findings:
- **Selfless routing captures ~55-59% of the coordination gap (median) and beats the
  congestion-aware selfish equilibrium (`dijkstra_dynamic`) on 19/20 (marginal) / 17/20
  (difference) held-out seeds, p < 1e-3** -- the paper's central claim, robust and on a map
  with a real gap (contrast NYC, PoA~1). Both selfless rewards clear it.
- **Dijkstra-dynamic (median 423) ~= Dijkstra-static (median 421) within the same harness**
  (dynamic is even slightly worse in the mean -- the replanner oscillates and gridlocks 3/20
  seeds). A congestion-aware replanner does NOT beat static: it still herds onto the
  individually-rational Braess route. This is the direct in-harness demonstration that the
  gap is *coordination*, surviving full information -- exactly what a replanner cannot capture.
- **Marginal-cost vs difference-mode: comparable; marginal nominally better** (median 345 vs
  350, mean 358 vs 366) but the head-to-head paired test is **not significant** (-7 s/veh,
  12/20, p=0.14). Both occasionally gridlock (~1-2/20 seeds: marginal 612 s on seed 7007;
  difference 455/530 s on 7012/7019) -- a real residual robustness item for both. The
  marginal reward is preferred as the more principled formulation (a true per-agent
  externality price rather than a relative-slowness proxy) and is the shipped policy, but on
  this map it does not decisively beat difference-mode. Widening from the original 6 seeds to
  20 was what exposed this (and the difference-mode tail).

Honest caveat -- **KL still does not reach the 0.015 target** (mean approx_kl ~0.002,
0/50 updates >= 0.010), same as difference mode. With `clip_epsilon=0.05` and the
advantage-normalized PPO objective, per-update steps stay small regardless of reward
magnitude. On this setup KL is not a useful progress signal; the frozen-eval avg TT at
spawn 1.5 (best ~337 s at ep9 on the 6000-series eval seeds) is.

**Negative result -- `--skip-forced-route-epochs` hurts here (do NOT use on this map).**
The flag skips route epochs whose immediate fork has <=1 next edge. But with
`--reroute-epoch-edges 1`, a "forced" single-next-edge epoch (e.g. on `f_dn1`) still
carries the *downstream* diamond-2 route choice among its full-route candidates; skipping
it defers diamond-2 to only `link1`/`f_up2` and starves that decision of gradient. Same
reward, on the 6000-series frozen eval: skip ON -> best only 383.6 s; skip OFF -> 336.9 s.
The flag remains available (off by default) for maps where forced epochs truly have <=1
feasible full-route candidate, but on the chained-Braess funnel it is counterproductive.

## 6. References (the concept; the net.xml is authored here, not sourced)

- D. Braess, "Uber ein Paradoxon aus der Verkehrsplanung," Unternehmensforschung
  12:258-268, 1968. English: Braess, Nagurney, Wakolbinger, Transportation
  Science 39(4):446-450, 2005.
- T. Roughgarden and E. Tardos, "How bad is selfish routing?", J. ACM
  49(2):236-259, 2002. (PoA = 4/3 for linear latency; the framework.)
- T. Roughgarden, "On the severity of Braess's paradox: Designing networks for
  selfish users is hard," J. Comput. Syst. Sci. 72(5):922-953, 2006. (Chained
  Braess: the paradox can be made arbitrarily severe -- justifies the multi-
  diamond design having higher PoA than a single 4-node diamond.)
- SUMO realization technique (lane-preserving merges, single-lane bottlenecks)
  adapted from this repo's bottleneck_map_design.md.
