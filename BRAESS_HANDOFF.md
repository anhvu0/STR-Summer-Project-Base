# Braess high-PoA map + marginal-cost selfless-routing retrain — Handoff (2026-07-13, rev 2)

Context for the next chat. Branch: **`revision-2026-07-braess`** (off `test_branch_mappo`).
All work is uncommitted (per workflow: commit only when asked).

---

## TL;DR

The chained-Braess map has a **real coordination gap** (true PoA `T_DUE/T_SO = 1.34`,
information gap only `1.01`). This revision **implemented the marginal-cost externality
reward (EXPERIMENT_PLAN E5)** and retrained. It is now the **production policy** and is the
more principled reward; it is competitive with (nominally better than) the previous
difference-mode reward and, like it, robustly beats the selfish equilibrium.

**Held-out eval (20 seeds 7000-7019, spawn 1.5, greedy, `--seed` pinned, s/veh):**

| arm | mean | median | gap (median) | vs Dijkstra-dynamic (DUE) |
|---|---|---|---|---|
| Dijkstra-static (naive selfish) | 421.8 | 421.1 | -15% | — |
| **Dijkstra-dynamic** (congestion-aware selfish eq = `dijkstra_dynamic`) | 424.6 | 423.2 | -17% | — |
| MAPPO difference-mode (previous) | 365.5 | 350.1 | 54% | −59s, 17/20, p=5e-4 |
| **MAPPO marginal-cost (NEW, production)** | **358.1** | **345.1** | **59%** | **−66s, 19/20, p=4e-4** |

- Selfless routing captures **~55-59% of the coordination gap (median)** and beats the
  congestion-aware selfish equilibrium (`dijkstra_dynamic`) on **19/20** (marginal) /
  **17/20** (difference) held-out seeds, **p < 1e-3** — robust, both rewards clear it.
- **Dijkstra-dynamic ≈ Dijkstra-static (median 423 ≈ 421) in the same harness** — a replanner
  does NOT beat static (herds onto the Braess route; even oscillates/gridlocks 3/20 seeds).
  Direct in-harness proof the gap is *coordination*, surviving full information. Paper claim.
- **Marginal vs difference: comparable, not significant** (−7s/veh, 12/20, p=0.14). Marginal
  is nominally better (median 345 vs 350) and the more principled formulation (true per-agent
  externality price vs a relative-slowness proxy) → shipped. Both occasionally gridlock (~1-2
  /20 seeds: marginal 612s on 7007; difference 455/530s on 7012/7019) — a residual robustness
  item. Widening 6→20 seeds + `--seed` pinning was what exposed this (unpinned it looked like a
  clean 66% / p=0.004 marginal win; pinned+reproducible it is a comparable ~59% median).

---

## What changed this revision (code)

All on `revision-2026-07-braess`, uncommitted. `git diff` for the exact hunks.

1. **Marginal-cost reward mode** — `core/rl_training_pipeline.py`, `train_rl.py`.
   `--team-reward-mode marginal` (+`--marginal-cost-scale`, default 0.015). Per-step charge
   while on a **VAR edge** = `alpha * scale * min(vehicles_behind, 30) * own_slowness * elapsed`,
   capped 0.6/step. Zero at free flow (own_slowness→0) and off VAR edges; largest when the
   fleet herds (both VAR edges jam). VAR edges are found topologically (1-lane, length ≥ 150m
   → `{f_up1, g_dn1, f_up2, g_dn2}`, excludes the 50m CROSS); no hardcoded IDs.
   - `_congestible_edges` (built at net load), `_var_edge_behind_count` (per-step cache,
     `_compute_var_edge_behind_counts` from snapshots by `dist_to_end`), and the `marginal`
     branch in `_team_congestion_cost`. Flows to every reward path (dense, pending,
     route-epoch) since they all call `_team_congestion_cost`. Other modes untouched.

2. **`--skip-forced-route-epochs`** (default OFF) — skip route epochs whose immediate fork
   has ≤1 next edge. **NEGATIVE RESULT: do NOT use on braess.** With `--reroute-epoch-edges 1`
   a forced single-next-edge epoch still carries the *downstream* diamond-2 route choice among
   its full-route candidates; skipping starves diamond-2. Same reward, 6000-series frozen eval:
   skip ON → best 383.6s; skip OFF → best 336.9s. Kept in the codebase (off by default) for maps
   where forced epochs truly have ≤1 feasible full-route candidate.

3. **`eval_braess_inference.py`** rewritten: 20 held-out seeds (default), **paired one-sided
   Wilcoxon**, and a **Dijkstra-dynamic arm** (`DijkstraPolicy(weight_mode="traveltime")` =
   live-traveltime replanning = `dijkstra_dynamic`, run through the SAME StrSumo harness so the
   per-seed metric is apples-to-apples). Head-to-head helper: `scratch_braess/eval_headtohead.py`.

---

## Reproduce

**Train** (production recipe; best emerges ~ep9, then drifts → early-stop essential):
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
Note `--eval-spawn-interval 1.5` (fixes open-step #2): the pipeline frozen eval now runs at
the paradox demand so best-checkpoint selection is meaningful (CLI default 0.5 gridlocks).

**Eval** (paper-ready, held-out seeds 7000+):
```bash
SUMO_HOME=.venv/lib/python3.14/site-packages/sumo PYTHONPATH=. .venv/bin/python \
  eval_braess_inference.py configurations/model/mappo_policy_braess.best.pt 20
```

## Artifacts

- **Production model**: `configurations/model/mappo_policy_braess.best.pt` (= marginal,
  no-skip, ep9). Final: `.pt`. Named copies: `mappo_policy_braess_marginal_noskip.best.pt`
  (= production), `mappo_policy_braess_marginal.best.pt` (marginal WITH skip, the 22% dud).
- **Previous difference-mode** (58%/44%) preserved: `mappo_policy_braess.best.pt.bak_difference`.
- Docs: `docs/braess_map_design.md` §5 (full results + skip negative result + refs).
- Scripts: `diag_braess_poa.py`, `diag_braess_due_so.py`, `eval_braess_inference.py`,
  `scratch_braess/eval_headtohead.py`. Train logs: `scratch_braess/braess_train_*.log`.
- Memory: `braess-map-high-poa.md` (+ MEMORY.md index).

## Env for all commands
`PYTHONPATH=. SUMO_HOME=.venv/lib/python3.14/site-packages/sumo .venv/bin/python`

---

## The map (unchanged from rev 1)

- Files: `configurations/maps/braess/{braess.nod.xml,braess.edg.xml,braess.con.xml,braess.netccfg}`
  → `netconvert -c braess.netccfg` → `configurations/maps/braess.net.xml`.
- 2 Braess diamonds in series, 12 nodes / 15 edges. Per diamond: **Up** = f_up(VAR)+g_up(FIX);
  **Down** = f_dn(FIX)+g_dn(VAR); **Braess** = f_up(VAR)+cross+g_dn(VAR) (uses BOTH VAR edges).
- **VAR** 1 lane 450m (~32s ff, holds a real on-edge queue → convex latency); **FIX** 2 lane
  750m; **CROSS** 1 lane 50m; wide sources/stage/link/out so the ONLY limiter is the VAR edges.
- Pipeline integration: pattern 4 (all sources→single sink), `--reroute-epoch-edges 1`,
  `configurations/braess.sumocfg` (+`.fast`). Controlled fleet IS the demand (background
  collapses to 1-edge funnel routes). Full design + PoA table: `docs/braess_map_design.md`.

## Measured PoA (pure SUMO, `diag_braess_due_so.py N spawn`)

| demand | T_static | T_DUE | T_SO | info gap | **coordination gap (true PoA)** |
|---|---|---|---|---|---|
| 300 @1.5 | 445 | 426 | 305 | 1.04 | **1.40** |
| 240 @1.5 (training) | 409 | 406 | 303 | 1.01 | **1.34** |
| 180 @1.6 | 367 | 365 | 298 | 1.01 | **1.22** |

---

## Open next steps (priority order)

1. **duaIterate DUE cross-check** — the rerouting-device / live-traveltime DUE is a
   conservative proxy; the venv's `duaIterate.py` has a config-path quirk (sumocfg not
   written in iteration_000/) to work around. Confirms `dijkstra_dynamic` ≈ static.
2. **Wire the `dijkstra_dynamic` arm into `Selfless_routing/reproduce/`** so this slots into
   the existing figures/tables; add the braess PoA table + the 20-seed gap-capture bar +
   the paired-Wilcoxon result to the paper. The in-harness `DijkstraPolicy(weight_mode=
   "traveltime")` arm is now the clean `dijkstra_dynamic` baseline.
3. **Dose-response figure (E3)** — PoA grows 1.22→1.40 over 180→300 veh; retrain/eval across
   demands to show gap capture vs PoA.
4. Optional reward-scale sweep (`--marginal-cost-scale` 0.008–0.02) to see if >66% is reachable;
   0.015 already wins, so low priority.

## Gotchas

- **Never run training and an eval concurrently**: both regenerate the shared
  `configurations/rou/str_sumo_braess.rou.xml` / `trips.trips.xml` and corrupt each other.
  Sequence them.
- KL is not a useful progress signal on this setup (stays ~0.002 for both rewards); use the
  frozen-eval avg TT at spawn 1.5.
- The pipeline frozen eval writes `configurations/rl_episode_metrics.csv` (per-episode) and
  `configurations/rl_frozen_eval_metrics.csv`. Pre-marginal backups: `*.bak_prebraess`; the
  difference-mode 80-ep metrics are in `git show HEAD:configurations/rl_episode_metrics.csv`.
- Python block-buffers stdout when redirected; watch the CSV (flushed per episode) not the log
  for live progress. Kill training with `pkill -9 -f 'python.*train_rl.py'` as its OWN command
  (pipefail+errexit: a no-match pkill aborts a compound command).
