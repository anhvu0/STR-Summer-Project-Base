# Reproducing the paper's experiments

Scripts that regenerate the numbers and figures, plus the raw results they
produced.

## Environment

Run everything from the repo root with the project venv (SUMO is installed as a
pip package inside it; the scripts set `SUMO_HOME` themselves if unset).

## 2026-12 NYC retrain and evaluation (current Table 2)

The July NYC numbers below are superseded (plan.md P12: controlled vehicles started on a
one-edge stub and could "arrive" without reaching their destination; P16: the price-of-anarchy
solvers did not converge). The current NYC table comes from a retrained checkpoint evaluated
under the outcome contract of `core/vehicle_outcomes.py`:

```bash
# Train (300 episodes, own run folder with settings.json, candidates/ and the selected checkpoint)
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" .venv/bin/python train_rl.py --episodes 300 --eval-every 10 \
    --eval-seeds 6000,6002,6004,6006,6008 --eval-stochastic-samples 0 --torch-seed 0 --torch-threads 1 \
    --run-dir <run>/train
# Evaluate: 6 arms x 20 carried scenarios x 5 SUMO seeds, into a fresh folder
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" .venv/bin/python Selfless_routing/reproduce/attribution_eval.py \
    --model <run>/train/model.best.pt --out-dir <run>/eval --workers 10
# One-sided paired Wilcoxon, Holm, bootstrap CIs; writes analysis/nyc_table.tex
PYTHONHASHSEED=0 .venv/bin/python Selfless_routing/reproduce/analyze_attribution.py --eval-dir <run>/eval
cp <run>/eval/analysis/nyc_table.tex Selfless_routing/tables/nyc_attrib_rows.tex
```

**Which code reproduces the published run.** The paper's NYC run was trained and evaluated
with the code at commit `e758d4b`. Checked file by file: every `.py` file of the run's worktree
at evaluation time equals `e758d4b` except `make_nyc_training_figure.py` (not used by the paper);
training ran on 6fd185c plus `tmp_review_2026-12/stages/bundle_2026-12-19/`, whose `core/`,
`controller/` and `train_rl.py` equal `e758d4b` except that `core/vehicle_outcomes.py` then lacked
the fleet-eval guard appended at its end (used only by the Braess and two-route scripts). Later fixes from the Codex implementation review change the training
reward and the evaluation harness (`teleport_protocol` `teleport-start-nonterminal-v2` instead of
`offroad-teleport-nonterminal-v1`, `attribution-eval-v3`, `outcomes-v2`), so the commands above
on newer code give a new run, not the published one. To reproduce the published run, check out
`e758d4b` in a separate worktree first.

The run behind the paper: `runs/nyc_retrain_2026-12-19/` in the retrain worktree, with
`PROVENANCE.json` (training code), `PROVENANCE_eval.json` (evaluation code) and
`PROVENANCE_analysis.json` (analysis script, inputs, outputs). Results log:
`docs/fix_design_2026-12.md`, section "NYC retrain and evaluation".

`penetration_sweep.py` now refuses results files written before the fix; `measure_poa.py`
outputs are not used by the paper.

## 2026-07 revision: attribution, price of anarchy, replicated protocol (superseded for NYC)

The revision reframes the paper around a layered attribution and a *measured*
price of anarchy, under a deterministic, replication-averaged protocol. Run the
evaluation harness through `run_deterministic.sh`, which pins the two sources of
non-determinism found during the revision (`PYTHONHASHSEED`, which sets the
route-commit order, and CUDA, which is not bitwise reproducible):

```bash
# Layered attribution (Table 2): 6 arms x 20 seeds x 5 SUMO-seed reps at 100% pen.
Selfless_routing/reproduce/run_deterministic.sh attribution_eval.py --workers 12
# Replicated penetration sweep (Fig. 4): 3 arms x 5 levels x 20 seeds x 3 reps.
Selfless_routing/reproduce/run_deterministic.sh penetration_rep.py --workers 12
# Price of anarchy (Fig. 3) via SUMO duaIterate (DUE) + --marginal-cost (SO):
.venv/bin/python Selfless_routing/reproduce/measure_poa.py --seeds 4011,4013,4014,4016,4018,4020,4021,4025,4028 --iters 15
# Analysis (per-arm means, paired deltas, bootstrap CIs, PoA decomposition):
.venv/bin/python Selfless_routing/reproduce/analyze_revision.py
# Figures:
.venv/bin/python Selfless_routing/reproduce/make_poa_figure.py
.venv/bin/python Selfless_routing/reproduce/make_penetration_figure.py
.venv/bin/python Selfless_routing/reproduce/make_training_figure.py
```

New arms are implemented as controller flags: `dijkstra_dynamic`
(`DijkstraPolicy(weight_mode="traveltime")`, an information-parity replanner),
`mappo_index0` (`MAPPOPolicy(force_index0=True)`), and `mappo_untrained`
(`MAPPOPolicy(randomize_actor=True)`). Key results: dynamic replanning captures
most of MAPPO's gain over static Dijkstra; the learned policy does not
significantly beat an equally informed replanner (-17.8 s, p=0.10); and the
measured coordination gap (true price of anarchy) is 1.00 +/- 0.03 across a
threefold congestion range.

## 2026-07 rev 2: chained-Braess (the high-PoA positive case)

The second network (the paper's positive case) lives in the repo root, not here.
Full design and commands: `docs/braess_map_design.md`. From the repo root, with
`PYTHONHASHSEED=0 SUMO_HOME=.venv/lib/python3.14/site-packages/sumo PYTHONPATH=.`:

```bash
# Measured PoA (Table text / Fig. braess a): T_static, T_DUE (rerouting-device DUE),
# T_SO (grid over the per-diamond split). Coordination gap T_DUE/T_SO = 1.34.
.venv/bin/python diag_braess_due_so.py 240 1.5
# Train the production policy (marginal-cost reward; best checkpoint ~ep9, then drifts):
.venv/bin/python train_rl.py --sumocfg ./configurations/braess.sumocfg \
  --target-pattern 4 --reroute-epoch-edges 1 --num-target-vehicles 240 \
  --num-random-vehicles 5 --spawn-interval 1.5 --team-reward-alpha 1.0 \
  --team-reward-mode marginal --marginal-cost-scale 0.015 --actor-lr 1.0e-3 \
  --update-epochs 8 --min-transitions-per-update 1024 --episodes 50 --eval-every 5 \
  --eval-spawn-interval 1.5 --eval-seeds "6000,6002,6004,6006,6008" \
  --model-output ./configurations/model/mappo_policy_braess.pt \
  --best-model-output ./configurations/model/mappo_policy_braess.best.pt
# Held-out eval (Table 3): 20 seeds, seed-pinned, MAPPO + both Dijkstra arms + Wilcoxon.
.venv/bin/python eval_braess_inference.py configurations/model/mappo_policy_braess.best.pt 20
# Figure (Fig. braess): two-regime PoA + Braess gap capture.
.venv/bin/python Selfless_routing/reproduce/make_braess_figure.py
```

Key results (20 held-out seeds 7000-7019, spawn 1.5, seed-pinned, median): the
marginal-cost policy reaches 345 s, capturing ~59% of the coordination gap and
beating `dijkstra_dynamic` (423 s, ~= static 421 s) on 19/20 seeds, p<1e-3. The
difference reward (54%, 17/20) is comparable, not better (p=0.14).
`--skip-forced-route-epochs` hurts on this map (starves the diamond-2 decision);
leave it off. `make_braess_figure.py` uses the measured values inline, so it needs
no simulation data.

## Legacy: controlled-vehicle penetration sweep (single-realization)

## Controlled-vehicle penetration sweep

`penetration_sweep.py` implements the professor's requested experiment: vary the
percentage of controlled vehicles (10% -> 100%) and observe the impact on the
approach's effectiveness, holding congestion fixed.

Design (see the paper's Experimental Setup section for the prose version):

- **Demand is identical to the paper at every sweep point.** Per seed
  (4010-4029), the paper's scenario is generated: 450 corridor vehicles to one
  shared destination + 150 random background vehicles, pattern 2, 0.5 s spawn
  interval.
- **Penetration selects who is controlled, not how many vehicles exist.** A
  seeded shuffle of the 450 corridor vehicles defines nested subsets (the 10%
  subset is contained in the 25% subset, etc.). Non-controlled corridor
  vehicles get a fixed free-flow shortest path written into the route file
  (the generator only writes a start edge, so without this they would stop
  immediately) — they emulate unequipped traffic.
- **Arms:** `dijkstra`, `mappo_on` (deployed policy, detour guard active),
  `mappo_off` (guard ablation). Model (default):
  `configurations/model/mappo_policy_nyc_phase2b.best.pt` (the paper's Phase 2b
  episode-74 checkpoint: recalibrated Layer A + congestion-gated reward);
  override with `--model`.
- **Metrics:** fleet metrics come from SUMO tripinfo over all 450 corridor
  vehicles, so they are comparable across penetration levels. The StrSumo
  controller-side stats are recorded too (`strsumo_*` columns); at 100%
  penetration these reproduce the paper's Table 2 (e.g. seed 4010:
  Dijkstra 1585.0 s, MAPPO guard-on 1281.6 s).
- 20 seeds x 5 levels x 3 arms = 300 runs, ~5 min on 10 workers.

Outputs land in `results/`:

- `penetration_sweep.csv` — one row per (seed, level, arm); resumable (finished
  rows are skipped on rerun).
- `scenarios/`, `routes/`, `cfg/`, `tripinfo/` — per-run inputs/outputs; all
  regenerable, kept for auditability.
- `sweep_log.txt` — run log of the full sweep.

Headline numbers (median paired per-scenario delta vs Dijkstra, fleet metric;
Phase 2b model):

| penetration | 10% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| guard on, median delta (s) | -4.1 | -18.1 | -20.2 | -32.9 | -33.0 |
| guard on, wins | 11/20 | 16/20 | 15/20 | 16/20 | 15/20 |
| guard on, Wilcoxon p | 0.43 | 0.019 | 0.145 | 0.006 | 0.019 |
| guard on, non-shortest rate | 0.48 | 0.47 | 0.44 | 0.41 | 0.38 |
| guard off, non-shortest rate | 0.50 | 0.48 | 0.46 | 0.43 | 0.40 |

At 100% penetration the deployment comparison is: Dijkstra 596.6 s, MAPPO
guard-on 534.3 s (-10.4%, 15/20, Wilcoxon p=0.019), guard-off 516.9 s (-13.4%,
p=0.008); all arms complete 100% of vehicles.

`make_figures.py` regenerates `../Images/penetration_sweep.pdf` (paper Fig. 5),
`make_deployment_figure.py` regenerates `../Images/deployment.pdf` (Fig. 4), and
`make_training_figure.py` regenerates `../Images/training_dynamics.pdf` (Fig. 2)
from the CSV / episode log.

## Harness notes (learned the hard way)

- **Fresh `ConnectionInfo` per run.** Sharing one across runs leaks
  `edge_vehicle_count` state between simulations and corrupts results
  (`main.py` shares one across its seed loop — do not copy that pattern).
- Workers install the **libsumo shim before importing core/controller**
  (same trick as `train_rl.py`): in-process SUMO, no TraCI port conflicts,
  safe across worker processes.
- Route files and sumocfgs are **pre-generated sequentially**; only the
  simulations run in parallel, so nothing races on `configurations/`.
- **MAPPO runs are NOT reproducible without `run_deterministic.sh`.** The
  revision found that near-gridlock seeds are chaotically sensitive: without
  fixing `PYTHONHASHSEED` (route-commit order) and forcing CPU, two runs of the
  same controller/seed can differ by hundreds of seconds on one or two scenarios
  that then dominate a 20-seed mean. This is why the single-realization
  `penetration_sweep.csv` above must be read with caution, and why the revision
  averages over SUMO-seed replications (`attribution_eval.py`,
  `penetration_rep.py`). Under the replicated protocol the earlier "guard-off a
  few percent better" claim reverses: guard-on is at least as good (guard-off is
  +25 s worse on average, p=0.10). Prior-model runs are archived as
  `penetration_sweep.pre_phase2b.csv` and `penetration_sweep.phase1.csv`.
