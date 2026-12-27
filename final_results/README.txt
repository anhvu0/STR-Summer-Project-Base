FINAL DELIVERABLE RESULTS FOR PAPER WRITING (NO MODEL CHECKPOINTS)
==================================================================

This folder contains ONLY lightweight, commit-friendly paper deliverables
(figures, consolidated summary tables, official statistical gate reports,
and compact per-run CSVs) totaling ~11 MB across 82 files.

- Zero `.pt` model checkpoints are stored here.
- Zero raw SUMO XML/trajectory logs or multi-tens-of-MB raw JSON dumps are stored here.
- Original frozen archives (`runs_deliverable_new_NYC/` and `runs_part_b/`) remain
  strictly untouched and gitignored; every copied file's SHA-256 hash and source path
  are recorded in `MANIFEST.json`.

DIRECTORY GUIDE
---------------

1. `paper_tables/`
   - `summary_tables.json`
     Consolidated Part A Fixed NYC publication tables (map-fix impact, reward & feature
     ablations, and the 410-scenario locked TEST superiority claim for `P2_F1F2`).
   - `part_b_and_s4_summary.json`
     Consolidated Part B (Tracks 1–3) & Stage S4 (`T3_MIX`) summary extracted directly
     from the authoritative gate reports below.

2. `figures/`
   - `fig1_locked_test_arms.png`            — Locked TEST arm comparison (`P2_F1F2` vs baselines)
   - `fig2_locked_test_strata_and_seeds.png` — Per-stratum (`M`, `L_2f`, `L_1f`) & per-seed breakdown
   - `fig3_locked_test_guardrails.png`      — Guardrail & safety comparison (teleports, stalled, p90, bg delay)
   - `fig4_ablation_progression.png`        — Reward & F1/F2/F3 feature ablation progression

3. `part_a_fixed_nyc/`  (Part A — Map Audit, Ablations & One-Time Locked TEST Claim)
   - `compare_orig_vs_fixed_dm.json`        — Original NYC vs Fixed NYC attribution comparison
   - `attribution_{orig,fixed_dm}_results.csv` — Per-run CSVs for map-fix impact
   - `val_compare_p1_{L0,R1,R2,R3}_results.csv` — Reward ablation per-run CSVs
   - `val_compare_p2_{F1F2,F1F3,F2F3,F1F2F3}_results.csv` — Feature ablation per-run CSVs
   - `test_finalist_p2_F1F2_results.csv`    — 410-scenario locked TEST (`40000–44999`) per-run CSV
     (Passed superiority claim: `P2_F1F2` 489.4s vs `A4*-F1F2` 550.5s and `A3` 512.8s, -84% teleports)

4. `part_b_track1_reward/`  (Track 1 — Reward Mechanism Isolation & Counterfactual Externality Gate)
   - `s2a_dev_*.json`                       — 100-scenario DEV comparisons (`T1_NRB`, `T1_C100/C999/C995`, `P2_F1F2`)
   - `g10_coverage_report.json`             — Gate G1-0 coverage pre-check (`PASSED`, 80.7% avoidable)
   - `g10_gate_report.json`                 — Gate G1-0 verdict (`UNRESOLVED` -> Stop Rule T1-S1)

5. `part_b_track2_scaling_and_attn/`  (Track 2 — Scaling, Attention Architecture & Herding Diagnostic)
   - `val_compare_P2_300_vs_*.json`         — 300-ep CPU MLP vs 150-ep `P2_F1F2` (`+0.10s`, saturated)
   - `val_compare_B2_ATTN_vs_*.json`        — Cross-candidate Attention (`67,865` params) vs MLP (`-1.17s`, null)
   - `val_compare_P2_vs_*.json`             — `P2_F1F2` reference vs live replanners on `VAL-compare`
   - `p4_step1_a9_l2f_results.csv`          — Phase 4 Step 1 `A9` hash-split diagnostic on 27 `L_2f` scenarios

6. `part_b_track3_multiod_zeroshot/`  (Track 3 — High-Volume Multi-O/D Zero-Shot Stress-Test)
   - `l2_selection.json`                    — Frozen L2 load ladder (`H0`: 450/150, `H1`: 1200/150, `H2`: 1600/300)
   - `t3_zeroshot_report.json`              — Official zero-shot verdict (`Case B`, `p_Holm = 0.0031`: +20.8s / +77.9s / +159.2s)
   - `t3_zeroshot_{H0,H1,H2}_results.csv`   — Per-run CSVs across 40 scenarios x 5 seeds + replanners

7. `part_b_stage_s4_t3_mix/`  (Stage S4 — Joint Single-Sink + Multi-O/D Training)
   - `s4_refs.json`, `s4_seed_sets.json`, `s4_spec.json` — Frozen pre-registered references, seeds & thresholds
   - `s4_pilot_decision.json`               — S4-2 Single-regime multi-O/D pilot (`CONTINUE`: H1 +2.3s, H2 -13.4s vs A3)
   - `s4_screen_decision.json`              — S4-6 `T3_MIX_V1` screen (`RETRY_V1B`: 86.7% H1 / 90.0% H2 closure, 0 failed guardrails)
   - `s4_retry_decision.json`               — S4-6b `T3_MIX_V1B` retry (`STOP_SAFETY`: P2 +3.4s EQUIVALENT, 94.1% H1 / 89.1% H2 closure, H2 p90 FAILED)
   - `training_summaries/`                  — Per-seed `completion.json` & frozen-eval CSVs (`T3_MIX_V1` 101–103, `T3_MIX_V1B` 104–106)
   - `screen_csvs/` & `retry_csvs/`         — Compact per-run CSVs for all S4 screen and retry evaluations

NOTE ON CHECKPOINTS
-------------------
Only the single promoted Fixed NYC inference checkpoint is tracked in git at:
  `configurations/fixed/model/mappo_p2_f1f2_fixed_nyc.best.pt`
All training checkpoints remain local in `runs_deliverable_new_NYC/` and `runs_part_b/` (gitignored).
