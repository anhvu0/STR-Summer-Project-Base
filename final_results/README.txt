FINAL DELIVERABLE RESULTS FOR PAPER WRITING (NO MODEL CHECKPOINTS)
==================================================================

This folder contains ONLY lightweight, commit-friendly paper deliverables
(figures, consolidated summary tables, official statistical gate reports,
and compact per-run CSVs) totaling ~15.6 MB across 114 files.

- Zero `.pt` model checkpoints are stored here.
- Zero raw SUMO XML/trajectory logs or multi-tens-of-MB raw JSON dumps are stored here.
- Original frozen archives (`runs_deliverable_new_NYC/`, `runs_part_b/`, and `runs_multimap/`)
  remain strictly untouched and gitignored; every copied file's SHA-256 hash and source
  path are recorded in `MANIFEST.json`.

DIRECTORY GUIDE
---------------

1. `paper_tables/`
   - `summary_tables.json`
     Consolidated Part A Fixed NYC publication tables (map-fix impact, reward & feature
     ablations, and the 410-scenario locked TEST superiority claim for `P2_F1F2`).
   - `part_b_and_s4_summary.json`
     Consolidated Part B (Tracks 1–3) & Stage S4 (`T3_MIX`) summary extracted directly
     from the authoritative gate reports below.
   - `multimap_phase1_and_phase2_summary.json`
     Consolidated Multi-Map Phase 1 (`MM-0`–`MM-8`) and Phase 2 Plan v3 (`P2-0`–`P2-4`)
     summary tables across Fixed NYC, Map A (`arterial_grid`), and Map B (`river_bridges`).
   - `multimap_phase3_summary.json`
     Consolidated Phase 3 Plan v3 (`P3-0a`–`P3-4`) summary tables covering native Map A
     static-signal training (`P3_A_sd`), Fixed NYC `R2` baseline (`P3_N_sd`), static-to-static
     zero-shot transfer to Map B, safety/guardrails, Audit C, and Phase 1→2→3 progression.

2. `figures/`
   - `fig1_locked_test_arms.png`            — Locked TEST arm comparison (`P2_F1F2` vs baselines)
   - `fig2_locked_test_strata_and_seeds.png` — Per-stratum (`M`, `L_2f`, `L_1f`) & per-seed breakdown
   - `fig3_locked_test_guardrails.png`      — Guardrail & safety comparison (teleports, stalled, p90, bg delay)
   - `fig4_ablation_progression.png`        — Reward & F1/F2/F3 feature ablation progression
   - `fig5_multimap_phase1_zeroshot.png`    — Phase 1 zero-shot transfer (`P2_F1F2` vs non-sd & -sd replanners)
   - `fig6_multimap_phase2_signal_delay.png` — Phase 2 signal-delay alignment (`sd` vs `off`, `A4*-F1F2-sd`, `A3-sd` & per-seed Audit C)
   - `fig7_multimap_safety_and_domain_shift.png` — Phase 2 `yielding_teleport` safety tradeoff & actuated-vs-static signal shift
   - `fig8_multimap_phase3_native_and_transfer.png` — Phase 3 native & static-to-static transfer travel times + Phase 1→2→3 gap closure
   - `fig9_multimap_phase3_safety_and_guardrails.png` — Phase 3 pooled `yielding_teleport` safety pass & Holm-adjusted relative guardrails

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

8. `multimap_phase1/`  (Phase 1 — Zero-Shot Multi-Map Transfer on Map A & Map B, `include_signal_delay=False`)
   - `mm6_q1_confirmatory_report.json`      — Confirmatory Q1 (`P2_F1F2`, `R0`, `N=150`, `7,728` runs)
   - `mm6_q2_descriptive_report.json`       — Descriptive Q2 (`T3_MIX_V1`, `I3`/`S1`, `2,100` runs)
   - `mm6_map_b_bridge_report.json`         — Map B bridge-bypass (`BY` vs `XN`) diagnostic
   - `mm4_e1_weights.json`, `mm7_e2_offline_replay_report.json`, `mm7_e3_exploratory_report.json`,
     `mm7_shadow_input_shift_report.json`   — Edge-embedding (`E1`–`E3`) & shadow input-shift diagnostics
   - `mm8_phase1_final_report.json`         — Consolidated Phase 1 report & official Phase 2 state machine

9. `multimap_phase2/`  (Phase 2 Plan v3 — Signal-Delay Feature Alignment `P2-0` to `P2-4`)
   - `phase2_protocol.json`, `checkpoint_manifest.json` — Frozen protocol (`ddce74cb...`) & 10-checkpoint manifest (`c447d801...`)
   - `preflight.json`                       — `2,000 x 2,000` Monte Carlo FWER/power preflight (`<= 3.75%` FWER)
   - `mechanism_audit.json`, `mechanism_audit_prod.json` — Pre-training & production Audit C / Audit D reports
   - `nyc_retention.json`                   — Stage `P2-1B` Fixed NYC `R2` paired retention (`2,760` runs, `INCONCLUSIVE_RETENTION`)
   - `transfer.json`, `phase2.json`         — Stage `P2-2` zero-shot transfer (`7,176` runs) & consolidated Phase 2 summary
   - `verification.json`                    — Stage `P2-4` independent rebuild & protected-inventory receipt (`ok=true`)

10. `multimap_phase3/`  (Phase 3 Plan v3 — Native Static-Signal Training & Static-to-Static Transfer `P3-0a` to `P3-4`)
   - `phase3_protocol.json`, `checkpoints.json`, `active_clock.json` — Frozen protocol (`cd5760bf...`), 20-seed manifest (`cf2f0595...`), and active compute log (`10.11 h <= 18.0 h`)
   - `preflight.json`, `canary_report.json`, `smoke_report.json` — `5,000 x 2,000` honest `sd`-only preflight (`<= 4.24%` FWER upper), 4-worker canary (`0.96 GiB` peak RSS), and bit-exact smoke receipt
   - `audit_c.json`                         — Offline zero-padded signal-delay flip audit across all 20 actors × 3 networks
   - `phase3.json`, `phase3.md`             — Unmasked confirmatory (`BOTH_MAPS_BENEFIT`), benchmark, safety, and guardrail reports
   - `verification.json`                    — Stage `P3-4` independent rebuild & protected-inventory receipt (`ok=true`, `complete_for_claims=true`)

NOTE ON CHECKPOINTS
-------------------
Only the single promoted Fixed NYC inference checkpoint is tracked in git at:
  `configurations/fixed/model/mappo_p2_f1f2_fixed_nyc.best.pt`
All training checkpoints remain local in `runs_deliverable_new_NYC/`, `runs_part_b/`, and `runs_multimap/` (gitignored).
