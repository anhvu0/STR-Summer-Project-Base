"""Comprehensive unit and integration tests for Stage MM-4:
tools/multimap_stats.py, tools/multimap_eval.py, and tools/multimap_diag.py.
Includes explicit regression coverage for all Stage MM-4 audit findings (B1-B16 + JSON -inf)
and all Astra 6.3 Round-2 adversarial counterexamples.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.demand_manifest import STRATUM_L_1F, STRATUM_L_2F, STRATUM_M, STRATUM_X  # noqa: E402
from tools import multimap_diag as md  # noqa: E402
from tools import multimap_eval as me  # noqa: E402
from tools import multimap_protocol as proto  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools import multimap_runner as mr  # noqa: E402
from tools import multimap_stats as ms  # noqa: E402
from tools import qualify_multimap as qm  # noqa: E402
from tools import stats_protocol as sp  # noqa: E402


# --------------------------------------------------------------------------
# Helpers for synthetic statistical fixtures
# --------------------------------------------------------------------------
def _make_synthetic_rows(
    rng: np.random.Generator,
    *,
    scenarios_by_stratum,
    train_seeds,
    base_cost: float,
    delta_cost: float,
    sigma_seed: float = 1.0,
    sigma_scen: float = 3.0,
    stalled: float = 1000.0,
    p90: float = 300.0,
    bg_delay: float = 20.0,
    teleports: float = 0.2,
    unfinished: float = 0.0,
    pattern: int = 2,
    replicates_by_stratum=None,
):
    rows = []
    seed_eff = {ts: float(rng.normal(0.0, sigma_seed)) for ts in train_seeds}
    sc_id = 100
    for st, n_sc in scenarios_by_stratum.items():
        n_rep = int(replicates_by_stratum[st]) if replicates_by_stratum is not None else 1
        for i in range(n_sc):
            sc_id += 1
            dest = "scenario:{}".format(sc_id) if pattern == 3 else "{}_d{}".format(st, i % max(2, n_sc // 2))
            sc_noise = float(rng.normal(0.0, sigma_scen))
            for rep in range(n_rep):
                rep_noise = float(rng.normal(0.0, 0.2)) if n_rep > 1 else 0.0
                for ts in train_seeds:
                    c = base_cost + delta_cost + seed_eff[ts] + sc_noise + rep_noise + float(rng.normal(0.0, 0.5))
                    rows.append({
                        "scenario_seed": sc_id,
                        "sumo_replicate": rep,
                        "pattern": pattern,
                        "stratum": st,
                        "destination": dest,
                        "train_seed": ts,
                        "mean_cost": c,
                        "mean_cost_ts1": c - 5.0,
                        "mean_cost_ts2": c - 2.0,
                        "stalled_veh_s": stalled,
                        "p90": p90,
                        "bg_delay": bg_delay,
                        "teleports": teleports,
                        "unfinished": unfinished,
                    })
    return rows


def _make_valid_freeze_payload():
    """Build a fully valid protocol_frozen.json payload referencing published Stage-1/2 maps & checkpoints."""
    manifest = json.loads(ms.DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    maps_cfg = {}
    for letter, mkey in (("A", "map_a_v1"), ("B", "map_b_v1")):
        s1 = manifest["stage1"][mkey]
        net_fname = "{}.net.xml".format(s1["stem"])
        net_sha = s1["files"][net_fname]["sha256"]
        net_abs = str(ms.PUBLISHED_DIR / net_fname)
        weights = proto.map_stratum_weights(net_abs)
        q1_seeds = list(me.select_main_q1_seeds(letter, 150))
        q2_seeds_i1 = list(me.select_main_q2_seeds(letter, 0))
        q2_seeds_i3 = list(me.select_main_q2_seeds(letter, 1))
        l2_sel = {
            "status": ms.REGIME_QUALIFIED,
            "load_cell": "R1",
            "H_s": 50.0,
            "H_ts1_s": 48.0,
            "headroom_pct_a0t": 0.12,
            "eligible_replanners": ["A3", "A4*-F1F2"],
            "b_star": "A3",
            "margin_m_s": 15.0,
            "forces_q1_unresolved": False,
            "disqualified_cheaper_than_b_star": [],
            "folds": [
                {"train_fold": 0, "train_scenarios": list(range(61200, 61220)), "val_scenarios": list(range(61220, 61240))},
                {"train_fold": 1, "train_scenarios": list(range(61220, 61240)), "val_scenarios": list(range(61200, 61220))},
            ],
        }
        def _q2_l2(cell_name: str, seed_base: int) -> dict:
            return {
                "status": ms.REGIME_QUALIFIED,
                "load_cell": cell_name,
                "H_s": 40.0,
                "H_ts1_s": 38.0,
                "headroom_pct_a0t": 0.10,
                "eligible_replanners": ["A3"],
                "b_star": "A3",
                "margin_m_s": 13.3333,
                "forces_q1_unresolved": False,
                "disqualified_cheaper_than_b_star": [],
                "folds": [
                    {"train_fold": 0, "train_scenarios": list(range(seed_base, seed_base + 15)),
                     "val_scenarios": list(range(seed_base + 15, seed_base + 30))},
                    {"train_fold": 1, "train_scenarios": list(range(seed_base + 15, seed_base + 30)),
                     "val_scenarios": list(range(seed_base, seed_base + 15))},
                ],
            }

        maps_cfg[mkey] = {
            "net_sha256": net_sha,
            "stratum_weights": weights,
            "q1": {
                "status": ms.REGIME_QUALIFIED,
                "load_cell": "R1",
                "eligible_replanners": ["A3", "A4*-F1F2"],
                "b_star": "A3",
                "margin_m_s": 15.0,
                "forces_q1_unresolved": False,
                "l2_selection": l2_sel,
                "sample_sizing": {
                    "selected_n": 150,
                    "target_power": 0.80,
                    "target_met": True,
                    "capped_at_400": False,
                    "disclosed_power_at_delta0": 0.91,
                },
                "seeds": q1_seeds,
            },
            "q2": {
                "cells": {
                    "I1": {"eligible_replanners": ["A3"], "b_star": "A3", "seeds": q2_seeds_i1, "l2_selection": _q2_l2("I1", 62200)},
                    "I3": {"eligible_replanners": ["A3"], "b_star": "A3", "seeds": q2_seeds_i3, "l2_selection": _q2_l2("I3", 62230)},
                },
            },
        }
    # Mandatory Q1+Q2 runs = 2 * (276*(5+5) + 2*60*(5+3)) = 7,440; exact byte forecast for 10,000 runs cleanly >= 100 GiB.
    raw_b = 13_107_200        # 12.5 MiB
    comp_b = 1_887_437        # ~1.8 MiB
    rem_runs = 10_000
    max_grp = 1_380
    comp_tot = rem_runs * comp_b
    work_tot = max_grp * (raw_b - comp_b)
    peak_tot = comp_tot + work_tot
    cur_free = 220 * (1024 ** 3)
    min_free = cur_free - peak_tot
    storage_forecast = {
        "current_free_bytes": cur_free,
        "current_free_gb": round(cur_free / (1024.0 ** 3), 2),
        "pilot_p95_raw_run_bytes": raw_b,
        "pilot_p95_raw_run_mb": round(raw_b / (1024.0 ** 2), 3),
        "pilot_p95_compressed_run_bytes": comp_b,
        "pilot_p95_compressed_run_mb": round(comp_b / (1024.0 ** 2), 3),
        "total_remaining_runs": rem_runs,
        "max_single_group_runs": max_grp,
        "projected_compressed_bytes": comp_tot,
        "projected_compressed_gb": round(comp_tot / (1024.0 ** 3), 2),
        "projected_working_delta_bytes": work_tot,
        "projected_working_delta_gb": round(work_tot / (1024.0 ** 3), 2),
        "projected_peak_consumption_bytes": peak_tot,
        "projected_peak_consumption_gb": round(peak_tot / (1024.0 ** 3), 2),
        "projected_min_free_bytes": min_free,
        "projected_min_free_gb": round(min_free / (1024.0 ** 3), 2),
        "passes_100gb_gate": True,
    }
    return ms.build_protocol_freeze(
        map_manifest_path=ms.DEFAULT_MANIFEST_PATH,
        nyc_gate_limits_path=ms.DEFAULT_NYC_LIMITS_PATH,
        maps_config=maps_cfg,
        storage_forecast=storage_forecast,
    )


def _resign_freeze(obj: dict) -> dict:
    """Simulate an adversary tampering a freeze file and recomputing freeze_sha256 (B2)."""
    body = {k: v for k, v in obj.items() if k != "freeze_sha256"}
    body["freeze_sha256"] = proto.canonical_sha256(body)
    return body


# --------------------------------------------------------------------------
# 1. Exact Boundary Crossed-Bootstrap, Seed-t, Holm, Guardrails & Safety (B1, B4, B5, B8, JSON -inf)
# --------------------------------------------------------------------------
class TestStatisticalPrimitives:
    def test_centered_bootstrap_zero_variance_edge_cases(self):
        draws = np.full(1000, -5.0)
        assert ms.centered_one_sided_bootstrap_p(draws, -5.0, 0.0) == pytest.approx(1.0 / 1001.0)
        assert ms.centered_one_sided_bootstrap_p(draws, -5.0, -5.0) == 1.0
        assert ms.centered_one_sided_bootstrap_p(draws, -5.0, -10.0) == 1.0

    def test_one_sided_seed_t_zero_variance_is_json_safe(self):
        p_lt, t_lt, df = ms.one_sided_seed_t_test([-5.0] * 5, 0.0)
        assert p_lt == 0.0 and t_lt is None and df == 4.0
        p_eq, t_eq, _ = ms.one_sided_seed_t_test([0.0] * 5, 0.0)
        assert p_eq == 1.0 and t_eq is None
        p_gt, t_gt, _ = ms.one_sided_seed_t_test([3.0] * 5, 0.0)
        assert p_gt == 1.0 and t_gt is None

        weights = {STRATUM_M: 0.7, STRATUM_L_2F: 0.2, STRATUM_L_1F: 0.1}
        recs = [
            sp.PairedDifference(-5.0, st, "{}_d{}".format(st, i % 2), 100 * idx + i, ts)
            for idx, st in enumerate((STRATUM_M, STRATUM_L_2F, STRATUM_L_1F))
            for i in range(4) for ts in range(5)
        ]
        est = ms.estimate_paired_differences(recs, weights, draws=200, seed=5)
        btest = ms.one_sided_boundary_test(est, 0.0)
        assert btest.seed_t_zero_variance is True
        assert btest.seed_t_statistic is None
        dumped = ms.json_dumps_strict(asdict(btest))
        assert '"seed_t_statistic": null' in dumped

    def test_b1_pattern2_refuses_missing_or_collapsed_destination(self):
        with pytest.raises(ms.MultimapStatsError, match="destination"):
            ms.normalize_cluster_metadata({"scenario_seed": 1, "stratum": STRATUM_M}, pattern=2)
        with pytest.raises(ms.MultimapStatsError, match="destination"):
            ms.normalize_cluster_metadata({"scenario_seed": 1, "stratum": STRATUM_M, "destination": STRATUM_M}, pattern=2)
        bad_row = {"scenario_seed": 1, "stratum": STRATUM_M, "train_seed": 101, "mean_cost": 300.0}
        with pytest.raises(ms.MultimapStatsError, match="destination"):
            ms._build_paired_records_for_metric([bad_row], [bad_row], ms.PRIMARY, pattern=2)

    def test_b8_pattern3_stratum_none_normalizes_to_multi(self):
        st, dest = ms.normalize_cluster_metadata({"scenario_seed": 64001, "stratum": None}, pattern=3)
        assert st == ms.MULTI_STRATUM and dest == "scenario:64001"
        st2, dest2 = ms.normalize_cluster_metadata({"scenario_seed": 64001, "stratum": ms.MULTI_STRATUM}, pattern=3)
        assert st2 == ms.MULTI_STRATUM and dest2 == "scenario:64001"

    def test_holm_stepdown_two_maps(self):
        res = ms.one_sided_holm_stepdown({"map_a": 0.01, "map_b": 0.04}, alpha=0.05)
        assert res["map_a"]["reject"] is True and res["map_a"]["threshold"] == 0.025
        assert res["map_b"]["reject"] is True and res["map_b"]["threshold"] == 0.05

        res2 = ms.one_sided_holm_stepdown({"map_a": 0.03, "map_b": 0.04}, alpha=0.05)
        assert res2["map_a"]["reject"] is False
        assert res2["map_b"]["reject"] is False

    def test_estimate_refuses_stratum_x_and_missing_strata(self):
        weights = {STRATUM_M: 0.7, STRATUM_L_2F: 0.2, STRATUM_L_1F: 0.1}
        rec_x = [sp.PairedDifference(1.0, STRATUM_X, "d0", 1, 101)]
        with pytest.raises(ms.MultimapStatsError, match="Stratum X"):
            ms.estimate_paired_differences(rec_x, weights, draws=100)
        rec_missing = [sp.PairedDifference(1.0, STRATUM_M, "d0", 1, 101)]
        with pytest.raises(ms.MultimapStatsError, match="exact strata"):
            ms.estimate_paired_differences(rec_missing, weights, draws=100)

    def test_two_estimands_reported_side_by_side(self):
        rng = np.random.default_rng(7)
        weights = {STRATUM_M: 0.7, STRATUM_L_2F: 0.2, STRATUM_L_1F: 0.1}
        recs = []
        for st, n_sc in ((STRATUM_M, 20), (STRATUM_L_2F, 10), (STRATUM_L_1F, 6)):
            for i in range(n_sc):
                for ts in range(5):
                    recs.append(sp.PairedDifference(
                        float(rng.normal(-8.0 + ts * 3.0, 2.0)), st, "{}_d{}".format(st, i % 3),
                        1000 * len(st) + i, ts))
        est = ms.estimate_paired_differences(recs, weights, draws=1000, seed=42)
        assert est.recipe_ci_95 is not None
        w_recipe = est.recipe_ci_95[1] - est.recipe_ci_95[0]
        w_fixed = est.fixed_checkpoint_ci_95[1] - est.fixed_checkpoint_ci_95[0]
        assert w_recipe > w_fixed

    def test_b5_guardrail_skewed_p90_counterexample_not_passed(self):
        recs = [
            sp.PairedDifference(500.0 if i == 0 else 0.0, ms.MULTI_STRATUM, "scenario:{}".format(i), i, ts)
            for i in range(50) for ts in range(5)
        ]
        est_skew = ms.estimate_paired_differences(recs, ms.MULTI_WEIGHTS, draws=4000, seed=7)
        est_zero = ms.estimate_paired_differences(
            [sp.PairedDifference(-1.0, ms.MULTI_STRATUM, "scenario:{}".format(i), i, ts)
             for i in range(50) for ts in range(5)],
            ms.MULTI_WEIGHTS, draws=500, seed=8,
        )
        estimates = {g: est_zero for g in ms.GUARDRAIL_NAMES}
        estimates["p90"] = est_skew
        margins = {g: 30.0 for g in ms.GUARDRAIL_NAMES}
        res = ms.evaluate_guardrails_one_sided(estimates, margins, alpha=0.05)
        assert res["guardrails"]["p90"]["holm_adjusted_upper"] > 30.0
        assert res["guardrails"]["p90"]["holm_adjusted_upper_within_margin"] is False
        assert res["guardrails"]["p90"]["status"] == ms.SAFETY_NOT_ESTABLISHED
        assert res["overall_guardrail_status"] == ms.SAFETY_NOT_ESTABLISHED

    def test_b4_real_nyc_safety_unresolved_gate_and_heavy_cell_enforcement(self):
        nyc_run = (
            REPO / "runs_multimap" / "nyc_gate_ref" / "I2" / "base"
            / "nyc-gate-ref_mm3-nyc-ref_I2_A3_tp-on300_primary_s100200_r0_dbe5f9246d5fbdb6"
        )
        assert nyc_run.is_dir(), "Expected cached Fixed NYC run directory"
        canon = qm.extract_run_events(nyc_run)
        got = ms.extract_safety_event_counts(nyc_run)
        assert got["counts"] == canon["counts"]
        assert got["counts"]["emergency_stop"] == 1
        assert got["counts"]["emergency_braking"] == 2
        assert got["denominators"] == canon["denominators"]

        limits = json.loads(ms.DEFAULT_NYC_LIMITS_PATH.read_text(encoding="utf-8"))
        clean_rec = {**got, "counts": {k: 0 for k in got["counts"]}}
        jam_rec = {**got, "counts": {**{k: 0 for k in got["counts"]}, "jam_teleport": 1}}
        # Unresolved zero-event inspection MUST block ok=True even when rate <= limit!
        ev_unres = ms.evaluate_arm_safety([jam_rec] + [clean_rec] * 99, limits, "I1")
        assert ev_unres["within_nyc_limits"] is True
        assert any(msg.startswith("jam_teleport:") for msg in ev_unres["unresolved_inspections"])
        assert ev_unres["inspections_clear"] is False
        assert ev_unres["ok"] is False
        ev_res = ms.evaluate_arm_safety(
            [jam_rec] + [clean_rec] * 99, limits, "I1", resolved_inspections=["jam_teleport"])
        assert ev_res["unresolved_inspections"] == []
        assert ev_res["ok"] is True

        # B4 Round-3: Weakening min_clean_arrival_rate below 0.983 on P2 / I1 / I2 MUST ALSO raise!
        rec_97 = {**clean_rec, "clean_arrival_rate": 0.97, "unfinished_rate": 0.0}
        for std_cell in ("R1", "I1", "I2"):
            with pytest.raises(ms.MultimapStatsError, match="below required floor"):
                ms.evaluate_arm_safety([rec_97], limits, std_cell, min_clean_arrival_rate=0.97)

        # B4 Round-2: evaluate_arm_safety itself MUST refuse missing nyc_clean_rates on heavy cells I3/I4/S1,
        # AND with calibrated nyc_clean_rates MUST fail 98.4% clean arrival on ALL THREE (I3, I4, S1)!
        rec_984 = {**clean_rec, "clean_arrival_rate": 0.984, "unfinished_rate": 0.0}
        with pytest.raises(ms.MultimapStatsError, match="requires measured Fixed NYC clean arrival rate"):
            ms.evaluate_arm_safety([rec_984], limits, "I3")
        nyc_rates = ms.load_nyc_clean_arrival_rates()
        for heavy_cell in ("I3", "I4", "S1"):
            ev_heavy = ms.evaluate_arm_safety([rec_984], limits, heavy_cell, nyc_clean_rates=nyc_rates)
            assert ev_heavy["gridlock_free"] is False
            assert ev_heavy["ok"] is False
            with pytest.raises(ms.MultimapStatsError, match="below required floor"):
                ms.evaluate_arm_safety(
                    [rec_984], limits, heavy_cell, min_clean_arrival_rate=0.983, nyc_clean_rates=nyc_rates)

        # Plan v3 §§5.4, 6.3: Static FR controls gate MAP families (collision/estop hard-zero; wrong_lane_teleport
        # hard-zero unless explicitly resolved via scoped "FR:wrong_lane_teleport"), NOT replanner yielding/jam/clean.
        fr_overload_rec = {
            **clean_rec,
            "counts": {
                **{k: 0 for k in got["counts"]},
                "yielding_teleport": 30,
                "jam_teleport": 5,
                "emergency_braking": 10,
            },
            "clean_arrival_rate": 0.94,
            "unfinished_rate": 0.02,
        }
        ev_fr_clean = ms.evaluate_arm_safety([fr_overload_rec], limits, "R0", is_fixed_route=True)
        assert ev_fr_clean["ok"] is True
        assert ev_fr_clean["families"]["yielding_teleport"]["events"] == 30

        fr_wlt_rec = {**fr_overload_rec, "counts": {**fr_overload_rec["counts"], "wrong_lane_teleport": 2}}
        ev_fr_wlt_fail = ms.evaluate_arm_safety([fr_wlt_rec], limits, "R0", is_fixed_route=True)
        assert ev_fr_wlt_fail["ok"] is False
        assert ev_fr_wlt_fail["within_nyc_limits"] is False
        assert ev_fr_wlt_fail["inspections_clear"] is False

        ev_fr_wlt_ok = ms.evaluate_arm_safety(
            [fr_wlt_rec], limits, "R0", is_fixed_route=True, resolved_inspections=["FR:wrong_lane_teleport"])
        assert ev_fr_wlt_ok["ok"] is True
        assert ev_fr_wlt_ok["unresolved_inspections"] == []

        # Standalone evaluate_arm_safety MUST also reject FR:wrong_lane_teleport waiver on a congestion-free run,
        # while accepting heavy-load standstill congestion (>=300 s/veh mean stall, e.g. 107k s / 225 veh)!
        fr_wlt_freeflow = {
            **clean_rec,
            "counts": {**{k: 0 for k in got["counts"]}, "wrong_lane_teleport": 1},
            "controlled_requested": 225,
            "stalled_veh_s": 40000.0,  # 177.8 s/veh < 300 s/veh (light traffic) -> MUST fail!
        }
        ev_fr_wlt_ff = ms.evaluate_arm_safety(
            [fr_wlt_freeflow], limits, "R0", is_fixed_route=True, resolved_inspections=["FR:wrong_lane_teleport"])
        assert ev_fr_wlt_ff["ok"] is False
        assert ev_fr_wlt_ff["within_nyc_limits"] is False

        fr_wlt_stalled = {**fr_wlt_freeflow, "stalled_veh_s": 100000.0}  # 444.4 s/veh >= 300 s/veh -> OVERLOAD!
        ev_fr_wlt_st = ms.evaluate_arm_safety(
            [fr_wlt_stalled], limits, "R0", is_fixed_route=True, resolved_inspections=["FR:wrong_lane_teleport"])
        assert ev_fr_wlt_st["ok"] is True

        # group_by_scenario=True averages unequal replicates per scenario (1/3/3 P2 design) without hiding events!
        sc_m = [{**clean_rec, "scenario_seed": 100 + i, "counts": {k: 0 for k in got["counts"]},
                 "denominators": {k: 225 for k in got["denominators"]}, "clean_arrival_rate": 1.0,
                 "unfinished_rate": 0.0} for i in range(2)]
        sc_l = [{**clean_rec, "scenario_seed": 200, "counts": {**{k: 0 for k in got["counts"]}, "yielding_teleport": 1},
                 "denominators": {k: 225 for k in got["denominators"]}, "clean_arrival_rate": 224 / 225,
                 "unfinished_rate": 0.0} for _ in range(3)]
        # Raw pooled: 3 / (5*225) = 2.667/1k (>1.111 -> False); scenario-averaged: 1 / (3*225) = 1.481/1k (exact 1:1 per scenario)
        ev_raw = ms.evaluate_arm_safety(sc_m + sc_l, limits, "R0", group_by_scenario=False)
        ev_grp = ms.evaluate_arm_safety(sc_m + sc_l, limits, "R0", group_by_scenario=True)
        assert abs(ev_raw["families"]["yielding_teleport"]["rate_per_1k"] - (3000.0 / 1125.0)) < 1e-5
        assert abs(ev_grp["families"]["yielding_teleport"]["rate_per_1k"] - (1000.0 / 675.0)) < 1e-5
        assert ev_grp["families"]["yielding_teleport"]["events"] == 3
        with pytest.raises(ms.MultimapStatsError, match="scenario_seed"):
            ms.evaluate_arm_safety(
                [{k: v for k, v in clean_rec.items() if k != "scenario_seed"}], limits, "R0", group_by_scenario=True)

        # Astra Round-5 bypass regressions:
        # 1) Fractional/bool/string event counts & zero denominators MUST raise MultimapStatsError!
        for bad_cnt in (0.5, True, "0", -1):
            bad_ev_rec = {**fr_wlt_stalled, "counts": {**fr_wlt_stalled["counts"], "collision": bad_cnt}}
            with pytest.raises(ms.MultimapStatsError, match="event count"):
                ms.evaluate_arm_safety(
                    [bad_ev_rec], limits, "R0", is_fixed_route=True, resolved_inspections=["FR:wrong_lane_teleport"])
            with pytest.raises(ms.MultimapStatsError, match="event count"):
                ms._fr_run_has_overload_congestion(bad_ev_rec)
        zero_denom_rec = {
            **clean_rec,
            "counts": {**{k: 0 for k in got["counts"]}, "collision": 1},
            "denominators": {k: 0 for k in got["denominators"]},
        }
        for grp_flag in (False, True):
            with pytest.raises(ms.MultimapStatsError, match="denominator"):
                ms.evaluate_arm_safety([zero_denom_rec], limits, "R0", group_by_scenario=grp_flag)

        # 2) Malformed/mismatched trip_ledger.json summary.controlled.trips MUST raise in BOTH
        # extract_safety_event_counts AND load_nyc_clean_arrival_rates!
        from unittest.mock import patch
        led_path = Path(ms.run_artifact_paths(nyc_run)["ledger"])
        orig_led = json.loads(led_path.read_text(encoding="utf-8"))
        orig_rt = Path.read_text
        for bad_trips in (True, "100", 100.7, 100):
            mut_led = json.loads(json.dumps(orig_led))
            mut_led["summary"]["controlled"]["trips"] = bad_trips
            with patch.object(
                Path, "read_text",
                lambda self, *a, _l=mut_led, **kw: json.dumps(_l) if self == led_path else orig_rt(self, *a, **kw),
            ):
                with pytest.raises(ms.MultimapStatsError, match="controlled trips"):
                    ms.extract_safety_event_counts(nyc_run)
        i3_led = next((ms.DEFAULT_NYC_GATE_REF_DIR / "I3").rglob("trip_ledger.json"))
        orig_i3 = json.loads(i3_led.read_text(encoding="utf-8"))
        for bad_kind, mut_fn in (
            ("bad_trips", lambda o: o["summary"]["controlled"].__setitem__("trips", "22500")),
            ("missing_clean", lambda o: o["summary"]["controlled"]["outcomes"].pop("ARRIVED_CLEAN", None)),
            ("wrong_clean", lambda o: o["summary"]["controlled"]["outcomes"].__setitem__("ARRIVED_CLEAN", 1)),
        ):
            mut_i3 = json.loads(json.dumps(orig_i3))
            mut_fn(mut_i3)
            with patch.object(
                Path, "read_text",
                lambda self, *a, _l=mut_i3, **kw: json.dumps(_l) if self == i3_led else orig_rt(self, *a, **kw),
            ):
                with pytest.raises(ms.MultimapStatsError):
                    ms.load_nyc_clean_arrival_rates()
        for mut_fn in (
            lambda o: o["summary"]["controlled"]["outcomes"].pop("ARRIVED_CLEAN", None),
            lambda o: o["summary"]["controlled"]["outcomes"].__setitem__("ARRIVED_CLEAN", 1),
        ):
            mut_led = json.loads(json.dumps(orig_led))
            mut_fn(mut_led)
            with patch.object(
                Path, "read_text",
                lambda self, *a, _l=mut_led, **kw: json.dumps(_l) if self == led_path else orig_rt(self, *a, **kw),
            ):
                with pytest.raises(ms.MultimapStatsError, match="ARRIVED_CLEAN"):
                    ms.extract_safety_event_counts(nyc_run)

        # 3) Mismatched result.json scenario_seed OR fractional provenance seed (61200.5) MUST fail recompute!
        l2_r0_dir = REPO / "runs_multimap" / "mm5_l2_map_a_p2_R0"
        if l2_r0_dir.is_dir():
            first_res = next((l2_r0_dir / "base").glob("*/result.json"))
            first_prov = first_res.parent / "provenance.json"
            orig_res_obj = json.loads(first_res.read_text(encoding="utf-8"))
            orig_prov_obj = json.loads(first_prov.read_text(encoding="utf-8"))
            mut_res_obj = {**orig_res_obj, "scenario_seed": int(orig_res_obj["scenario_seed"]) + 1}
            with patch.object(
                Path, "read_text",
                lambda self, *a, _r=mut_res_obj, **kw: json.dumps(_r) if self == first_res else orig_rt(self, *a, **kw),
            ):
                with pytest.raises(ms.MultimapStatsError, match="scenario_seed"):
                    ms.recompute_l2_from_saved_ledgers(
                        "map_a_v1", {"pattern": 2, "l2_selection": {"load_cell": "R0", "l2_campaign_dir": "mm5_l2_map_a_p2_R0"}})
            mut_prov_f = json.loads(json.dumps(orig_prov_obj))
            mut_res_f = json.loads(json.dumps(orig_res_obj))
            frac_seed = float(orig_res_obj["scenario_seed"]) + 0.5
            mut_prov_f["extra"]["spec"]["scenario_seed"] = frac_seed
            mut_res_f["spec"]["scenario_seed"] = frac_seed
            with patch.object(
                Path, "read_text",
                lambda self, *a, _p=mut_prov_f, _r=mut_res_f, **kw: (
                    json.dumps(_p) if self == first_prov else (json.dumps(_r) if self == first_res else orig_rt(self, *a, **kw))
                ),
            ):
                with pytest.raises(ms.MultimapStatsError, match="non-integer"):
                    ms.recompute_l2_from_saved_ledgers(
                        "map_a_v1", {"pattern": 2, "l2_selection": {"load_cell": "R0", "l2_campaign_dir": "mm5_l2_map_a_p2_R0"}})

        # Scoped "FR:wrong_lane_teleport" MUST NEVER clear a replanner's wrong_lane_teleport (tested on I1 below
        # the rate limit where zero_event_rule=True isolates the inspection layer!), dict/str encodings MUST raise,
        # and FR collision / emergency_stop MUST remain strictly unwaivable hard-zero!
        rep_wlt_i1_rec = {
            **clean_rec,
            "counts": {**{k: 0 for k in got["counts"]}, "wrong_lane_teleport": 1},
            "denominators": {k: 20000 for k in got["denominators"]},
            "clean_arrival_rate": 1.0,
            "unfinished_rate": 0.0,
        }
        ev_rep_wlt = ms.evaluate_arm_safety(
            [rep_wlt_i1_rec], limits, "I1", is_fixed_route=False, resolved_inspections=["FR:wrong_lane_teleport"])
        assert ev_rep_wlt["within_nyc_limits"] is True
        assert ev_rep_wlt["inspections_clear"] is False
        assert ev_rep_wlt["ok"] is False

        for bad_res in ({"FR:wrong_lane_teleport": False}, "FR:wrong_lane_teleport", [""]):
            with pytest.raises(ms.MultimapStatsError, match="resolved_inspections"):
                ms.evaluate_arm_safety([fr_wlt_rec], limits, "R0", is_fixed_route=True, resolved_inspections=bad_res)

        # FR:emergency_stop MUST remain strictly unwaivable everywhere; FR:collision MUST be blocked on Q1
        # (pattern=2) and on congestion-free runs, and permitted on Q2 (pattern=3) ONLY with verified OVERLOAD proof!
        fr_estop_rec = {**fr_overload_rec, "counts": {**fr_overload_rec["counts"], "emergency_stop": 1}}
        ev_estop = ms.evaluate_arm_safety(
            [fr_estop_rec], limits, "R0", is_fixed_route=True,
            resolved_inspections=["emergency_stop", "FR:emergency_stop"])
        assert ev_estop["ok"] is False
        assert ev_estop["within_nyc_limits"] is False

        fr_col_ff = {**clean_rec, "counts": {**{k: 0 for k in got["counts"]}, "collision": 1}, "stalled_veh_s": 0.0}
        ev_col_ff = ms.evaluate_arm_safety(
            [fr_col_ff], limits, "I3", is_fixed_route=True, nyc_clean_rates=nyc_rates,
            resolved_inspections=["FR:collision"])
        assert ev_col_ff["ok"] is False
        fr_col_ov = {**fr_overload_rec, "counts": {**fr_overload_rec["counts"], "collision": 2}}
        # Standalone evaluate_arm_safety MUST reject FR:collision on Pattern 2 R0 even with congestion!
        ev_col_r0 = ms.evaluate_arm_safety(
            [fr_col_ov], limits, "R0", is_fixed_route=True,
            resolved_inspections=["FR:collision", "FR:wrong_lane_teleport"])
        assert ev_col_r0["ok"] is False
        assert ev_col_r0["within_nyc_limits"] is False
        # And on Pattern 2 R0, FR:collision MUST NOT relax the collision==0 check on simultaneous wrong_lane_teleport!
        fr_col_wlt_r0 = {**fr_col_ov, "counts": {**fr_col_ov["counts"], "wrong_lane_teleport": 1}}
        ev_col_wlt_r0 = ms.evaluate_arm_safety(
            [fr_col_wlt_r0], limits, "R0", is_fixed_route=True,
            resolved_inspections=["FR:collision", "FR:wrong_lane_teleport"])
        assert ev_col_wlt_r0["ok"] is False
        assert ev_col_wlt_r0["families"]["wrong_lane_teleport"]["ok"] is False

        ev_col_unres = ms.evaluate_arm_safety(
            [fr_col_ov], limits, "I3", is_fixed_route=True, nyc_clean_rates=nyc_rates)
        assert ev_col_unres["ok"] is False
        ev_col_ok = ms.evaluate_arm_safety(
            [fr_col_ov], limits, "I3", is_fixed_route=True, nyc_clean_rates=nyc_rates,
            resolved_inspections=["FR:collision"])
        assert ev_col_ok["ok"] is True

        # Fabricated Q2 FR:collision freeze MUST fail validation without independent raw-ledger recomputation!
        mut_col_freeze = json.loads(json.dumps(_make_valid_freeze_payload()))
        mut_col_freeze["maps"]["map_a_v1"]["q2"]["cells"]["I3"]["l2_selection"].update({
            "resolved_inspections": ["FR:collision"],
            "inspection_records": [{
                "token": "FR:collision",
                "attribution": "OVERLOAD",
                "evidence": "Fabricated 999 collisions must fail without raw recomputation.",
                "verified_events": 999,
                "verified_runs": [
                    {"arm": "FR-time", "scenario_seed": 62230, "sumo_replicate": 0, "collisions": 999},
                ],
            }],
        })
        mut_col_freeze = _resign_freeze(mut_col_freeze)
        with pytest.raises(ms.MultimapStatsError, match="raw-ledger recomputation"):
            ms._validate_protocol_freeze_object(
                mut_col_freeze, map_manifest_path=ms.DEFAULT_MANIFEST_PATH,
                nyc_gate_limits_path=ms.DEFAULT_NYC_LIMITS_PATH)

        # Even on LOW_HEADROOM Q1, a fabricated FR:collision waiver MUST be rejected before qualification branch!
        mut_low_q1 = json.loads(json.dumps(_make_valid_freeze_payload()))
        mut_low_q1["maps"]["map_a_v1"]["q1"]["status"] = ms.REGIME_LOW_HEADROOM
        mut_low_q1["maps"]["map_a_v1"]["q1"]["l2_selection"].update({
            "resolved_inspections": ["FR:collision"],
            "inspection_records": [{
                "token": "FR:collision", "attribution": "OVERLOAD",
                "evidence": "Fabricated LOW_HEADROOM Q1 FR:collision must be rejected.",
                "verified_events": 999,
                "verified_runs": [{"arm": "FR-time", "scenario_seed": 61200, "sumo_replicate": 0, "collisions": 999}],
            }],
        })
        mut_low_q1 = _resign_freeze(mut_low_q1)
        with pytest.raises(ms.MultimapStatsError, match="disallowed resolved_inspections"):
            ms._validate_protocol_freeze_object(
                mut_low_q1, map_manifest_path=ms.DEFAULT_MANIFEST_PATH,
                nyc_gate_limits_path=ms.DEFAULT_NYC_LIMITS_PATH)

        # Fractional provenance/result pattern (3.9) MUST fail recompute_l2_from_saved_ledgers!
        l2_i3_dir = REPO / "runs_multimap" / "mm5_l2_map_a_p3_I3"
        if l2_i3_dir.is_dir():
            first_i3_res = next((l2_i3_dir / "base").glob("*/result.json"))
            first_i3_prov = first_i3_res.parent / "provenance.json"
            orig_i3_r = json.loads(first_i3_res.read_text(encoding="utf-8"))
            orig_i3_p = json.loads(first_i3_prov.read_text(encoding="utf-8"))
            mut_i3_r = json.loads(json.dumps(orig_i3_r))
            mut_i3_p = json.loads(json.dumps(orig_i3_p))
            mut_i3_r["spec"]["pattern"] = 3.9
            mut_i3_p["extra"]["spec"]["pattern"] = 3.9
            with patch.object(
                Path, "read_text",
                lambda self, *a, _p=mut_i3_p, _r=mut_i3_r, **kw: (
                    json.dumps(_p) if self == first_i3_prov else (json.dumps(_r) if self == first_i3_res else orig_rt(self, *a, **kw))
                ),
            ):
                with pytest.raises(ms.MultimapStatsError, match="pattern"):
                    ms.recompute_l2_from_saved_ledgers(
                        "map_a_v1", {"pattern": 3, "l2_selection": {"load_cell": "I3", "l2_campaign_dir": "mm5_l2_map_a_p3_I3"}})

        # Scoped FR:collision MUST NEVER clear a replanner's collision under I1 zero-event rule!
        rep_col_i1 = {**rep_wlt_i1_rec, "counts": {**{k: 0 for k in got["counts"]}, "collision": 1}}
        ev_rep_col = ms.evaluate_arm_safety(
            [rep_col_i1], limits, "I1", is_fixed_route=False, resolved_inspections=["FR:collision"])
        assert ev_rep_col["within_nyc_limits"] is True
        assert ev_rep_col["inspections_clear"] is False
        assert ev_rep_col["ok"] is False

        # Confirmatory Q1 (pattern=2) MUST strictly forbid FR:collision even with inspection_records!
        q1_col_sel = {
            "resolved_inspections": ["FR:collision"],
            "inspection_records": [{
                "token": "FR:collision",
                "attribution": "OVERLOAD",
                "evidence": "Attempted Q1 FR collision waiver must be rejected.",
                "verified_events": 1,
                "verified_runs": [
                    {"arm": "FR-time", "scenario_seed": 61200, "sumo_replicate": 0, "collisions": 1},
                ],
            }],
        }
        with pytest.raises(ms.MultimapStatsError, match="disallowed resolved_inspections"):
            ms._validate_l2_resolved_inspections(q1_col_sel, "q1_test", pattern=2)
        # Descriptive Q2 (pattern=3) accepts exact 1-for-1 congested FR:collision record and rejects mismatch!
        raw_q2_col = {
            ("FR-time", 61200, 0): {
                "counts": {**{k: 0 for k in ms.EVENT_FAMILIES}, "collision": 1, "yielding_teleport": 3},
                "live_conflicting_greens": 0,
            },
        }
        assert ms._validate_l2_resolved_inspections(
            q1_col_sel, "q2_test", pattern=3, raw_fr_records=raw_q2_col) == ["FR:collision"]
        with pytest.raises(ms.MultimapStatsError, match="declared verified_runs"):
            ms._validate_l2_resolved_inspections(
                q1_col_sel, "q2_test", pattern=3, raw_fr_records={})

        # Freeze schema + raw-run OVERLOAD proof enforcement for l2_selection.resolved_inspections:
        base_freeze = _make_valid_freeze_payload()
        for bad_label, mut_fn in (
            ("explicit_null", lambda l2: l2.__setitem__("resolved_inspections", None)),
            ("dict_waiver", lambda l2: l2.__setitem__("resolved_inspections", {"FR:wrong_lane_teleport": False})),
            ("unhashable_entry", lambda l2: l2.__setitem__("resolved_inspections", [{"token": "FR:wrong_lane_teleport"}])),
            ("unscoped_replanner_tag", lambda l2: l2.__setitem__("resolved_inspections", ["FR:wrong_lane_teleport", "wrong_lane_teleport"])),
            ("unbacked_waiver", lambda l2: l2.__setitem__("resolved_inspections", ["FR:wrong_lane_teleport"])),
            ("orphan_records", lambda l2: l2.__setitem__("inspection_records", [{"token": "wrong_lane_teleport"}])),
            ("extra_record", lambda l2: l2.update({
                "resolved_inspections": ["FR:wrong_lane_teleport"],
                "inspection_records": [
                    {
                        "token": "FR:wrong_lane_teleport",
                        "attribution": "OVERLOAD",
                        "evidence": "Verified static-FR turn-lane queue spillback under heavy R0 demand.",
                        "verified_events": 1,
                        "verified_runs": [
                            {"arm": "FR-len", "scenario_seed": 61200, "sumo_replicate": 0, "wrong_lane_teleports": 1},
                        ],
                    },
                    {"token": "wrong_lane_teleport", "attribution": "OVERLOAD"},
                ],
            })),
        ):
            mut = json.loads(json.dumps(base_freeze))
            mut_fn(mut["maps"]["map_a_v1"]["q1"]["l2_selection"])
            mut = _resign_freeze(mut)
            with pytest.raises(ms.MultimapStatsError):
                ms._validate_protocol_freeze_object(
                    mut, map_manifest_path=ms.DEFAULT_MANIFEST_PATH,
                    nyc_gate_limits_path=ms.DEFAULT_NYC_LIMITS_PATH)

        # Missing live_conflicting_greens MUST fail both standalone evaluate_arm_safety and raw helper,
        # AND extract_safety_event_counts MUST reject raw monitor.json coercion (bool/str/float/neg/None/missing)!
        from unittest.mock import patch
        mon_path = nyc_run / mp.MONITOR
        orig_mon = json.loads(mon_path.read_text(encoding="utf-8"))
        orig_read_text = Path.read_text
        for bad_lcg in (False, "0", 0.75, -0.5, -1, None, "__MISSING__"):
            mut_mon = json.loads(json.dumps(orig_mon))
            if bad_lcg == "__MISSING__":
                mut_mon["live_conflicting_greens"].pop("count", None)
            else:
                mut_mon["live_conflicting_greens"]["count"] = bad_lcg
            with patch.object(
                Path, "read_text",
                lambda self, *a, _m=mut_mon, **kw: json.dumps(_m) if self == mon_path else orig_read_text(self, *a, **kw),
            ):
                with pytest.raises(ms.MultimapStatsError, match="live_conflicting_greens"):
                    ms.extract_safety_event_counts(nyc_run)

        fr_missing_cg = {k: v for k, v in fr_wlt_rec.items() if k != "live_conflicting_greens"}
        with pytest.raises(ms.MultimapStatsError, match="live_conflicting_greens"):
            ms.evaluate_arm_safety(
                [fr_missing_cg], limits, "R0", is_fixed_route=True, resolved_inspections=["FR:wrong_lane_teleport"])

        # Valid structured inspection record passes schema + exact raw-run OVERLOAD verification,
        # while missing live_conflicting_greens, miscounted events, OR a congestion-free run (ytp+jtp==0) MUST fail!
        valid_l2_sel = {
            "resolved_inspections": ["FR:wrong_lane_teleport"],
            "inspection_records": [{
                "token": "FR:wrong_lane_teleport",
                "attribution": "OVERLOAD",
                "evidence": "Verified static-FR turn-lane queue spillback under heavy R0 demand.",
                "verified_events": 2,
                "verified_runs": [
                    {"arm": "FR-len", "scenario_seed": 61200, "sumo_replicate": 0, "wrong_lane_teleports": 2},
                ],
            }],
        }
        raw_ok = {
            ("FR-len", 61200, 0): {
                "counts": {**{k: 0 for k in ms.EVENT_FAMILIES}, "wrong_lane_teleport": 2, "yielding_teleport": 5},
                "live_conflicting_greens": 0,
            },
        }
        assert ms._validate_l2_resolved_inspections(valid_l2_sel, "test", raw_fr_records=raw_ok) == [
            "FR:wrong_lane_teleport"
        ]
        raw_missing_cg = {
            ("FR-len", 61200, 0): {
                "counts": {**{k: 0 for k in ms.EVENT_FAMILIES}, "wrong_lane_teleport": 2, "yielding_teleport": 5},
            },
        }
        with pytest.raises(ms.MultimapStatsError, match="conflicting-green"):
            ms._validate_l2_resolved_inspections(valid_l2_sel, "test", raw_fr_records=raw_missing_cg)
        # Free-flow run with zero congestion (ytp+jtp=0) MUST fail OVERLOAD proof!
        raw_no_cong = {
            ("FR-len", 61200, 0): {
                "counts": {**{k: 0 for k in ms.EVENT_FAMILIES}, "wrong_lane_teleport": 2},
                "live_conflicting_greens": 0,
            },
        }
        with pytest.raises(ms.MultimapStatsError, match="heavy-load congestion"):
            ms._validate_l2_resolved_inspections(valid_l2_sel, "test", raw_fr_records=raw_no_cong)
        # Unrecorded extra FR wrong-lane run MUST fail exact 1-for-1 run reconciliation!
        raw_extra = {
            **raw_ok,
            ("FR-time", 61201, 0): {
                "counts": {**{k: 0 for k in ms.EVENT_FAMILIES}, "wrong_lane_teleport": 1, "yielding_teleport": 4},
                "live_conflicting_greens": 0,
            },
        }
        with pytest.raises(ms.MultimapStatsError, match="declared verified_runs"):
            ms._validate_l2_resolved_inspections(valid_l2_sel, "test", raw_fr_records=raw_extra)


# --------------------------------------------------------------------------
# 2. Leak-Free L1/L2 Split-Half Selection, Sample Sizing & Protocol Freeze (B2, B6, B7)
# --------------------------------------------------------------------------
class TestBlindSelectionAndFreeze:
    def _build_l2_fixture(
        self, *, a0t_cost=500.0, a3_cost=430.0, a3_sd_cost=420.0, a4_cost=440.0,
        a3_sd_safe=True, a3_safe=True, fr_safe=True, use_p2_replicates=True,
        quotas=None,
    ):
        rng = np.random.default_rng(11)
        quotas = quotas or dict(ms.L2_P2_QUOTAS)
        reps = ms.P2_REPLICATES_BY_STRATUM if use_p2_replicates else None
        costs_map = {
            "FR-len": a0t_cost + 40.0,
            "FR-time": a0t_cost + 35.0,
            "A0t": a0t_cost,
            "A3": a3_cost,
            "A3-sd": a3_sd_cost,
            "A4-G2": a4_cost + 12.0,
            "A4-G2-sd": a4_cost + 14.0,
            "A4*-F1F2": a4_cost,
            "A4*-F1F2-sd": a4_cost + 2.0,
            "A4*-F1F2F3": a4_cost + 5.0,
            "A4*-F1F2F3-sd": a4_cost + 7.0,
        }
        rows_by_arm = {
            arm: _make_synthetic_rows(
                rng, scenarios_by_stratum=quotas, train_seeds=[0], base_cost=c, delta_cost=0.0,
                sigma_seed=0.0, sigma_scen=2.0, replicates_by_stratum=reps)
            for arm, c in costs_map.items()
        }
        weights = {STRATUM_M: 0.714, STRATUM_L_2F: 0.190, STRATUM_L_1F: 0.096}

        def safety_fn(arm, scen_set):
            if arm in ("FR-len", "FR-time"):
                return {"ok": fr_safe}
            if arm == "A3":
                return {"ok": a3_safe}
            if arm == "A3-sd":
                return {"ok": a3_sd_safe}
            return {"ok": True}

        return rows_by_arm, safety_fn, weights

    def test_l2_split_half_complete_roster_p2_replicates_and_sd_eligibility(self):
        rows, safety_fn, weights = self._build_l2_fixture(a0t_cost=500.0, a3_cost=430.0, a3_sd_cost=420.0)
        res = ms.evaluate_l2_split_half(rows, safety_fn, weights, load_cell="R1")
        assert res["status"] == ms.REGIME_QUALIFIED
        assert res["needs_l2_retry"] is False
        assert res["b_star"] == "A3-sd"
        assert "A3-sd" in res["eligible_replanners"]
        assert res["margin_m_s"] == 15.0
        assert res["forces_q1_unresolved"] is False
        f0 = set(res["folds"][0]["train_scenarios"])
        f1 = set(res["folds"][1]["train_scenarios"])
        assert len(f0) == 20 and len(f1) == 20 and f0.isdisjoint(f1)

    def test_b7_incomplete_l2_roster_quotas_replicates_and_invalid_retry(self):
        rows, safety_fn, weights = self._build_l2_fixture(use_p2_replicates=False)
        with pytest.raises(ms.MultimapStatsError, match="replicates"):
            ms.evaluate_l2_split_half(rows, safety_fn, weights)

        # Astra B7 Round-2: 6-scenario L2 fixture (2 per stratum) MUST be rejected!
        rows_6, sf_6, w_6 = self._build_l2_fixture(quotas={STRATUM_M: 2, STRATUM_L_2F: 2, STRATUM_L_1F: 2})
        with pytest.raises(ms.MultimapStatsError, match="Expected 40 scenarios"):
            ms.evaluate_l2_split_half(rows_6, sf_6, w_6)

        rows_full, _, _ = self._build_l2_fixture(use_p2_replicates=True)
        incomplete = {k: v for k, v in rows_full.items() if k != "FR-len"}
        with pytest.raises(ms.MultimapStatsError, match="Incomplete arm roster"):
            ms.evaluate_l2_split_half(incomplete, safety_fn, weights)

        # Invalid retry rung jump, missing higher rung, AND cross-pattern R4->I1 retry MUST all be rejected!
        primary = {"status": ms.REGIME_QUALIFIED, "load_cell": "R1", "needs_l2_retry": True, "H_s": 36.0}
        bad_retry = {"status": ms.REGIME_QUALIFIED, "load_cell": "R4", "needs_l2_retry": False, "H_s": 55.0}
        with pytest.raises(ms.MultimapStatsError, match="next qualified higher rung"):
            ms.resolve_l2_with_optional_retry(primary, bad_retry, qualified_l1_rungs=["R1", "R2", "R4"], pattern=2)
        with pytest.raises(ms.MultimapStatsError, match="no higher qualified L1 rung exists"):
            ms.resolve_l2_with_optional_retry(
                primary, {"status": ms.REGIME_QUALIFIED, "load_cell": "R3", "needs_l2_retry": False, "H_s": 55.0},
                qualified_l1_rungs=["R1"], pattern=2)
        with pytest.raises(ms.MultimapStatsError, match="not valid for pattern 2"):
            ms.resolve_l2_with_optional_retry(
                {"status": ms.REGIME_QUALIFIED, "load_cell": "R4", "needs_l2_retry": True, "H_s": 36.0},
                {"status": ms.REGIME_QUALIFIED, "load_cell": "I1", "needs_l2_retry": False, "H_s": 55.0},
                qualified_l1_rungs=None, pattern=2)
        good_retry = {"status": ms.REGIME_QUALIFIED, "load_cell": "R2", "needs_l2_retry": False, "H_s": 55.0}
        chosen = ms.resolve_l2_with_optional_retry(primary, good_retry, qualified_l1_rungs=["R1", "R2", "R4"], pattern=2)
        assert chosen["load_cell"] == "R2"

    def test_l2_disqualified_cheaper_arm_forces_unresolved(self):
        rows, safety_fn, weights = self._build_l2_fixture(a0t_cost=500.0, a3_cost=420.0, a3_sd_cost=435.0, a3_safe=False)
        res = ms.evaluate_l2_split_half(rows, safety_fn, weights)
        assert res["status"] == ms.REGIME_QUALIFIED
        assert "A3" not in res["eligible_replanners"]
        assert "A3" in res["disqualified_cheaper_than_b_star"]
        assert res["forces_q1_unresolved"] is True

    def test_l2_low_headroom_and_retry_band(self):
        rows_lo, sf_lo, w = self._build_l2_fixture(a0t_cost=500.0, a3_cost=480.0, a3_sd_cost=485.0, a4_cost=482.0)
        res_lo = ms.evaluate_l2_split_half(rows_lo, sf_lo, w)
        assert res_lo["status"] == ms.REGIME_LOW_HEADROOM
        assert res_lo["margin_m_s"] is None

        rows_mid, sf_mid, _ = self._build_l2_fixture(a0t_cost=500.0, a3_cost=462.0, a3_sd_cost=465.0, a4_cost=470.0)
        res_mid = ms.evaluate_l2_split_half(rows_mid, sf_mid, w)
        assert res_mid["status"] == ms.REGIME_QUALIFIED
        assert res_mid["needs_l2_retry"] is True
        assert 10.0 <= res_mid["margin_m_s"] <= 15.0

    def test_b6_sample_sizing_real_crossed_bootstrap_and_strict_candidates(self):
        rng = np.random.default_rng(19)
        small_var = rng.normal(0.0, 4.0, size=40)
        res_small = ms.size_q1_sample(
            small_var, nyc_variance_ratio=1.2, nyc_seed_variance=1.5, margin_m=15.0,
            n_power_mc=45, boot_draws=100)
        assert res_small["selected_n"] == 150
        assert res_small["target_met"] is True
        b150 = res_small["by_n"]["150"]
        assert "simulated_crossed_boot_power_at_delta0" in b150
        assert "simulated_static_sup_power_at_delta0" in b150
        assert "simulated_guardrail_power_at_delta0" in b150
        assert "simulated_full_transfers_power_at_delta0" in b150
        assert res_small["disclosed_power_at_delta0"] == b150["simulated_full_transfers_power_at_delta0"]

        huge_var = rng.normal(0.0, 90.0, size=40)
        res_cap = ms.size_q1_sample(
            huge_var, nyc_variance_ratio=2.0, nyc_seed_variance=40.0, margin_m=10.0,
            n_power_mc=45, boot_draws=100)
        assert res_cap["selected_n"] == 400
        assert res_cap["capped_at_400"] is True
        assert res_cap["target_met"] is False
        assert 0.0 <= res_cap["disclosed_power_at_delta0"] < 0.80

        # Astra B6 Round-2 edge cases: >400, missing 400 cap, and float 400.99 MUST all raise!
        with pytest.raises(ms.MultimapStatsError, match="containing the 400 cap"):
            ms.size_q1_sample(small_var, nyc_variance_ratio=1.2, nyc_seed_variance=2.0, margin_m=15.0, candidates=[150, 500])
        with pytest.raises(ms.MultimapStatsError, match="containing the 400 cap"):
            ms.size_q1_sample(small_var, nyc_variance_ratio=1.2, nyc_seed_variance=2.0, margin_m=15.0, candidates=[150])
        with pytest.raises(ms.MultimapStatsError, match="exact integers"):
            ms.size_q1_sample(small_var, nyc_variance_ratio=1.2, nyc_seed_variance=2.0, margin_m=15.0, candidates=[150, 400.99])

    def test_b2_protocol_freeze_roundtrip_and_all_resigned_semantic_mutations(self, tmp_path):
        freeze = _make_valid_freeze_payload()
        fpath = tmp_path / "protocol_frozen.json"
        fpath.write_text(ms.json_dumps_strict(freeze), encoding="utf-8")
        verified = ms.verify_protocol_freeze(fpath)
        assert verified["freeze_sha256"] == freeze["freeze_sha256"]
        assert len(verified["checkpoints"]["P2_F1F2"]) == 5
        assert len(verified["checkpoints"]["T3_MIX_V1"]) == 3

        # 1. Raw un-resigned edit fails freeze_sha256 check.
        bad_raw = json.loads(fpath.read_text(encoding="utf-8"))
        bad_raw["maps"]["map_a_v1"]["q1"]["margin_m_s"] = 14.0
        fpath.write_text(ms.json_dumps_strict(bad_raw), encoding="utf-8")
        with pytest.raises(ms.MultimapStatsError, match="freeze_sha256"):
            ms.verify_protocol_freeze(fpath)

        # 2. Adversary recomputes freeze_sha256 after semantic mutations (incl. ALL 7 Astra Round-2 B2 cases)!
        q2_extra_2 = list(me.select_main_q2_seeds("A", 2))
        q2_extra_3 = list(range(66700, 66760))  # Valid disjoint main_p3 Map A seeds (66500..67099)
        mutations = [
            ("alpha=0.99", lambda d: d.__setitem__("one_sided_fwer_alpha", 0.99)),
            ("schema_v2", lambda d: d.__setitem__("schema_version", 2)),
            ("bad_boot_seed", lambda d: d.__setitem__("bootstrap_seed", "not_an_int")),
            ("empty_ckpts", lambda d: d.__setitem__("checkpoints", {"P2_F1F2": [], "T3_MIX_V1": []})),
            ("t3_in_p2", lambda d: d["checkpoints"]["P2_F1F2"].__setitem__(0, d["checkpoints"]["T3_MIX_V1"][0])),
            ("margin_vs_H", lambda d: d["maps"]["map_a_v1"]["q1"].__setitem__("margin_m_s", 12.0)),
            ("q1_cell_vs_l2_cell", lambda d: d["maps"]["map_a_v1"]["q1"].__setitem__("load_cell", "R4")),
            ("low_H_qualified", lambda d: (
                d["maps"]["map_a_v1"]["q1"]["l2_selection"].update({"H_s": 1.0, "H_ts1_s": 0.0, "margin_m_s": 10.0}),
                d["maps"]["map_a_v1"]["q1"].__setitem__("margin_m_s", 10.0),
            )),
            ("low_pct_a0t", lambda d: d["maps"]["map_a_v1"]["q1"]["l2_selection"].__setitem__("headroom_pct_a0t", 0.0333)),
            ("identical_folds", lambda d: d["maps"]["map_a_v1"]["q1"]["l2_selection"].__setitem__(
                "folds", [
                    {"train_fold": 0, "train_scenarios": list(range(61200, 61220)), "val_scenarios": list(range(61200, 61220))},
                    {"train_fold": 1, "train_scenarios": list(range(61200, 61220)), "val_scenarios": list(range(61200, 61220))},
                ])),
            ("power_gt_1", lambda d: d["maps"]["map_a_v1"]["q1"]["sample_sizing"].__setitem__("disclosed_power_at_delta0", 1.20)),
            ("target_power_001", lambda d: d["maps"]["map_a_v1"]["q1"]["sample_sizing"].update(
                {"target_power": 0.01, "disclosed_power_at_delta0": 0.01})),
            ("cheaper_disq_no_unres", lambda d: d["maps"]["map_a_v1"]["q1"]["l2_selection"].__setitem__(
                "disqualified_cheaper_than_b_star", ["A4-G2"])),
            ("sizing_unmet_n150", lambda d: d["maps"]["map_a_v1"]["q1"]["sample_sizing"].update(
                {"target_met": False, "disclosed_power_at_delta0": 0.0})),
            ("salts_65_len", lambda d: d["diagnostic_salts"]["e2_hash_salts"].append(
                d["diagnostic_salts"]["e2_hash_salts"][0])),
            ("storage_fake_math", lambda d: d["storage_forecast"].update(
                {"current_free_bytes": 1 * (1024 ** 3), "projected_min_free_bytes": 165 * (1024 ** 3)})),
            ("storage_omits_working_delta", lambda d: d["storage_forecast"].update({
                "current_free_bytes": 118 * (1024 ** 3),
                "projected_peak_consumption_bytes": d["storage_forecast"]["projected_compressed_bytes"],
                "projected_min_free_bytes": 118 * (1024 ** 3) - d["storage_forecast"]["projected_compressed_bytes"],
            })),
            ("storage_omits_baseline_runs", lambda d: d["storage_forecast"].update({
                "total_remaining_runs": 3480,
                "projected_peak_consumption_bytes": 3480 * d["storage_forecast"]["pilot_p95_compressed_run_bytes"]
                + d["storage_forecast"]["projected_working_delta_bytes"],
                "projected_min_free_bytes": 121 * (1024 ** 3) - (
                    3480 * d["storage_forecast"]["pilot_p95_compressed_run_bytes"]
                    + d["storage_forecast"]["projected_working_delta_bytes"]),
                "current_free_bytes": 121 * (1024 ** 3),
            })),
            # Astra B12 Round-5 exact rounding counterexample: 99.997174 GiB rounds to 100.00 GiB -> MUST fail exact bytes!
            ("storage_99_997_exact_bytes", lambda d: d["storage_forecast"].update({
                "current_free_bytes": 132 * (1024 ** 3),
                "pilot_p95_raw_run_bytes": 13_107_713,
                "pilot_p95_compressed_run_bytes": 1_887_950,
                "total_remaining_runs": 10_000,
                "max_single_group_runs": 1_380,
                "projected_peak_consumption_bytes": 10_000 * 1_887_950 + 1_380 * (13_107_713 - 1_887_950),
                "projected_min_free_bytes": 132 * (1024 ** 3) - (10_000 * 1_887_950 + 1_380 * (13_107_713 - 1_887_950)),
                "projected_min_free_gb": 100.00,
                "passes_100gb_gate": True,
            })),
            ("storage_contradictory_components", lambda d: d["storage_forecast"].update(
                {"projected_compressed_bytes": -1, "projected_working_delta_bytes": "invalid"})),
            ("storage_1_rem_run", lambda d: d["storage_forecast"].__setitem__("total_remaining_runs", 1)),
            ("q2_missing_l2_when_q1_low_headroom", lambda d: (
                d["maps"]["map_a_v1"]["q1"].__setitem__("status", ms.REGIME_LOW_HEADROOM),
                d["maps"]["map_b_v1"]["q1"].__setitem__("status", ms.REGIME_LOW_HEADROOM),
                d["maps"]["map_a_v1"]["q2"]["cells"]["I1"].pop("l2_selection"),
            )),
            ("q2_4_cells", lambda d: d["maps"]["map_a_v1"]["q2"]["cells"].update({
                "I2": {"eligible_replanners": ["A3"], "b_star": "A3", "seeds": q2_extra_2,
                       "l2_selection": d["maps"]["map_a_v1"]["q2"]["cells"]["I1"]["l2_selection"]},
                "S1": {"eligible_replanners": ["A3"], "b_star": "A3", "seeds": q2_extra_3,
                       "l2_selection": d["maps"]["map_a_v1"]["q2"]["cells"]["I1"]["l2_selection"]},
            })),
            ("q2_1_seed", lambda d: d["maps"]["map_a_v1"]["q2"]["cells"]["I1"].__setitem__(
                "seeds", [d["maps"]["map_a_v1"]["q2"]["cells"]["I1"]["seeds"][0]])),
            ("q2_overlap", lambda d: d["maps"]["map_a_v1"]["q2"]["cells"]["I3"].__setitem__(
                "seeds", list(d["maps"]["map_a_v1"]["q2"]["cells"]["I1"]["seeds"]))),
            ("wrong_q1_quotas", lambda d: d["maps"]["map_a_v1"]["q1"].__setitem__("seeds", list(range(64000, 64150)))),
        ]
        for name, mutate in mutations:
            cand = json.loads(ms.json_dumps_strict(freeze))
            mutate(cand)
            cand = _resign_freeze(cand)
            fpath.write_text(ms.json_dumps_strict(cand), encoding="utf-8")
            with pytest.raises(ms.MultimapStatsError, match=".") as exc_info:
                ms.verify_protocol_freeze(fpath)
            assert exc_info.value is not None, "Mutation {} unexpectedly passed!".format(name)

        # 3. Independent raw-ledger L2 recomputation catches altered load_cell, missing/altered fold & scalar fields (B2.2),
        #    provenance-only disguise (B2.1), reused dirs, AND is MANDATORY even for EXTERNAL output_root (B2.3)!
        fpath.write_text(ms.json_dumps_strict(freeze), encoding="utf-8")
        with pytest.raises(ms.MultimapStatsError, match="independently recomputed L2 load_cell"):
            ms.verify_protocol_freeze(
                fpath,
                recompute_l2_fn=lambda mkey, q1_cfg: {**q1_cfg["l2_selection"], "load_cell": "R2"},
            )
        # B2.2: Missing fold key (e.g. selected_b_k) or altered needs_l2_retry/full_a0t_s MUST fail recompute comparison!
        with pytest.raises(ms.MultimapStatsError, match="independently recomputed L2 fold 0 selected_b_k"):
            ms.verify_protocol_freeze(
                fpath,
                recompute_l2_fn=lambda mkey, q1_cfg: {
                    **q1_cfg["l2_selection"],
                    "folds": [
                        {**q1_cfg["l2_selection"]["folds"][0], "selected_b_k": "A3"},
                        {**q1_cfg["l2_selection"]["folds"][1], "selected_b_k": "A3"},
                    ],
                },
            )
        with pytest.raises(ms.MultimapStatsError, match="independently recomputed L2 needs_l2_retry"):
            ms.verify_protocol_freeze(
                fpath,
                recompute_l2_fn=lambda mkey, q1_cfg: {**q1_cfg["l2_selection"], "needs_l2_retry": False},
            )
        # Round-6 strict type equality: False != 0 and 0 != False!
        with pytest.raises(ms.MultimapStatsError, match="independently recomputed L2 fold 0 train_fold"):
            ms.verify_protocol_freeze(
                fpath,
                recompute_l2_fn=lambda mkey, q1_cfg: {
                    **q1_cfg["l2_selection"],
                    "folds": [
                        {**q1_cfg["l2_selection"]["folds"][0], "train_fold": False},
                        q1_cfg["l2_selection"]["folds"][1],
                    ],
                },
            )
        # B2.3: production require_verified_freeze_for_learned enforces raw-ledger recompute BOTH inside REPO AND externally!
        with pytest.raises(ms.MultimapStatsError, match="l2_campaign_dir required for independent raw-ledger recomputation"):
            me.require_verified_freeze_for_learned(fpath, output_root=REPO / "runs_multimap")
        with pytest.raises(ms.MultimapStatsError, match="l2_campaign_dir required for independent raw-ledger recomputation"):
            me.require_verified_freeze_for_learned(fpath, output_root=tmp_path)

        # Astra B2.1 Round-5: Editing ONLY provenance.json to disguise an 800-vehicle I2 run as 1600-vehicle I4 MUST fail!
        real_run_src = (
            REPO / "runs_multimap" / "mm3_qualify_map_b_v1" / "D4_I2" / "tp_on" / "base"
            / "map-b-v1_mm3-qualify_D4_A3_tp-on300_primary_s80200_r0_0730f8b2299ab214"
        )
        fake_root = tmp_path / "l2_tamper_root"
        gdir = fake_root / "l2_fake" / "base"
        gdir.mkdir(parents=True)
        run_copy = gdir / real_run_src.name
        import shutil
        shutil.copytree(real_run_src, run_copy)
        # Case A: Forged load_cell R4 pointing at a real D4/I2 run -> provenance load_cell mismatch!
        (gdir / "group_manifest.json").write_text(json.dumps({
            "rows": [{"arm_label": "A3", "scenario_seed": 80200, "sumo_replicate": 0, "run_dir": real_run_src.name}]
        }), encoding="utf-8")
        with pytest.raises(ms.MultimapStatsError, match="provenance load_cell"):
            ms.recompute_l2_from_saved_ledgers(
                "map_b_v1", {"pattern": 2, "l2_selection": {"load_cell": "R4", "l2_campaign_dir": "l2_fake"}},
                output_root=fake_root)
        # Case B: Reused duplicate run directory -> immediately rejected!
        (gdir / "group_manifest.json").write_text(json.dumps({
            "rows": [
                {"arm_label": "A3", "scenario_seed": 80200, "sumo_replicate": 0, "run_dir": real_run_src.name},
                {"arm_label": "A4*-F1F2", "scenario_seed": 80200, "sumo_replicate": 0, "run_dir": real_run_src.name},
            ]
        }), encoding="utf-8")
        with pytest.raises(ms.MultimapStatsError, match="duplicate/reused run directory"):
            ms.recompute_l2_from_saved_ledgers(
                "map_b_v1", {"pattern": 3, "l2_selection": {"load_cell": "I2", "l2_campaign_dir": "l2_fake"}},
                output_root=fake_root)
        # Case C: Editing ONLY provenance.json + result.json spec to disguise 800-veh I2 as 1600-veh I4 -> caught by demand_manifest!
        prov_copy = json.loads((run_copy / "provenance.json").read_text(encoding="utf-8"))
        res_copy = json.loads((run_copy / "result.json").read_text(encoding="utf-8"))
        prov_copy["extra"]["spec"].update({
            "load_cell": "I4", "purpose": "l2_p3", "scenario_seed": 82200,
            "controlled": 1600, "background": 150, "spawn_interval": 0.140625, "horizon": 4000,
        })
        res_copy["spec"] = dict(prov_copy["extra"]["spec"])
        (run_copy / "provenance.json").write_text(json.dumps(prov_copy), encoding="utf-8")
        (run_copy / "result.json").write_text(json.dumps(res_copy), encoding="utf-8")
        (gdir / "group_manifest.json").write_text(json.dumps({
            "rows": [{"arm_label": "A3", "scenario_seed": 82200, "sumo_replicate": 0, "run_dir": real_run_src.name}]
        }), encoding="utf-8")
        with pytest.raises(ms.MultimapStatsError, match="demand_manifest"):
            ms.recompute_l2_from_saved_ledgers(
                "map_b_v1", {"pattern": 3, "l2_selection": {"load_cell": "I4", "l2_campaign_dir": "l2_fake"}},
                output_root=fake_root)
        # Case D: Reassigned arm_label in group_manifest.json disagreeing with provenance.json -> rejected!
        (gdir / "group_manifest.json").write_text(json.dumps({
            "rows": [{"arm_label": "A4*-F1F2", "scenario_seed": 82200, "sumo_replicate": 0, "run_dir": real_run_src.name}]
        }), encoding="utf-8")
        with pytest.raises(ms.MultimapStatsError, match="manifest arm_label"):
            ms.recompute_l2_from_saved_ledgers(
                "map_b_v1", {"pattern": 3, "l2_selection": {"load_cell": "I4", "l2_campaign_dir": "l2_fake"}},
                output_root=fake_root)


# --------------------------------------------------------------------------
# 3. Q1 Confirmatory Taxonomy, Q2 Matched-Cell Overlay, Map B Bridges & Phase 2 (B7, B9, B10, B13)
# --------------------------------------------------------------------------
class TestQ1Q2AndPhase2Decisions:
    def _eval_map(
        self, label, delta_vs_bstar, delta_vs_a0t=-80.0, safety_ok=True,
        stalled_cand=1000.0, stalled_ref=1000.0, draws=600, seed=101,
        l2_selection=None, a4_offset=12.0,
    ):
        rng = np.random.default_rng(seed)
        quotas = dict(ms.Q1_P2_QUOTAS_BY_N[150])
        weights = {STRATUM_M: 0.714, STRATUM_L_2F: 0.190, STRATUM_L_1F: 0.096}
        ref_b = _make_synthetic_rows(
            rng, scenarios_by_stratum=quotas, train_seeds=[0], base_cost=400.0, delta_cost=0.0,
            sigma_seed=0.0, sigma_scen=2.0, stalled=stalled_ref,
            replicates_by_stratum=ms.P2_REPLICATES_BY_STRATUM)
        ref_a4 = [{**r, "mean_cost": r["mean_cost"] + a4_offset} for r in ref_b]
        ref_a0t = [{**r, "mean_cost": r["mean_cost"] - delta_vs_a0t + delta_vs_bstar} for r in ref_b]
        cand = []
        seed_offs = rng.normal(0.0, 0.8, size=len(ms.P2_TRAIN_SEEDS))
        for r in ref_b:
            for idx_ts, ts in enumerate(ms.P2_TRAIN_SEEDS):
                cand.append({
                    **r,
                    "train_seed": ts,
                    "mean_cost": r["mean_cost"] + delta_vs_bstar + float(seed_offs[idx_ts]) + float(rng.normal(0.0, 1.0)),
                    "stalled_veh_s": stalled_cand,
                })
        return ms.evaluate_q1_single_map(
            label, cand, {"A0t": ref_a0t, "A3": ref_b, "A4*-F1F2": ref_a4},
            eligible_replanners=["A3", "A4*-F1F2"], b_star="A3", margin_m=15.0,
            weights=weights, controlled=450, candidate_safety_ok=safety_ok,
            l2_selection=l2_selection, draws=draws, seed=seed,
        )

    def test_q1_superior_noninferior_deficit_and_b7_auto_unresolved(self):
        ev_a = self._eval_map("map_a", delta_vs_bstar=-10.0, seed=1)
        ev_b = self._eval_map("map_b", delta_vs_bstar=-8.0, seed=2)
        fam = ms.evaluate_q1_two_map_family(ev_a, ev_b)
        assert fam["hierarchical_superiority_unlocked"] is True
        assert fam["maps"]["map_a"]["cost_outcome"] == ms.COST_SUPERIOR
        assert fam["maps"]["map_b"]["cost_outcome"] == ms.COST_SUPERIOR
        assert fam["maps"]["map_a"]["transfers"] is True and fam["maps"]["map_b"]["transfers"] is True

        dec = ms.decide_phase2_action(fam)
        assert dec["pair_reading"] == "ZERO_SHOT_SUPPORTED_BOTH_MAPS_WRITE_UP"

        # B7: l2_selection["forces_q1_unresolved"] propagates automatically into Q1!
        ev_unres = self._eval_map("map_b", delta_vs_bstar=-10.0, seed=2, l2_selection={"forces_q1_unresolved": True})
        fam_u = ms.evaluate_q1_two_map_family(ev_a, ev_unres)
        assert fam_u["maps"]["map_b"]["cost_outcome"] == ms.COST_UNRESOLVED
        assert fam_u["maps"]["map_b"]["transfers"] is False

        ev_b_def = self._eval_map("map_b", delta_vs_bstar=35.0, seed=3)
        fam2 = ms.evaluate_q1_two_map_family(ev_a, ev_b_def)
        assert fam2["hierarchical_superiority_unlocked"] is False
        assert fam2["maps"]["map_a"]["cost_outcome"] == ms.COST_NONINFERIOR
        assert fam2["maps"]["map_b"]["cost_outcome"] == ms.COST_MATERIAL_DEFICIT
        assert fam2["maps"]["map_b"]["transfers"] is False

        dec_2a = ms.decide_phase2_action(fam2, e3_by_map={"map_b": {"verdict": "CODE_DEPENDENT"}})
        assert dec_2a["per_map_actions"]["map_b"]["recommendation"] == "PHASE_2A_REMOVE_EDGE_EMBEDDINGS"
        dec_2b = ms.decide_phase2_action(fam2, shift_by_map={"map_b": {"severe_length_baseline_shift": True}})
        assert dec_2b["per_map_actions"]["map_b"]["recommendation"] == "PHASE_2B_SPEED_INVARIANT_FEATURES"
        dec_2c = ms.decide_phase2_action(fam2, e3_by_map={"map_b": {"verdict": "UNKNOWN"}})
        assert dec_2c["per_map_actions"]["map_b"]["recommendation"] == "PHASE_2C_NATIVE_TRAINING_PROBE_FIRST"

    def test_b13_phase2d_requires_behind_bstar_and_static_failure_precedence(self):
        # 1. If L* beats A4*-F1F2 AND is behind b* (+25 s), Phase 2d triggers.
        ev_a = self._eval_map("map_a", delta_vs_bstar=-10.0, seed=1)
        ev_b_cadence = self._eval_map("map_b", delta_vs_bstar=25.0, a4_offset=50.0, seed=6)
        fam_cad = ms.evaluate_q1_two_map_family(ev_a, ev_b_cadence)
        dec_cad = ms.decide_phase2_action(fam_cad)
        assert dec_cad["per_map_actions"]["map_b"]["recommendation"] == "PHASE_2D_DECISION_CADENCE_STUDY"

        # 2. If L* beats b* (estimate < 0), _triage_deficit_map MUST NOT fire Phase 2d!
        triage_not_behind = ms._triage_deficit_map(ev_a)
        assert triage_not_behind["recommendation"] != "PHASE_2D_DECISION_CADENCE_STUDY"

        # 3. Astra B13 Round-2 counterexample: L* is +5.5 s vs b* (0 < lo_b < margin 15 -> replanner NI PASSES),
        #    beats A4*-F1F2, but FAILS static A0t superiority (delta_vs_a0t = +10 s -> p_a0t = 1.0)!
        #    MUST return COST_FAILED_STATIC_SUPERIORITY -> OPEN / INCONCLUSIVE_FAILED_STATIC_SUPERIORITY (NOT Phase 2d)!
        ev_b_static_fail = self._eval_map(
            "map_b", delta_vs_bstar=5.5, delta_vs_a0t=10.0, a4_offset=20.0, seed=9)
        fam_sf = ms.evaluate_q1_two_map_family(ev_a, ev_b_static_fail)
        assert fam_sf["maps"]["map_b"]["cost_outcome"] == ms.COST_FAILED_STATIC_SUPERIORITY
        dec_sf = ms.decide_phase2_action(fam_sf)
        assert dec_sf["per_map_status"]["map_b"] == "OPEN"
        assert dec_sf["per_map_actions"]["map_b"]["recommendation"] == "INCONCLUSIVE_FAILED_STATIC_SUPERIORITY"

    def test_q1_safety_failure_halts_map_in_phase2_step1(self):
        ev_a = self._eval_map("map_a", delta_vs_bstar=-10.0, safety_ok=False, seed=4)
        ev_b = self._eval_map("map_b", delta_vs_bstar=-10.0, safety_ok=True, seed=5)
        fam = ms.evaluate_q1_two_map_family(ev_a, ev_b)
        assert fam["maps"]["map_a"]["safety_outcome"] == ms.SAFETY_FAILED
        assert fam["maps"]["map_a"]["transfers"] is False
        assert fam["maps"]["map_b"]["transfers"] is True
        dec = ms.decide_phase2_action(fam)
        assert dec["per_map_status"]["map_a"] == "HALT_SAFETY_OR_INVALID"
        assert dec["per_map_actions"]["map_a"]["recommendation"] == "HALT_ROOT_CAUSE_INVESTIGATION"
        assert dec["per_map_status"]["map_b"] == "TRANSFERS"

    def test_b10_production_matrix_enforcement_q2_validation_and_overlay(self):
        rng = np.random.default_rng(29)
        # B10 Round-2/3: tiny 3-scenario / 2-seed Q1 AND 150-scenario 1-rep Q1 (missing 1/3/3 reps) MUST be rejected!
        tiny_q1_ref = _make_synthetic_rows(
            rng, scenarios_by_stratum={STRATUM_M: 1, STRATUM_L_2F: 1, STRATUM_L_1F: 1},
            train_seeds=[0], base_cost=400.0, delta_cost=0.0, sigma_seed=0.0)
        tiny_q1_cand = [{**r, "train_seed": ts} for r in tiny_q1_ref for ts in (101, 102)]
        with pytest.raises(ms.MultimapStatsError, match="replicates"):
            ms.evaluate_q1_single_map(
                "map_a", tiny_q1_cand, {"A0t": tiny_q1_ref, "A3": tiny_q1_ref},
                eligible_replanners=["A3"], b_star="A3", margin_m=15.0,
                weights={STRATUM_M: 0.7, STRATUM_L_2F: 0.2, STRATUM_L_1F: 0.1},
                controlled=450, candidate_safety_ok=True, draws=100)

        one_rep_150_ref = _make_synthetic_rows(
            rng, scenarios_by_stratum=ms.Q1_P2_QUOTAS_BY_N[150],
            train_seeds=[0], base_cost=400.0, delta_cost=0.0, sigma_seed=0.0)
        one_rep_150_cand = [{**r, "train_seed": ts} for r in one_rep_150_ref for ts in ms.P2_TRAIN_SEEDS]
        with pytest.raises(ms.MultimapStatsError, match="replicates"):
            ms.evaluate_q1_single_map(
                "map_a", one_rep_150_cand, {"A0t": one_rep_150_ref, "A3": one_rep_150_ref},
                eligible_replanners=["A3"], b_star="A3", margin_m=15.0,
                weights={STRATUM_M: 0.7, STRATUM_L_2F: 0.2, STRATUM_L_1F: 0.1},
                controlled=450, candidate_safety_ok=True, draws=100)

        # B10 Round-2/3: 2-scenario Q2 AND float sumo_replicate=0.9 MUST be rejected!
        tiny_q2_ref = _make_synthetic_rows(
            rng, scenarios_by_stratum={None: 2}, train_seeds=[0], base_cost=300.0, delta_cost=0.0,
            sigma_seed=0.0, pattern=3)
        tiny_q2_cand = [{**r, "train_seed": ts} for r in tiny_q2_ref for ts in (201, 202)]
        with pytest.raises(ms.MultimapStatsError, match="2 scenarios, required one of"):
            ms.evaluate_q2_descriptive_cell(
                "map_a", "I3", tiny_q2_cand, {"A3": tiny_q2_ref}, b_star="A3", controlled=1200,
                candidate_safety_ok=True, draws=100)

        ref = _make_synthetic_rows(rng, scenarios_by_stratum={None: 60}, train_seeds=[0],
                                   base_cost=300.0, delta_cost=0.0, sigma_seed=0.0, pattern=3)
        bad_float_rep_ref = [{**r, "sumo_replicate": 0.9} for r in ref]
        cand = [{**r, "train_seed": ts, "mean_cost": r["mean_cost"] + 25.0} for r in ref for ts in ms.T3_TRAIN_SEEDS]
        with pytest.raises(ms.MultimapStatsError, match="non-integer sumo_replicate"):
            ms.evaluate_q2_descriptive_cell(
                "map_a", "I3", cand, {"A3": bad_float_rep_ref}, b_star="A3", controlled=1200,
                candidate_safety_ok=True, draws=100)
        nyc_mock = {
            "nyc_cell": "H1",
            "checkpoint_family": "T3_MIX_V1",
            "estimate": 10.0,
            "recipe_draws": np.full(500, 10.0),
            "seed_means": {"101": 9.5, "102": 10.0, "103": 10.5},
        }
        q2_i3 = ms.evaluate_q2_descriptive_cell(
            "map_a", "I3", cand, {"A3": ref}, b_star="A3", controlled=1200,
            candidate_safety_ok=True, nyc_matched_cell_draws=nyc_mock, draws=500, seed=11)
        assert q2_i3["nyc_matched_cell"] == "H1"
        assert q2_i3["difference_of_gaps_vs_nyc"]["difference_of_gaps_s"] == pytest.approx(15.0, abs=0.5)

        with pytest.raises(ms.MultimapStatsError, match="does not match expected"):
            ms.evaluate_q2_descriptive_cell(
                "map_a", "I3", cand, {"A3": ref}, b_star="A3", controlled=1200,
                candidate_safety_ok=True, nyc_matched_cell_draws={**nyc_mock, "nyc_cell": "H2"}, draws=200, seed=11)
        with pytest.raises(ms.MultimapStatsError, match="T3_MIX_V1"):
            ms.evaluate_q2_descriptive_cell(
                "map_a", "I3", cand, {"A3": ref}, b_star="A3", controlled=1200,
                candidate_safety_ok=True, nyc_matched_cell_draws={**nyc_mock, "checkpoint_family": "P2_F1F2"},
                draws=200, seed=11)

        q2_i2 = ms.evaluate_q2_descriptive_cell(
            "map_a", "I2", cand, {"A3": ref}, b_star="A3", controlled=800,
            candidate_safety_ok=True, nyc_matched_cell_draws=nyc_mock, draws=200, seed=11)
        assert q2_i2["nyc_matched_cell"] is None
        assert q2_i2["difference_of_gaps_vs_nyc"] is None

        ev_a = self._eval_map("map_a", delta_vs_bstar=-10.0, seed=1)
        ev_b = self._eval_map("map_b", delta_vs_bstar=-10.0, seed=2)
        fam = ms.evaluate_q1_two_map_family(ev_a, ev_b)
        dec = ms.decide_phase2_action(fam, q2_overlay={
            "map_a": {
                "I2": {"difference_of_gaps_vs_nyc": {"nyc_matched_cell": "H1", "difference_of_gaps_s": 50.0, "joint_ci_95": [40.0, 60.0]}},
                "I3": q2_i3,
            }
        })
        assert [n["load_cell"] for n in dec["q2_descriptive_overlay"]] == ["I3"]

    def test_b9_map_b_bridge_edge_ids_and_real_directional_crossing_metrics(self):
        import sumolib
        net_path = ms.PUBLISHED_DIR / "map_b_river_bridges.net.xml"
        net = sumolib.net.readNet(str(net_path))
        net_bridge_edges = sorted(
            e.getID() for e in net.getEdges()
            if not e.isSpecial() and (e.getID().startswith("XB_") or e.getID().startswith("XN_") or e.getID().startswith("BY_BY_"))
        )
        assert set(ms.MAP_B_BRIDGE_ORIGIN_DEST_EDGES) == set(net_bridge_edges)
        assert len(net_bridge_edges) == 10

        real_run = (
            REPO / "runs_multimap" / "mm3_qualify_map_b_v1" / "D4_I2" / "tp_on" / "base"
            / "map-b-v1_mm3-qualify_D4_A3_tp-on300_primary_s80200_r0_0730f8b2299ab214"
        )
        assert real_run.is_dir(), "Expected cached Map B D4_I2 run directory"
        sens = ms.compute_map_b_trip_bridge_sensitivity({"A3": [real_run]})
        arm_s = sens["arms"]["A3"]
        run_s = arm_s["per_run"][0]
        assert run_s["routes_reconstructed_count"] == 950
        assert run_s["excluded_controlled"] > 0
        # Real reconstructed routes capture all cross-riverbank trips (far more than OD-only exposure)!
        cross_od = run_s["riverbank_cross_od_controlled"]["east_to_west"] + run_s["riverbank_cross_od_controlled"]["west_to_east"]
        assert cross_od >= 300
        dir_m = arm_s["directional_crossing_flow_queue_spillback_recovery"]
        # Central-span BY edges exclude approach-only touches (112 eastbound, 91 westbound on seed 80200)!
        assert dir_m["BY_eastbound"]["flow_vehicles_total"] == 112
        assert dir_m["BY_westbound"]["flow_vehicles_total"] == 91
        for ck in ms.MAP_B_DIRECTIONAL_CROSSINGS:
            assert dir_m[ck]["metric_scope"] == "trip_level_proxy_for_central_span_traversers"
            assert set(dir_m[ck].keys()) >= {
                "flow_vehicles_total", "arrived_clean_total", "arrived_after_teleport_total",
                "unfinished_total", "trip_level_mean_stalled_s", "trip_level_p90_stalled_s",
                "trip_level_spillback_proxy_share", "trip_level_exit_p95_s",
            }

        # Astra B9 Round-3 fixture (seed 80205, A4-G2-sd, XN eastbound): ARRIVED_AFTER_TELEPORT is verified arrival, NOT unfinished!
        run_80205 = (
            REPO / "runs_multimap" / "mm3_qualify_map_b_v1" / "D4_I2" / "tp_on" / "base-sd"
            / "map-b-v1_mm3-qualify_D4_A4-G2_sd_tp-on300_primary_s80205_r0_68bf14c3dcc06945"
        )
        assert run_80205.is_dir()
        sens_80205 = ms.compute_map_b_trip_bridge_sensitivity({"A4-G2-sd": [run_80205]})
        xn_eb = sens_80205["arms"]["A4-G2-sd"]["directional_crossing_flow_queue_spillback_recovery"]["XN_eastbound"]
        assert xn_eb["arrived_after_teleport_total"] == 3
        assert xn_eb["unfinished_total"] == 0


# --------------------------------------------------------------------------
# 4. Campaign Orchestrator Guards, Cross-Group Demand & Resume Digest (B1, B3, B11, B12, B14)
# --------------------------------------------------------------------------
class TestMultimapEvalOrchestrator:
    def test_b12_disk_headroom_guard_blocks_low_disk_zero_run_size_and_repo_overrides(self, tmp_path):
        with pytest.raises(me.MultimapEvalError, match="Disk headroom guard blocked"):
            me.check_disk_headroom(tmp_path, pending_runs=10, min_free_bytes=10 ** 18)
        with pytest.raises(me.MultimapEvalError, match="Refusing to lower disk headroom floor"):
            me.check_disk_headroom(REPO / "runs_multimap", pending_runs=1, min_free_bytes=0)
        # Astra B12 Round-2: p95_raw_run_bytes=0 or implausibly small inside REPO MUST raise!
        with pytest.raises(me.MultimapEvalError, match="positive integer"):
            me.check_disk_headroom(REPO / "runs_multimap", pending_runs=1_000_000, p95_raw_run_bytes=0)
        with pytest.raises(me.MultimapEvalError, match="implausibly small"):
            me.check_disk_headroom(REPO / "runs_multimap", pending_runs=100, p95_raw_run_bytes=1024)

        # Worst-case remaining runs includes P3 L2 retry (+660 => 39,132).
        counts = me.compute_planned_remaining_run_counts()
        assert counts["total_remaining_runs"] == 39132

        # archive_events=False and run_strict_duarouter=False MUST be refused inside REPO!
        spec_a3 = mr.MultimapRunSpec(
            arm="A3", scenario_seed=62401, net=me.MAP_SPECS["A"]["net"], pattern=2,
            controlled=300, background=150, spawn_interval=0.75, horizon=4000,
            purpose="diag", map_key="map_a_v1", stage="mm4_test", load_cell="R1")
        with pytest.raises(me.MultimapEvalError, match="archive_events=False is forbidden"):
            me.execute_campaign_group([spec_a3], REPO / "runs_multimap" / "tmp_no_arch",
                                      output_root=REPO / "runs_multimap", archive_events=False)
        with pytest.raises(me.MultimapEvalError, match="run_strict_duarouter=False is forbidden"):
            me.execute_campaign_group([spec_a3], REPO / "runs_multimap" / "tmp_no_dua",
                                      output_root=REPO / "runs_multimap", run_strict_duarouter=False)

    def test_b3_b14_learned_authorization_binds_net_demand_replicate_family_and_fixed_nyc(self, tmp_path):
        freeze = _make_valid_freeze_payload()
        q1_seed = freeze["maps"]["map_a_v1"]["q1"]["seeds"][0]

        with pytest.raises(ms.MultimapStatsError, match="Missing or invalid protocol_frozen.json"):
            me.run_main_q1("A", freeze_path=tmp_path / "nonexistent.json", output_root=tmp_path)

        # Valid frozen Map A Q1 spec passes!
        valid_q1 = mr.MultimapRunSpec(
            arm="L*", scenario_seed=q1_seed, net=me.MAP_SPECS["A"]["net"], pattern=2,
            controlled=300, background=150, spawn_interval=0.75, horizon=4000,
            sumo_replicate=0, checkpoint=ms.P2_CHECKPOINTS[0], purpose="main_p2",
            map_key="map_a_v1", stage="mm6_q1", load_cell="R1")
        me.authorize_learned_specs_against_freeze([valid_q1], freeze)

        # Astra B3 Round-2 forged spec: Map A seed+ckpt, Map B net, Pattern 3 S1 demand, R1, rep=99 -> MUST fail!
        forged_net = mr.MultimapRunSpec(
            arm="L*", scenario_seed=q1_seed, net=me.MAP_SPECS["B"]["net"], pattern=2,
            controlled=300, background=150, spawn_interval=0.75, horizon=4000,
            sumo_replicate=0, checkpoint=ms.P2_CHECKPOINTS[0], purpose="main_p2",
            map_key="map_a_v1", stage="mm6_q1", load_cell="R1")
        with pytest.raises(me.MultimapEvalError, match="frozen net_sha256"):
            me.authorize_learned_specs_against_freeze([forged_net], freeze)

        forged_demand = mr.MultimapRunSpec(
            arm="L*", scenario_seed=q1_seed, net=me.MAP_SPECS["A"]["net"], pattern=2,
            controlled=1600, background=300, spawn_interval=0.28125, horizon=4000,
            sumo_replicate=0, checkpoint=ms.P2_CHECKPOINTS[0], purpose="main_p2",
            map_key="map_a_v1", stage="mm6_q1", load_cell="R1")
        with pytest.raises(me.MultimapEvalError, match="frozen cell R1"):
            me.authorize_learned_specs_against_freeze([forged_demand], freeze)

        forged_rep = mr.MultimapRunSpec(
            arm="L*", scenario_seed=q1_seed, net=me.MAP_SPECS["A"]["net"], pattern=2,
            controlled=300, background=150, spawn_interval=0.75, horizon=4000,
            sumo_replicate=99, checkpoint=ms.P2_CHECKPOINTS[0], purpose="main_p2",
            map_key="map_a_v1", stage="mm6_q1", load_cell="R1")
        with pytest.raises(me.MultimapEvalError, match="invalid sumo_replicate"):
            me.authorize_learned_specs_against_freeze([forged_rep], freeze)

        forged_family = mr.MultimapRunSpec(
            arm="L*", scenario_seed=62400, net=me.MAP_SPECS["A"]["net"], pattern=2,
            controlled=300, background=150, spawn_interval=0.75, horizon=4000,
            sumo_replicate=0, checkpoint=ms.T3_CHECKPOINTS[0], purpose="diag",
            map_key="map_a_v1", stage="mm7_diag", load_cell="R1")
        with pytest.raises(me.MultimapEvalError, match="pattern-matched frozen P2_F1F2"):
            me.authorize_learned_specs_against_freeze([forged_family], freeze)

        # B14: Fixed NYC home-map diagnostic recording (purpose='nyc_gate_ref', map_key=None, Fixed NYC net) IS authorized!
        nyc_diag = mr.MultimapRunSpec(
            arm="L*", scenario_seed=100200, net=me.FIXED_NYC_NET_REL, pattern=2,
            controlled=450, background=150, spawn_interval=0.50, horizon=4000,
            sumo_replicate=0, checkpoint=ms.P2_CHECKPOINTS[0], purpose="nyc_gate_ref",
            map_key=None, stage="mm7_diag", load_cell="R2")
        me.authorize_learned_specs_against_freeze([nyc_diag], freeze)

        # Round-6: Diagnostic learned runs MUST be refused on maps with LOW_HEADROOM Q1 / empty Q2!
        unqual_freeze = json.loads(ms.json_dumps_strict(freeze))
        unqual_freeze["maps"]["map_a_v1"]["q1"]["status"] = ms.REGIME_LOW_HEADROOM
        unqual_freeze["maps"]["map_a_v1"]["q2"]["cells"] = {}
        diag_p2 = mr.MultimapRunSpec(
            arm="L*", scenario_seed=62400, net=me.MAP_SPECS["A"]["net"], pattern=2,
            controlled=300, background=150, spawn_interval=0.75, horizon=4000,
            sumo_replicate=0, checkpoint=ms.P2_CHECKPOINTS[0], purpose="diag",
            map_key="map_a_v1", stage="mm7_diag", load_cell="R1")
        with pytest.raises(me.MultimapEvalError, match="requires QUALIFIED Q1"):
            me.authorize_learned_specs_against_freeze([diag_p2], unqual_freeze)

        # allow_unfrozen_test_fixture=True is strictly forbidden inside REPO!
        with pytest.raises(me.MultimapEvalError, match="forbidden for roots inside the repository"):
            me.execute_campaign_group(
                [valid_q1], REPO / "runs_multimap" / "tmp_forbidden_test",
                output_root=REPO / "runs_multimap", allow_unfrozen_test_fixture=True)

    def test_b11_verify_cross_group_demand_rejects_empty_and_drift(self):
        # Astra B11 Round-2: two empty groups MUST fail!
        with pytest.raises(mp.MultimapValidationError, match="empty campaign group"):
            me.verify_cross_group_demand({"base": {"rows": []}, "a4-f1f2": {"rows": []}})

        g1 = {
            "rows": [
                {"scenario_seed": 60500, "sumo_replicate": 0, "manifest_sha256": "aaa", "background_routes_sha256": "bbb"},
                {"scenario_seed": 60501, "sumo_replicate": 0, "manifest_sha256": "ccc", "background_routes_sha256": "ddd"},
            ]
        }
        rep = me.verify_cross_group_demand({"base": g1, "a4-f1f2": {"rows": list(g1["rows"])}})
        assert rep["ok"] is True and rep["scenario_replicates_checked"] == 2

        g2_bad_hash = {
            "rows": [
                {"scenario_seed": 60500, "sumo_replicate": 0, "manifest_sha256": "XXX", "background_routes_sha256": "bbb"},
                {"scenario_seed": 60501, "sumo_replicate": 0, "manifest_sha256": "ccc", "background_routes_sha256": "ddd"},
            ]
        }
        with pytest.raises(mp.MultimapValidationError, match="demand hash mismatch"):
            me.verify_cross_group_demand({"base": g1, "a4-f1f2": g2_bad_hash})

        with pytest.raises(mp.MultimapValidationError, match="coverage mismatch"):
            me.verify_cross_group_demand({"base": g1, "a4-f1f2": {"rows": [g1["rows"][0]]}})

    def test_isolated_campaign_group_naming(self):
        cfg = ms.P2_RUNGS["R1"]
        for label, want_grp in (
            ("FR-len", "fr-ctrl"), ("FR-time", "fr-ctrl"), ("A0t", "base"), ("A3", "base"),
            ("A3-sd", "base-sd"), ("A4*-F1F2", "a4-f1f2"), ("A4*-F1F2-sd", "a4-f1f2-sd"),
            ("A4*-F1F2F3", "a4-f1f2f3"), ("A4*-F1F2F3-sd", "a4-f1f2f3-sd"),
        ):
            s = me.spec_from_arm_label(
                label, scenario_seed=60500, net=me.MAP_SPECS["A"]["net"], load_cfg=cfg,
                sumo_replicate=0, purpose="l1_p2", map_key="map_a_v1", stage="mm5_l1", load_cell="R1")
            assert me.group_name_for_spec(s) == want_grp

    def test_b1_b12_execute_campaign_group_destination_archive_and_identical_resume_digest(self, tmp_path):
        out_root = tmp_path / "runs_eval_int"
        out_root.mkdir()
        specs = [
            mr.MultimapRunSpec(
                arm=arm, scenario_seed=62401, net=me.MAP_SPECS["A"]["net"],
                pattern=2, controlled=20, background=10, spawn_interval=2.0, horizon=500,
                purpose="diag", map_key="map_a_v1", stage="mm4_eval_test", load_cell="R0")
            for arm in ("A0t", "A3")
        ]
        gdir = out_root / "grp_base"
        rep1 = me.execute_campaign_group(
            specs, gdir, output_root=out_root, workers=2, archive_events=True,
            min_free_bytes=0, allow_unfrozen_test_fixture=True)
        assert rep1["runs_count"] == 2
        assert rep1["newly_executed_count"] == 2
        assert rep1["archived_events"] is True
        assert (gdir / me.GROUP_MANIFEST_NAME).is_file()

        classify = sp.pattern2_classifier(mr.repo_path(me.MAP_SPECS["A"]["net"]))
        expected_info = classify(62401)
        for r in rep1["rows"]:
            assert r["pattern"] == 2
            assert r["stratum"] == expected_info.stratum
            assert r["destination"] == expected_info.destination
            assert r["destination"] != r["stratum"]
            rdir = gdir / r["run_dir"]
            assert (rdir / mp.EVENTS_ARCHIVE).is_file()
            assert not (rdir / "events.jsonl").exists()
            assert r["compressed_dir_bytes"] <= r["raw_dir_bytes"]

        rep2 = me.execute_campaign_group(
            specs, gdir, output_root=out_root, workers=2, archive_events=True,
            min_free_bytes=0, allow_unfrozen_test_fixture=True)
        assert rep2["newly_executed_count"] == 0
        assert rep2["runs_count"] == 2
        assert rep2["group_digest_sha256"] == rep1["group_digest_sha256"]
        assert [r["raw_dir_bytes"] for r in rep2["rows"]] == [r["raw_dir_bytes"] for r in rep1["rows"]]


# --------------------------------------------------------------------------
# 5. Diagnostics E1, E2, E3 & Shadow Matched-F1F2 Recorder (B3, B14, B15, B16)
# --------------------------------------------------------------------------
class TestMultimapDiagnostics:
    def test_e1_weight_ratios_on_real_checkpoints(self):
        rep = md.compute_e1_weight_ratios({
            "P2_F1F2": [ms.P2_CHECKPOINTS[0]],
            "T3_MIX_V1": [ms.T3_CHECKPOINTS[0]],
        })
        p2_r = rep["families"]["P2_F1F2"]["checkpoints"][0]["rms_ratio"]
        t3_r = rep["families"]["T3_MIX_V1"]["checkpoints"][0]["rms_ratio"]
        assert 0.85 <= p2_r <= 1.05
        assert 0.85 <= t3_r <= 1.05

    def test_balanced_nyc_resampling_collision_accounting(self):
        nyc_embs = {"e{}".format(i): [float(i)] * 8 for i in range(132)}
        targets = ["t{}".format(i) for i in range(168)]
        tbl, meta = md.build_balanced_nyc_resampling_table(targets, nyc_embs, seed=123)
        assert len(tbl) == 168
        assert meta["unique_vectors_used"] == 132
        assert meta["vector_collision_count"] == 36
        assert meta["max_vector_multiplicity"] == 2

    def test_b15_e3_immutable_design_and_both_verdict_paths_significance(self):
        cells = md.select_e3_trigger_cells({
            ("map_a", "Q1"): ms.COST_NONINFERIOR,
            ("map_b", "Q1"): ms.COST_MATERIAL_DEFICIT,
            ("map_a", "Q2"): ms.COST_SLOWER_SIZE_UNCLEAR,
            ("map_b", "Q2"): ms.COST_MATERIAL_DEFICIT,
        })
        assert cells == [("map_b", "Q1"), ("map_a", "Q2")]

        base30 = [400.0] * 30
        all6_null = {v: [400.0] * 30 for v in md.E3_REQUIRED_VARIANTS}
        reps3 = [[400.0] * 30, [401.0] * 30, [399.5] * 30]

        # Immutable design minimums (<30 scenarios, missing variants, <3 noise reps) MUST raise!
        with pytest.raises(md.MultimapDiagError, match=">= 30"):
            md.evaluate_e3_code_dependence(
                deficit_s=30.0, m_diag_s=15.0, unperturbed_costs=base30[:10],
                variant_costs_by_name={v: [399.0] * 10 for v in md.E3_REQUIRED_VARIANTS},
                noise_floor_rep_costs=[[400.0] * 10] * 3)
        with pytest.raises(md.MultimapDiagError, match="missing required"):
            md.evaluate_e3_code_dependence(
                deficit_s=30.0, m_diag_s=15.0, unperturbed_costs=base30,
                variant_costs_by_name={"zero": base30}, noise_floor_rep_costs=reps3)
        with pytest.raises(md.MultimapDiagError, match="noise-floor"):
            md.evaluate_e3_code_dependence(
                deficit_s=30.0, m_diag_s=15.0, unperturbed_costs=base30,
                variant_costs_by_name=all6_null, noise_floor_rep_costs=reps3[:2])

        # Astra B15 Round-1 outlier counterexample on half-deficit path -> UNKNOWN!
        two_outliers = [400.0] * 28 + [140.0, 140.0]
        v_outlier = md.evaluate_e3_code_dependence(
            deficit_s=30.0, m_diag_s=15.0, unperturbed_costs=base30,
            variant_costs_by_name={**all6_null, "zero": two_outliers},
            noise_floor_rep_costs=reps3,
        )
        assert v_outlier["verdict"] == "UNKNOWN"
        assert v_outlier["variants"]["zero"]["statistically_significant"] is False

        # Astra B15 Round-2 outlier counterexample on SALT-SPREAD path:
        # 27 scenarios at 400 and 3 at 300 -> salt_spread=10 > 7.5, p_t=0.0415, CI=[0, 23.33] -> MUST be UNKNOWN!
        three_salt_outliers = [400.0] * 27 + [300.0] * 3
        v_salt_outlier = md.evaluate_e3_code_dependence(
            deficit_s=30.0, m_diag_s=15.0, unperturbed_costs=base30,
            variant_costs_by_name={**all6_null, "salt_0": three_salt_outliers},
            noise_floor_rep_costs=reps3,
        )
        assert v_salt_outlier["verdict"] == "UNKNOWN"
        assert v_salt_outlier["salt_spread_statistically_significant"] is False
        assert v_salt_outlier["triggered_by_salt_spread"] is False

        # Genuine consistent improvement across all 30 scenarios -> CODE_DEPENDENT!
        consistent_imp = [380.0 - (i % 3) * 0.5 for i in range(30)]
        v_dep = md.evaluate_e3_code_dependence(
            deficit_s=30.0, m_diag_s=15.0, unperturbed_costs=base30,
            variant_costs_by_name={**all6_null, "zero": consistent_imp},
            noise_floor_rep_costs=reps3,
        )
        assert v_dep["verdict"] == "CODE_DEPENDENT"
        assert v_dep["triggered_by_half_deficit"] is True

    def test_b16_input_shift_audit_namespaces_vehicle_ids_and_separates_levels(self):
        rng = np.random.default_rng(77)
        n = 120
        nyc_s = rng.normal(0.0, 0.05, size=(n, md.FULL_OBS_DIM)).astype(np.float32)
        tgt_s = rng.normal(0.0, 0.05, size=(n, md.FULL_OBS_DIM)).astype(np.float32)
        col_eta_ff = md.FEATURE_NAMES_V2.index("eta_ff_delta_log")
        col_len = md.FEATURE_NAMES_V2.index("length_norm")
        for slot in range(md.ROUTE_K):
            tgt_s[:, md.BASE_OBS_DIM + slot * md.ROUTE_FEAT_DIM_V2 + col_eta_ff] -= 0.40
            tgt_s[:, md.BASE_OBS_DIM + slot * md.ROUTE_FEAT_DIM_V2 + col_len] = 0.5
            tgt_s[:60, md.BASE_OBS_DIM + slot * md.ROUTE_FEAT_DIM_V2 + col_len] = 0.0
        masks = np.ones((n, md.ROUTE_K), dtype=np.float32)
        # Raw IDs reuse "150".."159" across 2 scenarios -> MUST yield 20 distinct (scenario_seed, vehicle_id) vehicles!
        raw_vids = ["{}".format(150 + (i % 10)) for i in range(n)]
        sc_seeds = [62400 if i < 60 else 62401 for i in range(n)]

        # Un-namespaced plain strings without scenario_seeds MUST raise!
        with pytest.raises(md.MultimapDiagError, match="prevent cross-scenario vehicle ID collapse"):
            md.compare_input_distributions(nyc_s, masks, raw_vids, tgt_s, masks, raw_vids)

        audit = md.compare_input_distributions(
            nyc_s, masks, raw_vids, tgt_s, masks, raw_vids,
            nyc_scenario_seeds=sc_seeds, target_scenario_seeds=sc_seeds)
        assert audit["priority_feature_order"][0] == "eta_ff_delta_log"
        f0 = audit["features"][0]
        assert f0["feature"] == "eta_ff_delta_log"
        assert f0["per_decision"]["ref_n"] == n
        assert f0["per_vehicle"]["ref_n"] == 20  # 10 raw IDs x 2 scenarios = 20 distinct vehicles!
        assert f0["per_valid_candidate_slot"]["ref_n"] == n * md.ROUTE_K
        assert audit["severe_length_baseline_shift"] is True
        assert "eta_ff_delta_log" in audit["flagged_features"]

        len_entry = next(f for f in audit["features"] if f["feature"] == "length_norm")
        assert len_entry["per_decision"]["target_at_lower_clip_share"] == pytest.approx(0.5, abs=1e-6)
        missing_entry = next(f for f in audit["features"] if f["feature"] == "eta_quality_problem")
        assert missing_entry["category"] == "missing_or_quality_flag"
        assert "ref_nonzero_rate" in missing_entry["per_decision"]

    def test_b3_b14_b15_b16_real_sumo_e2_exact_e3_provenance_and_3run_shadow(self, tmp_path):
        """Real SUMO 1.27.0 + Torch end-to-end verification of B3, B14 (bit-exact E2 + freeze salt gate),
        B15 (E3 provenance + frozen salt gate), and B16 (independent 3-run Shadow vs real MatchedMAPPOController).
        """
        out_root = tmp_path / "runs_diag_int"
        out_root.mkdir()
        net_rel = me.MAP_SPECS["A"]["net"]
        ckpt = ms.P2_CHECKPOINTS[0]

        spec_l = mr.MultimapRunSpec(
            arm="L*", scenario_seed=62400, net=net_rel, pattern=2, controlled=30, background=10,
            spawn_interval=2.0, horizon=600, checkpoint=ckpt, purpose="diag", map_key="map_a_v1",
            stage="mm4_test", load_cell="R0")

        # B3: E2 worker MUST refuse without verified freeze when allow_unfrozen_test_fixture is False!
        with pytest.raises(md.MultimapDiagError, match="protocol_frozen.json"):
            md.run_diag_worker_subprocess("e2_record", {
                "spec": spec_l.to_dict(), "output_root": str(out_root),
                "out_npz": str(out_root / "blocked.npz"), "out_meta": str(out_root / "blocked.json"),
                "freeze_path": str(out_root / "missing.json"),
                "allow_unfrozen_test_fixture": False,
            }, output_root=out_root)

        # B2.3 + B3: E3 worker on external output_root MUST still require raw L2 ledgers,
        # AND frozen E3 salt validation MUST reject arbitrary non-frozen salts!
        freeze = _make_valid_freeze_payload()
        fpath = out_root / "protocol_frozen.json"
        fpath.write_text(ms.json_dumps_strict(freeze), encoding="utf-8")
        spec_r1 = mr.MultimapRunSpec(
            arm="L*", scenario_seed=62400, net=net_rel, pattern=2, controlled=300, background=150,
            spawn_interval=0.75, horizon=4000, checkpoint=ckpt, purpose="diag", map_key="map_a_v1",
            stage="mm7_diag", load_cell="R1")
        with pytest.raises(md.MultimapDiagError, match="l2_campaign_dir required"):
            md.run_diag_worker_subprocess("e3_variant", {
                "spec": spec_r1.to_dict(), "run_dir": str(out_root / "e3_bad_salt"),
                "output_root": str(out_root), "variant_kind": "salt", "variant_param": "unauthorized_salt",
                "freeze_path": str(fpath), "allow_unfrozen_test_fixture": False,
            }, output_root=out_root)
        with pytest.raises(md.MultimapDiagError, match="not in frozen diagnostic_salts.e3_hash_salts"):
            md.validate_e3_variant_against_freeze(freeze, "salt", "unauthorized_salt")

        # 1. Record E2 tensors on Map A & verify TRUE bit-exact baseline replay (B14)!
        e2_npz = out_root / "e2_rec.npz"
        e2_meta = out_root / "e2_meta.json"
        rec_info = md.run_diag_worker_subprocess("e2_record", {
            "spec": spec_l.to_dict(), "output_root": str(out_root),
            "out_npz": str(e2_npz), "out_meta": str(e2_meta),
            "allow_unfrozen_test_fixture": True,
        }, output_root=out_root)
        assert rec_info["decisions_count"] > 0

        arrs = np.load(e2_npz)
        meta = json.loads(e2_meta.read_text(encoding="utf-8"))
        std_dir = out_root / "std_l_run"
        std_res = mr.run_in_subprocess(spec_l, std_dir, output_root=out_root)
        assert rec_info["trajectory_hash"] == std_res["trajectory_hash"]

        import sumolib
        map_edges = [e.getID() for e in sumolib.net.readNet(mr.repo_path(net_rel)).getEdges() if not e.isSpecial()]

        # B14 Round-2/3: omitting freeze OR passing a forged unverified freeze dict MUST raise!
        with pytest.raises(md.MultimapDiagError, match="requires verified protocol_frozen.json"):
            md.run_e2_offline_replay(
                ckpt, arrs["states"], arrs["masks"], arrs["etas"],
                arrs["recorded_logits"], arrs["recorded_actions"], meta["contexts"],
                map_edge_ids=map_edges, hash_salts=["s0"], resample_seeds=[10], ci_draws=50)
        forged_freeze = {
            "diagnostic_salts": {
                "e2_hash_salts": ["forged{}".format(i) for i in range(64)],
                "e2_resample_seeds": list(range(64)),
            }
        }
        with pytest.raises(ms.MultimapStatsError, match="missing required fields"):
            md.run_e2_offline_replay(
                ckpt, arrs["states"], arrs["masks"], arrs["etas"],
                arrs["recorded_logits"], arrs["recorded_actions"], meta["contexts"],
                map_edge_ids=map_edges, freeze=forged_freeze, allow_unfrozen_test_fixture=False, ci_draws=50)

        e2_rep = md.run_e2_offline_replay(
            ckpt, arrs["states"], arrs["masks"], arrs["etas"],
            arrs["recorded_logits"], arrs["recorded_actions"], meta["contexts"],
            map_edge_ids=map_edges, hash_salts=["s0", "s1"], resample_seeds=[10, 11],
            allow_unfrozen_test_fixture=True, ci_draws=200)
        assert e2_rep["baseline_replay_verification"]["bit_exact_ok"] is True
        assert e2_rep["baseline_replay_verification"]["max_abs_logit_diff"] == 0.0
        assert e2_rep["baseline_replay_verification"]["action_mismatches"] == 0
        assert e2_rep["nyc_balanced_resamplings"]["vector_collision_count_min"] == len(set(map_edges)) - 132

        # B14: 5e-5 logit perturbation AND NaN logits MUST fail E2 bit-exact verification!
        perturbed_logits = arrs["recorded_logits"].copy()
        perturbed_logits[0, 0] += 5e-5
        with pytest.raises(md.MultimapDiagError, match="bit-exact"):
            md.run_e2_offline_replay(
                ckpt, arrs["states"], arrs["masks"], arrs["etas"],
                perturbed_logits, arrs["recorded_actions"], meta["contexts"],
                map_edge_ids=map_edges, hash_salts=["s0"], resample_seeds=[10],
                allow_unfrozen_test_fixture=True, ci_draws=50)
        nan_logits = arrs["recorded_logits"].copy()
        nan_logits[0, 0] = np.nan
        with pytest.raises(md.MultimapDiagError, match="non-finite"):
            md.run_e2_offline_replay(
                ckpt, arrs["states"], arrs["masks"], arrs["etas"],
                nan_logits, arrs["recorded_actions"], meta["contexts"],
                map_edge_ids=map_edges, hash_salts=["s0"], resample_seeds=[10],
                allow_unfrozen_test_fixture=True, ci_draws=50)

        # 2. B15: Verify E3 worker executes full provenance, monitoring, demand reconciliation & archival!
        e3_dir = out_root / "e3_zero_run"
        e3_prov = md.run_diag_worker_subprocess("e3_variant", {
            "spec": spec_l.to_dict(), "run_dir": str(e3_dir), "output_root": str(out_root),
            "variant_kind": "zero", "variant_param": None,
            "allow_unfrozen_test_fixture": True,
        }, output_root=out_root)
        assert e3_prov["exploratory"] is True
        assert e3_prov["perturbation_table_sha256"] is not None
        assert (e3_dir / "e3_variant_provenance.json").is_file()
        assert (e3_dir / "provenance.json").is_file()
        assert (e3_dir / mp.MONITOR).is_file()
        assert (e3_dir / mp.EVENTS_ARCHIVE).is_file()
        assert not (e3_dir / "events.jsonl").exists()

        # 3. B16: Non-vacuous 3-run verification of Shadow Matched-F1F2 Recorder against
        #    BOTH bare A4*-F1F2 AND an independent real MatchedMAPPOController!
        spec_a4 = mr.MultimapRunSpec(
            arm="A4*-F1F2", scenario_seed=62400, net=net_rel, pattern=2, controlled=30, background=10,
            spawn_interval=2.0, horizon=600, purpose="diag", map_key="map_a_v1",
            stage="mm4_test", load_cell="R0")
        sh_verify = md.verify_shadow_against_real_mappo(
            spec_a4=spec_a4, ref_checkpoint=ckpt, work_dir=out_root / "shadow_3run",
            output_root=out_root, atol=1e-6)
        assert sh_verify["ok"] is True
        assert sh_verify["trajectory_identical"] is True
        assert sh_verify["compared_decisions"] > 0
        assert sh_verify["skipped_decisions"] == 0
        assert sh_verify["max_abs_diff"] <= 1e-6
