"""Comprehensive unit, integration, statistical, and corruption tests for Phase 2 Plan v3."""

from __future__ import annotations

import csv
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from tools import multimap_protocol as mprot
from tools import multimap_provenance as mp
from tools import multimap_runner as mr
from tools import multimap_stats as ms
from tools import phase2 as p2
from tools import phase2_stats as p2s
from tools import stats_protocol as sp


# --------------------------------------------------------------------------
# 1. Seed Registry, Disjointness & Production Rosters
# --------------------------------------------------------------------------
def test_seed_registry_disjoint_and_guards():
    p2.validate_phase2_seed_registry()
    assert p2.guard_phase2_seeds([120000, 122499], "p2_nyc_retention", "fixed_nyc") == (120000, 122499)
    assert p2.guard_phase2_seeds([130000, 132499], "p2_map_a_transfer", "map_a_v1") == (130000, 132499)
    assert p2.guard_phase2_seeds([140000, 142499], "p2_map_b_transfer", "map_b_v1") == (140000, 142499)

    for bad_seeds, purpose, mk in (
        ([40000], "p2_nyc_retention", "fixed_nyc"),  # Spent TEST
        ([50000], "p2_nyc_retention", "fixed_nyc"),  # Reserved TEST
        ([64000], "p2_map_a_transfer", "map_a_v1"),  # Phase 1 Map A Q1
        ([84000], "p2_map_b_transfer", "map_b_v1"),  # Phase 1 Map B Q1
        ([100000], "p2_nyc_retention", "fixed_nyc"),  # Phase 1 NYC ref
        ([-120000], "p2_nyc_retention", "fixed_nyc"),  # Negative
        ([True], "p2_nyc_retention", "fixed_nyc"),  # Boolean
        ([120000, 120000], "p2_nyc_retention", "fixed_nyc"),  # Duplicate
        ([130000], "p2_nyc_retention", "fixed_nyc"),  # Wrong purpose/map
        ([120000], "p2_nyc_retention", "map_a_v1"),  # Unauthorized pair
    ):
        with pytest.raises((p2.Phase2Error, sp.SeedProtocolError)):
            p2.guard_phase2_seeds(bad_seeds, purpose, mk)


def test_production_scenario_lists_and_smoke_strata():
    for mk, want_sha in p2.EXPECTED_PROD_SCENARIO_LIST_SHA256.items():
        seeds, meta, sha = p2.select_production_scenarios(mk)
        assert len(seeds) == 150
        assert sha == want_sha
        counts = {h: sum(1 for st, _ in meta.values() if st == h) for h in ("M", "L_2f", "L_1f")}
        assert counts == p2s.P2_QUOTAS_150

    nyc_clf = sp.pattern2_classifier(mr.repo_path(p2.ALLOWED_NETWORKS["fixed_nyc"]["path"]))
    for s, want_h in p2.SMOKE_VAL_STRATA.items():
        assert nyc_clf(s).stratum == want_h

    for mk, seeds in p2.SMOKE_EVAL_SEEDS.items():
        clf = sp.pattern2_classifier(mr.repo_path(p2.ALLOWED_NETWORKS[mk]["path"]))
        strata = {clf(s).stratum for s in seeds}
        assert strata == {"M", "L_2f", "L_1f"}


# --------------------------------------------------------------------------
# 2. Pinned Runner, Net Allowlist, Training Command & Checkpoint Gate
# --------------------------------------------------------------------------
def test_execute_pin_and_net_purpose_checks():
    assert p2.verify_execute_source_pin() == p2.EXPECTED_EXECUTE_SHA256
    # NYC must reject allow_net_mismatch=True
    bad_nyc = mr.MultimapRunSpec(
        arm="A0t", scenario_seed=120000, net=p2.ALLOWED_NETWORKS["fixed_nyc"]["path"],
        pattern=2, controlled=450, background=150, spawn_interval=0.5,
        purpose="p2_nyc_retention", map_key="fixed_nyc", stage="p2_1b", load_cell="R2",
        allow_net_mismatch=True,
    )
    with pytest.raises(p2.Phase2Error, match="allow_net_mismatch"):
        p2._check_phase2_net_purpose(bad_nyc, p2.ALLOWED_NETWORKS["fixed_nyc"]["sha256"])

    # Wrong load cell rejected
    bad_load = mr.MultimapRunSpec(
        arm="A0t", scenario_seed=130000, net=p2.ALLOWED_NETWORKS["map_a_v1"]["path"],
        pattern=2, controlled=450, background=150, spawn_interval=0.5,
        purpose="p2_map_a_transfer", map_key="map_a_v1", stage="p2_2", load_cell="R2",
        allow_net_mismatch=True,
    )
    with pytest.raises(p2.Phase2Error, match="Load mismatch"):
        p2._check_phase2_net_purpose(bad_load, p2.ALLOWED_NETWORKS["map_a_v1"]["sha256"])


def test_training_command_pair_diff_and_smoke_blocking(tmp_path):
    cmd_sd = p2.build_training_command(runs_root=tmp_path, run_name="P2_F1F2_sd", seed=110001, include_signal_delay=True)
    cmd_off = p2.build_training_command(runs_root=tmp_path, run_name="P2_F1F2_off", seed=110001, include_signal_delay=False)
    assert "--include-signal-delay" in cmd_sd
    assert "--include-signal-delay" not in cmd_off
    cmd_sd_norm = [x for x in cmd_sd if x != "--include-signal-delay"]
    diffs = [(a, b) for a, b in zip(cmd_sd_norm, cmd_off) if a != b]
    assert diffs == [("P2_F1F2_sd", "P2_F1F2_off")]

    # Smoke seed 110000 blocked from production verification
    with pytest.raises(p2.Phase2Error, match="rejects training seed"):
        p2.verify_training_run(tmp_path, expected_recipe="P2_F1F2_sd", expected_seed=110000, expected_sd=True, production=True)

    # Raw checkpoint missing explicit include_signal_delay is rejected
    ckpt = tmp_path / "missing_sd.pt"
    torch.save({"run_config": {"interface": {"schema_version": "v2"}}}, ckpt)
    with pytest.raises(p2.Phase2Error, match="missing explicit"):
        p2.verify_raw_checkpoint_signal_delay(ckpt, True)

    ckpt_ok = tmp_path / "explicit_sd.pt"
    torch.save({"run_config": {"interface": {"include_signal_delay": True}}}, ckpt_ok)
    p2.verify_raw_checkpoint_signal_delay(ckpt_ok, True)
    with pytest.raises(p2.Phase2Error, match="expected False"):
        p2.verify_raw_checkpoint_signal_delay(ckpt_ok, False)


def test_val_select_shared_regression_gate(tmp_path):
    def _write_csv(seed: int, cost: float, a0t: float = p2s.VAL_SELECT_A0T_EXPECTED) -> Path:
        f = tmp_path / "eval_{}.csv".format(seed)
        with f.open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=["episode", "mean_cost", "baseline_mean_cost", "best_checkpoint_updated"])
            w.writeheader()
            w.writerow({"episode": 49, "mean_cost": cost + 10.0, "baseline_mean_cost": a0t, "best_checkpoint_updated": 1})
            w.writerow({"episode": 99, "mean_cost": cost, "baseline_mean_cost": a0t, "best_checkpoint_updated": 1})
        return f

    # Healthy ~515 s -> ok, not flagged
    res_ok = p2s.evaluate_val_select_gate({s: _write_csv(s, 515.0) for s in range(110001, 110006)})
    assert res_ok["ok"] and not res_ok["flagged"] and not res_ok["halt"]

    # Elevated ~540 s -> ok, flagged
    res_flag = p2s.evaluate_val_select_gate({s: _write_csv(s, 540.0) for s in range(110001, 110006)})
    assert res_flag["ok"] and res_flag["flagged"] and not res_flag["halt"]

    # Collapsed ~570 s -> halt
    res_halt = p2s.evaluate_val_select_gate({s: _write_csv(s, 570.0) for s in range(110001, 110006)})
    assert not res_halt["ok"] and res_halt["halt"]

    # Wrong A0t baseline -> halt
    res_a0t = p2s.evaluate_val_select_gate({110001: _write_csv(110001, 515.0, a0t=700.0)})
    assert not res_a0t["ok"] and res_a0t["halt"] and res_a0t["problems"]


# --------------------------------------------------------------------------
# 3. Hand-Calculated Paired Fixture, Mixed-L* Rejection & Sensitivities
# --------------------------------------------------------------------------
def test_hand_calculated_paired_fixture_and_negative_checks():
    meta = {1: ("L_2f", "D1"), 2: ("M", "D2")}
    sd_rows = {
        1: [
            {"scenario_seed": 1, "sumo_replicate": 0, "stratum": "L_2f", "destination": "D1", "train_seed": 1, "include_signal_delay": True, "checkpoint_sha256": "a" * 64, "mean_cost": 9.0},
            {"scenario_seed": 1, "sumo_replicate": 1, "stratum": "L_2f", "destination": "D1", "train_seed": 1, "include_signal_delay": True, "checkpoint_sha256": "a" * 64, "mean_cost": 12.0},
            {"scenario_seed": 1, "sumo_replicate": 2, "stratum": "L_2f", "destination": "D1", "train_seed": 1, "include_signal_delay": True, "checkpoint_sha256": "a" * 64, "mean_cost": 15.0},
            {"scenario_seed": 2, "sumo_replicate": 0, "stratum": "M", "destination": "D2", "train_seed": 1, "include_signal_delay": True, "checkpoint_sha256": "a" * 64, "mean_cost": 18.0},
        ],
        2: [
            {"scenario_seed": 1, "sumo_replicate": 0, "stratum": "L_2f", "destination": "D1", "train_seed": 2, "include_signal_delay": True, "checkpoint_sha256": "b" * 64, "mean_cost": 24.0},
            {"scenario_seed": 1, "sumo_replicate": 1, "stratum": "L_2f", "destination": "D1", "train_seed": 2, "include_signal_delay": True, "checkpoint_sha256": "b" * 64, "mean_cost": 24.0},
            {"scenario_seed": 1, "sumo_replicate": 2, "stratum": "L_2f", "destination": "D1", "train_seed": 2, "include_signal_delay": True, "checkpoint_sha256": "b" * 64, "mean_cost": 24.0},
            {"scenario_seed": 2, "sumo_replicate": 0, "stratum": "M", "destination": "D2", "train_seed": 2, "include_signal_delay": True, "checkpoint_sha256": "b" * 64, "mean_cost": 35.0},
        ],
    }
    off_rows = {
        1: [
            {"scenario_seed": 1, "sumo_replicate": 0, "stratum": "L_2f", "destination": "D1", "train_seed": 1, "include_signal_delay": False, "checkpoint_sha256": "c" * 64, "mean_cost": 9.0},
            {"scenario_seed": 1, "sumo_replicate": 1, "stratum": "L_2f", "destination": "D1", "train_seed": 1, "include_signal_delay": False, "checkpoint_sha256": "c" * 64, "mean_cost": 10.0},
            {"scenario_seed": 1, "sumo_replicate": 2, "stratum": "L_2f", "destination": "D1", "train_seed": 1, "include_signal_delay": False, "checkpoint_sha256": "c" * 64, "mean_cost": 11.0},
            {"scenario_seed": 2, "sumo_replicate": 0, "stratum": "M", "destination": "D2", "train_seed": 1, "include_signal_delay": False, "checkpoint_sha256": "c" * 64, "mean_cost": 20.0},
        ],
        2: [
            {"scenario_seed": 1, "sumo_replicate": 0, "stratum": "L_2f", "destination": "D1", "train_seed": 2, "include_signal_delay": False, "checkpoint_sha256": "d" * 64, "mean_cost": 20.0},
            {"scenario_seed": 1, "sumo_replicate": 1, "stratum": "L_2f", "destination": "D1", "train_seed": 2, "include_signal_delay": False, "checkpoint_sha256": "d" * 64, "mean_cost": 20.0},
            {"scenario_seed": 1, "sumo_replicate": 2, "stratum": "L_2f", "destination": "D1", "train_seed": 2, "include_signal_delay": False, "checkpoint_sha256": "d" * 64, "mean_cost": 20.0},
            {"scenario_seed": 2, "sumo_replicate": 0, "stratum": "M", "destination": "D2", "train_seed": 2, "include_signal_delay": False, "checkpoint_sha256": "d" * 64, "mean_cost": 29.0},
        ],
    }
    recs = p2s.build_seed_paired_differences(
        sd_rows, off_rows, "mean_cost", expected_train_seeds=(1, 2), expected_scenarios_meta=meta,
        expected_sd_ckpts={1: "a" * 64, 2: "b" * 64}, expected_off_ckpts={1: "c" * 64, 2: "d" * 64},
    )
    by_ks = {(r.train_seed, r.scenario): r.difference for r in recs}
    assert by_ks == {(1, 1): 2.0, (1, 2): -2.0, (2, 1): 4.0, (2, 2): 6.0}
    sens = p2s.compute_sensitivity_report(recs, {"L_2f": 0.5, "M": 0.5})
    assert math.isclose(sens["overall_estimate"], 2.5)
    assert math.isclose(sens["per_seed_means"]["1"], 0.0)
    assert math.isclose(sens["per_seed_means"]["2"], 5.0)
    assert math.isclose(sens["leave_one_pair_out"]["1"], 5.0)
    assert math.isclose(sens["leave_one_pair_out"]["2"], 0.0)

    # Shuffled rows give identical output
    sd_shuf = {k: list(reversed(v)) for k, v in sd_rows.items()}
    recs2 = p2s.build_seed_paired_differences(sd_shuf, off_rows, "mean_cost", expected_train_seeds=(1, 2), expected_scenarios_meta=meta)
    assert [(r.train_seed, r.scenario, r.difference) for r in recs2] == [(r.train_seed, r.scenario, r.difference) for r in recs]

    # Permuted off-seed roster rejected
    permuted_off = {1: off_rows[2], 2: off_rows[1]}
    with pytest.raises(p2s.Phase2StatsError, match="train_seed"):
        p2s.build_seed_paired_differences(sd_rows, permuted_off, "mean_cost", expected_train_seeds=(1, 2), expected_scenarios_meta=meta)

    # Missing replicate rejected
    bad_sd = {1: sd_rows[1][1:], 2: sd_rows[2]}
    with pytest.raises(p2s.Phase2StatsError, match="replicates"):
        p2s.build_seed_paired_differences(bad_sd, off_rows, "mean_cost", expected_train_seeds=(1, 2), expected_scenarios_meta=meta)

    # Mixed L* (sd + off in one group) rejected by matrix validator (R2 Minor #6)
    mixed = [dict(sd_rows[1][0], arm="L*", recipe="P2_F1F2_sd"), dict(off_rows[1][1], arm="L*", recipe="P2_F1F2_off"),
             dict(sd_rows[1][2], arm="L*", recipe="P2_F1F2_sd"), dict(sd_rows[1][3], arm="L*", recipe="P2_F1F2_sd")]
    with pytest.raises(p2s.Phase2StatsError, match="mixes distinct"):
        p2s.validate_phase2_matrix({"L*": mixed}, meta, expected_groups=["L*"])


# --------------------------------------------------------------------------
# 4. Statistical Decisions: H1, Joint Holm Screen, NYC Retention, Vectorized Equivalence
# --------------------------------------------------------------------------
def test_joint_holm_screen_exact_cases():
    # Case 1: p=(0.009, 0.004) at alpha=0.025 (ranks 0.0125, 0.025) -> both open
    s1 = p2s.screen_transfer_maps({
        "map_a_v1": {"valid": True, "absolute_safety_ok": True, "guardrails_status": "PASSED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 5.0, "p_a3_sd": 0.009},
        "map_b_v1": {"valid": True, "absolute_safety_ok": True, "guardrails_status": "PASSED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 2.0, "p_a3_sd": 0.004},
    }, alpha=0.025)
    assert s1["open_conditional"] == {"map_a_v1": True, "map_b_v1": True}

    # Case 2: Both p in (0.0125, 0.025] -> neither opens (avoids Plan v2 waste!)
    s2 = p2s.screen_transfer_maps({
        "map_a_v1": {"valid": True, "absolute_safety_ok": True, "guardrails_status": "PASSED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 8.0, "p_a3_sd": 0.018},
        "map_b_v1": {"valid": True, "absolute_safety_ok": True, "guardrails_status": "PASSED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 8.0, "p_a3_sd": 0.020},
    }, alpha=0.025)
    assert s2["open_conditional"] == {"map_a_v1": False, "map_b_v1": False}

    # Case 3: Map B safety fails -> q_B=1.0; Map A at p=0.018 cannot pass rank-1 0.0125 -> neither opens
    s3 = p2s.screen_transfer_maps({
        "map_a_v1": {"valid": True, "absolute_safety_ok": True, "guardrails_status": "PASSED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 8.0, "p_a3_sd": 0.018},
        "map_b_v1": {"valid": True, "absolute_safety_ok": False, "guardrails_status": "FAILED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 1.0, "p_a3_sd": 0.001},
    }, alpha=0.025)
    assert s3["open_conditional"] == {"map_a_v1": False, "map_b_v1": False}

    # Case 4: Map B safety fails, Map A at p=0.005 passes rank-1 0.0125 -> only Map A opens
    s4 = p2s.screen_transfer_maps({
        "map_a_v1": {"valid": True, "absolute_safety_ok": True, "guardrails_status": "PASSED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 3.0, "p_a3_sd": 0.005},
        "map_b_v1": {"valid": True, "absolute_safety_ok": False, "guardrails_status": "FAILED", "delta_a0t": -200.0, "p_a0t": 0.0001, "delta_a3_sd": 1.0, "p_a3_sd": 0.001},
    }, alpha=0.025)
    assert s4["open_conditional"] == {"map_a_v1": True, "map_b_v1": False}


def test_h1_two_sided_benefit_harm_and_unresolved():
    rng = np.random.default_rng(12345)
    weights = {"M": 0.7, "L_2f": 0.2, "L_1f": 0.1}

    def _make_recs(shift: float, noise: float = 1.5):
        out = []
        for tseed in range(110001, 110006):
            s_off = float(rng.normal(0.0, 0.8))
            for i in range(60):
                st = "M" if i < 40 else ("L_2f" if i < 52 else "L_1f")
                dest = "{}_{}".format(st, i % 10)
                out.append(sp.PairedDifference(
                    difference=shift + s_off + float(rng.normal(0.0, noise)),
                    stratum=st, destination=dest, scenario=i, train_seed=tseed, sumo_seed=None,
                ))
        return out

    recs_a, recs_b = _make_recs(-20.0), _make_recs(+20.0)
    res = p2s.evaluate_two_sided_h1(
        {"map_a_v1": recs_a, "map_b_v1": recs_b},
        {"map_a_v1": weights, "map_b_v1": weights},
        ts1_records_by_map={"map_a_v1": recs_a, "map_b_v1": recs_b},
        ts2_records_by_map={"map_a_v1": recs_a, "map_b_v1": recs_b},
        draws=500, seed=42,
    )
    assert res["maps"]["map_a_v1"]["classification"] == p2s.TREATMENT_BENEFIT
    assert res["maps"]["map_b_v1"]["classification"] == p2s.TREATMENT_HARM
    assert "ts1" in res["maps"]["map_a_v1"] and "ts2" in res["maps"]["map_a_v1"]

    res_null = p2s.evaluate_two_sided_h1(
        {"map_a_v1": _make_recs(0.0, noise=15.0), "map_b_v1": _make_recs(0.0, noise=15.0)},
        {"map_a_v1": weights, "map_b_v1": weights},
        draws=500, seed=42,
    )
    assert res_null["maps"]["map_a_v1"]["classification"] == p2s.TREATMENT_UNRESOLVED


def test_nyc_retention_decision_branches():
    limits = json.loads(p2.PHASE1_NYC_GATE_LIMITS_PATH.read_text(encoding="utf-8"))
    weights = {"M": 0.7, "L_2f": 0.2, "L_1f": 0.1}
    meta = {i: ("M" if i < 20 else ("L_2f" if i < 28 else "L_1f"), "D{}".format(i % 10)) for i in range(32)}
    seeds = (110001, 110002, 110003, 110004, 110005)

    def _make_panel(cost_shift: float, seed_spread: float, sd_col: int = 0, off_col: int = 0, seed0_col: int = 0):
        sd_rows, off_rows, saf_sd, saf_off = {}, {}, {}, {}
        for idx, ts in enumerate(seeds):
            sd_rows[ts], off_rows[ts], saf_sd[ts], saf_off[ts] = [], [], [], []
            s_delta = (idx - 2) * seed_spread
            for sc, (st, dest) in meta.items():
                base = 500.0 + (sc % 7)
                sd_rows[ts].append({
                    "scenario_seed": sc, "sumo_replicate": 0, "stratum": st, "destination": dest,
                    "train_seed": ts, "include_signal_delay": True, "mean_cost": base + cost_shift + s_delta,
                    "mean_cost_ts1": base + cost_shift, "mean_cost_ts2": base + cost_shift,
                    "stalled_veh_s": 50000.0, "p90": 800.0, "bg_delay": 100.0, "teleports": 0.0, "unfinished": 0.0,
                })
                off_rows[ts].append({
                    "scenario_seed": sc, "sumo_replicate": 0, "stratum": st, "destination": dest,
                    "train_seed": ts, "include_signal_delay": False, "mean_cost": base,
                    "mean_cost_ts1": base, "mean_cost_ts2": base,
                    "stalled_veh_s": 50000.0, "p90": 800.0, "bg_delay": 100.0, "teleports": 0.0, "unfinished": 0.0,
                })
                c_sd = seed0_col if (idx == 0 and sc == 0) else sd_col
                denoms_r2 = {
                    "collision": 600, "emergency_stop": 600, "emergency_braking": 600,
                    "wrong_lane_teleport": 450, "yielding_teleport": 450, "jam_teleport": 450,
                }
                saf_sd[ts].append({
                    "scenario_seed": sc, "denominators": denoms_r2,
                    "clean_arrival_rate": 0.999, "unfinished_rate": 0.0, "live_conflicting_greens": 0,
                    "counts": {"collision": c_sd, "emergency_stop": 0, "emergency_braking": 0,
                               "wrong_lane_teleport": 0, "yielding_teleport": 0, "jam_teleport": 0},
                })
                saf_off[ts].append({
                    "scenario_seed": sc, "denominators": denoms_r2,
                    "clean_arrival_rate": 0.999, "unfinished_rate": 0.0, "live_conflicting_greens": 0,
                    "counts": {"collision": off_col, "emergency_stop": 0, "emergency_braking": 0,
                               "wrong_lane_teleport": 0, "yielding_teleport": 0, "jam_teleport": 0},
                })
        return sd_rows, off_rows, saf_sd, saf_off

    # 1. RETAINED (cost +1 s, low spread, clean safety)
    r_ret = p2s.evaluate_nyc_retention(*_make_panel(1.0, 0.5), limits, weights, seeds, meta, draws=300, require_p2_replicates=False)
    assert r_ret["classification"] == p2s.RETENTION_RETAINED and r_ret["proceed_to_transfer"] is True

    # 2. INCONCLUSIVE_RETENTION (cost +4 s, huge spread -> CI crosses +10 s, still proceeds!)
    r_inc = p2s.evaluate_nyc_retention(*_make_panel(4.0, 8.0), limits, weights, seeds, meta, draws=300, require_p2_replicates=False)
    assert r_inc["classification"] == p2s.RETENTION_INCONCLUSIVE and r_inc["proceed_to_transfer"] is True

    # 3. MATERIAL_RETENTION_LOSS (cost +20 s, tight spread -> lo >= 10 s -> HALTS!)
    r_loss = p2s.evaluate_nyc_retention(*_make_panel(20.0, 0.5), limits, weights, seeds, meta, draws=300, require_p2_replicates=False)
    assert r_loss["classification"] == p2s.RETENTION_MATERIAL_LOSS and r_loss["proceed_to_transfer"] is False

    # 4. Pooled safety passes even if 1 individual seed exceeds collision rate (seed 205 case!)
    # 6 collisions on seed 0 (6 / 19200 = 0.3125 > 0.2745 / 1k), 0 on seeds 1..4 -> pooled 6 / 96000 = 0.0625 PASS!
    r_pool = p2s.evaluate_nyc_retention(*_make_panel(1.0, 0.5, seed0_col=6), limits, weights, seeds, meta, draws=300, require_p2_replicates=False)
    assert r_pool["safety_sd"]["per_seed"]["110001"]["ok"] is False
    assert r_pool["safety_sd"]["pooled"]["ok"] is True
    assert r_pool["classification"] == p2s.RETENTION_RETAINED

    # 5. Pooled sd absolute safety failure -> SAFETY_FAILED & HALTS
    r_saf = p2s.evaluate_nyc_retention(*_make_panel(1.0, 0.5, sd_col=5), limits, weights, seeds, meta, draws=300, require_p2_replicates=False)
    assert r_saf["classification"] == p2s.RETENTION_SAFETY_FAILED and r_saf["proceed_to_transfer"] is False

    # 6. Pooled off absolute safety failure downgrades RETAINED -> INCONCLUSIVE_RETENTION (R2-H1)
    r_off = p2s.evaluate_nyc_retention(*_make_panel(1.0, 0.5, off_col=5), limits, weights, seeds, meta, draws=300, require_p2_replicates=False)
    assert r_off["classification"] == p2s.RETENTION_INCONCLUSIVE and r_off["proceed_to_transfer"] is True


def test_vectorized_bootstrap_matches_production_estimator():
    rng = np.random.default_rng(777)
    weights = {"L_1f": 0.1, "L_2f": 0.2, "M": 0.7}
    mults = {"L_1f": [2, 2, 1], "L_2f": [2, 2, 2], "M": [3, 3, 2, 2]}
    struct, cids, nc = p2s._build_cluster_structure(mults, weights)
    mat = p2s._simulate_diff_matrix(rng, 5, cids, nc, true_delta=-4.0, seed_sd=2.5, cluster_sd=8.0, scen_sd=6.0)

    # Convert exact matrix to PairedDifference records for frozen ms.estimate_paired_differences
    recs = []
    scen_map = []
    idx = 0
    for h in sorted(weights):
        for ci, m in enumerate(mults[h]):
            for _ in range(m):
                scen_map.append((idx, h, "{}_{}".format(h, ci)))
                idx += 1
    for k in range(5):
        for sc, h, dest in scen_map:
            recs.append(sp.PairedDifference(float(mat[k, sc]), h, dest, sc, k + 1, None))

    est_prod = ms.estimate_paired_differences(recs, weights, draws=4000, seed=99)
    bt_prod = ms.one_sided_boundary_test(est_prod, 0.0)
    obs_v, p_boot_v, p_t_v, _, _ = p2s._vectorized_crossed_bootstrap_p(
        mat, struct, 0.0, draws=4000, rng=np.random.default_rng(99))
    assert abs(obs_v - est_prod.estimate) < 1e-12
    assert abs(p_t_v - bt_prod.p_t) < 1e-12
    assert abs(p_boot_v - bt_prod.p_boot) < 0.02  # Monte Carlo agreement across independent RNG streams


# --------------------------------------------------------------------------
# 5. Cross-Group Demand Equality, Resource Guards & DRY Validator
# --------------------------------------------------------------------------
def test_cross_group_demand_strict_and_resource_guards(tmp_path):
    base_row = {
        "scenario_seed": 120000, "sumo_replicate": 0,
        "manifest_sha256": "m1", "background_routes_sha256": "b1",
        "controlled_init_routes_sha256": "c1", "controlled_deadlines_sha256": "d1",
        "route_file_order_sha256": "o1", "depart_defaults_sha256": "dd1",
        "sumo_seed": 999, "unrouted_bg_pairs": [],
    }
    assert p2.verify_cross_group_demand_strict({"g1": [base_row], "g2": [dict(base_row)]}) == {"checked_keys": 1, "groups": 2}
    for bad_field, bad_val in (("controlled_deadlines_sha256", "d2"), ("sumo_seed", 1000), ("route_file_order_sha256", "o2")):
        bad = dict(base_row, **{bad_field: bad_val})
        with pytest.raises(p2.Phase2Error, match=bad_field):
            p2.verify_cross_group_demand_strict({"g1": [base_row], "g2": [bad]})

    # Resource guards
    assert p2.check_ram_headroom(2, 1.5, avail_gib=26.0)["ok"] is True
    with pytest.raises(p2.Phase2Error, match="RAM guard"):
        p2.check_ram_headroom(4, 5.0, avail_gib=26.0)
    with pytest.raises(p2.Phase2Error, match="workers must be"):
        p2.check_ram_headroom(5, 1.0, avail_gib=26.0)
    with pytest.raises(p2.Phase2Error, match="Disk guard"):
        p2.check_disk_headroom(10 ** 15, tmp_path)

    # Extended protected paths must exclude runs_multimap/tmp and runs_multimap/phase2 (R2-M5)
    ext = p2.extended_protected_paths()
    assert "runs_multimap/tmp" not in ext
    assert not any(x.startswith("runs_multimap/phase2") for x in ext)


def test_dry_validator_wrapper_and_corruptions_on_real_smoke_run():
    """Exercise p2.validate_phase2_run() directly on a real P2-0 smoke learned run copy + corruptions."""
    smoke_dir_candidates = sorted(
        (p2.DEFAULT_PHASE2_ROOT / "smoke" / "eval" / "map_a_v1" / "P2_F1F2_sd" / "attempt1").glob("*/result.json")
    )
    if not smoke_dir_candidates:
        pytest.skip("P2-0 smoke Map A learned run not present")
    src_dir = smoke_dir_candidates[0].parent
    tmp_root = p2.DEFAULT_PHASE2_ROOT / "tmp" / "pytest_validator_copy"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    run_copy = tmp_root / "run_copy"
    try:
        shutil.copytree(src_dir, run_copy)
        orig_res = json.loads((run_copy / mp.RESULT).read_text(encoding="utf-8"))
        spec = mr.MultimapRunSpec.from_dict(orig_res["spec"])

        # 1. Clean copy passes p2.validate_phase2_run() directly!
        val = p2.validate_phase2_run(run_copy, spec, phase2_root=p2.DEFAULT_PHASE2_ROOT, reconcile_demand=False)
        assert val["row"]["scenario_seed"] == spec.scenario_seed
        assert val["row"]["destination"]

        # 2. Flipped allow_net_mismatch in provenance/result is REJECTED by p2.validate_phase2_run()!
        prov_path = run_copy / "provenance.json"
        orig_prov_text = prov_path.read_text(encoding="utf-8")
        bad_prov = json.loads(orig_prov_text)
        bad_prov["extra"]["spec"]["allow_net_mismatch"] = False
        prov_path.write_text(json.dumps(bad_prov), encoding="utf-8")
        with pytest.raises(p2.Phase2Error, match="allow_net_mismatch"):
            p2.validate_phase2_run(run_copy, spec, phase2_root=p2.DEFAULT_PHASE2_ROOT, reconcile_demand=False)
        prov_path.write_text(orig_prov_text, encoding="utf-8")

        # 2b. String "false" in allow_net_mismatch is REJECTED (no bool() coercion!)
        bad_str_prov = json.loads(orig_prov_text)
        bad_str_prov["extra"]["spec"]["allow_net_mismatch"] = "false"
        prov_path.write_text(json.dumps(bad_str_prov), encoding="utf-8")
        with pytest.raises(p2.Phase2Error, match="allow_net_mismatch"):
            p2.validate_phase2_run(run_copy, spec, phase2_root=p2.DEFAULT_PHASE2_ROOT, reconcile_demand=False)
        prov_path.write_text(orig_prov_text, encoding="utf-8")

        # 3. Tampered collision_count is REJECTED by p2.validate_phase2_run()!
        orig_res_text = (run_copy / mp.RESULT).read_text(encoding="utf-8")
        tampered = dict(orig_res, collision_count=int(orig_res["collision_count"]) + 1)
        (run_copy / mp.RESULT).write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(p2.Phase2Error, match="collision_count"):
            p2.validate_phase2_run(run_copy, spec, phase2_root=p2.DEFAULT_PHASE2_ROOT, reconcile_demand=False)
        (run_copy / mp.RESULT).write_text(orig_res_text, encoding="utf-8")

        # 4. Tampered routes.rou.xml is REJECTED by p2.validate_phase2_run()!
        rou_path = run_copy / "routes.rou.xml"
        rou_path.write_text(rou_path.read_text(encoding="utf-8") + "\n<!-- tampered -->\n", encoding="utf-8")
        with pytest.raises(p2.Phase2Error):
            p2.validate_phase2_run(run_copy, spec, phase2_root=p2.DEFAULT_PHASE2_ROOT, reconcile_demand=False)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root)


def test_astra_review_hardening_checks():
    # 1. Strict Phase 2 v3 root containment (rejects sibling v2 too, including preflight!)
    assert p2.require_phase2_root(p2.DEFAULT_PHASE2_ROOT) == p2.DEFAULT_PHASE2_ROOT.resolve()
    for bad_root in (p2.REPO / "runs_multimap", p2.PHASE2_PARENT_ROOT, p2.PHASE2_PARENT_ROOT / "v2"):
        with pytest.raises((p2.Phase2Error, mp.MultimapContainmentError)):
            p2.require_phase2_root(bad_root)
    with pytest.raises((p2.Phase2Error, mp.MultimapContainmentError)):
        p2.run_p2_0_preflight(p2.PHASE2_PARENT_ROOT / "v2", trials=2, draws=2)

    # 1a. Production Audit C rejects ok=False or missing actor coverage
    fake_manifest = {"manifest_sha256": "abc", "entries": {p2s.learned_group_key(r, s, "0" * 64): {} for r in p2.PROD_RECIPES for s in p2.PROD_TRAIN_SEEDS}}
    with pytest.raises(p2.Phase2Error, match="ok="):
        p2._verify_prod_audit_c({"ok": False, "checkpoint_manifest_sha256": "abc", "audit_c_actor_sensitivity": {}}, fake_manifest)
    with pytest.raises(p2.Phase2Error, match="missing"):
        p2._verify_prod_audit_c({"ok": True, "checkpoint_manifest_sha256": "abc", "audit_c_actor_sensitivity": {"fixed_nyc": {}, "map_a_v1": {}, "map_b_v1": {}}}, fake_manifest)

    # 1b. Extended protected inventory covers every existing tools/*.py and test/*.py except the 3 Phase 2 files
    ext = set(p2.extended_protected_paths())
    for folder in ("tools", "test"):
        for py in (p2.REPO / folder).glob("*.py"):
            rel = "{}/{}".format(folder, py.name)
            if rel in ("tools/phase2.py", "tools/phase2_stats.py", "test/test_phase2.py"):
                assert rel not in ext
            else:
                assert rel in ext

    # 1c. Extra provenance record and empty meta.json rejected on smoke training copy
    smoke_train_dir = p2.DEFAULT_PHASE2_ROOT / "smoke" / "train" / "attempt1" / "93ed94a7" / "P2_F1F2_sd" / "seed110000"
    if smoke_train_dir.is_dir():
        tmp_t = p2.DEFAULT_PHASE2_ROOT / "tmp" / "pytest_train_verify_copy"
        if tmp_t.exists():
            shutil.rmtree(tmp_t)
        try:
            shutil.copytree(smoke_train_dir, tmp_t)
            # Clean copy passes
            p2.verify_training_run(
                tmp_t, expected_recipe="P2_F1F2_sd", expected_seed=p2.SMOKE_INIT_SEED,
                expected_sd=True, production=False, expected_episodes=2, expected_eval_count=1,
            )
            # Empty meta.json rejected
            meta_p = tmp_t / "policy.best.pt.meta.json"
            orig_meta = meta_p.read_text(encoding="utf-8")
            meta_p.write_text("{}", encoding="utf-8")
            with pytest.raises(p2.Phase2Error, match="missing required key"):
                p2.verify_training_run(
                    tmp_t, expected_recipe="P2_F1F2_sd", expected_seed=p2.SMOKE_INIT_SEED,
                    expected_sd=True, production=False, expected_episodes=2, expected_eval_count=1,
                )
            meta_p.write_text(orig_meta, encoding="utf-8")
            # Extra provenance record rejected
            prov_p = tmp_t / "policy.clean_provenance.jsonl"
            prov_p.write_text(prov_p.read_text(encoding="utf-8") + json.dumps({"purpose": "extra", "status": "ok"}) + "\n", encoding="utf-8")
            with pytest.raises(p2.Phase2Error, match="provenance counts"):
                p2.verify_training_run(
                    tmp_t, expected_recipe="P2_F1F2_sd", expected_seed=p2.SMOKE_INIT_SEED,
                    expected_sd=True, production=False, expected_episodes=2, expected_eval_count=1,
                )
        finally:
            if tmp_t.exists():
                shutil.rmtree(tmp_t)

    # 2. Retry reason enforcement
    assert p2.require_retry_reason(1, None) is None
    assert p2.require_retry_reason(2, "os_crash") == "os_crash"
    with pytest.raises(p2.Phase2Error, match="retry-reason"):
        p2.require_retry_reason(2, None)
    with pytest.raises(p2.Phase2Error, match="retry-reason"):
        p2.require_retry_reason(2, "bad_cost")

    # 3. Skewed retention case (Delta=3.63 s, p<=0.025, hi_95>10) -> RETAINED per Plan v3 §5.3!
    limits = json.loads(p2.PHASE1_NYC_GATE_LIMITS_PATH.read_text(encoding="utf-8"))
    weights = {"M": 0.7, "L_2f": 0.2, "L_1f": 0.1}
    meta = {i: ("M" if i < 20 else ("L_2f" if i < 28 else "L_1f"), "D{}".format(i)) for i in range(32)}
    seeds = p2.PROD_TRAIN_SEEDS
    denoms = {"collision": 600, "emergency_stop": 600, "emergency_braking": 600,
              "wrong_lane_teleport": 450, "yielding_teleport": 450, "jam_teleport": 450}
    sd_r = {k: [dict(train_seed=k, include_signal_delay=True, scenario_seed=i, stratum=meta[i][0],
                     destination=meta[i][1], sumo_replicate=0, mean_cost=500.0 + (100.0 if i == 0 else 0.0),
                     mean_cost_ts1=500.0, mean_cost_ts2=500.0, stalled_veh_s=1000.0, p90=700.0,
                     bg_delay=50.0, teleports=0.0, unfinished=0.0) for i in meta] for k in seeds}
    off_r = {k: [dict(train_seed=k, include_signal_delay=False, scenario_seed=i, stratum=meta[i][0],
                      destination=meta[i][1], sumo_replicate=0, mean_cost=500.0,
                      mean_cost_ts1=500.0, mean_cost_ts2=500.0, stalled_veh_s=1000.0, p90=700.0,
                      bg_delay=50.0, teleports=0.0, unfinished=0.0) for i in meta] for k in seeds}
    saf = {k: [dict(scenario_seed=i, clean_arrival_rate=1.0, unfinished_rate=0.0, live_conflicting_greens=0,
                    counts={f: 0 for f in ms.EVENT_FAMILIES}, denominators=denoms) for i in meta] for k in seeds}
    r = p2s.evaluate_nyc_retention(sd_r, off_r, saf, saf, limits, weights, seeds, meta, draws=1000, require_p2_replicates=False)
    assert r["cost"]["estimate"] < 10.0 and r["cost"]["p_value"] <= 0.025
    assert r["cost"]["recipe_ci_95"][1] > 10.0  # Skewed upper CI exceeds 10
    assert r["classification"] == p2s.RETENTION_RETAINED

    # 4. CLI flags wired cleanly
    parser = p2.build_parser()
    assert parser.parse_args(["--p2-1a-seal-manifest"]).p2_1a_seal_manifest is True
    assert parser.parse_args(["--p2-4-report"]).p2_4_report is True
    assert parser.parse_args(["--p2-1a-train-pair", "110001", "--attempt", "2", "--retry-reason", "os_crash"]).retry_reason == "os_crash"

    # 5. Incident extractor parses real smoke collisions when present
    smoke_eval = p2.DEFAULT_PHASE2_ROOT / "smoke" / "eval"
    if smoke_eval.is_dir():
        rdirs = sorted(p.parent for p in smoke_eval.glob("*/*/*/*/result.json"))
        incs = p2.extract_incident_records(rdirs, p2.DEFAULT_PHASE2_ROOT)
        assert all(i["kind"] in ("collision", "emergency_stop") for i in incs)
        assert len(incs) >= 3  # Fixed NYC R2 smoke A0t (1) + P2_F1F2_off (2)


def test_preflight_smoke_fast():
    """Run a tiny 10-trial / 100-draw preflight sanity check to verify end-to-end schema."""
    mults = {"M": [2] * 10, "L_2f": [2] * 5, "L_1f": [2, 1]}
    w = {"M": 0.7, "L_2f": 0.2, "L_1f": 0.1}
    res = p2s.run_preflight_simulation(
        {"nyc": mults, "map_a": mults, "map_b": mults},
        {"nyc": w, "map_a": w, "map_b": w},
        trials=10, draws=100,
    )
    assert set(res["null_regimes"]) == {
        "global_null", "h1_partial_null", "h2_partial_null",
        "seed_dominated", "destination_dominated", "heavy_tailed_t3",
    }
    assert len(res["power_regimes"]) == 3
    assert len(res["retention_parity"]) == 2


def test_h2_outcome_precedence_and_campaign_lock():
    limits = json.loads(p2.PHASE1_NYC_GATE_LIMITS_PATH.read_text(encoding="utf-8"))
    weights = {"M": 0.7, "L_2f": 0.2, "L_1f": 0.1}
    meta = {i: ("M" if i < 20 else ("L_2f" if i < 28 else "L_1f"), "D{}".format(i % 10)) for i in range(32)}
    seeds = (110001, 110002, 110003, 110004, 110005)

    def _map_bundle(a0t_gap: float, a3sd_gap: float, extra_arms: bool = True):
        sd_rows, off_rows, saf_sd, saf_off = {}, {}, {}, {}
        for idx, ts in enumerate(seeds):
            sd_rows[ts], off_rows[ts], saf_sd[ts], saf_off[ts] = [], [], [], []
            jitter = (idx - 2) * 0.2
            for sc, (st, dest) in meta.items():
                sd_rows[ts].append({
                    "scenario_seed": sc, "sumo_replicate": 0, "stratum": st, "destination": dest,
                    "train_seed": ts, "include_signal_delay": True, "mean_cost": 500.0 + jitter,
                    "mean_cost_ts1": 500.0, "mean_cost_ts2": 500.0,
                    "stalled_veh_s": 20000.0, "p90": 700.0, "bg_delay": 80.0, "teleports": 0.0, "unfinished": 0.0,
                })
                off_rows[ts].append({
                    "scenario_seed": sc, "sumo_replicate": 0, "stratum": st, "destination": dest,
                    "train_seed": ts, "include_signal_delay": False, "mean_cost": 520.0 + jitter,
                    "mean_cost_ts1": 520.0, "mean_cost_ts2": 520.0,
                    "stalled_veh_s": 20000.0, "p90": 700.0, "bg_delay": 80.0, "teleports": 0.0, "unfinished": 0.0,
                })
                rec = {
                    "scenario_seed": sc,
                    "denominators": {
                        "collision": 375, "emergency_stop": 375, "emergency_braking": 375,
                        "wrong_lane_teleport": 225, "yielding_teleport": 225, "jam_teleport": 225,
                    },
                    "clean_arrival_rate": 0.999, "unfinished_rate": 0.0, "live_conflicting_greens": 0,
                    "counts": {"collision": 0, "emergency_stop": 0, "emergency_braking": 0,
                               "wrong_lane_teleport": 0, "yielding_teleport": 0, "jam_teleport": 0},
                }
                saf_sd[ts].append(rec)
                saf_off[ts].append(rec)
        arms = ("A0t", *p2s.ELIGIBLE_REPLANNERS, p2s.DESCRIPTIVE_MATCHED_SD) if extra_arms else p2s.STAGE1_HEURISTICS
        h_rows = {}
        for arm in arms:
            cost = 500.0 - a0t_gap if arm == "A0t" else (500.0 - a3sd_gap if arm == "A3-sd" else 500.0)
            h_rows[arm] = [{
                "scenario_seed": sc, "sumo_replicate": 0, "stratum": st, "destination": dest,
                "mean_cost": cost, "mean_cost_ts1": cost, "mean_cost_ts2": cost,
                "stalled_veh_s": 20000.0, "p90": 700.0, "bg_delay": 80.0, "teleports": 0.0, "unfinished": 0.0,
            } for sc, (st, dest) in meta.items()]
        return {"sd_rows_by_seed": sd_rows, "off_rows_by_seed": off_rows, "heuristic_rows": h_rows,
                "safety_sd_by_seed": saf_sd, "safety_off_by_seed": saf_off, "controlled": 225}

    # Map A passes cleanly (A0t=-200, A3-sd=0); Map B fails A0t (+5) while passing all replanners (0) -> FAILED_STATIC_SUPERIORITY!
    res = p2s.evaluate_transfer_h2(
        {"map_a_v1": _map_bundle(-200.0, 0.0), "map_b_v1": _map_bundle(+5.0, 0.0)},
        limits, {"map_a_v1": weights, "map_b_v1": weights}, seeds,
        {"map_a_v1": meta, "map_b_v1": meta}, draws=300, require_p2_replicates=False,
    )
    assert res["maps"]["map_a_v1"]["cost_outcome"] == ms.COST_NONINFERIOR
    assert res["maps"]["map_a_v1"]["transfers"] is True
    assert res["maps"]["map_b_v1"]["cost_outcome"] == ms.COST_FAILED_STATIC_SUPERIORITY
    assert res["maps"]["map_b_v1"]["transfers"] is False

    # Campaign lock mutual exclusion inside phase2 tmp
    lock_root = p2.DEFAULT_PHASE2_ROOT / "tmp" / "pytest_lock_check"
    try:
        with p2.campaign_lock(lock_root):
            with pytest.raises(p2.Phase2Error, match="Another Phase 2 campaign"):
                with p2.campaign_lock(lock_root):
                    pass
    finally:
        if lock_root.exists():
            shutil.rmtree(lock_root)
