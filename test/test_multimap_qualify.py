"""Unit and integration tests for Stage MM-3 dynamic qualification (tools/qualify_multimap.py)."""

import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from core.provenance import sha256_file
from tools import multimap_geometry as mg
from tools import multimap_provenance as mp
from tools import multimap_runner as mr
from tools import qualify_multimap as qm
from tools.multimap_protocol import FIXED_NYC_NET_SHA256, SeedGuardError

REPO = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# 1. Causal Attribution Precedence & Onset Tracing (Plan v3 Section 5.3)
# --------------------------------------------------------------------------
class TestCausalAttribution:
    def test_identical_route_reinstalls_and_rejected_commands_ignored(self):
        log = [
            {"time": 10.0, "vehicle_id": "v1", "old_route": ["e1", "e2"], "new_route": ["e1", "e2"], "accepted": True},
            {"time": 12.0, "vehicle_id": "v1", "old_route": ["e1", "e2"], "new_route": ["e1", "e3"], "accepted": False},
            {"time": 15.0, "vehicle_id": "v1", "old_route": ["e1", "e2"], "new_route": ["e1", "e3"], "accepted": True},
        ]
        cleaned = qm.filter_non_identical_route_changes(log)
        assert len(cleaned) == 1
        assert cleaned[0]["time"] == 15.0
        assert cleaned[0]["new_route"] == ["e1", "e3"]

    def test_wrong_lane_onset_traced_back_300s_to_route_change(self):
        # Vehicle enters wrong lane at t=120 after a route change at t=105; teleports at t=420 (300s later).
        traces = {
            "v1": [
                {"time": 100, "lane": "e1_0", "edge": "e1", "speed": 10.0, "next_edge": "e_right", "downstream_full": False},
                {"time": 115, "lane": "e1_0", "edge": "e1", "speed": 8.0, "next_edge": "e_right", "downstream_full": False},
                {"time": 120, "lane": "e1_0", "edge": "e1", "speed": 4.0, "next_edge": "e_left", "downstream_full": False},
                {"time": 125, "lane": "e1_0", "edge": "e1", "speed": 0.0, "next_edge": "e_left", "downstream_full": False},
                {"time": 420, "lane": "e1_0", "edge": "e1", "speed": 0.0, "next_edge": "e_left", "downstream_full": False},
            ]
        }
        lane_out = {"e1_0": {"e_right", "e_straight"}, "e1_1": {"e_left"}}
        ev = {"event_type": "wrong_lane_teleport", "scenario_seed": 60200, "time": 420.0, "edge": "e1", "vehicle_id": "v1"}
        onset = qm.trace_event_onset(ev, traces, lane_out_edges=lane_out)
        assert onset["onset_time"] == 120.0

        # Route change was at t=105 (15s before onset=120, even though 315s before teleport=420!).
        rc_log = [
            {"time": 105.0, "vehicle_id": "v1", "old_route": ["e1", "e_right"], "new_route": ["e1", "e_left"], "accepted": True},
        ]
        verdict = qm.attribute_event(ev, arm="A3", load_level="D4", fr_event_keys=set(), route_change_log=rc_log, onset_info=onset)
        assert verdict["classification"] == "CONTROLLER"
        assert verdict["blocks_approval"] is False
        assert verdict["onset_time"] == 120.0

    def test_identical_reinstall_does_not_mask_as_controller(self):
        ev = {"event_type": "wrong_lane_teleport", "scenario_seed": 60200, "time": 420.0, "edge": "e1", "vehicle_id": "v1"}
        onset = {"onset_time": 120.0, "instigator_id": "v1", "downstream_full_at_onset": False}
        # Only an identical reinstall occurred within 30 s.
        rc_log = [
            {"time": 110.0, "vehicle_id": "v1", "old_route": ["e1", "e_left"], "new_route": ["e1", "e_left"], "accepted": True},
        ]
        verdict = qm.attribute_event(ev, arm="A3", load_level="D4", fr_event_keys=set(), route_change_log=rc_log, onset_info=onset)
        assert verdict["classification"] == "UNEXPLAINED"
        assert verdict["blocks_approval"] is True

    def test_collision_traced_to_upstream_hard_braking_instigator(self):
        traces = {
            "lead_instigator": [
                {"time": 200, "lane": "e1_1", "edge": "e1", "speed": 12.0},
                {"time": 201, "lane": "e1_1", "edge": "e1", "speed": 6.0},  # Decel 6.0 > 4.6 m/s^2!
                {"time": 205, "lane": "e1_1", "edge": "e1", "speed": 2.0},
            ],
            "collider": [
                {"time": 200, "lane": "e1_1", "edge": "e1", "speed": 12.0},
                {"time": 204, "lane": "e1_1", "edge": "e1", "speed": 12.0},
                {"time": 205, "lane": "e1_1", "edge": "e1", "speed": 0.0},
            ],
            "victim": [
                {"time": 200, "lane": "e1_1", "edge": "e1", "speed": 10.0},
                {"time": 205, "lane": "e1_1", "edge": "e1", "speed": 1.0},
            ],
        }
        ev = {
            "event_type": "collision", "scenario_seed": 60201, "time": 205.0,
            "edge": "e1", "lane": "e1_1", "collider": "collider", "victim": "victim", "vehicle_id": "collider",
        }
        onset = qm.trace_event_onset(ev, traces)
        assert onset["instigator_id"] == "lead_instigator"
        assert onset["onset_time"] == 201.0

        rc_log = [
            {"time": 195.0, "vehicle_id": "lead_instigator", "old_route": ["e1", "e2"], "new_route": ["e1", "e3"], "accepted": True},
        ]
        verdict = qm.attribute_event(ev, arm="A4*", load_level="D4", fr_event_keys=set(), route_change_log=rc_log, onset_info=onset)
        assert verdict["classification"] == "CONTROLLER"
        assert verdict["instigator_id"] == "lead_instigator"

    def test_fr_event_on_light_load_is_map_defect(self):
        ev = {"event_type": "wrong_lane_teleport", "scenario_seed": 60020, "time": 350.0, "edge": "A_1", "vehicle_id": "v9"}
        onset = {"onset_time": 50.0, "instigator_id": "v9", "downstream_full_at_onset": False}
        fr_keys = {qm.event_match_key(60020, "wrong_lane_teleport", "A_1")}
        verdict = qm.attribute_event(ev, arm="A3", load_level="D2", fr_event_keys=fr_keys, route_change_log=[], onset_info=onset)
        assert verdict["classification"] == "MAP"
        assert verdict["blocks_approval"] is True

    def test_heavy_jam_with_full_downstream_is_overload(self):
        ev = {"event_type": "jam_teleport", "scenario_seed": 60205, "time": 800.0, "edge": "C_2", "vehicle_id": "v4"}
        onset = {"onset_time": 500.0, "instigator_id": "v4", "downstream_full_at_onset": True}
        verdict = qm.attribute_event(ev, arm="FR-time", load_level="D4", fr_event_keys=set(), route_change_log=[], onset_info=onset)
        assert verdict["classification"] == "OVERLOAD"
        assert verdict["blocks_approval"] is False

    def test_fr_replay_reproduction_triggers_unexplained_not_auto_map(self):
        ev = {"event_type": "wrong_lane_teleport", "scenario_seed": 60205, "time": 500.0, "edge": "C_2", "vehicle_id": "v7"}
        onset = {"onset_time": 200.0, "instigator_id": "v7", "downstream_full_at_onset": False}
        verdict = qm.attribute_event(
            ev, arm="A3", load_level="D4", fr_event_keys=set(), route_change_log=[],
            onset_info=onset, fr_replay_reproduced=True)
        assert verdict["classification"] == "UNEXPLAINED"
        assert verdict["blocks_approval"] is True
        assert verdict["fr_replay_reproduced"] is True

    def test_conflicting_green_is_always_map(self):
        ev = {"event_type": "conflicting_green", "scenario_seed": 60205, "time": 42.0, "edge": "tls", "vehicle_id": ""}
        verdict = qm.attribute_event(ev, arm="A3", load_level="D4", fr_event_keys=set(), route_change_log=[], onset_info={})
        assert verdict["classification"] == "MAP"
        assert verdict["blocks_approval"] is True

    def test_heavy_yielding_teleport_overload_vs_unexplained(self):
        ev = {"event_type": "yielding_teleport", "scenario_seed": 60205, "time": 800.0, "edge": "C_2", "vehicle_id": "v4"}
        # Verified downstream-full on heavy load -> OVERLOAD.
        v_ov = qm.attribute_event(
            ev, arm="FR-time", load_level="D5", fr_event_keys=set(), route_change_log=[],
            onset_info={"onset_time": 500.0, "instigator_id": "v4", "downstream_full_at_onset": True})
        assert v_ov["classification"] == "OVERLOAD"
        assert v_ov["blocks_approval"] is False

        # Free downstream on heavy load -> UNEXPLAINED (blocks approval!).
        v_un = qm.attribute_event(
            ev, arm="FR-time", load_level="D5", fr_event_keys=set(), route_change_log=[],
            onset_info={"onset_time": 500.0, "instigator_id": "v4", "downstream_full_at_onset": False})
        assert v_un["classification"] == "UNEXPLAINED"
        assert v_un["blocks_approval"] is True

    def test_d3_fr_events_stay_map_under_frozen_plan(self):
        # Frozen Plan v3 Section 5.3: ALL FR-len/FR-time events on D0-D3 are MAP (no unauthorized exemptions).
        onset = {"onset_time": 303.0, "instigator_id": "228", "downstream_full_at_onset": True}
        for arm in ("FR-len", "FR-time"):
            for et in ("yielding_teleport", "jam_teleport", "wrong_lane_teleport", "collision", "emergency_stop"):
                ev = {"event_type": et, "scenario_seed": 80032, "time": 603.0,
                      "edge": "C_E1_E1H5toE1H4", "vehicle_id": "228"}
                verdict = qm.attribute_event(
                    ev, arm=arm, load_level="D3", fr_event_keys=set(), route_change_log=[], onset_info=onset)
                assert verdict["classification"] == "MAP", (arm, et)
                assert verdict["blocks_approval"] is True

    def test_collision_without_route_change_stays_unexplained(self):
        ev = {"event_type": "collision", "scenario_seed": 60243, "time": 671.0, "edge": ":V4H2_4",
              "collider": "366", "victim": "195", "vehicle_id": "366"}
        onset = {"onset_time": 671.0, "instigator_id": "366", "downstream_full_at_onset": False}
        # Disappearing in FR-replay(departure) alone WITHOUT a <=30s route change MUST remain UNEXPLAINED!
        v_un = qm.attribute_event(
            ev, arm="A4-G2", load_level="D5", fr_event_keys=set(), route_change_log=[], onset_info=onset,
            fr_replay_reproduced=False, fr_replay_reproduced_departure=False, fr_replay_reproduced_recorded=True)
        assert v_un["classification"] == "UNEXPLAINED"
        assert v_un["blocks_approval"] is True

        # Static FR collision on heavy load -> NEVER OVERLOAD, stays UNEXPLAINED!
        v_fr = qm.attribute_event(
            ev, arm="FR-time", load_level="D5", fr_event_keys=set(), route_change_log=[],
            onset_info={"onset_time": 671.0, "instigator_id": "366", "downstream_full_at_onset": True},
            fr_replay_reproduced_departure=False)
        assert v_fr["classification"] == "UNEXPLAINED"
        assert v_fr["blocks_approval"] is True

    def test_classify_network_overlap_requires_affirmative_pre_onset_obstruction_and_zero_collisions(self):
        # 1. Affirmative cross-axis spillback: conflicting junction vehicle held p0 BEFORE green onset (collisions=0).
        hist_cross = [
            {"time": 100 + k, "speed": 0.0 if k >= 2 else 1.5, "storage_m": 120.0,
             "signal": "G" if k < 5 else "r", "leader_on_path": False, "leader_gap_m": None,
             "foe_halted_in_junction": (k >= 2)}
            for k in range(20)
        ]
        ov_cross = {
            "time": 119,
            "links": ["L1", "L2"],
            "vehicles": ["v0", "v1"],
            "passages": [
                {"vehicle": "v0", "entered": 100, "green_onset": 90, "signal": "r", "link": "L1", "history": hist_cross},
                {"vehicle": "v1", "entered": 118, "green_onset": 115, "signal": "G", "link": "L2",
                 "history": [{"time": 118, "speed": 6.0, "storage_m": 100.0, "signal": "G", "leader_on_path": False, "leader_gap_m": None},
                             {"time": 119, "speed": 7.0, "storage_m": 100.0, "signal": "G", "leader_on_path": False, "leader_gap_m": None}]},
            ],
        }
        cls_cross, _ = qm.classify_network_overlap(ov_cross, collisions=0)
        assert cls_cross == "confirmed_spillback"

        # 1b. Same overlap WITHOUT affirmative foe_halted_in_junction MUST NOT pass as confirmed_spillback!
        ov_no_foe = json.loads(json.dumps(ov_cross))
        for s in ov_no_foe["passages"][0]["history"]:
            s["foe_halted_in_junction"] = False
        cls_no_foe, _ = qm.classify_network_overlap(ov_no_foe, collisions=0)
        assert cls_no_foe != "confirmed_spillback"

        # 1c. Any overlap in a run with collisions > 0 MUST NOT pass as confirmed_spillback!
        cls_col, _ = qm.classify_network_overlap(ov_cross, collisions=1)
        assert cls_col != "confirmed_spillback"

        # 2. Downstream-full creeping spillback: held on path with storage < 7.5 m BEFORE green onset (t < 210),
        #    even if storage creeps to 8.2 m after green onset.
        hist_creep = [
            {"time": 200 + k, "speed": 0.4 if k < 12 else 1.2, "storage_m": 3.0 if k < 12 else 8.2,
             "signal": "G" if k < 4 else "r", "leader_on_path": True, "leader_gap_m": 1.0,
             "foe_halted_in_junction": False}
            for k in range(14)
        ]
        ov_creep = {
            "time": 213,
            "links": ["L1", "L2"],
            "vehicles": ["v0", "v1"],
            "passages": [
                {"vehicle": "v0", "entered": 200, "green_onset": 180, "signal": "r", "link": "L1", "history": hist_creep},
                {"vehicle": "v1", "entered": 211, "green_onset": 210, "signal": "G", "link": "L2",
                 "history": [{"time": 211, "speed": 5.0, "storage_m": 8.2, "signal": "G", "leader_on_path": True, "leader_gap_m": 5.0}]},
            ],
        }
        cls_creep, _ = qm.classify_network_overlap(ov_creep, collisions=0)
        assert cls_creep == "confirmed_spillback"

        # 2b. Missing green_onset MUST return unclassified!
        ov_no_onset = json.loads(json.dumps(ov_creep))
        ov_no_onset["passages"][1]["green_onset"] = None
        cls_no_onset, _ = qm.classify_network_overlap(ov_no_onset, collisions=0)
        assert cls_no_onset == "unclassified"

        # 3. Genuine clearance failure: moving freely at 8 m/s (hist_len=5), open downstream -> MUST stay free_downstream!
        hist_real = [
            {"time": 300 + k, "speed": 8.0, "storage_m": 110.0, "signal": "y" if k < 2 else "r",
             "leader_on_path": False, "leader_gap_m": None, "foe_halted_in_junction": False}
            for k in range(5)
        ]
        ov_real = {
            "time": 304,
            "links": ["L1", "L2"],
            "vehicles": ["v0", "v1"],
            "passages": [
                {"vehicle": "v0", "entered": 300, "green_onset": 280, "signal": "r", "link": "L1", "history": hist_real},
                {"vehicle": "v1", "entered": 304, "green_onset": 303, "signal": "G", "link": "L2",
                 "history": [{"time": 304, "speed": 7.5, "storage_m": 110.0, "signal": "G", "leader_on_path": False, "leader_gap_m": None}]},
            ],
        }
        cls_real, _ = qm.classify_network_overlap(ov_real, collisions=0)
        assert cls_real == "free_downstream"

    def test_arm_label_and_teleport_lane_parsing(self, tmp_path):
        assert qm.arm_label("A4*", False, None, "F1F2") == "A4*-F1F2"
        assert qm.arm_label("A4*", True, None, "F1F2F3") == "A4*-F1F2F3-sd"
        assert qm.arm_label("A3", False, None, None) == "A3"

        err_file = tmp_path / "sumo.error.log"
        err_file.write_text(
            "Warning: Teleporting vehicle '228'; waited too long (yield), lane='C_E1_E1H5toE1H4_0', time=603.00.\n"
            "Warning: Teleporting vehicle '446'; waited too long (wrong lane), lane='A_V2_V2H3toV2H4_1', time=873.00.\n",
            encoding="utf-8",
        )
        parsed = qm.parse_error_log_events(err_file)
        assert len(parsed["teleport_lanes"]) == 2
        assert parsed["teleport_lanes"][0]["edge"] == "C_E1_E1H5toE1H4"
        assert parsed["teleport_lanes"][0]["reason"] == "yield"
        assert parsed["teleport_lanes"][1]["edge"] == "A_V2_V2H3toV2H4"
        assert parsed["teleport_lanes"][1]["reason"] == "wrong_lane"


# --------------------------------------------------------------------------
# 2. Scenario-Clustered Bootstrap Safety Limits (Plan v3 Section 5.4)
# --------------------------------------------------------------------------
class TestBootstrapSafetyLimits:
    def _make_record(self, cell, seed, arm, stratum, counts, ctrl=450, total=600):
        return {
            "load_cell": cell,
            "scenario_seed": seed,
            "arm": arm,
            "arm_label": arm,
            "stratum": stratum,
            "counts": {f: counts.get(f, 0) for f in qm.EVENT_FAMILIES},
            "denominators": {
                f: (ctrl if f in qm.CONTROLLED_EVENT_FAMILIES else total) for f in qm.EVENT_FAMILIES
            },
        }

    def test_bootstrap_limits_deterministic_and_zero_event_rule(self):
        records = []
        for i in range(20):
            stratum = "M" if i < 10 else ("L_2f" if i < 15 else "L_1f")
            # Positive events on emergency_braking and wrong_lane_teleport; strictly zero on collision.
            records.append(self._make_record(
                "R2", 100010 + i, "A3", stratum,
                {"emergency_braking": 2 if i % 2 == 0 else 0, "wrong_lane_teleport": 1 if i == 0 else 0}))
            records.append(self._make_record(
                "R2", 100010 + i, "A4*-F1F2", stratum,
                {"emergency_braking": 1 if i % 3 == 0 else 0}))

        lim1 = qm.compute_scenario_clustered_limits(records, bootstrap_draws=2000, rng_seed=42)
        lim2 = qm.compute_scenario_clustered_limits(records, bootstrap_draws=2000, rng_seed=42)
        assert lim1 == lim2

        fams = lim1["cells"]["R2"]["families"]
        assert fams["collision"]["zero_event_rule"] is True
        assert fams["collision"]["inspection_required_if_nonzero"] is True
        assert fams["collision"]["limit_per_1k"] == qm.ZERO_EVENT_ISOLATED_LIMIT_PER_1K
        assert fams["collision"]["denominator_kind"] == "total_routed"

        assert fams["emergency_braking"]["zero_event_rule"] is False
        assert fams["emergency_braking"]["limit_per_1k"] == pytest.approx(
            1.25 * fams["emergency_braking"]["boot_upper_95_per_1k"], rel=1e-5)
        assert fams["wrong_lane_teleport"]["denominator_kind"] == "controlled"
        assert "A3" in fams["emergency_braking"]["per_arm"]

    def test_equal_safety_bar_and_fr_hard_zero(self):
        records = [
            self._make_record("I3", 100200 + i, "A3", None, {"jam_teleport": 1 if i < 4 else 0}, ctrl=1200, total=1350)
            for i in range(10)
        ]
        limits = qm.compute_scenario_clustered_limits(records, bootstrap_draws=1000, rng_seed=7)

        # Replanner with 1 isolated collision in 13,500 trips (0.074/1k <= 0.1/1k): passes numeric bar BUT flags inspection!
        obs_rep = [self._make_record("I3", 60200 + i, "A3", None, {"collision": 1 if i == 0 else 0}, ctrl=1200, total=1350)
                   for i in range(10)]
        chk_rep = qm.check_against_nyc_limits(obs_rep, limits, "I3", is_fixed_route=False)
        assert chk_rep["ok"] is True
        assert chk_rep["families"]["collision"]["needs_inspection"] is True
        assert len(chk_rep["inspections"]) == 1

        # Fixed-route control with 1 collision MUST FAIL hard zero!
        chk_fr = qm.check_against_nyc_limits(obs_rep, limits, "I3", is_fixed_route=True)
        assert chk_fr["ok"] is False
        assert chk_fr["families"]["collision"]["ok"] is False


# --------------------------------------------------------------------------
# 3. Live-ETA (lane-group-3) Hard Sanity & Calibration Stats
# --------------------------------------------------------------------------
class TestLiveETASanityAndCalibration:
    @pytest.mark.parametrize("letter", ["A", "B"])
    def test_live_eta_finite_positive_monotone_on_published_maps(self, letter):
        res = qm.check_live_eta_sanity(mr.repo_path(qm.MAP_SPECS[letter]["net"]))
        assert res["ok"] is True, res["problems"]
        assert res["modes"]["base"]["edges_checked"] > 100
        assert res["modes"]["sd"]["monotone_checks"] > 1000

    def test_spearman_and_calibration_stats(self):
        pairs = [
            {"from_edge": "e1", "to_edge": "e2", "pred_s": 10.0, "actual_s": 11.0},
            {"from_edge": "e1", "to_edge": "e3", "pred_s": 20.0, "actual_s": 22.0},
            {"from_edge": "e4", "to_edge": "e5", "pred_s": 30.0, "actual_s": 33.0},
            {"from_edge": "e4", "to_edge": "e6", "pred_s": 40.0, "actual_s": 44.0},
        ]
        st = qm._calibration_stats(pairs)
        assert st["n"] == 4
        assert st["spearman"] == pytest.approx(1.0)
        assert st["ols_slope"] == pytest.approx(1.1)
        assert st["mean_bias_s"] == pytest.approx(-2.5)
        assert st["ranking_accuracy"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# 4. Disk Headroom Guard & SVG Heat Map Renderer
# --------------------------------------------------------------------------
class TestUtilitiesAndHeatmap:
    def test_disk_headroom_guard_trips_when_insufficient(self, tmp_path):
        with pytest.raises(qm.QualificationError, match="Disk headroom guard tripped"):
            qm.check_disk_headroom(tmp_path, projected_raw_bytes=10 ** 18)

    def test_heatmap_svg_valid_xml_with_all_edges_and_escaped_title(self):
        net_path = mr.repo_path(qm.MAP_SPECS["A"]["net"])
        built = mg.BuiltNet(Path(net_path).read_bytes())
        ext_edges = sorted({lid.rsplit("_", 1)[0] for lid in built.lanes if not lid.startswith(":")})
        stats = {eid: {"speed_ratio": 0.72, "peak_queue": 3} for eid in ext_edges}
        # Title intentionally includes '&', '<', '>' to prevent regression of malformed SVG XML (B14).
        svg = qm.render_heatmap_svg(net_path, stats, "Map A — D4/D5 Speed & Queue <Heat> Map")
        root = ET.fromstring(svg)
        polylines = list(root.iter("{http://www.w3.org/2000/svg}polyline"))
        assert len(polylines) == len(ext_edges)

    def test_bootstrap_pooled_limits_invariant_to_per_arm_label_splits(self):
        # Independent RNG streams ensure renaming/splitting per-arm labels never perturbs pooled limits (B10).
        def _rec(seed, arm, ev):
            return {
                "load_cell": "I3", "scenario_seed": seed, "arm": arm, "arm_label": arm, "stratum": None,
                "counts": {f: (ev if f == "jam_teleport" else 0) for f in qm.EVENT_FAMILIES},
                "denominators": {f: 1000 for f in qm.EVENT_FAMILIES},
            }
        merged = [_rec(100200 + i, "A4*", i % 3) for i in range(10)] + [_rec(100200 + i, "A4*", (i + 1) % 3) for i in range(10)]
        split = [_rec(100200 + i, "A4*-F1F2", i % 3) for i in range(10)] + [_rec(100200 + i, "A4*-F1F2F3", (i + 1) % 3) for i in range(10)]
        lim_m = qm.compute_scenario_clustered_limits(merged, bootstrap_draws=1000, rng_seed=99)
        lim_s = qm.compute_scenario_clustered_limits(split, bootstrap_draws=1000, rng_seed=99)
        for fam in qm.EVENT_FAMILIES:
            assert lim_m["cells"]["I3"]["families"][fam]["limit_per_1k"] == lim_s["cells"]["I3"]["families"][fam]["limit_per_1k"]

    def test_extract_run_events_uses_exact_integer_unfinished_not_fraction(self, tmp_path):
        # Regression for B3: result.json "unfinished" is a fraction (e.g. 0.25); int(0.25) would truncate to 0!
        run_dir = tmp_path / "run_b3"
        run_dir.mkdir()
        (run_dir / mp.RESULT).write_text(json.dumps({
            "run_id": "run_b3",
            "scenario_seed": 60010,
            "spec": {
                "arm": "A3", "scenario_seed": 60010, "load_cell": "D1",
                "time_to_teleport": -1, "include_signal_delay": False,
                "checkpoint": None, "finalist": None,
            },
            "unfinished": 0.25,
            "controller_metrics": {"replay_misses": 3},
            "trajectory_hash": "a" * 64,
            "event_hash": "b" * 64,
        }), encoding="utf-8")
        Path(qm.run_artifact_paths(run_dir)["ledger"]).write_text(json.dumps({
            "totals": {"controlled": 4, "background": 0},
            "trips": [
                {"vehicle_id": "0", "vehicle_class": "controlled", "outcome": "ARRIVED_CLEAN"},
                {"vehicle_id": "1", "vehicle_class": "controlled", "outcome": "ARRIVED_AFTER_TELEPORT"},
                {"vehicle_id": "2", "vehicle_class": "controlled", "outcome": "UNFINISHED"},
                {"vehicle_id": "3", "vehicle_class": "controlled", "outcome": "NEVER_INSERTED"},
            ],
        }), encoding="utf-8")
        (run_dir / mp.MONITOR).write_text(json.dumps({
            "live_conflicting_greens": {"count": 0},
            "step_hard_braking_events": [],
            "route_change_log": [],
        }), encoding="utf-8")
        (run_dir / mp.COLLISIONS).write_text("<collisions/>\n", encoding="utf-8")
        (run_dir / "sumo.error.log").write_text("", encoding="utf-8")

        ev = qm.extract_run_events(run_dir)
        assert ev["unfinished"] == 2
        assert ev["unfinished_fraction"] == pytest.approx(0.25)
        assert ev["replay_misses"] == 3

    def test_blocking_outcome_rejects_zero_control_recovery_and_short_block(self):
        # Regression for B9: zero control recovery vehicles MUST fail (never return 1.0!).
        base_ctrl = {
            "requested_vehicles": 40, "inserted_vehicles": 40, "blocker_stopped_steps": 0,
            "collisions": 0, "teleports": 0, "unfinished": 0,
            "overlaps_free": 0, "overlaps_unclassified": 0, "recovery_vehicles": 0,
        }
        base_obs = dict(base_ctrl, blocker_stopped_steps=180, recovery_vehicles=0)
        ok, ratio = qm._evaluate_blocking_outcome(True, base_ctrl, base_obs)
        assert ok is False
        assert ratio == 0.0

        # Valid control (20) + valid obstructed (18, 90%) -> passes.
        ok2, ratio2 = qm._evaluate_blocking_outcome(
            True, dict(base_ctrl, recovery_vehicles=20), dict(base_obs, recovery_vehicles=18))
        assert ok2 is True
        assert ratio2 == pytest.approx(0.9)

        # Blocker failed to stay stopped (>= 50 s) -> fails!
        ok3, _ = qm._evaluate_blocking_outcome(
            True, dict(base_ctrl, recovery_vehicles=20),
            dict(base_obs, recovery_vehicles=20, blocker_stopped_steps=10))
        assert ok3 is False

        # Insertion deficit -> fails!
        ok4, _ = qm._evaluate_blocking_outcome(
            True, dict(base_ctrl, recovery_vehicles=20, inserted_vehicles=39),
            dict(base_obs, recovery_vehicles=20))
        assert ok4 is False

    def test_q10_rejects_red_signal_even_when_rem_gt_80m_and_q5_movement_level_isolation(self):
        # Regression for B11 (strict green_ahead) and B5 (unrelated halted junction vehicle must NOT suppress Q5).
        built = mg.BuiltNet(Path(mr.repo_path(qm.MAP_SPECS["A"]["net"])).read_bytes())
        # Pick a signalized link on a long straight arterial edge (>180 m) and a non-conflicting link at same junction.
        cand_lk = next(
            lk for lk in built.links.values()
            if lk.tl is not None and not lk.id.from_edge.startswith(":")
            and built.lanes["{}_{}".format(*lk.id[:2])].length > 150.0
            and qm._edge_class(lk.id.from_edge) == "A"
        )
        from_lane = "{}_{}".format(*cand_lk.id[:2])
        from_len = built.lanes[from_lane].length

        # Find a non-conflicting link at the SAME junction (with an internal lane) to test B5 isolation.
        zones = qm._build_conflict_zones(built)
        non_conf = next(
            lk for lk in built.links.values()
            if lk.junction == cand_lk.junction and lk.id != cand_lk.id and lk.inner
            and (cand_lk.id, lk.id) not in zones and (lk.id, cand_lk.id) not in zones
        )
        non_conf_inner = non_conf.inner[0].id

        class _FakeSim:
            def __init__(self):
                self.t = 0
            def getTime(self): return float(self.t)
            def getDeltaT(self): return 1.0
            def getPendingVehicles(self): return []
            def getStartingTeleportIDList(self): return []
            def getEndingTeleportIDList(self): return []

        class _FakeTL:
            def __init__(self, states):
                self.states = states
            def getRedYellowGreenState(self, tl):
                return self.states[tl]

        class _FakeVeh:
            def __init__(self, data):
                self.data = data
            def getIDList(self): return list(self.data.keys())
            def getLaneID(self, v): return self.data[v]["lane"]
            def getLanePosition(self, v): return self.data[v]["pos"]
            def getSpeed(self, v): return self.data[v]["speed"]
            def getAcceleration(self, v): return 0.0
            def getLeader(self, v, dist=0.0): return None
            def getRoute(self, v): return self.data[v]["route"]
            def getRouteIndex(self, v): return 0
            def getBestLanes(self, v): return []

        class _FakeTraci:
            def __init__(self, states, vdata):
                self.simulation = _FakeSim()
                self.trafficlight = _FakeTL(states)
                self.vehicle = _FakeVeh(vdata)

        # Case 1 (B11): Vehicle at pos=50 m (rem > 100 m > 80 m!), signal ahead is RED ('r') -> MUST NOT sample!
        all_red = {tl: "r" * len(phases[0][1]) for tl, (_, phases) in built.programs.items()}
        ft_red = _FakeTraci(all_red, {
            "v_cruise": {"lane": from_lane, "pos": 50.0, "speed": 13.0,
                         "route": [cand_lk.id.from_edge, cand_lk.id.to_edge]},
        })
        obs_red = qm.QualifyStepObserver(ft_red, built, sample_freeflow=True)
        ft_red.simulation.t = 1
        obs_red.observe_step()
        assert len(obs_red.freeflow_samples["A"]) == 0

        # Flip only cand_lk's signal to 'G' -> now MUST sample!
        s_list = list(all_red[cand_lk.tl])
        s_list[cand_lk.signal] = "G"
        one_green = dict(all_red, **{cand_lk.tl: "".join(s_list)})
        ft_red.trafficlight.states = one_green
        ft_red.simulation.t = 2
        obs_red.observe_step()
        assert len(obs_red.freeflow_samples["A"]) == 1

        # Case 2 (B5): v_stall stopped at green stop line while an UNRELATED vehicle is halted on non_conf_inner
        # at the SAME junction -> MUST STILL trigger Q5 blocked_green after 11 s!
        ft_q5 = _FakeTraci(one_green, {
            "v_stall": {"lane": from_lane, "pos": from_len - 2.0, "speed": 0.0,
                        "route": [cand_lk.id.from_edge, cand_lk.id.to_edge]},
            "v_unrelated": {"lane": non_conf_inner, "pos": 1.0, "speed": 0.0,
                            "route": [non_conf.id.from_edge, non_conf.id.to_edge]},
        })
        obs_q5 = qm.QualifyStepObserver(ft_q5, built, sample_freeflow=False)
        for step in range(1, 13):
            ft_q5.simulation.t = step
            obs_q5.observe_step()
        assert len(obs_q5.blocked_green_events) == 1
        assert obs_q5.blocked_green_events[0]["onset_time"] == 1.0

        # Case 3 (Blocker 1 / B5): 1->2 fan-out onset trace uses getBestLanes selected lane (166m free)
        # even when an alternative receiving lane from the same source lane is full, and keeps conflict_blocked separate.
        fan_src = next(
            (sl, lks) for sl, lks in obs_q5.links_from_lane.items()
            if len({lk.id.to_edge for lk in lks}) == 1 and len(lks) >= 2
            and built.lanes["{}_{}".format(*lks[0].id[2:])].length > 50.0
        )
        src_lane, fan_lks = fan_src
        src_edge = src_lane.rsplit("_", 1)[0]
        dst_edge = fan_lks[0].id.to_edge
        sel_rec_lane = "{}_{}".format(*fan_lks[0].id[2:])
        alt_rec_lane = "{}_{}".format(*fan_lks[1].id[2:])
        src_lane_idx = int(src_lane.rsplit("_", 1)[1])

        class _FakeVehFan(_FakeVeh):
            def getBestLanes(self, v):
                if v == "v_fan":
                    rows = [("", 0.0, 0.0, 0, True, ()) for _ in range(src_lane_idx + 1)]
                    rows[src_lane_idx] = (src_lane, 100.0, 0.0, 0, True, (src_lane, sel_rec_lane))
                    return rows
                return []

        ft_fan = _FakeTraci(one_green, {
            "v_fan": {"lane": src_lane, "pos": 10.0, "speed": 0.0, "route": [src_edge, dst_edge]},
            # Blocker fills alt_rec_lane near entry (storage < 5 m), while sel_rec_lane is completely empty!
            "v_alt_full": {"lane": alt_rec_lane, "pos": 6.0, "speed": 0.0, "route": [dst_edge]},
        })
        ft_fan.vehicle = _FakeVehFan(ft_fan.vehicle.data)
        obs_fan = qm.QualifyStepObserver(ft_fan, built, record_traces=True, trace_vehicle_ids=["v_fan"])
        ft_fan.simulation.t = 1
        obs_fan.observe_step()
        assert len(obs_fan.vehicle_traces["v_fan"]) == 1
        assert obs_fan.vehicle_traces["v_fan"][0]["downstream_full"] is False
        assert obs_fan.vehicle_traces["v_fan"][0]["conflict_blocked"] is False

        # Case 3b (B5): When getBestLanes returns NO continuation, one full alternative lane MUST NOT
        # claim receiving-edge saturation while another candidate receiving lane is free!
        ft_fan_no_bl = _FakeTraci(one_green, {
            "v_fan": {"lane": src_lane, "pos": 10.0, "speed": 0.0, "route": [src_edge, dst_edge]},
            "v_alt_full": {"lane": alt_rec_lane, "pos": 6.0, "speed": 0.0, "route": [dst_edge]},
        })
        obs_no_bl = qm.QualifyStepObserver(ft_fan_no_bl, built, record_traces=True, trace_vehicle_ids=["v_fan"])
        ft_fan_no_bl.simulation.t = 1
        obs_no_bl.observe_step()
        assert obs_no_bl.vehicle_traces["v_fan"][0]["downstream_full"] is False

        # Case 3c (B5): Internal-lane leader inside junction with FREE receiving lane (>100m) MUST NOT
        # set downstream_full=True in onset trace!
        inner_lk = next(lk for lk in built.links.values() if lk.inner and built.lanes["{}_{}".format(*lk.id[2:])].length > 50.0)
        in_lane = inner_lk.inner[0].id

        class _FakeVehInner(_FakeVeh):
            def getLeader(self, v, dist=0.0):
                if v == "v_in":
                    return ("v_in_ldr", 2.0)
                return None

        ft_in = _FakeTraci(one_green, {
            "v_in": {"lane": in_lane, "pos": 1.0, "speed": 0.0, "route": [inner_lk.id.from_edge, inner_lk.id.to_edge]},
            "v_in_ldr": {"lane": in_lane, "pos": 8.0, "speed": 0.0, "route": [inner_lk.id.from_edge, inner_lk.id.to_edge]},
        })
        ft_in.vehicle = _FakeVehInner(ft_in.vehicle.data)
        obs_in = qm.QualifyStepObserver(ft_in, built, record_traces=True, trace_vehicle_ids=["v_in"])
        ft_in.simulation.t = 1
        obs_in.observe_step()
        assert obs_in.vehicle_traces["v_in"][0]["downstream_full"] is False
        assert obs_in.vehicle_traces["v_in"][0]["conflict_blocked"] is True

    def test_q20_retains_all_unresolved_overlaps_and_unclassified_stays_unexplained(self):
        # Regression for Blocker 2 (B6/B7): >20 unresolved overlaps must NOT be truncated,
        # and unclassified overlaps remain UNEXPLAINED (not auto-MAP) until inspected.
        built = mg.BuiltNet(Path(mr.repo_path(qm.MAP_SPECS["A"]["net"])).read_bytes())
        obs = qm.QualifyStepObserver(None, built)
        # Synthesize 25 overlaps with missing green_onset -> all 25 unclassified.
        for k in range(25):
            obs.overlaps.append({
                "time": 100 + k,
                "links": ["L1", "L2"],
                "vehicles": ["v0", "v1"],
                "passages": [
                    {"vehicle": "v0", "entered": 95 + k, "green_onset": None, "signal": "r", "link": "L1", "history": []},
                    {"vehicle": "v1", "entered": 100 + k, "green_onset": None, "signal": "G", "link": "L2", "history": []},
                ],
            })
        fin = obs.finalize(collision_count=0)
        assert fin["q20_overlaps"]["unclassified"] == 25
        assert len(fin["q20_overlaps"]["unresolved"]) == 25
        assert len(fin["q20_overlaps"]["examples"]) == 20

        # Unclassified overlap on heavy load -> UNEXPLAINED (blocks approval, NOT MAP, and NOT CONTROLLER
        # even when a valid non-identical route change occurred <= 30 s before onset!).
        rc_recent = [
            {"time": 395.0, "vehicle_id": "v0", "old_route": ["e1", "e2"], "new_route": ["e1", "e3"], "accepted": True},
        ]
        v_uncl = qm.attribute_event(
            {"event_type": "conflict_zone_overlap_unclassified", "scenario_seed": 60237, "time": 403.0, "edge": "L1", "vehicle_id": "v0"},
            arm="A3", load_level="D5", fr_event_keys=set(), route_change_log=rc_recent,
            onset_info={"onset_time": 400.0, "instigator_id": "v0", "downstream_full_at_onset": True},
        )
        assert v_uncl["classification"] == "UNEXPLAINED"
        assert v_uncl["blocks_approval"] is True

        # Free-downstream overlap -> confirmed MAP fault.
        v_free = qm.attribute_event(
            {"event_type": "conflict_zone_overlap_free_downstream", "scenario_seed": 60237, "time": 403.0, "edge": "L1", "vehicle_id": "v0"},
            arm="A3", load_level="D5", fr_event_keys=set(), route_change_log=[], onset_info={},
        )
        assert v_free["classification"] == "MAP"
        assert v_free["blocks_approval"] is True


# --------------------------------------------------------------------------
# 5. Live libsumo Integration: Bit-Exact Observer, Q8 Transition, Bad-Junction Trigger, NYC Unreachable Drop
# --------------------------------------------------------------------------
class TestLiveIntegration:
    def test_observer_bit_exact_against_official_multimap_runner(self, tmp_path):
        # Run a tiny D1 scenario on Map A via official multimap_runner.py, then replay with QualifyStepObserver
        # and verify bit-exact trajectory_hash + event_hash!
        out_root = tmp_path / "runs_multimap_test"
        out_root.mkdir()
        spec = mr.MultimapRunSpec(
            arm="FR-time", scenario_seed=60010, net=qm.MAP_SPECS["A"]["net"],
            pattern=3, controlled=20, background=0, spawn_interval=10.0, horizon=1200,
            time_to_teleport=300, purpose="gate_d0_d3", map_key="map_a_v1",
            stage="mm3_test", load_cell="D1",
        )
        run_dir = out_root / spec.run_key().run_id()
        res = mr.run_in_subprocess(spec, run_dir, output_root=out_root)
        mp.validate_multimap_run(run_dir, spec.expected())
        rec = qm.reconcile_demand_for_qualification(
            run_dir, mr.repo_path(spec.net), spec.controlled, spec.background,
            allow_nyc_unreachable_bg=False, root=out_root)
        assert rec["nyc_proven_unreachable_bg_drops"] == 0
        assert rec["repeated_edge_routes"] == 0

        obs = qm.run_worker_subprocess("observe", {
            "spec": spec.to_dict(),
            "output_root": str(out_root),
            "map_letter": "A",
            "expected_trajectory_hash": res["trajectory_hash"],
            "expected_event_hash": res["event_hash"],
            "sample_freeflow": True,
            "record_traces": True,
            "collect_live_eta": True,
        }, output_root=out_root)
        assert obs["observer_bit_exact"] is True
        assert obs["trajectory_hash"] == res["trajectory_hash"]
        assert obs["event_hash"] == res["event_hash"]
        assert len(obs["q8_traversed_links"]) > 20
        assert obs["q20_overlaps"]["free_downstream"] == 0
        assert obs["q20_overlaps"]["unclassified"] == 0
        assert len(obs["live_eta_pairs"]["base"]) > 0
        assert len(obs["live_eta_pairs"]["sd"]) > 0

    def test_nyc_unreachable_bg_drop_allowed_only_on_fixed_nyc_and_rejects_reachable_drop(self, tmp_path):
        # Run 1 light Fixed NYC scenario using nyc_gate_ref seed 100999; check reconciliation works and
        # tampering a reachable trip into unrouted is rejected!
        out_root = tmp_path / "runs_nyc_test"
        out_root.mkdir()
        spec = mr.MultimapRunSpec(
            arm="A3", scenario_seed=100999, net=qm.FIXED_NYC_NET,
            pattern=3, controlled=30, background=40, spawn_interval=1.0, horizon=1200,
            time_to_teleport=300, purpose="nyc_gate_ref", map_key=None,
            stage="mm3_test", load_cell="I1",
        )
        run_dir = out_root / spec.run_key().run_id()
        mr.run_in_subprocess(spec, run_dir, output_root=out_root)
        mp.validate_multimap_run(run_dir, spec.expected())
        rep = qm.reconcile_demand_for_qualification(
            run_dir, mr.repo_path(spec.net), spec.controlled, spec.background,
            allow_nyc_unreachable_bg=True, root=out_root)
        assert rep["controlled"] == 30
        assert rep["background"] == 40
        assert rep["nyc_proven_unreachable_bg_drops"] >= 0

        # Non-integer counts must be rejected.
        with pytest.raises(mp.MultimapValidationError):
            qm.reconcile_demand_for_qualification(
                run_dir, mr.repo_path(spec.net), True, 40, allow_nyc_unreachable_bg=True, root=out_root)

        # Tamper a routed (therefore reachable!) background trip in demand_manifest.json to routed=False -> MUST RAISE!
        man_path = run_dir / "demand_manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        for trip in man["trips"]:
            if trip["vehicle_class"] == "background" and trip["routed"]:
                trip["routed"] = False
                trip["drop_reason"] = "dropped_by_duarouter"
                break
        # Recompute manifest_sha256 so DemandManifest.load succeeds and reachability check catches it!
        body = {k: v for k, v in man.items() if k != "manifest_sha256"}
        man["manifest_sha256"] = qm.sha256_bytes(
            json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        man_path.write_text(json.dumps(man), encoding="utf-8")
        with pytest.raises(mp.MultimapValidationError, match="REACHABLE"):
            qm.reconcile_demand_for_qualification(
                run_dir, mr.repo_path(spec.net), spec.controlled, spec.background,
                allow_nyc_unreachable_bg=True, root=out_root)

    def test_bad_junction_conflicting_greens_triggers_q19_and_map_attribution(self, tmp_path):
        # Take Map A net, corrupt one traffic light phase to all 'G' (conflicting greens!), run multimap_runner,
        # and verify Q19 live_conflicting_greens > 0 triggers MAP classification!
        out_root = tmp_path / "runs_bad_junc"
        out_root.mkdir()
        bad_net = tmp_path / "bad_map_a.net.xml"
        tree = ET.parse(mr.repo_path(qm.MAP_SPECS["A"]["net"]))
        root = tree.getroot()
        tl = root.find("tlLogic")
        assert tl is not None
        first_phase = tl.find("phase")
        assert first_phase is not None
        first_phase.set("state", "G" * len(first_phase.get("state")))
        tree.write(bad_net, encoding="utf-8", xml_declaration=True)

        spec = mr.MultimapRunSpec(
            arm="FR-len", scenario_seed=60015, net=str(bad_net),
            pattern=3, controlled=10, background=0, spawn_interval=10.0, horizon=200,
            time_to_teleport=300, purpose="gate_d0_d3", map_key="map_a_v1",
            stage="mm3_bad_test", load_cell="D1",
        )
        run_dir = out_root / spec.run_key().run_id()
        mr.run_in_subprocess(spec, run_dir, output_root=out_root)
        ev = qm.extract_run_events(run_dir)
        assert ev["live_conflicting_greens"] > 0
        verdict = qm.attribute_event(
            {"event_type": "conflicting_green", "scenario_seed": 60015, "time": 0.0, "edge": "tls"},
            arm="FR-len", load_level="D1", fr_event_keys=set(), route_change_log=[], onset_info={},
        )
        assert verdict["classification"] == "MAP"
        assert verdict["blocks_approval"] is True


# --------------------------------------------------------------------------
# 6. Stage-2 Publication & Manifest Verification (Plan v3 Section 7.4)
# --------------------------------------------------------------------------
class TestStage2ManifestPublication:
    def _setup_fake_repo(self, tmp_path):
        """Copy Stage-1 published configurations/multimap into a temp repo and craft valid Stage-2 inputs."""
        fake_repo = tmp_path / "repo"
        pub = fake_repo / "configurations" / "multimap"
        pub.mkdir(parents=True)
        for p in (REPO / "configurations" / "multimap").iterdir():
            if p.is_file() and (
                p.name.startswith("map_a_arterial_grid.") or p.name.startswith("map_b_river_bridges.")
            ) and not p.name.endswith(".qualification_report.json") and not p.name.endswith(".heatmap.svg"):
                shutil.copy2(p, pub / p.name)

        staging = tmp_path / "inputs"
        staging.mkdir()
        mm05 = staging / "prototype_report.json"
        mm05.write_text('{"pass": true}\n', encoding="utf-8")
        mm05_sha = sha256_file(mm05)

        nyc_cells = {}
        for cell in (*qm.P2_RUNGS, *qm.P3_CELLS):
            n_scen = 40 if cell in qm.P2_RUNGS else 30
            nyc_cells[cell] = {
                "scenarios": n_scen,
                "families": {
                    f: {
                        "scenarios": n_scen,
                        "total_events": 0,
                        "total_denominator": 100000,
                        "limit_per_1k": 0.1,
                        "point_rate_per_1k": 0.0,
                        "boot_upper_95_per_1k": 0.0,
                        "zero_event_rule": True,
                        "inspection_required_if_nonzero": True,
                        "denominator_kind": "controlled" if f in qm.CONTROLLED_EVENT_FAMILIES else "total_routed",
                    }
                    for f in qm.EVENT_FAMILIES
                },
            }
        nyc_path = staging / "nyc_gate_limits.json"
        nyc_path.write_text(qm.json_dumps_strict({
            "schema_version": 1,
            "bootstrap_draws": 10000,
            "total_runs": 4250,
            "multiplier": 1.25,
            "zero_event_isolated_limit_per_1k": 0.1,
            "nyc_net_sha256": FIXED_NYC_NET_SHA256,
            "cells": nyc_cells,
        }), encoding="utf-8")
        nyc_sha = sha256_file(nyc_path)

        hm_a = staging / "a.svg"
        hm_b = staging / "b.svg"
        hm_a.write_text("<svg/>", encoding="utf-8")
        hm_b.write_text("<svg/>", encoding="utf-8")

        def _make_q_ok(letter):
            q = {"Q{}".format(i): {"ok": True} for i in range(1, 21)}
            q["Q1"] = {"ok": True, "d0_d3_collisions": 0, "total_official_collisions": 0}
            q["Q2"] = {"ok": True, "d0_d3_emergency_stops": 0, "d0_d3_hard_braking": 0,
                       "d4_d5_emergency_stops": 0, "d4_d5_hard_braking": 0}
            q["Q3"] = {"ok": True, "d1_d3_wrong_lane_teleports": 0, "d1_d3_yielding_teleports": 0,
                       "d1_d3_unwaived_yielding_teleports": 0}
            q["Q4"] = {"ok": True, "d1_d3_jam_teleports": 0, "d4_d5_jam_teleports": 0}
            q["Q5"] = {"ok": True, "d1_d3_events": 0, "total_observed_events": 0}
            q["Q6"] = {"ok": True, "d1_d3_events": 0, "total_observed_events": 0}
            q["Q7"] = {"ok": True, "d1_d3_tp_off_unfinished": 0, "d4_d5_tp_off_unfinished": 0}
            q["Q10"] = {
                "ok": True,
                "by_class": {
                    cls: {"d1_samples": 250, "d1_mean_speed_mps": 9.4, "probe_samples": 0, "probe_mean_speed_mps": None,
                          "samples": 250, "posted_speed_mps": 10.0, "mean_speed_mps": 9.4, "ratio_to_posted": 0.94, "ok": True}
                    for cls in qm.MAP_SPECS[letter]["road_classes"]
                },
                "supplemental_probe": {"used": False, "probed_classes": [], "sumo_command": None, "ok": True,
                                       "collisions": 0, "overlaps_free": 0, "overlaps_unclassified": 0},
            }
            q["Q13"] = {"ok": True, "validated_runs": 724}
            q["Q14"] = {"ok": True, "reconciled_runs": 724, "drops": 0, "strict_duarouter_warnings": 0}
            q["Q15"] = {"ok": True, "observer_bit_exact": True, "determinism_pairs": [{"identical_hashes": True}]}
            q["Q18"] = {"ok": True, "repeated_edge_routes": 0}
            q["Q19"] = {"ok": True, "live_conflicting_greens": 0}
            q["Q20"] = {"ok": True, "free_downstream": 0, "unclassified": 0, "confirmed_spillback": 0}
            return q

        qm_sha = sha256_file(qm.__file__)

        def _make_blk(letter):
            names = (
                ("full_arterial_downstream_AxA", "full_right_receiving_lane_AxC", "full_left_receiving_lane_AxC",
                 "opposing_left_queues_AxA", "two_lane_C_bend_at_capacity", "diverter_dual_flows")
                if letter == "A" else
                ("XB_far_bank_backpressure", "XN_far_bank_backpressure", "two_lane_BY_bend_at_capacity",
                 "upstream_spillback_T2_BY_west_tp_off", "opposing_left_queues_X5B")
            )
            return {
                "ok": True,
                "scenarios": [{
                    "name": nm, "ok": True,
                    "control": {
                        "requested_vehicles": 20, "inserted_vehicles": 20, "blocker_stopped_steps": 0,
                        "collisions": 0, "teleports": 0, "unfinished": 0,
                        "overlaps_free": 0, "overlaps_unclassified": 0, "recovery_vehicles": 15,
                    },
                    "obstructed": None,
                } for nm in names],
            }

        def _make_d0(letter):
            n_lk = qm.MAP_SPECS[letter]["expected_links"]
            return {
                "q8_ok": True, "q9_ok": True,
                "expected_links": n_lk, "traversed_links": n_lk, "missing_links": [],
                "q9_checked": n_lk, "q9_failures": [],
                "collisions": 0,
                "q5_blocked_green": 0, "q6_junction_standing": 0,
                "q20_free_downstream": 0, "q20_unclassified": 0,
            }

        ok_tw = {
            "network_qualified": True,
            "load_qualified_all_cells": True,
            "fr_d0_d3_hard_zero_safety_ok": True,
            "load_qualification": {
                "D3 (vs NYC I1)": {"load_qualified": True, "qualified_replanners": ["A3"]},
                "D4 (vs NYC I2)": {"load_qualified": True, "qualified_replanners": ["A3"]},
                "D5 (vs NYC R0)": {"load_qualified": True, "qualified_replanners": ["A3"]},
            },
            "unresolved_inspections_count": 0,
            "unresolved_inspections": [],
        }
        ok_nyc_cmp = {
            "ok": True,
            "cells": {
                "D3 (vs NYC I1)": {"A3": {"ok": True, "inspections": []}},
                "D4 (vs NYC I2)": {"A3": {"ok": True, "inspections": []}},
                "D5 (vs NYC R0)": {"A3": {"ok": True, "inspections": []}},
            },
        }
        ok_d6_runs = [
            {"arm": arm_k, "load_factor": lf, "time_to_teleport": tp, "seed": s,
             "collisions": 0, "emergency_stops": 0, "hard_braking": 0,
             "blocked_green_events": 0, "junction_standing_events": 0,
             "live_conflicting_greens": 0, "overlaps_free": 0, "overlaps_unclassified": 0,
             "unfinished": 0, "teleported_vehicles_count": 0, "arrived_after_teleport": 0,
             "teleport_reasons": {},
             "crossings": {
                 ck: {"recovered": True, "recovery_censored": False, "final_approach_queue": 0}
                 for ck in qm.MAP_B_CROSSING_EDGES
             }}
            for lf in (0.9, 1.2)
            for arm_k in ("FR-enforced", "A3", "A4*-F1F2")
            for tp in (300, -1)
            for s in range(80400, 80405)
        ]
        ok_d6 = {
            "ok": True, "replanner_ok": True, "all_arms_zero_collisions": True,
            "map_defects": 0, "infra_defects_all_arms": 0, "replanner_safety_defects": 0,
            "overlaps_unclassified_total": 0,
            "runs_count": 60,
            "by_arm": {
                arm_k: {"runs": 20, "collisions": 0, "emergency_stops": 0, "hard_braking": 0,
                        "blocked_green_events": 0, "junction_standing_events": 0,
                        "live_conflicting_greens": 0, "overlaps_free": 0, "overlaps_unclassified": 0,
                        "unfinished": 0, "teleports_total": 0}
                for arm_k in ("FR-enforced", "A3", "A4*-F1F2")
            },
            "runs": ok_d6_runs,
        }
        rep_a = staging / "rep_a.json"
        rep_b = staging / "rep_b.json"
        rep_a.write_text(qm.json_dumps_strict({
            "qualified": True,
            "official_runs_count": 724,
            "net_sha256": sha256_file(pub / "map_a_arterial_grid.net.xml"),
            "nyc_gate_limits_sha256": nyc_sha,
            "mm05_prototype_report_sha256": mm05_sha,
            "qualify_multimap_sha256": qm_sha,
            "heatmap_svg_sha256": sha256_file(hm_a),
            "checks": _make_q_ok("A"),
            "d0": _make_d0("A"),
            "d6": None,
            "blocking_suite": _make_blk("A"),
            "live_eta": {"hard_sanity": {"ok": True, "problems": []}},
            "nyc_comparison": ok_nyc_cmp,
            "three_way_qualification": ok_tw,
            "attribution": {"total_events": 0, "counts_by_class": {}, "map_defects_count": 0, "unexplained_count": 0, "events": []},
        }), encoding="utf-8")
        rep_b.write_text(qm.json_dumps_strict({
            "qualified": True,
            "official_runs_count": 724,
            "net_sha256": sha256_file(pub / "map_b_river_bridges.net.xml"),
            "nyc_gate_limits_sha256": nyc_sha,
            "mm05_prototype_report_sha256": mm05_sha,
            "qualify_multimap_sha256": qm_sha,
            "heatmap_svg_sha256": sha256_file(hm_b),
            "checks": _make_q_ok("B"),
            "d0": _make_d0("B"),
            "d6": ok_d6,
            "blocking_suite": _make_blk("B"),
            "live_eta": {"hard_sanity": {"ok": True, "problems": []}},
            "nyc_comparison": ok_nyc_cmp,
            "three_way_qualification": ok_tw,
            "attribution": {"total_events": 0, "counts_by_class": {}, "map_defects_count": 0, "unexplained_count": 0, "events": []},
        }), encoding="utf-8")
        return fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05

    def test_stage2_publish_and_verify_roundtrip(self, tmp_path):
        fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05 = self._setup_fake_repo(tmp_path)
        files = qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        tx = qm.bmn.Transaction(fake_repo)
        with tx.lock():
            tx.publish(files)

        manifest_path = fake_repo / "configurations" / "multimap" / "map_manifest.json"
        loaded = qm.verify_map_manifest(manifest_path, repo_root=fake_repo)
        assert loaded["qualified"] is True
        assert set(loaded["stage1"]) == {"map_a_v1", "map_b_v1"}

        # Tampering heatmap SVG must fail verification!
        (fake_repo / "configurations" / "multimap" / "map_a_arterial_grid.heatmap.svg").write_text(
            "<svg>tampered</svg>", encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="hash/size mismatch"):
            qm.verify_map_manifest(manifest_path, repo_root=fake_repo)

    def test_stage2_rejects_incomplete_stage1_bindings_and_malformed_svg(self, tmp_path):
        fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05 = self._setup_fake_repo(tmp_path)
        files = qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        tx = qm.bmn.Transaction(fake_repo)
        with tx.lock():
            tx.publish(files)

        manifest_path = fake_repo / "configurations" / "multimap" / "map_manifest.json"
        mobj = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Drop offsets.json from Stage-1 binding -> verify_map_manifest MUST reject incomplete Stage-1 set (B13)!
        del mobj["stage1"]["map_a_v1"]["files"]["map_a_arterial_grid.offsets.json"]
        manifest_path.write_text(qm.json_dumps_strict(mobj), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="incomplete or unexpected"):
            qm.verify_map_manifest(manifest_path, repo_root=fake_repo)

        # Malformed XML in heatmap SVG (e.g. unescaped '&') MUST be rejected at Stage-2 publish AND verify (B14)!
        hm_a.write_text("<svg><text>Speed & Queue</text></svg>", encoding="utf-8")
        rep_a_obj = json.loads(rep_a.read_text(encoding="utf-8"))
        rep_a_obj["heatmap_svg_sha256"] = sha256_file(hm_a)
        rep_a.write_text(qm.json_dumps_strict(rep_a_obj), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="malformed XML"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

        # Also verify verify_map_manifest itself rejects malformed SVG even if hashes are updated to match!
        pub_hm_a = fake_repo / "configurations" / "multimap" / "map_a_arterial_grid.heatmap.svg"
        bad_svg = b"<svg><text>Speed & Queue</text></svg>"
        # Restore offsets.json binding first so only SVG XML is broken.
        hm_a.write_text("<svg/>", encoding="utf-8")
        rep_a_obj["heatmap_svg_sha256"] = sha256_file(hm_a)
        rep_a.write_text(qm.json_dumps_strict(rep_a_obj), encoding="utf-8")
        files_clean = qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        with tx.lock():
            tx.publish(files_clean)
        pub_hm_a.write_bytes(bad_svg)
        mobj_bad_svg = json.loads(manifest_path.read_text(encoding="utf-8"))
        mobj_bad_svg["stage2"]["map_a_arterial_grid.heatmap.svg"] = {
            "sha256": qm.sha256_bytes(bad_svg), "bytes": len(bad_svg),
        }
        manifest_path.write_text(qm.json_dumps_strict(mobj_bad_svg), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="malformed XML"):
            qm.verify_map_manifest(manifest_path, repo_root=fake_repo)

        # Tampering qualify_multimap_sha256 MUST fail manifest verification (B13)!
        with tx.lock():
            tx.publish(files_clean)
        mobj_qsha = json.loads(manifest_path.read_text(encoding="utf-8"))
        mobj_qsha["qualify_multimap_sha256"] = "0" * 64
        manifest_path.write_text(qm.json_dumps_strict(mobj_qsha), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="qualify_multimap_sha256"):
            qm.verify_map_manifest(manifest_path, repo_root=fake_repo)

    def test_stage2_rejects_unqualified_or_nonbool_or_unexplained(self, tmp_path):
        fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05 = self._setup_fake_repo(tmp_path)
        # Non-bool qualified=1 must be rejected!
        obj = json.loads(rep_a.read_text(encoding="utf-8"))
        obj["qualified"] = 1
        rep_a.write_text(qm.json_dumps_strict(obj), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="not qualified"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

        # Unexplained event > 0 must be rejected!
        obj["qualified"] = True
        obj["attribution"]["unexplained_count"] = 1
        rep_a.write_text(qm.json_dumps_strict(obj), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="UNEXPLAINED"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

        # Missing Q20 check must be rejected!
        obj["attribution"]["unexplained_count"] = 0
        del obj["checks"]["Q20"]
        rep_a.write_text(qm.json_dumps_strict(obj), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="Q1-Q20"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

    def test_stage2_rejects_contradictory_underlying_evidence(self, tmp_path):
        # Regression for Blocker 6 (B13): flipping summary flags while retaining adverse underlying records
        # MUST be rejected by BOTH build_stage2_files AND verify_map_manifest!
        fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05 = self._setup_fake_repo(tmp_path)

        # 1. Summary says map_defects_count=0, unexplained_count=0, but events contains a MAP event!
        obj_a = json.loads(rep_a.read_text(encoding="utf-8"))
        obj_a["attribution"]["events"] = [{"classification": "MAP", "blocks_approval": True}]
        obj_a["attribution"]["total_events"] = 1
        rep_a.write_text(qm.json_dumps_strict(obj_a), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="MAP"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

        # 2. Map B D6 summary says ok=True, but underlying d6.runs has a collision!
        obj_a["attribution"]["events"] = []
        obj_a["attribution"]["total_events"] = 0
        rep_a.write_text(qm.json_dumps_strict(obj_a), encoding="utf-8")
        obj_b = json.loads(rep_b.read_text(encoding="utf-8"))
        orig_d6_runs = json.loads(json.dumps(obj_b["d6"]["runs"]))
        orig_nyc_cells = json.loads(json.dumps(obj_b["nyc_comparison"]["cells"]))
        obj_b["d6"]["runs"][0]["collisions"] = 1
        rep_b.write_text(qm.json_dumps_strict(obj_b), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="D6"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

        # 3. Unresolved NYC inspection inside nyc_comparison.cells -> rejected!
        obj_b["d6"]["runs"] = json.loads(json.dumps(orig_d6_runs))
        obj_b["nyc_comparison"]["cells"]["D5 (vs NYC R0)"]["FR-len"] = {"ok": False, "inspections": ["wrong_lane: 40"]}
        rep_b.write_text(qm.json_dumps_strict(obj_b), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="inspections"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

        # 4. Q10 supplemental probe collision -> rejected!
        obj_b["nyc_comparison"]["cells"] = json.loads(json.dumps(orig_nyc_cells))
        obj_b["checks"]["Q10"]["supplemental_probe"] = {"used": True, "probed_classes": ["XB"], "sumo_command": ["sumo"], "ok": True, "collisions": 1, "overlaps_free": 0, "overlaps_unclassified": 0}
        rep_b.write_text(qm.json_dumps_strict(obj_b), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="supplemental_probe"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

        # 5. Also verify verify_map_manifest itself rejects published contradictory evidence even when hashes match!
        obj_b["checks"]["Q10"]["supplemental_probe"] = {"used": False, "probed_classes": [], "sumo_command": None, "ok": True, "collisions": 0, "overlaps_free": 0, "overlaps_unclassified": 0}
        rep_b.write_text(qm.json_dumps_strict(obj_b), encoding="utf-8")
        files_ok = qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        tx = qm.bmn.Transaction(fake_repo)
        with tx.lock():
            tx.publish(files_ok)
        # Tamper published Map B report with a D6 collision + update its manifest hash -> MUST still fail verify!
        pub_rep_b = fake_repo / "configurations" / "multimap" / "map_b_river_bridges.qualification_report.json"
        obj_b["d6"]["runs"][0]["collisions"] = 1
        bad_b_bytes = (qm.json_dumps_strict(obj_b) + "\n").encode("utf-8")
        pub_rep_b.write_bytes(bad_b_bytes)
        manifest_path = fake_repo / "configurations" / "multimap" / "map_manifest.json"
        mobj = json.loads(manifest_path.read_text(encoding="utf-8"))
        mobj["stage2"]["map_b_river_bridges.qualification_report.json"] = {
            "sha256": qm.sha256_bytes(bad_b_bytes), "bytes": len(bad_b_bytes),
        }
        manifest_path.write_text(qm.json_dumps_strict(mobj), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="D6"):
            qm.verify_map_manifest(manifest_path, repo_root=fake_repo)

        # 6. Additional B13 contradictions: D6 A3 emergency_stop, failed D5 load cell, missing D5 cell,
        #    failed A3 in nyc_comparison, Q10 false ratio, missing D0 link, missing Q10 probe,
        #    empty Q15 pairs, Live-ETA problems, omitted D6 runs, missing D6 safety key, D6 by_arm contradiction.
        obj_b["d6"]["runs"] = json.loads(json.dumps(orig_d6_runs))
        rep_b.write_text(qm.json_dumps_strict(obj_b), encoding="utf-8")
        base_b = json.loads(rep_b.read_text(encoding="utf-8"))
        a3_idx = next(i for i, r in enumerate(base_b["d6"]["runs"]) if r["arm"] == "A3")
        contradictions = [
            ("D6", lambda d: d["d6"]["runs"][a3_idx].__setitem__("emergency_stops", 1)),
            ("load_qualification", lambda d: d["three_way_qualification"]["load_qualification"]["D5 (vs NYC R0)"].__setitem__("load_qualified", False)),
            ("load_qualification incomplete", lambda d: d["three_way_qualification"]["load_qualification"].pop("D5 (vs NYC R0)")),
            ("nyc_comparison failed", lambda d: d["nyc_comparison"]["cells"]["D5 (vs NYC R0)"]["A3"].__setitem__("ok", False)),
            ("Q10 class XB", lambda d: d["checks"]["Q10"]["by_class"]["XB"].__setitem__("ratio_to_posted", 0.99)),
            ("D0", lambda d: d["d0"].__setitem__("missing_links", ["e1_0->e2_0"])),
            ("supplemental_probe", lambda d: (
                d["checks"]["Q10"]["by_class"]["XB"].__setitem__("probe_samples", 50),
                d["checks"]["Q10"]["by_class"]["XB"].__setitem__("samples", 300),
            )),
            ("Q15", lambda d: d["checks"]["Q15"].__setitem__("determinism_pairs", [])),
            ("live_eta", lambda d: d["live_eta"]["hard_sanity"].__setitem__("problems", ["non-monotone"])),
            ("mismatched runs_count", lambda d: d["d6"].__setitem__("runs", d["d6"]["runs"][:51])),
            ("missing or invalid nonnegative safety evidence", lambda d: d["d6"]["runs"][0].pop("emergency_stops")),
            ("contradicts underlying runs", lambda d: d["d6"]["by_arm"]["A3"].__setitem__("emergency_stops", 1)),
            ("not a mapping", lambda d: d["nyc_comparison"]["cells"].__setitem__("D5 (vs NYC R0)", None)),
            ("missing mean speed", lambda d: d["checks"]["Q10"]["by_class"]["XB"].__setitem__("d1_mean_speed_mps", None)),
            ("contradicts d1/probe means", lambda d: (
                d["checks"]["Q10"]["by_class"]["XB"].update(
                    d1_samples=0, d1_mean_speed_mps=None, probe_samples=250, probe_mean_speed_mps=5.0,
                    samples=250, mean_speed_mps=9.4, ratio_to_posted=0.94),
                d["checks"]["Q10"]["supplemental_probe"].update(used=True, probed_classes=["XB"], sumo_command=["sumo"]),
            )),
            ("nonnegative safety evidence", lambda d: (
                d["d6"]["runs"][a3_idx].__setitem__("collisions", 1),
                d["d6"]["runs"][a3_idx + 1].__setitem__("collisions", -1),
            )),
            ("mismatched runs_count", lambda d: d["d6"].__setitem__("runs_count", 60.5)),
            ("contradicts underlying runs", lambda d: d["d6"]["by_arm"]["A3"].__setitem__("collisions", 0.5)),
        ]
        for pattern, mutator in contradictions:
            mut = json.loads(json.dumps(base_b))
            mutator(mut)
            rep_b.write_text(qm.json_dumps_strict(mut), encoding="utf-8")
            with pytest.raises(qm.QualificationError, match=pattern):
                qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

    def test_stage2_rejects_symlink_manifest(self, tmp_path):
        fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05 = self._setup_fake_repo(tmp_path)
        files = qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        tx = qm.bmn.Transaction(fake_repo)
        with tx.lock():
            tx.publish(files)
        manifest_path = fake_repo / "configurations" / "multimap" / "map_manifest.json"
        target = tmp_path / "real_manifest.json"
        shutil.move(str(manifest_path), str(target))
        os.symlink(target, manifest_path)
        with pytest.raises(qm.QualificationError, match="Missing or invalid"):
            qm.verify_map_manifest(manifest_path, repo_root=fake_repo)

    def test_checkpoint2_waivers_narrow_scope_and_rejects_out_of_scope(self, tmp_path):
        # Verify Checkpoint 2 amendment allows ONLY the exact 5 user-approved items and strictly rejects
        # any D0-D3 collision/FR-time defect, conflicting_green, D6 replanner defect, or forged amendment!
        assert qm.checkpoint2_event_waiver(
            "B", {"load_cell": "D3", "arm": "FR-len", "event_type": "yielding_teleport",
                  "edge": "C_E1_E1H5toE1H4", "classification": "MAP"},
            tp_off_unfinished=0, matched_fr_time_events=0,
        ) == "item1_map_b_d3_fr_len_xn"
        # Same event with tp_off_unfinished > 0 or on FR-time MUST NOT be waived!
        assert qm.checkpoint2_event_waiver(
            "B", {"load_cell": "D3", "arm": "FR-len", "event_type": "yielding_teleport",
                  "edge": "C_E1_E1H5toE1H4", "classification": "MAP"},
            tp_off_unfinished=1, matched_fr_time_events=0,
        ) is None
        assert qm.checkpoint2_event_waiver(
            "B", {"load_cell": "D3", "arm": "FR-time", "event_type": "yielding_teleport",
                  "edge": "C_E1_E1H5toE1H4", "classification": "MAP"},
            tp_off_unfinished=0, matched_fr_time_events=0,
        ) is None
        # Conflicting green or D1 collision is NEVER waived!
        assert qm.checkpoint2_event_waiver(
            "A", {"load_cell": "D5", "arm": "A3", "event_type": "conflicting_green", "classification": "MAP"},
        ) is None
        assert qm.checkpoint2_event_waiver(
            "A", {"load_cell": "D1", "arm": "A3", "event_type": "collision",
                  "classification": "UNEXPLAINED", "fr_replay_reproduced_departure": False},
        ) is None
        # Replanner inspection is NEVER waived; heavy static FR wrong-lane inspection IS waived.
        assert qm.checkpoint2_inspection_waived("A", "D5 (vs NYC R0)", "FR-len", "wrong_lane_teleport: 95") is True
        assert qm.checkpoint2_inspection_waived("A", "D5 (vs NYC R0)", "A3", "collision: 1") is False

        # Round-trip publish/verify with valid Checkpoint 2 amendment + reject forged amendment or D6 A3 collision.
        fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05 = self._setup_fake_repo(tmp_path)
        for p_rep, letter in ((rep_a, "A"), (rep_b, "B")):
            d = json.loads(p_rep.read_text(encoding="utf-8"))
            d["checkpoint2_amendment"] = qm.CHECKPOINT2_AMENDMENT
            d["checks"]["Q7"]["d1_d3_tp_off_unfinished"] = 0
            d["checks"]["Q20"]["d0_d3_free_downstream"] = 0
            d["checks"]["Q20"]["d0_d3_unclassified"] = 0
            d["three_way_qualification"]["waived_inspections"] = []
            d["three_way_qualification"]["unwaived_inspections"] = []
            d["three_way_qualification"]["unwaived_inspections_count"] = 0
            d["attribution"]["unwaived_blocking_count"] = 0
            d["attribution"]["waived_by_counts"] = {}
            if letter == "B":
                d["d6"]["checkpoint2_ok"] = True
                d["d6"]["all_arms_live_conflicting_greens"] = 0
                d["d6"]["replanner_overlaps_defects"] = 0
                d["d6"]["replanner_unfinished"] = 0
            p_rep.write_text(qm.json_dumps_strict(d), encoding="utf-8")

        files = qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        tx = qm.bmn.Transaction(fake_repo)
        with tx.lock():
            tx.publish(files)
        m = qm.verify_map_manifest(fake_repo / "configurations" / "multimap" / "map_manifest.json", repo_root=fake_repo)
        assert m["checkpoint2_amendment"] == qm.CHECKPOINT2_AMENDMENT

        # Forged Checkpoint 2 amendment MUST be rejected!
        d_bad = json.loads(rep_a.read_text(encoding="utf-8"))
        d_bad["checkpoint2_amendment"] = dict(qm.CHECKPOINT2_AMENDMENT, approved_date="2099-01-01")
        rep_a.write_text(qm.json_dumps_strict(d_bad), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="checkpoint2_amendment"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)

    def test_stage2_hardened_validators_b1_to_b5(self, tmp_path):
        """Regression tests for Astra final-SHIP validator hardening B1-B5 (both publish and verify paths)."""
        fake_repo, nyc_path, rep_a, rep_b, hm_a, hm_b, mm05 = self._setup_fake_repo(tmp_path)
        for p_rep, letter in ((rep_a, "A"), (rep_b, "B")):
            d = json.loads(p_rep.read_text(encoding="utf-8"))
            d["checkpoint2_amendment"] = qm.CHECKPOINT2_AMENDMENT
            d["checks"]["Q20"]["d0_d3_free_downstream"] = 0
            d["checks"]["Q20"]["d0_d3_unclassified"] = 0
            d["three_way_qualification"]["waived_inspections"] = []
            d["three_way_qualification"]["unwaived_inspections"] = []
            d["three_way_qualification"]["unwaived_inspections_count"] = 0
            d["attribution"]["unwaived_blocking_count"] = 0
            d["attribution"]["waived_by_counts"] = {}
            if letter == "B":
                d["d6"]["checkpoint2_ok"] = True
                d["d6"]["all_arms_live_conflicting_greens"] = 0
                d["d6"]["replanner_overlaps_defects"] = 0
                d["d6"]["replanner_unfinished"] = 0
            p_rep.write_text(qm.json_dumps_strict(d), encoding="utf-8")

        base_a = json.loads(rep_a.read_text(encoding="utf-8"))
        base_b = json.loads(rep_b.read_text(encoding="utf-8"))
        base_nyc = json.loads(nyc_path.read_text(encoding="utf-8"))

        # Helper to publish clean files, then tamper a published Stage-2 file + update its manifest hash
        # to prove verify_map_manifest independently enforces B1-B5 even with matching hashes.
        clean_files = qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        tx = qm.bmn.Transaction(fake_repo)
        with tx.lock():
            tx.publish(clean_files)
        manifest_path = fake_repo / "configurations" / "multimap" / "map_manifest.json"
        pub_dir = fake_repo / "configurations" / "multimap"

        def _assert_verify_rejects(fname: str, new_obj: dict, match: str, update_nyc_sha: bool = False):
            with tx.lock():
                tx.publish(clean_files)
            raw = (qm.json_dumps_strict(new_obj) + "\n").encode("utf-8")
            (pub_dir / fname).write_bytes(raw)
            mobj = json.loads(manifest_path.read_text(encoding="utf-8"))
            mobj["stage2"][fname] = {"sha256": qm.sha256_bytes(raw), "bytes": len(raw)}
            if update_nyc_sha:
                new_nyc_sha = qm.sha256_bytes(raw)
                for rname in ("map_a_arterial_grid.qualification_report.json",
                              "map_b_river_bridges.qualification_report.json"):
                    robj = json.loads((pub_dir / rname).read_text(encoding="utf-8"))
                    robj["nyc_gate_limits_sha256"] = new_nyc_sha
                    rraw = (qm.json_dumps_strict(robj) + "\n").encode("utf-8")
                    (pub_dir / rname).write_bytes(rraw)
                    mobj["stage2"][rname] = {"sha256": qm.sha256_bytes(rraw), "bytes": len(rraw)}
            manifest_path.write_text(qm.json_dumps_strict(mobj), encoding="utf-8")
            with pytest.raises(qm.QualificationError, match=match):
                qm.verify_map_manifest(manifest_path, repo_root=fake_repo)

        # B1a: D3 MAP collision falsely marked blocks_approval=False must be rejected (publish + verify).
        mut_b1a = json.loads(json.dumps(base_a))
        mut_b1a["attribution"].update({
            "total_events": 1, "counts_by_class": {"MAP": 1}, "map_defects_count": 1,
            "events": [{"classification": "MAP", "load_cell": "D3", "arm": "A3", "event_type": "collision",
                        "edge": "E1", "blocks_approval": False, "waived_by": None,
                        "effective_blocks_approval": False}],
        })
        rep_a.write_text(qm.json_dumps_strict(mut_b1a), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="not validly waived"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        _assert_verify_rejects("map_a_arterial_grid.qualification_report.json", mut_b1a, "not validly waived")

        # B1b: Map B D3 FR-len yielding_teleport on wrong edge claiming item1 waiver must be rejected.
        rep_a.write_text(qm.json_dumps_strict(base_a), encoding="utf-8")
        mut_b1b = json.loads(json.dumps(base_b))
        mut_b1b["attribution"].update({
            "total_events": 1, "counts_by_class": {"MAP": 1}, "map_defects_count": 1,
            "waived_by_counts": {"item1_map_b_d3_fr_len_xn": 1},
            "events": [{"classification": "MAP", "load_cell": "D3", "arm": "FR-len",
                        "event_type": "yielding_teleport", "edge": "C_WRONG_EDGE",
                        "blocks_approval": True, "waived_by": "item1_map_b_d3_fr_len_xn",
                        "effective_blocks_approval": False}],
        })
        rep_b.write_text(qm.json_dumps_strict(mut_b1b), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="not validly waived"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        _assert_verify_rejects("map_b_river_bridges.qualification_report.json", mut_b1b, "not validly waived")

        # B1c: Non-blocking OVERLOAD event with missing or non-boolean effective_blocks_approval must be rejected.
        mut_b1c = json.loads(json.dumps(base_a))
        mut_b1c["attribution"].update({
            "total_events": 1, "counts_by_class": {"OVERLOAD": 1},
            "events": [{"classification": "OVERLOAD", "load_cell": "D5", "arm": "A3",
                        "event_type": "yielding_teleport", "edge": "E1",
                        "blocks_approval": False, "waived_by": None,
                        "effective_blocks_approval": "true"}],
        })
        rep_a.write_text(qm.json_dumps_strict(mut_b1c), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="missing, nonboolean, or invalid blocking/waiver flags"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        _assert_verify_rejects("map_a_arterial_grid.qualification_report.json", mut_b1c,
                               "missing, nonboolean, or invalid blocking/waiver flags")
        rep_a.write_text(qm.json_dumps_strict(base_a), encoding="utf-8")

        # B1d: Without Checkpoint 2, missing effective_blocks_approval on a non-blocking event must be rejected.
        mut_b1d = json.loads(json.dumps(base_a))
        del mut_b1d["checkpoint2_amendment"]
        mut_b1d["attribution"].update({
            "total_events": 1, "counts_by_class": {"OVERLOAD": 1},
            "events": [{"classification": "OVERLOAD", "load_cell": "D5", "arm": "A3",
                        "event_type": "yielding_teleport", "edge": "E1",
                        "blocks_approval": False, "waived_by": None}],
        })
        rep_a.write_text(qm.json_dumps_strict(mut_b1d), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="nonboolean, or waived attribution events without Checkpoint 2"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        rep_a.write_text(qm.json_dumps_strict(base_a), encoding="utf-8")

        # B2: D6 FR-enforced emergency stop, hard braking, junction standing, teleports, unfinished, duplicate, censored.
        fr_idx = next(i for i, r in enumerate(base_b["d6"]["runs"]) if r["arm"] == "FR-enforced")
        b2_cases = [
            ("all-arm safety/unfinished/teleport defects", lambda d: (
                d["d6"]["runs"][fr_idx].__setitem__("emergency_stops", 1),
                d["d6"]["by_arm"]["FR-enforced"].__setitem__("emergency_stops", 1),
            )),
            ("all-arm safety/unfinished/teleport defects", lambda d: (
                d["d6"]["runs"][fr_idx].__setitem__("hard_braking", 1),
                d["d6"]["by_arm"]["FR-enforced"].__setitem__("hard_braking", 1),
            )),
            ("all-arm safety/unfinished/teleport defects", lambda d: (
                d["d6"]["runs"][fr_idx].__setitem__("junction_standing_events", 1),
                d["d6"]["by_arm"]["FR-enforced"].__setitem__("junction_standing_events", 1),
            )),
            ("all-arm safety/unfinished/teleport defects", lambda d: (
                d["d6"]["runs"][fr_idx].__setitem__("teleported_vehicles_count", 1),
                d["d6"]["runs"][fr_idx].__setitem__("teleport_reasons", {"jam": 1}),
                d["d6"]["by_arm"]["FR-enforced"].__setitem__("teleports_total", 1),
            )),
            ("all-arm safety/unfinished/teleport defects", lambda d: (
                d["d6"]["runs"][fr_idx].__setitem__("unfinished", 1),
                d["d6"]["by_arm"]["FR-enforced"].__setitem__("unfinished", 1),
            )),
            ("exact 60 unique", lambda d: (
                d["d6"]["runs"].__setitem__(fr_idx + 1, json.loads(json.dumps(d["d6"]["runs"][fr_idx]))),
            )),
            ("incomplete/censored recovery", lambda d: (
                d["d6"]["runs"][fr_idx]["crossings"][next(iter(qm.MAP_B_CROSSING_EDGES))].update(
                    recovered=False, recovery_censored=True, final_approach_queue=3),
            )),
        ]
        for match, mutate in b2_cases:
            mut_b2 = json.loads(json.dumps(base_b))
            mutate(mut_b2)
            rep_b.write_text(qm.json_dumps_strict(mut_b2), encoding="utf-8")
            with pytest.raises(qm.QualificationError, match=match):
                qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
            _assert_verify_rejects("map_b_river_bridges.qualification_report.json", mut_b2, match)

        # B3: Fabricated D3 A3 collision inspection inserted into both unresolved_inspections and waived_inspections.
        rep_b.write_text(qm.json_dumps_strict(base_b), encoding="utf-8")
        mut_b3 = json.loads(json.dumps(base_a))
        fake_note = "D3 (vs NYC I1) | A3: collision: 1"
        mut_b3["three_way_qualification"]["unresolved_inspections"] = [fake_note]
        mut_b3["three_way_qualification"]["unresolved_inspections_count"] = 1
        mut_b3["three_way_qualification"]["waived_inspections"] = [fake_note]
        rep_a.write_text(qm.json_dumps_strict(mut_b3), encoding="utf-8")
        with pytest.raises(qm.QualificationError, match="contradicts nyc_comparison"):
            qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
        _assert_verify_rejects("map_a_arterial_grid.qualification_report.json", mut_b3, "contradicts nyc_comparison")

        # B4: Contradictory Q1-Q7/Q13/Q14 counts, jointly reduced runs, omitted blocking scenario, and static A0t.
        b4_cases = [
            ("Q1 collision counts", lambda d: d["checks"]["Q1"].__setitem__("total_official_collisions", 1)),
            ("Q2 emergency stop / hard braking", lambda d: d["checks"]["Q2"].__setitem__("d4_d5_hard_braking", 99)),
            ("Q3 D1-D3 wrong-lane or yielding", lambda d: d["checks"]["Q3"].__setitem__("d1_d3_yielding_teleports", 4)),
            ("Q4 jam teleport counts", lambda d: d["checks"]["Q4"].__setitem__("d4_d5_jam_teleports", 99)),
            ("Q4 jam teleport counts", lambda d: (
                d["attribution"].update({
                    "total_events": 1, "counts_by_class": {"OVERLOAD": 1},
                    "events": [{"classification": "OVERLOAD", "load_cell": "D4", "arm": "A3",
                                "event_type": "jam_teleport", "vehicle_class": "controlled",
                                "edge": "E1", "blocks_approval": False, "waived_by": None,
                                "effective_blocks_approval": False}],
                }),
                d["checks"]["Q4"].__setitem__("d4_d5_jam_teleports", 0),
            )),
            ("Q5 blocked-green counts", lambda d: d["checks"]["Q5"].__setitem__("d1_d3_events", 1)),
            ("Q6 junction-standing counts", lambda d: d["checks"]["Q6"].__setitem__("total_observed_events", 99)),
            ("Q7 tp-OFF unfinished counts", lambda d: d["checks"]["Q7"].__setitem__("d4_d5_tp_off_unfinished", 1)),
            ("official_runs_count missing or != 724", lambda d: (
                d.__setitem__("official_runs_count", 100),
                d["checks"]["Q13"].__setitem__("validated_runs", 100),
                d["checks"]["Q14"].__setitem__("reconciled_runs", 100),
            )),
            ("Q14 demand reconciliation", lambda d: d["checks"]["Q14"].__setitem__("reconciled_runs", 0)),
            ("blocking_suite scenarios incomplete", lambda d: d["blocking_suite"]["scenarios"].pop()),
            ("static control arm in qualified_replanners", lambda d: (
                d["three_way_qualification"]["load_qualification"]["D5 (vs NYC R0)"].__setitem__(
                    "qualified_replanners", ["A0t"]),
                d["nyc_comparison"]["cells"]["D5 (vs NYC R0)"].__setitem__("A0t", {"ok": True, "inspections": []}),
            )),
        ]
        for match, mutate in b4_cases:
            mut_b4 = json.loads(json.dumps(base_a))
            mutate(mut_b4)
            rep_a.write_text(qm.json_dumps_strict(mut_b4), encoding="utf-8")
            with pytest.raises(qm.QualificationError, match=match):
                qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
            _assert_verify_rejects("map_a_arterial_grid.qualification_report.json", mut_b4, match)

        # B5: Empty family dict, contradictory zero-event flags, bogus zero-event limit, and reduced total_runs/draws.
        rep_a.write_text(qm.json_dumps_strict(base_a), encoding="utf-8")
        b5_cases = [
            ("incomplete or invalid safety-limit record", lambda d: d["cells"]["I2"]["families"].__setitem__("collision", {})),
            ("contradictory zero-event flags", lambda d: d["cells"]["I1"]["families"]["collision"].__setitem__("zero_event_rule", False)),
            ("violates zero-event isolated limit rule", lambda d: d["cells"]["I1"]["families"]["collision"].__setitem__("limit_per_1k", 999.0)),
            ("invalid total_runs", lambda d: d.__setitem__("total_runs", 1)),
            ("invalid bootstrap_draws", lambda d: d.__setitem__("bootstrap_draws", 1000)),
            ("invalid multiplier", lambda d: d.__setitem__("multiplier", 1.2500000005)),
            ("contradictory zero-event flags or point_rate", lambda d: (
                d["cells"]["I2"]["families"]["collision"].update(
                    total_events=1, total_denominator=100000, zero_event_rule=False,
                    inspection_required_if_nonzero=False, point_rate_per_1k=0.01005,
                    boot_upper_95_per_1k=0.02, limit_per_1k=0.025),
            )),
            ("limit_per_1k contradicts 1.25 x boot_upper_95", lambda d: (
                d["cells"]["I2"]["families"]["collision"].update(
                    total_events=1, total_denominator=100000, zero_event_rule=False,
                    inspection_required_if_nonzero=False, point_rate_per_1k=0.01,
                    boot_upper_95_per_1k=0.02, limit_per_1k=0.02505),
            )),
        ]
        for match, mutate in b5_cases:
            mut_b5 = json.loads(json.dumps(base_nyc))
            mutate(mut_b5)
            nyc_path.write_text(qm.json_dumps_strict(mut_b5), encoding="utf-8")
            with pytest.raises(qm.QualificationError, match=match):
                qm.build_stage2_files(nyc_path, rep_a, rep_b, hm_a, hm_b, mm05, repo_root=fake_repo)
            _assert_verify_rejects("nyc_gate_limits.json", mut_b5, match, update_nyc_sha=True)
