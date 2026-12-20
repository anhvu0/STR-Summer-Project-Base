"""Regression tests for the Codex implementation review, round 1 (2026-12-19)."""
import csv
import os
import sys

import pytest

from core.vehicle_outcomes import (
    ARRIVED, CAPPED, ENDED_ELSEWHERE, IntegrityError, RouteEndTracker, arm_kind_for,
    check_controller_integrity, guard_fleet_eval_run, initial_route_ends_from_files,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tracker(routes, ids=("v",), dest="D", **kw):
    """Fake route source: routes[vid] is a list of (route_id, edges) the vehicle goes through."""
    state = {v: 0 for v in ids}

    def get_route(v):
        return routes[v][state[v]][1]

    def get_route_id(v):
        if routes[v][state[v]][0] is None:
            raise RuntimeError("route id unavailable")
        return routes[v][state[v]][0]

    t = RouteEndTracker({v: (dest, 0.0) for v in ids}, get_route=get_route,
                        get_route_id=get_route_id, get_route_index=lambda v: 0, **kw)
    return t, state


# -- fail-closed route evidence ----------------------------------------------------------------

def test_failed_refresh_does_not_keep_stale_destination_credit():
    routes = {"v": [("r0", ["A", "B", "D"]), (None, ["A", "C"])]}
    t, state = _tracker(routes)
    t.observe("v", "r0", 0, "A", 1)
    state["v"] = 1          # controller replaced the route; reading it now fails
    t.refresh("v", 2)
    t.observe("v", "r0", 1, "C", 3)  # last good id is stale; vehicle is on C
    t.tracks["v"].last_normal_edge = "C"
    assert t.arrive("v", 4) == ENDED_ELSEWHERE
    assert t.counters["route_refresh_failures"] == 1
    assert t.counters["arrivals_with_uncertain_route"] == 1


def test_failed_refresh_still_credits_a_vehicle_seen_on_its_destination():
    routes = {"v": [("r0", ["A", "D"]), (None, ["A", "D"])]}
    t, state = _tracker(routes)
    t.observe("v", "r0", 0, "A", 1)
    state["v"] = 1
    t.refresh("v", 2)
    t.tracks["v"].last_normal_edge = "D"
    assert t.arrive("v", 3) == ARRIVED


def test_unobserved_arrival_uses_the_seeded_initial_route_end():
    t, _ = _tracker({"v": [("r0", ["D"])]}, initial_route_end={"v": "D"})
    assert t.arrive("v", 1) == ARRIVED
    t2, _ = _tracker({"v": [("r0", ["D"])]})
    assert t2.arrive("v", 1) == ENDED_ELSEWHERE


def test_initial_route_ends_from_files(tmp_path):
    p = tmp_path / "r.rou.xml"
    p.write_text('<routes><route id="R" edges="a b c"/>'
                 '<vehicle id="1" depart="0"><route edges="x y"/></vehicle>'
                 '<vehicle id="2" depart="0" route="R"/>'
                 '<trip id="3" depart="0" from="a" to="z"/>'
                 '<vehicle id="9" depart="0"><route edges="q"/></vehicle></routes>')
    assert initial_route_ends_from_files([str(p)], ["1", "2", "3", "4"]) == {"1": "y", "2": "c", "3": "z"}


# -- choice opportunity and integrity ----------------------------------------------------------

def test_choice_opportunity_needs_an_observed_fork_toward_the_destination():
    # S -> {U, X}; U -> D; X -> D (a real fork at S). C -> U only (corridor). Y -> {U, Z}, Z dead end.
    succ = {"S": ["U", "X"], "U": ["D"], "X": ["D"], "C": ["U"], "Y": ["U", "Z"], "Z": []}
    routes = {"a": [("r", ["S", "U", "D"])], "b": [("r", ["C", "U", "D"])], "c": [("r", ["Y", "U", "D"])],
              "d": [("r", ["D"])]}
    t, _ = _tracker(routes, ids=("a", "b", "c", "d"))
    for vid, edges in (("a", ["S", "U"]), ("b", ["C", "U"]), ("c", ["Y", "U"]), ("d", ["D"])):
        for i, e in enumerate(edges):
            t.observe(vid, "r", i, e, i + 1)
    assert t.choice_opportunities(succ) == 1   # only "a"; Y's second branch cannot reach D


def test_unobserved_arrival_is_not_counted_as_never_inserted():
    t, _ = _tracker({"v": [("r0", ["D"])], "w": [("r0", ["D"])]}, ids=("v", "w"),
                    initial_route_end={"v": "D", "w": "D"})
    t.arrive("v", 1)
    t.finalize(5)
    summ = t.summary()
    assert summ["outcome_never_inserted"] == 1 and not t.never_inserted("v") and t.never_inserted("w")


def test_mappo_without_epochs_passes_only_when_nobody_had_a_choice():
    stats = {"decision_requests": 198, "decisions_returned": 198, "outcome_intended": 450,
             "outcome_never_inserted": 0, "vehicles_with_choice_opportunity": 0,
             "controller_runtime_metrics": {}}
    notes = check_controller_integrity(stats, "mappo")
    assert notes
    stats["vehicles_with_choice_opportunity"] = 5
    with pytest.raises(IntegrityError):
        check_controller_integrity(stats, "mappo")


def test_all_failed_route_applications_fail_dijkstra():
    stats = {"decision_requests": 10, "decisions_returned": 10, "apply_attempts": 10, "apply_success": 0,
             "apply_failures": 10, "controller_runtime_metrics": {"dynamic_weight_reads": 50}}
    for arm in ("dijkstra_distance", "dijkstra_traveltime", "assigned_route"):
        with pytest.raises(IntegrityError):
            check_controller_integrity(stats, arm)
    stats["apply_success"] = 1
    check_controller_integrity(stats, "dijkstra_traveltime")


def test_arm_kind_follows_the_class_hierarchy():
    from controller.DijkstraController import DijkstraPolicy
    from controller.SplitAndTollControllers import (
        FixedSplitPolicy, RandomSplitPolicy, ReservationDijkstraPolicy, TollDijkstraPolicy)
    from core.Util import ConnectionInfo
    ci = ConnectionInfo(os.path.join(REPO, "configurations", "maps", "simple_nyc.net.xml"))
    assert arm_kind_for(DijkstraPolicy(ci)) == "dijkstra_distance"
    assert arm_kind_for(DijkstraPolicy(ci, weight_mode="traveltime")) == "dijkstra_traveltime"
    assert arm_kind_for(TollDijkstraPolicy(ci)) == "dijkstra_traveltime"
    assert arm_kind_for(ReservationDijkstraPolicy(ci)) == "dijkstra_traveltime"
    assert arm_kind_for(FixedSplitPolicy(ci, 10)) == "assigned_route"
    assert arm_kind_for(RandomSplitPolicy(ci)) == "assigned_route"

    class Declared:
        integrity_arm_kind = "no_control"
    assert arm_kind_for(Declared()) == "no_control"


# -- fleet guard parity --------------------------------------------------------------------------

def test_fleet_guard_rejects_tripinfo_that_disagrees_with_live_outcomes(tmp_path):
    trip = tmp_path / "t.xml"
    trip.write_text('<tripinfos>'
                    '<tripinfo id="1" depart="0" arrival="10" duration="10" departDelay="0" arrivalLane="D_0"/>'
                    '<tripinfo id="2" depart="0" arrival="12" duration="12" departDelay="0" arrivalLane="X_0"/>'
                    '</tripinfos>')

    class Ctl:
        integrity_arm_kind = "other"
    live = {"1": ARRIVED, "2": ARRIVED}
    stats = {"final_state_by_vehicle": live, "ended_elsewhere": 0, "max_step": 20}
    with pytest.raises(IntegrityError):
        guard_fleet_eval_run(stats, Ctl(), "t", tripinfo_path=str(trip), intended={"1": "D", "2": "D"})
    live["2"] = ENDED_ELSEWHERE
    stats["ended_elsewhere"] = 0  # parity alone must catch it even if the live counter missed it
    with pytest.raises(IntegrityError):
        guard_fleet_eval_run(stats, Ctl(), "t", tripinfo_path=str(trip), intended={"1": "D", "2": "D"})
    out = guard_fleet_eval_run({"final_state_by_vehicle": {"1": ARRIVED}, "ended_elsewhere": 0, "max_step": 20},
                               Ctl(), "t", tripinfo_path=str(trip), intended={"1": "D"})
    assert out["ctl_tripinfo_parity_checked"] == 1


# -- attribution_eval resume ---------------------------------------------------------------------

def _attr():
    import importlib.util
    sys.path.insert(0, os.path.join(REPO, "Selfless_routing", "reproduce"))
    spec = importlib.util.spec_from_file_location(
        "attribution_eval", os.path.join(REPO, "Selfless_routing", "reproduce", "attribution_eval.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resume_drops_vehicle_rows_of_cells_without_a_summary(tmp_path):
    ae = _attr()
    rows, veh = tmp_path / "rows.csv", tmp_path / "vehicles.csv"
    full = {k: "1" for k in ae.CSV_FIELDS}
    full.update(seed="4010", arm="dijkstra", sumo_seed="1", model_sha256="abc")
    with open(rows, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ae.CSV_FIELDS)
        w.writeheader()
        w.writerow(full)
    with open(veh, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ae.VEHICLE_FIELDS)
        w.writeheader()
        for cell in (("4010", "dijkstra", "1"), ("4010", "mappo_on", "1")):
            r = {k: "x" for k in ae.VEHICLE_FIELDS}
            r.update(seed=cell[0], arm=cell[1], sumo_seed=cell[2])
            w.writerow(r)
        f.write("4010,mappo_on,2,trunc")  # interrupted write
    ae._reconcile_for_resume(str(rows), str(veh), "abc")
    kept = list(csv.DictReader(open(veh)))
    assert [(r["arm"], r["sumo_seed"]) for r in kept] == [("dijkstra", "1")]
    with pytest.raises(SystemExit):
        ae._reconcile_for_resume(str(rows), str(veh), "other-checkpoint")


# -- teleport handler (training) -----------------------------------------------------------------

def _pipeline_stub(buffer_entry):
    from types import SimpleNamespace
    from collections import defaultdict
    recorded = []
    stub = SimpleNamespace(
        teleport_penalty=-40.0,
        _clip_reward=lambda r: max(-20.0, min(20.0, float(r))),
        make_terminal_next_state_from_snapshot=lambda *a, **k: [0.0],
        _zero_central_observation=lambda: [0.0],
        _record_pending_mappo_transition=lambda pending, **kw: recorded.append(("pending", kw)) or True,
        _record_immediate_mappo_transition=lambda trace, **kw: recorded.append(("trace", kw)) or True,
        _vehicle_last_buffer_pos={"v": (0, 7, 3)},
        trainer=SimpleNamespace(buffer=[buffer_entry], buffer_generation=7),
        _current_episode_id=3,
        _episode_route_obs={},
    )
    return stub, recorded, defaultdict(float)


def _call_handler(stub, metrics, pending=None, trace=None, offroad=False):
    from core.rl_training_pipeline import RLTrainingPipeline
    from types import SimpleNamespace
    return RLTrainingPipeline._handle_offroad_teleport_start(
        stub, "v", SimpleNamespace(destination="D"), 10,
        {"v": pending} if pending else {}, {"v": trace} if trace else {},
        {}, {}, {}, {}, {}, metrics, None, offroad=offroad)


def test_teleport_penalty_is_added_without_reclipping():
    from types import SimpleNamespace
    entry = SimpleNamespace(reward=-45.0, done=False, metadata={"vehicle_id": "v", "episode_id": 3})
    stub, recorded, metrics = _pipeline_stub(entry)
    _call_handler(stub, metrics)
    assert entry.reward == -65.0 and entry.done is False
    assert metrics["onroad_teleport_jumps"] == 1 and metrics["teleport_penalty_unassigned"] == 0
    _call_handler(stub, metrics)            # a second teleport is a second event: one more penalty
    assert entry.reward == -85.0 and metrics["onroad_teleport_jumps"] == 2


def test_teleport_closes_open_decisions_without_ending_the_trajectory():
    from types import SimpleNamespace
    entry = SimpleNamespace(reward=0.0, done=False, metadata={})
    stub, recorded, metrics = _pipeline_stub(entry)
    pending = SimpleNamespace(decision_step=2, last_credit_step=9)
    _call_handler(stub, metrics, pending=pending, trace={"route_action": 1}, offroad=True)
    kinds = {k: kw for k, kw in recorded}
    assert kinds["pending"]["done"] is False and kinds["pending"]["discount_steps"] == 8
    assert kinds["trace"]["done"] is False and kinds["trace"]["reward"] == 0.0
    assert metrics["offroad_teleports"] == 1 and entry.reward == 0.0


# -- fleet guard: full roster ---------------------------------------------------------------------

def test_fleet_guard_requires_every_demand_vehicle_once(tmp_path):
    trip = tmp_path / "t.xml"
    trip.write_text('<tripinfos>'
                    '<tripinfo id="1" depart="0" arrival="10" duration="10" departDelay="0" arrivalLane="D_0"/>'
                    '<tripinfo id="bg1" depart="0" arrival="9" duration="9" departDelay="0" arrivalLane="Q_0"/>'
                    '</tripinfos>')

    class Ctl:
        integrity_arm_kind = "other"
    base = {"final_state_by_vehicle": {"1": ARRIVED}, "ended_elsewhere": 0, "max_step": 20}
    ok = dict(base, demand_roster={"1": 0.0, "bg1": 0.0, "late": 50.0})   # "late" departs after the end
    guard_fleet_eval_run(ok, Ctl(), "t", tripinfo_path=str(trip), intended={"1": "D"})
    bad = dict(base, demand_roster={"1": 0.0, "bg1": 0.0, "bg2": 1.0})
    with pytest.raises(IntegrityError):
        guard_fleet_eval_run(bad, Ctl(), "t", tripinfo_path=str(trip), intended={"1": "D"})


def test_resume_drops_a_cell_with_a_partial_vehicle_group(tmp_path):
    ae = _attr()
    rows, veh = tmp_path / "rows.csv", tmp_path / "vehicles.csv"
    full = {k: "1" for k in ae.CSV_FIELDS}
    full.update(seed="4010", arm="dijkstra", sumo_seed="1", model_sha256="abc")
    with open(rows, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ae.CSV_FIELDS)
        w.writeheader()
        w.writerow(full)
    with open(veh, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ae.VEHICLE_FIELDS)
        w.writeheader()
        r = {k: "x" for k in ae.VEHICLE_FIELDS}
        r.update(seed="4010", arm="dijkstra", sumo_seed="1", vehicle_id="a")
        w.writerow(r)
    keep = ae._reconcile_for_resume(str(rows), str(veh), "abc", expected_ids={4010: {"a", "b"}})
    assert keep == set() and list(csv.DictReader(open(rows))) == []
