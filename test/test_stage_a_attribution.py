"""Tests for Stage A, work package 2 (Phase 0B): candidate metrics, live ETA, G2
candidates, loop safety, matched Dijkstra, statistics and the evaluation suite.

    PYTHONPATH=. SUMO_HOME=.venv/lib/python3.14/site-packages/sumo \
        .venv/bin/pytest test/test_stage_a_attribution.py -v
"""

import json
import math
import os
import random
from collections import deque
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)
os.environ["SUMO_HOME"] = str(Path(os.environ["SUMO_HOME"]).resolve())

import sumolib

import eval_suite
from controller import DijkstraController as dijkstra_module
from controller import MatchedControllers as matched_module
from controller.DijkstraController import DijkstraPolicy
from core.Util import ConnectionInfo, Vehicle
from core.candidate_metrics import (
    FEATURE_NAMES_V1, FEATURE_NAMES_V2, ROUTE_FEATURE_DIM_V1, ROUTE_FEATURE_DIM_V2, CandidateMetrics,
    blended_density_relief, jam_fraction, log_eta_delta, named_features, pack_candidate_metrics,
    serialize_candidate_v1, serialize_candidate_v2,
)
from core.coordination_throttle import route_relief
from core.live_eta import (
    EdgeObservation, LaneNetwork, LiveETAConfig, LiveETAEstimator, evaluate_eta_calibration,
)
from core.route_candidate_generator import (
    ROUTE_FEATURE_DIM, RouteCandidateGenerator, filter_candidates_by_first_edges, pack_route_candidate_features,
)
from core.route_loop_safety import (
    has_revisit_without_progress, has_revisit_without_progress_history, transition_signal,
)
from tools import stats_protocol as sp

NYC = str(REPO / "configurations/maps/simple_nyc.net.xml")
DEST = "1312939984#3"


@pytest.fixture(scope="module")
def nyc():
    net = sumolib.net.readNet(NYC, withPrograms=True)
    return SimpleNamespace(net=net, info=ConnectionInfo(NYC))


def diamond(lengths=None):
    """A -> B or C -> D -> E. B is the short way."""
    return SimpleNamespace(
        edge_list=list("ABCDE"),
        outgoing_edges_dict={"A": {"s": "B", "r": "C"}, "B": {"s": "D"}, "C": {"s": "D"}, "D": {"s": "E"}, "E": {}},
        edge_length_dict=dict({"A": 50.0, "B": 100.0, "C": 200.0, "D": 100.0, "E": 100.0}, **(lengths or {})),
        edge_lane_ids={"A": ["A_0", "A_1", "A_2"], "B": ["B_0"], "C": ["C_0", "C_1"], "D": ["D_0"], "E": ["E_0"]},
        lane_outgoing_edges_dict={
            "A_0": {"r": "C"}, "A_1": {"s": "B"}, "A_2": {"s": "B"}, "B_0": {"s": "D"},
            "C_0": {"s": "D"}, "C_1": {"s": "D"}, "D_0": {"s": "E"}, "E_0": {}},
    )


def lane_exits(info, lane):
    return set(info.lane_outgoing_edges_dict[lane].values())


def length(info, route):
    return sum(info.edge_length_dict[edge] for edge in route)


# ==========================================================================
# CandidateMetrics
# ==========================================================================
class TestCandidateMetrics:
    REQUIRED = """length_m eta_ff_s eta_live_s edge_count novelty_vs_prev mean_density_raw max_density_raw
        first_edge_density_raw jam_fraction_mean jam_fraction_max jam_fraction_first movement_queue_ratio
        eta_ff_delta_s eta_live_delta_s length_delta_m mean_density_relief first_edge_relief is_baseline
        is_current_route overlap_with_current contains_uturn lane_shifts_required lane_shift_margin_m
        min_lane_count min_downstream_capacity time_to_next_green_s green_share reserved_load_next2
        reserved_load_max eta_flag_empty eta_flag_censored eta_flag_missing eta_flag_stale""".split()

    def test_fields_and_immutability(self):
        assert set(self.REQUIRED) <= {f.name for f in fields(CandidateMetrics)}
        metrics = CandidateMetrics(100.0, 10.0, 12.0, 2)
        with pytest.raises(AttributeError):
            metrics.length_m = 1.0

    def test_dimensions_match_the_checkpoints(self):
        assert ROUTE_FEATURE_DIM == ROUTE_FEATURE_DIM_V1 == len(FEATURE_NAMES_V1) == 11
        assert ROUTE_FEATURE_DIM_V2 == len(FEATURE_NAMES_V2) == 22

    def test_v1_layout(self):
        metrics = CandidateMetrics(
            2000.0, 400.0, 999.0, 10, 0.25, eta_ff_delta_s=60.0, length_delta_m=-300.0,
            legacy_mean_density=0.1, legacy_max_density=0.9, legacy_first_edge_density=0.2,
            legacy_mean_density_relief=0.3, legacy_first_edge_relief=-0.4)
        expected = [0.25, 0.1, 0.1, 0.9, 0.2, 0.25, 0.25, 0.5, -0.5, 0.3, -0.4]
        np.testing.assert_array_equal(serialize_candidate_v1(metrics), np.array(expected, np.float32))
        assert serialize_candidate_v1(metrics, 4000.0)[0] == 0.5

    def test_v2_layout(self):
        metrics = CandidateMetrics(
            2000.0, 400.0, 4000.0, 10, eta_live_delta_s=-4000.0, eta_ff_delta_s=30.0, jam_fraction_mean=1.2,
            jam_fraction_max=9.0, movement_queue_ratio=0.8, mean_density_relief=10.0, is_baseline=True,
            lane_shifts_required=2, lane_shift_margin_m=-50.0, time_to_next_green_s=45.0, green_share=0.4,
            reserved_load_max=0.6, eta_flag_censored=True, eta_flag_empty=True, serving_lane_count=2,
            time_to_cap=0.25)
        named = named_features(serialize_candidate_v2(metrics), "v2")
        assert named["serving_lane_count_norm"] == pytest.approx(0.4) and named["time_to_cap"] == 0.25
        assert named["eta_live_log"] == pytest.approx(1.0) and named["eta_live_delta_log"] == pytest.approx(-1.0)
        assert named["eta_ff_delta_log"] == pytest.approx(math.log(2) / math.log1p(4000 / 30))
        assert named["jam_fraction_mean"] == pytest.approx(1.2), "must not saturate at 1.0"
        assert named["jam_fraction_max"] == 1.5
        assert named["mean_jam_relief"] == pytest.approx(0.75)
        assert named["movement_queue_ratio"] == pytest.approx(0.8) and named["is_baseline"] == 1.0
        assert named["lane_shifts_norm"] == 0.5 and named["lane_shift_margin_norm"] == -0.5
        assert named["time_to_next_green_norm"] == 0.5 and named["green_share"] == pytest.approx(0.4)
        assert named["reserved_load_max"] == pytest.approx(0.6)
        assert named["eta_quality_problem"] == pytest.approx(1 / 3), "an empty road is not a data problem"

    def test_blended_relief(self):
        metrics = CandidateMetrics(1, 1, 1, 1, mean_density_relief=2.0, first_edge_relief=4.0,
                                   legacy_mean_density_relief=0.5, legacy_first_edge_relief=1.0)
        assert blended_density_relief(metrics) == pytest.approx(0.65 * 2 + 0.35 * 4)
        assert blended_density_relief(metrics, legacy_clipped=True) == pytest.approx(0.65 * 0.5 + 0.35)

    @pytest.mark.parametrize("mode", ["G1", "G2"])
    def test_named_fields_equal_positional_reads(self, nyc, mode):
        """What the four positional consumers read today is available by name."""
        rng = random.Random(3)
        density = {edge: rng.choice([0.0, 0.4, 2.0, 9.0]) * rng.random() for edge in nyc.info.edge_list}
        generator = RouteCandidateGenerator(nyc.info, nyc.net, generator_mode=mode)
        seen = 0
        for _ in range(60):
            source, target = rng.sample(nyc.info.edge_list, 2)
            candidates = generator.get_candidates(source, target, density.get, prev_route_edges=[source, target])
            for c in candidates:
                seen += 1
                m = c.metrics
                np.testing.assert_array_equal(c.features, serialize_candidate_v1(m, generator.max_route_length_m))
                edges = [min(density[e], 1.0) for e in c.route_edges]
                assert c.features[2] == np.float32(np.mean(edges)) and c.features[3] == np.float32(max(edges))
                assert c.features[4] == np.float32(edges[1])
                assert c.features[7] == pytest.approx(np.clip(m.eta_ff_delta_s / 120, -1, 1))
                assert route_relief(c.features) == pytest.approx(blended_density_relief(m, legacy_clipped=True))
                assert m.max_density_raw == max(density[e] for e in c.route_edges), "raw values are not clipped"
            np.testing.assert_array_equal(
                pack_candidate_metrics(candidates, 4), pack_route_candidate_features(candidates, 4))
        assert seen > 100

    def test_pack(self):
        metrics = CandidateMetrics(800.0, 10.0, 12.0, 2)
        packed = pack_candidate_metrics([metrics], 4, "v2")
        assert packed.shape == (88,) and packed[0] == np.float32(0.1) and not packed[22:].any()
        assert pack_candidate_metrics([metrics] * 6, 4).shape == (44,)
        with pytest.raises(ValueError):
            pack_candidate_metrics([metrics], 4, "v3")

    def test_physical_values(self):
        generator = RouteCandidateGenerator(diamond(), generator_mode="G2")
        density = {"A": 10.0, "B": 4.0, "D": 8.0, "E": 40.0}
        base, other = generator.get_candidates(
            "A", "E", lambda e: density.get(e, 0.0), current_route_edges=["A", "B", "D", "E"], lane_index=0,
            distance_to_end_m=30.0, reserved_count_fn=lambda e: {"B": 4, "E": 10}.get(e, 0))
        m = base.metrics
        assert base.route_edges == ["A", "B", "D", "E"] and other.route_edges == ["A", "C", "D", "E"]
        # The current edge A is excluded and E is capped at 1.5.
        assert m.jam_fraction_mean == pytest.approx((0.3 + 0.6 + 1.5) / 3)
        assert (m.jam_fraction_max, m.jam_fraction_first) == (1.5, pytest.approx(0.3))
        assert other.metrics.jam_fraction_mean == pytest.approx((0.6 * 100 + 1.5 * 100) / 400)
        assert m.mean_density_raw == pytest.approx(62 / 4)
        assert m.is_current_route and m.overlap_with_current == 1.0
        assert not other.metrics.is_current_route and other.metrics.overlap_with_current == pytest.approx(0.5)
        assert (m.lane_shifts_required, m.lane_shift_margin_m) == (1, 20.0)
        assert other.metrics.lane_shifts_required == 0
        assert m.reserved_load_next2 == pytest.approx(0.3) and m.reserved_load_max == pytest.approx(0.75)
        assert other.metrics.length_delta_m == 100.0 and other.metrics.first_edge_relief == 4.0
        assert m.min_lane_count == 1 and m.min_downstream_capacity == pytest.approx(0.55)
        assert m.eta_flag_missing and m.eta_live_s == m.eta_ff_s, "no estimator was given"


# ==========================================================================
# Live ETA
# ==========================================================================
class TestLiveETA:
    LIMIT = 8.33  # Fallback speed limit of the diamond, which has no net.

    def make(self, **config):
        return LiveETAEstimator(diamond(), config=LiveETAConfig(**config))

    def feed(self, estimator, seconds, edge=None, halting=None, discharges=None):
        start = -1 if estimator.now is None else estimator.now
        for i in range(seconds):
            estimator.update(start + 1 + i, edge_observations=edge, lane_halting=halting, discharges=discharges)

    def test_moving_edge_is_a_30s_average(self):
        estimator = self.make()
        self.feed(estimator, 30, {"B": EdgeObservation(2.0, 5, 0)})
        speed = 2.0 + (self.LIMIT - 2.0) * math.exp(-1)
        assert estimator.edge_travel_time("B")[0] == pytest.approx(100 / speed)
        self.feed(estimator, 400, {"B": EdgeObservation(2.0, 5, 0)})
        assert estimator.edge_travel_time("B")[0] == pytest.approx(50.0, rel=1e-3)

    def test_step_length_does_not_matter(self):
        fine, coarse = self.make(), self.make()
        self.feed(fine, 41, {"B": EdgeObservation(2.0, 5, 0)})
        for step in range(0, 41, 4):
            coarse.update(step, edge_observations={"B": EdgeObservation(2.0, 5, 0)})
        # The first update has no predecessor and counts as one second in both.
        assert fine.edge_travel_time("B")[0] == pytest.approx(coarse.edge_travel_time("B")[0])

    def test_speed_is_that_of_moving_vehicles_within_limits(self):
        estimator = self.make()
        self.feed(estimator, 600, {"B": EdgeObservation(3.0, 4, 2), "C": EdgeObservation(50.0, 1, 0)})
        assert estimator.edge_travel_time("B")[0] == pytest.approx(100 / 6.0, rel=1e-3)
        assert estimator.edge_travel_time("C")[0] == pytest.approx(200 / self.LIMIT)

    def test_all_halted_approaches_the_floor_smoothly(self):
        estimator = self.make()
        observation = {"B": EdgeObservation(0.0, 6, 6)}
        values = []
        for _ in range(300):
            self.feed(estimator, 1, observation)
            values.append(estimator.edge_travel_time("B")[0])
        assert values[-1] == pytest.approx(100 / (0.1 * self.LIMIT), rel=1e-2)
        assert max(np.diff(values)) < 3.0

    def test_empty_edge_decays_to_free_flow(self):
        estimator = self.make()
        self.feed(estimator, 1000, {"B": EdgeObservation(0.0, 6, 6)})
        assert not estimator.edge_travel_time("B")[1]["empty"]
        self.feed(estimator, 60, {"B": EdgeObservation(0.0, 0, 0)})
        seconds, flags = estimator.edge_travel_time("B")
        assert flags["empty"] and not flags["stale"]
        assert seconds == pytest.approx(100 / (self.LIMIT * (1 - 0.9 * math.exp(-1))), rel=1e-6)

    @pytest.mark.parametrize("bad", [None, {"B": EdgeObservation(float("nan"), 3, 0)}])
    def test_missing_data_falls_back_to_seconds(self, bad):
        estimator = self.make()
        self.feed(estimator, 5, bad)
        seconds, flags = estimator.edge_travel_time("B")
        assert flags["missing"] and seconds == pytest.approx(100 / self.LIMIT), "not 100, the length in metres"

    def test_bad_speed_limit_still_gives_seconds(self):
        network = LaneNetwork(diamond())
        network.speed_limit["B"] = float("nan")
        assert LiveETAEstimator(network=network).edge_travel_time("B")[0] == pytest.approx(100 / 8.33)

    def test_stale_data_shrinks_to_free_flow(self):
        estimator = self.make()
        self.feed(estimator, 500, {"B": EdgeObservation(0.0, 6, 6)}, {"B_0": 6})
        before, delay = estimator.edge_travel_time("B")[0], estimator.queue_delay("B", "D")[0]
        self.feed(estimator, 10)
        assert estimator.edge_travel_time("B") == (pytest.approx(before), dict(
            empty=False, censored=False, missing=False, stale=False))
        self.feed(estimator, 60)
        seconds, flags = estimator.edge_travel_time("B")
        assert flags["stale"] and 100 / self.LIMIT < seconds < before
        assert 0 < estimator.queue_delay("B", "D")[0] < delay
        self.feed(estimator, 2000)
        assert estimator.edge_travel_time("B")[0] == pytest.approx(100 / self.LIMIT, rel=1e-3)

    def test_queue_delay_formula(self):
        estimator = self.make()
        self.feed(estimator, 100, halting={"B_0": 12}, discharges={"B_0": 0.2})
        rate = (0.2 * 100 + 1) / (100 + 1 / 0.55)
        assert estimator.queue_delay("B", "D")[0] == pytest.approx(12 / rate)

    def test_blocked_queue_does_not_jump(self):
        """The v2 rule jumped from about 200 s to 600 s once 120 s passed without discharge."""
        estimator = self.make(mu0_unsignalized=0.3)
        delays = []
        for _ in range(300):
            self.feed(estimator, 1, halting={"B_0": 5})
            delays.append(estimator.queue_delay("B", "D")[0])
        assert max(np.diff(delays)) <= 5.0 + 1e-9, "at most q seconds more per second"
        assert min(np.diff(delays)) >= -1e-9
        assert delays[59] == pytest.approx(5 * (60 + 1 / 0.3)), "no discharge for 60 s"
        assert delays[-1] == 600.0, "5 * (120 + 1 / 0.3) = 617, capped"

    def test_trickle_does_not_reset_the_estimate(self):
        estimator = self.make(mu0_unsignalized=0.3)
        self.feed(estimator, 200, halting={"B_0": 20})
        assert estimator.queue_delay("B", "D") == (600.0, dict(
            empty=False, censored=True, missing=False, stale=False))
        self.feed(estimator, 1, halting={"B_0": 20}, discharges={"B_0": 1})
        # The old estimator fell to 189 s here, while clearing the queue takes about 2,380 s.
        assert estimator.queue_delay("B", "D")[0] == 600.0

    def test_free_flow_history_does_not_hide_a_new_queue(self):
        estimator = self.make()
        self.feed(estimator, 100, halting={"B_0": 0}, discharges={"B_0": 0.4})
        self.feed(estimator, 1, halting={"B_0": 6})
        assert estimator.queue_delay("B", "D")[0] >= 6 / 0.6 - 1e-9
        unlimited = self.make(saturation_flow=None)
        self.feed(unlimited, 100, halting={"B_0": 0}, discharges={"B_0": 0.4})
        self.feed(unlimited, 1, halting={"B_0": 6})
        assert unlimited.queue_delay("B", "D")[0] < 1.0

    def test_lane_groups_share_queue_and_discharge(self, nyc):
        network = LaneNetwork(nyc.info, nyc.net)
        shared = [g for g in network.groups.values() if len(g.lanes) == 1 and len(g.movements) == 2]
        assert shared, "one-lane feeders serve two movements"
        group = shared[0]
        estimator = LiveETAEstimator(network=network)
        self.feed(estimator, 50, halting={group.lanes[0]: 8}, discharges={group.group_id: 0.1})
        first, second = (estimator.queue_delay(*movement)[0] for movement in group.movements)
        assert first == second > 0
        for lane, group_id in network.group_of_lane.items():
            assert lane in network.groups[group_id].lanes
        # Movements with separate lanes stay separate.
        fake = LaneNetwork(diamond())
        assert fake.group_of_movement[("A", "B")] != fake.group_of_movement[("A", "C")]
        assert fake.groups[fake.group_of_movement[("A", "B")]].lanes == ("A_1", "A_2")

    def test_discharge_priors(self, nyc):
        config = LiveETAConfig()
        network = LaneNetwork(nyc.info, nyc.net)
        for group in network.groups.values():
            assert 0.35 - 1e-9 <= group.mu0 / len(group.lanes) <= 0.55 + 1e-9
        assert (config.mu0("s", True), config.mu0("l", True), config.mu0("s", False)) == (0.45, 0.35, 0.55)

    def test_departures_exclude_teleports_arrivals_and_lane_changes(self):
        estimator = self.make()
        lanes = {"drives": "A_1", "junction": "A_1", "teleports": "A_1", "arrives": "A_1", "shifts": "A_1"}
        estimator.update(0, vehicle_lanes=lanes, lane_halting={"A_1": 5})
        after = {"drives": "B_0", "shifts": "A_2"}  # "junction" is on an internal lane.
        estimator.update(1, vehicle_lanes=after, active_vehicles=["drives", "junction", "shifts"],
                         teleported=["teleports"], lane_halting={"A_1": 5})
        group = estimator.network.group_of_movement[("A", "B")]
        assert estimator._groups[group].discharged == 2
        # It reappears after the jump. Its old lane is forgotten, so nothing is counted.
        estimator.update(2, vehicle_lanes=dict(after, teleports="D_0"), lane_halting={"A_1": 5})
        assert estimator._groups[group].discharged == 2

    def test_path_eta_bounds_each_part(self):
        estimator = self.make()
        self.feed(estimator, 300, halting={"B_0": 50, "D_0": 50},
                  edge={e: EdgeObservation(self.LIMIT, 1, 0) for e in "ABDE"})
        eta, flags = estimator.path_eta(["A", "B", "D", "E"])
        assert eta == pytest.approx(350 / self.LIMIT + 1200.0)
        assert flags == dict(empty=False, censored=True, missing=True, stale=False), "lane group A was not observed"
        arcs = sum(estimator.arc_cost(u, v) for u, v in (("A", "B"), ("B", "D"), ("D", "E")))
        assert eta == pytest.approx(estimator.edge_travel_time("A")[0] + arcs)

    def test_update_is_idempotent_and_ordered(self):
        estimator = self.make()
        assert estimator.update(5, lane_halting={"B_0": 3})
        assert not estimator.update(5, lane_halting={"B_0": 90})
        assert estimator.total_halting() == 3
        with pytest.raises(ValueError):
            estimator.update(4)

    def test_queue_ratio_uses_serving_lanes(self):
        estimator = self.make()
        self.feed(estimator, 1, halting={"A_0": 5, "A_1": 2, "A_2": 0})
        assert estimator.movement_queue_ratio("A", "B") == pytest.approx(2 / (2 * 50 / 7.5))
        assert estimator.movement_queue_ratio("A", "C") == pytest.approx(5 / (50 / 7.5))

    def test_signals(self, nyc):
        estimator = LiveETAEstimator(nyc.info, nyc.net)
        network = estimator.network
        movement = next(m for m in sorted(network.serving_lanes) if 0 < network.green_share(*m) < 1)
        tls, indices = network.signal(*movement)
        phases = network._programs[tls]
        green = next(i for i, (_, s) in enumerate(phases) if any(s[j] in "gG" for j in indices))
        before = (green - 1) % len(phases)
        while any(phases[before][1][j] in "gG" for j in indices):
            before = (before - 1) % len(phases)
        assert estimator.time_to_next_green(*movement) > 0
        state = SimpleNamespace(phase=green)
        estimator._traci = SimpleNamespace(trafficlight=SimpleNamespace(
            getPhase=lambda _: state.phase, getNextSwitch=lambda _: 107.0))
        estimator.now = 100.0
        assert estimator.time_to_next_green(*movement) == 0.0
        state.phase = before
        assert estimator.time_to_next_green(*movement) >= 7.0

    def test_log_delta_is_monotone_over_the_full_range(self):
        values = [log_eta_delta(d) for d in range(-4000, 4001, 25)]
        assert np.all(np.diff(values) > 0)
        assert log_eta_delta(0) == 0 and log_eta_delta(4000) == pytest.approx(1) and log_eta_delta(9000) == 1
        assert log_eta_delta(-70) == -log_eta_delta(70)

    def test_calibration_metrics(self):
        perfect = evaluate_eta_calibration([[10, 20], [30, 25]], [[20, 40], [60, 50]])
        assert perfect["ranking_accuracy"] == 1.0 and perfect["spearman"] == pytest.approx(1.0)
        assert perfect["slope"] == pytest.approx(2.0)
        assert all(b == pytest.approx(-0.5) for b in perfect["median_relative_bias"].values())
        mixed = evaluate_eta_calibration([1, 2, 5, 5, 9, 9], [1, 2, 3, 4, 7, 7], list("aabbcc"))
        assert mixed["ranking_accuracy"] == 0.75 and mixed["ranking_pairs"] == 2
        flat = evaluate_eta_calibration([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0])
        assert flat["ranking_accuracy"] is None and (flat["n"], flat["dropped"]) == (2, 1)
        by_level = evaluate_eta_calibration([11, 20, 45], [10, 20, 90], congestion=[0, 5, 9])
        assert by_level["median_relative_bias"] == {
            "low": pytest.approx(0.1), "medium": 0.0, "high": pytest.approx(-0.5)}
        assert evaluate_eta_calibration([], [])["n"] == 0

    def test_spearman_matches_scipy(self):
        from scipy.stats import spearmanr
        rng = np.random.default_rng(0)
        x, y = rng.integers(0, 9, 80), rng.integers(1, 9, 80)
        assert evaluate_eta_calibration(x, y)["spearman"] == pytest.approx(spearmanr(x, y).statistic)


# ==========================================================================
# Candidate generation
# ==========================================================================
def feasible(info, source, target, allowed):
    """Independent check: is there a route that starts with an allowed edge and never returns?"""
    first = set(allowed) & set(info.outgoing_edges_dict[source].values())
    queue, seen = deque(first), set(first) | {source}
    while queue:
        edge = queue.popleft()
        if edge == target:
            return True
        for following in info.outgoing_edges_dict[edge].values():
            if following not in seen:
                seen.add(following)
                queue.append(following)
    return False


class TestCandidateGenerator:
    @pytest.fixture(scope="class")
    def g1(self, nyc):
        return RouteCandidateGenerator(nyc.info, nyc.net)

    @pytest.fixture(scope="class")
    def g2(self, nyc):
        return RouteCandidateGenerator(nyc.info, nyc.net, generator_mode="G2")

    def test_g1_is_the_default_and_keeps_its_defects(self, nyc, g1):
        assert g1.generator_mode == "G1"
        allowed = lane_exits(nyc.info, "-1088321123#1_0")
        found = filter_candidates_by_first_edges(
            g1.get_candidates("-1088321123#1", DEST, lambda e: 0.0, allowed_first_edges=allowed), allowed)
        assert length(nyc.info, found[0].route_edges) - length(nyc.info, found[1].route_edges) == pytest.approx(
            254.02, abs=0.01)
        assert not any(c.is_baseline for c in found), "the filter removed the baseline"
        allowed = lane_exits(nyc.info, "1027130511#0_4")
        assert filter_candidates_by_first_edges(
            g1.get_candidates("1027130511#0", DEST, lambda e: 0.0, allowed_first_edges=allowed), allowed) == []

    @pytest.mark.parametrize("lane, best", [("-1088321123#1_0", 1456.0), ("1027130511#0_4", 1486.0)])
    def test_g2_solves_the_counterexamples(self, nyc, g2, lane, best):
        source, allowed = lane.rpartition("_")[0], lane_exits(nyc.info, lane)
        candidates = g2.get_candidates(source, DEST, lambda e: 0.0, allowed_first_edges=allowed)
        assert candidates[0].is_baseline and length(nyc.info, candidates[0].route_edges) == pytest.approx(best, abs=1)
        assert filter_candidates_by_first_edges(candidates, allowed) == candidates
        assert all(c.metrics.length_delta_m >= 0 for c in candidates)

    @pytest.mark.parametrize("lane", [0, 1])
    def test_no_cycle_after_a_uturn(self, nyc, g1, g2, lane):
        source, target = "939613200#0", "396444294#0"
        allowed = set(nyc.info.outgoing_edges_dict[source].values())
        old = g1.get_candidates(source, target, lambda e: 0.0, allowed_first_edges=allowed)
        assert any(c.route_edges.count(source) > 1 for c in old), "the G1 defect"
        for exits in (allowed, lane_exits(nyc.info, "{}_{}".format(source, lane))):
            for c in g2.get_candidates(source, target, lambda e: 0.0, allowed_first_edges=exits):
                assert len(set(c.route_edges)) == len(c.route_edges)

    def test_g2_on_random_edges_lanes_and_traffic(self, nyc, g2):
        """Never cyclic, always feasible, never empty without reason, baseline first."""
        estimator = LiveETAEstimator(nyc.info, nyc.net)
        live = RouteCandidateGenerator(nyc.info, nyc.net, generator_mode="G2", live_eta_estimator=estimator)
        rng, empty = random.Random(11), 0
        estimator.update(0, lane_halting={lane: rng.choice([0, 0, 5, 15]) for lane in estimator.network.group_of_lane})
        for _ in range(500):
            source, target = rng.sample(nyc.info.edge_list, 2)
            allowed = lane_exits(nyc.info, rng.choice(nyc.info.edge_lane_ids[source]))
            density = {e: rng.random() * 3 for e in nyc.info.edge_list}
            for generator in (g2, live):
                found = generator.get_candidates(source, target, density.get, allowed_first_edges=allowed)
                assert bool(found) == feasible(nyc.info, source, target, allowed)
                if not found:
                    empty += 1
                    continue
                routes = [tuple(c.route_edges) for c in found]
                assert len(set(routes)) == len(routes) <= 4
                assert [c.is_baseline for c in found] == [True] + [False] * (len(found) - 1)
                for route in routes:
                    assert (route[0], route[-1]) == (source, target) and route[1] in allowed
                    assert len(set(route)) == len(route)
                    assert all(v in nyc.info.outgoing_edges_dict[u].values() for u, v in zip(route, route[1:]))
                assert min(c.metrics.length_delta_m for c in found) == 0.0
        assert empty > 0

    def test_baseline_flag_survives_reordering(self, g2):
        candidates = g2.get_candidates("1027130511#0", DEST, lambda e: 0.0)
        assert len(candidates) > 1
        assert [c for c in reversed(candidates) if c.is_baseline] == [candidates[0]]

    def test_relative_features_use_the_feasible_baseline(self, nyc, g2):
        allowed = lane_exits(nyc.info, "-1088321123#1_0")
        density = {e: i % 7 / 2 for i, e in enumerate(nyc.info.edge_list)}
        base, *others = g2.get_candidates("-1088321123#1", DEST, density.get, allowed_first_edges=allowed)
        assert others
        for c in others:
            for name in ("eta_ff", "eta_live"):
                assert getattr(c.metrics, name + "_delta_s") == (
                    getattr(c.metrics, name + "_s") - getattr(base.metrics, name + "_s"))
            assert c.metrics.length_delta_m == c.metrics.length_m - base.metrics.length_m
            assert c.metrics.mean_density_relief == base.metrics.mean_density_raw - c.metrics.mean_density_raw
            assert c.metrics.first_edge_relief == (
                base.metrics.first_edge_density_raw - c.metrics.first_edge_density_raw)

    def test_live_shortest_route_is_included(self):
        estimator = LiveETAEstimator(diamond())
        generator = RouteCandidateGenerator(diamond(), k_routes=2, generator_mode="G2", live_eta_estimator=estimator)
        for step in range(60):
            estimator.update(step, lane_halting={lane: 9 * (lane == "B_0") for lane in estimator.network.group_of_lane})
        base, other = generator.get_candidates("A", "E", lambda e: 0.0)
        assert base.route_edges[1] == "B" and other.route_edges[1] == "C"
        assert base.metrics.eta_live_s > other.metrics.eta_live_s and other.metrics.eta_live_delta_s < 0
        assert base.metrics.movement_queue_ratio == pytest.approx(9 / (100 / 7.5))
        assert generator.get_candidates("A", "E", lambda e: 0.0, allowed_first_edges={"B"})[0].route_edges[1] == "B"

    def test_live_route_is_optimal_and_never_dropped(self, nyc):
        """With k=2, nothing found by the live policy can beat the pinned live route."""
        estimator, rng = LiveETAEstimator(nyc.info, nyc.net), random.Random(5)
        for step in range(30):
            estimator.update(step, lane_halting={l: rng.choice([0, 0, 4, 12]) for l in estimator.network.group_of_lane})
        generator = RouteCandidateGenerator(
            nyc.info, nyc.net, k_routes=2, generator_mode="G2", live_eta_estimator=estimator)
        policy = DijkstraPolicy(nyc.info, "live_eta", explicit_route=True, live_eta_estimator=estimator)
        checked = 0
        for _ in range(80):
            source, target = rng.sample(nyc.info.edge_list, 2)
            best = policy.shortest_route(source, target)
            if best is None:
                continue
            checked += 1
            found = generator.get_candidates(source, target, lambda e: 0.0)
            assert min(c.metrics.eta_live_s for c in found) == pytest.approx(estimator.path_eta(best)[0])
        assert checked > 40

    def test_only_uturn_feasible(self, nyc, g2):
        uturn = lane_exits(nyc.info, "939613200#0_1")
        assert uturn == {"-1088321123#1"}
        forced = g2.get_candidates("939613200#0", DEST, lambda e: 0.0, allowed_first_edges=uturn)
        assert forced and all(c.only_uturn_feasible and c.metrics.contains_uturn for c in forced)
        free = g2.get_candidates("939613200#0", DEST, lambda e: 0.0)
        assert not any(c.only_uturn_feasible for c in free)

    def test_empty_set_means_nothing_is_feasible(self, g2):
        assert g2.get_candidates("1027130511#0", DEST, lambda e: 0.0, allowed_first_edges=set()) == []

    def test_schema_v2(self, nyc):
        generator = RouteCandidateGenerator(nyc.info, nyc.net, generator_mode="G2", schema_version="v2")
        candidates = generator.get_candidates("1027130511#0", DEST, lambda e: 1.0)
        assert all(c.features.shape == (22,) for c in candidates)
        with pytest.raises(ValueError):
            RouteCandidateGenerator(nyc.info, generator_mode="G3")


# ==========================================================================
# Loop safety
# ==========================================================================
class TestLoopSafety:
    DISTANCE = {"A": 500.0, "B": 400.0, "C": 450.0, "D": 300.0}

    def test_fires_on_revisit(self):
        assert has_revisit_without_progress(["A", "B", "C", "A"], self.DISTANCE)
        assert has_revisit_without_progress(["A", "B", "C", "B"], self.DISTANCE)

    def test_silent_without_revisit(self):
        assert not has_revisit_without_progress(["A", "C", "B", "D"], self.DISTANCE)
        assert not has_revisit_without_progress(["D", "B", "A"], self.DISTANCE), "driving away is no revisit"
        assert not has_revisit_without_progress(["A", "B", "B"], self.DISTANCE), "still on the same edge"

    def test_unknown_distances_stay_silent(self):
        assert not has_revisit_without_progress(["A", "B", "A"], None)
        assert not has_revisit_without_progress(["X", "B", "X"], self.DISTANCE)
        assert not has_revisit_without_progress_history([("A", 0, math.inf), ("B", 1, 5.0), ("A", 2, math.inf)])
        assert not has_revisit_without_progress([], self.DISTANCE)

    @pytest.mark.parametrize("remaining, fires", [(400.0, False), (460.0, False), (465.0, True), (520.0, True)])
    def test_history_compares_with_the_best_distance(self, remaining, fires):
        history = [("A", 0, 500.0), ("B", 10, 480.0), ("A", 30, remaining)]
        assert has_revisit_without_progress_history(history, progress_slack=20.0) is fires
        assert has_revisit_without_progress(history) is fires

    def test_best_distance_from_before_the_window(self):
        history = [("A", 0, 500.0), ("B", 10, 480.0), ("A", 30, 400.0)]
        assert not has_revisit_without_progress_history(history)
        assert has_revisit_without_progress_history(history, best_distance_seen=410.0)

    def test_long_stay_is_one_visit(self):
        assert not has_revisit_without_progress_history([("A", t, 500.0) for t in range(5)])
        history = [("A", 0, 500.0), ("B", 1, 480.0), ("A", 2, 500.0), ("A", 3, 495.0)]
        assert has_revisit_without_progress_history(history)

    def test_transition_signal(self):
        history = deque(["A", "B", "C"], maxlen=12)
        degree = dict.fromkeys("ABCD", 2)
        assert transition_signal(history, "A", degree, self.DISTANCE)["revisit_without_progress"]
        assert not transition_signal(history, "D", degree, self.DISTANCE)["revisit_without_progress"]


# ==========================================================================
# Dijkstra
# ==========================================================================
def vehicle(edge, destination, vid="v"):
    result = Vehicle(vid, destination, 0.0, 1e9)
    result.current_edge = edge
    return result


class TestDijkstra:
    @pytest.fixture
    def fake_traci(self, monkeypatch):
        calls = SimpleNamespace(time=0.0, reads=0, travel_time={})

        def travel_time(edge):
            calls.reads += 1
            value = calls.travel_time.get(edge)
            if value is None:
                raise RuntimeError("no data")
            return value

        monkeypatch.setattr(dijkstra_module, "traci", SimpleNamespace(
            simulation=SimpleNamespace(getTime=lambda: calls.time), edge=SimpleNamespace(getTraveltime=travel_time)))
        return calls

    def test_fallback_is_seconds_not_metres(self, fake_traci, nyc):
        assert DijkstraPolicy(diamond(), "traveltime")._edge_weight("B") == pytest.approx(100 / 8.33)
        edge = nyc.info.edge_list[0]
        assert DijkstraPolicy(nyc.info, "traveltime", net=nyc.net)._edge_weight(edge) == pytest.approx(
            nyc.info.edge_length_dict[edge] / nyc.net.getEdge(edge).getSpeed())
        for bad in (float("inf"), float("nan"), 0.0, -1.0):
            fake_traci.travel_time = {"B": bad}
            assert DijkstraPolicy(diamond(), "traveltime")._edge_weight("B") == pytest.approx(100 / 8.33)

    def test_failed_query_does_not_repel_vehicles(self, fake_traci):
        """In metres, B (100) looked slower than C (50 s), although it takes 12 s."""
        fake_traci.travel_time = {"A": 5.0, "C": 50.0, "D": 12.0, "E": 12.0}
        policy = DijkstraPolicy(diamond(), "traveltime", explicit_route=True)
        assert policy.make_decisions([vehicle("A", "E")], None) == {"v": ["A", "B", "D", "E"]}

    def test_weights_are_read_once_per_step(self, fake_traci):
        fake_traci.travel_time = dict.fromkeys("ABCDE", 10.0)
        policy = DijkstraPolicy(diamond(), "traveltime", explicit_route=True)
        policy.make_decisions([vehicle("A", "E", str(i)) for i in range(20)], None)
        assert fake_traci.reads == 4, "one read for each edge except the start"
        fake_traci.time, fake_traci.travel_time["B"] = 1.0, 99.0
        assert policy.make_decisions([vehicle("A", "E")], None)["v"][1] == "C", "the cache must expire"
        policy.refresh_step_cache(2)
        assert policy._weight_cache == {}

    def test_explicit_routes(self, nyc):
        rng, times = random.Random(2), LaneNetwork(nyc.info, nyc.net)
        distance = DijkstraPolicy(nyc.info, explicit_route=True)
        free_flow = DijkstraPolicy(nyc.info, "freeflow_time", explicit_route=True, net=nyc.net)
        checked = 0
        for _ in range(60):
            source, target = rng.sample(nyc.info.edge_list, 2)
            routes = [p.make_decisions([vehicle(source, target)], None).get("v") for p in (distance, free_flow)]
            path, _ = nyc.net.getShortestPath(
                nyc.net.getEdge(source), nyc.net.getEdge(target), vClass="passenger", includeFromToCost=True)
            if path is None:
                assert routes == [None, None], "unreachable: keep the current route"
                continue
            checked += 1
            for route in routes:
                assert (route[0], route[-1]) == (source, target) and len(set(route)) == len(route)
            assert length(nyc.info, routes[0]) <= length(nyc.info, [e.getID() for e in path]) + 1e-6
            assert sum(map(times.free_flow_time, routes[1])) <= sum(map(times.free_flow_time, routes[0])) + 1e-9
        assert checked > 30

    def test_live_eta_avoids_a_queue(self, fake_traci):
        estimator = LiveETAEstimator(diamond())
        policy = DijkstraPolicy(diamond(), "live_eta", explicit_route=True, live_eta_estimator=estimator)
        estimator.update(0, lane_halting={"B_0": 0})
        assert policy.make_decisions([vehicle("A", "E")], None)["v"][1] == "B"
        for step in range(1, 60):
            estimator.update(step, lane_halting={"B_0": 9})
        fake_traci.time = 59.0
        assert policy.make_decisions([vehicle("A", "E")], None)["v"] == ["A", "C", "D", "E"]

    def test_estimator_is_updated_without_vehicles(self, fake_traci, monkeypatch):
        estimator, steps = LiveETAEstimator(diamond()), []
        monkeypatch.setattr(estimator, "update", lambda step, api: steps.append(step))
        policy = DijkstraPolicy(diamond(), "live_eta", explicit_route=True, live_eta_estimator=estimator)
        for fake_traci.time in (0.0, 1.0):
            assert policy.make_decisions([], None) == {}
        assert steps == [0.0, 1.0]

    def test_legacy_target_is_unchanged(self):
        info = diamond()
        assert DijkstraPolicy(info).make_decisions([vehicle("A", "E")], info) == {"v": "D"}, "140 m ahead"

    def test_invalid_options(self):
        for kwargs in ({"weight_mode": "speed"}, {"weight_mode": "live_eta"}, {"weight_mode": "freeflow_time"}):
            with pytest.raises(ValueError):
                DijkstraPolicy(diamond(), **kwargs)


# ==========================================================================
# Matched executor
# ==========================================================================
class FakeVehicles:
    """The TraCI calls that MatchedCandidateController makes, on the diamond."""

    def __init__(self, monkeypatch, lane="A_1", lane_index=1, speed=8.0, position=0.0):
        self.time, self.route, self.waiting = 0.0, ["A", "B", "D", "E"], 0.0
        self.lane, self.lane_index, self.speed, self.position = lane, lane_index, speed, position
        self.lane_changes = []
        api = SimpleNamespace(
            TraCIException=RuntimeError,
            simulation=SimpleNamespace(getTime=lambda: self.time),
            lane=SimpleNamespace(getLength=lambda lane: 50.0),
            vehicle=SimpleNamespace(
                getRoute=lambda v: tuple(self.route), getRouteIndex=lambda v: 0,
                getWaitingTime=lambda v: self.waiting, getLaneID=lambda v: self.lane,
                getLaneIndex=lambda v: self.lane_index, getLanePosition=lambda v: self.position,
                getSpeed=lambda v: self.speed, changeLane=lambda v, lane, t: self.lane_changes.append(lane)))
        monkeypatch.setattr(matched_module, "traci", api)
        monkeypatch.setattr("core.junction_decision_engine.traci", api)


class TestMatchedExecutor:
    def controller(self, rules, queue_on_b=0):
        info = diamond({"A": 100.0})
        info.edge_vehicle_count = {}
        estimator = LiveETAEstimator(info)
        estimator.update(-1000, lane_halting=dict.fromkeys(estimator.network.group_of_lane, 0))
        estimator.update = lambda *args, **kwargs: False
        estimator._groups["B_0"].queue = queue_on_b
        generator = RouteCandidateGenerator(info, generator_mode="G2", live_eta_estimator=estimator)
        net = SimpleNamespace(getEdge=lambda e: SimpleNamespace(allows=lambda c: True))
        controller = matched_module.MatchedCandidateController(
            info, net, generator, matched_module.select_live_eta, estimator, rules)
        estimator.now = -1000.0
        return controller

    def test_legacy_cadence_starts_on_the_fifth_edge(self, monkeypatch):
        FakeVehicles(monkeypatch)
        controller = self.controller(matched_module.LEGACY_CADENCE, queue_on_b=30)
        for seen in range(1, 6):
            controller._edge.clear()  # Pretend that each call is on a new edge.
            assert bool(controller.make_decisions([vehicle("A", "E")], None)) is (seen == 5)

    def test_first_branch_decides_at_once_or_waits_for_a_choice(self, monkeypatch):
        world = FakeVehicles(monkeypatch, speed=0.0)
        controller = self.controller(matched_module.FIRST_BRANCH, queue_on_b=30)
        assert controller.make_decisions([vehicle("A", "E")], None) == {}, "standing on a lane that only serves B"
        assert controller.metrics["no_choice_yet"] == 1
        assert not controller.should_control_vehicle("v", None, 0)
        world.time, world.speed = 5.0, 8.0
        assert controller.should_control_vehicle("v", None, 5)
        assert controller.make_decisions([vehicle("A", "E")], None) == {"v": ["A", "C", "D", "E"]}
        world.time = 60.0
        assert not controller.should_control_vehicle("v", None, 60), "the first decision is made"

    def test_hysteresis(self, monkeypatch):
        FakeVehicles(monkeypatch)
        # C is 12 s longer. A queue of 10 on B costs 18 s: a gain of 6 s is not enough.
        controller = self.controller(matched_module.FINALIST_RULES, queue_on_b=10)
        assert controller.make_decisions([vehicle("A", "E")], None) == {}
        assert controller.metrics["held_by_hysteresis"] == 1
        assert self.controller(matched_module.FINALIST_RULES, queue_on_b=30).make_decisions([vehicle("A", "E")], None)

    def test_dwell_starts_only_when_the_route_was_installed(self, monkeypatch):
        world = FakeVehicles(monkeypatch)
        for installed in (True, False):
            controller = self.controller(matched_module.FINALIST_RULES, queue_on_b=30)
            world.time, world.route = 0.0, ["A", "B", "D", "E"]
            route = controller.make_decisions([vehicle("A", "E")], None)["v"]
            assert controller.metrics["route_changes_installed"] == 0, "SUMO has not answered yet"
            controller.on_route_apply_result("v", route, installed, route if installed else world.route)
            world.time = 10.0
            if installed:
                world.route = route
                controller.estimator._groups["C_0"].queue = 200  # Now B looks better again.
            controller._edge.clear()
            again = controller.make_decisions([vehicle("A", "E")], None)
            assert bool(again) is not installed, "a failed route is retried, a new one is kept for 20 s"
            assert controller.metrics["held_by_dwell"] == int(installed)
            assert controller.metrics["route_changes_failed"] == int(not installed)
            assert controller.metrics["route_changes_installed"] == int(installed)

    def test_stall_replanning(self, monkeypatch):
        world = FakeVehicles(monkeypatch, lane="A_0", lane_index=0, speed=0.0, position=99.0)
        controller = self.controller(matched_module.FINALIST_RULES, queue_on_b=30)
        controller._decided.add("v")
        controller._last_switch["v"] = -1.0
        world.waiting = 60.0
        assert not controller.should_control_vehicle("v", None, 0)
        world.waiting = 61.0
        assert controller.should_control_vehicle("v", None, 0)
        assert controller.make_decisions([vehicle("A", "E")], None)["v"][1] == "C", "ignores the dwell time"
        world.lane, world.lane_index = "A_1", 1  # This lane only serves the blocked turn.
        assert controller.make_decisions([vehicle("A", "E")], None) == {}
        assert controller.metrics["stalled_no_option"] == 1
        assert not controller.should_control_vehicle("v", None, 0), "retries are limited"

    def test_lane_support_uses_the_nearest_lane(self, monkeypatch):
        world = FakeVehicles(monkeypatch, lane="A_0", lane_index=0)
        self.controller(matched_module.FINALIST_RULES).make_decisions([vehicle("A", "E")], None)
        assert world.lane_changes == [1]

    def test_hash_split(self, nyc):
        strata = sp.build_stratum_map(nyc.net)
        generator = RouteCandidateGenerator(nyc.info, nyc.net, generator_mode="G2")
        controller = matched_module.HashSplitController(nyc.info, generator)
        target = "396444294#15"
        assert strata[target] == "L_2f"
        origin = next(e for e in nyc.info.edge_list if len({
            tuple(controller.route_for(str(i), e, target) or ()) for i in range(20)}) > 1)
        routes = [controller.route_for(str(i), origin, target) for i in range(400)]
        feeders = [route[-2] for route in routes]
        assert all(r[0] == origin and r[-1] == target and len(set(r)) == len(r) for r in routes)
        capacity = {f: generator.lane_network.capacity(f, target) for f in set(feeders)}
        assert len(capacity) == 2
        for feeder, value in capacity.items():
            assert feeders.count(feeder) / 400 == pytest.approx(value / sum(capacity.values()), abs=0.08)
        again = matched_module.HashSplitController(nyc.info, generator)
        assert routes[:50] == [again.route_for(str(i), origin, target) for i in range(50)]


# ==========================================================================
# Statistics
# ==========================================================================
class TestStatsProtocol:
    def test_seed_blocks(self):
        sp.validate_seed_blocks()
        expected = {"TRAIN": (20000, 24999), "DEV-cal": (30000, 30199), "DEV": (30200, 30999),
                    "DEV-ext": (34000, 34999), "VAL-select": (31000, 31999), "VAL-compare": (32000, 33999),
                    "TEST": (40000, 44999)}
        assert {b.name: (b.first, b.last) for b in sp.SEED_BLOCKS.values()} == expected
        seeds = [seed for block in sp.SEED_BLOCKS.values() for seed in block.seeds]
        assert len(set(seeds)) == len(seeds)
        assert sp.USED_SEED_RANGES == ((0, 149), (4010, 4019), (6000, 6029), (7000, 7399), (8000, 8199))
        assert not set(seeds) & {s for first, last in sp.USED_SEED_RANGES for s in range(first, last + 1)}
        assert sp.block_of_seed(30200) == "DEV" and sp.block_of_seed(6001) is None
        for bad in (sp.SeedBlock("x", 24999, 25001), sp.SeedBlock("x", 8199, 8300)):
            with pytest.raises(ValueError):
                sp.validate_seed_blocks((*sp.SEED_BLOCKS.values(), bad))

    def test_training_pools_are_disjoint(self):
        pools = [set(sp.training_seed_pool(k)) for k in range(10)]
        assert len(set.union(*pools)) == 5000
        with pytest.raises(ValueError):
            sp.training_seed_pool(10)

    def test_frozen_seeds(self, tmp_path):
        classify = lambda seed: sp.ScenarioInfo("d%d" % (seed % 7), ["L_2f", "L_1f", "M", "X"][seed % 4])
        quotas = {"DEV": {"L_2f": 2, "M": 3}, "DEV-cal": {sp.NATURAL: 4}}
        frozen = sp.freeze_seeds(classify, quotas)
        assert frozen.seeds("DEV") == [30200, 30202, 30204, 30206, 30210]
        assert frozen.seeds("DEV", ["M"]) == [30202, 30206, 30210]
        assert frozen.seeds("DEV-cal") == [30000, 30001, 30002, 30004], "natural mix without X"
        path = tmp_path / "seeds.json"
        frozen.save(path)
        assert sp.FrozenSeeds.load(path) == frozen
        with pytest.raises(FileExistsError):
            frozen.save(path)
        path.write_text(path.read_text().replace("30202", "30203"))
        with pytest.raises(ValueError):
            sp.FrozenSeeds.load(path)
        with pytest.raises(ValueError):
            sp.freeze_seeds(classify, {"DEV-cal": {"L_2f": 51}})

    def test_classifier_matches_the_generator(self, tmp_path):
        from core.target_vehicles_generation_protocols import target_vehicles_generator
        classify, generator = sp.pattern2_classifier(NYC), target_vehicles_generator(NYC)
        for seed in (30207, 88):
            run_dir = tmp_path / str(seed)
            run_dir.mkdir()
            vehicles = generator.generate_vehicles(
                5, 5, 2, None, NYC, spawn_interval=0.5, seed=seed, run_dir=str(run_dir), exclude_same_edge=True)
            assert classify(seed).destination == vehicles[0].destination
        assert classify(88).stratum == "X" and classify(30207).stratum == "L_2f"

    @pytest.mark.parametrize("lower, upper, category", [
        (-10, -2, sp.BETTER), (-40, -20, sp.BETTER), (2, 10, sp.WORSE), (16, 40, sp.WORSE),
        (-14, 14, sp.EQUIVALENT), (0, 14, sp.EQUIVALENT), (-14, 0, sp.EQUIVALENT),
        (-10, 30, sp.REPLANNER_NONINFERIOR), (-14, 15, sp.REPLANNER_NONINFERIOR),
        (-20, 10, sp.UNRESOLVED), (-15, 10, sp.UNRESOLVED), (-50, 50, sp.UNRESOLVED), (-100, 0, sp.UNRESOLVED)])
    def test_outcome_categories(self, lower, upper, category):
        assert sp.classify_outcome(lower, upper) == category

    def test_categories_are_exclusive_and_exhaustive(self):
        d, seen = 15.0, set()
        for lower in np.arange(-40, 41, 2.5):
            for upper in np.arange(lower, 41, 2.5):
                category = sp.classify_outcome(lower, upper)
                seen.add(category)
                conditions = {
                    sp.BETTER: upper < 0, sp.WORSE: lower > 0,
                    sp.EQUIVALENT: lower <= 0 <= upper and lower > -d and upper < d,
                    sp.REPLANNER_NONINFERIOR: lower <= 0 and lower > -d and upper >= d,
                    sp.UNRESOLVED: lower <= -d and upper >= 0}
                assert [name for name, holds in conditions.items() if holds] == [category]
        assert seen == set(sp.CATEGORIES)
        for bad in ((1, 0), (float("nan"), 1), (0, float("inf"))):
            with pytest.raises(ValueError):
                sp.classify_outcome(*bad)

    @staticmethod
    def records(effects, rng, noise=5.0, train_seeds=(0,), per_stratum=30, destinations=10, sumo=1, seed_effect=None):
        return [
            sp.PairedDifference(effect + (seed_effect or {}).get(k, 0.0) + rng.normal(0, noise), stratum,
                                "{}{}".format(stratum, j % destinations), "{}-{}".format(stratum, j), k, s)
            for stratum, effect in effects.items() for k in train_seeds for j in range(per_stratum)
            for s in range(sumo)]

    def test_estimator_recovers_the_weighted_effect(self):
        effects = {"L_2f": -100.0, "L_1f": 40.0, "M": -10.0, "X": 5000.0}
        records = self.records(effects, np.random.default_rng(1), sumo=2)
        truth = (28 * -100 + 14 * 40 + 81 * -10) / 123
        result = sp.stratified_estimate(records, draws=2000)
        assert result.estimate == pytest.approx(truth, abs=1.5)
        assert result.lower < truth < result.upper and result.upper - result.lower < 8
        assert result.stress_mean == pytest.approx(5000, abs=5) and result.stress_scenarios == 30
        assert result.p_value < 0.01 and sum(result.weights.values()) == pytest.approx(1)
        assert sum(sp.NYC_WEIGHTS.values()) == pytest.approx(1)

    def test_weights_do_not_depend_on_sample_sizes(self):
        rows = [sp.PairedDifference(1.0, "L_2f", "a", i) for i in range(50)]
        rows += [sp.PairedDifference(0.0, "L_1f", "b", 100), sp.PairedDifference(0.0, "M", "c", 101)]
        result = sp.stratified_estimate(rows, draws=50)
        assert result.estimate == pytest.approx(28 / 123) and len(result.warnings) == 3

    def test_shared_destinations_widen_the_interval(self):
        rng = np.random.default_rng(0)
        shift = {d: rng.normal(0, 50) for d in range(6)}
        rows = [sp.PairedDifference(shift[j % 6], "M", str(j % 6), j) for j in range(120)]
        weights = {"M": 1.0}
        clustered = sp.stratified_estimate(rows, weights, draws=2000)
        naive = sp.stratified_estimate([r._replace(destination=str(r.scenario)) for r in rows], weights, draws=2000)
        assert clustered.upper - clustered.lower > 2.5 * (naive.upper - naive.lower)

    def test_training_seeds_are_resampled_across_strata(self):
        effects = dict.fromkeys(sp.PRIMARY_STRATA, 0.0)
        shifts = {0: -30.0, 1: 0.0, 2: 30.0}
        result = sp.stratified_estimate(self.records(
            effects, np.random.default_rng(2), train_seeds=(0, 1, 2), seed_effect=shifts), draws=3000)
        assert result.upper - result.lower > 45, "the seed effect is common to all strata and must not average out"
        assert [result.train_seed_means[k] for k in (0, 1, 2)] == pytest.approx([-30, 0, 30], abs=3)

    def test_estimator_rejects_bad_designs(self):
        rows = self.records({"M": 0.0}, np.random.default_rng(0), train_seeds=(0, 1))
        with pytest.raises(ValueError, match="No data"):
            sp.stratified_estimate(rows, draws=10)
        assert sp.stratified_estimate(rows, draws=10, renormalize_missing=True).weights == {"M": 1.0}
        with pytest.raises(ValueError, match="Incomplete"):
            sp.stratified_estimate(rows[:-1], {"M": 1.0}, draws=10)
        with pytest.raises(ValueError, match="finite"):
            sp.stratified_estimate([rows[0]._replace(difference=float("nan"))], {"M": 1.0})
        with pytest.raises(ValueError, match="X"):
            sp.stratified_estimate(rows, {"M": 0.9, "X": 0.1})

    def test_t_interval(self):
        mean, lower, upper = sp.seed_t_interval([-10.0, -20.0, -30.0])
        assert mean == -20 and upper - mean == pytest.approx(4.302653 * 10 / math.sqrt(3), rel=1e-5)
        assert mean - lower == pytest.approx(upper - mean)
        with pytest.raises(ValueError):
            sp.seed_t_interval([1.0])

    def test_holm(self):
        result = sp.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
        assert {k: v["p_adjusted"] for k, v in result.items()} == pytest.approx(
            {"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
        assert {k for k, v in result.items() if v["reject"]} == {"a", "d"}
        assert sp.holm_bonferroni({"a": 0.9, "b": 0.8})["a"]["p_adjusted"] == 1.0

    def test_power_reproduces_the_plan(self):
        plan = sp.PowerPlan({"L": sp.StratumPlan(0.27, 150, 40), "M": sp.StratumPlan(0.73, 40, 60)}, 3)
        assert plan.standard_error == pytest.approx(10.9, abs=0.05)
        assert plan.minimum_detectable_effect() == pytest.approx(31, abs=0.5)
        assert [plan.power(e) for e in (-15, -25, -40)] == pytest.approx([0.28, 0.63, 0.96], abs=0.006)

    def test_power_with_clusters(self):
        single = sp.PowerPlan({"L": sp.StratumPlan(1.0, 150, 120)})
        clustered = sp.PowerPlan({"L": sp.StratumPlan(1.0, 150, 120, 30, 0.5)})
        assert clustered.standard_error == pytest.approx(single.standard_error * math.sqrt(2.5))
        # Only 30 destinations exist: with a correlation of 0.5, more scenarios barely help.
        assert clustered.scenario_scale_for(-25) is None
        scale = single.scenario_scale_for(-25)
        assert single.scaled(scale).power(-25) == pytest.approx(0.8, abs=1e-6)

    def estimate(self, mean, noise=1.0):
        rows = self.records({"M": mean}, np.random.default_rng(0), noise=noise)
        return sp.stratified_estimate(rows, {"M": 1.0}, draws=1000)

    def test_guardrails(self):
        good = {"stalled_veh_s": self.estimate(0.0), "p90": self.estimate(2.0), "bg_delay": self.estimate(-3.0),
                "teleports": self.estimate(-0.5, 0.1), "unfinished": self.estimate(0.0, 0.0005)}
        reference = {"stalled_veh_s": 1000.0}
        primary, up = self.estimate(-20.0), self.estimate(3.0)
        teleport = {"TS1": self.estimate(-10.0), "TS2": self.estimate(-12.0)}
        unmatched = sp.check_guardrails(good, reference, primary, teleport)
        assert unmatched["claim_blockers"] == ["matched reference verified"] and not unmatched["claim_allowed"]
        result = sp.check_guardrails(good, reference, primary, teleport, matched_reference_verified=True)
        assert result["claim_allowed"] and result["all_guardrails_passed"]
        assert result["guardrails"]["stalled_veh_s"]["margin"] == 50.0

        def check(*args):
            return sp.check_guardrails(*args, matched_reference_verified=True)

        flipped = check(good, reference, primary, dict(teleport, TS1=up))
        assert flipped["sign_survives"] == {"TS1": False, "TS2": True} and not flipped["claim_allowed"]
        failed = check(dict(good, teleports=self.estimate(4.0)), reference, primary, teleport)
        assert failed["any_guardrail_failed"] and not failed["claim_allowed"]
        offset = self.estimate(0.0, 60.0).estimate
        uncertain = self.estimate(25.0 - offset, 60.0)  # 25 s: inside the 30 s margin, but not reliably.
        noisy = check(dict(good, p90=uncertain), reference, primary, teleport)
        assert noisy["guardrails"]["p90"]["status"] == sp.NOT_ESTABLISHED and not noisy["claim_allowed"]
        partial = check({"p90": good["p90"]})
        assert partial["guardrails"]["teleports"]["status"] == sp.NOT_ESTABLISHED
        assert not partial["claim_allowed"], "missing evidence never passes"
        with pytest.raises(ValueError):
            sp.check_guardrails(good, reference, primary, {"TS1": up})


# ==========================================================================
# Evaluation suite
# ==========================================================================
def plan(*argv):
    return eval_suite.plan_runs(eval_suite.build_parser().parse_args([str(a) for a in argv]))


class TestEvalSuite:
    def test_all_arms_of_the_plan_exist(self):
        assert {"A0-leg", "A0", "A0t", "A2-leg", "A2m", "A3", "A4-G1", "A4-G2", "A4f", "A4e", "A4*", "A5", "A6", "A8",
                "A8d", "A8m", "A9"} <= set(eval_suite.ARMS)
        for _, candidate, reference, _ in eval_suite.CONTRASTS:
            assert candidate in eval_suite.ARMS and reference in eval_suite.ARMS
        with pytest.raises(ValueError):
            eval_suite.get_arm("A7")

    def test_factory(self, nyc, monkeypatch):
        monkeypatch.chdir(REPO)
        built = {name: eval_suite.build_controller(name, nyc.info, nyc.net, {}, NYC)
                 for name in eval_suite.ARMS if name not in ("A8m-noA", "A8m-noB", "L*")}
        with pytest.raises(ValueError, match="checkpoint"):
            eval_suite.build_controller("L*", nyc.info, nyc.net, {}, NYC)
        assert built["A4f"].generator.live_eta_estimator is not None, "proposes what A4-G2 proposes"
        assert (built["A0"].weight_mode, built["A0t"].weight_mode, built["A3"].weight_mode) == (
            "distance", "freeflow_time", "live_eta")
        assert built["A0"].explicit_route and not built["A0-leg"].explicit_route
        assert built["A4-G1"].generator.generator_mode == "G1" and built["A4-G2"].generator.generator_mode == "G2"
        assert built["A2m"].selector is matched_module.select_baseline
        assert built["A4e"].rules.first_meaningful_branch and built["A4e"].rules.switch_gain_s == 0
        rules = built["A4*"].rules
        assert (rules.min_dwell_s, rules.switch_gain_s, rules.stall_wait_s, rules.lane_support) == (20, 15, 60, True)
        assert built["A2-leg"]._force_index0 and not built["A8"]._force_index0
        policy = built["A8m-noAB"].policy
        assert not policy._throttle_config.enabled and not policy._reservation_field.enabled
        assert built["A8m"].policy._throttle_config.enabled
        weights = [next(built[a].policy.actor.parameters()) for a in ("A6", "A8m")]
        assert not (weights[0] == weights[1]).all()

    def test_mappo_sees_the_insertion_time(self, nyc, monkeypatch):
        """StrSumo keeps start_time as the release, but the actor was trained on the insertion."""
        monkeypatch.chdir(REPO)
        car = vehicle("A", "E")
        policy = eval_suite.build_controller("A8", nyc.info, nyc.net, {"v": car}, NYC)
        assert policy.vehicles["v"].start_time == 0.0
        car.actual_depart_time = 629.0
        assert policy.vehicles["v"].start_time == 629.0 and car.start_time == 0.0

    def test_planning(self):
        runs = plan("--mode", "g0-smoke")
        assert {r.arm for r in runs} == set(eval_suite.SMOKE_ARMS) and {r.hash_seed for r in runs} == {0, 11}
        assert {r.scenario_seed for r in plan("--mode", "dev-cal")} <= set(range(30000, 30200))
        assert all(r.calibrate for r in plan("--mode", "dev-cal"))
        # 30207 is in L_2f and 30200 in M: three SUMO seeds against one, and A9 only in L_2f.
        runs = plan("--mode", "attribution", "--seeds", 30200, 30207)
        assert [r.sumo_replicate for r in runs if r.arm == "A9"] == [0, 1, 2]
        assert len([r for r in runs if r.arm == "A3"]) == 4 and len([r for r in runs if r.arm == "A5"]) == 12
        assert len({r.run_id for r in runs}) == len(runs)
        everything = plan("--mode", "attribution")
        assert len({r.scenario_seed for r in everything}) == 60
        assert {sp.block_of_seed(r.scenario_seed) for r in everything} == {"DEV"}

    def test_test_block_is_locked(self):
        with pytest.raises(SystemExit):
            plan("--seeds", 40000)
        assert plan("--seeds", 40000, "--open-test-block")

    def test_contrasts(self):
        results = [
            {"arm": arm, "scenario_seed": seed, "sumo_replicate": 0, "policy_seed": p, "stratum": stratum,
             "destination": "d%d" % seed, "problems": [], "mean_cost": base + seed + 10 * p}
            for seed, stratum in enumerate(["L_2f", "L_2f", "L_1f", "L_1f", "M", "M"])
            for arm, base, policies in (("A8m", 400, (0,)), ("A5", 420, (0, 1)), ("A9", 100, (0,)), ("A0t", 500, (0,)))
            for p in policies]
        rows = {(r["candidate"], r["reference"]): r for r in eval_suite.compute_contrasts(results, draws=100)}
        assert rows[("A8m", "A5")]["estimate"] == pytest.approx(-25.0)
        assert rows[("A8m", "A5")]["category"] == sp.BETTER
        assert rows[("A9", "A0t")]["stratum_scenarios"] == {"L_2f": 2}
        assert set(rows) == {("A8m", "A5"), ("A9", "A0t")}
        single = eval_suite.compute_contrasts([r for r in results if r["scenario_seed"] == 4], draws=100)
        assert single[0]["category"] is None, "one scenario must not give a verdict"

    def test_checks(self):
        good = {"run_id": "a", "arm": "A0", "scenario_seed": 1, "sumo_replicate": 0, "policy_seed": 0,
                "problems": [], "manifest_sha256": "m", "trajectory_hash": "t", "event_hash": "e"}
        assert eval_suite.check_results([good, dict(good, arm="A3")]) == []
        assert eval_suite.check_results([good, dict(good, manifest_sha256="other")])
        assert eval_suite.check_results([dict(good, problems=["bad"])])
        assert list(eval_suite.check_determinism([good, dict(good)]).values()) == [True]
        assert list(eval_suite.check_determinism([good, dict(good, trajectory_hash="u")]).values()) == [False]

    def test_calibration_report_ranks_candidates_of_one_decision(self):
        def decision(*realized):
            return {"candidates": [{"eta_live_s": 10.0 * i, "eta_ff_s": 1.0, "realized_s": r}
                                   for i, r in enumerate(realized)]}
        result = {"arm": "A0t", "run_id": "r", "problems": [], "calibration": [], "calibration_decisions": [
            decision(5.0, 9.0, 7.0), decision(5.0, None), decision(8.0, 3.0)]}
        report = eval_suite.calibration_report([result])
        ranking = report["arms"]["A0t"]["ranking"]
        assert ranking["eta_live_s"] == {"ranking_accuracy": 0.5, "ranking_pairs": 4}
        assert ranking["eta_ff_s"]["ranking_accuracy"] == 0.5
        assert (ranking["decisions"], ranking["decisions_compared"]) == (3, 2)
        assert ranking["coverage"] == pytest.approx(6 / 7)
        assert not report["arms"]["A0t"]["passes"] and not report["calibrated"]

    def test_route_followed(self):
        follows = eval_suite._is_continuation
        assert follows(["a", "b", "c"], ["x", "a", "b", "c"]) and follows(["a", "b", "c"], ["b", "c"])
        assert not follows(["a", "b", "c"], ["a", "d", "c"]) and not follows(["a", "b"], ["x", "y"])

    def test_smoke_run_reconciles(self, tmp_path):
        """Real SUMO: every trip has one confirmed outcome, on the same demand for all arms."""
        pytest.importorskip("libsumo")
        base = eval_suite.RunSpec("A0", 30207, controlled=150, background=40, horizon=900)
        runs = [replace(base, arm=arm) for arm in eval_suite.SMOKE_ARMS]
        runs += [replace(base, arm="A4*", hash_seed=11), replace(base, arm="A0t", calibrate=True)]
        results = eval_suite.run_many(runs, tmp_path / "out", workers=4, timeout=300)
        assert eval_suite.check_results(results) == [], [r.get("error") for r in results]
        by_id = {r["run_id"]: r for r in results}
        for r in results:
            assert r["anomalies"] == [] and r["route_failures"] == 0
            assert sum(r["outcomes"].values()) == r["trips"] == 150
            assert r["outcomes"]["ARRIVED_CLEAN"] > 0 and r["outcomes"]["ARRIVED_WRONG_EDGE"] == 0
            assert 0 < r["mean_cost"] <= 900 and r["stratum"] == "L_2f"
            run_dir = tmp_path / "out" / r["run_id"]
            assert {"demand_manifest.json", "trip_ledger.json", "events.jsonl", "provenance.json",
                    "tripinfo.xml"} <= {p.name for p in run_dir.iterdir()}
            provenance = json.loads((run_dir / "provenance.json").read_text())
            interface = provenance["extra"]["run_config"]["interface"]
            assert interface["route_executor"] == "matched" and interface["f3_cadence"] is (r["arm"] == "A4*")
            assert provenance["backend"] == "libsumo" and provenance["trajectory_hash"] == r["trajectory_hash"]
            for line in (run_dir / "events.jsonl").read_text().splitlines():
                event = json.loads(line)
                if event["kind"] == "route_installed":
                    installed, requested = event["data"]["installed"], event["data"]["requested"]
                    assert installed[-len(requested):] == requested, "SUMO drives exactly what was asked"
                    assert requested[-1] == r["destination"]
        assert list(eval_suite.check_determinism(results).values()).count(True) == 2, "hash seed; passive probe"
        assert by_id["A3_s30207_r0_p0_h0"]["trajectory_hash"] != by_id["A0t_s30207_r0_p0_h0"]["trajectory_hash"]
        star = by_id["A4star_s30207_r0_p0_h0"]["controller_metrics"]
        assert star["decisions_with_choice"] > 0 and star["route_changes_installed"] > 0
        report = eval_suite.calibration_report(results)["arms"]["A0t"]
        assert report["route_followed"]["eta_live_s"]["n"] > 100
        assert report["ranking"]["eta_live_s"]["ranking_pairs"] > 0, "also where all vehicles take one route"

    def test_failed_worker_is_reported(self, tmp_path):
        run = eval_suite.RunSpec("A0", 30207, net="missing.net.xml")
        result, = eval_suite.run_many([run], tmp_path / "out")
        assert eval_suite.check_results([result]) and "missing.net.xml" in result["error"]
        with pytest.raises(ValueError):
            eval_suite.run_many([run, run], tmp_path / "other")
