"""Live-ETA receiver-lane cap (lane-group-3).

    PYTHONPATH=. SUMO_HOME=.venv/lib/python3.14/site-packages/sumo \
        .venv/bin/pytest test/test_live_eta_receiver_cap.py -q
"""

import json
import os
import random
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)

import sumolib

from core.live_eta import JAM_SPACING_M, LaneGroup, LaneNetwork, LiveETAConfig, LiveETAEstimator
from core.provenance import sha256_file
from core.run_config import ETA_ESTIMATOR_VERSION
from tools import eta_golden

NYC = REPO / "configurations/maps/simple_nyc.net.xml"
FIXED = REPO / "configurations/maps/simple_nyc_fixed.net.xml"


@pytest.fixture(scope="module")
def nyc_net():
    return sumolib.net.readNet(str(NYC), withPrograms=True)


class FakeNet:
    """The part of a sumolib net that LaneNetwork reads.

    ``links`` holds (from lane, to lane, direction, signalized). A lane is "edge_index".
    """

    def __init__(self, links, length=100.0):
        lanes = defaultdict(set)
        for source, target, _, _ in links:
            for lane in (source, target):
                lanes[lane.rpartition("_")[0]].add(int(lane.rpartition("_")[2]))
        self.links, self.length = links, length
        self.edges = {name: self._edge(name, range(max(indices) + 1)) for name, indices in lanes.items()}

    @staticmethod
    def _lane(lane_id):
        return SimpleNamespace(getID=lambda: lane_id, allows=lambda _: True)

    def _edge(self, name, indices):
        def connections(target):
            return [SimpleNamespace(
                getFromLane=lambda a=a: self._lane(a), getToLane=lambda b=b: self._lane(b),
                getDirection=lambda d=d: d, getTLSID=lambda s=s: "tls" if s else "",
                getTLLinkIndex=lambda i=i: i if self.links[i][3] else -1)
                for i, (a, b, d, s) in enumerate(self.links)
                if a.rpartition("_")[0] == name and b.rpartition("_")[0] == target.getID()]
        return SimpleNamespace(
            getID=lambda: name, allows=lambda _: True, getLength=lambda: self.length, getSpeed=lambda: 10.0,
            getLanes=lambda: [self._lane("{}_{}".format(name, i)) for i in indices],
            getOutgoing=lambda: [self.edges[t] for t in dict.fromkeys(
                b.rpartition("_")[0] for a, b, _, _ in self.links if a.rpartition("_")[0] == name)],
            getConnections=connections)

    def getEdges(self):
        return list(self.edges.values())

    def getTrafficLights(self):
        return []


def network_of(*links, config=None):
    """Links as (from lane, to lane[, direction[, signalized]])."""
    return LaneNetwork(net=FakeNet([(*link, *("s", False)[len(link) - 2:]) for link in links]), config=config)


def group_of(network, source, target):
    return network.groups[network.group_of_movement[(source, target)]]


# ==========================================================================
# Original NYC: nothing may change
# ==========================================================================
class TestOriginalIsUnchanged:
    def test_no_receiver_has_two_senders(self, nyc_net):
        senders = defaultdict(set)
        for edge in nyc_net.getEdges():
            for target in edge.getOutgoing():
                for c in edge.getConnections(target):
                    senders[(edge.getID(), c.getToLane().getID())].add(c.getFromLane().getID())
        assert len(senders) > 400
        assert max(map(len, senders.values())) == 1
        assert LaneNetwork(net=nyc_net)._merged_capacity == {}

    def test_every_value_is_identical_as_float_hex(self, nyc_net):
        network = LaneNetwork(net=nyc_net)
        tables = eta_golden.compare_versions(network)
        assert len(tables["capacity"]) == len(network.serving_lanes) == 203
        assert set(tables["mu0"]) == set(tables["effective_lanes"]) == set(network.groups)
        assert len(tables["discharge_rate"]) == 2 * len(network.groups) * len(eta_golden.DISCHARGE_STATES)
        for name, rows in tables.items():
            assert [key for key, (old, new) in rows.items() if old != new] == [], name

    def test_golden_artifact(self, tmp_path):
        path = tmp_path / "golden.json"
        assert eta_golden.main(["--net", str(NYC), "--output", str(path)]) == 0
        payload = json.loads(path.read_text())
        eta_golden.validate_golden(payload, payload["orig_net_sha256"])
        assert payload["live_eta_sha256"] == sha256_file(REPO / "core/live_eta.py")
        assert payload["orig_net_sha256"] == eta_golden.ORIGINAL_NET_SHA256
        assert {name: len(rows) for name, rows in payload["tables"].items()} == eta_golden.EXPECTED_ROWS
        with pytest.raises(eta_golden.GoldenError, match="another net"):
            eta_golden.validate_golden(payload, "0" * 64)
        key = next(iter(payload["tables"]["mu0"]))
        payload["tables"]["mu0"][key][1] = (9.0).hex()
        with pytest.raises(eta_golden.GoldenError, match="own hash"):
            eta_golden.validate_golden(payload, payload["orig_net_sha256"])
        payload["payload_sha256"] = eta_golden._digest(payload)
        with pytest.raises(eta_golden.GoldenError, match="mu0 differs"):
            eta_golden.validate_golden(payload, payload["orig_net_sha256"])
        with pytest.raises(SystemExit):
            eta_golden.main(["--net", str(NYC), "--output", str(path)])

    def test_no_artifact_for_another_net(self, tmp_path):
        """A net with the same content rules but another hash, even without merges."""
        other = tmp_path / "other.net.xml"
        other.write_bytes(NYC.read_bytes() + b"\n")
        with pytest.raises(SystemExit, match="frozen Original"):
            eta_golden.main(["--net", str(other), "--output", str(tmp_path / "g.json")])
        assert not (tmp_path / "g.json").exists()

    def test_evaluation_arms_know_the_receivers(self, nyc_net, monkeypatch):
        """Without a net, to_lane is unknown and the cap would be off without any message."""
        import eval_suite
        from core.Util import ConnectionInfo
        monkeypatch.chdir(REPO)
        info = ConnectionInfo(str(NYC))
        networks = [eval_suite.build_estimator(info, nyc_net).network]
        for arm in ("A3", "A4-G2", "A8m"):
            controller = eval_suite.build_controller(arm, info, nyc_net, {}, str(NYC))
            if arm == "A3":
                networks.append(controller.live_eta_estimator.network)
            else:
                networks.append((controller.policy.route_generator if arm == "A8m" else controller.generator).lane_network)
        for network in networks:
            assert all(link.to_lane for links in network._links.values() for link in links)

    def test_reference_formulas_notice_a_merge(self):
        tables = eta_golden.compare_versions(network_of(("E_0", "F_0"), ("E_1", "F_0")))
        assert all(any(old != new for old, new in tables[name].values()) for name in eta_golden.TABLES)

    def test_version(self):
        assert ETA_ESTIMATOR_VERSION == "lane-group-3" == eta_golden.NEW_VERSION


# ==========================================================================
# Flow and matching
# ==========================================================================
class TestMaxFlow:
    BRANCHING = (("E_0", "F_0"), ("E_1", "F_0"), ("E_2", "F_0"), ("E_2", "F_1"), ("E_2", "F_2"))

    def test_branching_movement(self):
        """A->X, B->X, C->{X,Y,Z}. Totals per side would give 1.65 and 3."""
        network = network_of(*self.BRANCHING)
        group = group_of(network, "E", "F")
        assert network.capacity("E", "F") == group.mu0 == 1.10
        assert group.effective_lanes == 2 and group.lanes == ("E_0", "E_1", "E_2")

    def test_branching_over_several_movements(self):
        network = network_of(("E_0", "X_0"), ("E_1", "X_0"), ("E_2", "X_0"), ("E_2", "Y_0"), ("E_2", "Z_0"))
        group = group_of(network, "E", "X")
        assert len(group.movements) == 3 and group.mu0 == 1.10 and group.effective_lanes == 2
        assert network.capacity("E", "X") == network.capacity("E", "Y") == 0.55

    def test_sender_shared_by_two_movements(self):
        """M1: A->X, B->X. M2: B->Y. Both lanes can only be used as A->X, B->Y."""
        network = network_of(("E_0", "X_0"), ("E_1", "X_0"), ("E_1", "Y_0"))
        group = group_of(network, "E", "Y")
        assert network.capacity("E", "X") == network.capacity("E", "Y") == 0.55
        assert group.mu0 == 1.10 and group.effective_lanes == 2

    def test_flow_is_rerouted(self):
        """A greedy assignment of B to X would leave A without a lane."""
        for order in permutations((("E_0", "F_0"), ("E_1", "F_0"), ("E_1", "F_1"))):
            network = network_of(*order)
            assert group_of(network, "E", "F").effective_lanes == 2 and network.capacity("E", "F") == 1.10

    def test_unshared_lanes_are_kept(self):
        network = network_of(("E_0", "F_0"), ("E_1", "F_0"), ("E_2", "F_1"))
        assert network.capacity("E", "F") == 1.10 and group_of(network, "E", "F").effective_lanes == 2

    def test_other_edges_do_not_share(self):
        network = network_of(("A_0", "F_0"), ("B_0", "F_0"))
        assert network.capacity("A", "F") == network.capacity("B", "F") == 0.55
        assert not network._merged_capacity

    def test_group_keeps_the_average_prior_of_a_lane(self):
        """Lane 1 serves straight and right: (0.45 + 0.35) / 2, counted once."""
        network = network_of(("E_0", "X_0", "s", True), ("E_1", "X_0", "s", True), ("E_1", "Y_0", "r", True))
        assert group_of(network, "E", "X").mu0 == pytest.approx(0.45 + 0.40)
        assert network.capacity("E", "X") == 0.45 and network.capacity("E", "Y") == 0.35

    def test_receiver_takes_its_fastest_sender(self):
        network = network_of(("E_0", "X_0", "s", True), ("E_1", "X_0", "r", True))
        assert network.capacity("E", "X") == group_of(network, "E", "X").mu0 == 0.45

    def test_custom_rates(self):
        config = LiveETAConfig(mu0_unsignalized=0.3)
        assert network_of(*self.BRANCHING, config=config).capacity("E", "F") == 0.6

    def test_random_graphs_against_brute_force(self):
        """Minimum cut for the flow and exhaustive search for the matching, in any link order."""
        rng = random.Random(1)
        rate = {"s": 0.45, "r": 0.35}
        checked = 0
        for _ in range(150):
            senders, targets = rng.randint(2, 4), rng.randint(1, 4)
            pairs = [(a, b) for a in range(senders) for b in range(targets) if rng.random() < 0.5]
            if len({b for _, b in pairs}) == len(pairs):
                continue  # Nothing shared.
            direction = {a: rng.choice("sr") for a, _ in pairs}
            links = [("E_%d" % a, "F_%d" % b, direction[a], True) for a, b in pairs]
            capacity = {a: rate[direction[a]] for a, _ in pairs}
            room = {b: max(capacity[a] for a, other in pairs if other == b) for _, b in pairs}
            # Senders on the source side of a cut force all of their receivers into it.
            cuts = [sum(c for a, c in capacity.items() if a not in kept)
                    + sum(room[b] for b in {b for a, b in pairs if a in kept})
                    for n in range(len(capacity) + 1) for kept in combinations(capacity, n)]
            matching = max(n for n in range(1, len(capacity) + 1) for chosen in combinations(pairs, n)
                           if len({a for a, _ in chosen}) == len({b for _, b in chosen}) == n)
            network = network_of(*links)
            assert network.capacity("E", "F") == pytest.approx(min(cuts), abs=1e-12)
            rng.shuffle(links)
            assert network_of(*links).capacity("E", "F").hex() == network.capacity("E", "F").hex()
            if len(network.groups) == 1:
                checked += 1
                group = group_of(network, "E", "F")
                # The average of equal priors may differ from the prior in the last bit.
                assert group.effective_lanes == matching and group.mu0 == pytest.approx(min(cuts), abs=1e-12)
        assert checked > 50


class TestUnknownReceivers:
    def info(self):
        return SimpleNamespace(
            edge_list=["E", "F"], outgoing_edges_dict={"E": {"s": "F"}, "F": {}},
            edge_length_dict={"E": 100.0, "F": 100.0}, edge_lane_ids={"E": ["E_0", "E_1", "E_2"], "F": ["F_0"]},
            lane_outgoing_edges_dict={"E_0": {"s": "F"}, "E_1": {"s": "F"}, "E_2": {"s": "F"}, "F_0": {}})

    def test_connection_info_has_no_receivers(self):
        network = LaneNetwork(self.info())
        group = group_of(network, "E", "F")
        assert all(link.to_lane is None for links in network._links.values() for link in links)
        assert network.capacity("E", "F").hex() == group.mu0.hex() == sum([0.55] * 3).hex()
        assert group.effective_lanes == 3

    def test_unknown_receivers_are_never_merged(self):
        class Partly(LaneNetwork):
            def _read_net(self, net):
                super()._read_net(net)
                links = self._links[("E", "F")]
                links[2:] = [link._replace(to_lane=None) for link in links[2:]]

        net = FakeNet([("E_%d" % i, "F_0", "s", False) for i in range(4)])
        network = Partly(net=net)
        assert network.capacity("E", "F") == pytest.approx(3 * 0.55), "one for lanes 0 and 1, one each for 2 and 3"
        assert group_of(network, "E", "F").effective_lanes == 3

    def test_lane_group_default(self):
        assert LaneGroup("g", "E", ("E_0", "E_1"), (), 1.0).effective_lanes == 2


# ==========================================================================
# Discharge and storage
# ==========================================================================
class TestDischarge:
    def estimator(self, links, **config):
        config = LiveETAConfig(**config)
        return LiveETAEstimator(network=network_of(*links, config=config))

    MERGE = tuple(("E_%d" % i, "F_0", "r") for i in range(5))

    def test_limit_uses_effective_lanes(self):
        estimator = self.estimator(self.MERGE)
        state = estimator._groups["E_0"]
        state.discharged, state.queued_seconds = 100.0, 1.0
        assert estimator.discharge_rate("E_0") == 0.6, "not 5 * 0.6"

    def test_limit_is_never_below_the_prior(self):
        estimator = self.estimator(self.MERGE, saturation_flow=0.2)
        estimator._groups["E_0"].discharged = 100.0
        assert estimator.discharge_rate("E_0") == 0.55

    def test_disabled_limit(self):
        estimator = self.estimator(self.MERGE, saturation_flow=None)
        estimator._groups["E_0"].discharged = 10.0
        assert estimator.discharge_rate("E_0") == 11.0 / (1.0 / 0.55)

    def test_queue_and_storage_count_all_sending_lanes(self):
        estimator = self.estimator(self.MERGE)
        estimator.update(0, lane_halting={"E_%d" % i: 2 for i in range(5)})
        assert estimator._groups["E_0"].queue == 10
        assert estimator.queue_delay("E", "F")[0] == pytest.approx(10 / (1 / (1 + 1 / 0.55)))
        assert estimator.movement_queue_ratio("E", "F") == pytest.approx(10 / (5 * 100 / JAM_SPACING_M))


# ==========================================================================
# Merges of the Fixed net
# ==========================================================================
TURN_5, STUB_7, STUB_9, W29 = (
    ("396444295#0", "5670719#2"), ("496993765#0", "496993920#0"),
    ("963575587#0", "194923812#0"), ("1268207914#0", "1027130508#0"))
FIXED_VALUES = {TURN_5: (0.55, 1), STUB_7: (0.55, 1), STUB_9: (0.45, 1), W29: (0.70, 2)}


def check_fixed_values(network):
    for (source, target), (rate, lanes) in FIXED_VALUES.items():
        group = group_of(network, source, target)
        assert (network.capacity(source, target), group.mu0, group.effective_lanes) == (rate, rate, lanes), source


def test_fixed_nyc_topologies():
    def links(movement, lanes, direction, signalized):
        return [("{}_{}".format(movement[0], a), "{}_{}".format(movement[1], b), direction, signalized)
                for a, b in lanes]
    check_fixed_values(network_of(
        *links(TURN_5, [(i, 0) for i in range(5)], "r", False), *links(STUB_7, [(i, 0) for i in range(3)], "r", False),
        *links(STUB_9, [(0, 0), (1, 0)], "s", True), ("963575587#0_2", "194923795#0_0", "l", True),
        *links(W29, [(0, 2), (1, 3)], "r", True)))


@pytest.mark.skipif(not FIXED.exists(), reason="the Fixed net is not published yet")
def test_published_fixed_net():
    check_fixed_values(LaneNetwork(net=sumolib.net.readNet(str(FIXED), withPrograms=True)))
