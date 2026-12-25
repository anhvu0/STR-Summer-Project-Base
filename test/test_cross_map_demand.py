"""Demand of one net on another: ``eval_suite.py --demand-net`` and the route hashes.

    PYTHONPATH=. SUMO_HOME=.venv/lib/python3.14/site-packages/sumo \
        .venv/bin/pytest test/test_cross_map_demand.py -q
"""

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)
os.environ["SUMO_HOME"] = str(Path(os.environ["SUMO_HOME"]).resolve())

import eval_suite
from core.demand_manifest import (
    DEMAND_HASHES, ROUTE_HASHES, DemandNetError, build_stratum_map, demand_net_problems, depart_defaults_hash,
    load_net, require_demand_net, route_hashes,
)
from core.provenance import sha256_file

NYC = REPO / "configurations/maps/simple_nyc.net.xml"


@pytest.fixture(scope="module")
def nyc_net():
    return load_net(NYC)


def changed_net(path, change):
    """A copy of the NYC net after ``change(root)``."""
    tree = ET.parse(NYC)
    change(tree.getroot())
    tree.write(path)
    return str(path)


def externals(root):
    return [e for e in root.iter("edge") if e.get("function") is None]


def slower(root):
    """Compatible: only the speeds differ."""
    for edge in externals(root):
        for lane in edge.iter("lane"):
            lane.set("speed", str(float(lane.get("speed")) * 0.9))


def swap_edges(root):
    first, second = externals(root)[:2]
    children = list(root)
    i, j = children.index(first), children.index(second)
    root[i], root[j] = second, first


def turn_direction(root):
    next(c for c in root.iter("connection") if c.get("dir") == "r" and not c.get("from").startswith(":")).set("dir", "R")


def drop_movement(root):
    """Removes a movement whose edge has others, so that nothing becomes a dead end."""
    links = [c for c in root.iter("connection") if not c.get("from").startswith(":")]
    source = next(c.get("from") for c in links
                  if len({d.get("to") for d in links if d.get("from") == c.get("from")}) > 1)
    target = next(c.get("to") for c in links if c.get("from") == source)
    for c in links:
        if (c.get("from"), c.get("to")) == (source, target):
            root.remove(c)


def drop_lane(root):
    """Turns a two-lane destination into a one-lane one: same movements, another stratum."""
    links = [c for c in root.iter("connection") if not c.get("from").startswith(":")]
    strata = build_stratum_map(NYC)
    for edge in externals(root):
        lanes = edge.findall("lane")
        moves = {(c.get("to"), c.get("dir")) for c in links if c.get("from") == edge.get("id")}
        kept = {(c.get("to"), c.get("dir")) for c in links
                if c.get("from") == edge.get("id") and c.get("fromLane") == "0"}
        feeders = [c for c in links if c.get("to") == edge.get("id")]
        if strata.get(edge.get("id")) == "M" and len(lanes) == 2 and moves == kept and feeders:
            edge.remove(lanes[1])
            for c in links:
                if c.get("from") == edge.get("id") and c.get("fromLane") == "1":
                    root.remove(c)
            for c in feeders:
                c.set("toLane", "0")
            return
    raise AssertionError("no suitable edge")


# ==========================================================================
# Validation
# ==========================================================================
class TestValidation:
    def test_accepts_itself_and_a_compatible_net(self, nyc_net, tmp_path):
        assert demand_net_problems(nyc_net, nyc_net) == []
        require_demand_net(changed_net(tmp_path / "n.net.xml", slower), nyc_net)

    @pytest.mark.parametrize("change, expected", [
        (swap_edges, "I1"), (turn_direction, "I2"), (drop_movement, "I2"), (drop_lane, "I5")])
    def test_refuses(self, nyc_net, tmp_path, change, expected):
        path = changed_net(tmp_path / "n.net.xml", change)
        assert any(p.startswith(expected) for p in demand_net_problems(path, nyc_net))
        with pytest.raises(DemandNetError, match=expected):
            require_demand_net(path, nyc_net)

    def test_only_the_stratum_can_differ(self, nyc_net, tmp_path):
        problems = demand_net_problems(changed_net(tmp_path / "n.net.xml", drop_lane), nyc_net)
        assert [p[:2] for p in problems] == ["I5"]

    def test_refuses_a_direction_used_twice(self, tmp_path):
        def twice(root):
            links = [c for c in root.iter("connection") if not c.get("from").startswith(":")]
            for c in links:
                same = [d for d in links if d.get("from") == c.get("from") and d.get("to") != c.get("to")]
                if same:
                    for d in links:
                        if d.get("from") == c.get("from") and d.get("to") == c.get("to"):
                            d.set("dir", same[0].get("dir"))
                    return
        path = changed_net(tmp_path / "n.net.xml", twice)
        assert any("twice" in p for p in demand_net_problems(path, path))

    def test_published_fixed_net(self, nyc_net):
        fixed = REPO / "configurations/maps/simple_nyc_fixed.net.xml"
        if not fixed.exists():
            pytest.skip("the Fixed net is not published yet")
        assert demand_net_problems(fixed, nyc_net) == []


# ==========================================================================
# Planning
# ==========================================================================
def plan(*argv):
    return eval_suite.plan_runs(eval_suite.build_parser().parse_args([str(a) for a in argv]))


class TestPlanning:
    def test_default_is_unchanged(self):
        run = plan("--mode", "g0-smoke")[0]
        assert run.run_id == "A0_s30200_r0_p0_h0" and run.demand_net is None
        assert not {"demand_net", "net_sha256", "demand_net_sha256"} & (set(run.to_dict()) | set(run.identity()["run"]))
        assert eval_suite.RunSpec(**json.loads(json.dumps(run.to_dict()))) == run
        assert eval_suite.pin_demand_net([run]) == [run]

    def test_run_id_and_seeds_follow_the_demand_net(self, tmp_path):
        net = changed_net(tmp_path / "n.net.xml", slower)
        runs = plan("--mode", "dev-cal", "--net", net, "--demand-net", NYC)
        plain = plan("--mode", "dev-cal")
        digest = sha256_file(NYC)
        assert [r.run_id for r in runs] == [r.run_id + "_dm" + digest[:8] for r in plain]
        assert {(r.net_sha256, r.demand_net_sha256) for r in runs} == {(sha256_file(net), digest)}
        assert eval_suite.RunSpec("A0", 1, demand_net=str(NYC)).run_id == "A0_s1_r0_p0_h0_dm" + digest[:8]
        assert eval_suite.RunSpec(**json.loads(json.dumps(runs[0].to_dict()))) == runs[0]

    def test_seeds_are_classified_on_the_demand_net(self, tmp_path, monkeypatch):
        from tools import stats_protocol
        seen, original = [], stats_protocol.pattern2_classifier
        monkeypatch.setattr(stats_protocol, "pattern2_classifier", lambda net: seen.append(str(net)) or original(net))
        plan("--seeds", 30200, "--net", changed_net(tmp_path / "n.net.xml", slower), "--demand-net", NYC)
        plan("--seeds", 30200)
        assert seen == [str(NYC), eval_suite.NYC_NET]

    def test_incompatible_nets_are_refused_before_any_run(self, tmp_path):
        net = changed_net(tmp_path / "n.net.xml", swap_edges)
        with pytest.raises(SystemExit, match="I1"):
            plan("--net", net, "--demand-net", NYC)
        with pytest.raises(SystemExit):
            plan("--demand-net", tmp_path / "missing.net.xml")
        run = eval_suite.RunSpec("A0", 30200, net=net, demand_net=str(NYC))
        with pytest.raises(DemandNetError):
            eval_suite.run_many([run], tmp_path / "out")
        assert not (tmp_path / "out").exists()

    def test_a_replaced_net_is_noticed(self, tmp_path):
        net = changed_net(tmp_path / "n.net.xml", slower)
        run, = eval_suite.pin_demand_net([eval_suite.RunSpec("A0", 30200, net=net, demand_net=str(NYC))])
        assert eval_suite.pin_demand_net([run]) == [run]
        changed_net(tmp_path / "n.net.xml", lambda root: None)
        with pytest.raises(DemandNetError, match="changed"):
            eval_suite.execute_run(run, tmp_path)


# ==========================================================================
# Hashes
# ==========================================================================
class TestRouteHashes:
    """Vehicle "9" is controlled; the others are background."""

    ROWS = (("0", "0.0", "a b"), ("9", "0", "c d"), ("1", "0.0", "b c"))
    BACKGROUND, CONTROLLED, DEADLINES, ORDER = ROUTE_HASHES

    def write(self, path, rows, comment="", types=""):
        path.write_text("<!-- {} --><routes>{}{}</routes>".format(comment, types, "".join(
            '<vehicle id="{0}" depart="{1}" {3}><route edges="{2}"/></vehicle>'.format(*row, "")
            for row in rows)))
        return path

    @pytest.fixture
    def changed(self, tmp_path):
        """Names of the hashes that differ from those of ROWS."""
        def hashes(rows, deadline=50, **options):
            return route_hashes(self.write(tmp_path / "r.xml", rows, **options), {"9": deadline})

        base = hashes(self.ROWS)
        assert tuple(base) == ROUTE_HASHES and len(set(base.values())) == 4

        def changed(*args, **options):
            found = hashes(*args, **options)
            return {name for name in base if found[name] != base[name]}
        return changed

    def test_what_changes_each_hash(self, changed):
        a, c, b = self.ROWS
        assert changed(self.ROWS, comment="another time and path") == set()
        assert changed((a, ("9", "0.0", "c d"), b)) == set(), "0 and 0.0 are the same departure"
        assert changed((("0", "0.0", "a c"), c, b)) == {self.BACKGROUND, self.ORDER}
        assert changed((b, c, a)) == {self.BACKGROUND, self.ORDER}, "order decides who is inserted first"
        assert changed((a, ("9", "1", "c d"), b)) == {self.CONTROLLED, self.ORDER}
        assert changed((a, ("9", "0", "c a"), b)) == {self.CONTROLLED, self.ORDER}

    def test_a_deadline_changes_only_the_deadline_hash(self, changed):
        assert changed(self.ROWS, deadline=51) == {self.DEADLINES}

    def test_swapping_tied_vehicles_of_two_classes_changes_only_the_order(self, changed):
        a, c, b = self.ROWS
        assert changed((c, a, b)) == {self.ORDER}, "the class hashes cannot see this"

    @pytest.mark.parametrize("attribute", ['departLane="0"', 'departSpeed="max"', 'departPos="5"', 'type="bus"'])
    def test_explicit_attributes(self, changed, attribute):
        a, c, b = self.ROWS
        assert changed((a, (*c, attribute), b)) == {self.CONTROLLED, self.ORDER}
        assert changed(((*a, attribute), c, b)) == {self.BACKGROUND, self.ORDER}

    def test_type_definitions_count(self, tmp_path):
        rows = [(*row, 'type="car"') for row in self.ROWS]
        one, two = (route_hashes(self.write(
            tmp_path / "r.xml", rows, types='<vType id="car" maxSpeed="{}"/>'.format(speed)), {"9": 50})
            for speed in (10, 20))
        assert {name for name in one if one[name] != two[name]} == {self.BACKGROUND, self.CONTROLLED, self.ORDER}

    def test_departure_defaults(self):
        options = {"default.departlane": "best_prob", "default.departspeed": "avg"}
        base = depart_defaults_hash(options)
        assert depart_defaults_hash({**options, "seed": "1"}) == base
        for name in options:
            assert depart_defaults_hash({**options, name: "0"}) != base
            for unknown in ({**options, name: "<unavailable: TraCIException>"},
                            {k: v for k, v in options.items() if k != name}):
                with pytest.raises(ValueError, match=name):
                    depart_defaults_hash(unknown)

    def test_invalid_files(self, tmp_path):
        with pytest.raises(ValueError, match="without a route"):
            route_hashes(self.write(tmp_path / "r.xml", self.ROWS), {"77": 1})
        with pytest.raises(ValueError, match="no route edges"):
            route_hashes(self.write(tmp_path / "r.xml", [("0", "0", "")]), {})


class FakeLights:
    """A signal as TraCI shows it. The last link can be green but has no connection, as on the Original map."""

    LINKS = [[("side_0", "out_0", ":n_0")]] + [[("main_%d" % i, "out_0", ":n_1")] for i in range(2)] + [[]]

    def __init__(self, states):
        self.states = iter(states)

    def getIDList(self):
        return ["T"]

    def getControlledLinks(self, tls):
        return self.LINKS

    def getRedYellowGreenState(self, tls):
        return next(self.states)


class TestSignalTimer:
    def timer(self, states, **signals):
        fake = SimpleNamespace(trafficlight=FakeLights(states), simulation=SimpleNamespace(getDeltaT=lambda: 0.5))
        return eval_suite.SignalTimer(fake, signals)

    def test_seconds_per_state(self):
        timer = self.timer(["Grrr", "rgGr", "rgGr", "ryyr", "rrrG"], T="main")
        for _ in range(5):
            timer.record()
        found = timer.to_dict()
        assert found["tls_green_s"] == {"T": 2.0} and found["main_green_s"] == {"T": 1.0}
        assert found["tls_observed_s"] == {"T": 2.5} and found["tls_main_links"] == {"T": [1, 2]}
        assert found["tls_state_s"] == {"T": {"Grrr": 0.5, "rgGr": 1.0, "rrrG": 0.5, "ryyr": 0.5}}

    def test_a_network_without_the_signal(self):
        assert self.timer([], other="main").to_dict()["tls_green_s"] == {}


def test_real_runs_share_demand_but_not_the_net(tmp_path):
    """Real SUMO: the same routes and deadlines on both nets, another simulation."""
    pytest.importorskip("libsumo")
    net = changed_net(tmp_path / "slow.net.xml", slower)
    normal = eval_suite.RunSpec("A3", 30207, controlled=60, background=20, horizon=600)
    crossed = replace(normal, net=net, demand_net=str(NYC))
    results = eval_suite.run_many(
        [normal, crossed, replace(normal, arm="A0-leg"), replace(normal, net=net, hash_seed=11)],
        tmp_path / "out", workers=4, timeout=300)
    assert eval_suite.check_results(results[:3]) == [], [r.get("error") for r in results]
    a, b, legacy, own = results
    for name in ("manifest_sha256", *DEMAND_HASHES, "trip_ledger_sha256", "interface_hash", "stratum",
                 "destination"):
        assert a[name] == b[name], name
    assert a["trajectory_hash"] != b["trajectory_hash"]
    assert legacy["manifest_sha256"] == a["manifest_sha256"], "the manifest cannot tell initial routes apart"
    assert legacy["controlled_init_routes_sha256"] != a["controlled_init_routes_sha256"]
    assert legacy["background_routes_sha256"] == a["background_routes_sha256"]
    assert a["trip_ledger_sha256"] == sha256_file(REPO / "core/trip_ledger.py")
    assert a["interface_hash_by_eta_version"]["lane-group-3"] == a["interface_hash"]
    for result in (a, b):
        signal = "GS_42443676"
        assert 0 < result["main_green_s"][signal] < result["tls_green_s"][signal] < result["tls_observed_s"][signal]
        assert result["tls_main_links"][signal] == [1, 2, 3, 4]
        assert sum(result["tls_state_s"][signal].values()) == result["tls_observed_s"][signal]
    assert own["manifest_sha256"] != a["manifest_sha256"], "demand made on the other net"
    assert (b["net_sha256"], b["demand_net_sha256"]) == (sha256_file(net), sha256_file(NYC))
    assert "net_sha256" not in a and "demand_net_sha256" not in a
    assert a["departure_defaults"] == b["departure_defaults"] == {"departlane": "best_prob", "departspeed": "avg"}
    for result in (a, b):
        provenance = json.loads((tmp_path / "out" / result["run_id"] / "provenance.json").read_text())
        assert {name: provenance["extra"][name] for name in DEMAND_HASHES} == {
            name: result[name] for name in DEMAND_HASHES}
        assert provenance["trip_ledger_sha256"] == result["trip_ledger_sha256"]
        assert ("demand_net" in provenance["file_hashes"]) is (result is b)
    assert provenance["file_hashes"]["net"] == provenance["extra"]["net_sha256"] == sha256_file(net)
    assert provenance["file_hashes"]["demand_net"] == provenance["extra"]["demand_net_sha256"] == sha256_file(NYC)
    assert provenance["sumo_command"][provenance["sumo_command"].index("--net-file") + 1] == net
