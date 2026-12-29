"""Stages MM-1 and MM-2 of the multi-map study: the two maps, the static gate S1 to S29 and the publication.

The maps are built once with the real tools. Negative tests damage one thing in a built net and expect the check for it
to fail. Publications are tested below ``tmp_path``; the files in ``configurations/`` are only read.
"""

import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

if "SUMO_HOME" not in os.environ:
    import sumo
    os.environ["SUMO_HOME"] = str(Path(sumo.__file__).parent)

from tools import audit_multimap as aud
from tools import build_fixed_nyc_map as fixed_map
from tools import build_multimap_nets as bm
from tools import multimap_geometry as mg
from tools import multimap_provenance as mp
from tools.build_fixed_nyc_map import BuildError, InputError, sha256_bytes
from tools.multimap_protocol import MULTIMAP_ROOT, REPO

KEYS = ("A", "B")


@pytest.fixture(scope="module")
def all_builds():
    with ProcessPoolExecutor(3) as pool:
        jobs = {(key, zero): pool.submit(bm.build_map, key, zero) for key, zero in (("A", False), ("B", False), ("A", True))}
        return {k: job.result() for k, job in jobs.items()}


@pytest.fixture(scope="module")
def builds(all_builds):
    return [all_builds[key, False] for key in KEYS]


def content(build, kind, zero=False):
    return build.files[bm.file_names(build.key, zero)[kind]]


@pytest.fixture(scope="module")
def nets(builds):
    return {b.key: content(b, "net") for b in builds}


@pytest.fixture(scope="module")
def tables(builds):
    return {b.key: json.loads(content(b, "offsets")) for b in builds}


@pytest.fixture(scope="module")
def reports(builds):
    return {b.key: json.loads(content(b, "report")) for b in builds}


# --------------------------------------------------------------------------
# The maps
# --------------------------------------------------------------------------
class TestMaps:
    @pytest.mark.parametrize("key, edges, lanes, nodes, signals, movements, links, strata, left_only", [
        ("A", 168, 336, 53, 41, 396, 496, (120, 32, 16), 12), ("B", 134, 266, 44, 32, 300, 385, (104, 22, 8), 18)])
    def test_totals(self, nets, tmp_path, key, edges, lanes, nodes, signals, movements, links, strata, left_only):
        """Counted with sumolib, apart from the code of the gate."""
        import sumolib
        from core.demand_manifest import classify_destinations
        path = tmp_path / "net.net.xml"
        path.write_bytes(nets[key])
        net = sumolib.net.readNet(str(path), withPrograms=True)
        connections = [(e, c) for e in net.getEdges() for cs in e.getOutgoing().values() for c in cs]
        assert (len(net.getEdges()), sum(e.getLaneNumber() for e in net.getEdges())) == (edges, lanes)
        assert (len(net.getNodes()), len(net.getTrafficLights())) == (nodes, signals)
        assert (sum(len(e.getOutgoing()) for e in net.getEdges()), len(connections)) == (movements, links)
        found = Counter(v.stratum for v in classify_destinations(net).values())
        assert (found["M"], found["L_2f"], found["L_1f"], found["X"]) == (*strata, 0)
        assert min(e.getLength() for e in net.getEdges()) >= 120
        exits = {}
        for edge, c in connections:
            exits.setdefault(c.getFromLane().getID(), set()).add(c.getDirection())
        assert sum(c.getDirection() == "s" and exits[c.getToLane().getID()] == {"l"} for _, c in connections) == left_only
        for start in net.getEdges():  # Strongly connected, from every single road.
            seen, todo = {start}, [start]
            while todo:
                new = set(todo.pop().getOutgoing()) - seen
                seen |= new
                todo += new
            assert len(seen) == edges

    @pytest.mark.parametrize("key", KEYS)
    def test_the_whole_gate_passes(self, reports, key):
        gate = reports[key]["static_gate"]
        assert gate["ok"] and not gate["incomplete"] and gate["summary"]["passed"] == 29 and gate["summary"]["failed"] == []
        assert set(gate["checks"]) == {"S{}".format(n) for n in range(1, 30)}
        assert all(c["ok"] and c["problems"] == [] for c in gate["checks"].values())
        assert gate["checks"]["S18"]["details"]["offsets_compared"] and gate["checks"]["S22"]["details"]["duarouter"]
        expected = {h: 2 * n for h, n in aud.EXPECTED[gate["summary"]["map"]].strata.items()}
        assert gate["checks"]["S22"]["details"]["trips_by_stratum"] == expected and set(expected) == {"M", "L_2f", "L_1f"}

    def test_a_build_in_another_process_is_identical(self, builds):
        """``build_map`` compares two builds itself. This one also has another hash seed and temporary root."""
        code = ("import sys; from pathlib import Path; from tools import build_multimap_nets as bm; "
                "[print(n, bm.sha256_bytes(d)) for n, d in bm.build_map('B').files.items()]")
        env = dict(os.environ, PYTHONHASHSEED="12345", PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True)
        assert done.stdout.split() == [x for n, d in builds[1].files.items() for x in (n, sha256_bytes(d))]

    def test_differing_builds_are_refused(self, monkeypatch, tmp_path):
        nets = iter((b"one", b"two"))
        monkeypatch.setattr(mg, "build_net", lambda plan, work: next(nets))
        with pytest.raises(BuildError, match="differ"):
            bm.build_map("A", tmp_root=tmp_path)

    def test_no_local_path_in_any_file(self, all_builds):
        for build in all_builds.values():
            for data in build.files.values():
                text = data.decode("utf-8")
                assert bm.path_leaks(data) == []
                assert str(REPO) not in text and str(Path.home()) not in text and "runs_multimap" not in text
        assert bm.path_leaks(b"<!-- /tmp/x/net.xml -->") and bm.path_leaks(b"2026-12-27T10:00:00")

    def test_the_report_describes_the_files_and_tools(self, builds, reports):
        for build in builds:
            report, names = reports[build.key], list(build.files)
            assert names == [bm.STEMS[build.key] + s for s in (".net.xml", ".svg", ".offsets.json", ".build_report.json")]
            assert report["files"] == {n: {"sha256": sha256_bytes(build.files[n]), "bytes": len(build.files[n])} for n in names[:3]}
            assert {"netconvert", "sumo", "libsumo", "sumolib", "duarouter", "randomTrips.py"} <= set(report["tools"])
            for script in ("build_multimap_nets", "multimap_geometry", "audit_multimap"):
                name = "tools/{}.py".format(script)
                assert report["scripts"][name] == sha256_bytes((REPO / name).read_bytes())

    def test_the_drawing_shows_every_road_and_signal(self, builds, tables):
        for build in builds:
            root = ET.fromstring(content(build, "svg"))
            space, plan = "{http://www.w3.org/2000/svg}", aud.map_plan(build.key)
            titles = [t.text for t in root.iter(space + "title")]
            assert all(any(" from {} to {}:".format(s.a, s.b) in t for t in titles) for s in plan.streets)
            texts = [t.text for t in root.iter(space + "text")]
            for name, row in tables[build.key]["signals"].items():
                assert texts[texts.index(name) + 1] == "{}, {}".format(row["template"], row["offset"])
            assert "200 m" in texts and sum(t.startswith("Diverter") for t in texts) == {"A": 4, "B": 2}[build.key]
            assert any(r.get("id") == "river" for r in root.iter(space + "rect")) == (build.key == "B")


# --------------------------------------------------------------------------
# Offsets
# --------------------------------------------------------------------------
class TestOffsets:
    @pytest.mark.parametrize("key, count", [("A", 41), ("B", 32)])
    def test_every_signal_has_an_integer_offset_that_was_observed(self, nets, tables, key, count):
        rows = tables[key]["signals"]
        written = {t.get("id"): t.get("offset") for t in ET.fromstring(nets[key]).iter("tlLogic")}
        assert len(rows) == count and written == {name: str(r["offset"]) for name, r in rows.items()}
        for row in rows.values():
            assert type(row["offset"]) is int and 0 <= row["offset"] < 90
            assert abs((row["offset"] - row["raw_offset_s"] + 45) % 90 - 45) <= 0.5
            assert row["observed_program_start_s"] == row["offset"]
            assert row["observed_green_onset_s"] == (row["offset"] + row["reference_green_start_in_program_s"]) % 90

    def test_values_that_were_computed_by_hand(self, tables):
        """From the table of plan v2, where neither the templates nor the rule have changed since."""
        expected = {"A": {"V2H2": 0, "V3H2": 11.5, "V4H2": 23.0, "V5H2": 34.6, "V6H2": 46.1, "V6H6": 0, "V5H6": 11.5,
                          "V4H6": 23.0, "V3H6": 34.6, "V2H6": 46.1, "V2H3": 56.2, "V2H4": 67.7, "V2H5": 79.2, "V6H5": 56.5,
                          "V6H4": 68.0, "V6H3": 79.6, "V4H4": 55.3},
                    "B": {"W2H2": 0, "W3H2": 12.2, "W4H2": 74.5, "E1H2": 71.1, "E2H2": 58.3, "E3H2": 70.6, "W3H3": 68.8,
                          "W3H4": 80.3, "W3H5": 41.0, "E2H3": 1.8, "E2H4": 80.3, "E2H1": 64.0, "E3H4": 24.1, "E1H4": 14.5,
                          "W4H4": 16.3, "W4H3": 88.8, "W4H5": 33.3, "E1H3": 28.8, "E1H5": 87.5}}
        for key, values in expected.items():
            for name, value in values.items():
                assert tables[key]["signals"][name]["raw_offset_s"] == pytest.approx(value, abs=0.06), name
        assert tables["A"]["arterial_loop"]["seconds_at_posted_speed"] == 183.59
        assert tables["A"]["arterial_loop"]["residual_over_two_cycles_s"] == 3.59

    def test_priorities_and_directions(self, tables):
        lines = {key: [(k["name"], k["direction"]) for k in tables[key]["lines"]] for key in KEYS}
        assert lines["A"] == [("H2", "east"), ("H6", "west"), ("V2", "north"), ("V6", "south"), ("H4", "east"), ("V4", "north"),
                              ("perimeter", "counterclockwise")]
        assert lines["B"] == [("H2", "east"), ("W3", "north"), ("E2", "south"), ("H4", "west"), ("W4", "north"), ("E1", "south"),
                              ("perimeter west", "counterclockwise"), ("perimeter east", "counterclockwise")]
        assert tables["A"]["priorities"] == ["arterial", "collector", "perimeter"]
        assert tables["B"]["priorities"] == ["arterial", "bridge row", "riverfront", "perimeter"]
        for table in tables.values():
            for line in table["lines"]:
                rank = table["priorities"].index(line["priority"])
                for stop in line["stops"]:  # A signal belongs to the highest of its lines.
                    owner = table["signals"][stop["signal"]]
                    assert table["priorities"].index(owner["priority"]) <= rank

    def test_the_wave_reaches_each_signal_at_its_green(self, tables):
        for table in tables.values():
            for line in table["lines"]:
                stops = line["stops"]
                for a, b in zip(stops, stops[1:]):
                    if not b["sets_offset"] or table["signals"][b["signal"]]["synchronized_with"] != a["signal"]:
                        continue
                    late = b["green_start_s"] - a["green_start_s"] - (b["travel_s"] - a["travel_s"])
                    assert abs((late + 45) % 90 - 45) < 1e-4

    def test_a_wrong_offset_is_seen_live(self, nets, tables, tmp_path):
        plan, table = aud.map_plan("B", aud.offset_values(tables["B"])), json.loads(json.dumps(tables["B"]))
        root = ET.fromstring(nets["B"])
        next(t for t in root.iter("tlLogic") if t.get("id") == "W4H4").set("offset", "17")
        problems = bm.add_live_onsets(plan, table, bm.observe_signals(ET.tostring(root), tmp_path))
        assert problems and all(p.startswith("W4H4") for p in problems)

    def test_zero_offsets(self, all_builds, nets):
        build = all_builds["A", True]
        assert all("_zero_offsets" in name for name in build.files)
        net, table = content(build, "net", True), json.loads(content(build, "offsets", True))
        assert set(aud.offset_values(table).values()) == {0} and table["policy"] == "all-zero"
        tl = rb'(<tlLogic [^>]*offset=")\d+"'
        assert net != nets["A"] and re.sub(tl, rb'\1"', net) == re.sub(tl, rb'\1"', nets["A"])


# --------------------------------------------------------------------------
# Damaged nets
# --------------------------------------------------------------------------
ROAD = "A_H2_V3H2toV4H2"  # Three lanes, into an AxC.
LOCAL = "L_H3_V1H3toV2H3"
CORNER = "C_H1_V6H1toV7H1"


def links(root, **attributes):
    return [c for c in root.iter("connection") if all(c.get({"edge": "from"}.get(k, k)) == v for k, v in attributes.items())]


def remove(root, connections):
    for c in connections:
        root.remove(c)


def edge(root, name):
    return next(e for e in root.iter("edge") if e.get("id") == name)


def junction(root, name):
    return next(j for j in root.iter("junction") if j.get("id") == name)


def phases(root, name):
    return next(t for t in root.iter("tlLogic") if t.get("id") == name).findall("phase")


def set_lanes(root, name, **values):
    for lane in edge(root, name).iter("lane"):
        for key, value in values.items():
            lane.set(key, value)


def dead_lane(root):
    remove(root, links(root, edge=ROAD, fromLane="2"))


def unfed_lane(root):
    remove(root, links(root, edge=CORNER, fromLane="1"))


def merge(root):
    links(root, edge=CORNER, fromLane="1")[0].set("toLane", "0")


def other_left_only_landing(root):
    for connection in links(root, edge="C_H4_V4H4toV5H4", fromLane="0"):
        connection.set("dir", "l")


def slow_lane(root):
    edge(root, ROAD).find("lane").set("speed", "8.33")


def slow_direction(root):
    set_lanes(root, ROAD, speed="11.18")


def wrong_target_lane(root):
    links(root, edge=ROAD, fromLane="2")[0].set("toLane", "0")


def two_targets(root):
    links(root, edge=ROAD, dir="r")[0].set("dir", "s")


def uturn(root):
    links(root, edge=ROAD, dir="l")[0].set("dir", "t")


def dead_end(root):
    junction(root, "V1H1").set("type", "dead_end")


def short_edge(root):
    set_lanes(root, ROAD, length="119.99")


def wrong_length(root):
    set_lanes(root, ROAD, length="140.50")


def wrong_curved_length(root):
    set_lanes(root, CORNER, length="190.00")


def all_green(root):
    phase = phases(root, "V4H4")[0]
    phase.set("state", "G" * len(phase.get("state")))


def permissive(root):
    phase = phases(root, "V4H4")[0]
    phase.set("state", phase.get("state").replace("G", "g"))


def swapped_index(root):
    a, b = links(root, edge=ROAD, dir="r")[0], links(root, edge=ROAD, dir="l")[0]
    i, j = a.get("linkIndex"), b.get("linkIndex")
    a.set("linkIndex", j)
    b.set("linkIndex", i)


def move_seconds(root, name, source, target, seconds):
    """The cycle keeps its length, so only the interval itself is wrong."""
    rows = phases(root, name)
    for n, change in ((source, -seconds), (target, seconds)):
        rows[n].set("duration", str(int(rows[n].get("duration")) + change))


def short_yellow(root):
    move_seconds(root, "V4H4", 1, 2, 1)


def two_seconds_all_red(root):
    """After the local street of an AxL, whose vehicles need all of the 7 s to cross the arterial."""
    assert phases(root, "V3H2")[11].get("duration") == "4"
    move_seconds(root, "V3H2", 11, 0, 2)


def never_served(root):
    indices = {int(c.get("linkIndex")) for c in links(root, edge=ROAD)}
    for phase in phases(root, "V4H2"):
        phase.set("state", "".join("r" if i in indices else s for i, s in enumerate(phase.get("state"))))


def long_all_red(root):
    move_seconds(root, "V4H4", 0, 2, 5)


def short_cycle(root):
    phases(root, "V4H4")[0].set("duration", "20")


def wrong_offset(root):
    next(t for t in root.iter("tlLogic") if t.get("id") == "V4H4").set("offset", "3")


def fractional_offset(root):
    logic = next(t for t in root.iter("tlLogic") if t.get("id") == "V4H4")
    logic.set("offset", logic.get("offset") + ".50")


def isolated(root):
    remove(root, links(root, to=LOCAL))


def few_origins(root):
    for feeder in {c.get("from") for c in links(root, to=LOCAL)}:
        remove(root, links(root, to=feeder))


def short_state(root):
    phases(root, "V4H4")[0].set("state", "G")


def fast_inside(root):
    lane = links(root, edge=ROAD, dir="r")[0].get("via")
    next(k for k in root.iter("lane") if k.get("id") == lane).set("speed", "13.90")


def no_length_inside(root):
    lane = links(root, edge=ROAD, dir="r")[0].get("via")
    next(k for k in root.iter("lane") if k.get("id") == lane).set("length", "0.00")


def left_from_the_right_lane(root):
    links(root, edge=ROAD, dir="r")[0].set("dir", "l")


def keep_clear_off(root):
    links(root, edge=ROAD, dir="s")[0].set("keepClear", "0")


def kink(root):
    lane = edge(root, CORNER).find("lane")
    points = lane.get("shape").split()
    x, y = map(float, points[-1].split(","))
    lane.set("shape", " ".join([*points[:-1], "{:.2f},{:.2f}".format(x + 0.1, y - 0.1)]))


def unregulated(root):
    junction(root, "V1H1").set("type", "unregulated")


def small_junction(root):
    junction(root, "V4H4").set("shape", "509,494 511,494 510,496")


def skipped_phase(root):
    """SUMO goes from phase 2 to phase 6, although the file lists the locked program."""
    phases(root, "V4H4")[2].set("next", "6")


def several_successors(root):
    phases(root, "V4H4")[2].set("next", "3 6")


def no_successor_number(root):
    phases(root, "V4H4")[2].set("next", "x")


def no_lane_change(root):
    set_lanes(root, ROAD, changeLeft="authority")


def no_lane_change_in_the_middle(root):
    edge(root, ROAD).findall("lane")[1].set("changeRight", "authority bus")


def stopped_inside(root):
    next(k for k in root.iter("lane") if k.get("id") == ":V4H2_13_0").set("speed", "0")


def moved_node(root):
    assert float(junction(root, "V4H4").get("x")) == 510
    junction(root, "V4H4").set("x", "999")


def slightly_moved_node(root):
    junction(root, "V4H4").set("y", "{:.2f}".format(float(junction(root, "V4H4").get("y")) + 0.03))


def nowhere(root):
    junction(root, "V4H4").set("x", "nan")


def other_end(root):
    edge(root, ROAD).set("to", "V5H2")


def closed_inside(root):
    """SUMO loads this net, but no passenger car gets to the road. Only duarouter says so."""
    inside = {c.get("via") for c in links(root, to=LOCAL)}
    for lane in root.iter("lane"):
        if lane.get("id") in inside:
            lane.set("disallow", "passenger")


DAMAGES = [
    ("S1", dead_lane), ("S2", unfed_lane), ("S3", merge), ("S4", other_left_only_landing), ("S5", slow_lane), ("S6", slow_direction),
    ("S7", wrong_target_lane), ("S7", dead_lane), ("S8", two_targets), ("S9", uturn), ("S9", dead_end), ("S10", short_edge),
    ("S11", wrong_length), ("S11", wrong_curved_length), ("S13", all_green), ("S14", permissive), ("S14", swapped_index),
    ("S15", short_yellow), ("S16", two_seconds_all_red), ("S17", never_served), ("S17", long_all_red), ("S18", short_cycle),
    ("S18", wrong_offset), ("S18", fractional_offset), ("S19", isolated), ("S20", few_origins), ("S21", isolated), ("S22", short_state),
    ("S23", fast_inside), ("S23", no_length_inside), ("S24", left_from_the_right_lane), ("S25", dead_lane), ("S26", keep_clear_off),
    ("S27", kink), ("S28", unregulated), ("S29", small_junction), ("S5", other_end), ("S12", no_lane_change),
    ("S12", no_lane_change_in_the_middle), ("S15", skipped_phase), ("S16", skipped_phase), ("S17", skipped_phase),
    ("S18", skipped_phase), ("S18", several_successors), ("S18", no_successor_number), ("S22", closed_inside),
    ("S25", no_lane_change), ("S25", no_lane_change_in_the_middle), ("S28", moved_node), ("S28", slightly_moved_node),
    ("S28", nowhere)]


class TestDamagedNets:
    def audit(self, data, table, tmp_path, only):
        path = tmp_path / "net.net.xml"
        path.write_bytes(data)
        return aud.audit_map(path, aud.map_plan("A"), table, True, tmp_path / "tmp", only)["checks"]

    @pytest.mark.parametrize("check, damage", DAMAGES, ids=["{}-{}".format(c, d.__name__) for c, d in DAMAGES])
    def test_is_caught(self, nets, tables, tmp_path, check, damage):
        root = ET.fromstring(nets["A"])
        before = ET.tostring(root)
        damage(root)
        assert ET.tostring(root) != before
        found = self.audit(ET.tostring(root), tables["A"], tmp_path, (check,))[check]
        assert not found["ok"] and found["problems"] and not found["incomplete"]
        # The check itself has seen it, and did not only stumble over an unreadable net.
        assert not found["problems"][0].startswith("could not be evaluated"), found["problems"]

    def test_the_undamaged_net_passes_on_the_same_way(self, nets, tables, tmp_path):
        found = self.audit(ET.tostring(ET.fromstring(nets["A"])), tables["A"], tmp_path, aud.CHECK_IDS)
        assert [k for k, v in found.items() if not v["ok"]] == []

    def test_a_harmless_successor_is_accepted(self, nets, tables, tmp_path):
        root = ET.fromstring(nets["A"])
        rows = phases(root, "V4H4")
        for n, phase in enumerate(rows):
            phase.set("next", str((n + 1) % len(rows)))
        found = self.audit(ET.tostring(root), tables["A"], tmp_path, ("S15", "S16", "S17", "S18"))
        assert all(v["ok"] for v in found.values())

    def test_a_lane_that_cannot_be_reached(self, nets, tables, tmp_path):
        """The left turn is on lane 2. From lane 0 there is no way to it."""
        root = ET.fromstring(nets["A"])
        no_lane_change(root)
        found = self.audit(ET.tostring(root), tables["A"], tmp_path, ("S12", "S25"))
        left = links(root, edge=ROAD, dir="l")[0].get("to")
        for check in ("S12", "S25"):
            assert "{}_0 cannot change lanes to get to {}".format(ROAD, left) in found[check]["problems"]
        raw = aud.RawNet(nets["A"])
        assert raw.lane_distances(ROAD, 0) == {0: 0, 1: 1, 2: 2} and aud.lane_change_problems(raw) == []

    @pytest.mark.parametrize("values", [{"speed": "0"}, {"speed": "-1"}, {"speed": "nan"}, {"speed": "inf"}, {"speed": "1e-9"},
                                        {"length": "nan"}, {"length": "inf"}, {"length": "-1"}])
    def test_a_malformed_internal_lane_never_reaches_the_solver(self, nets, tables, tmp_path, monkeypatch, values):
        monkeypatch.setattr(mg, "check_discrete_clearance", lambda *_: pytest.fail("the solver may not end"))
        root = ET.fromstring(nets["A"])
        stopped_inside(root)
        lane = next(k for k in root.iter("lane") if k.get("id") == ":V4H2_13_0")
        lane.set("speed", "6.51")
        for key, value in values.items():
            lane.set(key, value)
        start = time.monotonic()
        found = self.audit(ET.tostring(root), tables["A"], tmp_path, ("S16", "S23"))
        assert time.monotonic() - start < 5
        for check in ("S16", "S23"):
            assert not found[check]["ok"] and found[check]["problems"][0].startswith(":V4H2_13_0 has the ")

    def test_other_successors_never_reach_the_solver(self, nets, tables, tmp_path, monkeypatch):
        """The solver would take the phases in the wrong order."""
        solve, calls = mg.check_discrete_clearance, []
        monkeypatch.setattr(mg, "check_discrete_clearance", lambda net, name: calls.append(name) or solve(net, name))
        assert self.audit(nets["A"], tables["A"], tmp_path, ("S16",))["S16"]["ok"] and len(calls) == 41
        calls.clear()
        root = ET.fromstring(nets["A"])
        skipped_phase(root)
        found = self.audit(ET.tostring(root), tables["A"], tmp_path, aud.CHECK_IDS)
        assert calls == []
        for check in ("S15", "S16", "S17", "S18"):
            assert found[check]["problems"] == ["V4H4 phase 2 has the successor '6', expected 3"]

    @pytest.mark.parametrize("length", (1, 2))
    def test_a_circle_of_internal_lanes_does_not_hang(self, nets, tables, tmp_path, monkeypatch, length):
        """``mg.BuiltNet`` would never return, so the test fails at once if it is called."""
        monkeypatch.setattr(mg, "BuiltNet", lambda *_: pytest.fail("it would not end"))
        root = ET.fromstring(nets["A"])
        circle = [":V4H2_13_0", ":V4H2_9_0"][:length]
        for lane, following in zip(circle, circle[1:] + circle[:1]):
            links(root, edge=lane[:-2], fromLane="0")[0].set("via", following)
        path = tmp_path / "net.net.xml"
        path.write_bytes(ET.tostring(root))
        start = time.monotonic()
        result = aud.audit_map(path, aud.map_plan("A"), tables["A"], True, tmp_path / "tmp")
        assert time.monotonic() - start < 2
        assert not result["ok"] and {"S16", "S23"} <= set(result["summary"]["failed"])
        for check in ("S16", "S23"):
            problems = result["checks"][check]["problems"]
            assert len(problems) == length and all("around in a circle" in p for p in problems)
            assert problems[0].startswith(":V4H2_13_0 leads to " + circle[-1])

    def test_no_circle_in_the_maps(self, nets):
        for net in nets.values():
            connections = aud.RawNet(net).connections
            assert any(c.get("from").startswith(":") for c in connections) and aud.circular_internal_lanes(connections) == []

    def test_a_stopped_internal_lane_does_not_hang(self, nets, tmp_path):
        """With the real solver, in a process that can be stopped."""
        root = ET.fromstring(nets["A"])
        stopped_inside(root)
        path = tmp_path / "net.net.xml"
        path.write_bytes(ET.tostring(root))
        code = ("import sys, time; from tools import audit_multimap as aud; start = time.monotonic(); "
                "found = aud.audit_map(sys.argv[1], aud.map_plan('A'), None, False, sys.argv[2], ('S16', 'S23'))['checks']; "
                "assert time.monotonic() - start < 5; print(found['S16']['ok'], found['S23']['ok'], found['S23']['problems'][0])")
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-B", "-c", code, str(path), str(tmp_path / "tmp")], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        assert done.stdout.startswith("False False :V4H2_13_0 has the speed 0")

    @pytest.mark.parametrize("tag, name", [("junction", "V4H4"), ("edge", ROAD), ("lane", ROAD + "_0"), ("tlLogic", "V4H4")])
    def test_duplicate_ids(self, nets, tables, tmp_path, monkeypatch, tag, name):
        """No check may pass, because each view of the net keeps another one of the two. So none of them is made."""
        for owner, view in ((aud, "RawNet"), (mg, "BuiltNet")):
            monkeypatch.setattr(owner, view, lambda *_: pytest.fail("a view of a net with duplicates"))
        root = ET.fromstring(nets["A"])
        parent = edge(root, ROAD) if tag == "lane" else root
        element = next(k for k in parent.iter(tag) if k.get("id") == name)
        parent.insert(list(parent).index(element), ET.fromstring(ET.tostring(element)))
        path = tmp_path / "net.net.xml"
        path.write_bytes(ET.tostring(root))
        result = aud.audit_map(path, aud.map_plan("A"), tables["A"], True, tmp_path / "tmp")
        found, message = result["checks"], "{} {} is defined 2 times".format(tag, name)
        assert not any(v["ok"] for v in found.values())
        assert all("duplicate ID: " + message in v["problems"] for v in found.values())
        assert set(result["summary"]) == {"map", "net_sha256", "passed", "total", "failed", "duplicate_ids"}
        assert message in result["summary"]["duplicate_ids"] and "0 of 29" in aud.format_result(result)

    def test_a_file_that_is_no_xml(self, tables, tmp_path):
        path = tmp_path / "net.net.xml"
        path.write_bytes(b"<net>")
        result = aud.audit_map(path, aud.map_plan("A"), tables["A"], True, tmp_path / "tmp")
        assert not result["ok"] and result["summary"]["passed"] == 0 and result["summary"]["error"]

    @pytest.mark.parametrize("with_table, duarouter, incomplete", [(False, True, ["S18"]), (True, False, ["S22"]), (False, False, ["S18", "S22"])])
    def test_an_incomplete_audit_is_never_a_pass(self, nets, tables, tmp_path, with_table, duarouter, incomplete):
        path = tmp_path / "net.net.xml"
        path.write_bytes(nets["A"])
        result = aud.audit_map(path, aud.map_plan("A"), tables["A"] if with_table else None, duarouter, tmp_path / "tmp")
        assert not result["ok"] and result["incomplete"] and result["summary"]["failed"] == incomplete
        assert [k for k, v in result["checks"].items() if v["incomplete"]] == incomplete
        assert all(result["checks"][k]["problems"][0].startswith("incomplete") for k in incomplete)
        assert "INCOMPLETE" in aud.format_result(result)

    def test_a_wrong_offset_cannot_pass_without_the_table(self, nets, tmp_path):
        root = ET.fromstring(nets["A"])
        wrong_offset(root)
        path = tmp_path / "net.net.xml"
        path.write_bytes(ET.tostring(root))
        result = aud.audit_map(path, aud.map_plan("A"), None, True, tmp_path / "tmp")
        assert not result["ok"] and not result["checks"]["S18"]["ok"]

    @pytest.mark.parametrize("damage, failed", [
        (skipped_phase, {"S15", "S16", "S17", "S18"}), (no_lane_change, {"S12", "S25"}), (stopped_inside, {"S16", "S23"}),
        (moved_node, {"S28"})], ids=lambda v: getattr(v, "__name__", ""))
    def test_nets_that_once_passed_fail_the_whole_audit(self, nets, tables, tmp_path, damage, failed):
        """The counterexamples of the review had 29 of 29 checks. Only the checks meant for them fail now."""
        root = ET.fromstring(nets["A"])
        damage(root)
        path = tmp_path / "net.net.xml"
        path.write_bytes(ET.tostring(root))
        result = aud.audit_map(path, aud.map_plan("A"), tables["A"], True, tmp_path / "tmp")
        assert not result["ok"] and not result["incomplete"] and failed <= set(result["summary"]["failed"]) <= failed | {"S22"}

    def test_strict_routing_fails(self, nets, tables, tmp_path):
        root = ET.fromstring(nets["A"])
        closed_inside(root)
        found = self.audit(ET.tostring(root), tables["A"], tmp_path, ("S20", "S21", "S22"))
        assert found["S20"]["ok"] and found["S21"]["ok"] and not found["S22"]["ok"]
        assert found["S22"]["details"]["duarouter"] and found["S22"]["details"]["trips"] == 336
        assert any(p.startswith("duarouter: Error") for p in found["S22"]["problems"])
        assert not any(p.startswith("sumo:") for p in found["S22"]["problems"])

    @pytest.mark.parametrize("trips", (0, 100))
    def test_too_few_trips_are_no_pass(self, nets, tables, tmp_path, monkeypatch, trips):
        """Tools that say nothing are not enough."""
        sample = aud.sample_trips
        monkeypatch.setattr(aud, "sample_trips", lambda ctx: sample(ctx)[:trips])
        found = self.audit(nets["A"], tables["A"], tmp_path, ("S22",))["S22"]
        assert not found["ok"] and all("were routed, expected" in p for p in found["problems"])

    def test_more_lane_changes_than_allowed(self, nets, tables, tmp_path, monkeypatch):
        """No road has more than three lanes, so the limit is lowered instead."""
        monkeypatch.setattr(aud, "MAX_SHIFTS", 1)
        found = self.audit(nets["A"], tables["A"], tmp_path, ("S12", "S25"))
        assert not found["S12"]["ok"] and not found["S25"]["ok"]

    def test_an_unreadable_view_is_a_failure(self, nets, tables, tmp_path):
        """Without a link, the junction tables do not fit together any more."""
        root = ET.fromstring(nets["A"])
        remove(root, links(root, edge="A_H2_V5H2toV4H2", fromLane="2"))  # Other links follow in the junction's list.
        found = self.audit(ET.tostring(root), tables["A"], tmp_path, ("S11", "S13", "S16", "S29"))
        assert not any(v["ok"] for v in found.values())
        assert all("could not be evaluated" in v["problems"][0] for v in found.values())

    def test_a_part_of_the_checks_is_never_a_pass(self, nets, tables, tmp_path):
        path = tmp_path / "net.net.xml"
        path.write_bytes(nets["A"])
        assert not aud.audit_map(path, aud.map_plan("A"), tables["A"], False, tmp_path / "tmp", ("S1",))["ok"]

    def test_map_a_is_not_map_b(self, nets, tmp_path):
        path = tmp_path / "net.net.xml"
        path.write_bytes(nets["A"])
        found = aud.audit_map(path, aud.map_plan("B"), None, False, tmp_path / "tmp", ("S4", "S5", "S7", "S18", "S21", "S28"))
        assert found["summary"]["passed"] == 0

    def test_command_line(self, nets, tables, tmp_path):
        net, offsets, out = tmp_path / "net.net.xml", tmp_path / "offsets.json", tmp_path / "out.json"
        root = ET.fromstring(nets["B"])
        next(iter(root.iter("tlLogic"))).set("offset", "89")
        net.write_bytes(ET.tostring(root))
        offsets.write_text(json.dumps(tables["B"]))
        assert aud.main(["--net", str(net), "--map", "B", "--offsets", str(offsets), "--json", str(out)]) == 1
        assert json.loads(out.read_text())["summary"]["failed"] == ["S18"]
        assert aud.main(["--net", str(tmp_path / "none.xml"), "--map", "B"]) == 2
        offsets.write_text("[]")
        assert aud.main(["--net", str(net), "--map", "B", "--offsets", str(offsets)]) == 2

    def test_the_command_line_without_offsets_is_no_pass(self, nets, tmp_path, capsys):
        net = tmp_path / "net.net.xml"
        net.write_bytes(nets["B"])
        assert aud.main(["--net", str(net), "--map", "B"]) == 1
        assert "INCOMPLETE" in capsys.readouterr().out


class TestReportFile:
    @pytest.fixture
    def inputs(self, nets, tables, tmp_path, monkeypatch):
        monkeypatch.setattr(aud, "audit_map", lambda *_, **__: pytest.fail("must be refused before the audit"))
        net, offsets = tmp_path / "net.net.xml", tmp_path / "offsets.json"
        net.write_bytes(nets["A"])
        offsets.write_text(json.dumps(tables["A"]))
        return net, offsets

    def refused(self, inputs, out):
        before = [k.read_bytes() for k in inputs]
        assert aud.main(["--net", str(inputs[0]), "--map", "A", "--offsets", str(inputs[1]), "--json", str(out)]) == 2
        assert [k.read_bytes() for k in inputs] == before

    def test_inputs_are_not_overwritten(self, inputs, tmp_path):
        self.refused(inputs, inputs[0])
        self.refused(inputs, inputs[1])
        self.refused(inputs, tmp_path / "missing" / ".." / inputs[0].name)
        (tmp_path / "soft.json").symlink_to(inputs[0])
        os.link(inputs[1], tmp_path / "hard.json")
        self.refused(inputs, tmp_path / "soft.json")
        self.refused(inputs, tmp_path / "hard.json")

    def test_the_repository_is_protected(self, inputs, tmp_path):
        published_net = REPO / bm.PUBLISHED / bm.file_names("A")["net"]
        before, listing = published_net.read_bytes(), {k: sorted(os.listdir(REPO / k)) for k in (".", bm.PUBLISHED, "tools", "core")}
        (tmp_path / "soft").symlink_to(REPO / "configurations")
        for out in (published_net, REPO / "configurations/new.json", REPO / "tools/new.json", REPO / "core/new.json", REPO / "new.json",
                    REPO / "runs_part_b/new.json", MULTIMAP_ROOT, MULTIMAP_ROOT / ".." / "docs" / "new.json", tmp_path / "soft" / "new.json"):
            self.refused(inputs, out)
        assert aud.main(["--net", str(published_net), "--map", "A", "--json", str(published_net)]) == 2
        assert published_net.read_bytes() == before
        assert {k: sorted(os.listdir(REPO / k)) for k in listing} == listing

    def test_a_symlink_out_of_runs_multimap(self, inputs, tmp_path):
        with aud.temporary_directory(MULTIMAP_ROOT / "tmp", "report_test_") as work:
            (work / "soft").symlink_to(tmp_path)
            (work / "soft.json").symlink_to(tmp_path / "x.json")
            self.refused(inputs, work / "soft" / "x.json")
            self.refused(inputs, work / "soft.json")
            aud.write_report(work / "out.json", b"new", inputs)
            assert (work / "out.json").read_bytes() == b"new"
        assert not (tmp_path / "x.json").exists()

    def test_a_parent_directory_behind_a_symlink(self, inputs, tmp_path):
        """``link/..`` is the parent of the target of the link, not the directory with the link."""
        (tmp_path / "subdir").mkdir()
        with aud.temporary_directory(MULTIMAP_ROOT / "tmp", "report_test_") as work:
            (work / "link").symlink_to(tmp_path / "subdir")
            relative = os.path.relpath(work, os.getcwd())
            for out in ("{}/link/../file.json".format(work), "{}/link/../file.json".format(relative),
                        "{}/missing/../link/file.json".format(work), "{}/link/../{}/file.json".format(work, work.name)):
                self.refused(inputs, out)
                with pytest.raises(InputError, match="symlink"):
                    aud.report_destination(out)
                with pytest.raises(InputError, match="symlink"):
                    aud.write_report(out, b"new")
            assert os.listdir(work) == ["link"]
        (tmp_path / "back").symlink_to(REPO / "tools")
        self.refused(inputs, "{}/back/../file.json".format(tmp_path))
        assert not (tmp_path / "file.json").exists() and not (REPO / "file.json").exists()

    def test_a_parent_directory_without_a_symlink(self, tmp_path, monkeypatch):
        (tmp_path / "subdir").mkdir()
        monkeypatch.chdir(tmp_path / "subdir")
        for out in ("../out.json", "{}/subdir/../out.json".format(tmp_path)):
            assert aud.report_destination(out) == tmp_path / "out.json"
        with aud.temporary_directory(MULTIMAP_ROOT / "tmp", "report_test_") as work:
            assert aud.report_destination("{}/../{}/out.json".format(work, work.name)) == work / "out.json"

    def test_other_places(self, inputs, tmp_path):
        self.refused(inputs, tmp_path)
        self.refused(inputs, tmp_path / "missing" / "out.json")

    def test_the_report_is_replaced_in_one_step(self, tmp_path, monkeypatch):
        out = tmp_path / "out.json"
        aud.write_report(out, b"old")

        def fail(*_):
            raise OSError("disk full")

        monkeypatch.setattr(aud.os, "replace", fail)
        with pytest.raises(OSError):
            aud.write_report(out, b"new")
        monkeypatch.undo()
        assert out.read_bytes() == b"old" and os.listdir(tmp_path) == ["out.json"]
        aud.write_report(out, b"new")
        assert out.read_bytes() == b"new" and os.listdir(tmp_path) == ["out.json"]


# --------------------------------------------------------------------------
# Publication
# --------------------------------------------------------------------------
class Crash(BaseException):
    """Like a killed process: nothing in the transaction handles it."""


def fake(version):
    """Two small maps, eight files."""
    return [bm.MapBuild(key, "", {name: "{} {}".format(name, version).encode() for name in bm.file_names(key).values()})
            for key in KEYS]


def tree(root):
    """All files with their content and time, and all directories."""
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino) if p.is_file() else None
            for p in sorted(Path(root).rglob("*"))}


def published(root):
    folder = Path(root) / bm.PUBLISHED
    return {p.name: p.read_bytes() for p in folder.iterdir()} if folder.exists() else {}


def expected(builds):
    return {name: data for build in builds for name, data in build.files.items()}


def recover(root):
    transaction = bm.Transaction(root)
    with transaction.lock():
        actions = transaction.recover()
    assert [p.name for p in transaction.staging.iterdir()] == ["lock"]
    return actions


class TestPublication:
    def test_order_and_result(self, tmp_path, monkeypatch):
        order, install = [], bm.install_file
        monkeypatch.setattr(bm, "install_file", lambda a, b: (order.append(b.name), install(a, b)))
        bm.publish(fake(1), tmp_path)
        assert order == [bm.STEMS[k] + s for k in KEYS for s in (".net.xml", ".svg", ".offsets.json", ".build_report.json")]
        assert published(tmp_path) == expected(fake(1))
        assert [p.name for p in (tmp_path / bm.STAGING_ROOT).iterdir()] == ["lock"]
        before = tree(tmp_path / bm.PUBLISHED)
        assert "Unchanged" in bm.publish(fake(1), tmp_path)[-1]
        assert tree(tmp_path / bm.PUBLISHED) == before

    @pytest.mark.parametrize("old", (False, True))
    @pytest.mark.parametrize("at", range(8))
    def test_crash_before_an_installation(self, tmp_path, monkeypatch, at, old):
        if old:
            bm.publish(fake(1), tmp_path)
        install, calls = bm.install_file, []

        def crash(source, target):
            if len(calls) == at:
                raise Crash
            calls.append(target)
            install(source, target)

        monkeypatch.setattr(bm, "install_file", crash)
        with pytest.raises(Crash):
            bm.publish(fake(2), tmp_path)
        monkeypatch.undo()
        with pytest.raises(BuildError, match="interrupted"):
            bm.check_published(fake(2), tmp_path)
        assert recover(tmp_path)[0].startswith("rolled back")
        assert published(tmp_path) == (expected(fake(1)) if old else {})
        assert (tmp_path / bm.PUBLISHED).exists() == old
        bm.publish(fake(2), tmp_path)
        assert published(tmp_path) == expected(fake(2))

    @pytest.mark.parametrize("state, new", [("PREPARED", False), ("INSTALLING", False), ("COMMITTED", False)])
    def test_crash_when_the_journal_is_written(self, tmp_path, monkeypatch, state, new):
        """Without the entry COMMITTED, nobody knows if the checks before it were done, so the old files come back."""
        bm.publish(fake(1), tmp_path)
        write = bm.Transaction._write_journal

        def crash(folder, journal, now):
            if now == state:
                raise Crash
            write(folder, journal, now)

        monkeypatch.setattr(bm.Transaction, "_write_journal", staticmethod(crash))
        with pytest.raises(Crash):
            bm.publish(fake(2), tmp_path)
        monkeypatch.undo()
        recover(tmp_path)
        assert published(tmp_path) == expected(fake(2 if new else 1))

    @pytest.mark.parametrize("point", ("_clean", "rmtree"))
    def test_crash_while_cleaning_up(self, tmp_path, monkeypatch, point):
        bm.publish(fake(1), tmp_path)

        def crash(*_, **__):
            raise Crash

        monkeypatch.setattr(*((bm.Transaction, "_clean") if point == "_clean" else (bm.shutil, "rmtree")), crash)
        with pytest.raises(Crash):
            bm.publish(fake(2), tmp_path)
        monkeypatch.undo()
        recover(tmp_path)
        assert published(tmp_path) == expected(fake(2))

    def test_crash_during_the_recovery(self, tmp_path, monkeypatch):
        bm.publish(fake(1), tmp_path)
        install, calls = bm.install_file, []

        def crash(source, target):
            if len(calls) == 5:
                raise Crash
            calls.append(target)
            install(source, target)

        monkeypatch.setattr(bm, "install_file", crash)
        with pytest.raises(Crash):
            bm.publish(fake(2), tmp_path)
        monkeypatch.undo()
        self.crash_in_the_rollback(monkeypatch, 2)
        with pytest.raises(Crash):
            recover(tmp_path)
        monkeypatch.undo()
        assert published(tmp_path) not in (expected(fake(1)), expected(fake(2)))
        recover(tmp_path)
        assert published(tmp_path) == expected(fake(1))

    def crash_in_the_rollback(self, monkeypatch, at):
        restore, count = bm.restore_file, []

        def crash(source, target):
            if len(count) == at:
                raise Crash
            count.append(target)
            restore(source, target)

        monkeypatch.setattr(bm, "restore_file", crash)

    def fail_after_the_commit_is_visible(self, monkeypatch):
        """The journal is replaced, but the fsync of its directory fails."""
        fsync = fixed_map.fsync_directory

        def fail(path):
            journal = Path(path) / bm.JOURNAL
            if journal.is_file() and json.loads(journal.read_text())["state"] == bm.COMMITTED:
                raise OSError("fsync failed")
            fsync(path)

        monkeypatch.setattr(fixed_map, "fsync_directory", fail)

    def test_a_failed_commit_is_rolled_back(self, tmp_path, monkeypatch):
        bm.publish(fake(1), tmp_path)
        self.fail_after_the_commit_is_visible(monkeypatch)
        with pytest.raises(OSError, match="fsync failed"):
            bm.publish(fake(2), tmp_path)
        assert published(tmp_path) == expected(fake(1))
        assert [p.name for p in (tmp_path / bm.STAGING_ROOT).iterdir()] == ["lock"]

    @pytest.mark.parametrize("at", range(8))
    def test_a_failed_commit_and_an_interrupted_rollback(self, tmp_path, monkeypatch, at):
        bm.publish(fake(1), tmp_path)
        self.fail_after_the_commit_is_visible(monkeypatch)
        self.crash_in_the_rollback(monkeypatch, at)
        with pytest.raises(Crash):
            bm.publish(fake(2), tmp_path)
        monkeypatch.undo()
        assert published(tmp_path) != expected(fake(1))
        assert (published(tmp_path) == expected(fake(2))) == (at == 0)  # Otherwise they are mixed.
        journal, = bm.Transaction(tmp_path).journals()
        assert json.loads(journal.read_text())["state"] == bm.ROLLING_BACK
        assert recover(tmp_path)[0].startswith("rolled back")
        assert published(tmp_path) == expected(fake(1))

    def interrupted(self, tmp_path, monkeypatch, at=3):
        """A mixed set with its journal and backups."""
        bm.publish(fake(1), tmp_path)
        install, count = bm.install_file, []

        def crash(source, target):
            if len(count) == at:
                raise Crash
            count.append(target)
            install(source, target)

        monkeypatch.setattr(bm, "install_file", crash)
        with pytest.raises(Crash):
            bm.publish(fake(2), tmp_path)
        monkeypatch.undo()
        journal, = bm.Transaction(tmp_path).journals()
        return journal

    @pytest.mark.parametrize("state", ("COMMITTED", "SOMETHING"))
    def test_a_mixed_set_is_never_accepted(self, tmp_path, monkeypatch, state):
        journal = self.interrupted(tmp_path, monkeypatch)
        journal.write_bytes(bm.json_bytes(dict(json.loads(journal.read_text()), state=state)))
        before = tree(tmp_path)
        for _ in range(2):
            with pytest.raises(BuildError, match="by hand"):
                bm.publish(fake(2), tmp_path)
            assert tree(tmp_path) == before

    def test_a_damaged_backup_is_not_restored(self, tmp_path, monkeypatch):
        journal = self.interrupted(tmp_path, monkeypatch)
        next((journal.parent / "old").rglob("*.svg")).write_bytes(b"damaged")
        before = tree(tmp_path)
        with pytest.raises(BuildError, match="backup of .* is damaged"):
            recover(tmp_path)
        assert tree(tmp_path) == before

    def test_the_backups_stay_until_the_old_set_is_verified(self, tmp_path, monkeypatch):
        journal = self.interrupted(tmp_path, monkeypatch)
        monkeypatch.setattr(bm, "restore_file", lambda source, target: target.write_bytes(b"torn"))
        with pytest.raises(BuildError, match="not restored"):
            recover(tmp_path)
        assert journal.is_file() and len([p for p in (journal.parent / "old").rglob("*") if p.is_file()]) == 8

    def test_the_new_staging_directory_is_durable(self, tmp_path, monkeypatch):
        synced = []
        monkeypatch.setattr(bm, "fsync_directory", synced.append)
        with bm.Transaction(tmp_path).lock():
            assert {tmp_path / "configurations", tmp_path} <= set(synced)

    @pytest.mark.parametrize("old", (False, True))
    def test_a_check_before_the_commit(self, tmp_path, old):
        """It sees the new files, under the lock and with the backups. If it fails, the old ones come back."""
        if old:
            bm.publish(fake(1), tmp_path)
        seen = []

        def check():
            journal, = bm.Transaction(tmp_path).journals()
            backups = [p for p in (journal.parent / "old").rglob("*") if p.is_file()]
            with pytest.raises(BuildError, match="lock"):
                bm.publish(fake(3), tmp_path)
            seen.append((published(tmp_path) == expected(fake(2)), json.loads(journal.read_text())["state"], len(backups)))
            raise BuildError("Protected files changed")

        with pytest.raises(BuildError, match="Protected files changed"):
            bm.publish(fake(2), tmp_path, check)
        assert seen == [(True, bm.INSTALLING, 8 * old)]
        assert published(tmp_path) == (expected(fake(1)) if old else {})
        assert [p.name for p in (tmp_path / bm.STAGING_ROOT).iterdir()] == ["lock"]

    @pytest.mark.parametrize("change", ("missing", "old", "foreign"))
    def test_a_change_during_the_check_before_the_commit(self, tmp_path, monkeypatch, change):
        """The old set comes back. Only a file of someone else is kept, with the journal and all backups."""
        bm.publish(fake(1), tmp_path)
        states, write = [], bm.Transaction._write_journal
        monkeypatch.setattr(bm.Transaction, "_write_journal", staticmethod(
            lambda folder, journal, state: (states.append(state), write(folder, journal, state))))
        name = bm.file_names("A")["net"]
        target = tmp_path / bm.PUBLISHED / name

        def check():
            assert published(tmp_path) == expected(fake(2))
            if change == "missing":
                target.unlink()
            else:
                target.write_bytes(expected(fake(1))[name] if change == "old" else b"foreign")

        with pytest.raises(BuildError, match="by hand" if change == "foreign" else "changed before the commit"):
            bm.publish(fake(2), tmp_path, check)
        assert bm.COMMITTED not in states
        if change == "foreign":
            assert published(tmp_path) == {**expected(fake(2)), name: b"foreign"}
            journal, = bm.Transaction(tmp_path).journals()
            assert len([p for p in (journal.parent / "old").rglob("*") if p.is_file()]) == 8
        else:
            assert states[-1] == bm.ROLLING_BACK and published(tmp_path) == expected(fake(1))
            assert [p.name for p in (tmp_path / bm.STAGING_ROOT).iterdir()] == ["lock"]

    def test_restored_files_are_durable_before_the_backups_are_deleted(self, tmp_path, monkeypatch):
        """The rollback ends between its last rename and the fsync. The next one finds nothing left to restore."""
        self.interrupted(tmp_path, monkeypatch, at=1)

        def crash(source, target):
            os.replace(source, target)
            raise Crash

        monkeypatch.setattr(bm, "restore_file", crash)
        with pytest.raises(Crash):
            recover(tmp_path)
        assert published(tmp_path) == expected(fake(1))
        events, fsync, clean = [], bm.fsync_directory, bm.Transaction._clean
        monkeypatch.setattr(bm, "restore_file", lambda *_: pytest.fail("all files are restored"))
        monkeypatch.setattr(bm, "fsync_directory", lambda path: (events.append(Path(path)), fsync(path)))
        monkeypatch.setattr(bm.Transaction, "_clean", staticmethod(lambda folder: (events.append("clean"), clean(folder))))
        recover(tmp_path)
        assert tmp_path / bm.PUBLISHED in events[:events.index("clean")]
        assert published(tmp_path) == expected(fake(1))

    @pytest.mark.parametrize("removed", (False, True))
    def test_a_rollback_without_the_new_directory(self, tmp_path, monkeypatch, removed):
        """It was not created yet, or an earlier rollback has already removed it."""
        def crash(*_, **__):
            raise Crash

        if removed:
            monkeypatch.setattr(bm.Transaction, "_clean", staticmethod(crash))
            with pytest.raises(Crash):
                bm.publish(fake(1), tmp_path, lambda: (_ for _ in ()).throw(BuildError("no")))
        else:
            mkdir = Path.mkdir
            monkeypatch.setattr(Path, "mkdir", lambda path, *a, **k: crash() if path == tmp_path / bm.PUBLISHED else mkdir(path, *a, **k))
            with pytest.raises(Crash):
                bm.publish(fake(1), tmp_path)
        monkeypatch.undo()
        assert bm.Transaction(tmp_path).journals() and not (tmp_path / bm.PUBLISHED).exists()
        assert recover(tmp_path)[0].startswith("rolled back")
        assert not (tmp_path / bm.PUBLISHED).exists()

    def test_a_killed_process(self, tmp_path):
        """The same with a real process that ends at once in the middle."""
        bm.publish(fake(1), tmp_path)
        code = ("import os, sys; sys.path.insert(0, 'test'); import test_multimap_build as t; bm = t.bm; install = bm.install_file; "
                "bm.install_file = lambda a, b: os._exit(9) if b.name.endswith('.svg') else install(a, b); "
                "bm.publish(t.fake(2), sys.argv[1])")
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
        assert subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)], cwd=REPO, env=env).returncode == 9
        assert published(tmp_path) not in (expected(fake(1)), expected(fake(2)))  # Before the recovery, they are mixed.
        recover(tmp_path)
        assert published(tmp_path) == expected(fake(1))

    def test_an_error_restores_the_old_files_at_once(self, tmp_path, monkeypatch):
        bm.publish(fake(1), tmp_path)
        install = bm.install_file

        def fail(source, target):
            if target.name.endswith(".offsets.json"):
                raise OSError("disk full")
            install(source, target)

        monkeypatch.setattr(bm, "install_file", fail)
        with pytest.raises(OSError):
            bm.publish(fake(2), tmp_path)
        assert published(tmp_path) == expected(fake(1))
        assert [p.name for p in (tmp_path / bm.STAGING_ROOT).iterdir()] == ["lock"]

    def test_a_file_that_someone_else_changed_is_not_overwritten(self, tmp_path, monkeypatch):
        bm.publish(fake(1), tmp_path)
        install = bm.install_file

        def fail(source, target):
            if target.name.endswith(".svg"):
                target.with_name(bm.file_names("A")["net"]).write_bytes(b"foreign")
                raise Crash
            install(source, target)

        monkeypatch.setattr(bm, "install_file", fail)
        with pytest.raises(Crash):
            bm.publish(fake(2), tmp_path)
        monkeypatch.undo()
        with pytest.raises(BuildError, match="someone else"):
            recover(tmp_path)
        assert published(tmp_path)[bm.file_names("A")["net"]] == b"foreign"

    def test_one_publication_at_a_time(self, tmp_path):
        with bm.Transaction(tmp_path).lock():
            with pytest.raises(BuildError, match="lock"):
                bm.publish(fake(1), tmp_path)

    def test_symlinks_are_refused(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        root = tmp_path / "root"
        (root / "configurations").mkdir(parents=True)
        (root / bm.PUBLISHED).symlink_to(outside)
        with pytest.raises(BuildError, match="symlink"):
            bm.publish(fake(1), root)
        assert list(outside.iterdir()) == []


class TestModes:
    def test_the_published_files_match_and_nothing_is_written(self, builds, monkeypatch, capsys):
        folders = [REPO / bm.PUBLISHED, REPO / bm.STAGING_ROOT]
        before = [tree(f) for f in folders]
        monkeypatch.setattr(bm, "build_maps", lambda keys, zero_offsets: builds)
        assert bm.main(["--map", "all", "--check-only"]) == 0, capsys.readouterr().err
        assert [tree(f) for f in folders] == before
        stage2 = {
            "map_manifest.json",
            "nyc_gate_limits.json",
            "map_a_arterial_grid.qualification_report.json",
            "map_b_river_bridges.qualification_report.json",
            "map_a_arterial_grid.heatmap.svg",
            "map_b_river_bridges.heatmap.svg",
        }
        assert set(expected(builds)).issubset(set(before[0]))
        assert set(before[0]) - set(expected(builds)) <= stage2

    def test_a_changed_or_missing_file_is_found(self, tmp_path):
        bm.publish(fake(1), tmp_path)
        before = tree(tmp_path)
        bm.check_published(fake(1), tmp_path)
        assert tree(tmp_path) == before
        path = tmp_path / bm.PUBLISHED / bm.file_names("B")["svg"]
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(BuildError, match="river_bridges.svg differs"):
            bm.check_published(fake(1), tmp_path)
        path.unlink()
        with pytest.raises(BuildError, match="river_bridges.svg is missing"):
            bm.check_published(fake(1), tmp_path)

    @pytest.mark.parametrize("mode", ("--publish", "--check-only"))
    def test_zero_offsets_are_never_published(self, mode, monkeypatch, capsys):
        monkeypatch.setattr(bm, "build_maps", lambda *_: pytest.fail("must be refused before the build"))
        before = tree(REPO / bm.PUBLISHED)
        assert bm.main(["--map", "A", "--zero-offsets", mode]) == 2
        assert "never published" in capsys.readouterr().err
        assert tree(REPO / bm.PUBLISHED) == before

    def test_stage_only_stays_in_runs_multimap(self, builds, tmp_path, monkeypatch):
        monkeypatch.setattr(bm, "build_maps", lambda *_: pytest.fail("must be refused before the build"))
        for directory in (tmp_path / "x", REPO / "configurations/multimap", MULTIMAP_ROOT, MULTIMAP_ROOT / ".." / "docs"):
            assert bm.main(["--map", "A", "--stage-only", str(directory)]) == 2
        with aud.temporary_directory(MULTIMAP_ROOT / "tmp", "stage_test_") as work:
            bm.stage(builds, bm.stage_directory(work / "new"))
            assert {p.name: p.read_bytes() for p in (work / "new").iterdir()} == expected(builds)
            with pytest.raises(InputError, match="empty"):
                bm.stage_directory(work / "new")

    def test_a_changed_protected_file_is_an_error(self, monkeypatch):
        monkeypatch.setattr(mp, "capture_protected_inventory", lambda: {})
        monkeypatch.setattr(mp, "verify_protected_inventory", lambda before: [{"path": "core/x.py"}])
        with pytest.raises(BuildError, match="core/x.py"):
            with bm.protected_inventory():
                pass

    def test_publish_checks_the_inventory_before_and_after_the_commit(self, tmp_path, monkeypatch, capsys):
        """The whole mode, but below ``tmp_path``."""
        publish, calls, violations = bm.publish, [], []

        def verify(before):
            calls.append(len(bm.Transaction(tmp_path).journals()))
            return violations

        monkeypatch.setattr(mp, "capture_protected_inventory", lambda: {})
        monkeypatch.setattr(mp, "verify_protected_inventory", verify)
        monkeypatch.setattr(bm, "publish", lambda builds, **options: publish(builds, tmp_path, **options))
        monkeypatch.setattr(bm, "build_maps", lambda *_: fake(1))
        assert bm.main(["--map", "all", "--publish"]) == 0
        assert calls == [1, 0] and published(tmp_path) == expected(fake(1))
        monkeypatch.setattr(bm, "build_maps", lambda *_: fake(2))
        violations.append({"path": "core/x.py"})
        assert bm.main(["--map", "all", "--publish"]) == 1
        assert "core/x.py" in capsys.readouterr().err
        assert calls == [1, 0, 1, 0] and published(tmp_path) == expected(fake(1))


def test_the_archive_and_the_protected_files_are_intact():
    archive = mp.verify_archive_manifest()
    assert archive["ok"] and (archive["verified"], archive["total"]) == (76, 76)
    baseline = mp.load_protected_inventory(MULTIMAP_ROOT / "protected_inventory.json.gz")
    assert mp.verify_protected_inventory(baseline) == []
