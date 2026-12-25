"""Tests of tools/build_fixed_nyc_map.py and tools/qualify_merges.py (Plan v3, Phase A).

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv/bin/pytest test/test_build_fixed_nyc_map.py -q

All four treatments are built once per session, in parallel. Everything is written below
pytest's temporary directory; nothing is ever published into configurations/.

I7 (equal demand on both nets) covers a sample by default. All 20 DEV-cal and 60 DEV seeds:

    FIXED_MAP_FULL_DEMAND=1 .venv/bin/pytest test/test_build_fixed_nyc_map.py -q -k demand
"""

import copy
import dataclasses
import json
import multiprocessing
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

sys.dont_write_bytecode = True  # Some .pyc files are tracked, and experiments may be running.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import build_fixed_nyc_map as fixed
from tools import qualify_merges as qualify
from tools.build_fixed_nyc_map import BuildError, Checks, InputError, Link, NetDoc, TREATMENTS

fixed.prepare_environment()
ALL = ("full", "lanes", "signals", "metered")
REPAIRED = ("full", "lanes", "metered")
ORIGINAL_PATH = REPO / fixed.INPUT_NET
WORKERS = 4


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
def _pool():
    return ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn"))


@pytest.fixture(scope="session", autouse=True)
def protected_hashes():
    before = fixed.snapshot_protected()
    yield before
    fixed.verify_protected(before)


@pytest.fixture(scope="session")
def original():
    return NetDoc(ORIGINAL_PATH.read_bytes())


@pytest.fixture(scope="session")
def builds(protected_hashes):
    with _pool() as pool:
        return dict(zip(ALL, pool.map(fixed.build_treatment, ALL)))


@pytest.fixture(scope="session")
def docs(builds):
    return {name: NetDoc(build.net) for name, build in builds.items()}


@pytest.fixture(scope="session")
def net_paths(builds, tmp_path_factory):
    folder = tmp_path_factory.mktemp("nets")
    paths = {}
    for name, build in builds.items():
        paths[name] = folder / "{}.net.xml".format(name)
        paths[name].write_bytes(build.net)
    return paths


@pytest.fixture
def cached_build(builds, monkeypatch):
    """The command line with the session's builds instead of new ones."""
    monkeypatch.setattr(fixed, "build_treatment", lambda name, *args, **kwargs: builds[name])


def tree(root):
    """Every path below ``root`` with its content and modification time."""
    return {p.relative_to(root).as_posix(): (p.lstat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


def content(root):
    return {k: v for k, (_, v) in tree(root).items() if v is not None and not k.startswith(fixed.STAGING_ROOT)}


def main_outputs(root):
    return {k: root / v for k, v in fixed.default_outputs("full").items()}


# --------------------------------------------------------------------------
# Inputs, control build and reproducibility
# --------------------------------------------------------------------------
def test_protected_files_unchanged(protected_hashes, builds):
    assert protected_hashes == fixed.snapshot_protected()
    assert {k: protected_hashes[k] for k in fixed.FROZEN_SHA256} == fixed.FROZEN_SHA256
    for name in ("configurations/rou/str_sumo_nyc.rou.xml", "configurations/myconfig.fast.sumocfg",
                 "configurations/rl_episode_metrics.csv", "configurations/model/mappo_policy_nyc.pt"):
        assert name in protected_hashes


def test_changed_protected_file_is_detected(tmp_path):
    for name in fixed.FROZEN_SHA256:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((REPO / name).read_bytes())
    model = tmp_path / "configurations/model/policy.pt"
    model.parent.mkdir()
    model.write_bytes(b"1")
    before = fixed.snapshot_protected(tmp_path)
    fixed.verify_protected(before, tmp_path)
    model.write_bytes(b"2")
    with pytest.raises(BuildError, match="policy.pt"):
        fixed.verify_protected(before, tmp_path)
    (tmp_path / "configurations/myconfig.sumocfg").write_text("<configuration/>")
    with pytest.raises(InputError, match="frozen"):
        fixed.snapshot_protected(tmp_path)


def test_no_edit_rebuild_is_identical(original, tmp_path):
    raw, messages = fixed.run_netconvert(original.data, {}, (), tmp_path)
    assert fixed.canonical_xml(raw) == fixed.canonical_xml(original.data)
    # Exactly the 17 known unused-state warnings, and nothing about a missing SUMO_HOME.
    assert len(messages) == 17 and all("Unused state in tlLogic" in m for m in messages)
    assert fixed.no_edit_control(original, tmp_path / "again")["xml_equal"] is True


def test_no_edit_control_detects_a_difference(original, tmp_path, monkeypatch):
    raw, messages = fixed.run_netconvert(original.data, {}, (), tmp_path)
    changed = raw.replace(b'length="238.89"', b'length="238.88"', 1)
    assert changed != raw
    monkeypatch.setattr(fixed, "run_netconvert", lambda *a: (changed, messages))
    with pytest.raises(BuildError, match="differs"):
        fixed.no_edit_control(original, tmp_path)
    monkeypatch.setattr(fixed, "run_netconvert", lambda *a: (raw, messages + ["Warning: something new"]))
    with pytest.raises(BuildError, match="something new"):
        fixed.no_edit_control(original, tmp_path)


@pytest.mark.parametrize("name", ALL)
def test_build_is_reproducible(name, original, builds, tmp_path):
    for folder in ("a", "a_much_longer/second/directory"):
        net, messages = fixed.build_net(original, TREATMENTS[name], tmp_path / folder)
        assert net == builds[name].net and messages == builds[name].report["messages"]["allowed"]
    assert b"<!--" not in net and b"\r" not in net and net.endswith(b"</net>\n")


@pytest.mark.parametrize("old, new, message", [
    (b'state="GGGGGrrr"', b'state="GGGGGrrG"', "program of signal"),
    (b'from="396444295#0" to="5670719#2" fromLane="0"', b'from="396444295#0" to="5670719#2" fromLane="1"',
     "connections of 396444295#0"),
])
def test_stale_input_is_rejected(old, new, message, original, tmp_path):
    changed = original.data.replace(old, new)
    assert changed != original.data
    with pytest.raises(BuildError, match=message):
        fixed.build_net(NetDoc(changed), TREATMENTS["full"], tmp_path / "work")
    path = tmp_path / "changed.net.xml"
    path.write_bytes(changed)
    with pytest.raises(InputError, match="not the frozen"):
        fixed.build_treatment("full", path)


def test_wrong_tool_version_is_bad_input(tmp_path, monkeypatch, capsys):
    tool = tmp_path / "bin" / "netconvert"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\necho 'Eclipse SUMO netconvert 1.26.0'\n")
    tool.chmod(0o755)
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))
    assert fixed.main(["--stage-only", str(tmp_path / "stage")]) == 2
    assert "1.26.0" in capsys.readouterr().err


RELATIVE_SUMO_HOME = ".venv/lib/python3.14/site-packages/sumo"


@pytest.mark.skipif(not (REPO / RELATIVE_SUMO_HOME).is_dir(), reason="no SUMO in .venv")
def test_relative_sumo_home(tmp_path):
    """The repo's usual prefix, as a real command: netconvert runs in another working directory."""
    result = subprocess.run(
        [sys.executable, "tools/build_fixed_nyc_map.py", "--stage-only", str(tmp_path / "stage")], cwd=REPO,
        capture_output=True, text=True, env=dict(os.environ, SUMO_HOME=RELATIVE_SUMO_HOME))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "stage/maps/simple_nyc_fixed.net.xml").is_file()


@pytest.mark.skipif(not (REPO / RELATIVE_SUMO_HOME).is_dir(), reason="no SUMO in .venv")
def test_sumo_paths_are_absolute(monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SUMO_HOME", RELATIVE_SUMO_HOME)
    home = str((REPO / RELATIVE_SUMO_HOME).resolve())
    assert fixed.find_sumo_home() == fixed.sumo_env()["SUMO_HOME"] == home
    # Without the cache, which may hold a path found with another SUMO_HOME.
    for path in (fixed.find_binary("netconvert"), qualify.find_sumo.__wrapped__()):
        assert Path(path).is_absolute() and path.startswith(home)


# --------------------------------------------------------------------------
# Audit table and invariants
# --------------------------------------------------------------------------
# Plan v3 section 3. Lane drops are 24, not 23: only 963575587#0 leaves the "4+ lanes" class.
AUDIT = {
    #           full  lanes  signals metered
    "lanes": (355, 355, 360, 355), "connections": (452, 452, 449, 452), "movements": (203,) * 4,
    "dead_lanes": (0, 0, 13, 0), "dead_edges": (0, 0, 8, 0), "signals": (42, 51, 42, 51),
    "unserved_green": (0, 6, 0, 5), "single_approach_all_red": (0, 4, 0, 4), "unused_links": (0, 15, 0, 6),
    "conflicting_greens": (0,) * 4, "missing_links": (0,) * 4, "never_green": (0,) * 4,
    "simultaneous_signal_merges": (0,) * 4, "zipper_junctions": (2, 2, 0, 2), "lane_drops": (24, 24, 26, 24),
    "uturns": (6,) * 4, "reachable_pairs": (15258,) * 4, "passenger_edges": (132,) * 4, "origins": (127,) * 4,
    "destinations": (125,) * 4, "strata": ({"L_2f": 28, "L_1f": 14, "M": 81, "X": 2},) * 4,
    "short_under_20m": (16,) * 4, "short_under_33m": (25,) * 4,
}


@pytest.mark.parametrize("name", ALL)
def test_audit_acceptance(name, builds):
    after = builds[name].report["audit_table"]["after"]
    assert after == {row: values[ALL.index(name)] for row, values in AUDIT.items()}
    assert builds[name].report["audit_table"]["before"] == fixed.ORIGINAL_AUDIT


@pytest.mark.parametrize("name", ALL)
def test_all_static_checks_ran_and_passed(name, builds):
    checks = builds[name].report["checks"]
    assert all(checks.values())
    assert {"I1", "I2", "I3", "I4", "I5", "I6", "audit_table", "signal_links", "signal_programs", "signal_sequence",
            "untouched_junctions", "continuous_lane_paths", "duarouter_all_pairs", "geometry_limits",
            "no_unfed_lanes", "removed_signals_absent", "no_simultaneous_same_edge_foes"} <= set(checks)


@pytest.mark.parametrize("name", ALL)
def test_identity_invariants(name, original, docs, net_paths):
    """I1 to I5, checked again without the builder's own comparison code."""
    from core.Util import ConnectionInfo
    from core.demand_manifest import classify_destinations
    doc = docs[name]
    assert list(doc.edges) == list(original.edges) and len(doc.edges) == 132
    before, after = ConnectionInfo(str(ORIGINAL_PATH)), ConnectionInfo(str(net_paths[name]))
    assert after.edge_list == before.edge_list
    assert after.outgoing_edges_dict == before.outgoing_edges_dict
    assert after.edge_length_dict == before.edge_length_dict
    moves = {(l.from_edge, l.to_edge, a["dir"]) for l, a in doc.links.items()}
    assert moves == {(l.from_edge, l.to_edge, a["dir"]) for l, a in original.links.items()} and len(moves) == 203
    assert len({(edge, direction) for edge, _, direction in moves}) == 203
    for edge in original.edges:  # Serialized text, not only the number.
        assert {l.get("length") for l in doc.lanes(edge)} == {original.lanes(edge)[0].get("length")}
    old, new = classify_destinations(ORIGINAL_PATH), classify_destinations(net_paths[name])
    assert {k: (v.stratum, v.feeder_edges, v.reachable_origins) for k, v in old.items()} == \
        {k: (v.stratum, v.feeder_edges, v.reachable_origins) for k, v in new.items()}


def test_seed_blocks_and_training_roster(net_paths):
    """I6 on the published treatment; the builder checks the others."""
    from core.demand_manifest import load_net
    before, after = (fixed.seed_plan(load_net(p)) for p in (ORIGINAL_PATH, net_paths["full"]))
    assert before == after
    assert len(before["roster"]) == 4925 and sorted(before["permutations"]) == [101, 102, 103]
    assert [len(before["blocks"][b]) for b in ("DEV-cal", "DEV")] == [20, 60]


def test_identity_checks_can_fail(original, net_paths, tmp_path):
    """A turned movement and a changed length must be noticed."""
    data = net_paths["full"].read_bytes()
    for old, new, failed in ((b'fromLane="0" toLane="0" via=":42438674_0_0" dir="r"',
                              b'fromLane="0" toLane="0" via=":42438674_0_0" dir="s"', "I2"),
                             (b'length="244.52"', b'length="244.53"', "I3")):
        assert old in data
        path = tmp_path / "{}.net.xml".format(failed)
        path.write_bytes(data.replace(old, new))
        checks = Checks()
        fixed.check_identity(checks, original, NetDoc(path.read_bytes()), TREATMENTS["full"], ORIGINAL_PATH, path)
        assert checks.passed[failed] is False


# --------------------------------------------------------------------------
# I7: demand
# --------------------------------------------------------------------------
def demand_signature(job):
    """Every requested trip and deadline that one scenario seed gives on one net."""
    net_path, seed, folder = job
    folder = Path(folder)
    folder.mkdir(parents=True)
    os.chdir(folder)  # Nothing may land in the repo, whatever the generator does.
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    from core.demand_manifest import build_stratum_map
    from core.target_vehicles_generation_protocols import target_vehicles_generator
    vehicles, manifest = target_vehicles_generator(net_path).generate_vehicles(
        450, 150, 2, None, net_path, spawn_interval=0.5, seed=seed, run_dir=str(folder), full_initial_route=True,
        exclude_same_edge=True, avoid_double_sampling=True, return_manifest=True,
        stratum_map=build_stratum_map(net_path))
    return ([dataclasses.astuple(t) for t in manifest.trips],
            [(v.vehicle_id, v.destination, v.start_time, v.deadline) for v in vehicles])


def test_demand_identical(net_paths, tmp_path):
    from tools.stats_protocol import DEFAULT_QUOTAS, freeze_seeds, pattern2_classifier
    frozen = freeze_seeds(pattern2_classifier(ORIGINAL_PATH), {b: DEFAULT_QUOTAS[b] for b in ("DEV-cal", "DEV")})
    if os.environ.get("FIXED_MAP_FULL_DEMAND"):
        seeds, names = frozen.seeds("DEV-cal") + frozen.seeds("DEV"), ["full"]
        assert len(seeds) == 80
    else:  # Two calibration seeds and one DEV seed per stratum.
        seeds = frozen.seeds("DEV-cal")[:2] + [frozen.seeds("DEV", [h])[0] for h in ("L_2f", "L_1f", "M")]
        names = ["full"]
    nets = {"original": str(ORIGINAL_PATH), **{n: str(net_paths[n]) for n in names}}
    jobs = [(path, seed, str(tmp_path / name / str(seed))) for name, path in nets.items() for seed in seeds]
    with _pool() as pool:
        results = list(pool.map(demand_signature, jobs))
    reference = results[:len(seeds)]
    assert all(len(trips) == 600 and len(vehicles) == 450 for trips, vehicles in reference)
    for number in range(1, len(nets)):
        for seed, old, new in zip(seeds, reference, results[number * len(seeds):]):
            assert old == new, "seed {}".format(seed)


# --------------------------------------------------------------------------
# Lanes and connections
# --------------------------------------------------------------------------
# edge: (lanes, {(from lane, to edge, to lane)}), written out from the plan.
LANES = {
    "396444293#7": (5, {(i, "396444295#0", i) for i in range(5)}),
    "396444295#0": (5, {(i, "5670719#2", 0) for i in range(5)}),
    "852992102#3": (3, {(i, "852992108#0", i) for i in range(3)}),
    "852992108#0": (3, {(i, "496993765#0", i) for i in range(3)}),
    "496993765#0": (3, {(i, "496993920#0", 0) for i in range(3)}),
    "963575586#3": (3, {(i, "963575587#0", i) for i in range(3)}),
    "963575587#0": (3, {(0, "194923812#0", 0), (1, "194923812#0", 0), (2, "194923795#0", 0)}),
    "420598330#0": (4, {(i, "986615539#0", i) for i in range(4)}),
    "986615539#0": (4, {(i, "986615541#0", i) for i in range(4)}),
    "1018454469#0": (4, {(i, "986615542#0", i) for i in range(4)}),
    "986615542#0": (4, {(i, "1021124545#0", i) for i in range(4)}),
    "1268207914#0": (2, {(0, "1027130508#0", 2), (1, "1027130508#0", 3)}),
    "1041018376": (1, {(0, "36806659", 0)}),
}


def links_from(doc, edge):
    return {(l.from_lane, l.to_edge, l.to_lane) for l in doc.links if l.from_edge == edge}


@pytest.mark.parametrize("name", REPAIRED)
def test_exact_lane_mappings(name, original, docs):
    doc = docs[name]
    for edge, (lanes, links) in LANES.items():
        assert (len(doc.lanes(edge)), links_from(doc, edge)) == (lanes, links), edge
    for edge in set(original.edges) - set(LANES):
        assert len(doc.lanes(edge)) == len(original.lanes(edge)), edge
        assert links_from(doc, edge) == links_from(original, edge), edge
    assert doc.junctions["8913108828"].get("type") == "priority"
    assert doc.junctions["7956044496"].get("type") == "priority"


def test_signals_treatment_changes_no_lane(original, docs):
    assert set(docs["signals"].links) == set(original.links)
    for edge in original.edges:
        assert [l.attrib for l in docs["signals"].lanes(edge)] == [l.attrib for l in original.lanes(edge)]


@pytest.mark.parametrize("name", ALL)
def test_same_edge_merges(name, docs):
    merges = {key: docs[name].node_of(links[0]) for key, links in fixed.same_edge_merges(docs[name]).items()}
    expected = {} if name == "signals" else {
        ("396444295#0", "5670719#2", 0): "42438674", ("496993765#0", "496993920#0", 0): "42439826",
        ("963575587#0", "194923812#0", 0): "42429663"}
    assert merges == expected


@pytest.mark.parametrize("name", ALL)
def test_lane_paths_and_duarouter(name, builds):
    report = builds[name].report
    assert report["lane_paths"]["pairs"] == 15258 and report["lane_paths"]["pairs_without_lane_change_path"] == 0
    assert report["route_changes"]["pairs"] == 15258
    assert report["route_changes"]["changed"] == len(report["route_changes"]["changed_pairs"])
    if name == "signals":
        assert report["route_changes"]["changed"] == 0


# --------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------
REMOVED = {"42427483", "42427812", "42430263", "42434807", "42438674", "GS_42445310", "42434285", "42435598",
           "42439826", "42439840", "42444909"}
COMPACTED = {
    "GS_42443676": ["rGGGG", "ryyyy", "Grrrr", "yrrrr"], "42429659": ["Gr", "yr", "rG", "ry"],
    "42439280": ["Gr", "yr", "rG", "ry"], "42453630": ["GGrrrrr", "yyrrrrr", "rrGGGGG", "rryyyyy"],
    "GS_42427371": ["GGGGrr", "yyyyrr", "rrrrGG", "rrrryy"], "GS_5545401594": ["GGGGrr", "yyyyrr", "rrrrGG", "rrrryy"],
    "42437914": ["GGgrrrrrr", "yyyrrrrrr", "rrrGGGGGG", "rrryyyyyy"],
    "42434821": ["GGrrrrr", "yyrrrrr", "rrrrrrr", "rrGGGGG", "rryyyyy"], "42439830": ["GGGr", "yyyr", "rrrG", "rrry"],
}


def states(doc, signal):
    return [p["state"] for p in doc.phases(signal)]


@pytest.mark.parametrize("name", ALL)
def test_removed_signals_absent(name, original, docs):
    doc = docs[name]
    removed = REMOVED if name in ("full", "signals") else {"42438674", "42439826"}
    assert set(doc.signals) == set(original.signals) - removed
    assert not removed & {a.get("tl") for a in doc.links.values()}
    for junction in {s.replace("GS_42445310", "42445310") for s in removed}:
        zipper = name != "signals" and junction in ("42438674", "42439826")
        assert doc.junctions[junction].get("type") == ("zipper" if zipper else "priority")
        assert not any("linkIndex" in a for l, a in doc.links.items() if doc.node_of(l) == junction)


@pytest.mark.parametrize("name", ALL)
def test_signal_programs_and_untouched_signals(name, original, docs):
    doc = docs[name]
    compacted = {} if name == "lanes" else COMPACTED
    for signal in doc.signals:
        if signal in compacted:
            assert states(doc, signal) == compacted[signal]
        elif signal == "42429663" and name != "signals":
            continue
        else:
            assert doc.phases(signal) == original.phases(signal), signal
            assert set(doc.signal_links()[signal].values()) == set(original.signal_links()[signal].values()), signal


@pytest.mark.parametrize("name", REPAIRED)
def test_split_phase_signal(name, docs):
    doc = docs[name]
    assert [(p["duration"], p["state"], p.get("minDur"), p.get("maxDur")) for p in doc.phases("42429663")] == [
        ("20", "GrGrr", "5", "25"), ("3", "yrGrr", None, None), ("20", "rGGrr", "5", "25"), ("3", "ryyrr", None, None),
        ("42", "rrrGG", "5", "50"), ("3", "rrryy", None, None)]
    assert {i: str(l) for l, i in doc.signal_links()["42429663"].items()} == {
        0: "963575587#0_0->194923812#0_0", 1: "963575587#0_1->194923812#0_0", 2: "963575587#0_2->194923795#0_0",
        3: "127693199#0_0->194923812#0_0", 4: "127693199#0_0->194923795#0_0"}


def test_signals_treatment_keeps_ninth_avenue_program(original, docs):
    assert docs["signals"].phases("42429663") == original.phases("42429663")
    assert docs["signals"].signal_links()["42429663"] == original.signal_links()["42429663"]


def test_lanes_keeps_uncompacted_programs(original, docs):
    """R2-H1: netconvert compacts GS_5545401594 silently unless its program is given."""
    doc = docs["lanes"]
    assert states(doc, "GS_5545401594") == ["GGGGGrrr", "yyyyyrrr", "rrrrrGGG", "rrrrryyy"]
    table = doc.signal_links()["GS_5545401594"]
    assert table[Link("1268207914#0", 0, "1027130508#0", 2)] == 6
    assert table[Link("1268207914#0", 1, "1027130508#0", 3)] == 7
    for signal in ("42439830", "42439842", "42427426"):
        assert doc.phases(signal) == original.phases(signal)
        assert doc.signal_links()[signal] == original.signal_links()[signal]


@pytest.mark.parametrize("name", ("full", "metered"))
def test_link_remaps(name, original, docs):
    table = {s: {i: str(l) for l, i in links.items()} for s, links in docs[name].signal_links().items()}
    assert table["42434821"] == {
        0: "5670297#0_0->396444295#0_0", 1: "5670297#0_0->396444295#0_1",
        **{i + 2: "396444293#7_{0}->396444295#0_{0}".format(i) for i in range(5)}}
    assert table["42439830"] == {**{i: "852992108#0_{0}->496993765#0_{0}".format(i) for i in range(3)},
                                 3: "496986855#0_0->496993765#0_0"}
    assert table["GS_5545401594"] == {
        **{i: "989270322#0_{0}->1027130508#0_{0}".format(i) for i in range(4)},
        4: "1268207914#0_0->1027130508#0_2", 5: "1268207914#0_1->1027130508#0_3"}
    for signal in ("42439842", "42427426"):
        assert docs[name].signal_links()[signal] == original.signal_links()[signal]


@pytest.mark.parametrize("name", ALL)
def test_kept_connections_keep_signal_sequence(name, original, docs):
    exempt = {"full": {"GS_42443676", "42429663"}, "metered": {"GS_42443676", "42429663"},
              "lanes": {"42429663"}, "signals": {"GS_42443676"}}[name]
    spec, doc = TREATMENTS[name], docs[name]
    assert set(spec.timing_exemptions) == exempt
    old_links, new_links = original.signal_links(), doc.signal_links()
    for signal in set(doc.signals) - exempt:
        for link, index in old_links[signal].items():
            new = new_links[signal][spec.map_link(link)]
            assert [(p["duration"], p["state"][index]) for p in original.phases(signal)] == \
                [(p["duration"], p["state"][new]) for p in doc.phases(signal)]


def test_silent_compaction_is_detected(original, tmp_path):
    """The defect of the Round 2 reconstruction, built again on purpose."""
    spec = TREATMENTS["lanes"]
    patches = fixed.render_patches(original, spec)
    without, count = re.subn(r'    <tlLogic id="GS_5545401594".*?</tlLogic>\n', "", patches["patch.tll.xml"], flags=re.S)
    assert count == 1
    raw, _ = fixed.run_netconvert(original.data, {**patches, "patch.tll.xml": without}, spec.unset_junctions, tmp_path)
    doc = NetDoc(raw)
    assert len(states(doc, "GS_5545401594")[0]) == 6, "netconvert no longer compacts; the explicit program may go"
    checks = Checks()
    fixed.check_signals(checks, original, doc, spec)
    assert checks.passed["signal_programs"] is False and checks.passed["signal_links"] is False


# --------------------------------------------------------------------------
# Right of way
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", REPAIRED)
def test_right_of_way(name, original, docs):
    doc = docs[name]
    for node, lanes in (("42438674", 5), ("42439826", 3)):
        rights = doc.right_of_way(node)
        assert len(rights) == lanes
        for link, right in rights.items():
            assert right["state"] == "Z" and right["foes"] == right["response"] == set(rights) - {link}
    assert {doc.node_of(l) for l, a in doc.links.items() if a["state"] == "Z"} == {"42438674", "42439826"}
    straight = [Link("963575587#0", i, "194923812#0", 0) for i in (0, 1)]
    rights, table = doc.right_of_way("42429663"), doc.signal_links()["42429663"]
    assert straight[1] in rights[straight[0]]["foes"]  # They merge, so the program has to separate them.
    assert all(not (s[table[straight[0]]] in "Gg" and s[table[straight[1]]] in "Gg") for s in states(doc, "42429663"))
    assert fixed.simultaneous_signal_conflicts(doc) == []
    changed = fixed.changed_nodes(original, TREATMENTS[name])
    assert {"42439842", "42427426", "9119739665", "9119739666", "42437688"} <= set(changed)
    untouched = [n for n in original.junctions if n not in changed and any(original.node_of(l) == n for l in original.links)]
    assert len(untouched) > 50
    assert all(doc.right_of_way(n) == original.right_of_way(n) for n in untouched)


def test_right_of_way_checks_can_fail(original, builds):
    spec = TREATMENTS["full"]
    for old, new, check in ((b'state="Z"', b'state="M"', "zipper_right_of_way"),
                            (b'state="rGGrr"', b'state="GGGrr"', "no_simultaneous_same_edge_foes")):
        data = builds["full"].net.replace(old, new, 1)
        assert data != builds["full"].net
        checks = Checks()
        fixed.check_right_of_way(checks, original, NetDoc(data), spec)
        assert checks.passed[check] is False


# --------------------------------------------------------------------------
# Geometry and report
# --------------------------------------------------------------------------
def test_geometry_limits():
    classify = fixed.classify_geometry
    assert classify("any", 100.0, 100.9) == "normal"
    assert classify("any", 5.0, 5.9) == "fail"  # Under 1 m, but 15% off.
    assert classify("any", 100.0, 101.1) == "fail"
    assert classify("986615539#0", 12.72, 16.7) == "exception"
    assert classify("986615539#0", 12.72, 17.8) == "fail"  # 5.08 m.
    assert classify("986615539#0", 6.0, 9.0) == "fail"  # Ratio 0.67.
    assert classify("127693199#0", 253.38, 254.98) == "neighbour_exception"
    assert classify("127693199#0", 253.38, 255.48) == "fail"


EXCEPTIONS = {"986615539#0", "986615542#0", "852992108#0", "963575587#0", "1041018376", "420598330#0", "852992102#3",
              "963575586#3", "1018454469#0"}
NEIGHBOURS = {"127693199#0": 2.0, "194923795#0": 2.0, "1312939985#0": 2.0, "396444294#15": 2.0, "496986855#0": 2.0,
              "989270322#0": 2.0, "36806659": 4.0}


@pytest.mark.parametrize("name", ALL)
def test_only_reviewed_edges_leave_the_normal_band(name, original, docs):
    """Every lane of the built net, without the report. A new exception needs a review and an edit here."""
    assert set(fixed.GEOMETRY_EXCEPTIONS) == EXCEPTIONS and fixed.GEOMETRY_NEIGHBOUR_LIMITS_M == NEIGHBOURS
    outside = set()
    for edge in docs[name].edges:
        for lane in docs[name].lanes(edge):
            explicit, geometric = float(lane.get("length")), fixed.shape_length(lane.get("shape"))
            delta, ratio = abs(explicit - geometric), explicit / geometric
            assert delta <= 5.0 and 0.70 <= ratio <= 1.30, lane.get("id")
            if delta > 1.0 or not 0.90 <= ratio <= 1.10:
                outside.add(edge)
                assert delta <= NEIGHBOURS.get(edge, 5.0), lane.get("id")
    assert outside == (set() if name == "signals" else EXCEPTIONS | set(NEIGHBOURS))
    # Why the neighbours are there: they are not edited, but touch an end of an edge that lost a lane.
    ends = {original.edges[e.edge].get(k) for e in fixed.LANE_EDITS if e.narrowed for k in ("from", "to")}
    assert not set(NEIGHBOURS) & {e.edge for e in fixed.LANE_EDITS}
    assert all({original.edges[e].get("from"), original.edges[e].get("to")} & ends for e in NEIGHBOURS)


@pytest.mark.parametrize("name", ALL)
def test_geometry_report(name, original, builds, docs):
    geometry = builds[name].report["geometry"]
    rows = {(r["edge"], r["lane"]): r for r in geometry["lanes"]}
    nodes = set(geometry["changed_nodes"])
    for edge, element in original.edges.items():
        if {element.get("from"), element.get("to")} & nodes:
            assert all((edge, i) in rows for i in range(len(docs[name].lanes(edge)))), edge
    assert all(r["status"] != "fail" for r in rows.values())
    beyond = {r["edge"] for r in rows.values() if r["status"] != "normal"}
    if name == "signals":
        assert not beyond
    else:
        assert beyond == set(fixed.GEOMETRY_EXCEPTIONS) | set(fixed.GEOMETRY_NEIGHBOUR_LIMITS_M)
        assert all(abs(r["fixed"]["delta_m"]) <= 5.0 and 0.70 <= r["fixed"]["ratio"] <= 1.30 for r in rows.values())


@pytest.mark.parametrize("name", ALL)
def test_report_has_no_local_paths(name, builds, tmp_path):
    outputs = {k: tmp_path / v for k, v in fixed.default_outputs(name).items()}
    text = fixed.make_artifacts(builds[name], outputs, None)["report"].decode("utf-8")
    assert not fixed.local_path_leaks(text)
    for forbidden in (str(REPO), str(tmp_path), Path.home().name + "/", "/tmp"):
        assert forbidden not in text
    report = json.loads(text)
    assert report["outputs"]["net_sha256"] == fixed.sha256_bytes(builds[name].net)
    assert report["audit"]["after"]["net"] == fixed.default_outputs(name)["net"]
    assert report["qualification"] == {"required": name == "full", "provided": False, "artifact": None}


def test_path_leaks_are_detected():
    for text in ('"/tmp/x"', '"/home/someone/x"', '"2026-12-23T19:00:00"', '"/srv/net.xml"'):
        assert fixed.local_path_leaks(text)


# --------------------------------------------------------------------------
# Output paths
# --------------------------------------------------------------------------
def test_path_collisions_rejected(tmp_path, cached_build, capsys):
    maps = tmp_path / "configurations" / "maps"
    maps.mkdir(parents=True)
    root = ["--output-root", str(tmp_path)]

    def refused(message, *arguments):
        before = tree(tmp_path)
        assert fixed.main([*root, *arguments]) == 2
        assert message in capsys.readouterr().err
        assert tree(tmp_path) == before
    same = str(maps / "same.net.xml")
    refused("same file", "--output-net", same, "--report-json", same)
    refused("must end in .net.xml", "--output-net", str(maps / "fixed.xml"))
    refused("outside", "--output-net", str(tmp_path.parent / "elsewhere.net.xml"))

    link = maps / "link.net.xml"
    link.symlink_to(maps / "target.net.xml")
    refused("symlink", "--output-net", str(link))
    alias = tmp_path / "alias"
    alias.symlink_to(maps)
    refused("same file", "--output-net", same, "--report-json", str(alias / "same.net.xml"))
    (maps / "one.json").write_text("{}")
    os.link(maps / "one.json", maps / "two.net.xml")
    refused("same file", "--output-net", str(maps / "two.net.xml"), "--report-json", str(maps / "one.json"))

    refused("protected input", "--output-net", str(tmp_path / fixed.INPUT_NET))
    main_net, ablation = fixed.MAIN_OUTPUTS["net"], fixed.default_outputs("lanes")["net"]
    refused("belongs to treatment full", "--treatment", "lanes", "--output-net", str(tmp_path / main_net))
    refused("belongs to treatment lanes", "--output-net", str(tmp_path / ablation))
    refused("Ablations write no sumocfg", "--treatment", "lanes", "--output-sumocfg", str(maps / "x.sumocfg"))


def test_hard_link_to_a_protected_input_is_rejected(tmp_path, monkeypatch):
    """Same file under another name. The real inputs are not linked: a copy stands in for them."""
    frozen = tmp_path / "frozen.net.xml"
    frozen.write_text("frozen")
    monkeypatch.setattr(fixed, "protected_files", lambda repo=REPO: {"input": frozen})
    outputs = main_outputs(tmp_path)
    outputs["net"].parent.mkdir(parents=True)
    fixed.check_output_paths(outputs, tmp_path, "full")
    os.link(frozen, outputs["net"])
    with pytest.raises(InputError, match="protected input"):
        fixed.check_output_paths(outputs, tmp_path, "full")


def test_stage_and_work_directories_must_be_empty(tmp_path, cached_build, capsys):
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "file").write_text("mine")
    for flag in ("--stage-only", "--keep-work"):
        extra = [] if flag == "--stage-only" else ["--stage-only", str(tmp_path / "new")]
        assert fixed.main(["--output-root", str(tmp_path), flag, str(tmp_path / "used"), *extra]) == 2
        assert "empty directory" in capsys.readouterr().err
    assert (tmp_path / "used" / "file").read_text() == "mine"


# --------------------------------------------------------------------------
# Qualification criteria, with made-up measurements
# --------------------------------------------------------------------------
def spread(total, links):
    """``total`` crossings, as evenly as possible. Empty for a case without a merging approach."""
    return {link: total // len(links) + (i < total % len(links)) for i, link in enumerate(links)}


def passing_records(treatment="full"):
    records = []
    for case in qualify.build_cases(treatment):
        for net in case.nets:
            for seed in qualify.CONFIRMATION_SEEDS:
                record = {
                    "case": case.case_id, "net": net, "seed": seed, "collisions": 0, "teleports": {},
                    "unsafe_green_warnings": 0, "emergency_braking": 0, "emergency_stops": 0, "discharge": 100,
                    "discharge_main": 100, "discharge_side": 0, "recovery_discharge": 40, "insertions_total": 120,
                    "receiver_entries": 110, "receiver_loop_entries": 110,
                    "insertions_window": 100, "mean_insertion_delay_s": 1.0, "waiting_to_insert": 0, "arrivals": 100,
                    "lane_crossings": spread(100, qualify.merging_links(case, net)),
                    "max_head_wait_s": {lane: 20.0 for lane in qualify.merging_lanes(case, net)}, "problems": []}
                if case.kind == qualify.PROBE:
                    record["traversals"] = {str(l): record["lane_crossings"].get(str(l), 3) for l in case.must_cross}
                if case.green_signal:
                    record.update(main_green_s=400, green_normalized_discharge=0.25)
                if case.blocked_edge:
                    record["blocked"] = [243.0, 303.0]
                records.append(record)
    return records


def make_artifact(net_sha, records=None, seeds=qualify.CONFIRMATION_SEEDS, treatment="full"):
    return json.loads(fixed.json_bytes(qualify.make_artifact(
        passing_records(treatment) if records is None else records, treatment, seeds, net_sha,
        fixed.FROZEN_SHA256[fixed.INPUT_NET], qualify.PRODUCTION_DEFAULTS)))


@pytest.fixture(scope="session")
def artifact(builds):
    """Passes every criterion, but no simulation stands behind it. Only for temporary directories."""
    return make_artifact(fixed.sha256_bytes(builds["full"].net))


def select(records, case, net="fixed", seeds=None):
    found = [r for r in records if r["case"] == case and r["net"] == net and (seeds is None or r["seed"] in seeds)]
    assert found
    return found


def change(records, case, key, value, **where):
    for record in select(records, case, **where):  # Of a table only the given entries change.
        record[key] = {**record[key], **value} if isinstance(value, dict) else value


def set_discharge(records, case, discharge, **where):
    """All of it from the main road, as in ``passing_records``.

    The other receiver entries came before the window, so as many vehicles departed before it.
    """
    for record in select(records, case, **where):
        before = record["receiver_entries"] - discharge
        record.update(discharge=discharge, discharge_main=discharge,
                      lane_crossings=spread(discharge, list(record["lane_crossings"])),
                      insertions_window=min(record["insertions_window"], record["insertions_total"] - before))


def set_insertions(records, case, inserted, **where):
    """Every inserted vehicle also reaches the receiver."""
    for key in ("insertions_total", "receiver_entries", "receiver_loop_entries"):
        change(records, case, key, inserted, **where)


@pytest.mark.parametrize("criterion, case, key, value, seeds", [
    ("P1", "T/Q0", "collisions", 1, [2003]),
    ("P1", "N/Q7", "collisions", 1, [2003]),
    ("P2", "S/Q5", "teleports", {"jam@852992108#0_0": 1}, [2001]),
    ("P2", "ISO-7", "teleports", {"yield@496993765#0_1": 1}, [2001]),
    ("P2", "P10/1041018376", "teleports", {"jam@36806659_0": 1}, [2001]),
    ("P3", "N/Q7", "teleports", {"jam@963575586#3_0": 1}, [2001]),
    ("P4-iso", "ISO-10", "lane_crossings", {"396444295#0_{}->5670719#2_0".format(i): n for i, n in enumerate((10, 23, 23, 22, 22))}, [2004]),
    ("P5", "T/Q3", "max_head_wait_s", {"396444295#0_4": 61.0}, [2010]),
    ("P5", "N/Q3", "max_head_wait_s", {"963575587#0_0": 121.0}, [2010]),
    ("P6", "S/Q1", "discharge", 84, None),
    ("P6", "S/Q1", "discharge", 74, [2002]),
    ("P5", "N/Q5", "max_head_wait_s", {"963575587#0_2": 121.0}, [2001]),
    ("P5", "ISO-7", "max_head_wait_s", {"496993765#0_1": 61.0}, [2006]),
    ("P5", "T/Q6", "max_head_wait_s", {"396444295#0_4": 61.0}, [2005]),
    ("P5", "S/Q7", "max_head_wait_s", {"496993765#0_2": 61.0}, [2005]),
    ("P5", "N/Q6", "max_head_wait_s", {"963575587#0_1": 121.0}, [2005]),
    ("P5", "T/Q8-5670719#2", "max_head_wait_s", {"396444295#0_0": 121.0}, [2005]),
    ("P7", "T/Q1", "insertions_total", 101, None),
    ("P8", "N/Q5", "arrivals", 97, None),
    ("P8", "N/Q5", "insertions_total", 117, None),
    ("P9", "Nc/Q3", "unsafe_green_warnings", 1, [2001]),
    ("P9", "Nc/Q3", "emergency_braking", 1, [2001]),
    ("P10", "P10/1268207914#0", "traversals", {"1268207914#0_1->1027130508#0_3": 0}, [2001]),
    ("P11", "N/Q8-194923795#0", "recovery_discharge", 33, None),
    ("integrity", "T/Q8-5670719#2", "problems", ["loops and exits differ"], [2001]),
])
def test_each_criterion_can_fail(criterion, case, key, value, seeds):
    records = passing_records()
    assert qualify.evaluate(records, "full")["passed"] is True
    # Together with the counts that depend on it: an inconsistent record would fail as malformed instead.
    setter = {"discharge": set_discharge, "insertions_total": set_insertions}.get(key)
    if setter:
        setter(records, case, value, seeds=seeds)
    else:
        change(records, case, key, value, seeds=seeds)
    assert qualify.malformed_measurements(records, "full") == []
    verdict = qualify.evaluate(records, "full")
    assert verdict["passed"] is False
    assert [n for n, c in verdict["criteria"].items() if not c["passed"]] == [criterion]


def test_relative_teleport_rule():
    """No more than Original in total, and never yield or wrong lane on an edited lane."""
    records = passing_records()
    change(records, "N/Q7", "teleports", {"wrong_lane@963575587#0_1": 2}, net="original")
    change(records, "N/Q7", "teleports", {"jam@963575586#3_0": 2})
    assert qualify.evaluate(records, "full")["passed"] is True
    change(records, "N/Q7", "teleports", {"yield@963575587#0_1": 1})
    assert qualify.evaluate(records, "full")["criteria"]["P3"]["passed"] is False


@pytest.mark.parametrize("lane", [":42429663_0_0", ":42438674_0_4", ":42439826_0_1", "963575587#0_1"])
@pytest.mark.parametrize("reason", ["yield", "wrong_lane"])
def test_teleport_inside_a_merge_junction_is_an_edited_lane_failure(lane, reason):
    """Original has as many teleports, so only the rule for edited lanes can object."""
    records = passing_records()
    for net in ("original", "fixed"):
        change(records, "N/Q6", "teleports", {"{}@{}".format(reason, lane): 1}, net=net, seeds=[2001])
    verdict = qualify.evaluate(records, "full")
    rows = [r for c in verdict["criteria"].values() for r in c["checks"] if not r["passed"]]
    assert [(r["case"], r["rule"], r["value"]) for r in rows] == [("N/Q6", "yield or wrong lane on edited lanes", 1)]


def test_teleports_elsewhere_are_not_edited_lane_failures():
    for key in ("jam@:42429663_0_0", "yield@:42429659_0_0", "yield@127693199#0_0"):
        assert qualify._edited_lane_failures({"teleports": {key: 1}}) == 0


def test_head_wait_limits():
    """Every case, seed and merging approach has its own row; relative cases follow Original per seed."""
    records = passing_records()
    cases = qualify.build_cases("full")
    rows = qualify.evaluate(records, "full")["criteria"]["P5"]["checks"]
    assert {(r["case"], r["edge"], r["seed"]) for r in rows} == {
        (c.case_id, edge, seed) for c in cases for edge in c.merging_edges for seed in qualify.CONFIRMATION_SEEDS}
    assert {c.case_id for c in cases if c.group in ("Q6", "Q7", "Q8")} <= {r["case"] for r in rows}
    limits = {(r["case"], r["edge"]): r["limit"] for r in rows}
    assert limits["T/Q0", "396444295#0"] == limits["S/Q6", "496993765#0"] == 60
    assert limits["N/Q0", "963575587#0"] == limits["N/Q7", "963575587#0"] == 120
    assert limits["T/Q8-5670719#2", "396444295#0"] == limits["S/Q8-496993920#0", "496993765#0"] == 120

    # Original waits 80 s on a lane that Fixed no longer has, and for one seed only.
    change(records, "T/Q6", "max_head_wait_s", {"396444295#0_0": 80.0}, net="original", seeds=[2004])
    change(records, "T/Q6", "max_head_wait_s", {"396444295#0_3": 85.0}, seeds=[2004])
    assert qualify.evaluate(records, "full")["passed"] is True
    change(records, "T/Q6", "max_head_wait_s", {"396444295#0_3": 85.5}, seeds=[2004])
    assert qualify.evaluate(records, "full")["passed"] is False
    change(records, "T/Q6", "max_head_wait_s", {"396444295#0_3": 20.0}, seeds=[2004])
    change(records, "T/Q6", "max_head_wait_s", {"396444295#0_3": 85.0}, seeds=[2005])
    assert qualify.evaluate(records, "full")["passed"] is False
    # A must-pass case gets no allowance from Original.
    records = passing_records()
    change(records, "T/Q3", "max_head_wait_s", {"396444295#0_0": 80.0}, net="original")
    change(records, "T/Q3", "max_head_wait_s", {"396444295#0_0": 61.0})
    assert qualify.evaluate(records, "full")["passed"] is False


def test_insertion_gate_uses_the_whole_run():
    """The window and the delay are reported; 0-600 s decides."""
    records = passing_records()
    change(records, "S/Q0", "insertions_window", 70)
    change(records, "S/Q0", "mean_insertion_delay_s", 7.0)
    verdict = qualify.evaluate(records, "full")
    total, delay = [r for r in verdict["criteria"]["P7"]["checks"] if r["case"] == "S/Q0"]
    assert verdict["passed"] is True and (total["value"], total["insertions_60_600_s"]) == (1.0, 0.7)
    assert (delay["value"], delay["limit"], delay["delay_within_limit"]) == (7.0, 6.0, False)
    set_insertions(records, "S/Q0", 101)
    assert qualify.malformed_measurements(records, "full") == []
    rows = [r for r in qualify.evaluate(records, "full")["criteria"]["P7"]["checks"] if not r["passed"]]
    assert [r["case"] for r in rows] == ["S/Q0", "S/Q0"]


def test_small_deficits_are_within_limits():
    records = passing_records()
    set_discharge(records, "S/Q1", 85)
    change(records, "T/Q3", "max_head_wait_s", {"396444295#0_4": 60.0})
    change(records, "N/Q5", "arrivals", 98)
    assert qualify.evaluate(records, "full")["passed"] is True


def set_green(records, discharge, green, seeds=None):
    """Discharge and main green of S/Q0 on Fixed. Original has 100 vehicles in 400 s."""
    set_discharge(records, "S/Q0", discharge, seeds=seeds)
    for key, value in (("main_green_s", green),
                       ("green_normalized_discharge", qualify._per_green(discharge, green))):
        change(records, "S/Q0", key, value, seeds=seeds)


@pytest.mark.parametrize("discharge, green, seeds, failed", [
    (85, 340, None, None),  # The raw floor itself, with as much discharge per second of green.
    (95, 400, None, None),  # The normalized floor itself.
    (84, 320, None, "mean discharge"),  # More per second of green does not make up for the raw floor.
    (80, 320, None, "mean discharge"),
    (86, 400, None, "mean discharge per second of main green"),
    (94, 400, None, "mean discharge per second of main green"),
    (75, 300, [2002], None),
    (74, 290, [2002], "worst seed"),
])
def test_green_normalized_discharge(discharge, green, seeds, failed):
    """S/Q0 only: a further condition next to the floors that every case has."""
    records = passing_records()
    set_green(records, discharge, green, seeds)
    verdict = qualify.evaluate(records, "full")
    rows = [r for r in verdict["criteria"]["P6"]["checks"] if r["case"] == "S/Q0"]
    assert [r["limit"] for r in rows] == [0.85, 0.75, 0.95]
    assert [r["rule"] for r in verdict["criteria"]["P6"]["checks"] if not r["passed"]] == ([failed] if failed else [])
    assert verdict["passed"] is (failed is None)


def test_every_case_has_the_same_discharge_floor():
    cases = [c for c in qualify.build_cases("full") if c.kind != qualify.PROBE
             and c.group in ("Q0", "Q1", "Q2", "Q3", "Q4", "Q6")]
    for discharge in (84, 85):
        records = passing_records()
        for case in cases:
            set_discharge(records, case.case_id, discharge)
        set_green(records, discharge, 340)
        assert qualify.malformed_measurements(records, "full") == []
        rows = [r for r in qualify.evaluate(records, "full")["criteria"]["P6"]["checks"] if r.get("rule") == "mean discharge"]
        assert {r["case"]: (r["limit"], r["passed"]) for r in rows} == {c.case_id: (0.85, discharge == 85) for c in cases}


@pytest.mark.parametrize("green", [None, 0])
@pytest.mark.parametrize("nets", [("fixed",), ("original",), ("fixed", "original")])
def test_unmeasured_green_never_passes(green, nets):
    records = passing_records()
    for net in nets:
        change(records, "S/Q0", "main_green_s", green, net=net, seeds=[2001])
    criteria = qualify.evaluate(records, "full")["criteria"]
    assert criteria["P6"]["passed"] is False and criteria["integrity"]["passed"] is False


def test_stored_green_ratio_is_not_trusted():
    records = passing_records()
    set_discharge(records, "S/Q0", 84)
    change(records, "S/Q0", "green_normalized_discharge", 0.25)
    criteria = qualify.evaluate(records, "full")["criteria"]
    assert criteria["P6"]["passed"] is False and criteria["integrity"]["passed"] is False


MISSING = object()
MALFORMED = [
    # The three that the review got past version 2.
    ("S/Q8-496993920#0", "blocked", [0, 0]), ("P10/396444295#0", "traversals", -1), ("S/Q0", "max_head_wait_s", MISSING),
    ("S/Q8-496993920#0", "blocked", MISSING), ("S/Q8-496993920#0", "blocked", None),
    ("S/Q8-496993920#0", "blocked", [243.0, 297.0]),  # 54 s.
    ("S/Q8-496993920#0", "blocked", [0.0, 60.0]), ("S/Q8-496993920#0", "blocked", [310.0, 370.0]),
    ("P10/396444295#0", "traversals", MISSING), ("P10/396444295#0", "traversals", None), ("P10/396444295#0", "traversals", {}),
    ("S/Q0", "max_head_wait_s", None), ("S/Q0", "max_head_wait_s", {}), ("S/Q0", "max_head_wait_s", -1.0),
    ("S/Q0", "max_head_wait_s", float("nan")), ("T/Q7", "max_head_wait_s", MISSING),
    ("S/Q0", "main_green_s", MISSING), ("S/Q0", "main_green_s", None), ("S/Q0", "main_green_s", -1), ("S/Q0", "main_green_s", 541),
    ("ISO-7", "lane_crossings", MISSING), ("ISO-7", "lane_crossings", -1), ("S/Q0", "lane_crossings", {}),
    ("S/Q0", "insertions_window", 121),  # More than in total.
    *((case, field, value) for case in ("S/Q0", "N/Q7") for value in (MISSING, None, -1) for field in (
        "discharge", "insertions_total", "insertions_window", "mean_insertion_delay_s", "receiver_entries",
        "receiver_loop_entries")),
    ("T/Q0", "collisions", -1), ("T/Q0", "teleports", {"jam@396444295#0_0": -1}), ("N/Q8-194923795#0", "recovery_discharge", None),
]


@pytest.mark.parametrize("case, field, value", MALFORMED, ids=lambda v: "missing" if v is MISSING else repr(v))
def test_malformed_measurements_are_rejected(case, field, value, builds, artifact):
    """One bad value in one Fixed or Original record, in both places that decide about an artifact."""
    net, original_net = artifact["net_sha256"], fixed.FROZEN_SHA256[fixed.INPUT_NET]
    for net_name in ("fixed",) if case.startswith("P10") else ("fixed", "original"):
        position, record = next((i, r) for i, r in enumerate(artifact["cases"]) if r["case"] == case and r["net"] == net_name)
        bad = copy.deepcopy(record)
        if value is MISSING:
            del bad[field]
        elif isinstance(bad[field], dict) and isinstance(value, (int, float)):
            bad[field][sorted(bad[field])[0]] = value  # One entry of the table.
        else:
            bad[field] = value
        records = artifact["cases"][:position] + [bad] + artifact["cases"][position + 1:]
        verdict = qualify.evaluate(records, "full")
        assert verdict["passed"] is False and verdict["criteria"]["integrity"]["passed"] is False
        assert len([c for c in verdict["criteria"].values() if not c["passed"]]) == 2  # And the one that uses it.
        # First with the old verdict, then with one that fits the bad record but claims to have passed.
        reason = "malformed measurements: {}@{} seed 2001: {} is".format(case, net_name, field)
        assert reason in " ".join(qualify.validate_artifact({**artifact, "cases": records}, net, original_net, "full"))
        with pytest.raises(BuildError, match=re.escape(reason)):
            fixed.check_qualification({**artifact, "cases": records, **verdict, "passed": True}, builds["full"])


# Case, net, changed fields, and the exact (criterion, field) pairs that must object. Every value is valid
# on its own; only its relation to the others, or to the length of the run, is impossible.
_T_LINKS = ["396444295#0_{}->5670719#2_0".format(i) for i in range(5)]
_S_LINKS = ["496993765#0_{}->496993920#0_0".format(i) for i in range(3)]
INCONSISTENT = {
    # The three that the second review got past version 3.
    "no_receiver_entries": ("S/Q0", "fixed", {"receiver_entries": 0},
                            [("P6", "receiver_entries"), ("P6", "receiver_loop_entries"), ("P8", "arrivals")]),
    "no_loop_entries": ("S/Q0", "fixed", {"receiver_loop_entries": 0}, [("P6", "receiver_loop_entries")]),
    "huge_recovery": ("S/Q0", "fixed", {"recovery_discharge": 999999}, [("P11", "recovery_discharge")]),
    "recovery_one_too_many": ("N/Q8-194923795#0", "original", {"recovery_discharge": 101}, [("P11", "recovery_discharge")]),
    "streams_too_small": ("S/Q1", "fixed", {"discharge_main": 50}, [("P6", "discharge")]),
    "streams_too_large": ("S/Q5", "original", {"discharge_side": 1}, [("P6", "discharge")]),
    "side_without_side_street": ("S/Q0", "fixed", {"discharge_main": 90, "discharge_side": 10}, [("P6", "discharge_side")]),
    "discharge_over_entries": ("S/Q1", "fixed", {"discharge": 111, "discharge_main": 111, "lane_crossings": spread(111, _S_LINKS)},
                               [("P6", "receiver_entries")]),
    "entries_over_insertions": ("S/Q0", "fixed", {"receiver_entries": 121, "receiver_loop_entries": 120, "insertions_window": 99},
                                [("P6", "receiver_entries")]),
    "loops_over_insertions": ("N/Q7", "original", {"receiver_entries": 120, "receiver_loop_entries": 121, "teleports": {"jam@a_0": 1}},
                              [("P6", "receiver_loop_entries")]),
    "loops_over_entries": ("S/Q0", "fixed", {"receiver_loop_entries": 111}, [("P6", "receiver_loop_entries")]),
    "loops_over_entries_and_teleports": ("N/Q6", "original", {"receiver_loop_entries": 112, "teleports": {"jam@a_0": 1}},
                                         [("P6", "receiver_loop_entries")]),
    "two_on_one_receiver_line": ("S/Q0", "fixed", {"receiver_loop_entries": 108}, [("P6", "receiver_loop_entries")]),
    "three_on_two_receiver_lines": ("N/Q0", "original", {"receiver_loop_entries": 107}, [("P6", "receiver_loop_entries")]),
    "arrivals_over_insertions": ("N/Q5", "fixed", {"arrivals": 121}, [("P8", "arrivals")]),
    "wait_over_run": ("T/Q6", "original", {"max_head_wait_s": {"396444295#0_0": 601.0}}, [("P5", "max_head_wait_s")]),
    "delay_over_run": ("S/Q0", "original", {"mean_insertion_delay_s": 601.0}, [("P7", "mean_insertion_delay_s")]),
    "crossings_over_insertions": ("T/Q0", "fixed", {"lane_crossings": dict.fromkeys(_T_LINKS, 25)}, [("P6", "lane_crossings")]),
    "isolated_crossings": ("ISO-10", "fixed", {"lane_crossings": dict.fromkeys(_T_LINKS, 25)}, [("P4-iso", "lane_crossings")]),
    "traversals_over_insertions": ("P10/396444295#0", "fixed", {"traversals": {_T_LINKS[0]: 121}}, [("P10", "traversals")]),
    # The four that the third review got past the relations above.
    "traversals_under_crossings": ("P10/396444295#0", "fixed", {"traversals": {_T_LINKS[0]: 1}}, [("P10", "traversals")]),
    "traversals_of_one_edge": ("P10/396444295#0", "fixed", {"traversals": dict.fromkeys(_T_LINKS, 25)}, [("P10", "traversals")]),
    "arrivals_over_entries": ("P10/396444295#0", "fixed", {"arrivals": 111}, [("P8", "arrivals")]),
    "arrivals_over_entries_and_teleports": ("N/Q6", "original", {"arrivals": 112, "teleports": {"jam@a_0": 1}},
                                            [("P8", "arrivals")]),
    "entries_before_departures": ("P10/396444295#0", "fixed", {"insertions_window": 120}, [("P7", "insertions_window")]),
    "one_departure_too_late": ("S/Q0", "original", {"insertions_window": 111}, [("P7", "insertions_window")]),
    "crossings_over_discharge": ("S/Q0", "fixed", {"lane_crossings": {_S_LINKS[0]: 35}}, [("P6", "lane_crossings")]),
    "crossings_under_discharge": ("S/Q0", "fixed", {"lane_crossings": {_S_LINKS[0]: 33}}, [("P6", "lane_crossings")]),
    "isolated_crossings_under_discharge": ("ISO-10", "fixed", {"lane_crossings": {_T_LINKS[0]: 19}},
                                           [("P4-iso", "lane_crossings")]),
    "crossings_under_main_road": ("T/Q5", "fixed", {"discharge_main": 60, "discharge_side": 40,
                                                    "lane_crossings": spread(59, _T_LINKS)}, [("P6", "lane_crossings")]),
    "problems_none": ("S/Q0", "fixed", {"problems": None}, [("integrity", "problems")]),
    "problems_text": ("S/Q0", "original", {"problems": "bad"}, [("integrity", "problems")]),
    "problems_numbers": ("S/Q0", "fixed", {"problems": [1]}, [("integrity", "problems")]),
    "teleport_without_lane": ("S/Q0", "original", {"teleports": {"jam": 1}}, [("P2", "teleports")]),
    "teleport_without_reason": ("N/Q7", "original", {"teleports": {"@a_0": 1}}, [("P3", "teleports")]),
    "green_ratio": ("S/Q0", "original", {"green_normalized_discharge": 0.3}, [("P6", "green_normalized_discharge")]),
    "green_ratio_missing": ("S/Q0", "fixed", {"green_normalized_discharge": None}, [("P6", "green_normalized_discharge")]),
}


@pytest.mark.parametrize("case, net_name, values, expected", INCONSISTENT.values(), ids=INCONSISTENT)
def test_inconsistent_raw_measurements_are_rejected(case, net_name, values, expected, builds, artifact):
    """Exactly the named relations object, and neither place accepts the record under a forged verdict."""
    net, original_net = artifact["net_sha256"], fixed.FROZEN_SHA256[fixed.INPUT_NET]
    records = copy.deepcopy(artifact["cases"])
    for key, value in values.items():
        change(records, case, key, value, net=net_name, seeds=[2001])
    found = qualify.malformed_measurements(records, "full")
    prefix = "{}@{} seed 2001: ".format(case, net_name)
    assert all(text.startswith(prefix) for _, text, _ in found)
    assert sorted((criterion, text[len(prefix):].split(" is ")[0]) for criterion, text, _ in found) == expected
    verdict = qualify.evaluate(records, "full")
    assert verdict["passed"] is False
    assert {n for n, c in verdict["criteria"].items() if not c["passed"]} == {"integrity"} | {c for c, _ in expected}
    reason = "malformed measurements: " + prefix
    # With the old verdict, with one that fits the bad record, and with every criterion marked as passed.
    forged = {name: {**criterion, "passed": True} for name, criterion in verdict["criteria"].items()}
    for criteria in (artifact["criteria"], verdict["criteria"], forged):
        changed = {**artifact, "cases": records, "criteria": criteria, "passed": True}
        problems = qualify.validate_artifact(changed, net, original_net, "full")
        assert problems[0].startswith(reason) and any(p.startswith("criteria failed: ") for p in problems)
        with pytest.raises(BuildError, match=re.escape(reason)):
            fixed.check_qualification(changed, builds["full"])


@pytest.mark.parametrize("case, both, values", [
    ("S/Q0", {}, {"receiver_loop_entries": 109}),  # One vehicle stands on the line at 600 s.
    ("N/Q0", {}, {"receiver_loop_entries": 108}),  # One on each of the two receivers.
    # A teleporting vehicle passed the loop but does not count as an entry, or the other way round.
    ("N/Q6", {"teleports": {"jam@963575586#3_0": 1}}, {"receiver_loop_entries": 111}),
    ("N/Q6", {"teleports": {"jam@963575586#3_0": 1}}, {"receiver_loop_entries": 107}),
    ("N/Q6", {"teleports": {"jam@": 1}}, {}),  # SUMO's message named no lane.
    # Every limit itself.
    ("S/Q1", {}, {"discharge": 110, "discharge_main": 110, "recovery_discharge": 110,
                    "lane_crossings": spread(110, _S_LINKS)}),
    ("S/Q1", {}, {"receiver_entries": 120, "receiver_loop_entries": 120, "arrivals": 120}),
    ("S/Q5", {}, {"discharge_main": 60, "discharge_side": 40}),
    ("T/Q0", {}, {"lane_crossings": dict.fromkeys(_T_LINKS, 24), "discharge": 120, "discharge_main": 120,
                  "receiver_entries": 120, "receiver_loop_entries": 120, "insertions_window": 120}),
    ("S/Q0", {}, {"insertions_window": 110}),  # All 10 earlier departures entered the receiver before the window.
    ("P10/396444295#0", {}, {"traversals": dict.fromkeys(_T_LINKS, 24)}),
    # The teleporting vehicle arrived without an entry.
    ("N/Q6", {"teleports": {"jam@963575586#3_0": 1}}, {"arrivals": 111}),
    # Side traffic through the merge as well, and side traffic that joins behind it.
    ("T/Q5", {}, {"discharge_main": 60, "discharge_side": 40}),
    ("N/Q5", {}, {"discharge_main": 60, "discharge_side": 40, "lane_crossings": spread(
        60, qualify.merging_links(next(c for c in qualify.build_cases("full") if c.case_id == "N/Q5"), "fixed"))}),
    ("S/Q1", {"mean_insertion_delay_s": 600}, {}),
    ("T/Q6", {"max_head_wait_s": {"396444295#0_0": 600.0}}, {}),
])
def test_consistent_edge_cases_pass(case, both, values, builds, artifact):
    records = copy.deepcopy(artifact["cases"])
    nets = [net for net in ("original", "fixed") if any(r["case"] == case and r["net"] == net for r in records)]
    for net_name, changes in ((net, {**both, **values} if net == "fixed" else both) for net in nets):
        for key, value in changes.items():
            change(records, case, key, value, net=net_name, seeds=[2001])
    assert qualify.malformed_measurements(records, "full") == []
    changed = make_artifact(artifact["net_sha256"], records)
    assert changed["passed"] is True
    fixed.check_qualification(changed, builds["full"])


@pytest.fixture(scope="module")
def published_records():
    path = REPO / fixed.MAIN_OUTPUTS["report"]
    if not path.is_file():
        pytest.skip("no published build report")
    return json.loads(path.read_text(encoding="utf-8"))["qualification"]["artifact"]["cases"]


def test_real_measurements_are_consistent(published_records):
    """All 950 runs of the published report. Its verdict is not checked: it is bound to the script's hash."""
    assert len(published_records) == 950
    assert qualify.malformed_measurements(published_records, "full") == []


@pytest.mark.parametrize("mutation, case, criterion, field", [
    ("traversals", "P10/396444295#0", "P10", "traversals"),
    ("arrivals", "P10/396444295#0", "P8", "arrivals"),
    ("departures", "P10/396444295#0", "P7", "insertions_window"),
    ("crossing added", "S/Q0", "P6", "lane_crossings"),
    ("crossing removed", "S/Q0", "P6", "lane_crossings"),
])
def test_impossible_changes_of_real_measurements_are_rejected(mutation, case, criterion, field, published_records):
    """The mutations of the third review, on the measurements it used."""
    def failed(rows):
        return {name for name, c in qualify.evaluate(rows, "full")["criteria"].items() if not c["passed"]}
    records = copy.deepcopy(published_records)
    record, = select(records, case, seeds=[2001])
    crossings = record["lane_crossings"]
    link = max(crossings, key=crossings.get)
    assert crossings[link] > 1 and record["teleports"] == {}
    assert record["discharge"] < record["receiver_entries"] < record["insertions_total"]
    if mutation == "traversals":
        record["traversals"][link] = 1
    elif mutation == "arrivals":
        record["arrivals"] = record["insertions_total"]
    elif mutation == "departures":
        record["insertions_window"] = record["insertions_total"]
    else:
        crossings[link] += 1 if mutation == "crossing added" else -1
    (name, text, _), = qualify.malformed_measurements(records, "full")
    assert name == criterion and text.startswith("{}@fixed seed 2001: {} is ".format(case, field))
    assert failed(records) == failed(published_records) | {criterion, "integrity"}


def test_the_main_road_reaches_the_receivers_through_the_only_merge():
    """Why the crossings lie between the discharge of the main road and the whole discharge."""
    for case in qualify.build_cases("full"):
        assert len(case.merging_edges) <= 1
        for edge in case.merging_edges:
            assert {route[-2] for s in case.streams if not s.side for route in s.routes} == {edge}
            assert all(edge not in route[:-2] for s in case.streams for route in s.routes)


def test_every_corridor_receiver_has_one_lane(original, docs):
    """Why at most one vehicle per receiver can stand between the line and the loop."""
    receivers = {edge for corridor in qualify.CORRIDORS.values() for edge in corridor.receivers}
    assert receivers == {edge for c in qualify.build_cases("full") if c.kind != qualify.PROBE for edge in c.receivers}
    assert {len(doc.lanes(edge)) for doc in (original, *(docs[n] for n in REPAIRED)) for edge in receivers} == {1}


def test_unused_connection_is_rejected(builds, artifact):
    """No traversal is a valid measurement, but fails P10."""
    changed = copy.deepcopy(artifact)
    set_discharge(changed["cases"], "P10/396444295#0", 80, seeds=[2007])
    for field in ("traversals", "lane_crossings"):
        change(changed["cases"], "P10/396444295#0", field, {link: 20 * (i != 3) for i, link in enumerate(_T_LINKS)}, seeds=[2007])
    assert qualify.malformed_measurements(changed["cases"], "full") == []
    with pytest.raises(BuildError, match="criteria failed: P10$"):
        fixed.check_qualification(changed, builds["full"])


def test_artifact_binding(builds, artifact):
    net, original_net = artifact["net_sha256"], fixed.FROZEN_SHA256[fixed.INPUT_NET]

    def problems(changed, net_sha=net, treatment="full"):
        return " ".join(qualify.validate_artifact(changed, net_sha, original_net, treatment))
    assert problems(artifact) == ""
    assert "net_sha256" in problems(artifact, net_sha="0" * 64)
    assert "treatment" in problems(artifact, treatment="lanes")
    for key in ("orig_net_sha256", "sumo_version", "qualify_script_sha256", "protocol_sha256", "seeds",
                "expected_cases", "sumo_departure_defaults"):
        assert key in problems({**artifact, key: None})
    partial = {**artifact, "cases": artifact["cases"][1:]}
    assert "integrity" in problems(partial)
    assert "integrity" in problems({**artifact, "cases": artifact["cases"] + artifact["cases"][:1]})
    # A failing measurement next to an unchanged passed=true.
    tampered = copy.deepcopy(artifact)
    tampered["cases"][0]["collisions"] = 1
    assert "criteria failed: P1" in problems(tampered) and "recomputed" in problems(tampered)
    assert "not marked as passed" in problems({**artifact, "passed": False})
    assert "unreadable" in problems({**artifact, "cases": [{}]})
    assert qualify.validate_artifact([], net, original_net, "full")
    # Exploratory seeds can never be used for a publication.
    records = passing_records()
    for record in records:
        record["seed"] -= 1000
    explored = make_artifact(net, records, seeds=[s - 1000 for s in qualify.CONFIRMATION_SEEDS])
    assert explored["passed"] is True
    assert "protocol_sha256" in problems(explored) and "seeds" in problems(explored)


def test_case_roster():
    cases = {c.case_id: c for c in qualify.build_cases("full")}
    assert qualify.CONFIRMATION_SEEDS == tuple(range(2001, 2011))
    for corridor in ("T", "S", "N"):
        assert {"{}/{}".format(corridor, q) for q in ("Q0", "Q1", "Q2", "Q3", "Q4-low", "Q4-high", "Q5", "Q6", "Q7")} <= set(cases)
    assert {"Nc/Q2", "Nc/Q3", "N2/Q0", "ISO-10", "ISO-7", "N/Q8-194923812#0", "N/Q8-194923795#0"} <= set(cases)
    assert {c.kind for c in cases.values() if c.group in ("Q6", "Q7", "Q8")} == {qualify.RELATIVE}
    # Corridor N starts one block upstream; its side street, N2 and the probes do not.
    starts = {name: {s.name: {r[0] for r in s.routes} for s in cases[name].streams} for name in ("N/Q2", "N/Q5", "N2/Q0")}
    assert starts["N/Q2"] == {"main{}".format(i): {"963575586#0"} for i in range(3)}
    assert starts["N/Q5"] == {"main": {"963575586#0"}, "side0": {"458106345#0"}, "side1": {"127693199#0"}}
    assert starts["N2/Q0"] == {"main": {"458106345#0"}}
    edges = NetDoc(ORIGINAL_PATH.read_bytes())
    movements = {(l.from_edge, l.to_edge) for l in edges.links}
    assert {pair for c in cases.values() for s in c.streams for r in s.routes for pair in zip(r, r[1:])} <= movements
    assert [c.case_id for c in cases.values() if c.green_signal] == ["S/Q0"]
    # Every connection of every edited edge is crossed by a probe.
    crossed = {l for c in cases.values() for l in c.must_cross}
    assert crossed == {l for e in fixed.LANE_EDITS for l in e.links("new")}
    # Production trips leave out both departure attributes.
    production = [v.attrib for v in ET.fromstring(qualify.render_routes(cases["N/Q0"])).iter("vehicle")]
    assert len(production) == 600 and all(set(v) == {"id", "depart"} for v in production)
    adverse = ET.fromstring(qualify.render_routes(cases["N/Q1"])).find("vehicle")
    assert (adverse.get("departLane"), adverse.get("departSpeed")) == ("first", "0")
    turns = [v.find("route").get("edges").split()[-1] for v in ET.fromstring(qualify.render_routes(cases["Nc/Q3"])).iter("vehicle")
             if v.get("departLane") == "2"]
    assert set(turns) == {"194923795#0"}
    assert set(qualify.expected_cases("lanes")) < set(qualify.expected_cases("full"))
    assert qualify.departure_defaults() == qualify.PRODUCTION_DEFAULTS


def test_head_wait_measure(tmp_path):
    rows = [("a", 60), ("a", 60), ("a", 61), ("b", 50), (None, 0), ("c", 1), ("c", 5)]
    (tmp_path / "fcd.xml").write_text("<fcd-export>{}</fcd-export>".format("".join(
        '<timestep time="{}">{}<vehicle id="z" lane="other_0" pos="1"/></timestep>'.format(
            590 + t, '<vehicle id="q" lane="e_0" pos="0"/><vehicle id="{}" lane="e_0" pos="{}"/>'.format(name, pos) if name else "")
        for t, (name, pos) in enumerate(rows))))
    # c: from 595 to the end at 600. Nobody used e_1, which is not the same as a missing measurement.
    assert qualify._head_waits(tmp_path / "fcd.xml", ["e_0", "e_1"]) == {"e_0": 5.0, "e_1": 0.0}
    assert qualify._before_loop(tmp_path / "fcd.xml", {"e_0", "other_0"}) == {"q"}  # Only the last step counts.


def test_receiver_entry_is_the_end_of_the_internal_lanes():
    entries = qualify._entries
    assert entries(["a", ":x_0", "b", ":y_0", ":y_4", "c"], [4, 5, 7, 8, 12, 48]) == [("a", 4, 5), ("b", 7, 12)]
    assert entries(["a", ":x_0", "b"], [4, -1, -1]) == [("a", 4, -1)]  # Still inside the junction.
    with pytest.raises(ValueError, match="no internal edge"):
        entries(["a", "b"], [4, 5])
    with pytest.raises(ValueError, match="exit times"):
        entries(["a", ":x_0", "b"], [4, 5])


def test_discharge_is_measured_at_the_receiver(net_paths, tmp_path):
    """Against SUMO's own files, without the script's parser."""
    case = next(c for c in qualify.build_cases("full") if c.case_id == "S/Q0")
    record = qualify.run_case(case, "fixed", str(net_paths["full"]), 1001, tmp_path)
    entry, approach = [], []
    for route in ET.parse(tmp_path / "routes.xml").getroot().iter("route"):
        edges, times = route.get("edges").split(), [float(t) for t in route.get("exitTimes").split()]
        assert edges[-2].startswith(":42439826_") and (edges[-3], edges[-1]) == ("496993765#0", "496993920#0")
        entry.append(times[-2])
        approach.append(times[-3])
    assert record["discharge"] == sum(60 <= t < 600 for t in entry) == sum(record["lane_crossings"].values())
    assert sum(b - a for a, b in zip(approach, entry) if b >= 0) > 0  # The two clocks differ.
    loops = [e for e in ET.parse(tmp_path / "loops.xml").getroot().iter("instantOut")
             if e.get("id") == "receiver:496993920#0_0" and e.get("state") == "enter"]
    assert record["problems"] == [] and record["receiver_entries"] == sum(t >= 0 for t in entry)
    assert record["receiver_loop_entries"] == len({e.get("vehID") for e in loops}) == record["receiver_entries"]


@pytest.mark.parametrize("old, new, message", [
    ('id="receiver:496993920#0_0"', 'id="0"', "receiver: loops saw 0 vehicles"),
    ("delay", None, "receiver: loop and entry times differ"),
])
def test_receiver_reconciliation_can_fail(old, new, message, net_paths, tmp_path):
    case, path = next(c for c in qualify.build_cases("full") if c.case_id == "S/Q0"), str(net_paths["full"])
    qualify.run_case(case, "fixed", path, 1001, tmp_path)
    loops = tmp_path / "loops.xml"
    if new is not None:
        loops.write_text(loops.read_text().replace(old, new))
    else:
        root = ET.parse(loops)
        for event in root.getroot().iter("instantOut"):
            if event.get("id").startswith("receiver:"):
                event.set("time", str(float(event.get("time")) + 5))
        root.write(loops)
    record = qualify._measure(case, "fixed", path, 1001, tmp_path, qualify._detector_plan(path),
                              qualify._receiver_lanes(path, case.receivers), (tmp_path / "warnings.txt").read_text())
    assert any(p.startswith(message) for p in record["problems"]), record["problems"]


def test_vehicle_standing_on_the_line_is_reconciled():
    """Seed 1008 ends with a vehicle at 0.00 m inside the junction, which no loop has seen."""
    case = next(c for c in qualify.build_cases("full") if c.case_id == "S/Q6")
    assert qualify.run_case(case, "original", str(ORIGINAL_PATH), 1008)["problems"] == []


# --------------------------------------------------------------------------
# Qualification runner on SUMO
# --------------------------------------------------------------------------
def test_qualification_smoke(net_paths):
    """Probes and isolated merges for one development seed: every loop agrees with the routes."""
    only = [c.case_id for c in qualify.build_cases("full") if c.group in ("P10", "ISO")]
    records = qualify.run_all(ORIGINAL_PATH, net_paths["full"], "full", [1001], 3, only)
    assert len(records) == 7 + 2 * 2
    for record in records:
        assert record["problems"] == [], record["case"]
        if record["net"] == "fixed":
            assert record["collisions"] == 0 and record["teleports"] == {}
        if record["case"].startswith("P10"):
            assert all(n > 0 for n in record["traversals"].values()), record["traversals"]
        elif record["net"] == "fixed":
            crossed = list(record["lane_crossings"].values())
            assert min(crossed) >= 0.7 / len(crossed) * sum(crossed)
            assert sum(crossed) == record["discharge"]  # Both are timed at the receiver.
    assert qualify.malformed_measurements(records, "full") == []
    # A partial roster is never a pass.
    assert qualify.evaluate(records, "full", [1001])["criteria"]["integrity"]["passed"] is False


def test_main_green_measure(net_paths, tmp_path):
    states = ["GGGr"] * 3 + ["GGgr", "GGrr", "yyyr", "rrrG"]
    (tmp_path / "signal.xml").write_text("<tlsStates>{}</tlsStates>".format("".join(
        '<tlsState time="{}" state="{}"/>'.format(58 + t, s) for t, s in enumerate(states))))
    assert qualify._main_green(tmp_path / "signal.xml", (0, 1, 2)) == (2, 5)  # The window starts at 60 s.

    case = next(c for c in qualify.build_cases("full") if c.case_id == "S/Q0")
    for net, path in (("original", ORIGINAL_PATH), ("fixed", net_paths["full"])):
        # Original's column 3 is green too, but no connection uses it.
        assert qualify._main_green_columns(str(path), case) == (0, 1, 2)
        record = qualify.run_case(case, net, str(path), 1001)
        assert record["problems"] == [] and 0 < record["main_green_s"] < 540
        assert record["green_normalized_discharge"] == round(record["discharge"] / record["main_green_s"], 6)


def test_blocked_receiver_exposure(net_paths):
    for net, path in (("original", ORIGINAL_PATH), ("fixed", net_paths["full"])):
        case = next(c for c in qualify.build_cases("full") if c.case_id == "S/Q8-496993920#0")
        record = qualify.run_case(case, net, str(path), 1001)
        begin, end = record["blocked"]
        assert record["problems"] == [] and begin >= 240 and end - begin == 60 and end <= 360


def test_qualify_command_refuses_bad_input(net_paths, tmp_path, capsys):
    output = tmp_path / "result.json"
    for arguments, message in (
            (["--fixed-net", str(ORIGINAL_PATH)], "is not a 'full' net"),
            (["--fixed-net", str(net_paths["full"]), "--orig-net", str(net_paths["lanes"])], "not the frozen Original"),
            (["--fixed-net", str(net_paths["full"]), "--cases", "T/Q99"], "Unknown cases")):
        assert qualify.main([*arguments, "--output", str(output)]) == 2
        assert message in capsys.readouterr().err
    output.write_text("mine")
    assert qualify.main(["--fixed-net", str(net_paths["full"]), "--output", str(output)]) == 2
    assert output.read_text() == "mine"


# --------------------------------------------------------------------------
# Publication
# --------------------------------------------------------------------------
class Crash(BaseException):
    """Stands for a killed process: no handler of the builder runs."""


def small_set(root, text):
    outputs = main_outputs(root)
    return {k: "{} {}".format(text, k).encode() for k in outputs}, outputs


@pytest.fixture
def installed(tmp_path):
    """A root with an old published set."""
    transaction = fixed.Transaction(tmp_path)
    with transaction.lock():
        transaction.publish(*small_set(tmp_path, "old"))
    return tmp_path


def fail_at(monkeypatch, position, error):
    """Raise ``error`` instead of the replacement number ``position``."""
    real, calls = fixed.install_file, []

    def install(source, target):
        if len(calls) == position:
            raise error
        calls.append(target)
        real(source, target)
    monkeypatch.setattr(fixed, "install_file", install)


def test_unqualified_net_is_not_published(tmp_path, builds, artifact, cached_build, capsys):
    root = ["--output-root", str(tmp_path / "root")]
    (tmp_path / "root").mkdir()
    assert fixed.main(root) == 1
    assert "needs --qualification" in capsys.readouterr().err
    wrong = {"other_net": make_artifact("0" * 64), "failed": {**artifact, "passed": False},
             "partial": {**artifact, "cases": artifact["cases"][:-1]}, "no_green": copy.deepcopy(artifact)}
    for record in wrong["no_green"]["cases"]:
        record.pop("main_green_s", None)
    for name, bad in wrong.items():
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(bad))
        assert fixed.main([*root, "--qualification", str(path)]) == 1
        assert "Qualification rejected" in capsys.readouterr().err
    path.write_text("{")
    assert fixed.main([*root, "--qualification", str(path)]) == 2
    assert content(tmp_path / "root") == {}


def test_publish_and_check_only(tmp_path, builds, artifact, cached_build, capsys):
    evidence, root = tmp_path / "evidence.json", tmp_path / "root"
    evidence.write_text(json.dumps(artifact))
    root.mkdir()
    arguments = ["--output-root", str(root)]
    assert fixed.main([*arguments, "--check-only"]) == 1  # Nothing installed yet.
    assert tree(root) == {}
    assert fixed.main([*arguments, "--qualification", str(evidence)]) == 0
    assert set(content(root)) == set(fixed.MAIN_OUTPUTS.values())
    assert (root / fixed.MAIN_OUTPUTS["net"]).read_bytes() == builds["full"].net
    assert (root / fixed.MAIN_OUTPUTS["routes"]).read_bytes() == fixed.PLACEHOLDER_ROUTES
    assert [p.name for p in (root / fixed.STAGING_ROOT).iterdir()] == ["lock"]

    before = tree(root)
    assert fixed.main([*arguments, "--check-only"]) == 0
    assert tree(root) == before
    first = content(root)
    assert fixed.main([*arguments, "--qualification", str(evidence)]) == 0  # Publishing again changes nothing.
    assert content(root) == first
    for name in fixed.MAIN_OUTPUTS.values():
        path = root / name
        path.write_bytes(first[name] + b"\n")
        before = tree(root)
        capsys.readouterr()
        assert fixed.main([*arguments, "--check-only"]) == 1, name
        assert tree(root) == before
        path.write_bytes(first[name])
    # A route file that training has filled is not replaced silently.
    (root / fixed.MAIN_OUTPUTS["routes"]).write_text("<routes><vehicle/></routes>")
    before = content(root)
    assert fixed.main([*arguments, "--qualification", str(evidence)]) == 1
    assert "placeholder" in capsys.readouterr().err and content(root) == before


def test_ablations_publish_to_their_own_paths(tmp_path, builds, cached_build):
    for name in ("lanes", "signals", "metered"):
        assert fixed.main(["--output-root", str(tmp_path), "--treatment", name]) == 0
        assert fixed.main(["--output-root", str(tmp_path), "--treatment", name, "--check-only"]) == 0
    assert set(content(tmp_path)) == {
        "configurations/maps/ablations/simple_nyc_fixed.{}.{}".format(n, end)
        for n in ("lanes", "signals", "metered") for end in ("net.xml", "build_report.json")}


@pytest.mark.parametrize("error", (OSError("disk full"), KeyboardInterrupt()))
@pytest.mark.parametrize("position", range(4))
def test_publication_failure_rolls_back(position, error, installed, monkeypatch):
    before = content(installed)
    fail_at(monkeypatch, position, error)
    transaction = fixed.Transaction(installed)
    with transaction.lock(), pytest.raises(type(error)):
        transaction.publish(*small_set(installed, "new"))
    assert content(installed) == before and transaction.journals() == []


@pytest.mark.parametrize("position", range(4))
def test_first_publication_failure_leaves_nothing(position, tmp_path, monkeypatch):
    fail_at(monkeypatch, position, OSError("disk full"))
    transaction = fixed.Transaction(tmp_path)
    with transaction.lock(), pytest.raises(OSError):
        transaction.publish(*small_set(tmp_path, "new"))
    assert set(tree(tmp_path)) == {"configurations", fixed.STAGING_ROOT, fixed.STAGING_ROOT + "/lock"}


def test_failed_verification_installs_nothing(installed):
    before = content(installed)
    transaction = fixed.Transaction(installed)

    def refuse(staged):
        assert staged["net"].read_bytes() == b"new net"
        raise BuildError("does not load")
    with transaction.lock(), pytest.raises(BuildError, match="does not load"):
        transaction.publish(*small_set(installed, "new"), refuse)
    assert content(installed) == before and transaction.journals() == []


@pytest.mark.parametrize("position", range(4))
def test_crash_during_install_is_rolled_back(position, installed, monkeypatch):
    before = content(installed)
    transaction = fixed.Transaction(installed)
    with monkeypatch.context() as patch:
        fail_at(patch, position, Crash())
        with transaction.lock(), pytest.raises(Crash):
            transaction.publish(*small_set(installed, "new"))
    assert len(transaction.journals()) == 1
    # A second crash, in the middle of the rollback.
    with monkeypatch.context() as patch:
        patch.setattr(transaction, "_clean", lambda *a: (_ for _ in ()).throw(Crash()))
        with transaction.lock(), pytest.raises(Crash):
            transaction.recover()
    with transaction.lock():
        assert [a.split()[:2] for a in transaction.recover()] == [["rolled", "back"]]
        assert transaction.recover() == []
    assert content(installed) == before


@pytest.mark.parametrize("state, action", ((fixed.COMMITTED, "rolled forward"), (fixed.CLEANED, "finished")))
def test_crash_after_install_rolls_forward(state, action, installed, monkeypatch):
    transaction, real = fixed.Transaction(installed), fixed.Transaction._write_journal

    def write(folder, journal, new_state):
        if new_state == state:
            raise Crash()
        real(folder, journal, new_state)
    artifacts, outputs = small_set(installed, "new")
    with monkeypatch.context() as patch:
        patch.setattr(fixed.Transaction, "_write_journal", staticmethod(write))
        with transaction.lock(), pytest.raises(Crash):
            transaction.publish(artifacts, outputs)
    with transaction.lock():
        assert transaction.recover()[0].startswith(action)
    assert {k: outputs[k].read_bytes() for k in outputs} == artifacts and transaction.journals() == []


def test_crash_while_deleting_backups_keeps_the_new_set(installed, monkeypatch):
    """The journal goes first, so leftover backups can never undo a finished publication."""
    transaction = fixed.Transaction(installed)
    artifacts, outputs = small_set(installed, "new")
    with monkeypatch.context() as patch:
        patch.setattr(fixed.shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(Crash()))
        with transaction.lock(), pytest.raises(Crash):
            transaction.publish(artifacts, outputs)
    assert transaction.journals() == [] and len(list(transaction.staging.iterdir())) == 2
    with transaction.lock():
        transaction.recover()
    assert {k: outputs[k].read_bytes() for k in outputs} == artifacts
    assert [p.name for p in transaction.staging.iterdir()] == ["lock"]


def test_rollback_does_not_overwrite_foreign_changes(installed, monkeypatch):
    transaction = fixed.Transaction(installed)
    with monkeypatch.context() as patch:
        fail_at(patch, 2, Crash())
        with transaction.lock(), pytest.raises(Crash):
            transaction.publish(*small_set(installed, "new"))
    net = installed / fixed.MAIN_OUTPUTS["net"]
    net.write_text("edited by hand")
    with transaction.lock(), pytest.raises(BuildError, match="by hand"):
        transaction.recover()
    assert net.read_text() == "edited by hand" and len(transaction.journals()) == 1


def test_check_only_fails_on_dirty_journal(tmp_path, artifact, builds, cached_build, monkeypatch, capsys):
    root = tmp_path / "root"
    root.mkdir()
    with monkeypatch.context() as patch:
        fail_at(patch, 2, Crash())
        with pytest.raises(Crash):
            fixed.publish(builds["full"], main_outputs(root), root, artifact)
    before = tree(root)
    assert fixed.main(["--output-root", str(root), "--check-only"]) == 1
    assert "interrupted publication" in capsys.readouterr().err
    assert tree(root) == before  # Reported, not repaired.
    assert fixed.publish(builds["full"], main_outputs(root), root, artifact)[0].startswith("rolled back")
    assert fixed.main(["--output-root", str(root), "--check-only"]) == 0


def test_only_one_publication_at_a_time(tmp_path):
    with fixed.Transaction(tmp_path).lock():
        with pytest.raises(BuildError, match="holds the lock"):
            with fixed.Transaction(tmp_path).lock():
                pass


# --------------------------------------------------------------------------
# Staging and loading
# --------------------------------------------------------------------------
def test_fixed_sumocfg_loads(tmp_path):
    """The real command line, then plain SUMO on the staged config with warnings on."""
    stage = tmp_path / "stage"
    result = subprocess.run([sys.executable, str(REPO / "tools/build_fixed_nyc_map.py"), "--stage-only", str(stage)],
                            capture_output=True, text=True, cwd=tmp_path, env=fixed.sumo_env())
    assert result.returncode == 0, result.stderr
    names = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()}
    assert names == {n[len("configurations/"):] for n in fixed.MAIN_OUTPUTS.values()}
    config = stage / "fixed" / "myconfig_fixed.sumocfg"
    root = ET.parse(config).getroot()
    assert root.find("input/net-file").get("value") == "../maps/simple_nyc_fixed.net.xml"
    assert root.find("input/route-files").get("value") == "./rou/str_sumo_nyc_fixed.rou.xml"
    assert (root.find("time/begin").get("value"), root.find("time/end").get("value")) == ("0", "200000")
    assert not list(root.iter("netstate-dump"))
    assert ET.parse(stage / "fixed/rou/str_sumo_nyc_fixed.rou.xml").getroot().tag == "routes"
    run = subprocess.run([fixed.find_binary("sumo"), "-c", str(config), "--end", "100", "--no-step-log"],
                         capture_output=True, text=True, cwd=tmp_path, env=fixed.sumo_env())
    assert run.returncode == 0 and not re.search("warning|error", run.stdout + run.stderr, re.I), run.stderr


def test_staging_directory_is_ignored_by_git():
    ignored = ("configurations/.build_fixed/x/journal.json",)
    tracked = tuple(fixed.MAIN_OUTPUTS.values()) + tuple(fixed.default_outputs("lanes").values())
    result = subprocess.run(["git", "check-ignore", *ignored, *tracked], capture_output=True, text=True, cwd=REPO)
    assert result.stdout.split() == list(ignored)
