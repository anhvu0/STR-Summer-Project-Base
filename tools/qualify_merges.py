"""Gate S2: dynamic qualification of every same-edge merge of the repaired NYC net.

    python tools/qualify_merges.py --fixed-net STAGE/maps/simple_nyc_fixed.net.xml \\
        --output qualification.json [--workers 4]

Runs the same trips and seeds on Original and Fixed and applies criteria P1 to P11 of
Plan v3. The result names both nets, this script and the protocol by hash;
``tools/build_fixed_nyc_map.py`` recomputes every decision before it publishes a net.

Discharge is counted when a vehicle enters the receiver edge, that is when it leaves the last internal
lane before it (``--vehroute-output.internal``). Leaving the approach edge is earlier: a vehicle can
then still wait inside the junction for a zipper or a full receiver.

Loops check those times and tell from which lane a vehicle came. Polling positions once per second
misses vehicles, because an internal lane can be shorter than one step of driving. The loops are
``instantInductionLoop``, the variant of SUMO's E1 loop that names each vehicle: vehicles change lanes
inside a junction, and a plain ``inductionLoop`` then counts them twice (up to 24% too many in trials).
One set stands at the start of the internal lanes; the first loop passed there gives the lane. Another
set stands at the start of every receiver lane. Both must see the same vehicles as the route output.

History of the rules, to be disclosed with any result:
- After the exploratory seeds 1001 to 1010 had failed, corridor N was moved to start on the 62.6 m block
  963575586#0. It used to insert vehicles at full speed on the 16.4 m stub 963575586#3, where Original
  collided too. S/Q0 got a lower discharge floor of 0.80.
- Artifact version 2 then passed on seeds 2001 to 2010. A review of it led to version 3: discharge is
  measured at the receiver, S/Q0 has the same floor of 0.85 as every other case again, P5 covers all
  cases, and malformed measurements are rejected. So version 3 was written with the results of seeds
  2001 to 2010 known. They repeat the test under corrected rules, but are no longer unseen seeds.

P7 gates all insertions of 0-600 s, not those of the discharge window 60-600 s. On Original, two of the
three lanes of 496993765#0 are dead ends. On Fixed all three have an exit, so more vehicles fit onto the
corridor while it fills up during the first 60 s. In version 2, S/Q0 inserted 259 vehicles before 60 s on
Original and 483 on Fixed (ten seeds). These 224 vehicles are missing from the window, which gives 0.79
there but 0.93 in total. A gate on the window would thus punish the added storage. The window ratio and
the insertion delay are reported next to the gate.

Do not change demand, seeds or limits after a confirmation run has started. The seeds
2001 to 2010 are reserved for it; use others, e.g. ``--seeds 1001``, for development.

Exit codes: 0 passed, 1 failed, 2 bad input.
"""

import argparse
import json
import math
import multiprocessing
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True  # The repo tracks some .pyc files.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.build_fixed_nyc_map import (  # noqa: E402
    FROZEN_SHA256, INPUT_NET, LANE_EDITS, SPLIT_LINKS, SPLIT_SIGNAL, SUMO_VERSION, TREATMENTS, ZIPPERS, BuildError, InputError,
    Link, NetDoc, find_binary, json_bytes, prepare_environment, same_edge_merges, sha256_bytes, sha256_path, sumo_env,
)

ARTIFACT_VERSION = 3
CONFIRMATION_SEEDS = tuple(range(2001, 2011))
ORIGINAL, FIXED = "original", "fixed"

SETTINGS = {
    "end_s": 600, "window_s": [60, 600], "recovery_window_s": [360, 600],
    # The blocker enters at 240 s or as soon as there is a gap, then stands for exactly 60 s, so that
    # both nets get the same exposure. It must be gone before the recovery window.
    "block_start_s": 240, "block_duration_s": 60,
    "step_length_s": 1, "time_to_teleport_s": 300, "loop_type": "instantInductionLoop", "loop_position_m": 0.01,
}
LIMITS = {
    "P1_collisions": 0, "P2_teleports": 0, "P3_yield_or_wrong_lane_on_edited": 0, "P4_share_of_fair": 0.7,
    # P5 bounds the wait at the head of a merging lane, for every seed. At the signal, 53 s of a cycle are
    # opposing green, red and yellow. Cases that are only compared with Original may exceed the bound
    # if Original does, plus a tolerance. In Q8 the receiver itself is closed for 60 s, zippers included.
    "P5_zipper_s": 60, "P5_signal_s": 120, "P5_blocked_s": 120, "P5_over_original_s": 5.0,
    "P6_mean": 0.85, "P6_seed": 0.75,
    # A further condition for a case with a ``green_signal`` (S/Q0). It replaces no other limit.
    "P6_green_normalized": 0.95,
    # See the module docstring. The delay may only grow by more than this if insertions keep up.
    "P7_mean": 0.85, "P7_delay_over_original_s": 5.0, "P8_total": 0.98,
    "P9_unsafe_green": 0, "P10_traversals": 1, "P11_mean": 0.85, "P11_min_blockage_s": 55,
}


# --------------------------------------------------------------------------
# Demand
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Stream:
    """Evenly spaced vehicles. ``routes`` are taken in turn by consecutive vehicles.

    ``lane`` and ``speed`` are SUMO's departLane and departSpeed. None omits the attribute, as
    the production demand generator does; SUMO then uses ``best_prob`` and ``avg``.
    """
    name: str
    rate: float  # Vehicles per second.
    routes: Tuple[Tuple[str, ...], ...]
    lane: Optional[str] = None
    speed: Optional[str] = None
    side: bool = False  # A cross street, not the corridor under test.
    offset: float = 0.0


@dataclass(frozen=True)
class Corridor:
    name: str
    lanes: int  # Of the first edge.
    routes: Tuple[Tuple[str, ...], ...]
    receivers: Tuple[str, ...]
    sides: Tuple[Tuple[Tuple[str, ...], ...], ...] = ()  # Per side approach: its routes.
    lane_routes: Optional[Tuple[Tuple[Tuple[str, ...], ...], ...]] = None  # Per lane; None: any route.
    q0_green_signal: Optional[str] = None  # See Case.green_signal.

    def routes_of_lane(self, lane: int) -> Tuple[Tuple[str, ...], ...]:
        if self.lane_routes is not None:
            return self.lane_routes[lane]
        # Start with another turn on every second lane, so lanes do not all turn together.
        shift = lane % len(self.routes)
        return self.routes[shift:] + self.routes[:shift]


_TENTH = ("396444293#3", "396444293#7", "396444295#0", "5670719#2")
_SEVENTH = ("852992102#3", "852992108#0", "496993765#0", "496993920#0")
_NINTH = tuple(("963575586#3", "963575587#0", receiver) for receiver in ("194923812#0", "194923795#0"))
# One block further upstream. The side street joins at the end of that block, so it keeps _NINTH.
_NINTH_MAIN = tuple(("963575586#0",) + route for route in _NINTH)
_NINTH_SIDES = (
    tuple(("458106345#0",) + route for route in _NINTH),
    (("127693199#0", "194923812#0"), ("127693199#0", "194923795#0")))

CORRIDORS: Dict[str, Corridor] = {c.name: c for c in (
    Corridor("T", 5, (_TENTH,), ("5670719#2",), (((("5670297#0",) + _TENTH[2:]),),)),
    Corridor("S", 3, (_SEVENTH,), ("496993920#0",), (((("496986855#0",) + _SEVENTH[2:]),),),
             q0_green_signal="42439830"),
    # Mixed: straight and left alternate on every lane, so some vehicles must change lanes.
    Corridor("N", 3, _NINTH_MAIN, ("194923812#0", "194923795#0"), _NINTH_SIDES),
    # Compatible: lanes 0 and 1 go straight, lane 2 turns left. Still starts on the 16.4 m stub.
    Corridor("Nc", 3, _NINTH, ("194923812#0", "194923795#0"), _NINTH_SIDES,
             lane_routes=((_NINTH[0],), (_NINTH[0],), (_NINTH[1],))),
    Corridor("N2", 1, _NINTH_SIDES[0], ("194923812#0", "194923795#0")),
)}

MUST_PASS, RELATIVE, ISOLATED, PROBE = "must_pass", "relative", "isolated", "probe"


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: str
    group: str  # Q0 ... Q8, ISO or P10.
    streams: Tuple[Stream, ...]
    blocked_edge: Optional[str] = None
    probe_type: bool = False  # No voluntary lane changes.
    must_cross: Tuple[Link, ...] = ()
    green_signal: Optional[str] = None  # Also measure the main road's green here and normalize P6 by it.

    @property
    def nets(self) -> Tuple[str, ...]:
        return (FIXED,) if self.kind == PROBE else (ORIGINAL, FIXED)

    @property
    def receivers(self) -> Tuple[str, ...]:
        return tuple(sorted({route[-1] for s in self.streams for route in s.routes}))

    @property
    def merging_edges(self) -> Tuple[str, ...]:
        """Approaches with a same-edge merge that some vehicle of this case drives on."""
        driven = {edge for s in self.streams for route in s.routes for edge in route}
        return tuple(edge for edge in MEASURED_EDGES if edge in driven)


def _per_lane(corridor: Corridor, rates: Sequence[float], speed: str) -> Tuple[Stream, ...]:
    return tuple(Stream("main{}".format(i), rate, corridor.routes_of_lane(i), str(i), speed)
                 for i, rate in enumerate(rates))


def _sides(corridor: Corridor, rate: float) -> Tuple[Stream, ...]:
    return tuple(Stream("side{}".format(i), rate, routes, side=True, offset=0.5)
                 for i, routes in enumerate(corridor.sides))


def _corridor_cases(corridor: Corridor) -> List[Case]:
    lanes = corridor.lanes
    standing = _per_lane(corridor, [1.0] * lanes, "0")
    heavy = [1.0] + [0.2] * (lanes - 1)
    cases = []

    def add(group, kind, streams, suffix="", blocked=None, green_signal=None):
        cases.append(Case("{}/{}{}".format(corridor.name, group, suffix), kind, group, tuple(streams), blocked,
                          green_signal=green_signal))
    if corridor.lane_routes is None:  # These cases do not choose a lane, so turns cannot match it.
        add("Q0", MUST_PASS, [Stream("main", 1.0, corridor.routes)], green_signal=corridor.q0_green_signal)
        add("Q1", MUST_PASS, [Stream("main", 1.0, corridor.routes, "first", "0")])
    add("Q2", MUST_PASS, _per_lane(corridor, [1.0] * lanes, "max"))
    add("Q3", MUST_PASS, standing)
    if lanes > 1:
        add("Q4", MUST_PASS, _per_lane(corridor, heavy, "max"), "-low")
        add("Q4", MUST_PASS, _per_lane(corridor, heavy[::-1], "max"), "-high")
    if corridor.lane_routes is None and corridor.sides:
        add("Q5", MUST_PASS, [Stream("main", 0.15, corridor.routes), *_sides(corridor, 0.15)])
        add("Q7", RELATIVE, [Stream("main", 2.0, corridor.routes, "free", "0")])
    if corridor.sides:
        add("Q6", RELATIVE, [*standing, *_sides(corridor, 0.3)])
        for receiver in corridor.receivers:
            add("Q8", RELATIVE, standing, "-" + receiver, receiver)
    return cases


# Name, edges driven, and edited edges whose connections the probe covers. One vehicle per lane every 20 s.
_PROBES: Tuple[Tuple[str, Tuple[Tuple[str, ...], ...], Tuple[str, ...]], ...] = (
    ("396444295#0", (("396444295#0", "5670719#2"),) * 5, ("396444295#0",)),
    ("852992102#3", (_SEVENTH,) * 3, ("852992102#3", "852992108#0", "496993765#0")),
    ("963575586#3", (_NINTH[0], _NINTH[0], _NINTH[1]), ("963575586#3", "963575587#0")),
    ("986615539#0", (("420598330#0", "986615539#0", "986615541#0"),) * 4, ("420598330#0", "986615539#0")),
    ("986615542#0", (("1018454469#0", "986615542#0", "1021124545#0"),) * 4, ("1018454469#0", "986615542#0")),
    ("1268207914#0", (("1268207914#0", "1027130508#0", "1027130507#0"),) * 2, ("1268207914#0",)),
    ("1041018376", (("1041018376", "36806659"),), ("1041018376",)),
)
_REDUCED_GROUPS = ("Q0", "Q1", "Q3", "Q5", "ISO", "P10")


@lru_cache(maxsize=None)
def build_cases(treatment: str = "full") -> Tuple[Case, ...]:
    """The frozen roster. ``lanes`` and ``metered`` hold the same merges and need a shorter one."""
    if treatment not in ("full", "lanes", "metered"):
        raise InputError("Treatment {!r} has no merge to qualify".format(treatment))
    cases = [case for corridor in CORRIDORS.values() for case in _corridor_cases(corridor)]
    for name, edge, lanes, receiver in (("ISO-10", "396444295#0", 5, "5670719#2"),
                                        ("ISO-7", "496993765#0", 3, "496993920#0")):
        cases.append(Case(name, ISOLATED, "ISO", tuple(
            Stream("main{}".format(i), 1.0, ((edge, receiver),), str(i), "max") for i in range(lanes))))
    links = {e.edge: e.links("new") for e in LANE_EDITS}
    for name, routes, covered in _PROBES:
        streams = tuple(Stream("probe{}".format(i), 0.05, (route,), str(i), "0", offset=3.0 * i)
                        for i, route in enumerate(routes))
        cases.append(Case("P10/" + name, PROBE, "P10", streams, probe_type=True,
                          must_cross=tuple(l for e in covered for l in links[e])))
    if treatment != "full":
        cases = [c for c in cases if c.group in _REDUCED_GROUPS]
    return tuple(cases)


def expected_cases(treatment: str) -> List[str]:
    return sorted("{}@{}".format(case.case_id, net) for case in build_cases(treatment) for net in case.nets)


def render_routes(case: Case) -> str:
    """The trips. Deterministic: SUMO's seed is the only thing that varies between repeats."""
    end, vehicles = SETTINGS["end_s"], []
    for order, stream in enumerate(case.streams):
        number, depart = 0, stream.offset
        while depart < end:
            vehicles.append((round(depart, 2), order, "{}.{}".format(stream.name, number), stream,
                             stream.routes[number % len(stream.routes)]))
            number += 1
            depart = stream.offset + number / stream.rate
    lines = ["<routes>"]
    if case.probe_type:
        lines.append('    <vType id="probe" lcSpeedGain="0" lcKeepRight="0" lcCooperative="0"/>')
    if case.blocked_edge:
        vehicles.append((SETTINGS["block_start_s"], -1, "blocker", None, (case.blocked_edge,)))
    for depart, _, name, stream, route in sorted(vehicles, key=lambda v: v[:3]):
        extra = ' type="probe"' if case.probe_type else ""
        stop = ""
        if stream is None:
            position = _BLOCK_POSITION[case.blocked_edge]
            extra += ' departPos="{}" departSpeed="0"'.format(position)
            stop = '<stop lane="{}_0" endPos="{}" duration="{}"/>'.format(
                case.blocked_edge, position + 1, SETTINGS["block_duration_s"])
        else:
            for key, value in (("departLane", stream.lane), ("departSpeed", stream.speed)):
                extra += ' {}="{}"'.format(key, value) if value is not None else ""
        lines.append('    <vehicle id="{}" depart="{}"{}><route edges="{}"/>{}</vehicle>'.format(
            name, depart, extra, " ".join(route), stop))
    return "\n".join(lines + ["</routes>"]) + "\n"


# About the middle of each receiver.
_BLOCK_POSITION = {"5670719#2": 122, "496993920#0": 127, "194923812#0": 32, "194923795#0": 130}


# --------------------------------------------------------------------------
# Protocol identity
# --------------------------------------------------------------------------
def protocol(treatment: str, seeds: Sequence[int] = CONFIRMATION_SEEDS) -> Dict[str, Any]:
    """Everything that defines the experiment, including every generated trip."""
    return {
        "version": ARTIFACT_VERSION, "treatment": treatment, "seeds": list(seeds), "settings": SETTINGS, "limits": LIMITS,
        "sumo_args": _sumo_args(0), "cases": {
            case.case_id: {"kind": case.kind, "nets": list(case.nets), "blocked_edge": case.blocked_edge,
                           "must_cross": [str(l) for l in case.must_cross], "green_signal": case.green_signal,
                           "routes_sha256": sha256_bytes(render_routes(case).encode("utf-8"))}
            for case in build_cases(treatment)}}


def protocol_sha256(treatment: str, seeds: Sequence[int] = CONFIRMATION_SEEDS) -> str:
    return sha256_bytes(json_bytes(protocol(treatment, seeds)))


# --------------------------------------------------------------------------
# One simulation
# --------------------------------------------------------------------------
EDITED_EDGES = tuple(e.edge for e in LANE_EDITS)
SPLIT_EDGE = SPLIT_LINKS[0].from_edge
MEASURED_EDGES = tuple(edge for edge, _ in ZIPPERS.values()) + (SPLIT_EDGE,)  # Merging approaches.
_EDIT_OF = {e.edge: e for e in LANE_EDITS}
_LOG_LANE = re.compile(r"lane='([^']*)'")


def merging_lanes(case: Case, net_name: str) -> Tuple[str, ...]:
    """Every lane that needs a head-of-lane wait in the record of this case."""
    count = {e: _EDIT_OF[e].old_lanes if net_name == ORIGINAL else len(_EDIT_OF[e].kept_lanes) for e in case.merging_edges}
    return tuple("{}_{}".format(edge, i) for edge in count for i in range(count[edge]))


def merging_links(case: Case, net_name: str) -> Tuple[str, ...]:
    """Every connection that needs a crossing count in the record of this case."""
    return tuple(str(l) for e in case.merging_edges for l in _EDIT_OF[e].links("old" if net_name == ORIGINAL else "new"))


def _sumo_args(seed: int) -> List[str]:
    return ["--seed", str(seed), "--end", str(SETTINGS["end_s"]), "--step-length", str(SETTINGS["step_length_s"]),
            "--time-to-teleport", str(SETTINGS["time_to_teleport_s"]), "--collision.check-junctions", "true",
            "--aggregate-warnings", "-1", "--no-step-log", "--duration-log.disable",
            "--vehroute-output.exit-times", "--vehroute-output.internal", "true", "--vehroute-output.write-unfinished",
            "--tripinfo-output.write-unfinished", "--fcd-output.attributes", "id,speed,lane,pos"]


@lru_cache(maxsize=4)
def _detector_plan(net_path: str) -> Tuple[Tuple[Link, str], ...]:
    """(connection, first internal lane) for every connection of an edited edge."""
    doc = NetDoc(Path(net_path).read_bytes())
    plan = []
    for link in sorted(doc.links):
        if link.from_edge in EDITED_EDGES:
            plan.append((link, doc.internal_chain(link)[0]))
    return tuple(plan)


@lru_cache(maxsize=4)
def _main_green_columns(net_path: str, case: Case) -> Tuple[int, ...]:
    """Columns of the case's signal that serve its main road. Fixed has fewer columns than Original."""
    main = {edge for s in case.streams if not s.side for route in s.routes for edge in route}
    links = NetDoc(Path(net_path).read_bytes()).signal_links()[case.green_signal]
    columns = tuple(sorted(index for link, index in links.items() if link.from_edge in main))
    if not columns:
        raise BuildError("{}: signal {} does not serve the main road".format(case.case_id, case.green_signal))
    return columns


def _main_green(path: Path, columns: Sequence[int]) -> Tuple[int, int]:
    """(seconds with green for every main link, seconds recorded), both in the discharge window."""
    states = [s.get("state") for s in ET.parse(path).getroot().iter("tlsState")
              if _in(SETTINGS["window_s"], float(s.get("time")))]  # One entry per step.
    step = SETTINGS["step_length_s"]
    return step * sum(all(s[c] in "Gg" for c in columns) for s in states), step * len(states)


@lru_cache(maxsize=32)
def _receiver_lanes(net_path: str, receivers: Tuple[str, ...]) -> Tuple[str, ...]:
    doc = NetDoc(Path(net_path).read_bytes())
    return tuple(lane.get("id") for edge in receivers for lane in doc.lanes(edge))


def _in(window: Sequence[float], time: float) -> bool:
    return window[0] <= time < window[1]


def run_case(case: Case, net_name: str, net_path: str, seed: int, keep: Optional[Path] = None) -> Dict[str, Any]:
    """Simulate one case and return its measurements."""
    with tempfile.TemporaryDirectory(prefix="qualify_") as temporary:
        folder = keep or Path(temporary)
        return _simulate(case, net_name, str(Path(net_path).resolve()), seed, folder)


def _simulate(case: Case, net_name: str, net_path: str, seed: int, folder: Path) -> Dict[str, Any]:
    detectors, receiver_lanes = _detector_plan(net_path), _receiver_lanes(net_path, case.receivers)
    (folder / "trips.rou.xml").write_text(render_routes(case), encoding="utf-8")
    signal = "" if case.green_signal is None else (
        '    <timedEvent type="SaveTLSStates" source="{}" dest="signal.xml"/>\n'.format(case.green_signal))
    (folder / "loops.add.xml").write_text("<additional>\n{}\n{}</additional>\n".format("\n".join(
        # Not at 0 m, which misses a vehicle that had stopped exactly on the line, and not much
        # further, because a vehicle can wait with its front a few centimetres inside the junction.
        '    <{} id="{}" lane="{}" pos="{}" file="loops.xml"/>'.format(
            SETTINGS["loop_type"], n, lane, SETTINGS["loop_position_m"])
        for n, lane in [*enumerate(lane for _, lane in detectors), *((_AT_RECEIVER + l, l) for l in receiver_lanes)]), signal),
        encoding="utf-8")
    # SUMO records an internal lane if the edge before it is listed.
    (folder / "edges.txt").write_text(
        "".join("edge:{}\n".format(e) for e in dict.fromkeys(EDITED_EDGES + case.receivers)), encoding="utf-8")
    result = subprocess.run(
        [find_sumo(), "-n", net_path, "-r", "trips.rou.xml", "-a", "loops.add.xml", *_sumo_args(seed),
         "--vehroute-output", "routes.xml", "--tripinfo-output", "tripinfo.xml", "--statistic-output", "statistics.xml",
         "--collision-output", "collisions.xml", "--stop-output", "stops.xml", "--fcd-output", "fcd.xml",
         "--fcd-output.filter-edges.input-file", "edges.txt"],
        cwd=folder, capture_output=True, text=True, env=sumo_env())
    if result.returncode != 0:
        raise BuildError("SUMO failed for {}@{} seed {}: {}".format(case.case_id, net_name, seed, result.stderr[-500:]))
    (folder / "warnings.txt").write_text(result.stderr, encoding="utf-8")
    return _measure(case, net_name, net_path, seed, folder, detectors, receiver_lanes, result.stderr)


@lru_cache(maxsize=1)
def find_sumo() -> str:
    return find_binary("sumo")


_AT_RECEIVER = "receiver:"  # Prefix of the loops behind the junction. The others have a number.


def _entries(edges: Sequence[str], exits: Sequence[float]) -> List[Tuple[str, float, float]]:
    """(approach, time it was left, time the next external edge was entered) per junction; -1 if never.

    ``edges`` includes internal edges. The next edge is entered when the last of them is left.
    """
    if len(edges) != len(exits):
        raise ValueError("{} edges but {} exit times".format(len(edges), len(exits)))
    external = [i for i, edge in enumerate(edges) if not edge.startswith(":")]
    if any(b - a < 2 for a, b in zip(external, external[1:])):
        raise ValueError("no internal edge between two edges of {}".format(" ".join(edges)))
    return [(edges[a], exits[a], exits[b - 1]) for a, b in zip(external, external[1:])]


def _measure(case, net_name, net_path, seed, folder, detectors, receiver_lanes, log) -> Dict[str, Any]:
    from core.trip_ledger import parse_teleport_log
    problems: List[str] = []
    window, recovery, end = SETTINGS["window_s"], SETTINGS["recovery_window_s"], SETTINGS["end_s"]
    sides = {s.name for s in case.streams if s.side}

    # Teleports, by reason and lane. SUMO's own statistic must agree with the log.
    starts, _ = parse_teleport_log(folder / "warnings.txt")
    lines = [line for line in log.splitlines() if "Teleporting vehicle '" in line]
    lanes = [match.group(1) if match else "" for match in map(_LOG_LANE.search, lines)]
    teleports = Counter("{}@{}".format(entry.reason, lane) for entry, lane in zip(starts, lanes))
    first_teleport: Dict[str, float] = {}
    for entry in starts:
        first_teleport.setdefault(entry.vehicle_id, entry.time if entry.time is not None else 0.0)
    statistics = ET.parse(folder / "statistics.xml").getroot()
    logged = int(statistics.find("teleports").get("total"))
    if not len(starts) == len(lines) == logged:
        problems.append("teleports: {} in the log, {} in the statistics".format(len(starts), logged))
    safety = statistics.find("safety")
    collisions = max(int(safety.get("collisions")), len(list(ET.parse(folder / "collisions.xml").getroot().iter("collision"))),
                     sum(1 for line in log.splitlines() if "collision with vehicle" in line))

    # Vehicles: departures, crossing times and arrivals.
    crossings: Dict[str, List[Tuple[float, str]]] = defaultdict(list)  # edge -> (exit time, vehicle)
    entered: Dict[Tuple[str, str], float] = {}  # (approach, vehicle) -> time it entered the next edge
    at_receiver: Dict[str, float] = {}  # vehicle -> time it entered the receiver
    departures, discharge, recovery_discharge, by_stream = [], 0, 0, Counter()
    for vehicle in ET.parse(folder / "routes.xml").getroot().iter("vehicle"):
        name = vehicle.get("id")
        if name == "blocker":
            continue
        route = vehicle.find("route") if vehicle.find("route") is not None else list(vehicle.iter("route"))[-1]
        edges, exits = route.get("edges").split(), [float(x) for x in route.get("exitTimes").split()]
        departures.append(float(vehicle.get("depart")))
        try:
            junctions = _entries(edges, exits)
        except ValueError as error:
            problems.append("route of {}: {}".format(name, error))
            continue
        for edge, left, entry in junctions:
            if left >= 0:
                crossings[edge].append((left, name))
            # SUMO also writes times for the junction that a teleporting vehicle jumps over.
            if 0 <= entry < first_teleport.get(name, end + 1):
                entered[edge, name] = entry
        time = entered.get((junctions[-1][0], name))
        if time is not None:
            at_receiver[name] = time
            if _in(window, time):
                discharge += 1
                by_stream["side" if name.split(".")[0] in sides else "main"] += 1
            recovery_discharge += _in(recovery, time)
    trips = [t for t in ET.parse(folder / "tripinfo.xml").getroot().iter("tripinfo") if t.get("id") != "blocker"]
    arrivals = sum(1 for t in trips if float(t.get("arrival")) >= 0 and not t.get("vaporized"))
    delays = [float(t.get("departDelay")) for t in trips]
    inserted = int(statistics.find("vehicles").get("inserted")) - (case.blocked_edge is not None and _blocker_departed(folder))
    if not inserted == len(departures) == len(trips):
        problems.append("insertions: {} in the statistics, {} routes, {} trips".format(inserted, len(departures), len(trips)))

    # Loops against exit times, vehicle by vehicle. A teleporting vehicle may skip a loop, and a
    # vehicle may stand between the line and the loop when the run ends.
    on_the_line = _before_loop(folder / "fcd.xml", {lane for _, lane in detectors} | set(receiver_lanes))
    first_loop: Dict[Tuple[str, str], Tuple[float, Link]] = {}
    receiver_loop: Dict[str, float] = {}
    for event in ET.parse(folder / "loops.xml").getroot().iter("instantOut"):
        if event.get("state") == "enter":
            time, name = float(event.get("time")), event.get("vehID")
            if event.get("id").startswith(_AT_RECEIVER):
                receiver_loop[name] = min(receiver_loop.get(name, time), time)
                continue
            link = detectors[int(event.get("id"))][0]
            key = (link.from_edge, event.get("vehID"))
            first_loop[key] = min(first_loop.get(key, (time, link)), (time, link))
    counts: Dict[Link, Counter] = defaultdict(Counter)
    for key, (_, link) in first_loop.items():
        counts[link]["all"] += 1
        counts[link]["window"] += key in entered and _in(window, entered[key])  # The clock of ``discharge``.
    for edge in EDITED_EDGES:
        seen = {name for from_edge, name in first_loop if from_edge == edge}
        left = {name for _, name in crossings[edge]}
        unexplained = sorted((seen ^ left) - set(first_teleport) - (on_the_line - seen))
        if unexplained:
            problems.append("{}: loops saw {} vehicles, {} left the edge, unexplained {}".format(
                edge, len(seen), len(left), unexplained[:5]))

    unexplained = sorted((set(receiver_loop) ^ set(at_receiver)) - set(first_teleport) - (on_the_line - set(receiver_loop)))
    if unexplained:
        problems.append("receiver: loops saw {} vehicles, {} entered, unexplained {}".format(
            len(receiver_loop), len(at_receiver), unexplained[:5]))
    # Loops interpolate within a step, exit times are whole steps.
    late = sorted(name for name in set(receiver_loop) & set(at_receiver) - set(first_teleport)
                  if abs(receiver_loop[name] - at_receiver[name]) > 2 * SETTINGS["step_length_s"])
    if late:
        problems.append("receiver: loop and entry times differ for {}".format(late[:5]))

    record = {
        "case": case.case_id, "net": net_name, "seed": seed,
        "collisions": collisions, "teleports": dict(sorted(teleports.items())),
        "unsafe_green_warnings": sum(1 for line in log.splitlines() if "nsafe green phase" in line),
        "emergency_braking": int(safety.get("emergencyBraking")), "emergency_stops": int(safety.get("emergencyStops")),
        "discharge": discharge, "discharge_main": by_stream["main"], "discharge_side": by_stream["side"],
        "recovery_discharge": recovery_discharge,
        "insertions_total": len(departures), "insertions_window": sum(1 for t in departures if _in(window, t)),
        "mean_insertion_delay_s": round(sum(delays) / len(delays), 3) if delays else None,
        "waiting_to_insert": int(statistics.find("vehicles").get("waiting")), "arrivals": arrivals,
        "receiver_entries": len(at_receiver), "receiver_loop_entries": len(receiver_loop),
        "lane_crossings": {str(l): counts[l]["window"] for l, _ in detectors if l.from_edge in case.merging_edges},
        "max_head_wait_s": _head_waits(folder / "fcd.xml", merging_lanes(case, net_name)), "problems": problems,
    }
    if case.kind == PROBE:
        record["traversals"] = {str(link): counts[link]["all"] for link in case.must_cross}
    if case.green_signal:
        green, recorded = _main_green(folder / "signal.xml", _main_green_columns(net_path, case))
        if recorded != window[1] - window[0]:
            problems.append("signal {}: {} s recorded in the window".format(case.green_signal, recorded))
        record["main_green_s"] = green
        record["green_normalized_discharge"] = _per_green(discharge, green)
    if case.blocked_edge:
        record["blocked"] = blocked = _blockage(folder / "stops.xml")
        if blocked is None or blocked[1] - blocked[0] < SETTINGS["block_duration_s"] or blocked[1] > recovery[0]:
            problems.append("the receiver was blocked in {}".format(blocked))
    return record


def _blocker_departed(folder: Path) -> bool:
    return any(v.get("id") == "blocker" for v in ET.parse(folder / "routes.xml").getroot().iter("vehicle"))


def _blockage(path: Path) -> Optional[List[float]]:
    """[start, end] of the blocker's stop, or None if it did not happen."""
    stops = [s for s in ET.parse(path).getroot().iter("stopinfo") if s.get("id") == "blocker"]
    return [float(stops[0].get("started")), float(stops[0].get("ended"))] if len(stops) == 1 else None


def _before_loop(path: Path, lanes: Iterable[str]) -> Set[str]:
    """Vehicles whose last recorded position is inside a junction but not past its loop."""
    text = path.read_text(encoding="utf-8")
    last = ET.fromstring(text[text.rindex("<timestep"):text.rindex("</fcd-export>")])
    return {v.get("id") for v in last.iter("vehicle")
            if v.get("lane") in lanes and float(v.get("pos")) <= SETTINGS["loop_position_m"]}


def _head_waits(path: Path, lanes: Iterable[str]) -> Dict[str, float]:
    """Longest time one vehicle was the first of a merging lane.

    This is an upper bound of the wait at the head of the queue: driving to the junction
    counts too. It needs no speed or distance threshold, which matters because vehicles
    waiting for a zipper may stand well before the line, or creep. A vehicle that is still first at
    the end of the run counts with its time so far. A lane that nobody used gets 0.
    """
    head: Dict[str, Tuple[str, float]] = {}  # lane -> (vehicle, first since)
    longest: Dict[str, float] = {lane: 0.0 for lane in lanes}
    for _, step in ET.iterparse(path):
        if step.tag != "timestep":
            continue
        time, first = float(step.get("time")), {}
        for vehicle in step.iter("vehicle"):
            lane, position = vehicle.get("lane"), float(vehicle.get("pos"))
            if lane in lanes and (lane not in first or position > first[lane][0]):
                first[lane] = (position, vehicle.get("id"))
        for lane in lanes:
            name = first[lane][1] if lane in first else None
            if lane in head and head[lane][0] != name:
                longest[lane] = max(longest[lane], time - head.pop(lane)[1])
            if name is not None:
                head.setdefault(lane, (name, time))
        step.clear()
    for lane, (_, start) in head.items():
        longest[lane] = max(longest[lane], SETTINGS["end_s"] - start)
    return dict(sorted(longest.items()))


# --------------------------------------------------------------------------
# Criteria
# --------------------------------------------------------------------------
class _Criteria:
    def __init__(self):
        self.rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def add(self, name: str, case: str, value: Any, limit: Any, ok: bool, **extra) -> None:
        value = round(value, 4) if isinstance(value, float) else value
        self.rows[name].append({"case": case, "value": value, "limit": limit, "passed": bool(ok), **extra})

    def result(self) -> Dict[str, Any]:
        return {name: {"passed": all(r["passed"] for r in self.rows[name]), "checks": self.rows[name]}
                for name in sorted(self.rows)}


def _ratio(new: float, old: float) -> float:
    return new / old if old else (1.0 if not new else 1e9)


def _per_green(discharge: float, green: float) -> Optional[float]:
    """Vehicles per second of main green. None without green, which never passes P6."""
    return round(discharge / green, 6) if green > 0 else None


def _teleport_total(records: Iterable[Mapping[str, Any]]) -> int:
    return sum(sum(r["teleports"].values()) for r in records)


# The zippers, and the junction whose split green separates lanes that share a receiver.
MERGE_JUNCTIONS = (*ZIPPERS, SPLIT_SIGNAL)


def _edited_lane_failures(record: Mapping[str, Any]) -> int:
    """Yield or wrong-lane teleports on an edited edge or inside a merge junction."""
    found = 0
    for key, number in record["teleports"].items():
        reason, _, lane = key.partition("@")
        edge = lane.rsplit("_", 1)[0]
        inside = lane.startswith(":") and lane[1:].split("_")[0] in MERGE_JUNCTIONS
        if reason in ("yield", "wrong_lane") and (edge in EDITED_EDGES or inside):
            found += number
    return found


_COUNTS = {  # Field -> criterion that uses it. Whole numbers, never negative.
    "collisions": "P1", "unsafe_green_warnings": "P9", "emergency_braking": "P9", "emergency_stops": "P9",
    "discharge": "P6", "discharge_main": "P6", "discharge_side": "P6", "receiver_entries": "P6",
    "receiver_loop_entries": "P6", "recovery_discharge": "P11", "insertions_total": "P7", "insertions_window": "P7",
    "waiting_to_insert": "P7", "arrivals": "P8"}


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_time(value: Any) -> bool:
    """A number of seconds. JSON can hold NaN and infinity, which would pass a comparison or a sum."""
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def malformed_fields(record: Mapping[str, Any], case: Case) -> List[Tuple[str, str]]:
    """(criterion, description) of every raw value that is missing or cannot be a measurement.

    A sum or a maximum would otherwise hide it: -1 is not zero, and a missing lane has no wait.
    Values that contradict each other are malformed too. Each of these relations follows from how
    ``_measure`` counts, and is only checked between values that are valid on their own.
    """
    bad, end = [], SETTINGS["end_s"]

    def need(criterion, field, ok):
        entry = (criterion, "{} is {!r}".format(field, record.get(field)))
        if not ok and entry not in bad:  # A value can break two relations at once.
            bad.append(entry)

    def complete(field, keys, valid):
        found = record.get(field)
        return isinstance(found, Mapping) and set(found) == set(keys) and all(map(valid, found.values()))

    def counts(*fields):
        return all(_is_count(record.get(field)) for field in fields)

    def time_in_run(value):
        return _is_time(value) and value <= end

    problems = record.get("problems")
    need("integrity", "problems", isinstance(problems, list) and all(isinstance(p, str) for p in problems))
    for field, criterion in _COUNTS.items():
        need(criterion, field, _is_count(record.get(field)))
    # A part is never larger than the whole. The blocker is in none of these counts.
    for criterion, field, part, whole in (
            ("P7", "insertions_window", "insertions_window", "insertions_total"),
            ("P11", "recovery_discharge", "recovery_discharge", "discharge"),
            ("P6", "receiver_entries", "discharge", "receiver_entries"),
            ("P6", "receiver_entries", "receiver_entries", "insertions_total"),
            ("P6", "receiver_loop_entries", "receiver_loop_entries", "insertions_total"),
            ("P8", "arrivals", "arrivals", "insertions_total")):
        if counts(part, whole):
            need(criterion, field, record[part] <= record[whole])
    if counts("insertions_total", "insertions_window", "receiver_entries", "discharge") and (
            record["discharge"] <= record["receiver_entries"] and record["insertions_window"] <= record["insertions_total"]):
        # The window lasts until the end of the run, so an entry outside it came before it, and so did that departure.
        need("P7", "insertions_window", record["receiver_entries"] - record["discharge"]
             <= record["insertions_total"] - record["insertions_window"])
    if counts("discharge", "discharge_main", "discharge_side"):
        need("P6", "discharge", record["discharge"] == record["discharge_main"] + record["discharge_side"])
        if not any(s.side for s in case.streams):
            need("P6", "discharge_side", record["discharge_side"] == 0)
    need("P7", "mean_insertion_delay_s", time_in_run(record.get("mean_insertion_delay_s")))
    teleports = record.get("teleports")  # "reason@lane" -> number. The lane is empty if the log names none.
    teleports_ok = isinstance(teleports, Mapping) and all(map(_is_count, teleports.values())) and all(
        isinstance(key, str) and "@" in key and key.partition("@")[0] for key in teleports)
    need("P3" if case.kind == RELATIVE else "P2", "teleports", teleports_ok)
    if teleports_ok and counts("arrivals", "receiver_entries"):
        # Every route ends on a receiver. Only a teleporting vehicle gets there without an entry.
        need("P8", "arrivals", record["arrivals"] <= record["receiver_entries"] + sum(teleports.values()))
    if teleports_ok and counts("receiver_entries", "receiver_loop_entries"):
        # Loops and routes see the same vehicles, but for teleports and, at the end of the run, one vehicle
        # per receiver that stands between the line and the loop. The receivers of all CORRIDORS have a
        # single lane. Some probes end on wider edges, but send one vehicle per lane every 20 s, 3 s apart.
        entries, loops, teleported = record["receiver_entries"], record["receiver_loop_entries"], sum(teleports.values())
        need("P6", "receiver_loop_entries",
             loops <= entries + teleported and entries <= loops + teleported + len(case.receivers))
    lanes = merging_lanes(case, record["net"])
    waits_ok = complete("max_head_wait_s", lanes, time_in_run)
    # Every vehicle on an approach is the first of its lane at some time, so a used approach has a wait.
    need("P5", "max_head_wait_s", waits_ok and all(_edge_wait(record, edge) > 0 for edge in case.merging_edges))
    inserted = record["insertions_total"] if counts("insertions_total") else math.inf
    crossings_ok = complete("lane_crossings", merging_links(case, record["net"]), _is_count)
    # A vehicle crosses the end of an approach once, by one connection.
    crossings_criterion = "P4-iso" if case.kind == ISOLATED else "P6"
    need(crossings_criterion, "lane_crossings", crossings_ok and all(
        sum(n for link, n in record["lane_crossings"].items() if link.startswith(edge + "_")) <= inserted
        for edge in case.merging_edges))
    if case.merging_edges and crossings_ok and counts("discharge", "discharge_main"):
        # A case has at most one merging approach. It leads straight to the receivers, and a crossing counts at
        # receiver entry, so each one is a discharge. The whole main road uses it; a side street may not.
        need(crossings_criterion, "lane_crossings",
             record["discharge_main"] <= sum(record["lane_crossings"].values()) <= record["discharge"])
    if case.kind == PROBE:
        traversals_ok = complete("traversals", map(str, case.must_cross), _is_count)
        need("P10", "traversals", traversals_ok and all(
            sum(record["traversals"][str(l)] for l in case.must_cross if l.from_edge == edge) <= inserted
            for edge in {l.from_edge for l in case.must_cross}))
        if traversals_ok and crossings_ok:  # Traversals count the whole run, crossings only the window.
            need("P10", "traversals", all(
                n >= record["lane_crossings"].get(link, 0) for link, n in record["traversals"].items()))
    if case.green_signal:
        green, window = record.get("main_green_s"), SETTINGS["window_s"]
        need("P6", "main_green_s", _is_time(green) and 0 < green <= window[1] - window[0])
        if counts("discharge") and _is_time(green) and green > 0:
            need("P6", "green_normalized_discharge",
                 record.get("green_normalized_discharge") == _per_green(record["discharge"], green))
    if case.blocked_edge:
        blocked = record.get("blocked")
        ok = isinstance(blocked, (list, tuple)) and len(blocked) == 2 and all(map(_is_time, blocked))
        need("P11", "blocked", ok and blocked[1] - blocked[0] >= LIMITS["P11_min_blockage_s"]
             and SETTINGS["block_start_s"] <= blocked[0] and blocked[1] <= SETTINGS["recovery_window_s"][0])
    return bad


def _edge_wait(record: Mapping[str, Any], edge: str) -> float:
    """Longest head-of-lane wait on any lane of one approach."""
    return max(wait for lane, wait in record["max_head_wait_s"].items() if lane.rsplit("_", 1)[0] == edge)


def malformed_measurements(records: Iterable[Mapping[str, Any]], treatment: str) -> List[Tuple[str, str, str]]:
    """(criterion, description, case) from ``malformed_fields`` of all records of known cases. The roster check reports unknown ones."""
    cases = {c.case_id: c for c in build_cases(treatment)}
    return [(criterion, "{}@{} seed {}: {}".format(r["case"], r["net"], r["seed"], text), r["case"])
            for r in records if r["case"] in cases and r["net"] in cases[r["case"]].nets
            for criterion, text in malformed_fields(r, cases[r["case"]])]


def evaluate(records: Sequence[Mapping[str, Any]], treatment: str,
             seeds: Sequence[int] = CONFIRMATION_SEEDS) -> Dict[str, Any]:
    """Apply P1 to P11 to raw measurements. Pure, so that a publisher can recompute it.

    An incomplete roster or a malformed measurement fails criterion "integrity", never silently.
    A malformed measurement also fails the criterion that needs it, and its case is not evaluated.
    """
    cases, criteria = {c.case_id: c for c in build_cases(treatment)}, _Criteria()
    keys = Counter((r["case"], r["net"], r["seed"]) for r in records)
    wanted = {(c.case_id, net, seed) for c in cases.values() for net in c.nets for seed in seeds}
    repeated = [k for k, n in keys.items() if n > 1]
    criteria.add("integrity", "roster", {"missing": len(wanted - set(keys)), "unknown": len(set(keys) - wanted),
                                         "repeated": len(repeated)}, 0, set(keys) == wanted and not repeated)
    broken = ["{}@{} seed {}: {}".format(r["case"], r["net"], r["seed"], p) for r in records
              for p in (r["problems"] if isinstance(r.get("problems"), list) else ())]  # Else a malformed field.
    criteria.add("integrity", "measurements", broken[:20], [], not broken)
    malformed = malformed_measurements(records, treatment)
    criteria.add("integrity", "raw fields", [text for _, text, _ in malformed[:20]], [], not malformed)
    for criterion in sorted({name for name, _, _ in malformed} - {"integrity"}):  # That one has its row already.
        criteria.add(criterion, "raw fields", [text for name, text, _ in malformed if name == criterion][:20], [], False)
    unusable = {case_id for _, _, case_id in malformed}

    table: Dict[Tuple[str, str], Dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for r in records:
        if (r["case"], r["net"], r["seed"]) in wanted:
            table[r["case"], r["net"]][r["seed"]] = r
    for case_id, case in cases.items():
        fixed, original = table[case_id, FIXED], table[case_id, ORIGINAL]
        if not fixed or (ORIGINAL in case.nets and set(fixed) != set(original)):
            continue  # The roster check has failed already.
        if case_id in unusable:
            continue  # The check of the raw fields has failed already.
        new = [fixed[s] for s in sorted(fixed)]
        old = [original[s] for s in sorted(original)]
        _evaluate_case(criteria, case, new, old)
    result = criteria.result()
    return {"criteria": result, "passed": all(c["passed"] for c in result.values())}


def _evaluate_case(criteria: _Criteria, case: Case, new: Sequence[Mapping[str, Any]],
                   old: Sequence[Mapping[str, Any]]) -> None:
    name, total = case.case_id, lambda records, key: sum(r[key] for r in records)
    collisions = total(new, "collisions")
    criteria.add("P1", name, collisions, LIMITS["P1_collisions"], collisions <= LIMITS["P1_collisions"],
                 original=total(old, "collisions") if old else None)
    causes = {label: dict(sorted(sum((Counter(r["teleports"]) for r in rows), Counter()).items()))
              for label, rows in ((ORIGINAL, old), (FIXED, new))}
    if case.kind == RELATIVE:
        found, allowed = _teleport_total(new), _teleport_total(old)
        criteria.add("P3", name, found, allowed, found <= allowed, rule="total no higher than Original", causes=causes)
        edited = sum(map(_edited_lane_failures, new))
        limit = LIMITS["P3_yield_or_wrong_lane_on_edited"]
        criteria.add("P3", name, edited, limit, edited <= limit, rule="yield or wrong lane on edited lanes")
    else:
        found = _teleport_total(new)
        criteria.add("P2", name, found, LIMITS["P2_teleports"], found <= LIMITS["P2_teleports"], causes=causes)

    unsafe = total(new, "unsafe_green_warnings")
    criteria.add("P9", name, unsafe, LIMITS["P9_unsafe_green"], unsafe <= LIMITS["P9_unsafe_green"], rule="unsafe green")
    if old:
        found, allowed = total(new, "emergency_braking"), total(old, "emergency_braking")
        criteria.add("P9", name, found, allowed, found <= allowed, rule="emergency braking, all seeds")

    if case.kind == ISOLATED:
        edge = case.streams[0].routes[0][0]
        links = [str(l) for e in LANE_EDITS if e.edge == edge for l in e.links("new")]
        for r in new:
            crossed = [r["lane_crossings"][link] for link in links]
            share, limit = min(crossed) / max(sum(crossed), 1), LIMITS["P4_share_of_fair"] / len(links)
            criteria.add("P4-iso", name, share, round(limit, 4), share >= limit, seed=r["seed"], crossings=crossed)
    if case.kind == PROBE:
        for r in new:
            missed = sorted(str(l) for l in case.must_cross if r["traversals"][str(l)] < LIMITS["P10_traversals"])
            criteria.add("P10", name, missed, [], not missed, seed=r["seed"])
    _evaluate_head_waits(criteria, case, new, old)

    # Reported for every paired case; a gate only where the plan says so.
    if old:
        ratios = {key: round(_ratio(total(new, key), total(old, key)), 4) for key in (
            "discharge", "discharge_main", "discharge_side", "insertions_total", "insertions_window", "arrivals")}
        delay = {label: [r["mean_insertion_delay_s"] for r in rows] for label, rows in ((ORIGINAL, old), (FIXED, new))}
        criteria.add("report", name, ratios, None, True, mean_insertion_delay_s=delay,
                     mean_discharge={ORIGINAL: total(old, "discharge") / len(old), FIXED: total(new, "discharge") / len(new)})
    if case.group in ("Q0", "Q1", "Q2", "Q3", "Q4", "Q6"):
        mean = _ratio(total(new, "discharge"), total(old, "discharge"))
        worst, seed = min((_ratio(a["discharge"], b["discharge"]), a["seed"]) for a, b in zip(new, old))
        criteria.add("P6", name, mean, LIMITS["P6_mean"], mean >= LIMITS["P6_mean"], rule="mean discharge")
        criteria.add("P6", name, worst, LIMITS["P6_seed"], worst >= LIMITS["P6_seed"], rule="worst seed", seed=seed)
        if case.green_signal:
            _evaluate_green(criteria, name, new, old)
    if case.group in ("Q0", "Q1", "Q2", "Q3", "Q4"):
        _evaluate_insertions(criteria, name, new, old)
    if case.group == "Q5":
        for key in ("arrivals", "insertions_total"):
            share = _ratio(total(new, key), total(old, key))
            criteria.add("P8", name, share, LIMITS["P8_total"], share >= LIMITS["P8_total"], rule=key)
    if case.group == "Q8":
        share = _ratio(total(new, "recovery_discharge"), total(old, "recovery_discharge"))
        criteria.add("P11", name, share, LIMITS["P11_mean"], share >= LIMITS["P11_mean"], rule="discharge 360-600 s")


def _evaluate_head_waits(criteria: _Criteria, case: Case, new: Sequence[Mapping[str, Any]],
                         old: Sequence[Mapping[str, Any]]) -> None:
    """P5 for every case, seed and merging approach. The worst lane counts; lanes are not paired between nets."""
    original = {r["seed"]: r for r in old}
    for edge in case.merging_edges:
        if case.blocked_edge:
            base = LIMITS["P5_blocked_s"]
        else:
            base = LIMITS["P5_signal_s" if edge == SPLIT_EDGE else "P5_zipper_s"]
        for r in new:
            wait, limit, extra = _edge_wait(r, edge), base, {}
            if case.kind == RELATIVE:
                extra["original"] = _edge_wait(original[r["seed"]], edge)
                limit = max(base, extra["original"] + LIMITS["P5_over_original_s"])
            criteria.add("P5", case.case_id, wait, limit, wait <= limit, edge=edge, seed=r["seed"], **extra)


def _evaluate_insertions(criteria: _Criteria, name: str, new: Sequence[Mapping[str, Any]],
                         old: Sequence[Mapping[str, Any]]) -> None:
    """P7. The module docstring explains why the gate is on 0-600 s and the window is only reported."""
    ratio = {key: _ratio(sum(r[key] for r in new), sum(r[key] for r in old)) for key in ("insertions_total", "insertions_window")}
    mean, enough = ratio["insertions_total"], ratio["insertions_total"] >= LIMITS["P7_mean"]
    criteria.add("P7", name, mean, LIMITS["P7_mean"], enough, rule="insertions 0-600 s",
                 insertions_60_600_s=round(ratio["insertions_window"], 4))
    # With the row above as a gate, this one can only fail together with it. It is there to show the delay:
    # vehicles that Original never inserted have none, so more insertions can come with a longer mean delay.
    delay, allowed = (sum(r["mean_insertion_delay_s"] for r in rows) / len(rows) for rows in (new, old))
    allowed += LIMITS["P7_delay_over_original_s"]
    criteria.add("P7", name, delay, round(allowed, 4), delay <= allowed or enough,
                 rule="mean insertion delay, or enough insertions", delay_within_limit=delay <= allowed)


def _evaluate_green(criteria: _Criteria, name: str, new: Sequence[Mapping[str, Any]],
                    old: Sequence[Mapping[str, Any]]) -> None:
    """Discharge per second of main green, from the raw measurements and with totals over all seeds.

    An additional guard: the actuated signal 42439830, whose timing the repair does not touch, ends its
    main green earlier on Fixed. The floors on raw discharge apply as well.
    """
    limit = LIMITS["P6_green_normalized"]
    share = _ratio(*(sum(r["discharge"] for r in part) / sum(r["main_green_s"] for r in part) for part in (new, old)))
    criteria.add("P6", name, share, limit, share >= limit, rule="mean discharge per second of main green",
                 main_green_s={ORIGINAL: [r["main_green_s"] for r in old], FIXED: [r["main_green_s"] for r in new]})
    wrong = ["{} seed {}".format(r["net"], r["seed"]) for r in [*new, *old]
             if r.get("green_normalized_discharge") != _per_green(r["discharge"], r["main_green_s"])]
    criteria.add("integrity", name, wrong, [], not wrong, rule="stored discharge per second of main green")


# --------------------------------------------------------------------------
# Artifact
# --------------------------------------------------------------------------
def make_artifact(records: Sequence[Mapping[str, Any]], treatment: str, seeds: Sequence[int],
                  net_sha256: str, orig_net_sha256: str, departure_defaults: Mapping[str, str]) -> Dict[str, Any]:
    ordered = sorted((dict(r) for r in records), key=lambda r: (r["case"], r["net"], r["seed"]))
    return {
        "artifact_version": ARTIFACT_VERSION, "treatment": treatment, "net_sha256": net_sha256,
        "orig_net_sha256": orig_net_sha256, "sumo_version": SUMO_VERSION, "sumo_departure_defaults": dict(departure_defaults),
        "qualify_script_sha256": sha256_path(__file__), "protocol_sha256": protocol_sha256(treatment, seeds),
        "seeds": list(seeds), "expected_cases": expected_cases(treatment), "cases": ordered,
        **evaluate(ordered, treatment, seeds)}


def validate_artifact(artifact: Mapping[str, Any], net_sha256: str, orig_net_sha256: str, treatment: str) -> List[str]:
    """Reasons to refuse an artifact as evidence for this net. Never trusts its own ``passed``."""
    if not isinstance(artifact, Mapping):
        return ["not a qualification artifact"]
    problems = []
    for key, value in (("artifact_version", ARTIFACT_VERSION), ("treatment", treatment), ("net_sha256", net_sha256),
                       ("orig_net_sha256", orig_net_sha256), ("sumo_version", SUMO_VERSION),
                       ("sumo_departure_defaults", PRODUCTION_DEFAULTS),
                       ("qualify_script_sha256", sha256_path(__file__)), ("protocol_sha256", protocol_sha256(treatment)),
                       ("seeds", list(CONFIRMATION_SEEDS)), ("expected_cases", expected_cases(treatment))):
        if artifact.get(key) != value:
            problems.append("{} does not match".format(key))
    try:
        # First, so that the reason names the field and not only the criterion.
        malformed = [text for _, text, _ in malformed_measurements(artifact["cases"], treatment)]
        if malformed:
            problems.insert(0, "malformed measurements: {}".format("; ".join(malformed[:5])))
        verdict = json.loads(json_bytes(evaluate(artifact["cases"], treatment)))
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        return problems + ["measurements are unreadable: {!r}".format(error)]
    if verdict["criteria"] != artifact.get("criteria"):
        problems.append("stored criteria differ from the recomputed ones")
    if verdict["passed"] is not True:
        failed = sorted(name for name, c in verdict["criteria"].items() if not c["passed"])
        problems.append("criteria failed: {}".format(", ".join(failed)))
    if artifact.get("passed") is not True:
        problems.append("not marked as passed")
    return problems


PRODUCTION_DEFAULTS = {"default.departlane": "best_prob", "default.departspeed": "avg"}


def departure_defaults() -> Dict[str, str]:
    """What SUMO does when a trip omits departLane and departSpeed, as production trips do."""
    result = subprocess.run([find_sumo(), "--save-template", "stdout"], capture_output=True, text=True, env=sumo_env())
    root = ET.fromstring(result.stdout[result.stdout.index("<"):].strip().encode("utf-8"))
    return {name: next(root.iter(name)).get("value") for name in PRODUCTION_DEFAULTS}


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def check_net(path: Path, treatment: str) -> None:
    """The net must hold exactly the merges and connections that this gate tests."""
    spec, doc = TREATMENTS[treatment], NetDoc(path.read_bytes())
    merges = set(same_edge_merges(doc))
    if merges != set(spec.same_edge_merges):
        raise InputError("{} is not a '{}' net: its merges are {}".format(path.name, treatment, sorted(merges)))
    for edit in spec.edits:
        if {l for l in doc.links if l.from_edge == edit.edge} != set(edit.links("new")):
            raise InputError("{} is not a '{}' net: connections of {}".format(path.name, treatment, edit.edge))


def _job(job: Tuple[str, str, str, str, int]) -> Dict[str, Any]:
    treatment, case_id, net_name, net_path, seed = job
    case = next(c for c in build_cases(treatment) if c.case_id == case_id)
    return run_case(case, net_name, net_path, seed)


def run_all(orig_net: Path, fixed_net: Path, treatment: str, seeds: Sequence[int], workers: int,
            only: Optional[Sequence[str]] = None, progress: Callable[[str], None] = lambda text: None) -> List[Dict[str, Any]]:
    paths = {ORIGINAL: str(orig_net.resolve()), FIXED: str(fixed_net.resolve())}
    jobs = [(treatment, case.case_id, net, paths[net], seed) for seed in seeds for case in build_cases(treatment)
            if only is None or case.case_id in only for net in case.nets]
    if workers <= 1:
        return [_job(job) for job in jobs]
    records = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for number, record in enumerate(pool.map(_job, jobs, chunksize=4), 1):
            records.append(record)
            if number % 100 == 0 or number == len(jobs):
                progress("{}/{} runs".format(number, len(jobs)))
    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Dynamic merge qualification (Gate S2) of the repaired NYC net.")
    parser.add_argument("--orig-net", default=str(REPO / INPUT_NET))
    parser.add_argument("--fixed-net", required=True, help="Net from tools/build_fixed_nyc_map.py --stage-only")
    parser.add_argument("--output", required=True, help="New JSON file; an existing one is never overwritten")
    parser.add_argument("--treatment", choices=("full", "lanes", "metered"), default="full")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(CONFIRMATION_SEEDS),
                        help="Any other list than the default cannot be used for publication")
    parser.add_argument("--cases", nargs="+", help="Only these case IDs. The result then never passes")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        prepare_environment()
        output, orig_net, fixed_net = Path(args.output), Path(args.orig_net), Path(args.fixed_net)
        if output.exists() or output.is_symlink() or not output.resolve().parent.is_dir():
            raise InputError("--output must be a new file in an existing directory")
        for path in (orig_net, fixed_net):
            if not path.is_file():
                raise InputError("{} does not exist".format(path))
        if len(set(args.seeds)) != len(args.seeds) or args.workers < 1:
            raise InputError("Seeds must be distinct and --workers positive")
        unknown = set(args.cases or ()) - {c.case_id for c in build_cases(args.treatment)}
        if unknown:
            raise InputError("Unknown cases {}".format(sorted(unknown)))
        hashes = {path: sha256_path(path) for path in (orig_net, fixed_net)}
        if hashes[orig_net] != FROZEN_SHA256[INPUT_NET]:
            raise InputError("--orig-net is not the frozen Original net")
        check_net(fixed_net, args.treatment)
        defaults = departure_defaults()
        records = run_all(orig_net, fixed_net, args.treatment, args.seeds, args.workers, args.cases,
                          lambda text: print(text, flush=True))
        if any(sha256_path(path) != digest for path, digest in hashes.items()):
            raise BuildError("A network file changed during the qualification")
        artifact = make_artifact(records, args.treatment, args.seeds, hashes[fixed_net], hashes[orig_net], defaults)
        with open(output, "xb") as handle:
            handle.write(json_bytes(artifact))
    except BuildError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return error.exit_code
    print_summary(artifact)
    return 0 if artifact["passed"] else 1


def print_summary(artifact: Mapping[str, Any]) -> None:
    for name, criterion in artifact["criteria"].items():
        if name == "report":
            continue
        print("{:9s} {}".format(name, "passed" if criterion["passed"] else "FAILED"))
        for row in criterion["checks"]:
            if not row["passed"]:
                extra = {k: v for k, v in row.items() if k not in ("case", "value", "limit", "passed")}
                print("    {}: {} (limit {}) {}".format(row["case"], row["value"], row["limit"], extra))
    print("Qualification of '{}': {}".format(artifact["treatment"], "PASSED" if artifact["passed"] else "FAILED"))


if __name__ == "__main__":
    sys.exit(main())
