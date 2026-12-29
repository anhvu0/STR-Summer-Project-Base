"""Stage MM-0.5 of the multi-map study: prove every junction and bend type before a full map is built.

    export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 SUMO_HOME=$PWD/.venv/lib/python3.14/site-packages/sumo
    python -B tools/prototype_junctions.py --output-dir runs_multimap/mm05_prototypes_v4 --workers 8

Builds 18 small nets (14 junctions and 4 corridors with bends) and applies the proofs P1 to P12 of Phase 1
Plan v3, section 4. The intergreens are those of Checkpoint 1: 7 s for AxL and T1, 6 s for all other types.
The greens at the two ends of the bypass were changed after BY-corridor-full had failed P8, see ``DEVIATIONS``. No
other design value depends on a result.

T-junctions have left turns that fan out into two lanes. Where the road ends behind the junction, SUMO's vehicles
use one of them only. P6, P10 and P11 therefore use these junctions with the next junctions around them.

Every simulation is one worker process with libsumo and the SUMO options of the study. Limits, seeds and
demand are the constants below; the report repeats them.

Exit codes: 0 if P1 to P12 pass, 1 if one of them fails, 2 for bad arguments.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

sys.dont_write_bytecode = True  # Before the imports below: some .pyc files are tracked by git.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tools import multimap_geometry as mg  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools.build_fixed_nyc_map import SUMO_VERSION, sha256_path  # noqa: E402
from tools.multimap_protocol import MAX_WORKERS, MULTIMAP_ROOT, guard_seeds, is_integer  # noqa: E402

HARD_BRAKING_MPS2 = 4.6  # As in tools/multimap_runner.py.
PROOFS = tuple("P{}".format(n) for n in range(1, 13))
# Seeds of the block "prototypes", the same for every net but BY-corridor-full, which has its own for P8. P12 has the
# block "nyc_gate_ref". The seeds 101000 to 101099 were used for development, so none of them may be used here.
SEEDS: Dict[str, Tuple[int, ...]] = {
    "signal": (101100,), "clearance": (101101,), "saturated": (101171,),
    "saturated_corridor": tuple(range(101166, 101171)), "bend": (101103,),
    "discharge": tuple(range(101110, 101130)), "capacity": tuple(range(101130, 101135)),
    "blockage": tuple(range(101140, 101160)), "fan_out": tuple(range(101160, 101165))}
BYPASS_CORRIDOR = "BY-corridor-full"
NYC_SEEDS = (100000, 100001, 100002)
NYC_ARMS = ("A0t", "FR-len")
NYC_NET = "configurations/maps/simple_nyc_fixed.net.xml"
NYC_LOAD = dict(net=NYC_NET, pattern=2, controlled=450, background=150, spawn_interval=0.5)
NYC_AUDITED = {"collision.check-junctions": "true", "emergencydecel.warning-threshold": "0.01"}
NYC_PLAIN = {"collision.check-junctions": "false", "emergencydecel.warning-threshold": "1"}  # SUMO's defaults.
NYC_FLAGS = ("--collision.check-junctions", "--emergencydecel.warning-threshold")  # Left out in the "plain" runs.

ROOM_M = 7.5  # A vehicle and its gap.
STANDING_MPS = 0.1

LIMITS = {
    "P7_length_m": mg.LENGTH_TOLERANCE_M, "P7_tangent_deg": mg.TANGENT_TOLERANCE_DEG, "P7_diverter_gap_m": mg.DIVERTER_GAP_M,
    "P7_traversals": 200,  # Of every bend net, by vehicles that are free to choose their speed.
    "P8_vehicles_per_movement": 20,
    # When two vehicles in a conflict zone count as spillback, see ``classify_overlap``. The road behind the junction is
    # full below this storage, and a vehicle is held if it is this slow, this close behind its leader.
    "P8_full_below_m": ROOM_M, "P8_held_speed_mps": 1.5, "P8_held_gap_m": ROOM_M,
    # Checkpoint 1. A road of class L without a junction discharges about 0.40 veh/s with SUMO's default drivers.
    "P9_straight_veh_s": {"A": 0.45, "C": 0.45, "XB": 0.45, "XN": 0.45, "BY": 0.45, "L": 0.38}, "P9_turning_veh_s": 0.35,
    "P10_share": 0.10, "P10_vehicles_per_group": 100, "P11_recovery": 0.85}

# What has to be zero in all simulations of a proof. Everything else that ``Simulation.close`` counts is reported only.
_ALWAYS_ZERO = ("collisions", "unexplained_teleports", "conflict_zone_overlaps", "warnings")
_EXPLAINED = ("road_full_teleports", "chosen_lane_full_teleports")
# Every overlap of ``conflict_zone_overlaps`` is in exactly one of these classes.
CONFIRMED, FREE, UNCLASSIFIED = OVERLAP_CLASSES = ("confirmed_spillback", "free_downstream", "unclassified")
_OVERLAPS = tuple(c + "_overlaps" for c in OVERLAP_CLASSES)
SAFETY_CRITERIA: Dict[str, Tuple[str, ...]] = {
    "P3": _ALWAYS_ZERO + _EXPLAINED,
    "P6": _ALWAYS_ZERO + _EXPLAINED,
    "P7": _ALWAYS_ZERO + _EXPLAINED + ("hard_braking",),
    # An hour above capacity: teleports with a known cause and confirmed spillback are only reported.
    "P8": ("collisions", "unexplained_teleports", "free_downstream_overlaps", "unclassified_overlaps", "warnings", "hard_braking"),
    "P9": _ALWAYS_ZERO + _EXPLAINED,
    "P10": _ALWAYS_ZERO + _EXPLAINED,
    "P11": _ALWAYS_ZERO + _EXPLAINED}
SAFETY_COUNTS = (*_ALWAYS_ZERO, *_OVERLAPS, *_EXPLAINED, "hard_braking", "marginal_braking")
SIGNAL_OFFSET = 17  # Of the nets of P3. Neither 0 nor half a cycle, so a wrong sign is noticed.
SATURATED_S, BEND_S = 3600, 1800
FAN_OUT_S, FAN_OUT_HEADWAY_S = 3600, 20
TELEPORT_S = 300
WARM_UP_CYCLES, CAPACITY_CYCLES = 2, 20
BLOCK_S, BLOCK_POSITION_M, BLOCK_PERIOD_CYCLES = 60, 20.0, 6
DRAIN_M = 60.0  # In P6 and P11, vehicles leave this far before the next junction, so its queue has no influence.
MOVING_SHARE = 0.5  # A vehicle that falls below this share of the posted speed in a bend is not in free flow.


# --------------------------------------------------------------------------
# Overlaps in conflict zones
# --------------------------------------------------------------------------
def overlap_roles(event: Mapping[str, Any]) -> Tuple[Mapping[str, Any], Mapping[str, Any]]:
    """The passages of the clearing and of the entering vehicle: the one that came into the junction first clears."""
    first, second = sorted(event["passages"], key=lambda p: math.inf if p["entered"] is None else p["entered"])
    return first, second


def classify_overlap(event: Mapping[str, Any], collisions: int) -> Tuple[str, str]:
    """The class of an overlap and the reason, from the evidence of ``Simulation._find_overlaps`` alone.

    The clearance interval goes from the second in which the clearing vehicle enters the junction to the last second
    before the entering vehicle's link gets green.

    confirmed_spillback: no collision in the simulation, the receiving lane was full in every second from the entry to
    the overlap, and before the green a leader on the way into that lane held the clearing vehicle until the green.
    free_downstream: the receiving lane had room at the overlap and in the clearance interval, or it was full, but the
    vehicle was never slow in the interval.
    unclassified: everything else. This includes a lane that was full at some times only, and missing evidence.
    """
    full_below, slow, close = (LIMITS["P8_" + k] for k in ("full_below_m", "held_speed_mps", "held_gap_m"))
    clearing, entering = overlap_roles(event)
    history, onset = clearing["history"], entering["green_onset"]
    if None in (clearing["entered"], entering["entered"]) or [s["time"] for s in history] != list(
            range(clearing["entered"], event["time"] + 1)):
        return UNCLASSIFIED, "the way of a vehicle through the junction was not observed completely"
    interval = [s for s in history if onset is not None and s["time"] < onset]
    room = [s["storage_m"] >= full_below for s in interval]
    if history[-1]["storage_m"] >= full_below and (not interval or any(room)):
        return FREE, "the receiving lane had room at the overlap"
    if not interval:
        return UNCLASSIFIED, "the clearing vehicle entered after the start of the conflicting green"
    if any(s["storage_m"] >= full_below for s in history):
        return UNCLASSIFIED, "the receiving lane was not full in every second from the entry to the overlap"
    if entering["entered"] < onset or clearing["entered"] == entering["entered"] or clearing["signal"] != "r":
        return UNCLASSIFIED, "the signals do not show which vehicle clears and which one enters"
    if all(s["speed"] > slow for s in interval):
        return FREE, "the receiving lane was full, but no queue slowed the vehicle down before the conflicting green"
    held = [s["speed"] <= slow and s["leader_on_path"] and s["leader_gap_m"] <= close for s in interval]
    since = interval[held.index(True):] if True in held else []
    if not since or not all(held[-len(since):]):
        return UNCLASSIFIED, "the vehicle was slow, but not held by a leader until the conflicting green"
    if len(since) < 2 and since[0]["speed"] >= STANDING_MPS:
        return UNCLASSIFIED, "the vehicle was slow for one second only before the conflicting green"
    if collisions:
        return UNCLASSIFIED, "spillback, but the simulation has a collision"
    return CONFIRMED, "a queue on the receiving lane held the vehicle from {} s to the conflicting green at {} s".format(
        since[0]["time"], onset)


def describe_overlaps(events: Sequence[Mapping[str, Any]]) -> List[Tuple[str, str, str, str, str]]:
    """Rows for the summary: seconds, vehicles, links, class, and what was observed. One row per pair and class."""
    groups = defaultdict(list)
    for event in events:
        clearing, entering = overlap_roles(event)
        groups[clearing["vehicle"], entering["vehicle"], clearing["entered"], event["class"], event["reason"]].append(event)
    rows = []
    for (first, second, entered, found, reason), same in groups.items():
        clearing, entering = overlap_roles(same[-1])
        times = [e["time"] for e in same]
        by_time = {s["time"]: s for s in clearing["history"]}
        at = [by_time[t] for t in times if t in by_time]
        onset = entering["green_onset"]
        interval = [s for s in clearing["history"] if onset is not None and s["time"] < onset]
        note = "{}. {} entered at {} s".format(reason[0].upper() + reason[1:], first, entered)
        for label, samples in (("before the green at {} s".format(onset), interval), ("at the overlap", at)):
            if samples:
                note += "; {}: storage {:.1f} to {:.1f} m, speed {:.1f} to {:.1f} m/s".format(
                    label, *(f(s[k] for s in samples) for k in ("storage_m", "speed") for f in (min, max)))
        note += "; {} entered at {} s".format(second, entering["entered"])
        rows.append((", ".join(map(str, times)), "{}, {}".format(first, second), "{} / {}".format(
            clearing["link"], entering["link"]), found, note))
    return rows


# --------------------------------------------------------------------------
# Simulation (only inside a worker process)
# --------------------------------------------------------------------------
class Simulation:
    """A net in libsumo, observed after every step of 1 s.

    ``now`` is SUMO's time. A signal state set for the time t rules the step from t to t + 1. Vehicles are
    inserted at the end of a step, so one that is added at t stands at its departure position at t + 1.
    """

    def __init__(self, net_path: str, run_dir: Path, seed: int):
        import libsumo
        self.traci, self.run_dir = libsumo, run_dir
        self.net = mg.BuiltNet(Path(net_path).read_bytes())
        self.warnings_path = run_dir / "sumo_errors.txt"
        options = ["--seed", str(seed), "--step-length", "1", "--time-to-teleport", str(TELEPORT_S),
                   "--error-log", str(self.warnings_path), "--message-log", str(run_dir / "sumo_messages.txt")]
        self.command = ["sumo", "-n", str(net_path), *mp.unified_sumo_options(run_dir), *options]
        libsumo.start(self.command)
        version = libsumo.getVersion()[1]
        if SUMO_VERSION not in version.split():
            raise RuntimeError("The study needs SUMO {}, libsumo is {!r}".format(SUMO_VERSION, version))
        for name, value in mp.AUDITED_EFFECTIVE_OPTIONS.items():
            if libsumo.simulation.getOption(name) != value:
                raise RuntimeError("SUMO runs with {}={}".format(name, libsumo.simulation.getOption(name)))
        self.now = 0
        self.variables = (libsumo.constants.VAR_LANE_ID, libsumo.constants.VAR_LANEPOSITION, libsumo.constants.VAR_SPEED)
        self.state: Dict[str, Tuple[str, float, float]] = {}  # Lane, position of the front, speed.
        self.link_of_inner: Dict[str, Tuple[mg.BuiltLink, float]] = {}
        self.links_from: Dict[str, List[mg.BuiltLink]] = defaultdict(list)
        for link in self.net.links.values():
            at = 0.0
            for lane in link.inner:
                self.link_of_inner[lane.id] = (link, at)
                at += lane.length
            self.links_from["{}_{}".format(*link.id[:2])].append(link)
        self.link_into = {(link.id.from_edge, "{}_{}".format(*link.id[2:])): link for link in self.net.links.values()}
        self.routes: Dict[Tuple[str, ...], str] = {}
        self.waiting: Dict[str, str] = {}  # Vehicles that SUMO could not insert yet -> their source.
        self.count = 0
        # The link that a vehicle is on, until its rear has left it. SUMO's vehicles can change lanes inside a junction
        # and on the road behind it, so it may differ from the link in ``crossings``, which is the one behind the stop line
        # that was crossed.
        self.on_link: Dict[str, mg.BuiltLink] = {}
        self.last_link: Dict[str, mg.BuiltLink] = {}  # The same, but kept for as long as the vehicle exists.
        self.crossings: List[Tuple[str, mg.BuiltLink, float]] = []  # Vehicle, link, time at the stop line.
        # Vehicle, last link inside the junction, lane of the road behind it where it was first seen, time at the start of
        # that road. This is where a vehicle really went, also after a lane change inside the junction.
        self.receiving_entries: List[Tuple[str, mg.BuiltLink, str, float]] = []
        self.hard_braking: List[Dict[str, Any]] = []
        self.teleports: List[Dict[str, Any]] = []
        # Of the last 300 s: which links had green, and room for a vehicle behind them.
        self.wanted: Dict[str, str] = {}  # The next lane that SUMO has chosen for a vehicle standing at the line.
        self.usable: Dict[mg.LinkId, deque] = defaultdict(lambda: deque(maxlen=TELEPORT_S))
        self.zones = self._zones()
        self.overlaps: List[Dict[str, Any]] = []
        # Evidence for ``classify_overlap``: of each vehicle in ``on_link``, when and where it crossed the stop line, and one
        # sample per second since then. The first second in which a link was seen green, for its latest green.
        self.passages: Dict[str, Dict[str, Any]] = {}
        self.signals: Dict[str, str] = {}
        self.green_onset: Dict[mg.LinkId, int] = {}

    def _zones(self) -> Dict[Tuple[mg.LinkId, mg.LinkId], Tuple[float, float, float, float]]:
        """Where two conflicting paths are too close: first and last position on each of them."""
        zones = {}
        for junction in self.net.junctions:
            for pair in mg.classify_junction_conflicts(self.net, junction):
                if pair.conflict in (mg.MERGING, mg.CROSSING):
                    zones[pair.a.id, pair.b.id] = (*self._zone(pair.a, pair.b), *self._zone(pair.b, pair.a))
        return zones

    @staticmethod
    def _zone(a: mg.BuiltLink, b: mg.BuiltLink) -> Tuple[float, float]:
        at = np.linspace(0, a.length, max(int(a.length / 0.05), 1) + 1)
        near = at[mg.distance_to_polyline(mg.sample_polyline(a.path, at), b.path) < mg.VEHICLE_WIDTH + mg.SIDE_BUFFER]
        return float(near[0]), mg.conflict_exit(a, b)

    # -- vehicles --------------------------------------------------------------
    def add(self, edges: Sequence[str], lane: Any, position: Any = "base", speed: Any = "max", kind: str = "DEFAULT_VEHTYPE",
            source: str = "") -> str:
        edges = tuple(edges)
        if edges not in self.routes:
            self.routes[edges] = "r{}".format(len(self.routes))
            self.traci.route.add(self.routes[edges], edges)
        name, self.count = "v{}".format(self.count), self.count + 1
        self.traci.vehicle.add(name, self.routes[edges], typeID=kind, depart="now", departLane=str(lane),
                               departPos=str(position), departSpeed=str(speed))
        self.waiting[name] = source
        return name

    def remove(self, name: str) -> None:
        if name in self.state:
            self.traci.vehicle.unsubscribe(name)  # libsumo raises for a subscribed vehicle that is gone.
        self.traci.vehicle.remove(name)
        self.waiting.pop(name, None)
        self.state.pop(name, None)
        self.on_link.pop(name, None)
        self.last_link.pop(name, None)
        self.passages.pop(name, None)

    def front(self, name: str) -> Optional[Tuple[mg.BuiltLink, float]]:
        """The link of a vehicle and how far its front is behind the stop line, while its rear is not off the link."""
        link = self.on_link.get(name)
        if link is None:
            return None
        lane, position, _ = self.state[name]
        inner = self.link_of_inner.get(lane)
        return link, position + (inner[1] if inner else link.length)

    # -- time --------------------------------------------------------------------
    def step(self) -> None:
        traci, before = self.traci, self.state
        traci.simulationStep()
        self.now = int(traci.simulation.getTime())
        for name in traci.simulation.getDepartedIDList():
            traci.vehicle.subscribe(name, self.variables)
            self.waiting.pop(name, None)
        moved = {*traci.simulation.getStartingTeleportIDList(), *traci.simulation.getEndingTeleportIDList()}
        for name in traci.simulation.getStartingTeleportIDList():
            self.teleports.append(self._teleport(name, before.get(name)))
        a, b, c = self.variables
        self.state = {name: (found[a], found[b], found[c]) for name, found in traci.vehicle.getAllSubscriptionResults().items()
                      if found[a]}
        for name in list(self.on_link):
            if name not in self.state or name in moved:
                del self.on_link[name]
        self.last_link = {name: link for name, link in self.last_link.items() if name in self.state}
        for name, (lane, position, speed) in self.state.items():
            old = before.get(name)
            if old is None or name in moved:
                continue
            if old[2] - speed > HARD_BRAKING_MPS2:
                self.hard_braking.append({"time": self.now, "vehicle": name, "from": old[2], "to": speed, "lane": lane,
                                          "position": position})
            if old[0] in self.links_from and lane.rpartition("_")[0] != old[0].rpartition("_")[0]:
                link = self._entered(old[0], lane)
                rest = self.net.lanes[old[0]].length - old[1]
                self.crossings.append((name, link, self.now - 1 + min(rest / max(speed, 1e-9), 1.0)))
                self.on_link[name] = self.last_link[name] = link
                self.passages[name] = {"entered": self.now, "link": link, "history": []}
            inner = self.link_of_inner.get(lane)
            if inner is not None:
                self.on_link[name] = self.last_link[name] = inner[0]
            elif name in self.last_link and self.last_link[name].id.to_edge == lane.rpartition("_")[0] != old[0].rpartition("_")[0]:
                self.receiving_entries.append((name, self.last_link[name], lane, self.now - min(position / max(speed, 1e-9), 1.0)))
            if name in self.on_link and inner is None:
                self._follow_lane_change(name, lane)
            if name in self.on_link and self.front(name)[1] - mg.VEHICLE_LENGTH >= self.on_link[name].length:
                del self.on_link[name]
        self._observe_signals()
        self._observe_junctions()
        self._find_overlaps()
        self._find_room()

    def _follow_lane_change(self, name: str, lane: str) -> None:
        """A vehicle whose front is behind the junction and whose rear is still inside: it is on the link into ``lane``.

        If no link leads from its road into this lane, it stays on the one it drove on. ``crossings`` and
        ``receiving_entries`` do not change.
        """
        link = self.link_into.get((self.on_link[name].id.from_edge, lane))
        if link is not None:
            self.on_link[name] = self.last_link[name] = link

    def _observe_signals(self) -> None:
        before, self.signals = self.signals, {
            name: self.traci.trafficlight.getRedYellowGreenState(name) for name in self.net.programs}
        for link in self.net.links.values():
            if link.tl is not None and self.signals[link.tl][link.signal] == "G" and (
                    link.tl not in before or before[link.tl][link.signal] != "G"):
                self.green_onset[link.id] = self.now

    def _observe_junctions(self) -> None:
        """One sample for each vehicle in a junction: its motion, its leader and the storage behind the junction.

        The receiving lane is the one at the end of the link, or the one where the front already is. The storage is the
        distance from its start to the rear of the nearest other vehicle there, or the length of an empty lane. It is
        negative while that rear is still inside the junction.
        """
        self.passages = {name: p for name, p in self.passages.items() if name in self.on_link}
        rears = defaultdict(list)
        if self.on_link:
            for name, (lane, position, _) in self.state.items():
                rears[lane].append((position - mg.VEHICLE_LENGTH, name))
        for name, link in self.on_link.items():
            lane, position, speed = self.state[name]
            receiving = lane if lane.rpartition("_")[0] == link.id.to_edge else "{}_{}".format(*link.id[2:])
            leader, gap = self.traci.vehicle.getLeader(name) or ("", None)
            leader_lane, _, leader_speed = self.state.get(leader, ("", None, None))
            inner = self.link_of_inner.get(leader_lane)
            on_path = leader_lane == receiving or (
                inner is not None and "{}_{}".format(*inner[0].id[2:]) == receiving)
            passage = self.passages.setdefault(name, {"entered": None, "link": link, "history": []})
            passage["history"].append({
                "time": self.now, "link": str(link.id), "lane": lane, "position_m": round(position, 3),
                "front_m": round(self.front(name)[1], 3), "speed": round(speed, 3),
                "signal": self.signals[link.tl][link.signal] if link.tl else None,
                "leader": leader or None, "leader_gap_m": round(gap, 3) if leader else None, "leader_lane": leader_lane or None,
                "leader_speed": None if leader_speed is None else round(leader_speed, 3), "leader_on_path": on_path,
                "storage_m": round(min((rear for rear, other in rears[receiving] if other != name),
                                       default=self.net.lanes[receiving].length), 3)})

    def _find_room(self) -> None:
        rear = defaultdict(lambda: math.inf)
        for lane, position, _ in self.state.values():
            rear[lane] = min(rear[lane], position - mg.VEHICLE_LENGTH)
        if self.now % 30 == 0:
            for name, (lane, position, speed) in self.state.items():
                if speed < 0.1 and lane in self.links_from and self.net.lanes[lane].length - position < 10:
                    ahead = self.traci.vehicle.getBestLanes(name)[int(lane.rpartition("_")[2])][5]
                    if len(ahead) > 1:
                        self.wanted[name] = ahead[1]
        for link in self.net.links.values():
            green = link.tl is None or self.signals[link.tl][link.signal] == "G"
            self.usable[link.id].append(green and rear["{}_{}".format(*link.id[2:])] >= ROOM_M)

    def _teleport(self, name: str, old: Optional[Tuple[str, float, float]]) -> Dict[str, Any]:
        """Why a vehicle had to wait for 300 s, by the seconds of green with room behind each of its links.

        "road_full": there were none. "chosen_lane_full": none into the lane that the vehicle had chosen, but some into
        another lane of the same road. On a lane that fans out, SUMO's vehicles choose the next lane by the turn after
        it, and wait for that lane only.
        """
        lane = old[0] if old else ""
        links = [k.id for k in self.links_from.get(lane, ()) if k.id.to_edge in self.traci.vehicle.getRoute(name)]
        usable = {"{}_{}".format(*k[2:]): sum(self.usable[k]) for k in links}
        wanted = self.wanted.get(name)
        cause = "unexplained"
        if usable and not any(usable.values()):
            cause = "road_full"
        elif usable.get(wanted) == 0:
            cause = "chosen_lane_full"
        return {"time": self.now, "vehicle": name, "lane": lane, "usable_green_s": usable, "wanted_lane": wanted,
                "cause": cause}

    def _entered(self, old_lane: str, lane: str) -> mg.BuiltLink:
        if lane in self.link_of_inner:
            return self.link_of_inner[lane][0]
        edge, _, index = lane.rpartition("_")  # The whole junction in one step, as at bends.
        links = [k for k in self.links_from[old_lane] if k.id.to_edge == edge]
        return min(links, key=lambda k: abs(k.id.to_lane - int(index)))

    def _find_overlaps(self) -> None:
        inside = [(name, *self.front(name)) for name in sorted(self.on_link)]
        for i, (name, link, front) in enumerate(inside):
            for other, other_link, other_front in inside[i + 1:]:
                if (link.id, other_link.id) in self.zones:
                    a0, a1, b0, b1 = self.zones[link.id, other_link.id]
                elif (other_link.id, link.id) in self.zones:
                    b0, b1, a0, a1 = self.zones[other_link.id, link.id]
                else:
                    continue
                if front > a0 and front - mg.VEHICLE_LENGTH < a1 and other_front > b0 and other_front - mg.VEHICLE_LENGTH < b1:
                    self.overlaps.append({"time": self.now, "links": [str(link.id), str(other_link.id)],
                                          "fronts": [round(front, 2), round(other_front, 2)], "vehicles": [name, other],
                                          "passages": [self._passage(name), self._passage(other)]})

    def _passage(self, name: str) -> Dict[str, Any]:
        """The way of a vehicle through the junction until now."""
        passage = self.passages[name]
        return {"vehicle": name, "entered": passage["entered"], "stop_line_link": str(passage["link"].id),
                "green_onset": self.green_onset.get(passage["link"].id), "link": str(self.on_link[name].id),
                "signal": passage["history"][-1]["signal"], "history": list(passage["history"])}

    def run_until(self, end: int, each: Callable[[], None] = lambda: None) -> None:
        while self.now < end:
            each()
            self.step()

    def close(self) -> Dict[str, Any]:
        """What every proof wants to be zero."""
        self.traci.close()
        lines = [line for line in self.warnings_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        # SUMO warns above 4.5 m/s2 (threshold 0.01). The study counts braking above 4.6 m/s2, see ``hard_braking``.
        marginal = [line for line in lines if (found := re.search(r"performs emergency braking .* decel=([0-9.]+)", line))
                    and float(found.group(1)) <= HARD_BRAKING_MPS2]
        warnings = [line for line in lines if line not in marginal and "eleporting" not in line]
        causes = Counter(t["cause"] for t in self.teleports)
        collisions = mp.count_collisions(self.run_dir / mp.COLLISIONS)
        for event in self.overlaps:
            event["class"], event["reason"] = classify_overlap(event, collisions)
        classes = Counter(event["class"] for event in self.overlaps)
        return {"collisions": collisions,
                **{cause + "_teleports": causes[cause] for cause in ("road_full", "chosen_lane_full", "unexplained")},
                "teleport_examples": self.teleports[:10], "marginal_braking": len(marginal),
                "hard_braking": len(self.hard_braking), "hard_braking_examples": self.hard_braking[:10],
                # Pairs of vehicles, counted once per second, and the seconds in which there was at least one pair.
                "conflict_zone_overlaps": len(self.overlaps),
                "conflict_zone_overlap_seconds": len({o["time"] for o in self.overlaps}),
                **{c + "_overlaps": classes[c] for c in OVERLAP_CLASSES}, "overlaps": self.overlaps,  # All, with evidence.
                "warnings": len(warnings), "warning_examples": warnings[:10],
                "vehicles": self.count - len(self.waiting), "crossings": len(self.crossings)}


def through_routes(plan: mg.NetPlan) -> Dict[Tuple[str, int], List[List[str]]]:
    """First lane -> every route from it to an end of the net that never needs a lane change at the first junction."""
    following: Dict[str, set] = defaultdict(set)
    for link in plan.turns():
        following[link.from_edge].add(link.to_edge)
    routes = defaultdict(list)
    for link in sorted(plan.turns()):
        if plan.sites[plan.edges[link.from_edge].from_site].kind != mg.TERMINAL:
            continue
        open_routes = [[link.from_edge, link.to_edge]]
        while open_routes:
            route = open_routes.pop(0)
            if route[-1] not in following:
                if route not in routes[link.from_edge, link.from_lane]:
                    routes[link.from_edge, link.from_lane].append(route)
            else:
                open_routes += [route + [e] for e in sorted(following[route[-1]])]
    return dict(routes)


class Saturation:
    """Always one more vehicle waiting for each given lane, with its routes in turn."""

    def __init__(self, sim: Simulation, routes: Mapping[Tuple[str, int], Sequence[Sequence[str]]]):
        self.sim, self.routes, self.used = sim, routes, Counter()

    def __call__(self) -> None:
        waiting = set(self.sim.waiting.values())
        for (edge, lane), routes in self.routes.items():
            source = "{}_{}".format(edge, lane)
            if source not in waiting:
                self.sim.add(routes[self.used[source] % len(routes)], lane, source=source)
                self.used[source] += 1


def site_routes(plan: mg.NetPlan, site: str) -> Dict[Tuple[str, int], List[Tuple[str, ...]]]:
    """Approach lane -> one route per link from it. Behind a fan-out, each route needs the lane of its link."""
    routes = defaultdict(list)
    for link in plan.link_ids(site):
        routes[link[:2]].append(mg.forcing_routes(plan, link)[0])
    return dict(routes)


class Drain:
    """Takes vehicles out on the roads behind ``site`` before they come to the next junction."""

    def __init__(self, sim: Simulation, plan: mg.NetPlan, site: str):
        self.sim = sim
        self.roads = {k.to_edge for k in plan.link_ids(site) if plan.sites[plan.edges[k.to_edge].to_site].kind != mg.TERMINAL}

    def __call__(self) -> None:
        for name, (lane, position, _) in list(self.sim.state.items()):
            if lane.rpartition("_")[0] in self.roads and position >= self.sim.net.lanes[lane].length - DRAIN_M:
                self.sim.remove(name)


# -- P3 ------------------------------------------------------------------------
def signal_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    """Live states of two cycles, against a program that starts its first phase at ``t = offset``."""
    problems, onsets = [], {}
    for name, program in plan.programs.items():
        for index, link in enumerate(plan.link_ids(name)):
            found = [(a, b) for a, b, _ in sim.traci.trafficlight.getControlledLinks(name)[index]]
            wanted = [("{}_{}".format(*link[:2]), "{}_{}".format(*link[2:]))]
            if found != wanted:
                problems.append("signal {} of {} controls {}, expected {}".format(index, name, found, wanted))
    wrong, last = Counter(), {}
    while sim.now < 2 * mg.CYCLE:
        at = sim.now
        sim.step()
        for name, program in plan.programs.items():
            state = sim.traci.trafficlight.getRedYellowGreenState(name)
            wrong[name] += state != state_at(program, at)
            first = program.phases[0][1]
            if state == first and last.get(name, first) != first:
                onsets.setdefault(name, []).append(at)
            last[name] = state
    problems += ["{}: {} s with another state than planned".format(n, k) for n, k in wrong.items() if k]
    for name, program in plan.programs.items():
        if [t % mg.CYCLE for t in onsets.get(name, [])] != [program.offset] * 2:
            problems.append("{}: first green at {}, planned {}".format(name, onsets.get(name), program.offset))
    return {"problems": problems, "first_green_onsets": onsets}


def state_at(program: mg.SignalProgram, time: int) -> str:
    left = (time - program.offset) % program.cycle
    for seconds, state in program.phases:
        if left < seconds:
            return state
        left -= seconds
    raise AssertionError


# -- P6 ------------------------------------------------------------------------
FACTORS, SIGMAS = (1.0, 1.2, 0.8), (0.0, 0.5)
# How the clearing vehicle looks when yellow starts: its share of the allowed speed, and its distance from the
# line as a share of the distance it needs to stop. Or the seconds since it started from a queue.
CLEARING_STATES = tuple(("moving", q, g) for q in (0.4, 0.6, 0.8, 1.0) for g in (0.05, 0.5, 0.95)) + tuple(
    ("queued", s, 0.0) for s in (1, 2, 3))
ENTERING_STATES = ("stopped", "rolling", "rolling_late")  # Would reach the line at the start of green, or 1 s later.
CLEARANCE_CASES = [(c, e, f, s) for e in ENTERING_STATES for f in FACTORS for s in SIGMAS for c in CLEARING_STATES]
CLEARANCE_ROUNDS = 3  # Lanes have up to four links, taken in turn.


def moving_state(share: float, wanted: float, link_speed: float) -> Tuple[float, float]:
    """The highest speed up to ``wanted``, and the distance from the line at ``share`` of its braking distance, from
    which a vehicle can still slow down to the speed of its link. SUMO inserts no vehicle in another state."""
    speed = wanted
    while speed > link_speed:
        distance, needed, slower = share * mg.braking_distance(speed), 0.0, speed
        while slower > link_speed:
            slower = max(slower - mg.BRAKE, link_speed)
            needed += slower
        if needed <= distance:
            break
        speed -= 0.25
    speed = max(speed, min(wanted, 0.98 * link_speed))
    return speed, max(share * mg.braking_distance(speed), 0.1)


def signal_changes(phases: Sequence[Tuple[int, str]]) -> List[Tuple[int, int, List[int], List[int]]]:
    """Start of yellow, start of the next green, signals that lose green there, and signals that get it."""
    starts, changes = np.cumsum([0] + [d for d, _ in phases]), []
    for n in range(0, len(phases), 3):
        now, after = phases[n][1], phases[(n + 3) % len(phases)][1]
        changes.append((int(starts[n + 1]), int(starts[n + 3]), [i for i, _ in enumerate(now) if now[i] == "G" != after[i]],
                        [i for i, _ in enumerate(now) if now[i] != "G" == after[i]]))
    return changes


def driver(factor: float, sigma: float) -> str:
    return "factor {} sigma {}".format(factor, sigma)


DRIVERS = tuple(driver(f, s) for f in FACTORS for s in SIGMAS)


def clearance_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    """One clearing and one entering vehicle per lane at every change of the signals, with swept arrivals.

    The routes make the vehicles use every link, but all that is measured belongs to the link that a vehicle really
    took, and to the conflicts of that link with all links that get green next.
    """
    junction = job["site"]
    program = plan.programs[junction]
    for f in FACTORS:
        for s in SIGMAS:
            name = "f{}s{}".format(f, s)
            sim.traci.vehicletype.copy("DEFAULT_VEHTYPE", name)
            sim.traci.vehicletype.setSpeedFactor(name, f)
            sim.traci.vehicletype.setSpeedDeviation(name, 0)
            sim.traci.vehicletype.setImperfection(name, s)
    links = [sim.net.links[k] for k in plan.link_ids(junction)]
    routes = {k: mg.forcing_routes(plan, k)[0] for k in plan.link_ids(junction)}
    changes, drain = signal_changes(program.phases), Drain(sim, plan, junction)
    exits: Dict[mg.LinkId, Dict[mg.LinkId, float]] = defaultdict(dict)
    for t in mg.check_discrete_clearance(sim.net, junction):
        exits[t.clearing.id][t.entering.id] = t.exit_distance

    def by_lane(indices, turn):
        lanes = defaultdict(list)
        for i in indices:
            lanes[links[i].id[:2]].append(links[i])
        return [group[turn % len(group)] for group in lanes.values()]

    plans = defaultdict(list)  # Time -> actions.
    cycles = len(CLEARANCE_CASES) * CLEARANCE_ROUNDS
    for cycle in range(cycles):
        clearing_state, entering_state, factor, sigma = CLEARANCE_CASES[cycle % len(CLEARANCE_CASES)]
        # The entering links are shifted by one in every round, so that each link meets all links of another lane.
        turn, shift = cycle, cycle // len(CLEARANCE_CASES)
        kind = "f{}s{}".format(factor, sigma)
        for number, (yellow, green, off, on) in enumerate(changes):
            yellow, green = yellow + (cycle + 1) * mg.CYCLE, green + (cycle + 1) * mg.CYCLE
            test = ((cycle, number), driver(factor, sigma), yellow, {links[i].id for i in on})
            for link in by_lane(off, turn):
                lane = sim.net.lane(*link.id[:2])
                how, value, share = clearing_state
                if how == "moving":
                    speed, distance = moving_state(share, value * factor * lane.speed, factor * link.speed)
                    start, position = yellow - 1, lane.length - distance
                else:
                    speed, start, position = 0.0, yellow - 1 - value, lane.length - 0.1
                plans[start].append(("clearing", link, position, speed, kind, test))
            for link in by_lane(on, turn + shift):
                lane = sim.net.lane(*link.id[:2])
                if entering_state == "stopped":
                    plans[green - 3].append(("entering", link, lane.length - 0.1, 0.0, kind, test))
                else:
                    speed = factor * lane.speed
                    seconds = 4 if entering_state == "rolling" else 5
                    plans[green - 5].append(("entering", link, lane.length - seconds * speed, speed, kind, test))
    clearing: Dict[str, Tuple] = {}
    entering: Dict[str, Tuple] = {}
    outcomes = Counter()
    used = {"clearing": defaultdict(Counter), "entering": defaultdict(Counter)}  # Link -> driver -> vehicles.
    seen = {"clearing": defaultdict(set), "entering": defaultdict(set)}  # Test -> links that were used in it.
    steps: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
    done = set()  # Vehicle, its link, the conflicting link that it has cleared.
    end = (cycles + 2) * mg.CYCLE
    while sim.now < end:
        for name in list(sim.waiting):  # No room at that moment. Later it would not be the planned state.
            outcomes["not_inserted_" + ("clearing" if name in clearing else "entering")] += 1
            sim.remove(name)
            clearing.pop(name, None)
            entering.pop(name, None)
        drain()
        for role, link, position, speed, kind, test in plans.pop(sim.now, ()):
            name = sim.add(routes[link.id], link.id.from_lane, position, speed, kind)
            outcomes[role] += 1
            (clearing if role == "clearing" else entering)[name] = (link, test)
        sim.step()
        for name, (_, (key, who, _, _)) in list(entering.items()):
            if name in sim.last_link:  # Counted once it is off the junction: until then it may still change its link.
                if name not in sim.on_link:
                    link = sim.last_link[name].id
                    used["entering"][str(link)][who] += 1
                    seen["entering"][key].add(link)
                    outcomes["entered"] += 1
                    del entering[name]
        for name, (_, (key, who, yellow, on)) in list(clearing.items()):
            if name in sim.waiting:
                continue
            if name not in sim.last_link:
                if name in sim.state and sim.now >= yellow + mg.YELLOW:
                    sim.remove(name)  # It has stopped. Gone, it cannot spoil the next test of its lane.
                    del clearing[name]
                    outcomes["stopped"] += 1
                continue
            link, front, needed = sim.last_link[name].id, sim.front(name), sim.now - yellow
            rear = math.inf if front is None else front[1] - mg.VEHICLE_LENGTH
            wanted = {e: at for e, at in exits[link].items() if e in on}
            for e, at in wanted.items():
                if rear >= at and (name, link, e) not in done:
                    done.add((name, link, e))
                    steps[str(link), str(e), who].append(needed)
                    outcomes["cleared_after_green"] += needed > program.intergreen
            if front is None:
                used["clearing"][str(link)][who] += 1
                seen["clearing"][key].add(link)
                outcomes["cleared"] += 1
                del clearing[name]
    outcomes["unfinished"] = len(clearing) + len(entering)
    met = Counter()  # Tests in which one vehicle cleared on the first link and another one entered on the second.
    who_of = {(cycle, n): driver(*CLEARANCE_CASES[cycle % len(CLEARANCE_CASES)][2:]) for cycle in range(cycles)
              for n in range(len(changes))}
    for key, who in who_of.items():
        met.update((str(a), str(b), who) for a in seen["clearing"][key] for b in seen["entering"][key])
    return {"cycles": cycles, "outcomes": dict(sorted(outcomes.items())),
            "links": {role: {link: dict(n) for link, n in sorted(found.items())} for role, found in used.items()},
            "transitions": [{"clearing": a, "entering": b, "driver": who, "cleared": len(found), "met": met[a, b, who],
                             "steps": max(found)} for (a, b, who), found in sorted(steps.items())]}


# -- P8 and the bends of P7 ------------------------------------------------------
def saturated_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    sim.run_until(SATURATED_S, Saturation(sim, through_routes(plan)))
    return {"flow_veh_h": {str(k): n for k, n in sorted(Counter(link.id for _, link, _ in sim.crossings).items())}}


def bend_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    """Lateral acceleration v^2 / r in the arcs: every 8 s one vehicle per lane, with SUMO's own speed factors.

    The result is that of the passages in free flow, see ``MOVING_SHARE``. Queued vehicles are counted apart.
    """
    arcs = {}  # Lane -> [(first position, last position, radius, bend)].
    for edge in plan.edges.values():
        for site_name, arm, into in ((edge.from_site, edge.from_arm, False), (edge.to_site, edge.to_arm, True)):
            site = plan.sites[site_name]
            if not site.is_bend:
                continue
            other = next(a for a in site.arms if a != arm)
            left = ((other if into else arm) - (arm if into else other)) % 4 == mg.TURNS["l"]
            for index, lane in enumerate(sim.net.edges[edge.id]):
                offset = (len(sim.net.edges[edge.id]) - index - 0.5) * mg.LANE_WIDTH
                radius = mg.BEND_RADIUS[site.kind] + (offset if left else -offset)
                straight = mg.BEND_HALF_CHORD - mg.BEND_END_OFFSET
                arc = radius * math.pi / 4
                first = lane.length - straight - arc if into else straight
                arcs.setdefault(lane.id, []).append((first, first + arc, radius, site_name))
    routes, passages = through_routes(plan), defaultdict(list)  # Vehicle, bend -> (share of the posted speed, v^2 / r).

    def each():
        if sim.now % 8 == 0:
            for (edge, lane), choices in routes.items():
                sim.add(choices[(sim.now // 8) % len(choices)], lane, speed="desired")
        for name, (lane, position, speed) in sim.state.items():
            for a, b, radius, bend in arcs.get(lane, ()):
                if a <= position <= b:
                    passages[name, bend].append((speed / sim.net.lanes[lane].speed, speed ** 2 / radius))

    sim.run_until(BEND_S, each)
    free = [found for found in passages.values() if min(share for share, _ in found) >= MOVING_SHARE]
    values = np.array([a for found in free for _, a in found])
    everything = [share for found in passages.values() for share, _ in found]
    nominal = max(sim.net.lanes[k].speed ** 2 / r for k, found in arcs.items() for _, _, r, _ in found)
    return {"lateral_acceleration": {
        "traversals": len(passages), "free_traversals": len(free), "samples": len(values),
        **{name: float(np.percentile(values, q)) if len(values) else None for name, q in (("median", 50), ("p95", 95), ("max", 100))},
        "nominal_at_posted_speed": nominal},
        "congestion": {"samples": len(everything), "share_below_half_speed": float(np.mean([x < 0.5 for x in everything])),
                       "median_share_of_posted_speed": float(np.median(everything))} if everything else None}


# -- P9 --------------------------------------------------------------------------
QUEUE, LOAD_S, DISCHARGE_S = 14, 75, 60


def discharge_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    """One movement after the other: a queue of 14 vehicles per lane, then a long green for it alone.

    A bend has no signal. There the first vehicle of each lane stops in front of the node until its time comes.
    """
    movements = defaultdict(list)
    for name, site in plan.sites.items():
        if site.kind == mg.TERMINAL or (plan.programs and site.is_bend):
            continue
        for index, (link, k) in enumerate(zip(plan.link_ids(name), site.links())):
            if plan.sites[plan.edges[link.from_edge].from_site].kind == mg.TERMINAL:
                movements[name, link.from_edge, link.to_edge, k.turn].append((index, link))
    results = {}
    for (junction, approach, receiver, turn), links in sorted(movements.items()):
        start, lanes = sim.now, sorted({link.from_lane for _, link in links})
        signal = junction in plan.programs
        size = len(plan.sites[junction].links())
        if signal:
            sim.traci.trafficlight.setRedYellowGreenState(junction, "r" * size)
        queued: Dict[int, List[str]] = {lane: [] for lane in lanes}

        def load():
            for lane in lanes:
                source = "{}_{}".format(approach, lane)
                if len(queued[lane]) < QUEUE and source not in sim.waiting.values():
                    name = sim.add((approach, receiver), lane, source=source)
                    if not signal and not queued[lane]:
                        length = sim.net.lane(approach, lane).length
                        sim.traci.vehicle.setStop(name, approach, length - 0.5, lane, duration=0, until=start + LOAD_S)
                    queued[lane].append(name)

        sim.run_until(start + LOAD_S, load)
        if signal:
            green = {index for index, _ in links}
            sim.traci.trafficlight.setRedYellowGreenState(junction, "".join("G" if i in green else "r" for i in range(size)))
        first = len(sim.crossings)
        sim.run_until(start + LOAD_S + DISCHARGE_S)
        for lane in lanes:
            times = sorted(t for _, link, t in sim.crossings[first:] if link.id[:2] == (approach, lane))
            seconds = times[11] - times[4] if len(times) >= 12 else None
            results["{}_{}:{}".format(approach, lane, turn)] = seconds
        sim.run_until(sim.now + 40)
    return {"seconds_vehicle_5_to_12": results}


# -- capacities (P9), receiving lanes (P10) -------------------------------------
def fan_out_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    """P10. A T-junction whose vehicles go on to the next junction and take all its turns in equal shares.

    One vehicle per lane every 20 s, below the capacity of every lane. A saturated junction would fill the roads
    behind it, and then the queues there, not the choice of the drivers, would decide which lane is entered. That case
    is run as well, with ``saturated``, but it decides nothing. ``counts`` has the vehicles that came out of the junction, by
    the last link that they were on.
    """
    site = mg.downstream_site(job["prototype"][:-len("-downstream")])[1]
    turns, routes = defaultdict(set), defaultdict(list)
    for link in plan.turns():
        turns[link.from_edge].add(link.to_edge)
    for link in plan.link_ids(site):
        open_routes = [[link.from_edge, link.to_edge]]
        while open_routes:
            route = open_routes.pop(0)
            at_bend = plan.sites[plan.edges[route[-1]].to_site].is_bend
            for edge in sorted(turns[route[-1]]):
                (open_routes if at_bend else routes[link[:2]]).append(route + [edge])
    routes = {lane: sorted(set(map(tuple, found))) for lane, found in routes.items()}

    def each():
        if sim.now % FAN_OUT_HEADWAY_S == 0:
            for number, ((edge, lane), choices) in enumerate(sorted(routes.items())):
                # Shifted by lane, so that lanes with the same number of routes are not in step.
                sim.add(choices[(sim.now // FAN_OUT_HEADWAY_S + number) % len(choices)], lane)

    sim.run_until(FAN_OUT_S, Saturation(sim, routes) if job.get("saturated") else each)
    counts = Counter(str(link.id) for _, link, _, _ in sim.receiving_entries if link.junction == site)
    received = {link.to_edge for link in plan.link_ids(site)}
    leaving = Counter("{}_{}".format(*link.id[:2]) for _, link, _ in sim.crossings if link.id.from_edge in received)
    return {"site": site, "counts": dict(sorted(counts.items())), "seconds": FAN_OUT_S,
            "lanes_at_the_next_junction": dict(sorted(leaving.items()))}


def road_job(sim: Simulation, plan: Any, job: Mapping[str, Any]) -> Dict[str, Any]:
    """The reference of P9: the same queue on a straight road without a junction, as fast as SUMO's drivers can be."""
    lane = sim.net.edges["road"][0]
    names = [sim.add(("road",), 0, 200 - ROOM_M * k, 0) for k in range(QUEUE)]
    times, line = {}, 201.0
    while sim.now < DISCHARGE_S:
        before = {n: v[1] for n, v in sim.state.items()}
        sim.step()
        for name, (_, position, _) in sim.state.items():
            if before.get(name, line) < line <= position:
                times[name] = sim.now - (position - line) / (position - before[name])
    order = [times[n] for n in names]
    return {"speed": lane.speed, "seconds_vehicle_5_to_12": {"road": order[11] - order[4]}}


def capacity_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    """Flows with the real 90 s program. Every lane is saturated with its turns in equal shares, or, with
    ``target`` (an edge), only the lanes that lead there are, with that turn alone."""
    routes, target = through_routes(plan), job.get("target")
    if target:
        routes = {k: [r for r in found if r[1] == target] for k, found in routes.items()}
        routes = {k: found for k, found in routes.items() if found}
    begin, end = WARM_UP_CYCLES * mg.CYCLE, (WARM_UP_CYCLES + CAPACITY_CYCLES) * mg.CYCLE
    sim.run_until(end, Saturation(sim, routes))
    counts = Counter(str(link.id) for _, link, t in sim.crossings if begin <= t < end)
    return {"counts": dict(sorted(counts.items())), "seconds": end - begin}


# -- P11 -------------------------------------------------------------------------
def blockage_job(sim: Simulation, plan: mg.NetPlan, job: Mapping[str, Any]) -> Dict[str, Any]:
    """Every receiving lane in turn: closed for 60 s, 20 m behind the junction, at the start of its feeders' green.

    With ``blocked`` false nothing is closed: the control run with the same seed and demand. The result has the
    times at which vehicles enter the lane and its road, from the start of the six cycles that belong to the lane.
    """
    junction = job["site"]
    program = plan.programs[junction]
    # Programs start at 0 s, so cycles do as well.
    lanes = sorted({k[2:] for k in plan.link_ids(junction)})
    load, drain, entries, stops, held_s = Saturation(sim, site_routes(plan, junction)), Drain(sim, plan, junction), {}, {}, {}

    def feed():
        drain()
        load()

    for number, (edge, index) in enumerate(lanes):
        base, name = (WARM_UP_CYCLES + number * BLOCK_PERIOD_CYCLES) * mg.CYCLE, "{}_{}".format(edge, index)
        feeders = [i for i, k in enumerate(plan.link_ids(junction)) if k[2:] == (edge, index)]
        onset = next(t for t in range(mg.CYCLE) if any(
            state_at(program, t)[i] == "G" != state_at(program, t - 1)[i] for i in feeders))
        sim.run_until(base + onset, feed)
        if job["blocked"]:
            blocker = sim.add((edge,), index, BLOCK_POSITION_M + mg.VEHICLE_LENGTH, 0, source="blocker")
            sim.traci.vehicle.setLaneChangeMode(blocker, 0)
            while blocker in sim.waiting:
                feed()
                sim.step()
                if sim.now > base + onset + mg.CYCLE:
                    raise RuntimeError("The obstruction on {} found no gap".format(name))
            held, still, where = sim.now, 0, sim.state[blocker]
            sim.traci.vehicle.setSpeed(blocker, 0)
            while sim.now < held + BLOCK_S:
                feed()
                sim.step()
                still += sim.state.get(blocker) == (name, where[1], 0.0)
            sim.traci.vehicle.setSpeed(blocker, -1)
            stops[name], held_s[name] = [held - base, sim.now - base], still
        sim.run_until(base + BLOCK_PERIOD_CYCLES * mg.CYCLE, feed)
        found = [(round(t - base, 2), lane) for _, link, lane, t in sim.receiving_entries
                 if link.id.to_edge == edge and 0 <= t - base < BLOCK_PERIOD_CYCLES * mg.CYCLE]
        entries[name] = {"road": [t for t, _ in found], "lane": [t for t, lane in found if lane == name]}
    return {"entries": entries, "blocked_from_to": stops, "blocker_still_s": held_s}


JOBS = {"signal": signal_job, "clearance": clearance_job, "saturated": saturated_job, "bend": bend_job,
        "discharge": discharge_job, "capacity": capacity_job,
        "fan_out": fan_out_job, "road": road_job, "blockage": blockage_job}


def run_job(job: Mapping[str, Any], run_dir, output_root=MULTIMAP_ROOT) -> Dict[str, Any]:
    """One simulation in this process. Writes ``result.json`` into the existing directory ``run_dir``."""
    seed, = guard_seeds([job["seed"]], "prototypes")
    run_dir = mp.require_inside_multimap_root(run_dir, output_root)
    started = time.perf_counter()
    plan = mg.prototype_plan(job["prototype"], job["all_red"], offset=job.get("offset", 0)) if job["prototype"] else None
    sim = Simulation(job["net"], run_dir, seed)
    try:
        result = JOBS[job["kind"]](sim, plan, job)
    finally:
        safety = sim.close()
    result = {"job": dict(job), "safety": safety, **result, "wall_seconds": round(time.perf_counter() - started, 2)}
    mp.write_atomic(run_dir / mp.RESULT, json.dumps(result).encode("utf-8"), output_root)
    return result


def run_nyc_job(job: Mapping[str, Any], run_dir, output_root=MULTIMAP_ROOT) -> Dict[str, Any]:
    """A run of P12 with the runner of the study. ``audited`` false leaves out the two options under test.

    Such a run is not a valid run of the study, and ``validate_multimap_run`` refuses it.
    """
    from tools import multimap_runner as mr
    guard_seeds([job["seed"]], "nyc_gate_ref")
    spec = mr.MultimapRunSpec(arm=job["arm"], scenario_seed=job["seed"], purpose="nyc_gate_ref", stage="mm05",
                              load_cell="p12", **NYC_LOAD)
    original = mp.unified_sumo_options

    def plain(directory):
        options = original(directory)
        for flag in NYC_FLAGS:
            at = options.index(flag)
            del options[at:at + 2]
        return options

    if not job["audited"]:
        mp.unified_sumo_options = plain
    try:
        return mr.execute_multimap_run(spec, run_dir, output_root)
    finally:
        mp.unified_sumo_options = original


# --------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------
def run_worker(job: Mapping[str, Any], run_dir, output_root=MULTIMAP_ROOT) -> None:
    """The work of one worker process. The command line has no way to give another ``output_root``."""
    (run_nyc_job if job["kind"] == "nyc" else run_job)(job, run_dir, output_root)


# For the roots of tests: the same work without the command line.
_TEST_WORKER = ("import json, sys; from tools import prototype_junctions as pj; "
                "pj.run_worker(json.loads(sys.argv[1]), sys.argv[2], sys.argv[3])")


class Runner:
    """Runs jobs in fresh processes below ``output_dir``, at most ``workers`` at a time."""

    def __init__(self, output_dir: Path, workers: int, output_root=MULTIMAP_ROOT):
        self.output_dir, self.workers, self.root = output_dir, workers, output_root
        self.env = mp.multimap_worker_env(output_root)

    def command(self, job: Mapping[str, Any], run_dir) -> List[str]:
        python = [sys.executable, "-B"]
        if os.path.realpath(self.root) == os.path.realpath(MULTIMAP_ROOT):
            return [*python, str(Path(__file__).resolve()), "--worker", json.dumps(job), str(run_dir)]
        return [*python, "-c", _TEST_WORKER, json.dumps(job), str(run_dir), os.path.abspath(self.root)]

    def _run(self, name: str, job: Mapping[str, Any]) -> Dict[str, Any]:
        purpose = "nyc_gate_ref" if job["kind"] == "nyc" else "prototypes"
        guard_seeds([job["seed"]], purpose)
        run_dir = mp.require_inside_multimap_root(self.output_dir / "runs" / name, self.root)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        if job["kind"] != "nyc":  # The runner of the study creates its own directory.
            run_dir.mkdir()
        log = mp.require_inside_multimap_root(str(run_dir) + ".worker.log", self.root)
        with open(log, "w", encoding="utf-8") as handle:
            code = subprocess.run(self.command(job, run_dir), cwd=REPO, env=self.env, stdout=handle, stderr=subprocess.STDOUT).returncode
        if code != 0:
            raise RuntimeError("The worker {} failed with code {}:\n{}".format(
                name, code, log.read_text(encoding="utf-8", errors="replace")[-2500:]))
        return json.loads((run_dir / mp.RESULT).read_text(encoding="utf-8"))

    def run(self, jobs: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
        with ThreadPoolExecutor(self.workers) as pool:
            return dict(zip(jobs, pool.map(lambda item: self._run(*item), jobs.items())))


# --------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------
def proof(problems: Iterable[str], **details) -> Dict[str, Any]:
    problems = list(problems)
    return {"pass": not problems, "problems": problems, **details}


def safety_problems(name: str, results: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """What must not happen in the simulations of proof ``name``, see ``SAFETY_CRITERIA``. ``results`` by label."""
    return ["{}: {} {}".format(label, r["safety"][what], what) for label, r in results.items()
            for what in SAFETY_CRITERIA[name] if r["safety"][what]]


def overlap_problems(results: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Every overlap has to be in exactly one class, and its evidence in the result."""
    return ["{}: {} overlaps, but {} classified and {} with evidence".format(label, s["conflict_zone_overlaps"], n, len(s["overlaps"]))
            for label, s in ((label, r["safety"]) for label, r in results.items())
            for n in [sum(s[k] for k in _OVERLAPS)] if not s["conflict_zone_overlaps"] == n == len(s["overlaps"])]


def safety_totals(name: str, results: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The counts over all simulations of a proof, those that decide and those that are only reported."""
    totals = {what: sum(r["safety"][what] for r in results.values()) for what in SAFETY_COUNTS}
    return {"simulations": len(results), "must_be_zero": {k: totals[k] for k in SAFETY_CRITERIA[name]},
            "reported_only": {k: n for k, n in totals.items() if k not in SAFETY_CRITERIA[name]}}


def clearance_verdict(net: mg.BuiltNet, junction: str, result: Mapping[str, Any]) -> Dict[str, Any]:
    """P6 of one junction: the solver, a complete simulated sweep, and that the solver is a bound for the latter.

    Complete means, for every kind of driver: a vehicle cleared on every link that loses green, one entered on every
    link that gets it, and every pair of conflicting links that follow each other was used in one test together.
    """
    transitions = mg.check_discrete_clearance(net, junction)
    problems = mg.clearance_problems(transitions)
    problems += ["simulation: " + p for p in safety_problems("P6", {junction: result})]
    outcomes = result["outcomes"]
    if not outcomes.get("cleared") or not result["transitions"]:
        problems.append("simulation: nothing was measured")
    for name in ("not_inserted_clearing", "not_inserted_entering", "cleared_after_green", "unfinished"):
        if outcomes.get(name):
            problems.append("simulation: {} vehicles {}".format(outcomes[name], name.replace("_", " ")))
    for planned, ends in (("clearing", ("cleared", "stopped")), ("entering", ("entered",))):
        if outcomes.get(planned, 0) != sum(outcomes.get(k, 0) for k in ends):
            problems.append("simulation: {} {} vehicles, but {}".format(
                outcomes.get(planned, 0), planned, {k: outcomes.get(k, 0) for k in ends}))

    link_of = {k.signal: str(k.id) for k in net.links_at(junction)}
    solved = {(str(t.clearing.id), str(t.entering.id)): t for t in transitions}
    measured = {(m["clearing"], m["entering"], m["driver"]): m for m in result["transitions"]}
    required = covered = 0
    for _, _, off, on in signal_changes(net.programs[junction][1]):
        for role, signals in (("clearing", off), ("entering", on)):
            for link in (link_of[i] for i in signals):
                missing = [who for who in DRIVERS if not result["links"][role].get(link, {}).get(who)]
                if missing:
                    problems.append("simulation: nobody was {} on {} with {}".format(role, link, ", ".join(missing)))
        for a, b in ((link_of[i], link_of[j]) for i in off for j in on):
            if (a, b) not in solved:
                continue
            missing = []
            for who in DRIVERS:
                m, required = measured.get((a, b, who)), required + 1
                if m is None or not (m["met"] and m["cleared"]):
                    missing.append(who)
                    continue
                covered += 1
            if missing:
                problems.append("simulation: {} before {} was never tested with {}".format(a, b, ", ".join(missing)))
    for (a, b, who), m in measured.items():
        t = solved.get((a, b))
        if t is None:
            problems.append("simulation: {} before {} is no transition of this junction".format(a, b))
            continue
        # The solver assumes drivers who reach the allowed speed. Slow ones must still be out in time.
        slow = who.startswith("factor 0.8")
        if m["steps"] > (t.available if slow else min(t.needed, t.available)):
            problems.append("simulation: {} before {} took {} s with {}, the solver says {} s of {} s".format(
                a, b, m["steps"], who, t.needed, t.available))
    tight = max(transitions, key=lambda t: t.needed - t.available)
    steps = {slow: max((m["steps"] for m in result["transitions"] if m["driver"].startswith("factor 0.8") == slow), default=None)
             for slow in (False, True)}
    return {"pass": not problems, "problems": problems, "needed_s": tight.needed, "available_s": tight.available,
            "critical_pair": [str(tight.clearing.id), str(tight.entering.id)], "exit_distance_m": tight.exit_distance,
            "worst_case": tight.worst_case, "coverage": {"required": required, "covered": covered},
            "slowest_s": {"normal_and_fast": steps[False], "slow": steps[True]},
            "simulated": {k: result[k] for k in ("cycles", "outcomes", "links", "transitions")}}


def bend_problems(results: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Bend nets in which too few vehicles were free to choose their speed."""
    return ["{}: {} passages in free flow, needs {}".format(n, r["lateral_acceleration"]["free_traversals"], LIMITS["P7_traversals"])
            for n, r in results.items() if r["lateral_acceleration"]["free_traversals"] < LIMITS["P7_traversals"]]


def saturated_problems(plan: mg.NetPlan, result: Mapping[str, Any]) -> List[str]:
    """Movements that too few vehicles made in the saturated hour.

    From the ends of the net, a movement goes from a lane to a road. Further inside, the drivers choose their lane
    themselves, and a movement goes from a road to a road.
    """
    found = Counter()
    for link in plan.turns():
        at_end = plan.sites[plan.edges[link.from_edge].from_site].kind == mg.TERMINAL
        name = "{}{} to {}".format(link.from_edge, "_{}".format(link.from_lane) if at_end else "", link.to_edge)
        found[name] += result["flow_veh_h"].get(str(link), 0)
    return ["{}: {} vehicles, needs {}".format(name, n, LIMITS["P8_vehicles_per_movement"])
            for name, n in found.items() if n < LIMITS["P8_vehicles_per_movement"]]


def discharge_rates(results: Sequence[Mapping[str, Any]]) -> Dict[str, Optional[float]]:
    """Vehicles per second of each lane and turn: 7 headways of every seed over their total time.

    None if a seed has no value for it.
    """
    rates = {}
    for movement in sorted({m for r in results for m in r["seconds_vehicle_5_to_12"]}):
        seconds = [r["seconds_vehicle_5_to_12"].get(movement) for r in results]
        rates[movement] = None if None in seconds else 7 * len(seconds) / sum(seconds)
    return rates


def discharge_limits(plan: mg.NetPlan) -> Dict[str, float]:
    """The movements that P9 has to measure, from the plan alone, and the least discharge of each.

    These are all lanes and turns from the ends of the net. A net with signals has queues at the signals only.
    """
    limits = {}
    for link, turn in plan.turns().items():
        edge = plan.edges[link.from_edge]
        if plan.sites[edge.from_site].kind == mg.TERMINAL and not (plan.programs and plan.sites[edge.to_site].is_bend):
            limits["{}_{}:{}".format(link.from_edge, link.from_lane, turn)] = (
                LIMITS["P9_straight_veh_s"][edge.road_class] if turn == "s" else LIMITS["P9_turning_veh_s"])
    return limits


def discharge_problems(plan: mg.NetPlan, results: Sequence[Mapping[str, Any]], seeds: int) -> List[str]:
    limits, problems = discharge_limits(plan), []
    if len(results) != seeds:
        problems.append("{} runs, expected {}".format(len(results), seeds))
    for r in results:
        found = set(r["seconds_vehicle_5_to_12"])
        problems += ["{} was not measured".format(m) for m in sorted(set(limits) - found)]
        problems += ["{} is not a movement of this net".format(m) for m in sorted(found - set(limits))]
    for movement, rate in discharge_rates(results).items():
        if movement in limits and (rate is None or rate < limits[movement]):
            problems.append("{} discharges {} veh/s, needs {}".format(
                movement, "too few vehicles, not 12," if rate is None else round(rate, 3), limits[movement]))
    return list(dict.fromkeys(problems))


def hourly(results: Sequence[Mapping[str, Any]], select: Callable[[str], bool]) -> float:
    return 3600 * sum(n for r in results for k, n in r["counts"].items() if select(k)) / sum(r["seconds"] for r in results)


def crossing_capacities(entry: Mapping[str, Sequence[Mapping]], mixed: Mapping[str, Sequence[Mapping]]) -> Dict[str, Any]:
    """Capacity of each river crossing and direction in vehicles per hour, for D6 of Map B.

    ``entry``: only traffic to the crossing, on every lane that leads there. ``exit``: the far bank with all its
    approaches saturated and equal shares of the turns of every lane. The smaller of the two limits the crossing.
    """
    crossings = {"XB": ("X5-B-west", "X5-B-east"), "XN": ("X5-N-west", "X5-N-east"), "BY": ("T2-BY-west", "T2-BY-east")}
    found = {}
    for name, (west, east) in crossings.items():
        for direction, near, far in (("eastbound", west, east), ("westbound", east, west)):
            into = hourly(entry[near], lambda k: k.split("->")[1].startswith(name + "_"))
            out = hourly(mixed[far], lambda k: k.startswith(name + "_"))
            found["{}_{}".format(name, direction)] = {
                "entry_veh_h": round(into, 1), "exit_veh_h": round(out, 1), "capacity_veh_h": round(min(into, out), 1)}
    return found


def _receiving_groups(plan: mg.NetPlan, junction: str, results: Sequence[Mapping[str, Any]]) -> Dict[str, Counter]:
    counts = Counter()
    for r in results:
        counts.update(r["counts"])
    groups = defaultdict(Counter)
    for link, turn in zip(plan.link_ids(junction), (k.turn for k in plan.sites[junction].links())):
        for group in ("{}_{} {}".format(link.from_edge, link.from_lane, turn), "all to " + link.to_edge):
            groups[group][str(link.to_lane)] += counts[str(link)]
    return {name: lanes for name, lanes in sorted(groups.items()) if len(lanes) > 1}


def receiving_shares(plan: mg.NetPlan, junction: str, results: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Share of each receiving lane, for every lane that fans out and for every receiving road."""
    return {name: {lane: n / max(sum(lanes.values()), 1) for lane, n in lanes.items()}
            for name, lanes in _receiving_groups(plan, junction, results).items()}


def receiving_vehicles(plan: mg.NetPlan, junction: str, results: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    return {name: sum(lanes.values()) for name, lanes in _receiving_groups(plan, junction, results).items()}


def receiving_problems(shares: Mapping[str, Mapping[str, float]], vehicles: Mapping[str, int]) -> List[str]:
    """P10. ``vehicles`` is the number behind each group of shares."""
    problems = ["{}: {} vehicles, needs {}".format(group, vehicles.get(group, 0), LIMITS["P10_vehicles_per_group"])
                for group in shares if vehicles.get(group, 0) < LIMITS["P10_vehicles_per_group"]]
    return problems + ["lane {} gets {:.1%} of {}".format(lane, share, group) for group, lanes in shares.items()
                       for lane, share in lanes.items() if share < LIMITS["P10_share"]]


def recovery_of(blocked: Sequence[Mapping[str, Any]], control: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Vehicles into each lane and its road, in the blocked runs and in the control runs with the same seeds.

    Two windows: the 60 s of the obstruction, and the second full cycle after the release.
    """
    found = {}
    for lane in control[0]["entries"]:
        n, still = Counter(), []
        for a, b in zip(blocked, control):
            first, last = a["blocked_from_to"][lane]
            cycle = (math.ceil(last / mg.CYCLE) + 1) * mg.CYCLE  # Full cycles start at the next multiple.
            still.append(a["blocker_still_s"][lane])
            for run, r in (("blocked", a), ("control", b)):
                for what in ("lane", "road"):
                    for window, start, end in (("obstruction", first, last), ("recovery", cycle, cycle + mg.CYCLE)):
                        n[window, what, run] += sum(start <= t < end for t in r["entries"][lane][what])
        before = n["recovery", "road", "control"]
        found[lane] = {**{"{}_{}".format(window, what): {run: n[window, what, run] for run in ("blocked", "control")}
                          for window in ("obstruction", "recovery") for what in ("lane", "road")},
                       "blocker_still_s": still, "ratio": n["recovery", "road", "blocked"] / before if before else None}
    return found


def recovery_problems(plan: mg.NetPlan, site: str, recovery: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """P11: every receiving lane was in use, was really closed, and its road recovers."""
    expected = {"{}_{}".format(*k[2:]) for k in plan.link_ids(site)}
    problems = ["{} was not tested".format(lane) for lane in sorted(expected - set(recovery))]
    for lane, r in recovery.items():
        for window in ("obstruction", "recovery"):
            if not r[window + "_lane"]["control"]:
                problems.append("{} has no traffic in the {} window of the control runs".format(lane, window))
        if not r["blocker_still_s"] or any(s != BLOCK_S for s in r["blocker_still_s"]):
            problems.append("the obstruction on {} stood for {} s, not {} s".format(lane, r["blocker_still_s"], BLOCK_S))
        if r["ratio"] is None or r["ratio"] < LIMITS["P11_recovery"]:
            problems.append("{} vehicles after the obstruction on {}, {} without it".format(
                r["recovery_road"]["blocked"], lane, r["recovery_road"]["control"]))
    return problems


HASHES = ("trajectory_hash", "event_hash", "manifest_sha256")


def nyc_verdict(results: Mapping[Tuple[str, int, bool], Mapping[str, Any]]) -> Dict[str, Any]:
    """P12: per arm and seed the same hashes with and without the options, for runs without a collision.

    SUMO's own report of its options must show that they were on in one run and off in the other.
    """
    problems, rows = [], []
    for arm in NYC_ARMS:
        for seed in NYC_SEEDS:
            audited, plain = results[arm, seed, True], results[arm, seed, False]
            row = {"arm": arm, "seed": seed, "collisions": [audited["collision_count"], plain["collision_count"]],
                   **{name: [audited.get(name), plain.get(name)] for name in HASHES}}
            valid = all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for name in HASHES for h in row[name])
            row["equal"] = valid and all(a == b for a, b in (row[n] for n in HASHES))
            rows.append(row)
            for result, wanted in ((audited, NYC_AUDITED), (plain, NYC_PLAIN)):
                found = {name: str(result["effective_options"].get(name)) for name in wanted}
                if found != wanted:
                    problems.append("{} seed {}: SUMO ran with {}, expected {}".format(arm, seed, found, wanted))
            if row["collisions"] != [0, 0]:
                problems.append("{} seed {}: {} and {} collisions, so equality is not established".format(
                    arm, seed, *row["collisions"]))
            elif not valid:
                problems.append("{} seed {}: a hash is missing or not a SHA-256".format(arm, seed))
            elif not row["equal"]:
                problems.append("{} seed {}: the hashes differ".format(arm, seed))
            for result in (audited, plain):
                problems += ["{} seed {}: {}".format(arm, seed, p) for p in result.get("problems", ())]
    return proof(problems, runs=rows, different_trajectories=len({row["trajectory_hash"][0] for row in rows}))


# --------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------
def saturated_seeds(name: str) -> Tuple[int, ...]:
    """The seeds of P8 for a prototype."""
    return SEEDS["saturated_corridor" if name == BYPASS_CORRIDOR else "saturated"]


def build(name: str, all_red: mg.AllRed, folder: Path, root, offset: int = 0) -> Tuple[str, mg.BuiltNet, bool]:
    """Build twice in two directories. Returns the path of the net, the net, and whether both have the same bytes."""
    plan = mg.prototype_plan(name, all_red, offset=offset)
    label = "{}_{}{}".format(name, "{}s".format(mg.YELLOW + all_red) if isinstance(all_red, int) else "locked",
                             "_offset{}".format(offset) if offset else "")
    folder = mp.require_inside_multimap_root(folder / label, root)
    first, second = mg.build_net(plan, folder / "build_1"), mg.build_net(plan, folder / "build_2")
    path = folder / "{}.net.xml".format(label)
    mp.write_atomic(path, first, root)
    return str(path), mg.BuiltNet(first), first == second


def build_road(road_class: str, folder: Path, root) -> str:
    """A straight lane of 900 m with the speed of a road class."""
    folder = mp.require_inside_multimap_root(folder / ("road_" + road_class), root)
    data = mg.run_netconvert({
        "plan.nod.xml": '<nodes><node id="a" x="0" y="0"/><node id="b" x="900" y="0"/></nodes>',
        "plan.edg.xml": '<edges><edge id="road" from="a" to="b" numLanes="1" speed="{}" width="{}"/></edges>'.format(
            mg.ROAD_CLASSES[road_class].speed, mg.LANE_WIDTH)}, folder / "build")
    mp.write_atomic(folder / "road.net.xml", data, root)
    return str(folder / "road.net.xml")


def static_proofs(plans: Mapping[str, mg.NetPlan], nets: Mapping[str, mg.BuiltNet]) -> Dict[str, Any]:
    """P1, P2, P4, P5 and the drawn part of P7."""
    p1, p2, p4, p5, p7 = [], [], [], [], []
    classes, separations, geometry, extra = {}, {}, {}, {}

    def note(target, name, problems):
        target += ["{}: {}".format(name, p) for p in problems]

    for name, plan in plans.items():
        net = nets[name]
        note(p1, name, mg.continuity_problems(plan) + mg.matrix_problems(plan, net) + mg.internal_lane_problems(net)
             + ["keepClear is off for {}".format(c) for c in net.not_keep_clear])
        expected = sum(mg.LINKS_PER_NODE[s.kind] for s in plan.sites.values() if s.kind != mg.TERMINAL)
        if len(net.links) != expected:
            p1.append("{}: {} links, expected {}".format(name, len(net.links), expected))
        note(p2, name, mg.direction_problems(plan, net))
        pairs = [p for s in plan.sites.values() if s.kind != mg.TERMINAL for p in mg.classify_junction_conflicts(net, s.name)]
        classes[name] = dict(sorted(Counter(p.conflict for p in pairs).items()))
        extra[name] = [[str(p.a.id), str(p.b.id), round(p.distance, 2)] for p in mg.side_by_side_foes(pairs)]
        note(p4, name, mg.conflict_problems(pairs))
        separations[name] = [{"distance_m": round(p.distance, 2), "green_together": p.green_together, "foes": p.foes}
                             for p in pairs if p.opposing_lefts]
        note(p5, name, mg.opposing_left_problems(pairs))
        lengths, tangents, gap = mg.length_report(plan, net), mg.tangent_report(plan, net), mg.diverter_gap(plan, net)
        note(p7, name, lengths["problems"] + tangents["problems"] + mg.swept_path_problems(net))
        if gap is not None and gap < mg.DIVERTER_GAP_M:
            p7.append("{}: the halves are {:.2f} m apart".format(name, gap))
        geometry[name] = {"worst_length_error_m": lengths["worst_m"], "worst_tangent_mismatch_deg": tangents["worst_deg"],
                          "diverter_gap_m": gap, "shortest_internal_lane_m": min(
                              lane.length for k in net.links.values() for lane in k.inner)}
    return {"P1": proof(p1, links={n: len(k.links) for n, k in nets.items()}), "P2": proof(p2),
            "P4": proof(p4, classes=classes, side_by_side_sumo_foes=extra), "P5": proof(p5, opposing_lefts=separations),
            "P7": proof(p7, geometry=geometry)}


def clearance_prototype(name: str) -> Tuple[str, str]:
    """The net in which P6 and P11 test a junction, and its site there: T-junctions with the next junctions around."""
    kind = mg.JUNCTION_PROTOTYPES[name][0]
    return (kind + "-downstream", mg.downstream_site(kind)[1]) if kind in mg.T_TYPES else (name, "J")


def discharge_proof(plans: Mapping[str, mg.NetPlan], discharge: Mapping[str, Sequence[Mapping]],
                    entry: Mapping[str, Sequence[Mapping]], mixed: Mapping[str, Sequence[Mapping]], **details) -> Dict[str, Any]:
    """P9 from the results of its simulations. ``plans``: every net that has to be in ``discharge``."""
    problems = ["{}: {}".format(n, p) for n, plan in plans.items()
                for p in discharge_problems(plan, discharge.get(n, ()), len(SEEDS["discharge"]))]
    capacity = crossing_capacities(entry, mixed)
    problems += ["{}: no vehicle was counted".format(n) for n, c in capacity.items() if not c["capacity_veh_h"]]
    return proof(problems, saturation_veh_s={n: discharge_rates(found) for n, found in discharge.items()},
                 limits_veh_s={n: discharge_limits(plan) for n, plan in plans.items()}, crossing_capacity=capacity, **details)


def all_pass(proofs: Mapping[str, Mapping[str, Any]]) -> bool:
    return set(proofs) == set(PROOFS) and all(p["pass"] is True and not p["problems"] for p in proofs.values())


def run_stage(output_dir, workers: int = 8, output_root=MULTIMAP_ROOT, say: Callable[[str], None] = print) -> Dict[str, Any]:
    """All builds, simulations and decisions. Writes the report and returns it."""
    if not (is_integer(workers) and 1 <= workers <= MAX_WORKERS):
        raise ValueError("The number of workers must be between 1 and {}, got {!r}".format(MAX_WORKERS, workers))
    output_dir = mp.require_inside_multimap_root(output_dir, output_root)
    if os.path.lexists(output_dir):
        raise FileExistsError("{} exists already. Results are never overwritten.".format(output_dir))
    for seeds in SEEDS.values():
        guard_seeds(seeds, "prototypes")
    guard_seeds(NYC_SEEDS, "nyc_gate_ref")
    started = time.perf_counter()
    output_dir.mkdir(parents=True)
    runner, nets_dir = Runner(output_dir, workers, output_root), output_dir / "nets"

    def build_all(jobs):  # (name, all-red seconds) -> net
        with ThreadPoolExecutor(workers) as pool:
            return dict(zip(jobs, pool.map(lambda j: build(*j, nets_dir, output_root), jobs)))

    all_red_of, singles = mg.LOCKED_ALL_RED, list(mg.JUNCTION_PROTOTYPES)
    kind_of = {n: kind for n, (kind, _) in mg.JUNCTION_PROTOTYPES.items()}
    every = (*mg.PROTOTYPES, *mg.DOWNSTREAM_PROTOTYPES, mg.FREE_BYPASS)
    say("Building {} nets".format(len(every)))
    with ThreadPoolExecutor(workers) as pool:
        locked = dict(zip(every, pool.map(lambda n: build(n, all_red_of, nets_dir, output_root), every)))
        shifted = dict(zip(mg.PROTOTYPES, pool.map(
            lambda n: build(n, all_red_of, nets_dir, output_root, SIGNAL_OFFSET), mg.PROTOTYPES)))
    # Why AxL and T1 have 7 s. This decides nothing: the choice is made.
    slow = [n for n in singles if all_red_of[kind_of[n]] == 4]
    six = {n: build(n, 3, nets_dir, output_root)[1] for n in slow}
    needed_6s = {n: max(t.needed for t in mg.check_discrete_clearance(net, "J") if t.available == 6) for n, net in six.items()}
    plans = {n: mg.prototype_plan(n, all_red_of) for n in every}
    nets = {n: locked[n][1] for n in mg.PROTOTYPES}
    proofs = static_proofs({n: plans[n] for n in nets}, nets)
    proofs["P1"]["problems"] += ["{}: two builds differ".format(k) for found in (locked, shifted)
                                 for k, (_, _, same) in found.items() if not same]
    proofs["P1"]["pass"] = not proofs["P1"]["problems"]

    # The other simulations.
    jobs: Dict[str, Dict[str, Any]] = {}

    def add(kind, prototype, seed, label="", **extra):
        name = "{}/{}{}_{}".format(kind, prototype, label, seed)
        jobs[name] = {"kind": kind, "prototype": prototype, "all_red": all_red_of,
                      "net": (shifted if "offset" in extra else locked)[prototype][0], "seed": seed, **extra}
        return name

    tested = {n: clearance_prototype(n) for n in singles}
    clearance = {n: add("clearance", net, SEEDS["clearance"][0], site=site) for n, (net, site) in tested.items()}

    roads = {}
    for road_class in "ACL":
        net_path = build_road(road_class, nets_dir, output_root)
        roads[road_class] = ["road/{}_{}".format(road_class, s) for s in SEEDS["discharge"]]
        jobs.update({name: {"kind": "road", "prototype": None, "net": net_path, "seed": s}
                     for name, s in zip(roads[road_class], SEEDS["discharge"])})
    signalized = [n for n in mg.PROTOTYPES if plans[n].programs]
    signal = {n: add("signal", n, SEEDS["signal"][0], offset=SIGNAL_OFFSET) for n in signalized}
    saturated = {(n, s): add("saturated", n, s) for n in mg.PROTOTYPES for s in saturated_seeds(n)}
    # Without signals, so nothing keeps the vehicles from choosing their speed.
    bends = {n: add("bend", n, SEEDS["bend"][0]) for n in (*mg.CORRIDOR_PROTOTYPES, mg.FREE_BYPASS) if not plans[n].programs}
    queued_bends = {n: add("bend", n, SEEDS["bend"][0]) for n in mg.CORRIDOR_PROTOTYPES if plans[n].programs}
    discharge = {n: [add("discharge", n, s) for s in SEEDS["discharge"]] for n in mg.PROTOTYPES}
    mixed = {n: [add("capacity", n, s) for s in SEEDS["capacity"]] for n in singles}
    entry = {}
    for n in singles:
        site = plans[n].sites["J"]
        arm = next((a for a, c in site.arms.items() if c in ("XB", "XN", "BY")), None)
        if arm is not None:
            entry[n] = [add("capacity", n, s, "_entry", target=plans[n].edge_out_of["J", arm]) for s in SEEDS["capacity"]]
    fan_out = {kind: [add("fan_out", kind + "-downstream", s) for s in SEEDS["fan_out"]] for kind in mg.T_TYPES}
    overloaded = {kind: add("fan_out", kind + "-downstream", SEEDS["fan_out"][0], "_saturated", saturated=True)
                  for kind in mg.T_TYPES}
    blocked = {n: [[add("blockage", net, s, label, blocked=on, site=site) for s in SEEDS["blockage"]]
                   for label, on in (("_blocked", True), ("_control", False))] for n, (net, site) in tested.items()}
    nyc = {(arm, seed, audited): "nyc/{}_{}_{}".format(arm, seed, "audited" if audited else "plain")
           for arm in NYC_ARMS for seed in NYC_SEEDS for audited in (True, False)}
    long_first = {name: {"kind": "nyc", "arm": arm, "seed": seed, "audited": audited}
                  for (arm, seed, audited), name in nyc.items()}
    say("Running {} simulations".format(len(long_first) + len(jobs)))
    results = runner.run({**long_first, **jobs})

    def of(names):
        return [results[k] for k in names]

    def by_label(names):
        return {k: results[k] for k in names}

    def checked(name, problems, simulations, **details):
        """A proof with the problems of its own and those of the safety criteria."""
        found = by_label(simulations)
        return proof([*problems, *safety_problems(name, found)], safety=safety_totals(name, found), **details)

    p3 = [p for n in signalized for p in mg.signal_problems(plans[n], nets[n]) + results[signal[n]]["problems"]]
    p3 += [p for n in signalized for p in mg.signal_problems(
        mg.prototype_plan(n, all_red_of, offset=SIGNAL_OFFSET), shifted[n][1])]
    proofs["P3"] = checked("P3", p3, signal.values(), offset_s=SIGNAL_OFFSET,
                           convention="the first phase starts at t = offset (mod 90 s)",
                           onsets_s={n: results[signal[n]]["first_green_onsets"] for n in signalized})

    verdicts = {n: clearance_verdict(locked[net][1], site, results[clearance[n]]) for n, (net, site) in tested.items()}
    p6 = ["{}: {}".format(n, p) for n in singles for p in verdicts[n]["problems"]]
    p6 += ["{} without the next junctions: {}".format(n, p) for n, (net, _) in tested.items() if net != n
           for p in mg.clearance_problems(mg.check_discrete_clearance(nets[n], "J"))]
    proofs["P6"] = proof(p6, safety=safety_totals("P6", by_label(clearance.values())), verdicts=verdicts, nets=tested,
                         seconds_needed_where_6_are_too_short=needed_6s)

    p7 = checked("P7", proofs["P7"]["problems"] + bend_problems({n: results[k] for n, k in bends.items()}), bends.values())
    proofs["P7"].update(p7, lateral_acceleration_mps2={n: results[k]["lateral_acceleration"] for n, k in bends.items()},
                        corridor_with_signals={n: {k: results[name][k] for k in ("lateral_acceleration", "congestion", "safety")}
                                               for n, name in queued_bends.items()})

    p8 = ["{} seed {}: {}".format(n, s, p) for (n, s), k in saturated.items() for p in saturated_problems(plans[n], results[k])]
    p8 += overlap_problems(by_label([*saturated.values(), *overloaded.values()]))
    proofs["P8"] = checked("P8", p8, saturated.values(), seconds=SATURATED_S, runs={
        "{} seed {}".format(n, s): dict(
            results[k]["safety"], prototype=n, seed=s, flow_veh_h=results[k]["flow_veh_h"], links_without_traffic=sorted(
                {str(link) for link in plans[n].turns()} - set(results[k]["flow_veh_h"])))
        for (n, s), k in saturated.items()})

    proofs["P9"] = discharge_proof(
        {n: plans[n] for n in mg.PROTOTYPES}, {n: of(names) for n, names in discharge.items()},
        {n: of(k) for n, k in entry.items()}, {n: of(k) for n, k in mixed.items()},
        straight_road_without_junction_veh_s={c: discharge_rates(of(names))["road"] for c, names in roads.items()},
        operational_veh_h={n: {link: round(hourly(of(names), lambda k, link=link: k == link), 1)
                               for link in map(str, plans[n].link_ids("J"))} for n, names in mixed.items()})
    p9_runs = by_label(k for group in (discharge, mixed, entry, roads) for names in group.values() for k in names)
    proofs["P9"].update(safety=safety_totals("P9", p9_runs), problems=proofs["P9"]["problems"] + safety_problems("P9", p9_runs))
    proofs["P9"]["pass"] = not proofs["P9"]["problems"]

    shares, p10 = {}, []
    for kind, names in fan_out.items():
        plan, site = plans[kind + "-downstream"], results[names[0]]["site"]
        shares[kind] = receiving_shares(plan, site, of(names))
        p10 += ["{}: {}".format(kind, p) for p in receiving_problems(shares[kind], receiving_vehicles(plan, site, of(names)))]
    proofs["P10"] = checked(
        "P10", p10, [k for names in fan_out.values() for k in names], shares=shares,
        sites={kind: "{} of {}".format(results[names[0]]["site"], mg.downstream_site(kind)[0].name)
               for kind, names in fan_out.items()},
        lanes_at_the_next_junction={kind: dict(sum((Counter(r["lanes_at_the_next_junction"]) for r in of(names)), Counter()))
                                    for kind, names in fan_out.items()},
        lanes_never_needed={plan.name: [str(k) for k in mg.unneeded_fan_out_lanes(plan)]
                            for plan in (mg.map_a_plan(), mg.map_b_plan())},
        saturated={kind: {"shares": receiving_shares(plans[kind + "-downstream"], results[k]["site"], [results[k]]),
                          "entered_veh_h": results[k]["counts"], "safety": results[k]["safety"]}
                   for kind, k in overloaded.items()},
        shares_if_roads_end_behind_the_junction={
            n: receiving_shares(plans[n], "J", of(mixed[n])) for n in singles if kind_of[n] in mg.T_TYPES})

    p11, recovery = [], {}
    for n, (with_block, control) in blocked.items():
        recovery[n] = recovery_of(of(with_block), of(control))
        p11 += ["{}: {}".format(n, p) for p in recovery_problems(plans[tested[n][0]], tested[n][1], recovery[n])]
    proofs["P11"] = checked("P11", p11, [k for pair in blocked.values() for names in pair for k in names], recovery=recovery)
    proofs["P12"] = nyc_verdict({key: dict(results[name], effective_options=json.loads(
        (output_dir / "runs" / name / "provenance.json").read_text(encoding="utf-8"))["effective_options"])
        for key, name in nyc.items()})

    import libsumo
    report = {
        "stage": "MM-0.5", "pass": all_pass(proofs),
        "locked_intergreen_s": {kind: mg.YELLOW + seconds for kind, seconds in sorted(all_red_of.items())},
        "locked_greens_s": {kind: list((mg.GREENS_7S if seconds == 4 else mg.GREENS_6S)[mg.TEMPLATE_OF[kind]])
                            for kind, seconds in sorted(all_red_of.items())},
        "proofs": {p: proofs[p] for p in PROOFS}, "limits": LIMITS, "safety_criteria": SAFETY_CRITERIA,
        "seeds": {**SEEDS, "nyc_gate_ref": NYC_SEEDS},
        "nyc_load": NYC_LOAD, "nets_sha256": {n: sha256_path(path) for n, (path, _, _) in locked.items()},
        "netconvert_flags": mg.NETCONVERT_FLAGS, "sumo_version": SUMO_VERSION, "libsumo": Path(libsumo.__file__).name,
        "code_sha256": {name: sha256_path(REPO / "tools" / name) for name in (
            "multimap_geometry.py", "prototype_junctions.py", "multimap_runner.py", "multimap_provenance.py", "multimap_protocol.py")},
        "deviations": DEVIATIONS, "wall_seconds": round(time.perf_counter() - started, 1)}
    mp.write_atomic(output_dir / "prototype_report.json", (json.dumps(report, indent=1) + "\n").encode("utf-8"), output_root)
    mp.write_atomic(output_dir / "prototype_summary.md", summary(report).encode("utf-8"), output_root)
    return report


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
DEVIATIONS = (  # For the review of this stage. Everything that the plan leaves open or that differs from its words.
    "7 s templates: one second less in all four greens leaves 9 s in X2 and X3, below the minimum of 10 s. Here each "
    "of the four seconds comes from the green that is the longest at that moment. It matters for AxL (30, 12, 10, 10).",
    "Bends: 5 m of straight road in the middle and roads that end 1 m before the node. The two halves of a diverter are "
    "therefore about 11 m apart, not 6 m. Shorter pieces gave internal lanes of 0 to 0.3 m or directions off by over 1 degree.",
    "P4: some pairs that SUMO calls foes are not in conflict by the drawn lanes. They end side by side in two lanes of "
    "one road, 3.2 m apart, and never have green together. They are listed, not counted as errors.",
    "P6 and P11: T-junctions are tested with the next junctions around them and with routes that need the lane in question. "
    "Vehicles leave 60 m before the next junction, so queues there have no influence. The other junctions have no fan-out.",
    "P6: every pair of links is tested that follows directly in the program. Pairs with another phase in between have more "
    "time than the intergreen, and are checked by the solver only.",
    "P7: the free flow on the bends of the bypass is measured without its signals. The bypass with signals is reported as well.",
    "P8: SUMO warns about braking above 4.5 m/s2. Only braking above 4.6 m/s2 is an error, as in the plan. Teleports with a "
    "known cause do not decide P8, because the plan has no limit for them there. They are errors in all other proofs. On the "
    "isolated T-junctions, SUMO uses one lane of a fan-out only; saturated traffic on both is in the control runs of P11.",
    "Braking above 4.6 m/s2 decides P7 and P8, and is only reported for the others. P6 inserts vehicles in extreme states, and "
    "P11 puts an obstacle on the road.",
    "P8: two vehicles in a conflict zone are an error unless a full road behind the junction is proven to be the cause. The "
    "earlier rule allowed none, and the earlier confirmation run (mm05_prototypes_v2, seed 101102) failed it with one overlap "
    "that a review found to be spillback. The rule was changed after that, on seeds that were known by then, before "
    "mm05_prototypes_v3, and is the same since then. All other proofs still allow no overlap of any kind.",
    "T2-BY-west and T2-BY-east have their own greens, (34, 18, 20) and (22, 30, 20), not those of T2 (31, 14, 27). With the "
    "greens of T2, more lanes of green led into the bypass than out of it, and lane 1 of the bypass, which turns left at the "
    "east end, had only 14 s. Its queue grew back over the river into the junction at the other end. In BY-corridor-full, 6 "
    "of the 8 development seeds 101000 to 101007 then failed P8: one collision (101000), unexplained teleports (101000, 101003, "
    "101005) and overlaps that are not confirmed spillback (101001, 101003, 101006, 101007). The confirmation run "
    "mm05_prototypes_v3 (seed 101165) failed as well, with two such overlaps. The one overlap of mm05_prototypes_v2 (seed "
    "101102) was in the same net.",
    "The new greens were chosen because of these failures, with the seeds 101000 to 101007 and 101165. These seeds are therefore no "
    "evidence for them. P8 now has five seeds for BY-corridor-full (101166 to 101170) and one other seed for all other nets "
    "(101171). None of them was used in an earlier run. The other nets still have one seed each. The other proofs repeat "
    "the seeds of the earlier versions, also with the new greens.",
    "A vehicle can change lanes on the road behind a junction while its rear is still inside. Up to mm05_prototypes_v3 it stayed "
    "on its old link and was checked against the storage of its old lane. Now the storage is that of the lane where it is, and "
    "its link is the one from the same road into that lane. Where there is no such link, it keeps the link that it "
    "drove on for the conflict zones. The links at the stop line and the lanes counted in P10 and P11 are not affected.",
    "P10 and P11: vehicles are counted on the lane behind the junction, not at the stop line, because they can change lanes "
    "inside the junction. P10 uses the last link inside the junction, P11 the first lane seen behind it. P11 also uses the time there.",
    "P9: links through a bend have the direction \"straight\" and the limit of their road class. The number of seeds went from 5 "
    "to 20 before the confirmation run, because the mean of 5 seeds varies by about as much as the margin of class L.",
    "P10: during the development of the first version, the demand of this proof was changed twice on the same seeds. It has not "
    "been changed since. Its seeds and those of all proofs but P8 are those of mm05_prototypes_v2. Saturated roads to the next junction and roads that end "
    "behind the junction are reported, and decide nothing.",
    "P11: 20 seeds instead of 5, decided on the development seeds. At T2-BY-east, vehicles that turn left from the bypass "
    "sometimes leave the queue of lane 1 for lane 0, and then block lane 0 at the stop line until they can return. This also "
    "happens without an obstruction and with the earlier matrix. With 5 seeds, it moves the recovery ratio by about 0.10.",
    "P12: A0t and FR-len drive the same way on Fixed NYC, so there are fewer independent comparisons than runs.")


TITLES = {
    "P1": "Links, lanes and speed ceilings", "P2": "Turn directions", "P3": "Signal indices and offset sign",
    "P4": "Conflict classes against SUMO's foes", "P5": "Distance of opposing left turns", "P6": "Clearance",
    "P7": "Drawn geometry and bends", "P8": "One hour of saturated traffic", "P9": "Discharge and capacity",
    "P10": "Use of the receiving lanes", "P11": "Obstruction and recovery", "P12": "NYC runs with and without the audit options"}


def _table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> List[str]:
    return ["| {} |".format(" | ".join(map(str, row))) for row in (head, ["---"] * len(head), *rows)] + [""]


def _overlap_table(safety: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """The totals of the classes and every overlap, from the ``safety`` of some simulations. Nothing is left out."""
    total = {k: sum(s[k] for s in safety.values()) for k in ("conflict_zone_overlaps", *_OVERLAPS)}
    lines = ["Vehicle pairs, counted once per second: {} in all, {} confirmed spillback, {} free downstream, {} unclassified.".format(
        *total.values()), ""]
    rows = [(name, *row) for name, s in safety.items() for row in describe_overlaps(s["overlaps"])]
    return lines + (_table(("Prototype", "Seconds", "Clearing, entering", "Links", "Class", "Evidence"), rows) if rows else [])


def summary(report: Mapping[str, Any]) -> str:
    proofs = report["proofs"]
    lines = ["# MM-0.5 junction prototypes: {}".format("all proofs pass" if report["pass"] else "NOT all proofs pass"), ""]
    lines += _table(("Proof", "Subject", "Result", "Problems"), [
        (p, TITLES[p], "pass" if proofs[p]["pass"] else "**FAIL**", len(proofs[p]["problems"])) for p in PROOFS])
    for p in PROOFS:
        if proofs[p]["problems"]:
            lines += ["## Problems of {}".format(p), ""] + ["- " + text for text in proofs[p]["problems"][:40]]
            hidden = len(proofs[p]["problems"]) - 40
            lines += ["- and {} more, see prototype_report.json".format(hidden)] * (hidden > 0) + [""]
    lines += ["## Locked intergreen", ""] + _table(("Junction type", "Intergreen (s)", "Greens (s)"), [
        (kind, seconds, ", ".join(map(str, report["locked_greens_s"][kind])))
        for kind, seconds in report["locked_intergreen_s"].items()])
    lines += ["## Clearance (P6)", "", "Seconds from the start of yellow until the slowest vehicle has left the conflict zone.", ""]
    lines += _table(("Prototype", "Intergreen", "Solver needs", "Simulated, normal and fast drivers", "Simulated, slow drivers",
                     "Pairs of links and drivers tested", "Result"), [
        (n, "{} s".format(a["available_s"]), a["needed_s"], a["slowest_s"]["normal_and_fast"], a["slowest_s"]["slow"],
         "{covered} of {required}".format(**a["coverage"]), "pass" if a["pass"] else "fail")
        for n, a in proofs["P6"]["verdicts"].items()])
    lines += ["With 6 s: {}.".format(", ".join(
        "{} would need {} s".format(*k) for k in proofs["P6"]["seconds_needed_where_6_are_too_short"].items())), ""]
    lines += ["## River crossings (P9)", "", "Vehicles per hour with the 90 s programs.", ""] + _table(
        ("Crossing", "Entry", "Exit", "Capacity"),
        [(n, c["entry_veh_h"], c["exit_veh_h"], c["capacity_veh_h"]) for n, c in proofs["P9"]["crossing_capacity"].items()])
    lines += ["## Slowest lanes (P9)", ""] + _table(("Prototype", "Straight (veh/s)", "Turning (veh/s)"), [
        (n, *(min(("{:.3f}".format(r) for m, r in rates.items() if r is not None and m.endswith(":s") == straight), default="-")
              for straight in (True, False))) for n, rates in proofs["P9"]["saturation_veh_s"].items()])
    lines += ["The same queue on a straight road without a junction: {}.".format(", ".join(
        "class {} ({} m/s) {:.3f} veh/s".format(c, mg.ROAD_CLASSES[c].speed, rate)
        for c, rate in proofs["P9"]["straight_road_without_junction_veh_s"].items())), ""]
    lines += ["## Lateral acceleration in the bends (P7)", "", "In m/s2, free flow, with SUMO's own spread of driver speeds.", ""]
    lines += _table(("Prototype", "Passages in free flow", "Of all", "At the posted speed", "Median", "P95", "Max"), [
        (n, a["free_traversals"], a["traversals"], *("-" if a[k] is None else "{:.2f}".format(a[k])
                                                     for k in ("nominal_at_posted_speed", "median", "p95", "max")))
        for n, a in proofs["P7"]["lateral_acceleration_mps2"].items()])
    lines += ["With signals, {}: {:.0%} of the samples are below half of the posted speed.".format(
        n, c["congestion"]["share_below_half_speed"]) for n, c in proofs["P7"]["corridor_with_signals"].items()] + [""]
    extra = sum(map(len, proofs["P4"]["side_by_side_sumo_foes"].values()))
    p10 = proofs["P10"]
    lines += ["## Receiving lanes (P10)", "", "Smallest share of a lane, of all lanes that fan out and all roads behind the "
              "junction. Only the first column decides.", ""]
    lines += _table(("Junction", "Light traffic to the next junction", "Saturated", "Teleports when saturated",
                     "Roads end behind the junction"), [
        (n, *("{:.1%}".format(min(s for lanes in groups.values() for s in lanes.values()))
              for groups in (found, p10["saturated"][n]["shares"])),
         sum(v for k, v in p10["saturated"][n]["safety"].items() if k.endswith("_teleports")),
         "{:.1%}".format(min(s for lanes in p10["shares_if_roads_end_behind_the_junction"][n].values() for s in lanes.values())))
        for n, found in p10["shares"].items()])
    lines += ["### Two vehicles in a conflict zone when the roads are saturated", "",
              "These runs decide nothing. The classes are those of P8, where only confirmed spillback is allowed.", ""]
    lines += _overlap_table({n: found["safety"] for n, found in p10["saturated"].items()})
    lines += ["Fan-out links into a lane that no vehicle needs, because a lane to its right leads to the same roads:", ""]
    lines += ["- {}: {}".format(name, ", ".join(found) or "none") for name, found in p10["lanes_never_needed"].items()] + [""]
    lines += ["## Obstruction and recovery (P11)", "", "The weakest receiving lane of each junction. Vehicles of the control runs, "
              "all seeds together.", ""]
    lines += _table(("Prototype", "Recovery of the road", "Fewest on a lane during the obstruction", "Fewest on a lane after it"), [
        (n, "-" if any(r["ratio"] is None for r in lanes.values()) else "{:.1%}".format(min(r["ratio"] for r in lanes.values())),
         *(min(r[w + "_lane"]["control"] for r in lanes.values()) for w in ("obstruction", "recovery")))
        for n, lanes in proofs["P11"]["recovery"].items()])
    lines += ["## Safety counts", "", "Over all simulations of a proof. Counts with * must be zero there.", ""]
    lines += _table(("Proof", "Simulations", *(k.replace("_", " ") for k in SAFETY_COUNTS)), [
        (p, proofs[p]["safety"]["simulations"], *(
            "{}*".format(proofs[p]["safety"]["must_be_zero"][k]) if k in proofs[p]["safety"]["must_be_zero"]
            else proofs[p]["safety"]["reported_only"][k] for k in SAFETY_COUNTS)) for p in PROOFS if "safety" in proofs[p]])
    corridor = [str(r["seed"]) for r in proofs["P8"]["runs"].values() if r["prototype"] == BYPASS_CORRIDOR]
    lines += ["## Teleports and blocked junctions in the saturated hour (P8)", "",
              "\"Chosen lane full\": a vehicle waited 300 s for one lane of a fan-out while another lane had room.", ""]
    lines += ["{} hours were simulated, {} of them of {} with the seeds {}.".format(
        len(proofs["P8"]["runs"]), len(corridor), BYPASS_CORRIDOR, ", ".join(corridor)), ""]
    lines += _table(("Prototype", "Road full", "Chosen lane full", "Overlaps in a conflict zone", "Confirmed spillback",
                     "Free downstream", "Unclassified", "Braking of 4.5 to 4.6 m/s2"), [
        (n, r["road_full_teleports"], r["chosen_lane_full_teleports"], r["conflict_zone_overlaps"],
         *(r[k] for k in _OVERLAPS), r["marginal_braking"])
        for n, r in proofs["P8"]["runs"].items() if r["road_full_teleports"] or r["chosen_lane_full_teleports"]
        or r["conflict_zone_overlaps"] or r["marginal_braking"]])
    lines += ["### Two vehicles in a conflict zone in the saturated hour", ""] + _overlap_table(proofs["P8"]["runs"])
    lines += ["## Deviations and open choices", ""] + ["- " + text for text in report["deviations"]]
    lines += ["- The prototypes have {} of the listed foe pairs that end side by side.".format(extra), ""]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", help="new directory inside runs_multimap/")
    mode.add_argument("--worker", nargs=2, metavar=("JOB", "RUN_DIR"), help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.worker:
        run_worker(json.loads(args.worker[0]), args.worker[1])
        return 0
    try:
        report = run_stage(args.output_dir, args.workers)
    except (mp.MultimapContainmentError, FileExistsError, ValueError) as error:
        print("ERROR", error, file=sys.stderr)
        return 2
    for p in PROOFS:
        print("{:4s} {:45s} {}".format(p, TITLES[p], "pass" if report["proofs"][p]["pass"] else "FAIL"))
        for text in report["proofs"][p]["problems"][:5]:
            print("       " + text)
    print("{} in {:.0f} s, report in {}".format("PASS" if report["pass"] else "FAIL", report["wall_seconds"], args.output_dir))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
