"""Static gate S1 to S29 for the two maps of the multi-map study (Phase 1 Plan v3, section 5.1).

    .venv/bin/python -B tools/audit_multimap.py --net <net> --map A --offsets <offsets.json> --json <report.json>

Everything is read from the net file and compared with the design tables of ``tools/multimap_geometry.py`` and with
the totals below. The net is never changed. A check that cannot be evaluated, for example because a removed link
makes the junction tables inconsistent, counts as failed. Without the offsets file or without duarouter, the audit is
incomplete, which is never a pass.

Exit codes: 0 if S1 to S29 pass, 1 if one of them fails or is incomplete, 2 for bad arguments, inputs or output paths.
"""

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True  # Before the imports below: some .pyc files are tracked by git.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.demand_manifest import STRATA, STRATUM_L_1F, STRATUM_L_2F, STRATUM_M, STRATUM_X, classify_destinations, load_net  # noqa: E402
from tools import audit_map as am  # noqa: E402
from tools import multimap_geometry as mg  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools.build_fixed_nyc_map import (  # noqa: E402
    BuildError, InputError, find_binary, fsync_directory, json_bytes, prepare_environment, sha256_bytes, sumo_env,
    tool_messages)
from tools.multimap_protocol import MULTIMAP_ROOT  # noqa: E402


class Expected(NamedTuple):
    """Totals of a map (plan, section 3.4, with the eight links of T2-BY-east from Checkpoint 1)."""
    edges: int
    lanes: int
    nodes: int
    signals: int
    movements: int
    links: int
    strata: Mapping[str, int]
    left_only: int


EXPECTED: Dict[str, Expected] = {
    "arterial_grid": Expected(168, 336, 53, 41, 396, 496, {STRATUM_M: 120, STRATUM_L_2F: 32, STRATUM_L_1F: 16}, 12),
    "river_bridges": Expected(134, 266, 44, 32, 300, 385, {STRATUM_M: 104, STRATUM_L_2F: 22, STRATUM_L_1F: 8}, 18)}
PLANS: Dict[str, Callable[[], mg.NetPlan]] = {"A": mg.map_a_plan, "B": mg.map_b_plan}

MIN_EDGE_M, MAX_SHIFTS, MIN_STRATUM = 120.0, 2, 8
POSITION_TOLERANCE_M = 0.02  # The net has two decimals.
# Speeds of the maps are from 6.51 to 13.89 m/s. The clearance solver moves vehicles in steps of 1 s, so with a speed near
# zero it would not end.
MIN_SPEED, MAX_SPEED = 1.0, 50.0
TRIPS_PER_DESTINATION = 2
DIRECTIONS = ("r", "s", "l")  # From the right to the left.
CHECK_IDS = tuple("S{}".format(n) for n in range(1, 30))


def map_plan(key: str, offsets: Mapping[str, int] = {}) -> mg.NetPlan:
    """The plan of map A or B with the signal programs of Checkpoint 1."""
    return mg.with_signals(PLANS[key](), mg.LOCKED_ALL_RED, offsets=offsets)


def offset_values(table: Mapping[str, Any]) -> Dict[str, int]:
    """Signal -> offset, from the published offsets file or from a plain mapping."""
    rows = table.get("signals", table)
    return {name: row["offset"] if isinstance(row, Mapping) else row for name, row in rows.items()}


# --------------------------------------------------------------------------
# The net as it is written
# --------------------------------------------------------------------------
class RawLink(NamedTuple):
    from_edge: str
    from_lane: int
    to_edge: str
    to_lane: int
    direction: str
    attributes: Mapping[str, str]

    @property
    def id(self) -> mg.LinkId:
        return mg.LinkId(*self[:4])


def duplicate_ids(root: ET.Element) -> List[str]:
    """IDs that occur more than once. In a lookup by ID, one of the elements would hide the others."""
    found = []
    for tag in ("junction", "edge", "lane", "tlLogic"):
        counts = Counter(str(element.get("id")) for element in root.iter(tag))
        found += ["{} {} is defined {} times".format(tag, name, n) for name, n in sorted(counts.items()) if n > 1]
    return found


def circular_internal_lanes(connections: Iterable[ET.Element]) -> List[str]:
    """Internal lanes from which ``via`` leads around in a circle. ``mg.BuiltNet`` would follow them forever."""
    after: Dict[str, Set[str]] = defaultdict(set)
    for c in connections:
        if c.get("from").startswith(":") and c.get("via"):
            after["{}_{}".format(c.get("from"), c.get("fromLane"))].add(c.get("via"))
    while True:  # Take away the lanes that come to an end. Those in a circle, or on the way to one, are left.
        ended = [lane for lane, following in after.items() if following.isdisjoint(after)]
        if not ended:
            return ["{} leads to {}, and from there around in a circle".format(lane, ", ".join(sorted(following)))
                    for lane, following in sorted(after.items())]
        for lane in ended:
            del after[lane]


def usable_speed(speed: float) -> bool:
    return math.isfinite(speed) and MIN_SPEED <= speed <= MAX_SPEED


def _may(classes: Optional[str]) -> bool:
    """If passenger cars are in a list of vehicle classes. No attribute: everyone is. SUMO refuses an empty one."""
    return classes is None or not {"passenger", "all"}.isdisjoint(classes.split())


class RawNet:
    """Edges, links and signals, without the consistency that ``mg.BuiltNet`` needs."""

    def __init__(self, data: bytes):
        root = ET.fromstring(data)
        self.edges: Dict[str, ET.Element] = {}
        self.internal_lanes: List[ET.Element] = []
        self.other_edges: List[str] = []
        for edge in root.iter("edge"):
            function = edge.get("function", "normal")
            if function == "normal":
                self.edges[edge.get("id")] = edge
            elif function == "internal":
                self.internal_lanes += edge.iter("lane")
            else:
                self.other_edges.append(edge.get("id"))
        self.lanes = {name: edge.findall("lane") for name, edge in self.edges.items()}
        self.connections = list(root.iter("connection"))
        self.links = [RawLink(c.get("from"), int(c.get("fromLane")), c.get("to"), int(c.get("toLane")), c.get("dir"), c.attrib)
                      for c in self.connections if not c.get("from").startswith(":")]
        self.junctions = {j.get("id"): j for j in root.iter("junction") if j.get("type") != "internal"}
        self.logics = root.findall("tlLogic")
        self.exits: Dict[Tuple[str, int], List[RawLink]] = defaultdict(list)
        self.feeders: Dict[Tuple[str, int], List[RawLink]] = defaultdict(list)
        self.successors: Dict[str, Set[str]] = {name: set() for name in self.edges}
        for link in self.links:
            self.exits[link.from_edge, link.from_lane].append(link)
            self.feeders[link.to_edge, link.to_lane].append(link)
            self.successors[link.from_edge].add(link.to_edge)

    def lane_keys(self) -> List[Tuple[str, int]]:
        return [(name, int(lane.get("index"))) for name, lanes in self.lanes.items() for lane in lanes]

    def lanes_towards(self, edge: str) -> Dict[str, Set[int]]:
        """Next edge -> lanes of ``edge`` that lead there."""
        found: Dict[str, Set[int]] = defaultdict(set)
        for lane in self.lanes[edge]:
            for link in self.exits.get((edge, int(lane.get("index"))), ()):
                found[link.to_edge].add(link.from_lane)
        return found

    def lane_changes(self, edge: str) -> Dict[int, Set[int]]:
        """Lane -> neighbours that a passenger car may change to."""
        lanes = {int(lane.get("index")): lane for lane in self.lanes[edge]}
        is_open = {n: _may(k.get("allow")) and (k.get("disallow") is None or not _may(k.get("disallow"))) for n, k in lanes.items()}
        return {n: {n + step for step, attribute in ((1, "changeLeft"), (-1, "changeRight"))
                    if is_open.get(n + step) and _may(lane.get(attribute))} for n, lane in lanes.items()}

    def lane_distances(self, edge: str, lane: int) -> Dict[int, int]:
        """Lanes that a passenger car can reach from this one -> lane changes it needs."""
        changes, found, open_lanes = self.lane_changes(edge), {lane: 0}, [lane]
        for at in open_lanes:  # Grows while it is read: a breadth-first search.
            for to in sorted(changes.get(at, ())):
                if to not in found:
                    found[to] = found[at] + 1
                    open_lanes.append(to)
        return found

    def phases(self, logic: ET.Element) -> List[Tuple[float, str]]:
        return [(float(p.get("duration")), p.get("state")) for p in logic.findall("phase")]


class Context:
    """The inputs of all checks. Each view of the net is made once, when the first check needs it."""

    def __init__(self, net_path, plan: mg.NetPlan, offsets: Optional[Mapping[str, int]], duarouter: bool, tmp_root):
        self.path, self.plan, self.offsets = Path(net_path), plan, offsets
        self.duarouter, self.tmp_root = duarouter, Path(tmp_root)
        self.data = self.path.read_bytes()
        self.expected = EXPECTED[plan.name]

    @cached_property
    def duplicates(self) -> List[str]:
        return duplicate_ids(ET.fromstring(self.data))

    @cached_property
    def raw(self) -> RawNet:
        return RawNet(self.data)

    @cached_property
    def circles(self) -> List[str]:
        return circular_internal_lanes(self.raw.connections)

    @cached_property
    def built(self) -> mg.BuiltNet:
        if self.circles:
            raise BuildError("; ".join(self.circles))
        return mg.BuiltNet(self.data)

    @cached_property
    def sumo_net(self):
        return load_net(self.path)

    @cached_property
    def signals(self) -> Dict[str, Any]:
        return am.audit_signals(self.sumo_net)

    @cached_property
    def pairs(self) -> List[mg.LinkPair]:
        return [p for name in sorted(self.plan.sites) for p in mg.classify_junction_conflicts(self.built, name)]

    @cached_property
    def planned_successors(self) -> Dict[str, Set[str]]:
        found: Dict[str, Set[str]] = defaultdict(set)
        for link in self.plan.turns():
            found[link.from_edge].add(link.to_edge)
        return found

    @cached_property
    def destinations(self) -> Dict[str, Any]:
        return classify_destinations(self.sumo_net)


Outcome = Tuple[List[str], Any]  # Problems and details. No problems: passed.


def _differences(what: str, found: Iterable, expected: Iterable) -> List[str]:
    found, expected = set(found), set(expected)
    return ["missing {} {}".format(what, k) for k in sorted(expected - found)] + [
        "unexpected {} {}".format(what, k) for k in sorted(found - expected)]


# --------------------------------------------------------------------------
# Lanes, links and roads
# --------------------------------------------------------------------------
def s1_no_exit(ctx: Context) -> Outcome:
    problems = ["{}_{} has no exit".format(*key) for key in ctx.raw.lane_keys() if not ctx.raw.exits.get(key)]
    problems += ["{} has no exit".format(name) for name, following in ctx.raw.successors.items() if not following]
    dead = am.find_dead_lanes(ctx.sumo_net)
    problems += ["passenger lanes {} of {} have no exit".format(lanes, name) for name, lanes in sorted(dead.items())]
    return problems, {"lanes": len(ctx.raw.lane_keys())}


def s2_no_feeder(ctx: Context) -> Outcome:
    return ["{}_{} has no feeder".format(*key) for key in ctx.raw.lane_keys() if not ctx.raw.feeders.get(key)], None


def s3_merges(ctx: Context) -> Outcome:
    sources = defaultdict(set)
    for link in ctx.raw.links:
        sources[link.from_edge, link.to_edge, link.to_lane].add(link.from_lane)
    return ["lanes {} of {} merge in {}_{}".format(sorted(lanes), *key) for key, lanes in sorted(sources.items())
            if len(lanes) > 1], None


def s4_left_only(ctx: Context) -> Outcome:
    exits = {key: {k.direction for k in links} for key, links in ctx.raw.exits.items()}
    found = {k.id for k in ctx.raw.links if k.direction == "s" and exits.get((k.to_edge, k.to_lane)) == {"l"}}
    problems = _differences("left-only landing", found, mg.left_only_landings(ctx.plan))
    if len(found) != ctx.expected.left_only:
        problems.append("{} left-only landings, expected {}".format(len(found), ctx.expected.left_only))
    return problems, {"count": len(found), "landings": sorted(map(str, found))}


def s5_road_class(ctx: Context) -> Outcome:
    problems = _differences("edge", ctx.raw.edges, ctx.plan.edges)
    problems += ["{} is neither a road nor internal".format(name) for name in ctx.raw.other_edges]
    for name, edge in ctx.plan.edges.items():
        if name in ctx.raw.edges:
            ends = ctx.raw.edges[name].get("from"), ctx.raw.edges[name].get("to")
            if ends != (edge.from_site, edge.to_site):
                problems.append("{} goes from {} to {}, expected {} to {}".format(name, *ends, edge.from_site, edge.to_site))
        road = mg.ROAD_CLASSES[edge.road_class]
        lanes = ctx.raw.lanes.get(name, ())
        found = [(float(k.get("speed")), float(k.get("width", mg.LANE_WIDTH))) for k in lanes]
        if found != [(road.speed, mg.LANE_WIDTH)] * road.lanes:
            problems.append("{} has the lanes (speed, width) {}, class {} has {} at {} m/s".format(
                name, found, edge.road_class, road.lanes, road.speed))
        problems += ["{} is not open to all vehicles".format(k.get("id")) for k in lanes if k.get("allow") or k.get("disallow")]
    return problems, dict(sorted(Counter(e.road_class for e in ctx.plan.edges.values()).items()))


def s6_reverse_edge(ctx: Context) -> Outcome:
    def road(name):
        planned = ctx.plan.edges.get(name)
        return planned and planned.road_class, [k.get("speed") for k in ctx.raw.lanes[name]]
    by_ends = defaultdict(list)
    for name, edge in ctx.raw.edges.items():
        by_ends[edge.get("from"), edge.get("to")].append(name)
    problems = []
    for (a, b), names in sorted(by_ends.items()):
        back = by_ends.get((b, a), [])
        if len(names) != 1 or len(back) != 1:
            problems.append("{} edges from {} to {}, {} back".format(len(names), a, b, len(back)))
        elif road(names[0]) != road(back[0]):
            problems.append("{} and {} differ in class or speed".format(names[0], back[0]))
    return problems, {"two_way_roads": len(by_ends) // 2}


def s7_links(ctx: Context) -> Outcome:
    turns, found = ctx.plan.turns(), Counter(k.id for k in ctx.raw.links)
    problems = _differences("link", found, turns) + ["{} is listed {} times".format(k, n) for k, n in found.items() if n > 1]
    problems += ["{} has direction {!r}, expected {!r}".format(k.id, k.direction, turns[k.id])
                 for k in ctx.raw.links if k.id in turns and k.direction != turns[k.id]]
    totals = net_totals(ctx.raw)
    problems += ["{} {}, expected {}".format(n, name, getattr(ctx.expected, name)) for name, n in totals.items()
                 if n != getattr(ctx.expected, name)]
    return problems, totals


def net_totals(raw: RawNet) -> Dict[str, int]:
    return {"edges": len(raw.edges), "lanes": len(raw.lane_keys()), "nodes": len(raw.junctions), "signals": len(raw.logics),
            "movements": len({(k.from_edge, k.to_edge) for k in raw.links}), "links": len(raw.links)}


def s8_directions(ctx: Context) -> Outcome:
    targets = defaultdict(set)
    for link in ctx.raw.links:
        targets[link.from_edge, link.direction].add(link.to_edge)
    problems = ["{} has {} targets in direction {}: {}".format(edge, len(to), way, sorted(to))
                for (edge, way), to in targets.items() if len(to) > 1]
    problems += ["{} has direction {!r}".format(k.id, k.direction) for k in ctx.raw.links if k.direction not in DIRECTIONS]
    return problems, dict(sorted(Counter(str(k.direction) for k in ctx.raw.links).items()))


def s9_uturns(ctx: Context) -> Outcome:
    ends = {name: (e.get("from"), e.get("to")) for name, e in ctx.raw.edges.items()}
    problems = ["{} is a U-turn".format(k.id) for k in ctx.raw.links
                if k.direction == am.U_TURN or ends[k.from_edge] == ends[k.to_edge][::-1]]
    neighbours = defaultdict(lambda: (set(), set()))
    for a, b in ends.values():
        neighbours[a][1].add(b)
        neighbours[b][0].add(a)
    for name, junction in ctx.raw.junctions.items():
        before, after = neighbours[name]
        if junction.get("type") == "dead_end" or not before or not after or len(before | after) < 2:
            problems.append("{} is a dead end".format(name))
    return problems, None


def s10_short_edges(ctx: Context) -> Outcome:
    lengths = {k.get("id"): (float(k.get("length")), mg.polyline_length(mg._points(k.get("shape"))))
               for lanes in ctx.raw.lanes.values() for k in lanes}
    # SUMO has one length for all lanes of a curved road, so the inner lane is drawn a few metres shorter.
    problems = ["{} has {:.2f} m, drawn {:.2f} m".format(name, declared, drawn)
                for name, (declared, drawn) in lengths.items() if min(declared, drawn) < MIN_EDGE_M]
    return problems, {"shortest_m": round(min(d for d, _ in lengths.values()), 2),
                      "shortest_drawn_m": round(min(d for _, d in lengths.values()), 2)}


def s11_lengths(ctx: Context) -> Outcome:
    report = mg.length_report(ctx.plan, ctx.built)
    return report["problems"], {k: round(v, 3) for k, v in report["worst_m"].items()}


def lane_change_problems(raw: RawNet) -> List[str]:
    """No lane of these maps may keep a passenger car from its neighbour."""
    return ["{}_{} does not let passenger cars change to lane {}".format(edge, lane, lane + step)
            for edge, lanes in raw.lanes.items() for lane, to in raw.lane_changes(edge).items()
            for step in (1, -1) if 0 <= lane + step < len(lanes) and lane + step not in to]


def _nearest(raw: RawNet, edge: str, lane: int, lanes: Iterable[int]) -> Tuple[Optional[int], Set[int]]:
    """Fewest lane changes to one of ``lanes``, and those that need no more. None if none can be reached."""
    found = raw.lane_distances(edge, lane)
    fewest = min((found[k] for k in lanes if k in found), default=None)
    return fewest, {k for k in lanes if fewest is not None and found.get(k) == fewest}


def _shifts(raw: RawNet, edge: str, lane: int) -> Dict[str, Optional[int]]:
    """Next edge -> lane changes that a passenger car on this lane needs to get there. None: it cannot."""
    return {to: _nearest(raw, edge, lane, lanes)[0] for to, lanes in raw.lanes_towards(edge).items()}


def s12_shifts(ctx: Context) -> Outcome:
    worst, problems = Counter(), lane_change_problems(ctx.raw)
    for edge, lane in sorted({(k.to_edge, k.to_lane) for k in ctx.raw.links}):
        for to, shift in _shifts(ctx.raw, edge, lane).items():
            if shift is None:
                problems.append("{}_{} cannot change lanes to get to {}".format(edge, lane, to))
                continue
            worst[shift] += 1
            if shift > MAX_SHIFTS:
                problems.append("{}_{} needs {} lane changes to {}".format(edge, lane, shift, to))
    return problems, {"pairs_by_shifts": {str(k): n for k, n in sorted(worst.items())}}


# --------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------
def s13_conflicts(ctx: Context) -> Outcome:
    problems = mg.conflict_problems(ctx.pairs) + mg.opposing_left_problems(ctx.pairs)
    problems += ["{}: links with priority green at the same time (phase, link, link): {}".format(name, found)
                 for name, found in ctx.signals["conflicting_greens"].items()]
    lefts = [p.distance for p in ctx.pairs if p.opposing_lefts and p.green_together]
    return problems, {
        "pairs_by_class": dict(sorted(Counter(p.conflict for p in ctx.pairs).items())),
        "side_by_side_foes_never_green_together": len(mg.side_by_side_foes(ctx.pairs)),
        "smallest_opposing_left_distance_m": round(min(lefts), 2) if lefts else None}


def s14_signal_links(ctx: Context) -> Outcome:
    problems = ["{} of {}: {}".format(kind, name, found) for kind in (
        "unused_links", "unserved_green_phases", "never_green", "missing_links", "single_approach_all_red")
        for name, found in ctx.signals[kind].items()]
    indices = {link: (name, index) for name in ctx.plan.programs for index, link in enumerate(ctx.plan.link_ids(name))}
    for link in ctx.raw.links:
        found = (link.attributes.get("tl"), link.attributes.get("linkIndex"))
        name, index = indices.get(link.id, (None, None))
        if found != (name, None if index is None else str(index)):
            problems.append("{} has the signal {}, expected {} of {}".format(link.id, found, index, name))
    for logic in ctx.raw.logics:
        for n, (_, state) in enumerate(ctx.raw.phases(logic)):
            wrong = sorted(set(state) - set("Gyr"))
            if wrong:
                problems.append("{} phase {} has the signals {}: {}".format(logic.get("id"), n, wrong, state))
    return problems, None


def successor_problems(raw: RawNet) -> List[str]:
    """S15 to S18 read the phases in the order of the file. ``next`` makes SUMO take another one, and then none of them
    computes anything."""
    problems = []
    for logic in raw.logics:
        phases = logic.findall("phase")
        for n, phase in enumerate(phases):
            following, wanted = phase.get("next"), (n + 1) % len(phases)
            if following is not None and following.split() != [str(wanted)]:
                problems.append("{} phase {} has the successor {!r}, expected {}".format(logic.get("id"), n, following, wanted))
    return problems


def _after_green(phases: Sequence[Tuple[float, str]], link: int) -> List[float]:
    """Seconds of yellow that follow directly on each green of a link."""
    found = []
    for n, (_, state) in enumerate(phases):
        k = (n + 1) % len(phases)
        if state[link] not in "Gg" or phases[k][1][link] in "Gg":
            continue
        yellow = 0.0
        while phases[k][1][link] == "y":
            yellow, k = yellow + phases[k][0], (k + 1) % len(phases)
        found.append(yellow)
    return found


def s15_yellow(ctx: Context) -> Outcome:
    problems, shortest = successor_problems(ctx.raw), math.inf
    if problems:
        return problems, None
    for logic in ctx.raw.logics:
        phases = ctx.raw.phases(logic)
        for link in range(len(phases[0][1])):
            for yellow in _after_green(phases, link):
                shortest = min(shortest, yellow)
                if yellow < mg.YELLOW:
                    problems.append("{} link {} has {} s of yellow".format(logic.get("id"), link, yellow))
    return problems, {"shortest_yellow_s": shortest if math.isfinite(shortest) else None}


def s16_clearance(ctx: Context) -> Outcome:
    problems, by_kind = successor_problems(ctx.raw) + ctx.circles, {}
    if problems:
        return problems, None
    # Every lane of the net, because a link may lead over any of them. The solver may not end with such a speed.
    malformed = ["{} has the speed {} and the length {}, so clearance was not computed".format(k.id, k.speed, k.length)
                 for k in ctx.built.lanes.values() if not usable_speed(k.speed) or not math.isfinite(k.length) or k.length <= 0]
    if malformed:
        return malformed, None
    for name, site in ctx.plan.sites.items():
        if not site.signalized:
            continue
        transitions = mg.check_discrete_clearance(ctx.built, name)
        problems += ["{}: {}".format(name, p) for p in mg.clearance_problems(transitions)]
        if not transitions:
            problems.append("{} has no change between conflicting links".format(name))
            continue
        row = by_kind.setdefault(site.kind, {"transitions": 0, "smallest_margin_s": math.inf})
        row["transitions"] += len(transitions)
        row["smallest_margin_s"] = min(row["smallest_margin_s"], *(t.available - t.needed for t in transitions))
    return problems, dict(sorted(by_kind.items()))


def s17_service(ctx: Context) -> Outcome:
    problems, approaches = successor_problems(ctx.raw), defaultdict(lambda: defaultdict(set))
    if problems:
        return problems, None
    for link in ctx.raw.links:
        if "tl" in link.attributes:
            approaches[link.attributes["tl"]][link.from_edge].add(int(link.attributes["linkIndex"]))
    for logic in ctx.raw.logics:
        name, phases = logic.get("id"), ctx.raw.phases(logic)
        site = ctx.plan.sites[name]
        expected = {e.id for e in ctx.plan.edges.values() if e.to_site == name}
        problems += _differences("approach of {}".format(name), approaches[name], expected)
        for edge, links in sorted(approaches[name].items()):
            if not any(state[k] == "G" for _, state in phases for k in links):
                problems.append("{} never serves {}".format(name, edge))
        # Without any green, there may only be the yellow and the all-red after a green.
        green = ["G" in state for _, state in phases]
        for n in range(len(phases)):
            if green[n] or not green[n - 1]:
                continue
            seconds, k = 0.0, n
            while not green[k]:
                seconds, k = seconds + phases[k][0], (k + 1) % len(phases)
            if "y" not in phases[n][1] or seconds > mg.YELLOW + mg.LOCKED_ALL_RED[site.kind]:
                problems.append("{} has no green for {} s from phase {} on".format(name, seconds, n))
        if not any(green):
            problems.append("{} never has green".format(name))
    return problems, None


def s18_cycle(ctx: Context) -> Outcome:
    problems = successor_problems(ctx.raw)
    if problems:
        return problems, None
    problems += _differences("signal", (k.get("id") for k in ctx.raw.logics), ctx.plan.programs)
    if ctx.offsets is not None:
        problems += _differences("signal in the offset table", ctx.offsets, ctx.plan.programs)
    for logic in ctx.raw.logics:
        name, phases, offset = logic.get("id"), ctx.raw.phases(logic), float(logic.get("offset"))
        cycle = sum(d for d, _ in phases)
        if cycle != mg.CYCLE:
            problems.append("{} has a cycle of {} s".format(name, cycle))
        if logic.get("type") != "static":
            problems.append("{} is not a fixed-time signal".format(name))
        if not offset.is_integer() or not 0 <= offset < mg.CYCLE:
            problems.append("{} has the offset {}".format(name, offset))
        if ctx.offsets is not None and offset != ctx.offsets.get(name):
            problems.append("{} has the offset {}, the table {}".format(name, offset, ctx.offsets.get(name)))
        planned = ctx.plan.programs.get(name)
        if planned and phases != [(float(d), s) for d, s in planned.phases]:
            problems.append("{} does not have the phases of template {}".format(name, planned.template))
    return problems, {"cycle_s": mg.CYCLE, "offsets_compared": ctx.offsets is not None}


# --------------------------------------------------------------------------
# Reachability, demand and loading
# --------------------------------------------------------------------------
def _reachable(start: str, following: Mapping[str, Iterable[str]]) -> Set[str]:
    seen, open_edges = {start}, [start]
    while open_edges:
        for edge in following[open_edges.pop()]:
            if edge not in seen:
                seen.add(edge)
                open_edges.append(edge)
    return seen


def s19_connected(ctx: Context) -> Outcome:
    """Every edge can reach the first one and be reached from it, over links open to passenger cars."""
    before = am.build_feeder_map(ctx.sumo_net)
    after: Dict[str, Set[str]] = {name: set() for name in before}
    for edge, feeders in before.items():
        for feeder in feeders:
            after[feeder].add(edge)
    first = min(before)
    problems = _differences("passenger edge", before, ctx.raw.edges)
    problems += ["{} cannot reach {}".format(k, first) for k in sorted(set(before) - _reachable(first, before))]
    problems += ["{} cannot be reached from {}".format(k, first) for k in sorted(set(before) - _reachable(first, after))]
    return problems, {"directed_od_pairs": len(before) * (len(before) - 1)}


def s20_no_x(ctx: Context) -> Outcome:
    return ["{} is in stratum X".format(k) for k, v in ctx.destinations.items() if v.stratum == STRATUM_X], None


def s21_strata(ctx: Context) -> Outcome:
    counts = Counter(v.stratum for v in ctx.destinations.values())
    problems = ["{} has {} destinations, expected {}".format(h, counts[h], n) for h, n in ctx.expected.strata.items() if counts[h] != n]
    problems += ["{} has fewer than {} destinations".format(h, MIN_STRATUM) for h in ctx.expected.strata if counts[h] < MIN_STRATUM]
    return problems, {h: counts[h] for h in STRATA}


def sample_trips(ctx: Context) -> List[Tuple[str, str]]:
    """``TRIPS_PER_DESTINATION`` trips to every destination, so every stratum is covered: from the farthest road, and
    from one in between."""
    middle = {name: mg._points(lanes[0].get("shape")).mean(0) for name, lanes in ctx.raw.lanes.items()}
    names, trips = sorted(ctx.destinations), []
    for n, to in enumerate(names):
        def far(name):
            return round(math.dist(middle[name], middle[to]), 3), name
        trips += [(max((k for k in names if k != to), key=far), to), (names[(n + len(names) // 3) % len(names)], to)]
    return trips


@contextlib.contextmanager
def temporary_directory(tmp_root, prefix: str):
    """Below ``tmp_root``, which inside the repository has to be in ``runs_multimap/``."""
    root = Path(tmp_root)
    mp.require_inside_multimap_root(root / "x", root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=root) as directory:
        yield Path(directory)


def _run_tool(name: str, arguments: Sequence[str], work: Path) -> List[str]:
    """Everything the tool says except its progress. Empty if it was successful."""
    result = subprocess.run([find_binary(name), *arguments], cwd=work, capture_output=True, text=True, env=sumo_env())
    messages = ["{}: {}".format(name, m) for m in tool_messages(result.stdout + "\n" + result.stderr)]
    return messages + ["{} returned {}".format(name, result.returncode)] * (result.returncode != 0)


def s22_loading(ctx: Context) -> Outcome:
    problems, trips, routed = [], sample_trips(ctx) if ctx.duarouter else [], Counter()
    with temporary_directory(ctx.tmp_root, "audit_") as work:
        (work / "net.net.xml").write_bytes(ctx.data)
        load = ["-n", "net.net.xml", "--no-step-log", "--end", "5"]
        problems += _run_tool("sumo", load, work)
        if trips:
            rows = "".join('<trip id="{}" depart="0" from="{}" to="{}"/>\n'.format(n, a, b) for n, (a, b) in enumerate(trips))
            (work / "trips.xml").write_text("<routes>\n{}</routes>\n".format(rows), encoding="utf-8")
            problems += _run_tool("duarouter", ["-n", "net.net.xml", "-r", "trips.xml", "-o", "routes.xml", "--no-step-log"], work)
            if (work / "routes.xml").is_file():
                routes = {int(v.get("id")): v.find("route").get("edges").split()
                          for v in ET.parse(work / "routes.xml").getroot().iter("vehicle")}
                for n, (a, b) in enumerate(trips):
                    if n in routes and (routes[n][0], routes[n][-1]) == (a, b):
                        routed[ctx.destinations[b].stratum] += 1
                    else:
                        problems.append("no route from {} to {}".format(a, b))
                problems += _run_tool("sumo", [*load, "-r", "routes.xml"], work)
            else:
                problems.append("duarouter wrote no routes")
    if ctx.duarouter:
        wanted = {h: TRIPS_PER_DESTINATION * n for h, n in ctx.expected.strata.items()}
        problems += ["{} trips to stratum {} were routed, expected {}".format(routed[h], h, wanted.get(h, 0))
                     for h in sorted(set(wanted) | set(routed)) if routed[h] != wanted.get(h, 0)]
    return problems, {"trips": len(trips), "trips_by_stratum": dict(sorted(routed.items())), "duarouter": ctx.duarouter}


# --------------------------------------------------------------------------
# Inside the junctions
# --------------------------------------------------------------------------
def _number(text: Optional[str]) -> float:
    """NaN if it is missing or no number, which no comparison accepts."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def s23_internal_lanes(ctx: Context) -> Outcome:
    problems, lengths = list(ctx.circles), []
    for lane in ctx.raw.internal_lanes:
        speed, length = _number(lane.get("speed")), _number(lane.get("length"))
        if not math.isfinite(length) or length <= 0:
            problems.append("{} has the length {}".format(lane.get("id"), lane.get("length")))
        if not usable_speed(speed):
            problems.append("{} has the speed {}, allowed are {} to {} m/s".format(
                lane.get("id"), lane.get("speed"), MIN_SPEED, MAX_SPEED))
        lengths.append(length)
    if problems:
        return problems, {"internal_lanes": len(lengths)}
    return mg.internal_lane_problems(ctx.built), {"internal_lanes": len(lengths), "shortest_m": min(lengths)}


def s24_lane_order(ctx: Context) -> Outcome:
    """From the right to the left, the lanes of a road turn right, go straight, turn left. Links never cross."""
    problems = []
    for edge, lanes in ctx.raw.lanes.items():
        links = [k for n in range(len(lanes)) for k in ctx.raw.exits.get((edge, n), ())]
        for a in links:
            for b in links:
                if a.from_lane >= b.from_lane:
                    continue
                if DIRECTIONS.index(a.direction) > DIRECTIONS.index(b.direction):
                    problems.append("{} turns {!r} to the right of {} with {!r}".format(b.id, b.direction, a.id, a.direction))
                if a.to_edge == b.to_edge and a.to_lane > b.to_lane:
                    problems.append("{} crosses {}".format(a.id, b.id))
    return problems, None


def s25_two_junctions(ctx: Context) -> Outcome:
    """Whoever enters a road can take every next road, and from there every road behind it, with at most two lane
    changes on each."""
    problems, chains, most = lane_change_problems(ctx.raw), 0, 0
    for edge, lane in sorted({(k.to_edge, k.to_lane) for k in ctx.raw.links}):
        towards = ctx.raw.lanes_towards(edge)
        problems += ["{} does not lead to {}".format(edge, to) for to in sorted(ctx.planned_successors[edge] - set(towards))]
        for to, lanes in sorted(towards.items()):
            first, nearest = _nearest(ctx.raw, edge, lane, lanes)
            if first is None:
                problems.append("{}_{} cannot change lanes to get to {}".format(edge, lane, to))
                continue
            landings = {k.to_lane for n in nearest for k in ctx.raw.exits[edge, n] if k.to_edge == to}
            for landing in sorted(landings):
                every = _shifts(ctx.raw, to, landing)
                following = {end: second for end, second in every.items() if second is not None}
                problems += ["{}_{} via {}_{} cannot change lanes to get to {}".format(edge, lane, to, landing, end)
                             for end in every if end not in following]
                chains += len(following)
                most = max([most, first, *following.values()])
                if not every:
                    problems.append("{} ends behind {}_{}".format(to, edge, lane))
                problems += ["{}_{} via {}_{} to {}: {} and {} lane changes".format(edge, lane, to, landing, end, first, second)
                             for end, second in following.items() if max(first, second) > MAX_SHIFTS]
    return problems, {"chains": chains, "most_lane_changes_on_a_road": most}


def s26_keep_clear(ctx: Context) -> Outcome:
    def off(element):
        return element.get("keepClear", "1").lower() not in ("1", "true")
    problems = ["{}_{}->{} has keepClear off".format(c.get("from"), c.get("fromLane"), c.get("to")) for c in ctx.raw.connections if off(c)]
    return problems + ["{} has keepClear off".format(name) for name, j in ctx.raw.junctions.items() if off(j)], None


def s27_bends(ctx: Context) -> Outcome:
    report, gap = mg.tangent_report(ctx.plan, ctx.built), mg.diverter_gap(ctx.plan, ctx.built)
    problems = list(report["problems"])
    if gap is None or gap < mg.DIVERTER_GAP_M:
        problems.append("the roads of a diverter are {} m apart".format(gap))
    return problems, {"largest_mismatch_deg": round(report["worst_deg"], 3), "smallest_diverter_gap_m": gap and round(gap, 2)}


def s28_node_types(ctx: Context) -> Outcome:
    problems = _differences("node", ctx.raw.junctions, ctx.plan.sites)
    for name, junction in ctx.raw.junctions.items():
        site = ctx.plan.sites.get(name)
        expected = "traffic_light" if site and site.signalized else "priority"
        if junction.get("type") != expected:
            problems.append("{} has the type {}, expected {}".format(name, junction.get("type"), expected))
        if site:
            found, planned = (_number(junction.get("x")), _number(junction.get("y"))), mg.node_position(site)
            if not all(abs(a - b) <= POSITION_TOLERANCE_M for a, b in zip(found, planned)):
                problems.append("{} is at ({}, {}), expected ({:.2f}, {:.2f})".format(name, *found, *planned))
    return problems, dict(sorted(Counter(j.get("type") for j in ctx.raw.junctions.values()).items()))


def s29_swept_path(ctx: Context) -> Outcome:
    return mg.swept_path_problems(ctx.built), {"links": len(ctx.built.links), "tolerance_m": mg.SWEPT_TOLERANCE_M}


CHECKS: Dict[str, Tuple[str, Callable[[Context], Outcome]]] = {
    "S1": ("every lane has an exit", s1_no_exit),
    "S2": ("every lane has a feeder", s2_no_feeder),
    "S3": ("no two lanes of a movement merge", s3_merges),
    "S4": ("left-only landings as planned", s4_left_only),
    "S5": ("ends, lanes and speeds of every road", s5_road_class),
    "S6": ("every road has its reverse", s6_reverse_edge),
    "S7": ("links and totals as planned", s7_links),
    "S8": ("one target per direction, only r, s and l", s8_directions),
    "S9": ("no U-turns and dead ends", s9_uturns),
    "S10": ("no road below 120 m", s10_short_edges),
    "S11": ("declared and drawn lengths agree", s11_lengths),
    "S12": ("at most two lane changes to every movement", s12_shifts),
    "S13": ("no conflicting greens", s13_conflicts),
    "S14": ("signal links complete, no permissive green", s14_signal_links),
    "S15": ("at least 3 s of yellow after every green", s15_yellow),
    "S16": ("discrete clearance between all phases", s16_clearance),
    "S17": ("every approach served, no idle red", s17_service),
    "S18": ("90 s cycle, locked phases and offsets", s18_cycle),
    "S19": ("strongly connected", s19_connected),
    "S20": ("no destination in stratum X", s20_no_x),
    "S21": ("strata as planned", s21_strata),
    "S22": ("no message from SUMO and duarouter", s22_loading),
    "S23": ("internal lanes have a length and a valid speed", s23_internal_lanes),
    "S24": ("lanes ordered right, straight, left", s24_lane_order),
    "S25": ("reachability over two junctions", s25_two_junctions),
    "S26": ("keepClear is on everywhere", s26_keep_clear),
    "S27": ("bends without a kink, diverters apart", s27_bends),
    "S28": ("node types and positions, none unregulated", s28_node_types),
    "S29": ("vehicles stay on the road", s29_swept_path)}


def incomplete_reason(ctx: Context, check: str) -> Optional[str]:
    """Why a check cannot certify the net with the inputs of this run."""
    if check == "S18" and ctx.offsets is None:
        return "incomplete: without an offsets table, the offsets were not compared"
    if check == "S22" and not ctx.duarouter:
        return "incomplete: duarouter was not run"
    return None


def run_check(ctx: Context, check: str) -> Dict[str, Any]:
    title, function = CHECKS[check]
    try:
        # With duplicates, each view of the net could show another one of the elements, so no check means anything.
        problems, details = (["duplicate ID: " + k for k in ctx.duplicates], None) if ctx.duplicates else function(ctx)
    except Exception as error:  # A damaged net can break any view of it. That is a failure, never a pass.
        problems, details = ["could not be evaluated: {}: {}".format(type(error).__name__, error)], None
    reason = incomplete_reason(ctx, check)
    problems = problems + [reason] * (reason is not None)
    return {"title": title, "ok": not problems, "incomplete": reason is not None, "problems": problems, "details": details}


def audit_map(net_path, plan: mg.NetPlan, offsets_table: Optional[Mapping[str, Any]] = None, run_duarouter_check: bool = True,
              tmp_root=MULTIMAP_ROOT / "tmp", only: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """S1 to S29 as ``{"ok", "incomplete", "checks", "summary"}``. The result has no paths and times.

    ``plan`` has the design. Without signal programs, it gets those of Checkpoint 1. ``offsets_table`` is the content
    of the published offsets file, or signal -> offset. Without it, without ``run_duarouter_check``, or with ``only``
    some of the checks, the audit is a diagnosis: it is ``incomplete``, and ``ok`` is never true.
    """
    if plan.name not in EXPECTED:
        raise InputError("There are no expected totals for {!r}".format(plan.name))
    if not plan.programs:
        plan = mg.with_signals(plan, mg.LOCKED_ALL_RED)
    ctx = Context(net_path, plan, None if offsets_table is None else offset_values(offsets_table), run_duarouter_check, tmp_root)
    checks = {check: run_check(ctx, check) for check in (CHECK_IDS if only is None else only)}
    failed = [k for k, v in checks.items() if not v["ok"]]
    incomplete = tuple(checks) != CHECK_IDS or any(v["incomplete"] for v in checks.values())
    try:  # With duplicates, the totals would be those of a net without the hidden elements.
        totals = {"duplicate_ids": ctx.duplicates} if ctx.duplicates else net_totals(ctx.raw)
    except Exception as error:
        totals = {"error": str(error)}
    return {"ok": not incomplete and not failed, "incomplete": incomplete, "checks": checks,
            "summary": {"map": plan.name, "net_sha256": sha256_bytes(ctx.data), "passed": len(checks) - len(failed),
                        "total": len(checks), "failed": failed, **totals}}


def format_result(result: Mapping[str, Any]) -> str:
    lines = []
    for check, found in result["checks"].items():
        lines.append("{:4s} {}  {}".format(check, "pass" if found["ok"] else "FAIL", found["title"]))
        lines += ["       " + p for p in found["problems"][:10]]
        if len(found["problems"]) > 10:
            lines.append("       and {} more".format(len(found["problems"]) - 10))
    summary = result["summary"]
    lines.append("{}: {} of {} checks pass{}".format(
        summary["map"], summary["passed"], summary["total"], ". The audit is INCOMPLETE" if result["incomplete"] else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Report file
# --------------------------------------------------------------------------
def _in_repository(path: str) -> bool:
    return any(os.path.commonpath([root, path]) == root for root in {str(REPO), os.path.realpath(REPO)})


def report_destination(path, inputs: Iterable = ()) -> Path:
    """Where ``--json`` may write: in ``runs_multimap/``, or outside of the repository. Never over an input.

    No part of the path may be a symlink. ``abspath`` takes ``link/..`` away, but the system follows the link first, so
    the path is examined as it was given.
    """
    raw = os.path.join(os.getcwd(), os.fspath(path))
    absolute, real = os.path.abspath(raw), os.path.realpath(raw)
    for start in (raw, absolute):
        prefix = os.sep
        for part in start.split(os.sep):
            prefix = os.path.join(prefix, part)
            if os.path.islink(prefix):
                raise InputError("--json {} goes through the symlink {}".format(path, prefix))
    if absolute != real:
        raise InputError("--json {} leads to {}, not to {}".format(path, real, absolute))
    for given in inputs:
        if real == os.path.realpath(given) or (os.path.exists(real) and os.path.exists(given) and os.path.samefile(real, given)):
            raise InputError("--json {} would overwrite the input {}".format(path, given))
    if _in_repository(real):
        mp.require_inside_multimap_root(real)
    if os.path.exists(real) and not os.path.isfile(real):
        raise InputError("--json {} is not a regular file".format(path))
    if not os.path.isdir(os.path.dirname(real)):
        raise InputError("The directory of --json {} does not exist".format(path))
    return Path(real)


def write_report(path, data: bytes, inputs: Iterable = ()) -> None:
    """Replace the report in one step. Checks the path again, because the audit takes a while."""
    target = report_destination(path, inputs)
    if _in_repository(str(target)):
        mp.write_atomic(target, data)
        return
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".{}.".format(target.name), suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), 0o644)  # mkstemp makes it readable for the owner only.
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise
    fsync_directory(target.parent)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Static gate S1 to S29 of the multi-map study.")
    parser.add_argument("--net", required=True)
    parser.add_argument("--map", required=True, choices=sorted(PLANS))
    parser.add_argument("--offsets", help="offsets file of the map. Without it, the audit is incomplete and does not pass")
    parser.add_argument("--json", help="also write the full result to this file, in runs_multimap/ or outside of the repository")
    args = parser.parse_args(argv)
    inputs = [k for k in (args.net, args.offsets) if k]
    try:
        if args.json:
            report_destination(args.json, inputs)
        prepare_environment()
        if not Path(args.net).is_file():
            raise InputError("{} does not exist".format(args.net))
        table = None
        if args.offsets:
            try:
                table = json.loads(Path(args.offsets).read_text(encoding="utf-8"))
                offset_values(table)
            except (OSError, ValueError, KeyError, AttributeError) as error:
                raise InputError("{} is not an offsets file: {}".format(args.offsets, error)) from None
        result = audit_map(args.net, map_plan(args.map), table)
        print(format_result(result))
        if args.json:
            write_report(args.json, json_bytes(result), inputs)
    except mp.MultimapContainmentError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return InputError.exit_code
    except BuildError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return error.exit_code
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
