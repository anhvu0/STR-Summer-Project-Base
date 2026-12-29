"""Junctions, bends, signals and their checks for the multi-map study (Phase 1 Plan v3, stage MM-0.5).

One description of a network, ``NetPlan``, is used for the prototypes of ``tools/prototype_junctions.py``
and for the full maps later on. Three layers:

* The design tables of the plan, sections 3.2 to 3.7: road classes, lane matrices, bends, signal templates.
* ``build_net``: plain XML, then netconvert 1.27.0 with pinned flags. Any diagnostic line is an error.
* Checks that read only the built net and the design tables. The conflict classes come from the drawn
  lanes, never from SUMO's own foe matrix, so that the two can be compared.

Directions are compass indices: 0 north, 1 east, 2 south, 3 west. An *arm* is the side of a junction on
which a road lies, so a vehicle from the south arm drives north. Lane 0 is the rightmost lane.

No SUMO library, TraCI or torch is imported here.
"""

import math
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import quoteattr

import numpy as np

from tools.build_fixed_nyc_map import (
    NETCONVERT_FLAGS as NYC_NETCONVERT_FLAGS, BuildError, find_binary, normalize_net, sumo_env, tool_messages)

# --------------------------------------------------------------------------
# Road classes and lane matrices (plan, sections 3.2 and 3.3)
# --------------------------------------------------------------------------
LANE_WIDTH = 3.2
COMPASS = "NESW"
VECTORS = ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0))
TURNS = {"r": 3, "s": 2, "l": 1}  # Added to the arm a vehicle comes from, this gives the arm it leaves by.


class RoadClass(NamedTuple):
    lanes: int
    speed: float


ROAD_CLASSES: Dict[str, RoadClass] = {
    "A": RoadClass(3, 13.89), "C": RoadClass(2, 11.18), "L": RoadClass(1, 8.33),
    "XB": RoadClass(2, 13.89), "XN": RoadClass(1, 11.18), "BY": RoadClass(2, 13.89)}

Lanes = Tuple[Tuple[int, int], ...]
Matrix = Mapping[str, Mapping[str, Lanes]]  # Role of the approach -> turn -> (from lane, to lane).

_T2: Matrix = {
    "main_left": {"s": ((0, 0),), "l": ((1, 0), (1, 1))},
    "main_right": {"r": ((0, 0),), "s": ((0, 0), (1, 1))},
    "stem": {"r": ((0, 0),), "l": ((1, 0), (1, 1))}}
# East end of the bypass. The bypass turns left into lane 1 alone, beside the right turn of the riverfront into lane 0.
# With a second link into lane 0, no vehicle would use lane 1: at the next junction, lane 0 leads to every road.
_T2_BY_EAST: Matrix = {**_T2, "main_left": {"s": ((0, 0),), "l": ((1, 1),)}}
_TWO_LANES: Matrix = {"leg": {"s": ((0, 0), (1, 1))}}
_ONE_LANE: Matrix = {"leg": {"s": ((0, 0),)}}
_COLLECTOR = {"r": ((0, 0),), "s": ((0, 0),), "l": ((1, 1),)}

MATRICES: Dict[str, Matrix] = {
    "AxA": {"A": {"r": ((0, 0),), "s": ((0, 0), (1, 1)), "l": ((2, 2),)}},
    "AxC": {"A": {"r": ((0, 0),), "s": ((0, 0), (1, 1)), "l": ((2, 1),)},
            "C": {"r": ((0, 0),), "s": ((0, 0),), "l": ((1, 2),)}},
    "AxL": {"A": {"r": ((0, 0),), "s": ((0, 0), (1, 1)), "l": ((2, 0),)},
            "L": {"r": ((0, 0),), "s": ((0, 0),), "l": ((0, 2),)}},
    "CxC": {"C": _COLLECTOR},
    "CxL": {"C": {"r": ((0, 0),), "s": ((0, 0),), "l": ((1, 0),)},
            "L": {"r": ((0, 0),), "s": ((0, 0),), "l": ((0, 1),)}},
    "X5-B": {"inland": {"r": ((0, 0),), "s": ((0, 0), (1, 1)), "l": ((2, 1),)},
             "bridge": {"r": ((0, 0),), "s": ((0, 0), (1, 1)), "l": ((1, 1),)},
             "river_inland_right": _COLLECTOR,
             "river_bridge_right": {"r": ((0, 0),), "s": ((0, 0),), "l": ((1, 2),)}},
    "X5-N": {"inland": _COLLECTOR,
             "bridge": {"r": ((0, 0),), "s": ((0, 0),), "l": ((0, 1),)},
             "river_inland_right": {"r": ((0, 0),), "s": ((0, 0),), "l": ((1, 0),)},
             "river_bridge_right": _COLLECTOR},
    "T1": {"main_left": {"s": ((0, 0),), "l": ((1, 1), (1, 2))},
           "main_right": {"r": ((0, 0),), "s": ((0, 0), (1, 1))},
           "stem": {"r": ((0, 0),), "l": ((1, 0), (2, 1))}},
    "T2": _T2, "T2-BY-west": _T2, "T2-BY-east": _T2_BY_EAST,
    "T3": {"main_left": {"s": ((0, 0),), "l": ((1, 0),)},
           "main_right": {"r": ((0, 0),), "s": ((0, 0), (1, 1))},
           "stem": {"r": ((0, 0),), "l": ((0, 0), (0, 1))}},
    "C-corner": _TWO_LANES, "BY-bend": _TWO_LANES,
    "diverter-alpha": _ONE_LANE, "diverter-beta": _ONE_LANE}
LINKS_PER_NODE = {
    "AxA": 16, "AxC": 14, "AxL": 14, "CxC": 12, "CxL": 12, "X5-B": 14, "X5-N": 12, "T1": 9, "T2": 9, "T2-BY-west": 9,
    "T2-BY-east": 8, "T3": 8, "C-corner": 4, "BY-bend": 4, "diverter-alpha": 2, "diverter-beta": 2}
FOUR_LEG = ("AxA", "AxC", "AxL", "CxC", "CxL", "X5-B", "X5-N")
T_TYPES = ("T1", "T2", "T2-BY-west", "T2-BY-east", "T3")
BEND_RADIUS = {"C-corner": 30.0, "BY-bend": 45.0, "diverter-alpha": 15.0, "diverter-beta": 15.0}
TERMINAL = "terminal"


# --------------------------------------------------------------------------
# Description of a network
# --------------------------------------------------------------------------
class SiteLink(NamedTuple):
    """A lane-to-lane link of a junction, by arms."""
    arm: int
    lane: int
    turn: str
    to_arm: int
    to_lane: int


@dataclass(frozen=True)
class Site:
    """A junction, bend or end of road. ``x, y`` is where the centerlines of its roads cross.

    A bend has its node on the arc instead, see ``bend_half``. ``arms`` gives the class of each road.
    """
    name: str
    kind: str
    x: float
    y: float
    arms: Mapping[int, str]

    def __post_init__(self):
        if self.kind != TERMINAL:
            self.links()  # Raises if the arms do not fit the type.

    @property
    def signalized(self) -> bool:
        return self.kind in FOUR_LEG or self.kind in T_TYPES

    @property
    def is_bend(self) -> bool:
        return self.kind in BEND_RADIUS

    def roles(self) -> Dict[int, str]:
        """Role of every arm in the matrix of this type."""
        arms = set(self.arms)
        if self.is_bend:
            if len(arms) != 2 or (max(arms) - min(arms)) % 2 == 0:
                raise ValueError("{}: a bend needs two perpendicular arms".format(self.name))
            return {a: "leg" for a in arms}
        if self.kind in T_TYPES:
            if len(arms) != 3:
                raise ValueError("{}: a T-junction needs three arms".format(self.name))
            stem = next(a for a in arms if (a + 2) % 4 not in arms)
            return {stem: "stem", (stem + 1) % 4: "main_right", (stem + 3) % 4: "main_left"}
        if len(arms) != 4:
            raise ValueError("{}: a crossing needs four arms".format(self.name))
        if self.kind.startswith("X5"):
            bridge = next(a for a in arms if self.arms[a] in ("XB", "XN"))
            inland = (bridge + 2) % 4
            return {inland: "inland", bridge: "bridge", (inland + 1) % 4: "river_inland_right",
                    (bridge + 1) % 4: "river_bridge_right"}
        return dict(self.arms)

    def links(self) -> Tuple[SiteLink, ...]:
        """All links in canonical order: arm, lane, then right, straight, left. The position is the signal index."""
        matrix, found = MATRICES[self.kind], []
        if not set(self.roles().values()) <= set(matrix):
            raise ValueError("{}: the roads {} do not fit {}".format(self.name, dict(self.arms), self.kind))
        for arm, role in self.roles().items():
            for turn, lanes in matrix[role].items():
                to_arm = next(a for a in self.arms if a != arm) if self.is_bend else (arm + TURNS[turn]) % 4
                found += [SiteLink(arm, a, turn, to_arm, b) for a, b in lanes]
        for link in found:
            if link.lane >= ROAD_CLASSES[self.arms[link.arm]].lanes or link.to_lane >= ROAD_CLASSES[self.arms[link.to_arm]].lanes:
                raise ValueError("{}: {} uses a lane that does not exist".format(self.name, link))
        return tuple(sorted(found, key=lambda k: (k.arm, k.lane, "rsl".index(k.turn), k.to_lane)))


# One prototype orientation per type. ``rotate`` gives the others.
_ARMS: Dict[str, Dict[int, str]] = {
    "AxA": {0: "A", 1: "A", 2: "A", 3: "A"}, "AxC": {0: "C", 1: "A", 2: "C", 3: "A"},
    "AxL": {0: "L", 1: "A", 2: "L", 3: "A"}, "CxC": {0: "C", 1: "C", 2: "C", 3: "C"},
    "CxL": {0: "L", 1: "C", 2: "L", 3: "C"},
    "X5-B": {0: "C", 1: "XB", 2: "C", 3: "A"}, "X5-N": {0: "C", 1: "XN", 2: "C", 3: "C"},  # West bank.
    "T1": {1: "C", 2: "A", 3: "C"}, "T2": {1: "C", 2: "C", 3: "C"}, "T3": {1: "C", 2: "L", 3: "C"},
    "T2-BY-west": {0: "BY", 2: "C", 3: "C"}, "T2-BY-east": {0: "BY", 1: "C", 2: "C"},
    "C-corner": {0: "C", 1: "C"}, "BY-bend": {1: "BY", 2: "BY"},
    "diverter-alpha": {0: "L", 3: "L"}, "diverter-beta": {2: "L", 3: "L"}}


def make_site(kind: str, name: str = "J", x: float = 0.0, y: float = 0.0, rotate: int = 0) -> Site:
    return Site(name, kind, x, y, {(a + rotate) % 4: c for a, c in _ARMS[kind].items()})


@dataclass(frozen=True)
class Street:
    """A two-way road from arm ``arm`` of site ``a`` straight to site ``b``."""
    a: str
    arm: int
    b: str
    road_class: str
    line: str


class PlannedEdge(NamedTuple):
    id: str
    from_site: str
    from_arm: int
    to_site: str
    to_arm: int
    road_class: str


@dataclass(frozen=True)
class NetPlan:
    name: str
    sites: Mapping[str, Site]
    streets: Tuple[Street, ...]
    programs: Mapping[str, "SignalProgram"] = field(default_factory=dict)

    @cached_property
    def edges(self) -> Dict[str, PlannedEdge]:
        found = {}
        for s in self.streets:
            back = (s.arm + 2) % 4
            for edge in (PlannedEdge("", s.a, s.arm, s.b, back, s.road_class),
                         PlannedEdge("", s.b, back, s.a, s.arm, s.road_class)):
                name = "{}_{}_{}to{}".format(s.road_class, s.line, edge.from_site, edge.to_site)
                found[name] = edge._replace(id=name)
        for site in self.sites.values():
            ends = [(e.to_arm, e.road_class) for e in found.values() if e.to_site == site.name]
            if sorted(ends) != sorted(site.arms.items()):
                raise ValueError("The roads at {} are {}, expected {}".format(site.name, sorted(ends), sorted(site.arms.items())))
        return found

    @cached_property
    def edge_into(self) -> Dict[Tuple[str, int], str]:
        return {(e.to_site, e.to_arm): e.id for e in self.edges.values()}

    @cached_property
    def edge_out_of(self) -> Dict[Tuple[str, int], str]:
        return {(e.from_site, e.from_arm): e.id for e in self.edges.values()}

    def link_ids(self, site: str) -> Tuple["LinkId", ...]:
        """The links of a site by edges, in the order of its signal indices."""
        return tuple(LinkId(self.edge_into[site, k.arm], k.lane, self.edge_out_of[site, k.to_arm], k.to_lane)
                     for k in self.sites[site].links())

    def turns(self) -> Dict["LinkId", str]:
        return {link: k.turn for name, site in self.sites.items() if site.kind != TERMINAL
                for link, k in zip(self.link_ids(name), site.links())}


class LinkId(NamedTuple):
    from_edge: str
    from_lane: int
    to_edge: str
    to_lane: int

    def __str__(self):
        return "{}_{}->{}_{}".format(*self)


def continuity_problems(plan: NetPlan) -> List[str]:
    """Lanes without feeder or exit, and movements that merge two lanes into one. Ends of roads do not count."""
    problems = []
    for name, site in plan.sites.items():
        if site.kind == TERMINAL:
            continue
        links = site.links()
        for arm, road_class in site.arms.items():
            for lane in range(ROAD_CLASSES[road_class].lanes):
                if not any((k.arm, k.lane) == (arm, lane) for k in links):
                    problems.append("{}: lane {} from {} has no exit".format(name, lane, COMPASS[arm]))
                if not any((k.to_arm, k.to_lane) == (arm, lane) for k in links):
                    problems.append("{}: lane {} to {} has no feeder".format(name, lane, COMPASS[arm]))
        merges = Counter((k.arm, k.to_arm, k.to_lane) for k in links)
        problems += ["{}: {} lanes merge in {}".format(name, n, key) for key, n in merges.items() if n > 1]
    return problems


def left_only_landings(plan: NetPlan) -> List[LinkId]:
    """Straight and bend links into a lane from which one can only turn left (plan, section 3.5)."""
    exits: Dict[Tuple[str, int], set] = {}
    turns = plan.turns()
    for link, turn in turns.items():
        exits.setdefault((link.from_edge, link.from_lane), set()).add(turn)
    return sorted(link for link, turn in turns.items() if turn == "s" and exits.get((link.to_edge, link.to_lane)) == {"l"})


# --------------------------------------------------------------------------
# Layouts of the two maps (plan, section 3.4) and of the prototypes
# --------------------------------------------------------------------------
def _crossing_kind(a: str, b: str) -> str:
    return "x".join(sorted((a, b), key="ACL".index))


def _grid_sites(cols, rows, diverters) -> Tuple[Dict[str, Site], Dict[Tuple[int, int, int], str], List[Tuple[int, int]]]:
    """Sites of a rectangular grid with perimeter, and the site at each arm of each crossing."""
    sites, at, corners = {}, {}, []
    for i, (col, x, col_class) in enumerate(cols):
        for j, (row, y, row_class) in enumerate(rows):
            arms = {}
            if j + 1 < len(rows):
                arms[0] = col_class
            if i + 1 < len(cols):
                arms[1] = row_class
            if j > 0:
                arms[2] = col_class
            if i > 0:
                arms[3] = row_class
            name = col + row
            if (col, row) in diverters:
                kind = diverters[col, row]
                for pair in (((0, 3), (1, 2)) if kind == "diverter-alpha" else ((2, 3), (0, 1))):
                    half = name + "".join(COMPASS[a] for a in pair)
                    sites[half] = Site(half, kind, x, y, {a: arms[a] for a in pair})
                    at.update({(i, j, a): half for a in pair})
                continue
            if len(arms) == 4:
                kind = _crossing_kind(row_class, col_class)
            elif len(arms) == 3:
                stem = next(a for a in arms if (a + 2) % 4 not in arms)
                kind = {"A": "T1", "C": "T2", "L": "T3"}[arms[stem]]
            else:
                kind = "C-corner"
                corners.append((i, j))
            sites[name] = Site(name, kind, x, y, arms)
            at.update({(i, j, a): name for a in arms})
    return sites, at, corners


def _grid_streets(cols, rows, at) -> List[Street]:
    streets = []
    for j, (row, _, row_class) in enumerate(rows):
        streets += [Street(at[i, j, 1], 1, at[i + 1, j, 3], row_class, row) for i in range(len(cols) - 1)]
    for i, (col, _, col_class) in enumerate(cols):
        streets += [Street(at[i, j, 0], 0, at[i, j + 1, 2], col_class, col) for j in range(len(rows) - 1)]
    return streets


def map_a_plan() -> NetPlan:
    """``arterial_grid``, 7 x 7. Without signal programs."""
    classes = "CALCLAC"
    cols = [("V{}".format(k + 1), x, c) for k, (x, c) in enumerate(zip((0, 190, 350, 510, 670, 830, 1030), classes))]
    rows = [("H{}".format(k + 1), y, c) for k, (y, c) in enumerate(zip((0, 180, 335, 495, 655, 815, 1000), classes))]
    sites, at, _ = _grid_sites(cols, rows, {
        ("V3", "H3"): "diverter-alpha", ("V5", "H5"): "diverter-alpha",
        ("V5", "H3"): "diverter-beta", ("V3", "H5"): "diverter-beta"})
    return NetPlan("arterial_grid", sites, tuple(_grid_streets(cols, rows, at)))


def map_b_plan() -> NetPlan:
    """``river_bridges``: two 4 x 5 districts and three crossings. Without signal programs."""
    rows = [("H{}".format(k + 1), y, c) for k, (y, c) in enumerate(zip((0, 190, 350, 510, 700), "CALCC"))]
    # The upper row of the plan's table is H5 at 700 m; the bypass leaves from there to y = 950 m.
    west = [("W{}".format(k + 1), x, c) for k, (x, c) in enumerate(zip((0, 160, 330, 500), "CLAC"))]
    east = [("E{}".format(k + 1), x, c) for k, (x, c) in enumerate(zip((800, 970, 1140, 1300), "CALC"))]
    sites_w, at_w, _ = _grid_sites(west, rows, {("W2", "H3"): "diverter-beta"})
    sites_e, at_e, _ = _grid_sites(east, rows, {("E3", "H3"): "diverter-alpha"})
    sites = {**sites_w, **sites_e}
    for name, bridge_arm, kinds in (("W4", 1, ("X5-B", "X5-N", "T2-BY-west")), ("E1", 3, ("X5-B", "X5-N", "T2-BY-east"))):
        for row, kind, arm, road_class in zip(("H2", "H4", "H5"), kinds, (bridge_arm, bridge_arm, 0), ("XB", "XN", "BY")):
            old = sites[name + row]
            sites[name + row] = Site(old.name, kind, old.x, old.y, {**old.arms, arm: road_class})
    sites["BYW"] = Site("BYW", "BY-bend", 500, 950, {1: "BY", 2: "BY"})
    sites["BYE"] = Site("BYE", "BY-bend", 800, 950, {2: "BY", 3: "BY"})
    streets = _grid_streets(west, rows, at_w) + _grid_streets(east, rows, at_e) + [
        Street("W4H2", 1, "E1H2", "XB", "H2"), Street("W4H4", 1, "E1H4", "XN", "H4"),
        Street("W4H5", 0, "BYW", "BY", "BY"), Street("BYW", 1, "BYE", "BY", "BY"), Street("E1H5", 0, "BYE", "BY", "BY")]
    return NetPlan("river_bridges", sites, tuple(streets))


ARM_LENGTH = 200.0
# Name -> (type, rotation) of the prototypes with one junction.
JUNCTION_PROTOTYPES: Dict[str, Tuple[str, int]] = {
    "AxA": ("AxA", 0), "AxC": ("AxC", 0), "AxL": ("AxL", 0), "CxC": ("CxC", 0), "CxL": ("CxL", 0),
    "X5-B-west": ("X5-B", 0), "X5-B-east": ("X5-B", 2), "X5-N-west": ("X5-N", 0), "X5-N-east": ("X5-N", 2),
    "T1": ("T1", 0), "T2": ("T2", 0), "T2-BY-west": ("T2-BY-west", 0), "T2-BY-east": ("T2-BY-east", 0), "T3": ("T3", 0)}
# The bends of the bypass without its signals, only for the free flow in P7.
FREE_BYPASS = "BY-bends-free"
CORRIDOR_PROTOTYPES = ("C-corner-full", "BY-corridor-full", "diverter-alpha-full", "diverter-beta-full")
PROTOTYPES = (*JUNCTION_PROTOTYPES, *CORRIDOR_PROTOTYPES)


def _with_ends(name: str, sites: Sequence[Site], streets: Sequence[Street], length: float) -> NetPlan:
    """Give every arm without a road a road of ``length`` metres that ends there."""
    sites, streets = {s.name: s for s in sites}, list(streets)
    used = {(s.a, s.arm) for s in streets} | {(s.b, (s.arm + 2) % 4) for s in streets}
    for site in list(sites.values()):
        for arm, road_class in sorted(site.arms.items()):
            if (site.name, arm) in used:
                continue
            end = Site("{}{}".format(site.name, COMPASS[arm]), TERMINAL, site.x + length * VECTORS[arm][0],
                       site.y + length * VECTORS[arm][1], {(arm + 2) % 4: road_class})
            sites[end.name] = end
            streets.append(Street(site.name, arm, end.name, road_class, "V" if arm % 2 == 0 else "H"))
    return NetPlan(name, sites, tuple(streets))


def neighbourhood(plan: NetPlan, name: str, length: float = ARM_LENGTH) -> NetPlan:
    """A junction of a map with the roads around it, up to and including the next junction on each of them.

    Bends on the way are kept. Behind the outer junctions every road ends after ``length`` metres.
    """
    kept, streets, open_sites = {name}, set(), [name]
    while open_sites:
        site = open_sites.pop()
        for street in plan.streets:
            if site in (street.a, street.b):
                other = street.b if site == street.a else street.a
                streets.add(street)
                if other not in kept:
                    kept.add(other)
                    open_sites += [other] * plan.sites[other].is_bend
    return _with_ends("{} of {}".format(name, plan.name), [plan.sites[s] for s in plan.sites if s in kept],
                      [s for s in plan.streets if s in streets], length)


# Every T-junction where it first occurs on a map: how lanes are used depends on the next turn of the vehicles.
DOWNSTREAM_PROTOTYPES = tuple(kind + "-downstream" for kind in T_TYPES)


def continuations(plan: NetPlan, edge: str, lane: int) -> set:
    """The roads that follow a lane without a lane change, up to and including the road behind the next junction.

    Tuples of edges without ``edge`` itself. Bends on the way are passed. Empty if the road ends without a junction.
    """
    at_bend = plan.sites[plan.edges[edge].to_site].is_bend
    found = set()
    for link in plan.turns():
        if link[:2] == (edge, lane):
            found |= {(link.to_edge, *rest) for rest in continuations(plan, *link[2:])} if at_bend else {(link.to_edge,)}
    return found


def unneeded_fan_out_lanes(plan: NetPlan) -> List[LinkId]:
    """Links of a fan-out into a lane that no vehicle needs: a lane to its right leads to the same roads.

    SUMO's vehicles then all enter the lane further to the right, and may only change lanes later.
    """
    turns = plan.turns()
    return sorted(b for a in turns for b in turns if a[:3] == b[:3] and a.to_lane < b.to_lane
                  and continuations(plan, *b[2:]) <= continuations(plan, *a[2:]))


def forcing_routes(plan: NetPlan, link: LinkId) -> List[Tuple[str, ...]]:
    """Routes over ``link`` that its siblings, from the same lane to the same road, cannot serve without a lane change.

    Without siblings, every route over the link counts. Raises if vehicles have no reason to choose the link.
    """
    others = set().union(*(continuations(plan, *k[2:]) for k in plan.turns() if k[:3] == link[:3] and k != link))
    own = continuations(plan, *link[2:])
    if not own and not others and sum(k[:3] == link[:3] for k in plan.turns()) == 1:
        return [(link.from_edge, link.to_edge)]
    if not own - others:
        raise ValueError("No route needs {}".format(link))
    return [(link.from_edge, link.to_edge, *rest) for rest in sorted(own - others)]


def downstream_site(kind: str) -> Tuple[NetPlan, str]:
    for plan in (map_a_plan(), map_b_plan()):
        for name, site in plan.sites.items():
            if site.kind == kind:
                return plan, name
    raise ValueError("No map has a {}".format(kind))


def prototype_plan(name: str, all_red: "AllRed" = 3, split: bool = False, offset: int = 0,
                   length: float = ARM_LENGTH) -> NetPlan:
    """The net of one prototype with the signal programs of the given intergreen."""
    if name in JUNCTION_PROTOTYPES:
        kind, rotation = JUNCTION_PROTOTYPES[name]
        plan = _with_ends(name, [make_site(kind, rotate=rotation)], [], length)
    elif name == "C-corner-full":
        plan = _with_ends(name, [make_site("C-corner")], [], length)
    elif name in ("diverter-alpha-full", "diverter-beta-full"):
        kind = name[:-len("-full")]
        plan = _with_ends(name, [make_site(kind, "P"), make_site(kind, "Q", rotate=2)], [], length)
    elif name == "BY-corridor-full":  # As on Map B: 300 m between the banks, 250 m to the north.
        plan = _with_ends(name, [
            make_site("T2-BY-west", "W", 0, 0), make_site("T2-BY-east", "E", 300, 0),
            make_site("BY-bend", "NW", 0, 250), make_site("BY-bend", "NE", 300, 250, rotate=1)], [
            Street("W", 0, "NW", "BY", "BY"), Street("NW", 1, "NE", "BY", "BY"), Street("E", 0, "NE", "BY", "BY")], length)
    elif name == FREE_BYPASS:
        plan = _with_ends(name, [make_site("BY-bend", "NW", 0, 250), make_site("BY-bend", "NE", 300, 250, rotate=1)], [
            Street("NW", 1, "NE", "BY", "BY")], length)
    elif name in DOWNSTREAM_PROTOTYPES:
        plan = neighbourhood(*downstream_site(name[:-len("-downstream")]), length)
    else:
        raise ValueError("Unknown prototype {!r}, expected one of {}".format(name, ", ".join(PROTOTYPES)))
    return with_signals(plan, all_red, split, {s: offset for s in plan.sites})


# --------------------------------------------------------------------------
# Bends (plan, section 3.6)
# --------------------------------------------------------------------------
# Half of the straight piece in the middle of a bend, and how far each road stops before the node. Without
# this offset netconvert makes internal lanes of 0 to 0.3 m there. It writes centimetres, so directions are
# only exact to 1 degree if all pieces of the straight part are longer than about 1 m.
BEND_HALF_CHORD, BEND_END_OFFSET = 2.5, 1.0
ARC_STEP_DEG = 1.0
HALF_SQRT2 = math.sqrt(0.5)


def bend_half(site: Site, arm: int) -> List[Tuple[float, float]]:
    """Road centerline from the start of the arc on ``arm`` to the node in the middle of the bend.

    45 degrees of arc, then ``BEND_HALF_CHORD`` metres straight. The other half mirrors it, so both meet at the
    node in the same direction.
    """
    other = next(a for a in site.arms if a != arm)
    radius, (ux, uy), (wx, wy) = BEND_RADIUS[site.kind], VECTORS[arm], VECTORS[other]
    start = radius + 2 * BEND_HALF_CHORD * HALF_SQRT2
    along = [(start, 0.0)]
    steps = math.ceil(45.0 / ARC_STEP_DEG)
    for k in range(1, steps + 1):
        angle = math.radians(45.0 * k / steps)
        along.append((start - radius * math.sin(angle), radius * (1 - math.cos(angle))))
    u, w = along[-1]
    along.append((u - BEND_HALF_CHORD * HALF_SQRT2, w + BEND_HALF_CHORD * HALF_SQRT2))
    return [(site.x + u * ux + w * wx, site.y + u * uy + w * wy) for u, w in along]


def node_position(site: Site) -> Tuple[float, float]:
    return bend_half(site, min(site.arms))[-1] if site.is_bend else (site.x, site.y)


def edge_centerline(plan: NetPlan, edge: PlannedEdge) -> List[Tuple[float, float]]:
    a, b = plan.sites[edge.from_site], plan.sites[edge.to_site]
    start = bend_half(a, edge.from_arm)[::-1] if a.is_bend else [(a.x, a.y)]
    end = bend_half(b, edge.to_arm) if b.is_bend else [(b.x, b.y)]
    (x0, y0), (x1, y1), (dx, dy) = start[-1], end[0], VECTORS[edge.from_arm]
    if (x1 - x0) * dx + (y1 - y0) * dy <= 0 or abs((x1 - x0) * dy - (y1 - y0) * dx) > 1e-6:
        raise ValueError("{} is not a straight road between its bends".format(edge.id))
    return start + end


# --------------------------------------------------------------------------
# Signals (plan, section 3.7)
# --------------------------------------------------------------------------
CYCLE, YELLOW = 90, 3
# The two ends of the bypass have their own greens: more green for the way out of the bypass than for the way in. With
# those of T2, more vehicles could enter than leave, and the queue filled the bypass from one bank to the other.
GREENS_6S: Dict[str, Tuple[int, ...]] = {
    "X1": (22, 11, 22, 11), "X2": (27, 10, 19, 10), "X3": (34, 12, 10, 10), "X4-split": (20, 20, 13, 13),
    "X5": (17, 11, 19, 19), "T1": (27, 14, 31), "T2": (31, 14, 27), "T3": (41, 14, 17),
    "T2-BY-west": (34, 18, 20), "T2-BY-east": (22, 30, 20),
    "X1-split": (17, 17, 16, 16), "X2-split": (20, 20, 13, 13), "X3-split": (22, 22, 11, 11), "X5-split": (16, 16, 17, 17)}


def shorten_greens(greens: Sequence[int]) -> Tuple[int, ...]:
    """One second less per phase in total, for one second more of all-red in each.

    Four phases: each second comes from the green that is the longest at that moment. Taking one from all
    four, as the plan can also be read, would leave the 10 s greens of X2 and X3 with 9 s.
    """
    greens = list(greens)
    if len(greens) == 3:
        greens = [g - 1 for g in greens]
    else:
        for _ in greens:
            greens[greens.index(max(greens))] -= 1
    if min(greens) < 10:
        raise ValueError("A green below 10 s: {}".format(greens))
    return tuple(greens)


GREENS_7S = {name: shorten_greens(greens) for name, greens in GREENS_6S.items()}
# Chosen at Checkpoint 1: 6 s are too short for the widest crossings of these two types, see P6.
LOCKED_ALL_RED = {kind: 4 if kind in ("AxL", "T1") else 3 for kind in (*FOUR_LEG, *T_TYPES)}
LOCKED_GREENS_7S = {"AxL": (30, 12, 10, 10), "T1": (26, 13, 30)}
TEMPLATE_OF = {"AxA": "X1", "CxC": "X1", "AxC": "X2", "AxL": "X3", "CxL": "X4-split", "X5-B": "X5", "X5-N": "X5",
               "T1": "T1", "T2": "T2", "T2-BY-west": "T2-BY-west", "T2-BY-east": "T2-BY-east", "T3": "T3"}

Movement = Tuple[int, str]  # Arm and turn.


def _stages(site: Site, template: str) -> List[List[Movement]]:
    """The movements that have green in each stage of the template."""
    roles = site.roles()
    arm = {role: a for a, role in roles.items()}
    if site.kind in T_TYPES:
        left, right, stem = arm["main_left"], arm["main_right"], arm["stem"]
        return [[(left, "s"), (right, "s"), (right, "r")], [(left, "s"), (left, "l")], [(stem, "r"), (stem, "l")]]
    if site.kind.startswith("X5"):
        river = sorted((arm["river_inland_right"], arm["river_bridge_right"]))
        pairs, alone = [river], [arm["inland"], arm["bridge"]]
        axes = [river, alone]
    else:
        horizontal, vertical = [1, 3], [0, 2]  # Horizontal is the main road where both have the same class.
        axes = [horizontal, vertical]
        if "ACL".index(site.arms[0]) < "ACL".index(site.arms[1]):
            axes.reverse()
        pairs, alone = (axes[:1], axes[1]) if site.kind == "AxL" else (axes, [])
    if template.endswith("-split"):
        return [[(a, t) for t in "rsl"] for axis in axes for a in axis]
    stages = []
    for pair in pairs:
        stages += [[(a, t) for a in pair for t in "rs"], [(a, "l") for a in pair]]
    return stages + [[(a, t) for t in "rsl"] for a in alone]


@dataclass(frozen=True)
class SignalProgram:
    """Phases as (seconds, state), the state having one letter per link in the order of ``Site.links``."""
    template: str
    all_red: int
    offset: int
    phases: Tuple[Tuple[int, str], ...]
    greens: Tuple[int, ...]

    @property
    def cycle(self) -> int:
        return sum(d for d, _ in self.phases)

    @property
    def intergreen(self) -> int:
        return YELLOW + self.all_red

    def green_pairs(self) -> set:
        """Pairs of links that have green at the same time."""
        return {(i, j) for _, state in self.phases for i in range(len(state)) for j in range(i + 1, len(state))
                if state[i] in "Gg" and state[j] in "Gg"}


def make_program(site: Site, all_red: int = 3, split: bool = False, offset: int = 0,
                 greens: Optional[Sequence[int]] = None) -> SignalProgram:
    """The template of a junction. ``greens`` replaces its seconds, for tests with other intergreens."""
    template = TEMPLATE_OF[site.kind]
    if split and not template.endswith("-split"):
        if site.kind in T_TYPES:
            raise ValueError("T-junctions have no split template")
        template += "-split"
    if greens is None:
        if all_red not in (3, 4):
            raise ValueError("The templates have 3 or 4 s of all-red, got {!r}".format(all_red))
        greens = (GREENS_6S if all_red == 3 else GREENS_7S)[template]
    links, stages = site.links(), _stages(site, template)
    if len(stages) != len(greens):
        raise ValueError("{} needs {} greens".format(template, len(stages)))
    on = [[(k.arm, k.turn) in stage for k in links] for stage in stages]
    phases = []
    for n, seconds in enumerate(greens):
        now, after = on[n], on[(n + 1) % len(on)]
        phases.append((seconds, "".join("G" if g else "r" for g in now)))
        phases.append((YELLOW, "".join("r" if not g else "G" if later else "y" for g, later in zip(now, after))))
        phases.append((all_red, "".join("G" if g and later else "r" for g, later in zip(now, after))))
    return SignalProgram(template, all_red, offset % CYCLE, tuple(phases), tuple(greens))


AllRed = Union[int, Mapping[str, int]]  # Seconds, or seconds by junction type.


def with_signals(plan: NetPlan, all_red: AllRed = 3, split: bool = False, offsets: Mapping[str, int] = {}) -> NetPlan:
    return replace(plan, programs={
        name: make_program(site, all_red if isinstance(all_red, int) else all_red[site.kind],
                           split and site.kind in FOUR_LEG, offsets.get(name, 0))
        for name, site in plan.sites.items() if site.signalized})


def program_problems(site: Site, program: SignalProgram) -> List[str]:
    problems = []
    if program.cycle != CYCLE:
        problems.append("the cycle is {} s".format(program.cycle))
    if min(program.greens) < 10:
        problems.append("a green is below 10 s")
    if any("g" in state for _, state in program.phases):
        problems.append("a green is permissive")
    problems += ["link {} never has green".format(i) for i in range(len(site.links()))
                 if not any(state[i] == "G" for _, state in program.phases)]
    return ["{}: {}".format(site.name, p) for p in problems]


# --------------------------------------------------------------------------
# netconvert (plan, section 3.10)
# --------------------------------------------------------------------------
NETCONVERT_FLAGS = NYC_NETCONVERT_FLAGS
_PLAIN = (("--node-files", "plan.nod.xml"), ("--edge-files", "plan.edg.xml"),
          ("--connection-files", "plan.con.xml"), ("--tllogic-files", "plan.tll.xml"))


def _element(name: str, attributes: Mapping[str, Any], inner: str = "") -> str:
    text = " ".join("{}={}".format(k, quoteattr(str(v))) for k, v in attributes.items())
    return "<{} {}>{}</{}>\n".format(name, text, inner, name) if inner else "<{} {}/>\n".format(name, text)


def plain_xml(plan: NetPlan, speeds: Optional[Mapping[LinkId, float]] = None) -> Dict[str, str]:
    """netconvert's input files in sorted order. ``speeds`` are the ceilings of the links."""
    def number(value):
        return "{:.6f}".format(value + 0.0)
    nodes = []
    for name in sorted(plan.sites):
        site = plan.sites[name]
        x, y = node_position(site)
        # Bends are "priority": SUMO checks no collisions on "unregulated" nodes.
        kind = {"tl": name, "type": "traffic_light"} if site.signalized else {"type": "priority"}
        nodes.append(_element("node", {"id": name, "x": number(x), "y": number(y), **(
            {} if site.kind == TERMINAL else kind)}))
    edges = []
    for name in sorted(plan.edges):
        edge = plan.edges[name]
        road = ROAD_CLASSES[edge.road_class]
        attributes = {"id": name, "from": edge.from_site, "to": edge.to_site, "numLanes": road.lanes, "speed": road.speed,
                      "width": LANE_WIDTH, "priority": {"A": 4, "XB": 4, "BY": 4, "C": 3, "XN": 3, "L": 2}[edge.road_class]}
        points = edge_centerline(plan, edge)
        if len(points) > 2:
            attributes["shape"] = " ".join("{},{}".format(number(x), number(y)) for x, y in points)
        if plan.sites[edge.to_site].is_bend:
            attributes["endOffset"] = BEND_END_OFFSET
        edges.append(_element("edge", attributes))
    connections, signals = [], []
    for name in sorted(plan.sites):
        site = plan.sites[name]
        if site.kind == TERMINAL:
            continue
        for index, link in enumerate(plan.link_ids(name)):
            attributes = {"from": link.from_edge, "to": link.to_edge, "fromLane": link.from_lane, "toLane": link.to_lane}
            speed = {} if speeds is None else {"speed": "{:.2f}".format(speeds[link])}
            connections.append(_element("connection", {**attributes, **speed}))
            if site.signalized:
                signals.append((1, name, index, _element("connection", {**attributes, "tl": name, "linkIndex": index})))
        if site.signalized:
            program = plan.programs[name]
            signals.append((0, name, 0, _element(
                "tlLogic", {"id": name, "type": "static", "programID": "0", "offset": program.offset},
                "".join(_element("phase", {"duration": d, "state": s}) for d, s in program.phases))))
    files = {"plan.nod.xml": ("nodes", nodes), "plan.edg.xml": ("edges", edges), "plan.con.xml": ("connections", connections)}
    if signals:
        files["plan.tll.xml"] = ("tlLogics", [s[3] for s in sorted(signals)])
    return {name: '<?xml version="1.0" encoding="UTF-8"?>\n<{0}>\n{1}</{0}>\n'.format(root, "".join(rows))
            for name, (root, rows) in files.items()}


def run_netconvert(files: Mapping[str, str], work) -> bytes:
    """The normalized net. Raises ``BuildError`` if netconvert says anything but its progress and "Success."."""
    work = Path(work)
    work.mkdir(parents=True)
    command = [find_binary("netconvert")]
    for flag, name in _PLAIN:
        if name in files:
            (work / name).write_text(files[name], encoding="utf-8")
            command += [flag, name]
    result = subprocess.run([*command, "--output-file", "output.net.xml", *NETCONVERT_FLAGS], cwd=work,
                            capture_output=True, text=True, env=sumo_env())
    messages = tool_messages(result.stdout + "\n" + result.stderr)
    if result.returncode != 0 or messages or not (work / "output.net.xml").is_file():
        raise BuildError("netconvert returned {} with {}".format(result.returncode, messages[:10]))
    return normalize_net((work / "output.net.xml").read_bytes())


def speed_ceilings(plan: NetPlan, uncapped: "BuiltNet") -> Dict[LinkId, float]:
    """min(approach, receiver, curve) per link. The curve speed is that of netconvert's own limit of 5.5 m/s2.

    An explicit speed replaces this limit, so it must be read from a build without explicit speeds.
    """
    speeds = {}
    for link in plan.turns():
        curve = min(lane.speed for lane in uncapped.links[link].inner)
        approach, receiver = (ROAD_CLASSES[plan.edges[e].road_class].speed for e in (link.from_edge, link.to_edge))
        speeds[link] = min(approach, receiver, curve)
    return speeds


def build_net(plan: NetPlan, work, cap_speeds: bool = True) -> bytes:
    """Build in the new directory ``work``: once for the curve speeds, then with explicit speeds."""
    work = Path(work)
    first = run_netconvert(plain_xml(plan), work / "uncapped")
    if not cap_speeds:
        return first
    return run_netconvert(plain_xml(plan, speed_ceilings(plan, BuiltNet(first))), work / "capped")


# --------------------------------------------------------------------------
# The built net
# --------------------------------------------------------------------------
class Lane(NamedTuple):
    id: str
    speed: float
    length: float
    width: float
    shape: np.ndarray

    @property
    def drawn(self) -> float:
        return polyline_length(self.shape)


@dataclass(frozen=True)
class BuiltLink:
    """A link with its internal lanes in driving order. Left turns have two of them."""
    id: LinkId
    junction: str
    turn: str
    inner: Tuple[Lane, ...]
    request: int  # Index in the junction's foe matrix.
    tl: Optional[str]
    signal: Optional[int]

    @cached_property
    def path(self) -> np.ndarray:
        return join_polylines([lane.shape for lane in self.inner])

    @property
    def length(self) -> float:
        return polyline_length(self.path)

    @property
    def speed(self) -> float:
        return min(lane.speed for lane in self.inner)


@dataclass(frozen=True)
class BuiltJunction:
    id: str
    kind: str
    shape: np.ndarray
    response: Tuple[str, ...]
    foes: Tuple[str, ...]
    keep_clear: bool

    def are_foes(self, i: int, j: int) -> bool:
        return self.foes[i][-(j + 1)] == "1" or self.foes[j][-(i + 1)] == "1"

    def yields(self, i: int, j: int) -> bool:
        return self.response[i][-(j + 1)] == "1"


def _points(text: str) -> np.ndarray:
    return np.array([[float(v) for v in point.split(",")[:2]] for point in text.split()])


class BuiltNet:
    """What netconvert wrote, read from the XML alone."""

    def __init__(self, data: bytes):
        root = ET.fromstring(data)
        self.lanes: Dict[str, Lane] = {}
        self.edges: Dict[str, List[Lane]] = {}
        for edge in root.iter("edge"):
            lanes = [Lane(l.get("id"), float(l.get("speed")), float(l.get("length")),
                          float(l.get("width", LANE_WIDTH)), _points(l.get("shape"))) for l in edge.iter("lane")]
            self.lanes.update((lane.id, lane) for lane in lanes)
            if edge.get("function") is None:
                self.edges[edge.get("id")] = lanes
        requests = {j.get("id"): sorted(j.iter("request"), key=lambda r: int(r.get("index"))) for j in root.iter("junction")}
        self.junctions = {j.get("id"): BuiltJunction(
            j.get("id"), j.get("type"), _points(j.get("shape")), tuple(r.get("response") for r in requests[j.get("id")]),
            tuple(r.get("foes") for r in requests[j.get("id")]), j.get("keepClear", "1") in ("1", "true"))
            for j in root.iter("junction") if j.get("type") != "internal"}
        self.programs = {t.get("id"): (int(float(t.get("offset"))), [(int(float(p.get("duration"))), p.get("state"))
                                                                      for p in t.iter("phase")]) for t in root.iter("tlLogic")}
        after, outer = {}, {}
        for c in root.iter("connection"):
            if c.get("from").startswith(":"):
                after[c.get("from") + "_" + c.get("fromLane")] = c.get("via")
            else:
                outer.setdefault(c.get("from") + "_" + c.get("fromLane"), []).append(c)
        self.links: Dict[LinkId, BuiltLink] = {}
        self.link_count = sum(map(len, outer.values()))
        self.not_keep_clear = [dict(c.attrib) for cs in outer.values() for c in cs if c.get("keepClear", "1") not in ("1", "true")]
        for junction in root.iter("junction"):
            index = 0
            for lane in (junction.get("incLanes") or "").split():
                if lane.startswith(":"):
                    continue
                for c in outer.get(lane, ()):  # SUMO numbers the links of a junction in this order.
                    inner, via = [], c.get("via")
                    while via:
                        inner.append(self.lanes[via])
                        via = after.get(via)
                    edge, _, position = inner[0].id.rpartition("_") if inner else ("_-1", "", "0")
                    if int(edge.rpartition("_")[2]) + int(position) != index:
                        raise BuildError("{}: link {} has the internal lane {}".format(junction.get("id"), index, inner))
                    link = LinkId(c.get("from"), int(c.get("fromLane")), c.get("to"), int(c.get("toLane")))
                    signal = c.get("linkIndex")
                    self.links[link] = BuiltLink(link, junction.get("id"), c.get("dir"), tuple(inner), index, c.get("tl"),
                                                 None if signal is None else int(signal))
                    index += 1

    def links_at(self, junction: str) -> List[BuiltLink]:
        return sorted((k for k in self.links.values() if k.junction == junction), key=lambda k: k.request)

    def lane(self, edge: str, index: int) -> Lane:
        return self.edges[edge][index]


# --------------------------------------------------------------------------
# Plane geometry
# --------------------------------------------------------------------------
def polyline_length(points: np.ndarray) -> float:
    return float(np.hypot(*np.diff(points, axis=0).T).sum())


def join_polylines(parts: Iterable[np.ndarray]) -> np.ndarray:
    points = np.concatenate(list(parts))
    keep = np.append(True, np.hypot(*np.diff(points, axis=0).T) > 1e-9)
    return points[keep] if keep.sum() > 1 else points[:2]


def sample_polyline(points: np.ndarray, positions: np.ndarray) -> np.ndarray:
    at = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    return np.stack([np.interp(positions, at, points[:, k]) for k in (0, 1)], axis=1)


def distance_to_polyline(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance of every point to a polyline."""
    a, d = line[:-1], np.diff(line, axis=0)
    size = np.maximum((d ** 2).sum(1), 1e-18)
    t = np.clip(((points[:, None] - a) * d).sum(2) / size, 0, 1)
    return np.sqrt(((points[:, None] - a - t[..., None] * d) ** 2).sum(2)).min(1)


def _positions(length: float, step: float) -> np.ndarray:
    return np.linspace(0, length, max(int(math.ceil(length / step)), 1) + 1)


def polyline_distance(a: np.ndarray, b: np.ndarray, step: float = 0.05) -> float:
    return float(distance_to_polyline(sample_polyline(a, _positions(polyline_length(a), step)), b).min())


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    x, y = points[:, 0, None], points[:, 1, None]
    x0, y0 = polygon.T
    x1, y1 = np.roll(polygon, -1, axis=0).T
    crosses = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (np.where(crosses, x < at, False).sum(1) % 2).astype(bool)


def heading(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees, counterclockwise from east."""
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def angle_between(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


# --------------------------------------------------------------------------
# Links, directions and speeds (P1, P2, S23)
# --------------------------------------------------------------------------
def matrix_problems(plan: NetPlan, net: BuiltNet) -> List[str]:
    """Edges, lanes and links of the built net that differ from the plan."""
    expected = set(plan.turns())
    problems = ["missing link {}".format(k) for k in sorted(expected - set(net.links))]
    problems += ["unexpected link {}".format(k) for k in sorted(set(net.links) - expected)]
    if net.link_count != len(net.links):
        problems.append("a link is listed twice")
    if set(net.edges) != set(plan.edges):
        problems.append("the edges are {}".format(sorted(net.edges)))
    for name, edge in plan.edges.items():
        road = ROAD_CLASSES[edge.road_class]
        found = [(lane.speed, lane.width) for lane in net.edges.get(name, ())]
        if found != [(road.speed, LANE_WIDTH)] * road.lanes:
            problems.append("{} has the lanes {}".format(name, found))
    return problems


def direction_problems(plan: NetPlan, net: BuiltNet) -> List[str]:
    return ["{} has direction {!r}, expected {!r}".format(link, net.links[link].turn, turn)
            for link, turn in plan.turns().items() if link in net.links and net.links[link].turn != turn]


def internal_lane_problems(net: BuiltNet) -> List[str]:
    """S23: every internal lane has a length and is not faster than its approach or its receiver."""
    problems = []
    for link in net.links.values():
        limit = min(net.lane(link.id.from_edge, link.id.from_lane).speed, net.lane(link.id.to_edge, link.id.to_lane).speed)
        if not link.inner:
            problems.append("{} has no internal lane".format(link.id))
        for lane in link.inner:
            if lane.length <= 0 or lane.drawn <= 0:
                problems.append("{}: internal lane {} has no length".format(link.id, lane.id))
            if lane.speed > limit + 1e-9:
                problems.append("{}: internal lane {} allows {} m/s, the roads {}".format(link.id, lane.id, lane.speed, limit))
    return problems


def signal_problems(plan: NetPlan, net: BuiltNet) -> List[str]:
    """Signal indices, phases and offsets of the built net that differ from the plan."""
    problems = []
    for name, program in plan.programs.items():
        for index, link in enumerate(plan.link_ids(name)):
            built = net.links.get(link)
            if built is None or (built.tl, built.signal) != (name, index):
                problems.append("{} should have signal {} of {}".format(link, index, name))
        if net.programs.get(name) != (program.offset, list(program.phases)):
            problems.append("{} has the program {}".format(name, net.programs.get(name)))
        problems += program_problems(plan.sites[name], program)
    if set(net.programs) != set(plan.programs):
        problems.append("the signals are {}".format(sorted(net.programs)))
    return problems


# --------------------------------------------------------------------------
# Conflicts (P4, P5, S13; plan, section 3.8)
# --------------------------------------------------------------------------
VEHICLE_WIDTH, VEHICLE_LENGTH, SIDE_BUFFER = 1.8, 5.0, 0.4
OPPOSING_LEFT_CLEARANCE = 3.2
DIVERGING, PARALLEL, MERGING, CROSSING, OPPOSING = (
    "same_source_diverging", "adjacent_parallel", "merging", "crossing", "opposing_insufficient_clearance")


class LinkPair(NamedTuple):
    a: BuiltLink
    b: BuiltLink
    conflict: str
    distance: float  # Between the centerlines inside the junction.
    opposing_lefts: bool
    green_together: bool
    foes: bool  # According to SUMO.


def _is_opposing(a: BuiltLink, b: BuiltLink) -> bool:
    return abs(angle_between(heading(*a.path[:2]), heading(*b.path[:2])) - 180) < 45


def classify_junction_conflicts(net: BuiltNet, junction: str) -> List[LinkPair]:
    """The class of every pair of links, from the drawn internal lanes. SUMO's foe matrix is only copied.

    Two paths cross if the swept envelopes of two vehicles, with ``SIDE_BUFFER`` between them, overlap.
    """
    links, green = net.links_at(junction), set()
    if junction in net.programs:
        for _, state in net.programs[junction][1]:
            on = [k.request for k in links if state[k.signal] in "Gg"]
            green |= {(i, j) for i in on for j in on if i < j}
    pairs = []
    for i, a in enumerate(links):
        for b in links[i + 1:]:
            distance = polyline_distance(a.path, b.path)
            opposing = a.turn == b.turn == "l" and _is_opposing(a, b)
            together = junction not in net.programs or (a.request, b.request) in green
            if a.id[:2] == b.id[:2]:
                conflict = DIVERGING
            elif a.id[2:] == b.id[2:]:
                conflict = MERGING
            elif distance < VEHICLE_WIDTH + SIDE_BUFFER:
                conflict = CROSSING
            elif opposing and together and distance < OPPOSING_LEFT_CLEARANCE:
                conflict = OPPOSING
            else:
                conflict = PARALLEL
            pairs.append(LinkPair(a, b, conflict, distance, opposing, together,
                                  net.junctions[junction].are_foes(a.request, b.request)))
    return pairs


SIDE_BY_SIDE_M = (3.0, 3.5)  # One lane is 3.2 m. The rest is for the curves and the two decimals of the net.


def side_by_side_foes(pairs: Iterable[LinkPair]) -> List[LinkPair]:
    """Pairs that SUMO calls foes although their paths stay a lane apart.

    netconvert does this for some links into neighbouring lanes of the same road, because a vehicle could change
    lanes there. It is stricter than the geometry, and harmless if the two never have green together.
    """
    return [p for p in pairs if p.foes and p.conflict == PARALLEL and p.a.id.to_edge == p.b.id.to_edge
            and abs(p.a.id.to_lane - p.b.id.to_lane) == 1 and SIDE_BY_SIDE_M[0] <= p.distance <= SIDE_BY_SIDE_M[1]
            and p.a.id.from_edge != p.b.id.from_edge and not p.green_together]


def conflict_problems(pairs: Iterable[LinkPair]) -> List[str]:
    """Pairs on which geometry, signals and SUMO's foe matrix do not agree, except ``side_by_side_foes``."""
    pairs = list(pairs)
    problems, tolerated = [], side_by_side_foes(pairs)
    for p in pairs:
        what = "{} and {} ({}, {:.2f} m)".format(p.a.id, p.b.id, p.conflict, p.distance)
        conflicting = p.conflict in (MERGING, CROSSING)
        if conflicting and not p.foes:
            problems.append("{} are no foes in SUMO".format(what))
        if p.foes and not conflicting and not any(p is q for q in tolerated):
            problems.append("{} are foes in SUMO".format(what))
        if conflicting and p.green_together:
            problems.append("{} have green together".format(what))
    return problems


def opposing_left_problems(pairs: Iterable[LinkPair]) -> List[str]:
    return ["{} and {}: {:.2f} m, foes: {}".format(p.a.id, p.b.id, p.distance, p.foes) for p in pairs
            if p.opposing_lefts and p.green_together and (p.distance < OPPOSING_LEFT_CLEARANCE or p.foes)]


# --------------------------------------------------------------------------
# Clearance (P6, S16)
# --------------------------------------------------------------------------
BRAKE = 4.5
ACCELERATIONS = (1.5, 2.05, 2.6)


def braking_distance(speed: float) -> float:
    """Of SUMO's Euler steps of 1 s: the speed falls by 4.5 m/s, then the vehicle moves."""
    total, speed = 0.0, speed - BRAKE
    while speed > 0:
        total, speed = total + speed, speed - BRAKE
    return total


@lru_cache(maxsize=None)
def clearing_steps(exit_distance: float, approach_speed: float, link_speed: float) -> Tuple[int, Dict[str, float]]:
    """Most seconds from yellow until the rear of a vehicle has passed ``exit_distance``, and that worst case.

    ``exit_distance`` starts at the stop line. All combinations are tried of a speed at the start of yellow
    from 0 to 1.2 times the limit, a distance from the line at which the vehicle can no longer stop, and an
    acceleration. A vehicle at rest or just starting is at the line itself. A vehicle that is faster than the
    link allows brakes as late as possible, as in SUMO.
    """
    cases = [(start, gap, acceleration)
             for start in np.append(np.arange(0, 1.2 * approach_speed, 0.25), 1.2 * approach_speed)
             for gap in np.append(np.arange(0, braking_distance(start), 0.5), braking_distance(start))
             for acceleration in ACCELERATIONS]
    start, gap, acceleration = np.array(cases).T
    speed, left, steps = start.copy(), gap.copy(), np.zeros(len(cases), int)
    cruising = np.maximum(approach_speed, start)
    while (moving := left > -(exit_distance + VEHICLE_LENGTH)).any():
        # Before the line: the highest speed v for which v^2 <= link^2 + 2 * brake * (left - v).
        late = np.sqrt(BRAKE ** 2 + link_speed ** 2 + 2 * BRAKE * np.maximum(left, 0)) - BRAKE
        late = np.minimum(np.maximum(late, np.minimum(link_speed, left)), cruising)
        speed = np.minimum(speed + acceleration, np.where(left > 0, late, link_speed))
        left = left - speed
        steps += moving
    worst = int(steps.argmax())
    return int(steps[worst]), dict(zip(("speed", "distance", "acceleration"), map(float, cases[worst])))


def conflict_exit(clearing: BuiltLink, entering: BuiltLink) -> float:
    """Where the path of ``clearing`` leaves the envelope of ``entering`` for the last time, from the stop line."""
    if clearing.id[2:] == entering.id[2:]:
        return clearing.length
    at = _positions(clearing.length, 0.05)
    near = distance_to_polyline(sample_polyline(clearing.path, at), entering.path) < VEHICLE_WIDTH + SIDE_BUFFER
    return float(at[near][-1]) if near.any() else 0.0


class Transition(NamedTuple):
    clearing: BuiltLink
    entering: BuiltLink
    available: int  # Seconds from the start of yellow to the next green.
    needed: int
    exit_distance: float
    worst_case: Dict[str, float]


def check_discrete_clearance(net: BuiltNet, junction: str) -> List[Transition]:
    """Every conflicting pair of which one link loses green and the other is the next to get it.

    The entering vehicle gets no credit: it counts as inside the conflict zone when its green starts.
    The cycle wraps around. A pair is safe if ``needed <= available``.
    """
    phases = net.programs[junction][1]
    conflicts = [(p.a, p.b) for p in classify_junction_conflicts(net, junction) if p.conflict in (MERGING, CROSSING)]
    found = []
    for clearing, entering in conflicts + [(b, a) for a, b in conflicts]:
        for n, (_, state) in enumerate(phases):
            following = phases[(n + 1) % len(phases)][1]
            if state[clearing.signal] not in "Gg" or following[clearing.signal] in "Gg":
                continue
            available, k = 0, (n + 1) % len(phases)
            while phases[k][1][entering.signal] not in "Gg" and phases[k][1][clearing.signal] not in "Gg":
                available, k = available + phases[k][0], (k + 1) % len(phases)
            if phases[k][1][entering.signal] not in "Gg":
                continue
            exit_distance = math.ceil(conflict_exit(clearing, entering) * 10) / 10
            needed, case = clearing_steps(exit_distance, net.lane(*clearing.id[:2]).speed, clearing.speed)
            found.append(Transition(clearing, entering, available, needed, exit_distance, case))
    return found


def clearance_problems(transitions: Iterable[Transition]) -> List[str]:
    return ["{} needs {} s before {}, has {} s".format(t.clearing.id, t.needed, t.entering.id, t.available)
            for t in transitions if t.needed > t.available]


# --------------------------------------------------------------------------
# Drawn geometry (P7: S11, S27, S29 and the gap of the diverters)
# --------------------------------------------------------------------------
LENGTH_TOLERANCE_M, TANGENT_TOLERANCE_DEG, DIVERTER_GAP_M = 1.0, 1.0, 5.0


def length_report(plan: NetPlan, net: BuiltNet) -> Dict[str, Any]:
    """S11. SUMO has one length per edge, so in a curve only the middle of the edge can be compared with it."""
    worst = {"straight": 0.0, "curved_edge": 0.0, "curved_lane_arc": 0.0}
    problems = []

    def check(kind, what, found, expected):
        worst[kind] = max(worst[kind], abs(found - expected))
        if abs(found - expected) > LENGTH_TOLERANCE_M:
            problems.append("{} ({}): {:.2f} m, expected {:.2f} m".format(what, kind, found, expected))

    for name, edge in plan.edges.items():
        lanes = net.edges[name]
        bends = [(plan.sites[s], arm) for s, arm in ((edge.from_site, edge.from_arm), (edge.to_site, edge.to_arm))
                 if plan.sites[s].is_bend]
        if not bends:
            for lane in lanes:
                check("straight", lane.id, lane.length, lane.drawn)
            continue
        if len({len(lane.shape) for lane in lanes}) != 1:
            problems.append("{}: its lanes have different numbers of points".format(name))
            continue
        middle = polyline_length(np.mean([lanes[0].shape, lanes[-1].shape], axis=0))
        for lane in lanes:
            check("curved_edge", lane.id, lane.length, middle)
        for site, arm in bends:
            radius, start = BEND_RADIUS[site.kind], np.array(bend_half(site, arm)[0])
            u = np.array(VECTORS[arm])
            w = np.array(VECTORS[next(a for a in site.arms if a != arm)])
            center = start + radius * w
            # A vehicle turns left if the arm it leaves by is one further than the arm it comes from.
            into = edge.to_site == site.name and edge.to_arm == arm
            other = next(a for a in site.arms if a != arm)
            left = ((other if into else arm) - (arm if into else other)) % 4 == TURNS["l"]
            for index, lane in enumerate(lanes):
                offset = (len(lanes) - index - 0.5) * LANE_WIDTH  # From the middle of the road to the right.
                steps = np.diff(lane.shape, axis=0)
                rays = lane.shape[:-1] + steps / 2 - center
                angles = np.degrees(np.arctan2(-rays @ u, -rays @ w))
                near = np.hypot(*rays.T) < radius + 2 * LANE_WIDTH + 1
                arc = float(np.hypot(*steps.T)[(angles > 0) & (angles < 45) & near].sum())
                check("curved_lane_arc", lane.id, arc, (radius + (offset if left else -offset)) * math.pi / 4)
    return {"worst_m": worst, "problems": problems}


def tangent_report(plan: NetPlan, net: BuiltNet) -> Dict[str, Any]:
    """S27: at the node of a bend, both roads and the link between them have the same direction, 45 degrees."""
    worst, problems = 0.0, []
    for link in net.links.values():
        site = plan.sites[link.junction]
        if not site.is_bend:
            continue
        before, after = net.lane(*link.id[:2]).shape, net.lane(*link.id[2:]).shape
        angles = [heading(before[-2], before[-1]), *(heading(a, b) for a, b in zip(link.path, link.path[1:])),
                  heading(after[0], after[1])]
        incoming = plan.edges[link.id.from_edge]
        u, w = np.array(VECTORS[incoming.to_arm]), np.array(VECTORS[plan.edges[link.id.to_edge].from_arm])
        ideal = heading(np.zeros(2), w - u)
        mismatch = max([angle_between(a, ideal) for a in angles] + [angle_between(a, b) for a, b in zip(angles, angles[1:])])
        worst = max(worst, mismatch)
        if mismatch > TANGENT_TOLERANCE_DEG:
            problems.append("{}: directions {}".format(link.id, [round(a, 2) for a in angles]))
    return {"worst_deg": worst, "problems": problems}


def diverter_gap(plan: NetPlan, net: BuiltNet) -> Optional[float]:
    """Smallest distance between the road edges of the two halves of a diverter. None without a diverter."""
    gaps = []
    halves = [s for s in plan.sites.values() if s.kind.startswith("diverter")]
    for i, a in enumerate(halves):
        for b in halves[i + 1:]:
            if (a.x, a.y) != (b.x, b.y):
                continue
            shapes = [[lane.shape for e in plan.edges.values() if s.name in (e.from_site, e.to_site) for lane in net.edges[e.id]]
                      + [k.path for k in net.links_at(s.name)] for s in (a, b)]
            gaps += [polyline_distance(p, q, 0.25) - LANE_WIDTH for p in shapes[0] for q in shapes[1]]
    return min(gaps) if gaps else None


def swept_path_excess(net: BuiltNet, link: BuiltLink) -> float:
    """S29: how far a 5.0 m x 1.8 m vehicle leaves the junction and its two lanes, in metres.

    The vehicle is a rectangle whose front and rear are on the path, as SUMO places it.
    """
    before, after = net.lane(*link.id[:2]), net.lane(*link.id[2:])
    lead, tail = min(before.drawn, 2 * VEHICLE_LENGTH), min(after.drawn, 2 * VEHICLE_LENGTH)
    whole = join_polylines([before.shape, link.path, after.shape])
    fronts = np.arange(before.drawn - lead + VEHICLE_LENGTH, before.drawn + link.length + tail, 0.1)
    front, rear = sample_polyline(whole, fronts), sample_polyline(whole, fronts - VEHICLE_LENGTH)
    along = front - rear
    along /= np.hypot(*along.T)[:, None]
    side = np.stack([-along[:, 1], along[:, 0]], axis=1) * VEHICLE_WIDTH / 2
    outline = np.concatenate([rear + (front - rear) * t + s * side for t in np.linspace(0, 1, 11) for s in (1, -1)])
    polygon = net.junctions[link.junction].shape
    outline = outline[~inside_polygon(outline, polygon)]
    if not len(outline):
        return 0.0
    border = np.concatenate([polygon, polygon[:1]])
    return max(float(np.min([distance_to_polyline(outline, border), *(
        distance_to_polyline(outline, lane.shape) - lane.width / 2 for lane in (before, after))], axis=0).max()), 0.0)


SWEPT_TOLERANCE_M = 0.02  # The net has two decimals.


def swept_path_problems(net: BuiltNet) -> List[str]:
    found = {link.id: swept_path_excess(net, link) for link in net.links.values()}
    return ["{}: a vehicle is {:.2f} m outside".format(k, v) for k, v in found.items() if v > SWEPT_TOLERANCE_M]
