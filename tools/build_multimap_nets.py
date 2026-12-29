"""Build, check and publish the two maps of the multi-map study (Phase 1 Plan v3, stages MM-1 and MM-2).

    # Build and check without publishing
    .venv/bin/python -B tools/build_multimap_nets.py --map all --stage-only runs_multimap/<new directory>
    # Publish to configurations/multimap/
    .venv/bin/python -B tools/build_multimap_nets.py --map all --publish
    # Compare the published files with a fresh build; writes nothing to configurations/
    .venv/bin/python -B tools/build_multimap_nets.py --map all --check-only
    # Sensitivity net with all offsets at 0. It is never published
    .venv/bin/python -B tools/build_multimap_nets.py --map A --zero-offsets --stage-only runs_multimap/<new directory>

The design is in ``tools/multimap_geometry.py``, the static gate in ``tools/audit_multimap.py``. This file adds the
signal offsets, the drawing, and a publication that leaves either the old or the new set of files after a crash.

Exit codes: 0 success, 1 failed check, 2 bad input, path or tool version.
"""

import argparse
import contextlib
import fcntl
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

sys.dont_write_bytecode = True  # Before the imports below: some .pyc files are tracked by git.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import audit_multimap as aud  # noqa: E402
from tools import multimap_geometry as mg  # noqa: E402
from tools import multimap_provenance as mp  # noqa: E402
from tools.build_fixed_nyc_map import (  # noqa: E402
    SUMO_VERSION, BuildError, InputError, find_binary, find_sumo_home, fsync_directory, json_bytes, prepare_environment,
    sha256_bytes, sha256_path, write_durable)
from tools.multimap_protocol import MULTIMAP_ROOT, canonical_sha256  # noqa: E402
from tools.prototype_junctions import state_at  # noqa: E402

REPORT_SCHEMA_VERSION, OFFSETS_SCHEMA_VERSION = 1, 1
PUBLISHED = "configurations/multimap"
STAGING_ROOT = "configurations/.build_multimap"
STEMS = {"A": "map_a_arterial_grid", "B": "map_b_river_bridges"}
# In the order of installation. The report has the hashes of the others, so it marks a complete map.
SUFFIXES = {"net": ".net.xml", "svg": ".svg", "offsets": ".offsets.json", "report": ".build_report.json"}
SCRIPTS = ("tools/build_multimap_nets.py", "tools/multimap_geometry.py", "tools/audit_multimap.py", "tools/audit_map.py",
           "tools/build_fixed_nyc_map.py", "tools/prototype_junctions.py", "core/demand_manifest.py")


# --------------------------------------------------------------------------
# Signal offsets (plan, section 3.9)
# --------------------------------------------------------------------------
NORTH, EAST, SOUTH, WEST = range(4)
# Line, priority, declared direction. Within a priority, horizontal lines come before vertical ones. The two inner
# collectors of map A have the place of the bridge row, which map A does not have.
STRAIGHT_LINES: Dict[str, Tuple[Tuple[str, str, int], ...]] = {
    "A": (("H2", "arterial", EAST), ("H6", "arterial", WEST), ("V2", "arterial", NORTH), ("V6", "arterial", SOUTH),
          ("H4", "collector", EAST), ("V4", "collector", NORTH)),
    "B": (("H2", "arterial", EAST), ("W3", "arterial", NORTH), ("E2", "arterial", SOUTH), ("H4", "bridge row", WEST),
          ("W4", "riverfront", NORTH), ("E1", "riverfront", SOUTH))}
# Counterclockwise around the map, or around each district of map B. The sites of a ring start with its prefix.
RINGS: Dict[str, Tuple[Tuple[str, str, Tuple[Tuple[str, int], ...]], ...]] = {
    "A": (("perimeter", "V", (("H1", EAST), ("V7", NORTH), ("H7", WEST), ("V1", SOUTH))),),
    "B": (("perimeter west", "W", (("H1", EAST), ("W4", NORTH), ("H5", WEST), ("W1", SOUTH))),
          ("perimeter east", "E", (("H1", EAST), ("E4", NORTH), ("H5", WEST), ("E1", SOUTH))))}
OFFSET_RULE = (
    "Lines are processed by priority: arterial, bridge row (map A: inner collectors), riverfront, perimeter; horizontal "
    "before vertical. A signal belongs to the first line that has a reference movement there. Its reference green starts "
    "when a vehicle arrives that left the previous signal of the line at the start of that signal's green for the line and "
    "drove at the posted speed between the centers of the junctions. Signals before the first one that a line of higher "
    "priority has set are counted back from it. If there is none, the first signal has its reference green at 0 s. The "
    "reference movement goes from road to road along the line. Where a line ends at a T-junction, it is the stem, which has "
    "one green for both turns; where it starts at one, the line has no movement there. All sums use unrounded offsets, "
    "which are rounded once, half up, to whole seconds modulo 90.")


class Line(NamedTuple):
    name: str
    priority: str
    direction: str
    edges: Tuple[mg.PlannedEdge, ...]
    closed: bool


class Stop(NamedTuple):
    """A signal on a line, with the movement that the wave uses."""
    signal: str
    arm: int
    turn: str
    travel: float  # Seconds at the posted speed since the start of the line.


def _straight(plan: mg.NetPlan, line: str, direction: int, prefix: str = "") -> List[mg.PlannedEdge]:
    dx, dy = mg.VECTORS[direction]
    edges = [e for e in plan.edges.values()
             if e.id.split("_")[1] == line and e.from_arm == direction and e.from_site.startswith(prefix)
             and e.to_site.startswith(prefix)]
    return sorted(edges, key=lambda e: plan.sites[e.from_site].x * dx + plan.sites[e.from_site].y * dy)


def declared_lines(key: str, plan: mg.NetPlan) -> List[Line]:
    names = ("north", "east", "south", "west")
    lines = [Line(name, priority, names[way], tuple(_straight(plan, name, way)), False)
             for name, priority, way in STRAIGHT_LINES[key]]
    for name, prefix, sides in RINGS[key]:
        edges = [e for line, way in sides for e in _straight(plan, line, way, prefix)]
        lines.append(Line(name, "perimeter", "counterclockwise", tuple(edges), True))
    for line in lines:
        ends = list(zip(line.edges, line.edges[1:])) + [(line.edges[-1], line.edges[0])] * line.closed
        if any(a.to_site != b.from_site for a, b in ends):
            raise BuildError("The roads of line {} are not connected".format(line.name))
    return lines


def edge_seconds(plan: mg.NetPlan, edge: mg.PlannedEdge) -> float:
    """Between the centers of its junctions. In a bend, along the arc."""
    points = mg.edge_centerline(plan, edge)
    return sum(math.dist(a, b) for a, b in zip(points, points[1:])) / mg.ROAD_CLASSES[edge.road_class].speed


def line_stops(plan: mg.NetPlan, line: Line) -> List[Stop]:
    """The signals along a line, in driving order."""
    stops, travel = [], 0.0
    first = plan.sites[line.edges[0].from_site]
    opposite = (line.edges[0].from_arm + 2) % 4
    if not line.closed and first.signalized and opposite in first.arms:
        stops.append(Stop(first.name, opposite, "s", 0.0))
    for n, edge in enumerate(line.edges):
        travel += edge_seconds(plan, edge)
        site = plan.sites[edge.to_site]
        if not site.signalized:
            continue
        turns = {k.turn: k.to_arm for k in site.links() if k.arm == edge.to_arm}
        if n + 1 < len(line.edges) or line.closed:
            leaves_by = line.edges[(n + 1) % len(line.edges)].from_arm
            turn = next(t for t, to_arm in turns.items() if to_arm == leaves_by)
        else:
            turn = next(t for t in "srl" if t in turns)
        stops.append(Stop(site.name, edge.to_arm, turn, travel))
    return stops


def movement_links(site: mg.Site, arm: int, turn: str) -> List[int]:
    return [i for i, k in enumerate(site.links()) if (k.arm, k.turn) == (arm, turn)]


def green_start(program: mg.SignalProgram, link: int) -> int:
    """Seconds from the start of the first phase to the start of the only green of a link."""
    starts, at = [], 0
    for n, (seconds, state) in enumerate(program.phases):
        if state[link] == "G" and program.phases[n - 1][1][link] != "G":
            starts.append(at)
        at += seconds
    if len(starts) != 1:
        raise BuildError("Link {} of template {} has {} greens".format(link, program.template, len(starts)))
    return starts[0]


def round_offset(raw: float) -> int:
    return int(math.floor(raw + 0.5)) % mg.CYCLE


def offset_schedule(key: str, plan: mg.NetPlan) -> Dict[str, Any]:
    """Raw and rounded offsets of all signals, with everything they follow from. ``plan`` needs its programs."""
    signals: Dict[str, Dict[str, Any]] = {}
    lines = []
    for line in declared_lines(key, plan):
        stops = line_stops(plan, line)
        starts = [green_start(plan.programs[s.signal], movement_links(plan.sites[s.signal], s.arm, s.turn)[0]) for s in stops]
        whole = sum(edge_seconds(plan, e) for e in line.edges)
        known = [n for n, s in enumerate(stops) if s.signal in signals]
        first = known[0] if known else 0

        def clock(n):
            """When the green for this line starts at a signal that has its offset."""
            return (signals[stops[n].signal]["raw_offset_s"] + starts[n]) % mg.CYCLE

        def fix(n, green, source):
            stop, site, program = stops[n], plan.sites[stops[n].signal], plan.programs[stops[n].signal]
            raw = (green - starts[n]) % mg.CYCLE
            links = movement_links(site, stop.arm, stop.turn)
            ids = [plan.link_ids(site.name)[i] for i in links]
            signals[site.name] = {
                "junction_type": site.kind, "template": program.template, "intergreen_s": program.intergreen,
                "greens_s": list(program.greens), "phases": [{"duration_s": d, "state": s} for d, s in program.phases],
                "line": line.name, "priority": line.priority, "direction": line.direction,
                "reference_movement": {"from_edge": ids[0].from_edge, "to_edge": ids[0].to_edge, "turn": stop.turn, "links": links},
                "reference_green_start_in_program_s": starts[n],
                "synchronized_with": None if source is None else stops[source].signal,
                "raw_offset_s": raw, "offset": round_offset(raw)}

        if not known and stops:
            fix(0, 0.0, None)
        # Forward from the first known signal, around the ring if there is one; then back to the start of the line.
        order = list(range(first + 1, len(stops))) + (list(range(first)) if line.closed else [])
        before = first
        for n in order:
            if stops[n].signal not in signals:
                travel = stops[n].travel - stops[before].travel + (whole if n < before else 0.0)
                fix(n, clock(before) + travel, before)
            before = n
        if not line.closed:
            for n in range(first - 1, -1, -1):
                fix(n, clock(n + 1) - (stops[n + 1].travel - stops[n].travel), n + 1)
        lines.append({"name": line.name, "priority": line.priority, "direction": line.direction,
                      "seconds_at_posted_speed": round(whole, 6), "epoch_s": round(clock(0), 6),
                      "stops": [{"signal": s.signal, "travel_s": round(s.travel, 6), "green_start_s": round(clock(n), 6),
                                 "sets_offset": signals[s.signal]["line"] == line.name} for n, s in enumerate(stops)]})
    missing = sorted(set(plan.programs) - set(signals))
    if missing:
        raise BuildError("No declared line sets the offset of {}".format(missing))
    for row in signals.values():
        row["raw_offset_s"] = round(row["raw_offset_s"], 6)
    table = {"schema_version": OFFSETS_SCHEMA_VERSION, "map": plan.name, "policy": "progression", "cycle_s": mg.CYCLE,
             "priorities": list(dict.fromkeys(line["priority"] for line in lines)), "rule": OFFSET_RULE, "lines": lines, "signals": dict(sorted(signals.items()))}
    if key == "A":
        corners = [plan.sites[s] for s in ("V2H2", "V6H2", "V6H6", "V2H6")]
        loop = sum(math.dist((a.x, a.y), (b.x, b.y)) for a, b in zip(corners, corners[1:] + corners[:1]))
        seconds = loop / mg.ROAD_CLASSES["A"].speed
        table["arterial_loop"] = {"length_m": loop, "seconds_at_posted_speed": round(seconds, 2),
                                  "residual_over_two_cycles_s": round(seconds - 2 * mg.CYCLE, 2)}
    return table


def zero_schedule(table: Mapping[str, Any]) -> Dict[str, Any]:
    """The same signals with offset 0, for the sensitivity report of the plan."""
    rows = {name: {**row, "raw_offset_s": 0.0, "offset": 0, "synchronized_with": None} for name, row in table["signals"].items()}
    return {"schema_version": OFFSETS_SCHEMA_VERSION, "map": table["map"], "policy": "all-zero", "cycle_s": mg.CYCLE,
            "rule": "All offsets are 0. Only for the sensitivity report, never for the study itself.", "signals": rows}


# --------------------------------------------------------------------------
# Live check of the signals
# --------------------------------------------------------------------------
LIVE_SECONDS = 2 * mg.CYCLE + 1
_WORKER_FLAG = "--live-signal-worker"


def live_signal_worker(net: str, output: str) -> None:
    """In a process of its own: the states of all signals in every second. The simulation has no vehicles."""
    import libsumo
    libsumo.start(["sumo", "-n", net, "--no-step-log", "--step-length", "1", "--end", str(LIVE_SECONDS + 1)])
    try:
        names = sorted(libsumo.trafficlight.getIDList())
        states: Dict[str, List[str]] = {name: [] for name in names}
        links = {name: [[list(k[:2]) for k in group] for group in libsumo.trafficlight.getControlledLinks(name)] for name in names}
        for _ in range(LIVE_SECONDS):
            # After the step from t to t + 1, SUMO reports the state that ruled this step.
            libsumo.simulationStep()
            for name in names:
                states[name].append(libsumo.trafficlight.getRedYellowGreenState(name))
        result = {"version": libsumo.getVersion()[1], "states": states, "links": links}
    finally:
        libsumo.close()
    Path(output).write_text(json.dumps(result), encoding="utf-8")


def observe_signals(net: bytes, tmp_root) -> Dict[str, Any]:
    with aud.temporary_directory(tmp_root, "live_") as work:
        (work / "net.net.xml").write_bytes(net)
        command = [sys.executable, "-B", str(Path(__file__).resolve()), _WORKER_FLAG, "net.net.xml", "live.json"]
        done = subprocess.run(command, cwd=work, env=mp.multimap_worker_env(), capture_output=True, text=True)
        if done.returncode != 0 or not (work / "live.json").is_file():
            raise BuildError("The live check of the signals failed: {}".format((done.stdout + done.stderr)[-1500:]))
        return json.loads((work / "live.json").read_text(encoding="utf-8"))


def add_live_onsets(plan: mg.NetPlan, table: Dict[str, Any], live: Mapping[str, Any]) -> List[str]:
    """Compare every second of every signal with the plan. Writes the observed onsets into the table."""
    problems = []
    if SUMO_VERSION not in live["version"].split():
        problems.append("libsumo is {}".format(live["version"]))
    if set(live["states"]) != set(plan.programs) or set(table["signals"]) != set(plan.programs):
        return problems + ["the simulation has other signals than the plan"]
    for name, row in table["signals"].items():
        states, program = live["states"][name], plan.programs[name]
        wanted = [[["{}_{}".format(*k[:2]), "{}_{}".format(*k[2:])]] for k in plan.link_ids(name)]
        if live["links"][name] != wanted:
            problems.append("{} controls other links than planned".format(name))
        wrong = [t for t, state in enumerate(states) if state != state_at(program, t)]
        if wrong or len(states) != LIVE_SECONDS:
            problems.append("{} has another state than planned at {} s".format(name, wrong[:5]))

        def onsets(is_on):
            return [t for t in range(1, len(states)) if is_on(states[t]) and not is_on(states[t - 1])]

        greens = {tuple(onsets(lambda state, k=k: state[k] == "G")) for k in row["reference_movement"]["links"]}
        starts = onsets(lambda state: state == program.phases[0][1])
        expected = (row["offset"] + row["reference_green_start_in_program_s"]) % mg.CYCLE
        if len(greens) != 1 or not starts or not min(greens):
            problems.append("{}: green onsets {}, program starts {}".format(name, sorted(greens), starts))
            continue
        # Counted within the cycle: a green that is on at 0 s is seen to start one cycle later.
        green = {t % mg.CYCLE for t in min(greens)}
        start = {t % mg.CYCLE for t in starts}
        row["planned_green_onset_s"] = expected
        row["observed_green_onset_s"] = min(green)
        row["observed_program_start_s"] = min(start)
        if green != {expected} or start != {row["offset"]}:
            problems.append("{}: green from {} s, planned {}; program from {} s, planned {}".format(
                name, sorted(green), expected, sorted(start), row["offset"]))
    return problems


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
class Style(NamedTuple):
    label: str
    color: str
    dash: str = ""


# Three hues that differ for color-blind readers as well, and a gray. The crossings of the river share one hue: they
# are told apart by their width, their dashes and a label.
STYLES = {"A": Style("Arterial", "#257de0"), "C": Style("Collector", "#00b894"), "L": Style("Local street", "#9c9c9c"),
          "XB": Style("Main bridge", "#f47230"), "XN": Style("Narrow bridge", "#f47230"),
          "BY": Style("Bypass", "#f47230", "26 5")}
INK, INK_2, SURFACE, WATER = "#191919", "#666666", "#ffffff", "#e3eef8"
MARGIN, LEGEND_WIDTH = 90, 300
ARROWS = {"north": "↑", "east": "→", "south": "↓", "west": "←"}


def _number(value: float) -> str:
    return "{:.2f}".format(value + 0.0).rstrip("0").rstrip(".")


def render_svg(key: str, plan: mg.NetPlan, table: Mapping[str, Any]) -> bytes:
    """One metre is one unit. Roads have their real width, for both directions together."""
    width = max(s.x for s in plan.sites.values())
    height = max(s.y for s in plan.sites.values())
    left, top = MARGIN, MARGIN + 20
    total = (left + width + MARGIN + LEGEND_WIDTH, top + height + MARGIN)

    def at(x, y):
        return left + x, top + height - y

    def text(x, y, content, size=11, color=INK, anchor="start", weight="normal", halo=False):
        style = ' stroke="{}" stroke-width="3" paint-order="stroke" stroke-linejoin="round"'.format(SURFACE) if halo else ""
        return '<text x="{}" y="{}" font-size="{}" fill="{}" text-anchor="{}" font-weight="{}"{}>{}</text>'.format(
            _number(x), _number(y), size, color, anchor, weight, style, escape(content))

    def road(points, road_class, title):
        style = STYLES[road_class]
        lanes, speed = mg.ROAD_CLASSES[road_class]
        path = " ".join("{},{}".format(*map(_number, p)) for p in points)
        return ('<polyline points="{}" fill="none" stroke="{}" stroke-width="{}"{}><title>{}</title></polyline>'.format(
            path, style.color, _number(2 * lanes * mg.LANE_WIDTH), ' stroke-dasharray="{}"'.format(style.dash) if style.dash else "",
            escape("{}: {}, {} lanes per direction, {} m/s".format(title, style.label, lanes, speed))))

    title = {"A": "Map A: arterial grid", "B": "Map B: river bridges"}[key]
    if table["policy"] != "progression":
        title += " (sensitivity net, all offsets 0)"
    rows = ['<?xml version="1.0" encoding="UTF-8"?>',
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {0} {1}" width="{0}" height="{1}" '
            'font-family="Helvetica, Arial, sans-serif">'.format(*map(_number, total)),
            "<title>{}</title>".format(escape(title)),
            '<rect width="100%" height="100%" fill="{}"/>'.format(SURFACE)]
    rows.append(text(left, 34, title, 22, weight="bold"))
    rows.append(text(left, 54, "{} directed roads, {} signals with a {} s cycle. Label of a signal: template, offset in seconds.".format(
        len(plan.edges), len(plan.programs), mg.CYCLE), 13, INK_2))
    if key == "B":
        x0, x1 = left + 515, left + 785  # Between the riverfront roads, 300 m apart.
        rows.append('<rect id="river" x="{}" y="{}" width="{}" height="{}" fill="{}"/>'.format(
            _number(x0), _number(top - 40), _number(x1 - x0), _number(height + 80), WATER))
        rows.append(text((x0 + x1) / 2, top + height + 24, "River", 14, INK_2, "middle"))

    # Narrow roads first, so wide ones cover their ends at the junctions.
    for street in sorted(plan.streets, key=lambda s: (mg.ROAD_CLASSES[s.road_class].lanes, s.line, s.a)):
        edge = plan.edges[plan.edge_out_of[street.a, street.arm]]
        rows.append(road([at(*p) for p in mg.edge_centerline(plan, edge)], street.road_class,
                         "{} from {} to {}".format(street.line, street.a, street.b)))
    if key == "B":
        for x, y, content in ((650, 190, "Main bridge XB"), (650, 510, "Narrow bridge XN"), (650, 950, "Bypass BY")):
            rows.append(text(at(x, y)[0], at(x, y)[1] - 14, content, 13, INK, "middle", halo=True))

    # The declared direction of each line at the edge of the map.
    directions = {line["name"]: line["direction"] for line in table.get("lines", ()) if line["direction"] in ARROWS}
    seen = set()
    for street in plan.streets:
        if street.line == "BY" or street.line in seen:
            continue
        seen.add(street.line)
        site, content = plan.sites[street.a], "{} {}".format(street.line, ARROWS.get(directions.get(street.line), "")).strip()
        if street.arm == EAST:
            rows.append(text(left - 30, at(0, site.y)[1] + 4, content, 13, INK, "end", "bold"))
        else:
            rows.append(text(at(site.x, 0)[0], top + height + 44, content, 13, INK, "middle", "bold"))

    for name in sorted(plan.sites):
        site = plan.sites[name]
        x, y = at(site.x, site.y)
        if site.signalized:
            row = table["signals"][name]
            rows.append('<circle cx="{}" cy="{}" r="5" fill="{}" stroke="{}" stroke-width="2"><title>{}</title></circle>'.format(
                _number(x), _number(y), INK, SURFACE, escape("{}: {}, template {}, greens {} s, offset {} s, set by {}".format(
                    name, site.kind, row["template"], "/".join(map(str, row["greens_s"])), row["offset"], row["line"]))))
            rows.append(text(x + 13, y - 24, name, 10, INK_2, halo=True))
            rows.append(text(x + 13, y - 12, "{}, {}".format(row["template"], row["offset"]), 11, INK, weight="bold", halo=True))
    for x, y, kind in sorted({(s.x, s.y, s.kind) for s in plan.sites.values() if s.kind.startswith("diverter")}):
        px, py = at(x, y)
        rows.append(text(px + 14, py - 12, "Diverter {}".format({"diverter-alpha": "α", "diverter-beta": "β"}[kind]), 11, INK,
                         weight="bold", halo=True))

    # Legend and scale.
    x, y = left + width + MARGIN - 10, top + 10
    rows.append(text(x, y, "Road class (lanes per direction)", 13, INK, weight="bold"))
    for road_class in mg.ROAD_CLASSES:
        if not any(s.road_class == road_class for s in plan.streets):
            continue
        y += 28
        lanes, speed = mg.ROAD_CLASSES[road_class]
        rows.append(road([(x, y - 4), (x + 57, y - 4)], road_class, "Legend"))
        rows.append(text(x + 70, y, "{} {}: {} lane{}, {} m/s".format(
            road_class, STYLES[road_class].label, lanes, "s" * (lanes > 1), speed), 12, INK_2))
    y += 30
    rows.append('<circle cx="{}" cy="{}" r="5" fill="{}"/>'.format(_number(x + 28), _number(y - 4), INK))
    rows.append(text(x + 70, y, "Signal", 12, INK_2))
    if directions:
        y += 28
        rows.append(text(x + 28, y, "→", 14, INK, "middle", "bold"))
        rows.append(text(x + 70, y, "Direction of the green wave;", 12, INK_2))
        rows.append(text(x + 70, y + 15, "counterclockwise on the perimeter", 12, INK_2))
        y += 15
    y += 40
    rows.append('<path d="M{0},{1} v8 h200 v-8" fill="none" stroke="{2}" stroke-width="2"/>'.format(_number(x), _number(y), INK))
    rows.append(text(x + 100, y + 24, "200 m", 12, INK_2, "middle"))
    return ("\n".join(rows) + "\n</svg>\n").encode("utf-8")


# --------------------------------------------------------------------------
# One map
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MapBuild:
    """A map that passed every check. ``files`` has file name -> content in the order of installation."""
    key: str
    net_sha256: str
    files: Mapping[str, bytes]


def path_leaks(data: bytes) -> List[str]:
    """Local paths and times, which would make a build depend on where and when it ran."""
    text = data.decode("utf-8")
    patterns = [r"/(?:tmp|home|Users|root|var|mnt)/[^\s\"<]*", r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", re.escape(str(REPO)),
                re.escape(MULTIMAP_ROOT.name) + "/", r"[A-Za-z]:\\\\"]
    return [m.group(0) for p in patterns for m in re.finditer(p, text)]


@lru_cache(maxsize=None)
def tool_versions() -> Dict[str, Dict[str, str]]:
    """Version and SHA-256 of everything that wrote or checked the nets."""
    tools = {}
    for name in ("netconvert", "sumo", "duarouter"):  # ``find_binary`` refuses other versions.
        tools[name] = {"version": SUMO_VERSION, "sha256": sha256_path(find_binary(name))}
    for name in ("libsumo", "sumolib"):
        distribution = importlib.metadata.distribution(name)
        if distribution.version != SUMO_VERSION:
            raise InputError("{} has version {}, need {}".format(name, distribution.version, SUMO_VERSION))
        files = {str(f): sha256_path(distribution.locate_file(f)) for f in distribution.files
                 if f.parts[0] == name and f.suffix in (".py", ".so", ".pyd")}
        if not files:
            raise InputError("No files of {} were found".format(name))
        tools[name] = {"version": distribution.version, "sha256_of_file_hashes": canonical_sha256(files)}
    tools["randomTrips.py"] = {"version": "copy in the repository, used for background trips",
                               "sha256": sha256_path(REPO / "randomTrips.py")}
    tools["randomTrips.py of SUMO"] = {"version": SUMO_VERSION,
                                       "sha256": sha256_path(Path(find_sumo_home()) / "tools" / "randomTrips.py")}
    return tools


def file_names(key: str, zero_offsets: bool = False) -> Dict[str, str]:
    stem = STEMS[key] + ("_zero_offsets" if zero_offsets else "")
    return {kind: stem + suffix for kind, suffix in SUFFIXES.items()}


def build_map(key: str, zero_offsets: bool = False, tmp_root=MULTIMAP_ROOT / "tmp") -> MapBuild:
    """Build twice, check, and describe one map. Raises ``BuildError`` if any check fails."""
    def design():
        table = offset_schedule(key, aud.map_plan(key))
        table = zero_schedule(table) if zero_offsets else table
        return aud.map_plan(key, aud.offset_values(table)), table

    results = []
    for prefix in ("first_", "again_"):  # Everything from the start, in two unrelated directories.
        plan, table = design()
        with aud.temporary_directory(tmp_root, prefix) as work:
            results.append((mg.build_net(plan, work / "net"), json_bytes(table), render_svg(key, plan, table)))
    if results[0] != results[1]:
        raise BuildError("Two builds of map {} differ".format(key))
    net, _, svg = results[0]

    problems = add_live_onsets(plan, table, observe_signals(net, tmp_root))
    if problems:
        raise BuildError("Live check of the signals: {}".format("; ".join(problems[:5])))
    with aud.temporary_directory(tmp_root, "gate_") as work:
        (work / "net.net.xml").write_bytes(net)
        audit = aud.audit_map(work / "net.net.xml", plan, table, True, tmp_root)
    if not audit["ok"]:
        raise BuildError("Map {} fails the static gate:\n{}".format(key, aud.format_result(audit)))

    names = file_names(key, zero_offsets)
    files = {names["net"]: net, names["svg"]: svg, names["offsets"]: json_bytes(table)}
    report = {
        "schema_version": REPORT_SCHEMA_VERSION, "map": key, "name": plan.name, "stage": "MM-1/MM-2, stage 1 of the publication",
        "offset_policy": table["policy"],
        "files": {name: {"sha256": sha256_bytes(data), "bytes": len(data)} for name, data in files.items()},
        "tools": tool_versions(), "scripts": {name: sha256_path(REPO / name) for name in SCRIPTS},
        "netconvert_flags": list(mg.NETCONVERT_FLAGS),
        "signals": {"count": len(plan.programs), "live_green_onsets_as_planned": len(plan.programs),
                    "locked_all_red_s": dict(sorted(mg.LOCKED_ALL_RED.items()))},
        "double_build_identical": True, "static_gate": audit}
    files[names["report"]] = json_bytes(report)
    for name, data in files.items():
        if path_leaks(data):
            raise BuildError("{} has local paths or times: {}".format(name, path_leaks(data)[:3]))
    return MapBuild(key, sha256_bytes(net), files)


# --------------------------------------------------------------------------
# Transaction
# --------------------------------------------------------------------------
PREPARED, INSTALLING, COMMITTED, ROLLING_BACK = "PREPARED", "INSTALLING", "COMMITTED", "ROLLING_BACK"
JOURNAL = "journal.json"


def install_file(source: Path, target: Path) -> None:
    """One replacement of a publication. Separate, so that tests can make it fail."""
    os.replace(source, target)
    fsync_directory(target.parent)


def restore_file(source: Path, target: Path) -> None:
    """The same for a rollback."""
    os.replace(source, target)
    fsync_directory(target.parent)


def _hash_or_none(path: Path) -> Optional[str]:
    return sha256_path(path) if path.is_file() else None


class Transaction:
    """Replaces several files so that a crash leaves either the old or the new set, once ``recover`` has run.

    PREPARED: new files and backups are on disk, nothing is installed. INSTALLING: files are being replaced, or not
    all checks before the commit are done. COMMITTED: all are in place and verified. ROLLING_BACK: the old files are being
    restored, so the new set can no longer be accepted. The journal is deleted before the backups, and only after all
    files of one set were verified. If there is a file that belongs to neither set, nothing is deleted.
    """

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.staging = self.root / STAGING_ROOT

    def target(self, relative: str) -> Path:
        """The place of a file below the root. Refuses symlinks on the way."""
        path = self.root / relative
        if path.is_symlink() or path.resolve() != path:
            raise BuildError("{} is or goes through a symlink".format(relative))
        return path

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        self.target(STAGING_ROOT).mkdir(parents=True, exist_ok=True)
        # Always, because a crash may have come between the creation and this.
        fsync_directory(self.staging.parent)
        fsync_directory(self.root)
        with open(self.staging / "lock", "a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise BuildError("Another publication holds the lock in {}".format(STAGING_ROOT)) from None
            yield  # Closing the file releases the lock.

    def journals(self) -> List[Path]:
        return sorted(self.staging.glob("*/" + JOURNAL)) if self.staging.is_dir() else []

    @staticmethod
    def _write_journal(folder: Path, journal: Dict[str, Any], state: str) -> None:
        journal["state"] = state
        write_durable(folder / JOURNAL, json_bytes(journal))

    def publish(self, files: Mapping[str, bytes], before_commit: Callable[[], None] = lambda: None) -> None:
        """Install ``files``, relative path -> content, in this order. Needs the lock and a finished recovery.

        ``before_commit`` is called when all are in place. If it raises, or if a file is not the installed one any more
        after it, the old files are restored.
        """
        folder = self.staging / canonical_sha256({k: sha256_bytes(v) for k, v in files.items()})[:16]
        folder.mkdir()
        entries = []
        try:
            for relative, data in files.items():
                target, staged = self.target(relative), folder / "new" / relative
                staged.parent.mkdir(parents=True, exist_ok=True)
                write_durable(staged, data)
                old = _hash_or_none(target)
                if old is not None:
                    backup = folder / "old" / relative
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    write_durable(backup, target.read_bytes())
                entries.append({"path": relative, "new": sha256_bytes(data), "old": old})
            for directory in sorted(p for p in folder.rglob("*") if p.is_dir()):
                fsync_directory(directory)
            fsync_directory(folder)
            fsync_directory(self.staging)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)  # Nothing is installed yet.
            raise
        created = sorted({p.as_posix() for e in entries for p in Path(e["path"]).parents
                          if p != Path(".") and not (self.root / p).exists()})
        journal = {"entries": entries, "created_directories": created}
        try:
            self._write_journal(folder, journal, PREPARED)
            for name in created:  # Sorted, so parents come first.
                (self.root / name).mkdir()
                fsync_directory((self.root / name).parent)
            self._write_journal(folder, journal, INSTALLING)
            for entry in entries:
                install_file(folder / "new" / entry["path"], self.root / entry["path"])
            if not self._all_installed(journal):
                raise BuildError("The installed files do not match the build")
            before_commit()
            if not self._all_installed(journal):  # Again, because ``before_commit`` takes a while.
                raise BuildError("An installed file was changed before the commit")
            self._write_journal(folder, journal, COMMITTED)
        except (Exception, KeyboardInterrupt):
            self._roll_back(folder, journal)
            raise
        self._clean(folder)

    def _mismatches(self, journal: Mapping[str, Any], generation: str) -> List[str]:
        """Files that are not those of the "new" or "old" set."""
        return [e["path"] for e in journal["entries"] if _hash_or_none(self.target(e["path"])) != e[generation]]

    def _all_installed(self, journal: Mapping[str, Any]) -> bool:
        return not self._mismatches(journal, "new")

    def _by_hand(self, folder: Path, what: str) -> BuildError:
        return BuildError("{}. Resolve it by hand; the journal and the backups are in {}".format(
            what, folder.relative_to(self.root)))

    @staticmethod
    def _clean(folder: Path) -> None:
        with contextlib.suppress(FileNotFoundError):
            (folder / JOURNAL).unlink()
        fsync_directory(folder)
        shutil.rmtree(folder)

    def _sync_parents(self, names: Iterable[str]) -> None:
        """Fsync the directory of each name, or the nearest one above that exists."""
        for directory in sorted({next(p for p in (self.root / name).parents if p.is_dir()) for name in names}):
            fsync_directory(directory)

    def _roll_back(self, folder: Path, journal: Dict[str, Any]) -> None:
        """Restore the old set. Can be repeated after another crash. Changes nothing if a file is not as expected."""
        for entry in journal["entries"]:
            if _hash_or_none(self.target(entry["path"])) not in (entry["old"], entry["new"], None):
                raise self._by_hand(folder, "{} was changed by someone else during a publication".format(entry["path"]))
            if entry["old"] is not None and _hash_or_none(folder / "old" / entry["path"]) != entry["old"]:
                raise self._by_hand(folder, "The backup of {} is damaged".format(entry["path"]))
        self._write_journal(folder, journal, ROLLING_BACK)  # From here on, no crash can lead to the new set.
        for entry in reversed(journal["entries"]):
            target = self.target(entry["path"])
            if _hash_or_none(target) == entry["old"]:
                continue
            if entry["old"] is None:
                target.unlink()
                fsync_directory(target.parent)
            else:  # A copy, because the backup has to survive a crash at this point.
                restored = folder / "restored"
                write_durable(restored, (folder / "old" / entry["path"]).read_bytes())
                restore_file(restored, target)
        wrong = self._mismatches(journal, "old")
        if wrong:
            raise self._by_hand(folder, "The old files were not restored: {}".format(", ".join(wrong)))
        # Also for files that were skipped: an earlier rollback may have ended between the rename and its fsync.
        self._sync_parents(e["path"] for e in journal["entries"])
        for name in sorted(journal["created_directories"], key=len, reverse=True):
            with contextlib.suppress(OSError):  # Missing, or in use by now.
                (self.root / name).rmdir()
        self._sync_parents(journal["created_directories"])
        self._clean(folder)

    def recover(self) -> List[str]:
        """Finish or undo interrupted publications. Needs the lock.

        Only a COMMITTED one is finished. With INSTALLING, the checks before the commit may be missing even if all
        files are in place.
        """
        actions = []
        for path in self.journals():
            folder, journal = path.parent, json.loads(path.read_text(encoding="utf-8"))
            if journal["state"] == COMMITTED:
                wrong = self._mismatches(journal, "new")
                if wrong:
                    raise self._by_hand(folder, "A finished publication does not have its files: {}".format(", ".join(wrong)))
                self._clean(folder)
                actions.append("finished {}".format(folder.name))
            elif journal["state"] in (PREPARED, INSTALLING, ROLLING_BACK):
                self._roll_back(folder, journal)
                actions.append("rolled back {}".format(folder.name))
            else:
                raise self._by_hand(folder, "The journal has the unknown state {!r}".format(journal["state"]))
        for folder in self.staging.iterdir():
            if folder.is_dir():  # Without a journal, nothing was installed, or one set was verified.
                shutil.rmtree(folder)
        return actions


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def published_files(builds: Iterable[MapBuild]) -> Dict[str, bytes]:
    return {"{}/{}".format(PUBLISHED, name): data for build in builds for name, data in build.files.items()}


def publish(builds: Sequence[MapBuild], root=REPO, before_commit: Callable[[], None] = lambda: None) -> List[str]:
    """Install all maps in one transaction. Returns what was done. See ``Transaction.publish`` for ``before_commit``."""
    files, transaction = published_files(builds), Transaction(root)
    with transaction.lock():
        actions = ["Recovery: " + action for action in transaction.recover()]
        if all(_hash_or_none(transaction.target(name)) == sha256_bytes(data) for name, data in files.items()):
            return actions + ["Unchanged, the files are published already"]
        transaction.publish(files, before_commit)
    return actions + ["Published {} files in {}".format(len(files), PUBLISHED)]


def check_published(builds: Sequence[MapBuild], root=REPO) -> None:
    """Compare the published files with fresh builds, byte for byte. Writes nothing."""
    require_no_interrupted_publication(root)
    different = []
    for name, data in published_files(builds).items():
        path = Path(root) / name
        if not path.is_file():
            different.append("{} is missing".format(name))
        elif path.read_bytes() != data:
            different.append("{} differs".format(name))
    if different:
        raise BuildError("The published files do not match a fresh build: {}".format("; ".join(different)))


def require_no_interrupted_publication(root) -> None:
    dirty = Transaction(root).journals()
    if dirty:
        raise BuildError("A publication was interrupted ({}). Run --publish to recover it".format(
            ", ".join(p.parent.name for p in dirty)))


def stage_directory(path) -> Path:
    directory = mp.require_inside_multimap_root(os.path.abspath(path))
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise InputError("--stage-only needs a new or empty directory: {}".format(path))
    return directory


def stage(builds: Sequence[MapBuild], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for build in builds:
        for name, data in build.files.items():
            mp.write_atomic(directory / name, data)


@contextlib.contextmanager
def protected_inventory() -> Iterator[Callable[[], None]]:
    """All frozen files and run archives have to be the same before and after. Yields the check, to be used in between."""
    before = mp.capture_protected_inventory()

    def verify() -> None:
        violations = mp.verify_protected_inventory(before)
        if violations:
            raise BuildError("Protected files changed: {}".format(violations[:5]))

    try:
        yield verify
    finally:
        verify()


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build, check and publish the maps of the multi-map study.")
    parser.add_argument("--map", required=True, choices=[*STEMS, "all"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage-only", metavar="DIR", help="write the checked files to a new directory in runs_multimap/")
    mode.add_argument("--publish", action="store_true", help="install the files in {}/".format(PUBLISHED))
    mode.add_argument("--check-only", action="store_true", help="compare the published files with a fresh build")
    parser.add_argument("--zero-offsets", action="store_true", help="sensitivity net with all offsets at 0, only with --stage-only")
    return parser.parse_args(argv)


def build_maps(keys: Sequence[str], zero_offsets: bool = False) -> List[MapBuild]:
    """Each map in a process of its own."""
    if len(keys) == 1:
        return [build_map(keys[0], zero_offsets)]
    with ProcessPoolExecutor(len(keys)) as pool:
        return list(pool.map(build_map, keys, [zero_offsets] * len(keys)))


def run(args: argparse.Namespace) -> None:
    if args.zero_offsets and not args.stage_only:
        raise InputError("--zero-offsets is only for --stage-only: such a net is never published")
    directory = stage_directory(args.stage_only) if args.stage_only else None
    if args.check_only:
        require_no_interrupted_publication(REPO)
    with protected_inventory() as verify_inventory:
        builds = build_maps(list(STEMS) if args.map == "all" else [args.map], args.zero_offsets)
        for build in builds:
            print("Map {}: S1 to S29 pass, all signals verified live, net_sha256 {}".format(build.key, build.net_sha256))
        if args.publish:
            for action in publish(builds, before_commit=verify_inventory):
                print(action)
        elif args.check_only:
            check_published(builds)
            print("OK: the published files match a fresh build byte for byte")
        else:
            stage(builds, directory)
            print("Staged in {}".format(directory))
    print("Protected inventory unchanged")


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == [_WORKER_FLAG]:
        live_signal_worker(*argv[1:])
        return 0
    args = parse_args(argv)
    try:
        prepare_environment()
        run(args)
    except mp.MultimapContainmentError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return InputError.exit_code
    except BuildError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return error.exit_code
    return 0


if __name__ == "__main__":
    sys.exit(main())
