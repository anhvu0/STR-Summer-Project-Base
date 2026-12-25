"""Build the repaired NYC network (Plan v3) by patching the frozen net directly.

    # Build and check without publishing, e.g. to feed tools/qualify_merges.py
    python tools/build_fixed_nyc_map.py --stage-only /tmp/fixed_stage
    # Publish, once the qualification of exactly that net has passed
    python tools/build_fixed_nyc_map.py --qualification qualification.json
    # Compare the installed files with a fresh build; writes nothing
    python tools/build_fixed_nyc_map.py --check-only
    # Ablation maps
    python tools/build_fixed_nyc_map.py --treatment lanes

``netconvert --sumo-net-file`` reads the frozen net and applies small XML patches.
Never use ``--plain-output-prefix`` (it trims junctions twice and shortens edges by up
to 16 m) or ``--tls.rebuild`` (it regenerates healthy signal programs).

One ``TreatmentSpec`` per treatment drives both the patches and every check. No edge and
no edge-to-edge movement is ever added or removed, so a seed gives the same trips on
both maps.

Exit codes: 0 success, 1 failed check, 2 bad input, path or tool version.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
from xml.sax.saxutils import quoteattr

# The repo tracks some .pyc files, and running experiments import the same modules.
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SUMO_VERSION = "1.27.0"
REPORT_SCHEMA_VERSION = 3

INPUT_NET = "configurations/maps/simple_nyc.net.xml"
REFERENCE_NET = "configurations/maps/original_map/osm.net.xml.gz"
FROZEN_SHA256: Dict[str, str] = {
    INPUT_NET: "f5fd8aee7623a169db83bb3746b9f67dafc39cfd754e6498c03bd16f40d946f4",
    "configurations/myconfig.sumocfg": "69818c3116002d7b5506ffeafc0cb259d35c4b359ca3f4ca87d361bba49c7634",
    REFERENCE_NET: "b717eb01e9454cbcdcf1f6d45e430ffc3678915cf75ed9a9d0090b0a3cf40b5f",
}
# Protected without a pinned hash: must be the same before and after a run.
PROTECTED_GLOBS = (
    "configurations/rou/str_sumo_nyc.rou.xml", "configurations/rou/str_sumo_nyc.rou.alt.xml",
    "configurations/myconfig.fast.sumocfg", "configurations/trips.trips.xml",
    "configurations/rl_*.csv", "configurations/model/**/*")

MAIN_OUTPUTS = {
    "net": "configurations/maps/simple_nyc_fixed.net.xml",
    "report": "configurations/maps/simple_nyc_fixed.build_report.json",
    "sumocfg": "configurations/fixed/myconfig_fixed.sumocfg",
    "routes": "configurations/fixed/rou/str_sumo_nyc_fixed.rou.xml",
}
STAGING_ROOT = "configurations/.build_fixed"
# The report holds the other hashes, so it goes last and marks a complete publication.
INSTALL_ORDER = ("routes", "net", "sumocfg", "report")

PLACEHOLDER_ROUTES = b'<?xml version="1.0" encoding="UTF-8"?>\n<routes/>\n'

NETCONVERT_FLAGS = (
    "--offset.disable-normalization", "true", "--no-turnarounds", "true",
    "--geometry.min-radius.fix.railways", "false", "--geometry.avoid-overlap", "false",
    "--geometry.max-grade.fix", "false", "--junctions.corner-detail", "5",
    "--junctions.limit-turn-speed", "5.5", "--roundabouts.guess", "false",
    "--tls.guess", "false", "--tls.guess-signals", "false", "--junctions.join", "false",
    "--output.street-names", "true", "--output.original-names", "true",
    "--aggregate-warnings", "-1",  # List every message instead of the first five.
)


class BuildError(Exception):
    """A check failed."""
    exit_code = 1


class InputError(BuildError):
    """Wrong input, path or tool version."""
    exit_code = 2


# --------------------------------------------------------------------------
# Edit tables. Lane 0 is the rightmost lane.
# --------------------------------------------------------------------------
class Link(NamedTuple):
    """A lane-to-lane connection between two external edges."""
    from_edge: str
    from_lane: int
    to_edge: str
    to_lane: int

    def __str__(self):
        return "{}_{}->{}_{}".format(*self)


@dataclass(frozen=True)
class EdgeEdit:
    """All outgoing connections of one edge, before and after, and the lanes that survive.

    ``kept_lanes`` lists old lane indices; their position is the new index.
    """
    edge: str
    old_lanes: int
    kept_lanes: Tuple[int, ...]
    old: Tuple[Tuple[int, str, int], ...]  # (from lane, to edge, to lane)
    new: Tuple[Tuple[int, str, int], ...]

    @property
    def narrowed(self) -> bool:
        return len(self.kept_lanes) < self.old_lanes

    def links(self, which: str) -> Tuple[Link, ...]:
        return tuple(Link(self.edge, a, to, b) for a, to, b in getattr(self, which))


def _straight(to_edge: str, lanes: int) -> Tuple[Tuple[int, str, int], ...]:
    return tuple((i, to_edge, i) for i in range(lanes))


LANE_EDITS: Tuple[EdgeEdit, ...] = (
    # 10th Avenue, 5-5-5-1: the four stranded lanes join the right turn at a zipper.
    EdgeEdit("396444295#0", 5, (0, 1, 2, 3, 4),
             ((0, "5670719#2", 0),), tuple((i, "5670719#2", 0) for i in range(5))),
    # 7th Avenue, 3-3-3-1: drop the dead pocket lane, zipper at the exit.
    EdgeEdit("852992102#3", 3, (0, 1, 2),
             _straight("852992108#0", 3) + ((2, "852992108#0", 3),), _straight("852992108#0", 3)),
    EdgeEdit("852992108#0", 4, (0, 1, 2), _straight("496993765#0", 3), _straight("496993765#0", 3)),
    EdgeEdit("496993765#0", 3, (0, 1, 2),
             ((0, "496993920#0", 0),), tuple((i, "496993920#0", 0) for i in range(3))),
    # 9th Avenue (N-B-safe): one-to-one into three lanes; split green at 42429663.
    EdgeEdit("963575586#3", 3, (0, 1, 2),
             _straight("963575587#0", 3) + ((2, "963575587#0", 3),), _straight("963575587#0", 3)),
    EdgeEdit("963575587#0", 4, (0, 1, 3),
             ((0, "194923812#0", 0), (3, "194923795#0", 0)),
             ((0, "194923812#0", 0), (1, "194923812#0", 0), (2, "194923795#0", 0))),
    # Dead pocket lanes on 7th Avenue.
    EdgeEdit("420598330#0", 4, (0, 1, 2, 3),
             _straight("986615539#0", 4) + ((3, "986615539#0", 4),), _straight("986615539#0", 4)),
    EdgeEdit("986615539#0", 5, (0, 1, 2, 3), _straight("986615541#0", 4), _straight("986615541#0", 4)),
    EdgeEdit("1018454469#0", 4, (0, 1, 2, 3),
             _straight("986615542#0", 4) + ((3, "986615542#0", 4),), _straight("986615542#0", 4)),
    EdgeEdit("986615542#0", 5, (0, 1, 2, 3), _straight("1021124545#0", 4), _straight("1021124545#0", 4)),
    # West 29th Street: each lane gets its own exit.
    EdgeEdit("1268207914#0", 2, (0, 1),
             ((1, "1027130508#0", 2), (1, "1027130508#0", 3)), ((0, "1027130508#0", 2), (1, "1027130508#0", 3))),
    # West 30th Street: old lane 1 becomes lane 0.
    EdgeEdit("1041018376", 2, (1,), ((1, "36806659", 0),), ((0, "36806659", 0),)),
)
# New links that replace an old signal link; every other old link keeps its own identity.
LINK_REPLACEMENTS: Dict[Link, Link] = {
    Link("1268207914#0", 1, "1027130508#0", 2): Link("1268207914#0", 0, "1027130508#0", 2),
}


class Phase(NamedTuple):
    duration: str
    state: str
    min_dur: Optional[str] = None
    max_dur: Optional[str] = None

    def attributes(self) -> Dict[str, str]:
        result = {"duration": self.duration, "state": self.state}
        if self.min_dur is not None:
            result["minDur"] = self.min_dur
        if self.max_dur is not None:
            result["maxDur"] = self.max_dur
        return result


@dataclass(frozen=True)
class Compaction:
    """Remove unused columns (and phases that serve nobody) from a signal program."""
    old_states: Tuple[str, ...]
    kept_columns: Tuple[int, ...]
    new_states: Tuple[str, ...]
    dropped_phases: Tuple[int, ...] = ()


COMPACTIONS: Dict[str, Compaction] = {
    "GS_42443676": Compaction(
        ("rrrrrG", "rrrrry", "rGGGGr", "ryyyyr", "Grrrrr", "yrrrrr"), (0, 1, 2, 3, 4),
        ("rGGGG", "ryyyy", "Grrrr", "yrrrr"), dropped_phases=(0, 1)),
    "42429659": Compaction(("GGrr", "yyrr", "rrGG", "rryy"), (1, 3), ("Gr", "yr", "rG", "ry")),
    "42439280": Compaction(("GGrr", "yyrr", "rrGG", "rryy"), (1, 3), ("Gr", "yr", "rG", "ry")),
    "42453630": Compaction(
        ("GGGrrrrrr", "yyyrrrrrr", "rrrGGGGGG", "rrryyyyyy"), (0, 1, 3, 4, 5, 6, 7),
        ("GGrrrrr", "yyrrrrr", "rrGGGGG", "rryyyyy")),
    "GS_42427371": Compaction(
        ("GGGGGrrr", "yyyyyrrr", "rrrrrGGG", "rrrrryyy"), (1, 2, 3, 4, 6, 7),
        ("GGGGrr", "yyyyrr", "rrrrGG", "rrrryy")),
    "GS_5545401594": Compaction(
        ("GGGGGrrr", "yyyyyrrr", "rrrrrGGG", "rrrrryyy"), (1, 2, 3, 4, 6, 7),
        ("GGGGrr", "yyyyrr", "rrrrGG", "rrrryy")),
    "42437914": Compaction(
        ("GGGGgrrrrrrrGGggg", "yyyyyrrrrrrryyyyy", "rrrrrGGGGGGGrrrrr", "rrrrryyyyyyyrrrrr"),
        (0, 1, 4, 5, 6, 7, 8, 9, 10), ("GGgrrrrrr", "yyyrrrrrr", "rrrGGGGGG", "rrryyyyyy")),
    "42434821": Compaction(
        ("GGGrrrrrr", "yyyrrrrrr", "rrrrrrrrr", "rrrGGGGGG", "rrryyyyyy"), (0, 1, 3, 4, 5, 6, 7),
        ("GGrrrrr", "yyrrrrr", "rrrrrrr", "rrGGGGG", "rryyyyy")),
    "42439830": Compaction(("GGGGrr", "yyyyrr", "rrrrGG", "rrrryy"), (0, 1, 2, 4), ("GGGr", "yyyr", "rrrG", "rrry")),
}

SPLIT_SIGNAL = "42429663"
SPLIT_OLD_STATES = ("GGrr", "yyrr", "rrGG", "rryy")
# Lanes 0 and 1 share a receiver, so they are never green together; 3 s of yellow in between.
SPLIT_PHASES: Tuple[Phase, ...] = (
    Phase("20", "GrGrr", "5", "25"), Phase("3", "yrGrr"),
    Phase("20", "rGGrr", "5", "25"), Phase("3", "ryyrr"),
    Phase("42", "rrrGG", "5", "50"), Phase("3", "rrryy"))
SPLIT_LINKS: Tuple[Link, ...] = (
    Link("963575587#0", 0, "194923812#0", 0), Link("963575587#0", 1, "194923812#0", 0),
    Link("963575587#0", 2, "194923795#0", 0), Link("127693199#0", 0, "194923812#0", 0),
    Link("127693199#0", 0, "194923795#0", 0))

SINGLE_APPROACH_JUNCTIONS = (
    "42427483", "42427812", "42430263", "42434807", "42438674", "42445310", "42434285", "42435598",
    "42439826", "42439840", "42444909")
SIGNAL_OF_JUNCTION = {"42445310": "GS_42445310"}  # All others: signal ID == junction ID.
ZIPPERS = {"42438674": ("396444295#0", 5), "42439826": ("496993765#0", 3)}  # node -> (from edge, lanes)

GEOMETRY_NORMAL_M, GEOMETRY_HARD_M = 1.0, 5.0
GEOMETRY_NORMAL_RATIO, GEOMETRY_HARD_RATIO = (0.90, 1.10), (0.70, 1.30)
# Reviewed in Plan v3, Q5: the pocket edges, the narrowed edges and their feeders.
GEOMETRY_EXCEPTIONS: Dict[str, str] = {
    "986615539#0": "12.7 m pocket, one lane removed",
    "986615542#0": "16.0 m pocket, one lane removed",
    "852992108#0": "14.4 m pocket, one lane removed",
    "963575587#0": "one lane removed",
    "1041018376": "one lane removed",
    "420598330#0": "feeds a narrowed pocket",
    "852992102#3": "feeds a narrowed pocket",
    "963575586#3": "feeds a narrowed edge",
    "1018454469#0": "feeds a narrowed pocket",
}
# Reviewed after Plan v3, which does not list them: edges that are not edited, but share a junction with an
# edge that lost a lane. The junction gets smaller there, so netconvert draws them further into it, while
# their length stays pinned to Original. The gap is thus only in the drawing; driving distance is
# unchanged. Each has its own limit in metres, below the hard limit. No other edge may leave the normal band.
GEOMETRY_NEIGHBOUR_LIMITS_M: Dict[str, float] = {
    # 1.60 m of 253 m. Cross street into 42429663, where 963575587#0 went from 4 lanes to 3.
    "127693199#0": 2.0,
    # 1.60 m of 259 m. Left-turn receiver out of the same junction 42429663.
    "194923795#0": 2.0,
    # 1.59 m of 27 m. At 42439842, the downstream end of 986615539#0 (5 lanes to 4).
    "1312939985#0": 2.0,
    # 1.60 m of 251 m. At 42427426, the downstream end of 986615542#0 (5 lanes to 4).
    "396444294#15": 2.0,
    # 1.60 m of 255 m. Cross street into 42439830, where 852992108#0 went from 4 lanes to 3.
    "496986855#0": 2.0,
    # 1.63 m of 68 m. At 42437688, the upstream end of 1041018376 (2 lanes to 1).
    "989270322#0": 2.0,
    # 3.85 m of 168 m (ratio 0.978). It continues 1041018376 behind 9584459602. That junction only joins these
    # two edges, so it shrinks as a whole and this edge is drawn 3.85 m longer at its start.
    "36806659": 4.0,
}

ORIGINAL_AUDIT = {
    "passenger_edges": 132, "origins": 127, "destinations": 125,
    "strata": {"L_2f": 28, "L_1f": 14, "M": 81, "X": 2},
    "lanes": 360, "connections": 449, "movements": 203, "dead_lanes": 13, "dead_edges": 8,
    "signals": 53, "unserved_green": 7, "single_approach_all_red": 5, "unused_links": 17,
    "conflicting_greens": 0, "missing_links": 0, "never_green": 0,
    "simultaneous_signal_merges": 0, "zipper_junctions": 0, "lane_drops": 26,
    "short_under_20m": 16, "short_under_33m": 25, "uturns": 6, "reachable_pairs": 15258,
}
# Plan v3's table says 23 lane drops. Only 963575587#0 leaves the "4+ lanes" class, and it has
# two one-lane targets, so audit_network() gives 26 - 2 = 24. The audit decides (plan note, section 3).
_REPAIRED = {"lanes": 355, "connections": 452, "dead_lanes": 0, "dead_edges": 0, "zipper_junctions": 2,
             "lane_drops": 24}


@dataclass(frozen=True)
class TreatmentSpec:
    """The single source for the patches, the checks and the expected audit of a treatment."""
    name: str
    edits: Tuple[EdgeEdit, ...]
    unset_junctions: Tuple[str, ...]
    node_types: Mapping[str, str]
    compacted: Tuple[str, ...]
    expected_audit: Mapping[str, Any]

    @property
    def repairs_lanes(self) -> bool:
        return bool(self.edits)

    @property
    def removed_signals(self) -> Tuple[str, ...]:
        return tuple(SIGNAL_OF_JUNCTION.get(j, j) for j in self.unset_junctions)

    @property
    def zippers(self) -> Dict[str, Tuple[str, int]]:
        return {node: ZIPPERS[node] for node, kind in self.node_types.items() if kind == "zipper"}

    @property
    def timing_exemptions(self) -> Tuple[str, ...]:
        """Signals whose kept links may change their sequence of states."""
        exempt = [s for s in self.compacted if COMPACTIONS[s].dropped_phases]
        return tuple(sorted(exempt + ([SPLIT_SIGNAL] if self.repairs_lanes else [])))

    @property
    def lane_count(self) -> Dict[str, int]:
        return {e.edge: len(e.kept_lanes) for e in self.edits}

    @property
    def narrowed(self) -> Tuple[EdgeEdit, ...]:
        return tuple(e for e in self.edits if e.narrowed)

    @property
    def same_edge_merges(self) -> FrozenSet[Tuple[str, str, int]]:
        """(from edge, to edge, to lane) fed by several lanes of the from edge."""
        merges = Counter((l.from_edge, l.to_edge, l.to_lane) for e in self.edits for l in e.links("new"))
        return frozenset(k for k, n in merges.items() if n > 1)

    def map_link(self, link: Link) -> Optional[Link]:
        """Where an Original link went. None: it was dropped with its lane."""
        if link in LINK_REPLACEMENTS and self.repairs_lanes:
            return LINK_REPLACEMENTS[link]
        lanes = {e.edge: e.kept_lanes for e in self.narrowed}
        from_lane, to_lane = link.from_lane, link.to_lane
        if link.from_edge in lanes:
            if from_lane not in lanes[link.from_edge]:
                return None
            from_lane = lanes[link.from_edge].index(from_lane)
        if link.to_edge in lanes:
            # Old receiving lanes are renumbered by position: feeders are rewritten one-to-one.
            if to_lane >= len(lanes[link.to_edge]):
                return None
        return Link(link.from_edge, from_lane, link.to_edge, to_lane)


def _treatment(name: str, lanes: bool, all_signals: bool, compact: bool, **audit) -> TreatmentSpec:
    unset = SINGLE_APPROACH_JUNCTIONS if all_signals else tuple(ZIPPERS)
    types = {j: "zipper" if lanes and j in ZIPPERS else "priority" for j in unset}
    expected = {**ORIGINAL_AUDIT, **(_REPAIRED if lanes else {}), **audit}
    return TreatmentSpec(name, LANE_EDITS if lanes else (), unset, types,
                         tuple(sorted(COMPACTIONS)) if compact else (), expected)


TREATMENTS: Dict[str, TreatmentSpec] = {t.name: t for t in (
    _treatment("full", True, True, True,
               signals=42, unserved_green=0, single_approach_all_red=0, unused_links=0),
    _treatment("lanes", True, False, False,
               signals=51, unserved_green=6, single_approach_all_red=4, unused_links=15),
    _treatment("signals", False, True, True,
               signals=42, unserved_green=0, single_approach_all_red=0, unused_links=0),
    _treatment("metered", True, False, True,
               signals=51, unserved_green=5, single_approach_all_red=4, unused_links=6),
)}


# --------------------------------------------------------------------------
# Hashing and small helpers
# --------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical_xml(data: bytes) -> str:
    """XML content without comments, whitespace and attribute order."""
    return ET.canonicalize(xml_data=data.decode("utf-8"), strip_text=True)


def normalize_net(data: bytes) -> bytes:
    """Drop netconvert's header comment (timestamp and paths). UTF-8 with LF."""
    text = data.decode("utf-8").replace("\r\n", "\n")
    head, marker, body = text.partition("<net ")
    if not marker:
        raise BuildError("netconvert wrote no <net> element")
    head = re.sub(r"<!--.*?-->", "", head, flags=re.S)
    return (head.strip() + "\n\n" + marker + body.rstrip() + "\n").encode("utf-8")


def json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def protected_files(repo: Path = REPO) -> Dict[str, Path]:
    found = {name: repo / name for name in FROZEN_SHA256}
    for pattern in PROTECTED_GLOBS:
        for path in sorted(repo.glob(pattern)):
            if path.is_file():
                found[path.relative_to(repo).as_posix()] = path
    return found


def snapshot_protected(repo: Path = REPO) -> Dict[str, str]:
    """Hash every protected file. The three frozen inputs must match their pinned hash."""
    snapshot = {}
    for name, path in protected_files(repo).items():
        if not path.is_file():
            raise InputError("Protected input {} is missing".format(name))
        snapshot[name] = sha256_path(path)
        if FROZEN_SHA256.get(name, snapshot[name]) != snapshot[name]:
            raise InputError("{} has SHA-256 {}, expected the frozen {}".format(
                name, snapshot[name], FROZEN_SHA256[name]))
    return snapshot


def verify_protected(before: Mapping[str, str], repo: Path = REPO) -> None:
    after = {name: sha256_path(path) if path.is_file() else None for name, path in protected_files(repo).items()}
    changed = sorted(n for n in set(before) | set(after) if before.get(n) != after.get(n))
    if changed:
        raise BuildError("Protected files changed during the run: {}".format(changed))


# --------------------------------------------------------------------------
# SUMO tools
# --------------------------------------------------------------------------
def find_sumo_home() -> str:
    """Absolute, because the SUMO tools run in other working directories."""
    home = os.environ.get("SUMO_HOME")
    if home and Path(home).is_dir():
        return str(Path(home).resolve())
    for candidate in sorted((REPO / ".venv" / "lib").glob("python3*/site-packages/sumo")):
        return str(candidate.resolve())
    raise InputError("SUMO_HOME is not set and no SUMO installation was found in .venv")


def sumo_env() -> Dict[str, str]:
    """SUMO_HOME lets netconvert validate XML against local schemas."""
    return dict(os.environ, SUMO_HOME=find_sumo_home(), PYTHONDONTWRITEBYTECODE="1", LC_ALL="C")


def find_binary(name: str) -> str:
    """Absolute path: SUMO_HOME/bin, then .venv/bin, then PATH. Any version but 1.27.0 is refused."""
    options = [Path(os.environ["SUMO_HOME"]) / "bin" / name] if os.environ.get("SUMO_HOME") else []
    options.append(REPO / ".venv" / "bin" / name)
    on_path = shutil.which(name)
    if on_path:
        options.append(Path(on_path))
    for path in options:
        if path.is_file() and os.access(path, os.X_OK):
            path = path.resolve()
            break
    else:
        raise InputError("{} was not found in SUMO_HOME/bin, .venv/bin or PATH".format(name))
    result = subprocess.run([str(path), "--version"], capture_output=True, text=True, env=sumo_env())
    match = re.search(r"(?:SUMO|{})\D*?(\d+\.\d+\.\d+)".format(re.escape(name)), result.stdout + result.stderr)
    version = match.group(1) if match else None
    if version != SUMO_VERSION:
        raise InputError("{} has version {}, need {}".format(name, version, SUMO_VERSION))
    return str(path)


def prepare_environment() -> None:
    """Some repo modules exit on import when SUMO_HOME is missing."""
    os.environ["SUMO_HOME"] = find_sumo_home()


def tool_messages(output: str) -> List[str]:
    """Lines of a SUMO tool that are neither progress nor success."""
    return [line.strip() for line in output.splitlines()
            if line.strip() and not re.match(r"(Success\.|Loading|Reading|Simulation (started|ended)|Reason:)", line.strip())]


def run_netconvert(net: bytes, patches: Mapping[str, str], unset: Sequence[str], work: Path) -> Tuple[bytes, List[str]]:
    """Run netconvert in ``work``, with relative names only. Returns the raw net and all messages."""
    binary = find_binary("netconvert")
    work.mkdir(parents=True, exist_ok=True)
    (work / "input.net.xml").write_bytes(net)
    command = [binary, "--sumo-net-file", "input.net.xml"]
    if unset:
        command += ["--tls.unset", ",".join(unset)]
    for flag, name in (("--node-files", "patch.nod.xml"), ("--edge-files", "patch.edg.xml"),
                       ("--connection-files", "patch.con.xml"), ("--tllogic-files", "patch.tll.xml")):
        if name in patches:
            (work / name).write_text(patches[name], encoding="utf-8")
            command += [flag, name]
    command += ["--output-file", "output.net.xml", *NETCONVERT_FLAGS]
    result = subprocess.run(command, cwd=work, capture_output=True, text=True, env=sumo_env())
    messages = tool_messages(result.stdout + "\n" + result.stderr)
    if result.returncode != 0 or not (work / "output.net.xml").is_file():
        raise BuildError("netconvert failed ({}): {}".format(result.returncode, messages[:10]))
    return (work / "output.net.xml").read_bytes(), messages


# --------------------------------------------------------------------------
# Parsed network
# --------------------------------------------------------------------------
class NetDoc:
    """Raw XML view of a network, with movements keyed by lanes and never by internal IDs."""

    def __init__(self, data: bytes):
        self.data = data
        self.root = ET.fromstring(data)
        self.edges: Dict[str, ET.Element] = {}  # External, in file order.
        self.internal_lanes: Dict[str, ET.Element] = {}
        for edge in self.root.iter("edge"):
            if edge.get("function") == "internal":
                self.internal_lanes.update((lane.get("id"), lane) for lane in edge.iter("lane"))
            else:
                self.edges[edge.get("id")] = edge
        self.links: Dict[Link, Dict[str, str]] = {}
        self._inner: Dict[Tuple[str, str], Dict[str, str]] = {}
        for c in self.root.iter("connection"):
            if c.get("from").startswith(":"):
                self._inner[c.get("from"), c.get("fromLane")] = dict(c.attrib)
                continue
            link = Link(c.get("from"), int(c.get("fromLane")), c.get("to"), int(c.get("toLane")))
            if link in self.links:
                raise BuildError("Duplicate connection {}".format(link))
            self.links[link] = dict(c.attrib)
        self.signals: Dict[str, ET.Element] = {}
        for logic in self.root.iter("tlLogic"):
            if logic.get("id") in self.signals:
                raise BuildError("Signal {} has several programs".format(logic.get("id")))
            self.signals[logic.get("id")] = logic
        self.junctions = {j.get("id"): j for j in self.root.iter("junction") if j.get("type") != "internal"}

    def lanes(self, edge: str) -> List[ET.Element]:
        return self.edges[edge].findall("lane")

    def phases(self, signal: str) -> List[Dict[str, str]]:
        return [dict(p.attrib) for p in self.signals[signal].findall("phase")]

    def signal_links(self) -> Dict[str, Dict[Link, int]]:
        table: Dict[str, Dict[Link, int]] = {s: {} for s in self.signals}
        for link, attributes in self.links.items():
            if "tl" in attributes:
                table.setdefault(attributes["tl"], {})[link] = int(attributes["linkIndex"])
        return table

    def node_of(self, link: Link) -> str:
        return self.edges[link.from_edge].get("to")

    def internal_chain(self, link: Link) -> List[str]:
        """Internal lanes of a movement, including the part behind an internal junction."""
        chain = [self.links[link]["via"]] if "via" in self.links[link] else []
        while chain:
            edge, lane = chain[-1].rsplit("_", 1)
            following = self._inner[edge, lane].get("via")
            if following is None:
                break
            chain.append(following)
        return chain

    def request_index(self, link: Link) -> int:
        """Index in the junction's <request> list, found through the internal lane."""
        internal = self.junctions[self.node_of(link)].get("intLanes", "").split()
        found = [internal.index(lane) for lane in self.internal_chain(link) if lane in internal]
        if len(found) != 1:
            raise BuildError("{} has {} request indices".format(link, len(found)))
        return found[0]

    def right_of_way(self, node: str) -> Dict[Link, Dict[str, Any]]:
        """Per movement: state, foes and response as sets of movements, and internal attributes."""
        members = {self.request_index(l): l for l in self.links if self.node_of(l) == node}
        requests = {int(r.get("index")): r for r in self.junctions[node].findall("request")}
        if set(members) != set(requests):
            raise BuildError("Junction {}: requests do not match its movements".format(node))
        result = {}
        for index, link in members.items():
            bits = {}
            for name in ("foes", "response"):
                text = requests[index].get(name)[::-1]  # The rightmost bit is index 0.
                bits[name] = frozenset(members[i] for i, bit in enumerate(text) if bit == "1")
            result[link] = {
                "state": self.links[link]["state"], "dir": self.links[link]["dir"],
                "cont": requests[index].get("cont"), **bits,
                "internal": [{k: v for k, v in self.internal_lanes[lane].attrib.items() if k not in ("id", "index")}
                             for lane in self.internal_chain(link)],
            }
        return result


def canonical_table(table: Mapping[Any, Any]) -> Dict[str, Any]:
    return {str(k): table[k] for k in sorted(table)}


# --------------------------------------------------------------------------
# Expected signals, old-state check and patch files
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SignalTarget:
    attributes: Mapping[str, str]
    phases: Tuple[Mapping[str, str], ...]
    links: Mapping[Link, int]


def verify_old_state(original: NetDoc, spec: TreatmentSpec) -> None:
    """Everything about to be edited must look as the edit tables expect."""
    problems = []
    for edit in spec.edits:
        if edit.edge not in original.edges:
            problems.append("edge {} is missing".format(edit.edge))
            continue
        if len(original.lanes(edit.edge)) != edit.old_lanes:
            problems.append("{} has {} lanes".format(edit.edge, len(original.lanes(edit.edge))))
        found = {l for l in original.links if l.from_edge == edit.edge}
        if found != set(edit.links("old")):
            problems.append("connections of {}: {}".format(edit.edge, sorted(map(str, found))))
        if edit.narrowed:  # Which lane survives must not matter.
            kinds = {tuple(sorted((k, v) for k, v in lane.attrib.items() if k not in ("id", "index", "shape")))
                     for lane in original.lanes(edit.edge)}
            if len(kinds) != 1:
                problems.append("lanes of {} differ from each other".format(edit.edge))
    expected = {s: COMPACTIONS[s].old_states for s in spec.compacted}
    if spec.repairs_lanes:
        expected[SPLIT_SIGNAL] = SPLIT_OLD_STATES
    for signal, states in expected.items():
        if signal not in original.signals:
            problems.append("signal {} is missing".format(signal))
        elif tuple(p["state"] for p in original.phases(signal)) != states:
            problems.append("program of signal {} differs".format(signal))
    for junction, signal in zip(spec.unset_junctions, spec.removed_signals):
        node = original.junctions.get(junction)
        if node is None or node.get("type") != "traffic_light" or signal not in original.signals:
            problems.append("junction {} has no signal {}".format(junction, signal))
        elif len({l.from_edge for l in original.links if original.node_of(l) == junction}) != 1:
            problems.append("junction {} has more than one approach".format(junction))
    if problems:
        raise BuildError("Input does not match the edit tables: {}".format("; ".join(problems)))


def signal_targets(original: NetDoc, spec: TreatmentSpec) -> Dict[str, SignalTarget]:
    """Program and link table that every remaining signal must have after the build."""
    targets = {}
    old_links = original.signal_links()
    for signal, logic in original.signals.items():
        if signal in spec.removed_signals:
            continue
        phases = original.phases(signal)
        links = {}
        for link, index in old_links[signal].items():
            moved = spec.map_link(link)
            if moved is None:
                raise BuildError("Signal {} would lose {}".format(signal, link))
            links[moved] = index
        if signal == SPLIT_SIGNAL and spec.repairs_lanes:
            phases = [p.attributes() for p in SPLIT_PHASES]
            links = {link: index for index, link in enumerate(SPLIT_LINKS)}
        elif signal in spec.compacted:
            rule = COMPACTIONS[signal]
            if set(links.values()) != set(rule.kept_columns):
                raise BuildError("Signal {} uses links {}".format(signal, sorted(links.values())))
            phases = [dict(p, state="".join(p["state"][i] for i in rule.kept_columns))
                      for n, p in enumerate(phases) if n not in rule.dropped_phases]
            if tuple(p["state"] for p in phases) != rule.new_states:
                raise BuildError("Compacting {} gives {}".format(signal, [p["state"] for p in phases]))
            links = {link: rule.kept_columns.index(index) for link, index in links.items()}
        targets[signal] = SignalTarget(dict(logic.attrib), tuple(phases), links)
    return targets


def explicit_signals(original: NetDoc, spec: TreatmentSpec) -> Tuple[str, ...]:
    """Signals written out in full: compacted ones and those on a rewritten edge.

    netconvert silently compacts a program with unused columns when one of its
    connections is rewritten without the program itself, so both are always given.
    """
    rewritten = {e.edge for e in spec.edits}
    touched = {a["tl"] for link, a in original.links.items() if "tl" in a and link.from_edge in rewritten}
    return tuple(sorted((touched | set(spec.compacted)) - set(spec.removed_signals)))


def _element(tag: str, attributes: Mapping[str, Any], children: Sequence[str] = (), indent: str = "    ") -> str:
    text = "{}<{}{}".format(indent, tag, "".join(" {}={}".format(k, quoteattr(str(v))) for k, v in attributes.items()))
    if not children:
        return text + "/>"
    return "{}>\n{}\n{}</{}>".format(text, "\n".join(children), indent, tag)


def _document(root: str, elements: Sequence[str]) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n<{0}>\n{1}\n</{0}>\n'.format(root, "\n".join(elements))


def render_patches(original: NetDoc, spec: TreatmentSpec) -> Dict[str, str]:
    """The four patch files. Everything comes from ``spec`` and the input net."""
    nodes = [_element("node", {"id": n, "type": t}) for n, t in sorted(spec.node_types.items())]

    narrowed = {e.edge: e for e in spec.narrowed}
    edges = []
    for edge_id in original.edges:
        lanes = original.lanes(edge_id)
        attributes: Dict[str, Any] = {"id": edge_id, "length": lanes[0].get("length")}
        children = []
        if edge_id in narrowed:
            kept = narrowed[edge_id].kept_lanes
            attributes["numLanes"] = len(kept)
            for index, source in enumerate(kept):
                lane = lanes[source]
                copied = {k: lane.get(k) for k in ("speed", "width", "allow", "disallow") if lane.get(k)}
                params = [_element("param", p.attrib, indent=" " * 12) for p in lane.findall("param")]
                children.append(_element("lane", {"index": index, **copied}, params, indent=" " * 8))
        edges.append(_element("edge", attributes, children))
    patches = {"patch.nod.xml": _document("nodes", nodes), "patch.edg.xml": _document("edges", edges)}

    if spec.edits:
        count = {**{e: len(original.lanes(e)) for e in original.edges}, **spec.lane_count}
        deletes, rows = [], []
        for edit in spec.edits:
            for link in edit.links("old"):
                # Narrowing already removes connections of lanes that no longer exist.
                exists = link.from_lane < count[link.from_edge] and link.to_lane < count[link.to_edge]
                if exists and link not in edit.links("new"):
                    deletes.append(_element("delete", _link_attributes(link)))
            rows += [_element("connection", _link_attributes(link)) for link in edit.links("new")]
        patches["patch.con.xml"] = _document("connections", deletes + rows)

    logics, rows = [], []
    targets = signal_targets(original, spec)
    for signal in explicit_signals(original, spec):
        target = targets[signal]
        logics.append(_element("tlLogic", target.attributes, [_element("phase", p, indent=" " * 8) for p in target.phases]))
        for link, index in sorted(target.links.items(), key=lambda item: item[1]):
            rows.append(_element("connection", {**_link_attributes(link), "tl": signal, "linkIndex": index}))
    if logics:
        patches["patch.tll.xml"] = _document("tlLogics", logics + rows)
    return patches


def _link_attributes(link: Link) -> Dict[str, Any]:
    return {"from": link.from_edge, "to": link.to_edge, "fromLane": link.from_lane, "toLane": link.to_lane}


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------
_UNUSED_STATE = re.compile(r"Warning: Unused state in tlLogic '([^']+)', program '[^']+' at tl-index \d+$")


def unexpected_messages(messages: Iterable[str], allowed_signals: Iterable[str]) -> List[str]:
    """Only the unused-state warnings that Original's own programs cause are allowed."""
    allowed = set(allowed_signals)
    bad = []
    for message in messages:
        match = _UNUSED_STATE.match(message)
        if not match or match.group(1) not in allowed:
            bad.append(message)
    return bad


def signals_with_unused_links(doc: NetDoc) -> Set[str]:
    links = doc.signal_links()
    return {s for s in doc.signals if set(range(len(doc.phases(s)[0]["state"]))) - set(links[s].values())}


def no_edit_control(original: NetDoc, work: Path) -> Dict[str, Any]:
    """netconvert without patches must return the very same network. There is no tolerance."""
    raw, messages = run_netconvert(original.data, {}, (), work)
    before, after = canonical_xml(original.data), canonical_xml(normalize_net(raw))
    if before != after:
        raise BuildError("No-edit control: the rebuilt net differs from the input")
    bad = unexpected_messages(messages, signals_with_unused_links(original))
    if bad:
        raise BuildError("No-edit control: unexpected messages {}".format(bad[:5]))
    return {"xml_equal": True, "allowed_differences": [], "canonical_sha256": sha256_bytes(after.encode("utf-8")),
            "messages": sorted(messages),
            "trajectory_hashes": "not_run: needs eval_suite.py, see Plan v2 section 5.2"}


def build_net(original: NetDoc, spec: TreatmentSpec, work: Path) -> Tuple[bytes, List[str]]:
    verify_old_state(original, spec)
    raw, messages = run_netconvert(original.data, render_patches(original, spec), spec.unset_junctions, work)
    allowed = signals_with_unused_links(original) - set(spec.removed_signals) - set(spec.compacted)
    bad = unexpected_messages(messages, allowed)
    if bad:
        raise BuildError("{}: unexpected netconvert messages {}".format(spec.name, bad[:10]))
    return normalize_net(raw), sorted(messages)


# --------------------------------------------------------------------------
# Static checks (Gate S1)
# --------------------------------------------------------------------------
class Checks:
    """Collects every failure, so one run shows all of them."""

    def __init__(self):
        self.passed: Dict[str, bool] = {}
        self.failures: List[str] = []

    def require(self, name: str, ok: bool, detail: Any = "") -> None:
        self.passed[name] = self.passed.get(name, True) and bool(ok)
        if not ok:
            self.failures.append("{}: {}".format(name, str(detail)[:600]))

    def equal(self, name: str, found: Any, expected: Any, label: str = "") -> None:
        self.require(name, found == expected, "{} found {!r}, expected {!r}".format(label, found, expected).strip())

    def raise_if_failed(self, title: str) -> None:
        if self.failures:
            raise BuildError("{}: {} failed checks\n  {}".format(title, len(self.failures), "\n  ".join(self.failures)))


def same_edge_merges(doc: NetDoc) -> Dict[Tuple[str, str, int], List[Link]]:
    groups = defaultdict(list)
    for link in doc.links:
        groups[link.from_edge, link.to_edge, link.to_lane].append(link)
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def simultaneous_signal_conflicts(doc: NetDoc) -> List[Tuple[str, int, str, str]]:
    """Pairs of one from-edge that merge or are foes, and are green in the same phase."""
    found = []
    for signal, table in doc.signal_links().items():
        rights: Dict[Link, Dict[str, Any]] = {}
        for node in sorted({doc.node_of(l) for l in table}):
            rights.update(doc.right_of_way(node))
        links = sorted(table)
        pairs = [(a, b) for i, a in enumerate(links) for b in links[i + 1:] if a.from_edge == b.from_edge
                 and (a[2:] == b[2:] or b in rights[a]["foes"])]
        for number, phase in enumerate(doc.phases(signal)):
            found += [(signal, number, str(a), str(b)) for a, b in pairs
                      if phase["state"][table[a]] in "Gg" and phase["state"][table[b]] in "Gg"]
    return found


def audit_summary(net_path, doc: NetDoc, report: Mapping[str, Any]) -> Dict[str, Any]:
    """The rows of the Plan v3 acceptance table. Lanes, links and movements come from the XML."""
    from core.demand_manifest import load_net, passenger_connections, passenger_edges
    net = load_net(net_path)
    signals = report["signals"]
    connections = [c for e in passenger_edges(net) for c in passenger_connections(e)]
    return {
        "passenger_edges": report["passenger_edges"], "origins": report["eligible_origins"],
        "destinations": report["eligible_destinations"], "strata": dict(report["strata"]),
        "lanes": sum(1 for e in passenger_edges(net) for lane in e.getLanes() if lane.allows("passenger")),
        "connections": len(connections),
        "movements": len({(c.getFrom().getID(), c.getTo().getID(), c.getDirection()) for c in connections}),
        "dead_lanes": report["dead_lanes"]["lane_count"], "dead_edges": report["dead_lanes"]["edge_count"],
        "signals": signals["signal_count"], "unserved_green": len(signals["unserved_green_phases"]),
        "single_approach_all_red": len(signals["single_approach_all_red"]),
        "unused_links": len(signals["unused_links"]), "conflicting_greens": len(signals["conflicting_greens"]),
        "missing_links": len(signals["missing_links"]), "never_green": len(signals["never_green"]),
        "simultaneous_signal_merges": len(simultaneous_signal_conflicts(doc)),
        "zipper_junctions": sum(1 for j in doc.junctions.values() if j.get("type") == "zipper"),
        "lane_drops": len(report["lane_drops"]),
        "short_under_20m": len(report["short_edges"]["under_20m"]),
        "short_under_33m": len(report["short_edges"]["under_33m"]),
        "uturns": len(report["uturns"]["uturns"]), "reachable_pairs": report["uturns"]["reachable_pairs"],
    }


def changed_nodes(original: NetDoc, spec: TreatmentSpec) -> Dict[str, List[str]]:
    """Junctions that may change, and why. Everything else must equal Original."""
    reasons: Dict[str, Set[str]] = defaultdict(set)
    for node in spec.node_types:
        reasons[node].add("type")
    for edit in spec.edits:
        edge = original.edges[edit.edge]
        if edit.narrowed:
            reasons[edge.get("from")].add("narrowed " + edit.edge)
            reasons[edge.get("to")].add("narrowed " + edit.edge)
        if set(edit.old) != set(edit.new):
            reasons[edge.get("to")].add("links of " + edit.edge)
    return {node: sorted(why) for node, why in sorted(reasons.items())}


def check_identity(checks: Checks, original: NetDoc, built: NetDoc, spec: TreatmentSpec,
                   original_path, built_path) -> None:
    """Invariants I1 to I6."""
    from core.Util import ConnectionInfo
    from core.demand_manifest import classify_destinations, eligible_destinations, eligible_origins, build_feeder_map
    from tools.audit_map import reachable_pairs
    import sumolib
    old_net, new_net = (sumolib.net.readNet(str(p), withPrograms=True) for p in (original_path, built_path))
    old_info, new_info = ConnectionInfo(str(original_path)), ConnectionInfo(str(built_path))

    checks.require("I1", list(original.edges) == list(built.edges), "external edge order")
    checks.require("I1", old_info.edge_list == new_info.edge_list, "ConnectionInfo.edge_list")
    checks.require("I1", demand_candidates(original_path) == demand_candidates(built_path),
                   "demand candidates or randomTrips weights")

    def movements(doc):
        return {(l.from_edge, l.to_edge, a["dir"]) for l, a in doc.links.items()}
    old_moves, new_moves = movements(original), movements(built)
    checks.require("I2", old_moves == new_moves, "movements {}".format(sorted(old_moves ^ new_moves)))
    checks.equal("I2", len(new_moves), 203, "movement count")
    checks.require("I2", len({(f, d) for f, _, d in new_moves}) == len(new_moves), "a direction is used twice")
    checks.require("I2", old_info.outgoing_edges_dict == new_info.outgoing_edges_dict, "outgoing_edges_dict")

    source_lanes = {e.edge: e.kept_lanes for e in spec.edits}
    for edge_id, old in original.edges.items():
        new = built.edges[edge_id]
        # Pinning adds an explicit edge length, which must repeat Original's lane length.
        checks.equal("I3", {k: v for k, v in new.attrib.items() if k != "shape"},
                     {**{k: v for k, v in old.attrib.items() if k != "shape"},
                      "length": original.lanes(edge_id)[0].get("length")}, edge_id)
        lanes = original.lanes(edge_id)
        kept = source_lanes.get(edge_id, tuple(range(len(lanes))))
        checks.equal("I3", [_lane_facts(lane) for lane in built.lanes(edge_id)],
                     [_lane_facts(lanes[i]) for i in kept], edge_id)
    checks.require("I3", list(original.junctions) == list(built.junctions), "junction order")
    for node, old in original.junctions.items():
        new = built.junctions[node]
        checks.equal("I3", new.get("type"), spec.node_types.get(node, old.get("type")), "type of " + node)
        checks.equal("I3", (new.get("x"), new.get("y")), (old.get("x"), old.get("y")), "position of " + node)
        checks.require("I3", (new.get("type") == "dead_end") == (old.get("type") == "dead_end"), "dead end " + node)

    checks.require("I4", set(eligible_origins(old_net)) == set(eligible_origins(new_net)), "origins")
    checks.require("I4", set(eligible_destinations(old_net)) == set(eligible_destinations(new_net)), "destinations")
    pairs = [reachable_pairs(net, build_feeder_map(net)) for net in (old_net, new_net)]
    checks.require("I4", pairs[0] == pairs[1], "reachable pairs")

    # The lane count in DestinationInfo follows the repair; everything else must match.
    def strata(net):
        return {k: (v.stratum, v.feeder_edges, v.reachable_origins) for k, v in classify_destinations(net).items()}
    checks.require("I5", strata(old_net) == strata(new_net), "strata, feeders or reachable origins")
    checks.require("I6", seed_plan(old_net) == seed_plan(new_net), "seed blocks, TRAIN roster or permutations")


def _lane_facts(lane: ET.Element) -> Dict[str, Any]:
    facts = {k: lane.get(k) for k in ("speed", "length", "width", "allow", "disallow", "spreadType", "acceleration")}
    facts["params"] = sorted((p.get("key"), p.get("value")) for p in lane.findall("param"))
    return facts


def seed_plan(net) -> Dict[str, Any]:
    """I6. Classifier output only: no TEST demand is generated."""
    from tools.stats_protocol import freeze_seeds, pattern2_classifier, train_roster, training_permutation
    classify = pattern2_classifier(net)
    roster = train_roster(classify)
    return {"blocks": dict(freeze_seeds(classify).blocks), "roster": roster,
            "permutations": {seed: training_permutation(roster, seed) for seed in (101, 102, 103)}}


def demand_candidates(net_path) -> Dict[str, Any]:
    """Ordered candidate lists of the vehicle generator and of randomTrips.py."""
    import importlib.util
    import core.target_vehicles_generation_protocols as protocols
    generator = protocols.target_vehicles_generator(str(net_path))
    pool = generator.edge_list
    origins = generator._target_vehicles_generator__origin_candidates(pool)
    destinations = generator._target_vehicles_generator__destination_candidates(pool)
    module_spec = importlib.util.spec_from_file_location("_random_trips_probe", protocols.RANDOM_TRIPS_SCRIPT)
    random_trips = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(random_trips)
    import sumolib
    options = random_trips.get_options(["-n", str(net_path)])
    trips = random_trips.buildTripGenerator(sumolib.net.readNet(str(net_path)), options)
    return {
        "origins": [e.getID() for e in origins if not protocols.is_into_deadend(e)],
        "destinations": [e.getID() for e in destinations if not protocols.is_out_of_deadend(e)],
        **{name: ([e.getID() for e in part.net.getEdges()], list(part.cumulative_weights))
           for name, part in (("random_sources", trips.source_generator), ("random_sinks", trips.sink_generator))},
    }


def lane_reachability(doc: NetDoc) -> Dict[Tuple[str, int], Set[str]]:
    """External edges reachable from each lane without a lane change."""
    following = defaultdict(set)
    for link in doc.links:
        following[link[:2]].add(link[2:])
    result = {}
    for edge in doc.edges:
        for index in range(len(doc.lanes(edge))):
            seen, queue = set(), deque([(edge, index)])
            while queue:
                for lane in following[queue.popleft()] - seen:
                    seen.add(lane)
                    queue.append(lane)
            result[edge, index] = {e for e, _ in seen}
    return result


def check_lanes(checks: Checks, original: NetDoc, built: NetDoc, spec: TreatmentSpec,
                pairs: Iterable[Tuple[str, str]]) -> Dict[str, int]:
    """Exact connections, unfed lanes and lane-continuous paths."""
    rewritten = {e.edge for e in spec.edits}
    expected = {l for l in original.links if l.from_edge not in rewritten}
    expected |= {l for e in spec.edits for l in e.links("new")}
    found = set(built.links)
    checks.require("exact_connections", found == expected, "difference {}".format(sorted(map(str, found ^ expected))))

    def fed(doc):
        return {(l.to_edge, l.to_lane) for l in doc.links}
    old_fed, new_fed = fed(original), fed(built)
    kept = {e.edge: len(e.kept_lanes) for e in spec.edits}
    unfed = [(e, i) for e, i in old_fed if i < kept.get(e, len(original.lanes(e))) and (e, i) not in new_fed]
    checks.require("no_unfed_lanes", not unfed, sorted(unfed))

    reach = lane_reachability(built)
    by_origin = {e: set().union(*(reach[e, i] for i in range(len(built.lanes(e))))) for e in built.edges}
    pairs = sorted(pairs)
    broken = [(o, d) for o, d in pairs if d not in by_origin[o]]
    checks.require("continuous_lane_paths", not broken, "{} pairs, e.g. {}".format(len(broken), broken[:3]))
    return {"pairs": len(pairs), "pairs_without_lane_change_path": len(broken),
            "pairs_not_reachable_from_lane_0": sum(1 for o, d in pairs if d not in reach[o, 0])}


def check_signals(checks: Checks, original: NetDoc, built: NetDoc, spec: TreatmentSpec) -> None:
    removed = set(spec.removed_signals)
    checks.require("removed_signals_absent", not removed & set(built.signals), "tlLogic of a removed signal")
    checks.require("removed_signals_absent", not removed & {a.get("tl") for a in built.links.values()},
                   "a connection names a removed signal")
    at_removed = [str(l) for l, a in built.links.items()
                  if built.node_of(l) in spec.unset_junctions and ("linkIndex" in a or "tl" in a)]
    checks.require("removed_signals_absent", not at_removed, at_removed)
    checks.require("removed_signals_absent",
                   all(built.junctions[j].get("type") != "traffic_light" for j in spec.unset_junctions), "junction type")
    checks.require("removed_signals_absent", set(built.signals) == set(original.signals) - removed, "signal ID set")

    # Every remaining signal, not just the edited ones: netconvert may compact silently.
    found_links = built.signal_links()
    for signal, target in signal_targets(original, spec).items():
        if signal not in built.signals:
            continue
        checks.equal("signal_programs", (dict(built.signals[signal].attrib), built.phases(signal)),
                     (dict(target.attributes), [dict(p) for p in target.phases]), signal)
        checks.equal("signal_links", canonical_table(found_links[signal]), canonical_table(target.links), signal)

    old_links = original.signal_links()
    for signal in sorted(set(built.signals) - set(spec.timing_exemptions)):
        for link, index in old_links[signal].items():
            moved = spec.map_link(link)
            checks.equal("signal_sequence", _light_sequence(built, signal, found_links[signal].get(moved)),
                         _light_sequence(original, signal, index), "{} {}".format(signal, link))


def _light_sequence(doc: NetDoc, signal: str, index: Optional[int]) -> Optional[List[Tuple]]:
    if index is None:
        return None
    return [(p["duration"], p.get("minDur"), p.get("maxDur"), p["state"][index]) for p in doc.phases(signal)]


def check_right_of_way(checks: Checks, original: NetDoc, built: NetDoc, spec: TreatmentSpec) -> List[Dict[str, Any]]:
    conflicts = simultaneous_signal_conflicts(built)
    checks.require("no_simultaneous_same_edge_foes", not conflicts, conflicts[:5])
    merges = same_edge_merges(built)
    checks.equal("same_edge_merges", set(merges), set(spec.same_edge_merges))

    for node, (from_edge, lanes) in spec.zippers.items():
        rights = built.right_of_way(node)
        competitors = [l for l in rights if l.from_edge == from_edge]
        checks.equal("zipper_right_of_way", len(competitors), lanes, node)
        for link, right in rights.items():
            rivals = {other for other in rights if other != link and other[2:] == link[2:]}
            checks.equal("zipper_right_of_way", right["state"], "Z" if rivals else "M", str(link))
            checks.equal("zipper_right_of_way", (set(right["foes"]), set(right["response"])), (rivals, rivals), str(link))
    zipper_links = {l for node in spec.zippers for l in built.right_of_way(node)}
    stray = [str(l) for l, a in built.links.items() if a["state"] == "Z" and l not in zipper_links]
    checks.require("zipper_right_of_way", not stray, "Z outside a zipper {}".format(stray))
    for node, kind in spec.node_types.items():
        if kind == "priority":  # One approach and nothing merges, so nobody yields.
            bad = [str(l) for l, r in built.right_of_way(node).items() if r["state"] != "M" or r["foes"] or r["response"]]
            checks.require("priority_right_of_way", not bad, bad)

    changed = changed_nodes(original, spec)
    for node in original.junctions:
        if node not in changed and any(original.node_of(l) == node for l in original.links):
            checks.require("untouched_junctions", original.right_of_way(node) == built.right_of_way(node), node)
            checks.require("untouched_junctions", original.junctions[node].get("shape") == built.junctions[node].get("shape"),
                           "shape of " + node)
    return [{"from": f, "to": t, "to_lane": lane, "from_lanes": [l.from_lane for l in links],
             "node": built.node_of(links[0]), "control": built.junctions[built.node_of(links[0])].get("type")}
            for (f, t, lane), links in sorted(merges.items())]


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def shape_length(shape: str) -> float:
    points = [tuple(map(float, p.split(",")[:2])) for p in shape.split()]
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def classify_geometry(edge: str, explicit: float, geometric: float) -> str:
    """``normal``, ``exception`` (Plan v3), ``neighbour_exception`` (own limit) or ``fail``."""
    delta, ratio = abs(explicit - geometric), explicit / geometric if geometric else math.inf
    if delta <= GEOMETRY_NORMAL_M and GEOMETRY_NORMAL_RATIO[0] <= ratio <= GEOMETRY_NORMAL_RATIO[1]:
        return "normal"
    if delta > GEOMETRY_HARD_M or not GEOMETRY_HARD_RATIO[0] <= ratio <= GEOMETRY_HARD_RATIO[1]:
        return "fail"
    if edge in GEOMETRY_EXCEPTIONS:
        return "exception"
    return "neighbour_exception" if delta <= GEOMETRY_NEIGHBOUR_LIMITS_M.get(edge, 0.0) else "fail"


def check_geometry(checks: Checks, original: NetDoc, built: NetDoc, spec: TreatmentSpec) -> Dict[str, Any]:
    """Explicit length against the length of the lane shape, for every lane near an edit."""
    nodes = changed_nodes(original, spec)
    edited = {e.edge for e in spec.edits}
    footprint = [e for e, x in original.edges.items() if e in edited or x.get("from") in nodes or x.get("to") in nodes]
    source = {e.edge: e.kept_lanes for e in spec.edits}
    lanes = []
    for edge in original.edges:
        old_lanes, new_lanes = original.lanes(edge), built.lanes(edge)
        kept = source.get(edge, tuple(range(len(old_lanes))))
        if edge not in footprint:
            checks.require("geometry_footprint", [l.get("shape") for l in old_lanes] == [l.get("shape") for l in new_lanes],
                           "{} changed shape outside the footprint".format(edge))
            continue
        for index, (new, old_index) in enumerate(zip(new_lanes, kept)):
            old = old_lanes[old_index]
            row: Dict[str, Any] = {"edge": edge, "lane": index, "original_lane": old_index}
            for name, lane in (("original", old), ("fixed", new)):
                explicit, geometric = float(lane.get("length")), shape_length(lane.get("shape"))
                row[name] = {"length_m": explicit, "shape_m": round(geometric, 2),
                             "delta_m": round(explicit - geometric, 2), "ratio": round(explicit / geometric, 4)}
            row["status"] = classify_geometry(edge, float(new.get("length")), shape_length(new.get("shape")))
            if row["status"] == "exception":
                row["reason"] = GEOMETRY_EXCEPTIONS[edge]
            elif row["status"] == "neighbour_exception":
                row["reason"] = "shares a junction with a narrowed edge; reviewed after Plan v3, own limit {} m".format(
                    GEOMETRY_NEIGHBOUR_LIMITS_M[edge])
            checks.require("geometry_limits", row["status"] != "fail", row)
            lanes.append(row)

    internal = []
    for link in sorted(built.links):
        if built.node_of(link) not in nodes:
            continue
        back = [l for l in original.links if spec.map_link(l) == link]
        old_chain = [original.internal_lanes[i] for i in original.internal_chain(back[0])] if back else []
        new_chain = [built.internal_lanes[i] for i in built.internal_chain(link)]
        row = {"link": str(link), "node": built.node_of(link),
               **{name: {"length_m": round(sum(float(l.get("length")) for l in chain), 2),
                         "speed_mps": [float(l.get("speed")) for l in chain]} if chain else None
                  for name, chain in (("original", old_chain), ("fixed", new_chain))}}
        if row["original"] != row["fixed"]:
            internal.append(row)
    return {"changed_nodes": nodes, "lanes": lanes, "internal_movements_changed": internal,
            "limits": {"normal_m": GEOMETRY_NORMAL_M, "hard_m": GEOMETRY_HARD_M,
                       "normal_ratio": list(GEOMETRY_NORMAL_RATIO), "hard_ratio": list(GEOMETRY_HARD_RATIO),
                       "neighbour_limits_m": dict(GEOMETRY_NEIGHBOUR_LIMITS_M)}}


def storage_table(original: NetDoc, built: NetDoc, spec: TreatmentSpec) -> Dict[str, Any]:
    """Lane-metres removed, and lane-metres that gain an exit."""
    rows = {}
    old_exit, new_exit = ({l[:2] for l in doc.links} for doc in (original, built))
    for edit in spec.edits:
        length = float(original.lanes(edit.edge)[0].get("length"))
        dropped = [i for i in range(edit.old_lanes) if i not in edit.kept_lanes]
        gained = [i for i, old in enumerate(edit.kept_lanes)
                  if (edit.edge, i) in new_exit and (edit.edge, old) not in old_exit]
        if dropped or gained:
            rows[edit.edge] = {"removed_lane_m": round(length * len(dropped), 2),
                               "removed_with_exit_lane_m": round(length * sum((edit.edge, i) in old_exit for i in dropped), 2),
                               "newly_usable_lane_m": round(length * len(gained), 2)}
    keys = ("removed_lane_m", "removed_with_exit_lane_m", "newly_usable_lane_m")
    return {"edges": rows, "total": {k: round(sum(r[k] for r in rows.values()), 2) for k in keys}}


# --------------------------------------------------------------------------
# Routing and loading
# --------------------------------------------------------------------------
def route_all_pairs(net: Path, pairs: Sequence[Tuple[str, str]], work: Path) -> Dict[Tuple[str, str], str]:
    """duarouter without --ignore-errors: one unroutable pair is a failure."""
    work.mkdir(parents=True, exist_ok=True)
    rows = "\n".join('<trip id="{}" depart="0" from="{}" to="{}"/>'.format(i, a, b) for i, (a, b) in enumerate(pairs))
    (work / "pairs.trips.xml").write_text("<routes>\n{}\n</routes>\n".format(rows), encoding="utf-8")
    result = subprocess.run(
        [find_binary("duarouter"), "-n", str(net), "--route-files", "pairs.trips.xml", "-o", "pairs.rou.xml",
         "--no-step-log", "--seed", "42"], cwd=work, capture_output=True, text=True, env=sumo_env())
    if result.returncode != 0:
        raise BuildError("duarouter failed: {}".format(tool_messages(result.stdout + result.stderr)[:5]))
    routes = {int(v.get("id")): v.find("route").get("edges")
              for v in ET.parse(work / "pairs.rou.xml").getroot().iter("vehicle")}
    return {pair: routes[i] for i, pair in enumerate(pairs) if i in routes}


def sumo_load_messages(sumocfg: Path, net: Optional[Path] = None, end: int = 5) -> List[str]:
    """Load a config with warnings on, for a few steps. Returns warnings and errors."""
    command = [find_binary("sumo"), "-c", str(sumocfg), "--end", str(end), "--no-step-log", "--duration-log.disable"]
    if net is not None:
        command += ["--net-file", str(net)]
    result = subprocess.run(command, capture_output=True, text=True, env=sumo_env(), cwd=tempfile.gettempdir())
    messages = [m for m in tool_messages(result.stdout + "\n" + result.stderr) if re.search("warning|error", m, re.I)]
    if result.returncode != 0:
        raise BuildError("SUMO could not load the config: {}".format(messages[:5]))
    return messages


# --------------------------------------------------------------------------
# Whole build
# --------------------------------------------------------------------------
@dataclass
class Build:
    spec: TreatmentSpec
    net: bytes
    report: Dict[str, Any]


def _clean_audit(report: Mapping[str, Any], net_name: str) -> Dict[str, Any]:
    """Audit without local paths and without the per-destination table (checked by I5)."""
    clean = {k: v for k, v in report.items() if k != "destinations"}
    clean["net"] = net_name
    clean["original_net"] = REFERENCE_NET if report["original_net"] else None
    return clean


def static_checks(original: NetDoc, original_path: Path, built_path: Path, spec: TreatmentSpec,
                  work: Path, output_name: str) -> Dict[str, Any]:
    """Gate S1 for one built net. Raises with the full list of failures."""
    prepare_environment()
    from core.demand_manifest import build_feeder_map, load_net
    from tools.audit_map import audit_network, reachable_pairs
    checks, built = Checks(), NetDoc(built_path.read_bytes())

    before = audit_network(original_path, REPO / REFERENCE_NET)
    after = audit_network(built_path)
    summary = {"before": audit_summary(original_path, original, before), "after": audit_summary(built_path, built, after)}
    for row, value in ORIGINAL_AUDIT.items():
        checks.equal("audit_original", summary["before"][row], value, row)
    for row, value in spec.expected_audit.items():
        checks.equal("audit_table", summary["after"][row], value, row)
    for limit in ("under_20m", "under_33m"):
        checks.equal("audit_table", after["short_edges"][limit], before["short_edges"][limit], limit)
    checks.equal("audit_table", after["uturns"]["uturns"], before["uturns"]["uturns"], "U-turns")
    # Which signals keep a defect follows from the treatment, not only how many.
    edited = set(spec.removed_signals) | set(spec.compacted)
    for finding in ("unused_links", "unserved_green_phases", "single_approach_all_red"):
        expected = {k: v for k, v in before["signals"][finding].items() if k.split("/")[0] not in edited}
        checks.equal("audit_table", after["signals"][finding], expected, finding)

    check_identity(checks, original, built, spec, original_path, built_path)
    net = load_net(original_path)
    pairs = sorted(reachable_pairs(net, build_feeder_map(net)))
    paths = check_lanes(checks, original, built, spec, pairs)
    check_signals(checks, original, built, spec)
    merges = check_right_of_way(checks, original, built, spec)
    geometry = check_geometry(checks, original, built, spec)

    old_routes = route_all_pairs(original_path, pairs, work / "routes_original")
    new_routes = route_all_pairs(built_path, pairs, work / "routes_built")
    checks.equal("duarouter_all_pairs", (len(old_routes), len(new_routes)), (len(pairs), len(pairs)))
    changed = sorted(p for p in pairs if old_routes.get(p) != new_routes.get(p))
    checks.raise_if_failed("Gate S1, treatment {}".format(spec.name))
    return {
        "checks": checks.passed, "merges": merges, "geometry": geometry, "lane_paths": paths,
        "storage": storage_table(original, built, spec), "audit_table": summary,
        "audit": {"before": _clean_audit(before, INPUT_NET), "after": _clean_audit(after, output_name)},
        "route_changes": {"note": "duarouter, free-flow, seed 42; reported, never a failure",
                          "pairs": len(pairs), "changed": len(changed), "changed_pairs": [list(p) for p in changed]},
    }


def describe_edits(original: NetDoc, spec: TreatmentSpec) -> Dict[str, Any]:
    targets = signal_targets(original, spec)
    return {
        "lanes": [{"edge": e.edge, "from": e.old_lanes, "to": len(e.kept_lanes), "kept_original_lanes": list(e.kept_lanes)}
                  for e in spec.narrowed],
        "connections": [{"edge": e.edge, "removed": sorted(str(l) for l in set(e.links("old")) - set(e.links("new"))),
                         "added": sorted(str(l) for l in set(e.links("new")) - set(e.links("old")))}
                        for e in spec.edits if set(e.old) != set(e.new)],
        "node_types": [{"node": n, "type": t} for n, t in sorted(spec.node_types.items())],
        "signals_removed": sorted(spec.removed_signals), "signals_compacted": list(spec.compacted),
        "links_written": [{"signal": s, "phases": [dict(p) for p in targets[s].phases],
                           "links": {str(i): str(l) for l, i in sorted(targets[s].links.items(), key=lambda x: x[1])}}
                          for s in explicit_signals(original, spec)],
    }


def build_treatment(name: str, input_net: Optional[Path] = None, work: Optional[Path] = None,
                    output_name: Optional[str] = None) -> Build:
    """Build and check one treatment in temporary directories. Nothing in the repo is written."""
    prepare_environment()
    spec = TREATMENTS[name]
    input_net = Path(input_net or REPO / INPUT_NET)
    output_name = output_name or default_outputs(name)["net"]
    data = input_net.read_bytes()
    if sha256_bytes(data) != FROZEN_SHA256[INPUT_NET]:
        raise InputError("The input net is not the frozen Original net")
    original = NetDoc(data)
    with contextlib.ExitStack() as stack:
        if work is None:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="fixed_nyc_")))
        # A second, unrelated directory: no path may leak into the result.
        other = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="fixed_nyc_repeat_")))
        control = no_edit_control(original, work / "control")
        net, messages = build_net(original, spec, work / "build")
        repeated, repeated_messages = build_net(original, spec, other / "again")
        if (net, messages) != (repeated, repeated_messages):
            raise BuildError("{}: two builds differ".format(name))
        original_path, built_path = work / "original.net.xml", work / "fixed.net.xml"
        original_path.write_bytes(data)
        built_path.write_bytes(net)
        static = static_checks(original, original_path, built_path, spec, work, output_name)
    report = {
        "schema_version": REPORT_SCHEMA_VERSION, "treatment": name,
        "inputs": {"net": INPUT_NET, "net_sha256": FROZEN_SHA256[INPUT_NET], "reference": REFERENCE_NET,
                   "reference_sha256": FROZEN_SHA256[REFERENCE_NET], "builder_sha256": sha256_path(__file__)},
        "tool": {"netconvert": SUMO_VERSION, "flags": list(NETCONVERT_FLAGS), "tls_unset": list(spec.unset_junctions)},
        "no_edit_control": control, "edits": describe_edits(original, spec),
        "timing_exemptions": list(spec.timing_exemptions), "messages": {"allowed": messages, "unexpected": []},
        "reproducible": True,
        "not_covered_here": {"I7": "test_build_fixed_nyc_map.py compares generated demand",
                             "trajectory_hashes": "Plan v2 section 5.2, needs eval_suite.py"},
        **static,
    }
    return Build(spec, net, report)


# --------------------------------------------------------------------------
# Outputs and paths
# --------------------------------------------------------------------------
def default_outputs(treatment: str) -> Dict[str, str]:
    if treatment == "full":
        return dict(MAIN_OUTPUTS)
    stem = "configurations/maps/ablations/simple_nyc_fixed.{}".format(treatment)
    return {"net": stem + ".net.xml", "report": stem + ".build_report.json"}


def _identity(path: Path) -> Optional[Tuple[int, int]]:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino


def check_output_paths(outputs: Mapping[str, Path], root: Path, treatment: str,
                       read_only: Iterable[Path] = ()) -> None:
    """Refuse symlinks, hard links and aliases of protected files or of another output."""
    root = root.resolve()
    protected = [*protected_files().values(), *protected_files(root).values(), *map(Path, read_only)]
    protected_paths = {p.resolve() for p in protected}
    protected_ids = {_identity(p) for p in protected} - {None}
    other_defaults = {(root / p).resolve(): t for t in TREATMENTS if t != treatment
                      for p in default_outputs(t).values()}
    if not str(outputs["net"]).endswith(".net.xml"):
        raise InputError("Net outputs must end in .net.xml: {}".format(outputs["net"].name))
    seen_paths: Dict[Path, str] = {}
    seen_ids: Dict[Tuple[int, int], str] = {}
    for name, path in outputs.items():
        resolved = path.resolve()
        if path.is_symlink():
            raise InputError("Output {} is a symlink: {}".format(name, path))
        if path.exists() and not path.is_file():
            raise InputError("Output {} is not a regular file: {}".format(name, path))
        if root not in resolved.parents:
            raise InputError("Output {} is outside {}: {}".format(name, root, path))
        if (root / STAGING_ROOT).resolve() in resolved.parents:
            raise InputError("Output {} is inside the staging directory".format(name))
        identity = _identity(path)
        if resolved in protected_paths or identity in protected_ids:
            raise InputError("Output {} is a protected input: {}".format(name, path))
        if resolved in other_defaults:
            raise InputError("Output {} belongs to treatment {}: {}".format(name, other_defaults[resolved], path))
        if resolved in seen_paths or (identity is not None and identity in seen_ids):
            raise InputError("Outputs {} and {} are the same file".format(
                name, seen_paths.get(resolved) or seen_ids.get(identity)))
        seen_paths[resolved] = name
        if identity is not None:
            seen_ids[identity] = name
        parent = next(p for p in resolved.parents if p.exists())
        if parent.stat().st_dev != root.stat().st_dev:
            raise InputError("Output {} is on another filesystem, so it cannot be replaced atomically".format(name))


def render_sumocfg(outputs: Mapping[str, Path]) -> bytes:
    """Same simulation time as Original and no netstate-dump. Paths are relative to the config."""
    folder = outputs["sumocfg"].parent
    net, routes = (Path(os.path.relpath(outputs[k], folder)).as_posix() for k in ("net", "routes"))
    routes = routes if routes.startswith("../") else "./" + routes
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<configuration>\n    <input>\n'
            '        <net-file value={}/>\n        <route-files value={}/>\n    </input>\n'
            '    <time>\n        <begin value="0"/>\n        <end value="200000"/>\n    </time>\n'
            '</configuration>\n').format(quoteattr(net), quoteattr(routes)).encode("utf-8")


def make_artifacts(build: Build, outputs: Mapping[str, Path], qualification: Optional[Mapping[str, Any]]) -> Dict[str, bytes]:
    """All output files. The report holds the hashes of the others."""
    artifacts = {"net": build.net}
    if "sumocfg" in outputs:
        artifacts["sumocfg"] = render_sumocfg(outputs)
        artifacts["routes"] = PLACEHOLDER_ROUTES
    status = {"required": build.spec.name == "full", "provided": qualification is not None,
              "artifact": dict(qualification) if qualification is not None else None}
    report = dict(build.report, qualification=status, outputs={
        **{"{}_sha256".format(k): sha256_bytes(v) for k, v in artifacts.items()},
        "net_canonical_sha256": sha256_bytes(canonical_xml(build.net).encode("utf-8"))})
    artifacts["report"] = json_bytes(report)
    leaked = local_path_leaks(artifacts["report"].decode("utf-8"))
    if leaked:
        raise BuildError("The build report contains local paths: {}".format(leaked[:3]))
    return artifacts


def local_path_leaks(text: str) -> List[str]:
    """Absolute paths, the user name's home and timestamps must never reach the report."""
    patterns = [r"/tmp\b[^\"]*", r"/home/[^\"]*", r"/Users/[^\"]*", r"\d{4}-\d\d-\d\dT\d\d:\d\d[^\"]*", r'"/[^"]*"',
                re.escape(str(REPO)), re.escape(tempfile.gettempdir())]
    return [m.group(0) for p in patterns for m in re.finditer(p, text)]


def check_qualification(artifact: Optional[Mapping[str, Any]], build: Build) -> None:
    """The dynamic gate must have passed for exactly this net, protocol and script.

    ``validate_artifact`` checks every raw field and recomputes all criteria; the stored verdict counts for
    nothing. Criterion P7 gates all insertions of 0-600 s. Those of 60-600 s and the insertion delay are only
    diagnostics: lanes 1 and 2 of 496993765#0 are dead ends on Original and usable on Fixed, so vehicles that
    Original inserts after 60 s already fit in before. tools/qualify_merges.py gives the numbers.
    """
    if artifact is None:
        if build.spec.name == "full":
            raise BuildError("Publishing 'full' needs --qualification: run tools/qualify_merges.py on a --stage-only build")
        return
    from tools.qualify_merges import validate_artifact
    problems = validate_artifact(artifact, sha256_bytes(build.net), FROZEN_SHA256[INPUT_NET], build.spec.name)
    if problems:
        raise BuildError("Qualification rejected: {}".format("; ".join(problems[:8])))


def verify_loads(sumocfg: Path) -> None:
    """The staged config must load directly in SUMO without a single warning."""
    messages = sumo_load_messages(sumocfg)
    if messages:
        raise BuildError("SUMO reports problems with the staged config: {}".format(messages[:5]))


# --------------------------------------------------------------------------
# Durable file operations
# --------------------------------------------------------------------------
def fsync_directory(path: Path) -> None:
    handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def write_durable(path: Path, data: bytes) -> None:
    """Write next to the target, sync, then rename over it."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fsync_directory(path.parent)


def install_file(source: Path, target: Path) -> None:
    """One replacement of a publication. Separate, so that tests can make it fail."""
    os.replace(source, target)
    fsync_directory(target.parent)


def _hash_or_none(path: Path) -> Optional[str]:
    return sha256_path(path) if path.is_file() else None


# --------------------------------------------------------------------------
# Transaction
# --------------------------------------------------------------------------
PREPARED, INSTALLING, COMMITTED, CLEANED = "PREPARED", "INSTALLING", "COMMITTED", "CLEANED"
JOURNAL = "journal.json"


class Transaction:
    """Replaces several files so that a crash leaves either the old set or the new set.

    PREPARED: new files and backups are on disk, nothing is installed.
    INSTALLING: files are being replaced. COMMITTED: all are in place and verified.
    CLEANED: only temporary files are left. The journal goes before the backups, so a
    journal that still exists can always be recovered.
    """

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.staging = self.root / STAGING_ROOT

    # -- lock and journal ---------------------------------------------------
    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        self.staging.mkdir(parents=True, exist_ok=True)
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

    # -- publication --------------------------------------------------------
    def publish(self, artifacts: Mapping[str, bytes], outputs: Mapping[str, Path], verify=None) -> None:
        """Install ``artifacts``. ``verify(paths)`` sees the staged files first. Needs the lock."""
        build_id = "{}-{}".format(sha256_bytes(artifacts["net"])[:12], sha256_bytes(artifacts["report"])[:12])
        folder = self.staging / build_id
        if folder.exists():
            shutil.rmtree(folder)
        order = [k for k in INSTALL_ORDER if k in artifacts]
        relative = {k: outputs[k].resolve().relative_to(self.root) for k in order}
        try:
            entries = []
            for name in order:
                staged, target = folder / "new" / relative[name], self.root / relative[name]
                staged.parent.mkdir(parents=True, exist_ok=True)
                write_durable(staged, artifacts[name])
                if target.exists():
                    backup = folder / "old" / relative[name]
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    write_durable(backup, target.read_bytes())
                entries.append({"path": relative[name].as_posix(), "new": sha256_bytes(artifacts[name]),
                                "old": _hash_or_none(target)})
            if verify is not None:
                verify({name: folder / "new" / relative[name] for name in order})
            for directory in sorted(p for p in folder.rglob("*") if p.is_dir()):
                fsync_directory(directory)
            fsync_directory(folder)
            fsync_directory(self.staging)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)  # Nothing is installed yet.
            raise
        missing_parents = sorted({p.as_posix() for e in entries for p in Path(e["path"]).parents
                                  if p != Path(".") and not (self.root / p).exists()})
        journal = {"entries": entries, "created_directories": missing_parents}
        try:
            self._write_journal(folder, journal, PREPARED)
            self._write_journal(folder, journal, INSTALLING)
            for entry in entries:
                target = self.root / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                install_file(folder / "new" / entry["path"], target)
            if not self._all_installed(journal):
                raise BuildError("Installed files do not match the build")
            self._write_journal(folder, journal, COMMITTED)
        except (Exception, KeyboardInterrupt):
            self._roll_back(folder, journal)
            raise
        self._clean(folder, journal)

    def _all_installed(self, journal: Mapping[str, Any]) -> bool:
        return all(_hash_or_none(self.root / e["path"]) == e["new"] for e in journal["entries"])

    def _clean(self, folder: Path, journal: Dict[str, Any]) -> None:
        self._write_journal(folder, journal, CLEANED)
        (folder / JOURNAL).unlink()
        fsync_directory(folder)
        shutil.rmtree(folder)

    def _roll_back(self, folder: Path, journal: Dict[str, Any]) -> None:
        """Restore the old set. Safe to repeat after another crash."""
        for entry in reversed(journal["entries"]):
            target = self.root / entry["path"]
            found = _hash_or_none(target)
            if found == entry["old"]:
                continue
            if found not in (entry["new"], None):
                raise BuildError("{} was changed by someone else during a publication. Resolve it by hand; "
                                 "the backups are in {}".format(entry["path"], folder.relative_to(self.root)))
            if entry["old"] is None:
                target.unlink()
                fsync_directory(target.parent)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                write_durable(target, (folder / "old" / entry["path"]).read_bytes())
        for name in sorted(journal["created_directories"], key=len, reverse=True):
            with contextlib.suppress(OSError):  # Missing, or in use by now.
                (self.root / name).rmdir()
        self._clean(folder, journal)

    # -- recovery -----------------------------------------------------------
    def recover(self) -> List[str]:
        """Finish or undo interrupted publications. Needs the lock."""
        actions = []
        for path in self.journals():
            folder, journal = path.parent, json.loads(path.read_text(encoding="utf-8"))
            if journal["state"] in (COMMITTED, CLEANED):
                self._clean(folder, journal)
                actions.append("finished {}".format(folder.name))
            elif journal["state"] == INSTALLING and self._all_installed(journal):
                self._write_journal(folder, journal, COMMITTED)
                self._clean(folder, journal)
                actions.append("rolled forward {}".format(folder.name))
            else:
                self._roll_back(folder, journal)
                actions.append("rolled back {}".format(folder.name))
        for folder in self.staging.iterdir():
            if folder.is_dir():  # Without a journal nothing was installed, or all was cleaned.
                shutil.rmtree(folder)
        return actions


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def publish(build: Build, outputs: Mapping[str, Path], root: Path, qualification: Optional[Mapping[str, Any]],
            read_only: Iterable[Path] = ()) -> List[str]:
    """Install a build. Returns what recovery had to do first."""
    check_qualification(qualification, build)
    transaction = Transaction(root)
    with transaction.lock():
        actions = transaction.recover()
        check_output_paths(outputs, root, build.spec.name, read_only)  # Again: things may have changed.
        routes = outputs.get("routes")
        if routes is not None and routes.exists() and routes.read_bytes() != PLACEHOLDER_ROUTES:
            raise BuildError("{} is no longer the empty placeholder, probably because training wrote to it. "
                             "Move it away first.".format(routes.name))
        transaction.publish(make_artifacts(build, outputs, qualification), outputs,
                            lambda staged: verify_loads(staged["sumocfg"]) if "sumocfg" in staged else None)
    return actions


def staged_path(directory: Path, output: Path, root: Path) -> Path:
    """Place of an output in a --stage-only directory, which stands in for configurations/."""
    relative = output.resolve().relative_to(root.resolve())
    return directory / (Path(*relative.parts[1:]) if relative.parts[0] == "configurations" else relative)


def stage(build: Build, outputs: Mapping[str, Path], root: Path, directory: Path,
          qualification: Optional[Mapping[str, Any]] = None) -> Dict[str, Path]:
    """Write a checked build to an empty directory. The config's relative paths work there."""
    if directory.is_symlink() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
        raise InputError("--stage-only needs a new or empty directory: {}".format(directory))
    if qualification is not None:
        check_qualification(qualification, build)
    placed = {}
    for name, data in make_artifacts(build, outputs, qualification).items():
        placed[name] = staged_path(directory, outputs[name], root)
        placed[name].parent.mkdir(parents=True, exist_ok=True)
        placed[name].write_bytes(data)
    if "sumocfg" in placed:
        verify_loads(placed["sumocfg"])
    return placed


def check_installed(build: Build, outputs: Mapping[str, Path], root: Path) -> None:
    """Compare the installed files with a fresh build, byte for byte. Writes nothing."""
    require_clean_journal(root)
    missing = [k for k, p in outputs.items() if not p.is_file()]
    if missing:
        raise BuildError("Not installed: {}".format(sorted(missing)))
    try:
        qualification = json.loads(outputs["report"].read_text(encoding="utf-8"))["qualification"]["artifact"]
    except (ValueError, KeyError, TypeError) as error:
        raise BuildError("The installed build report is not readable: {!r}".format(error)) from None
    check_qualification(qualification, build)
    expected = make_artifacts(build, outputs, qualification)
    different = sorted(k for k, data in expected.items() if outputs[k].read_bytes() != data)
    if different:
        raise BuildError("Installed files differ from a fresh build: {}".format(different))


def require_clean_journal(root: Path) -> None:
    dirty = Transaction(root).journals()
    if dirty:
        raise BuildError("An interrupted publication was found ({}). Run the builder in publishing mode to "
                         "recover it.".format(", ".join(p.parent.name for p in dirty)))


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the repaired NYC network from the frozen Original net.")
    parser.add_argument("--treatment", choices=sorted(TREATMENTS), default="full")
    parser.add_argument("--input-net", default=None, help="Default: {}. Any other content is refused.".format(INPUT_NET))
    parser.add_argument("--reference-net", default=None, help="Default: {}".format(REFERENCE_NET))
    parser.add_argument("--output-net")
    parser.add_argument("--output-sumocfg", help="Treatment 'full' only")
    parser.add_argument("--output-routes", help="Treatment 'full' only")
    parser.add_argument("--report-json")
    parser.add_argument("--output-root", default=str(REPO),
                        help="Directory that holds configurations/ for outputs, staging and journal")
    parser.add_argument("--qualification", help="Result of tools/qualify_merges.py. Required to publish 'full'")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage-only", metavar="DIR", help="Build and check into a new or empty directory; do not publish")
    mode.add_argument("--check-only", action="store_true", help="Compare the installed files with a fresh build")
    parser.add_argument("--keep-work", metavar="DIR", help="Keep intermediate files in a new or empty directory")
    return parser.parse_args(argv)


def resolve_outputs(args: argparse.Namespace, root: Path) -> Dict[str, Path]:
    outputs = {k: root / v for k, v in default_outputs(args.treatment).items()}
    for name, value in (("net", args.output_net), ("sumocfg", args.output_sumocfg),
                        ("routes", args.output_routes), ("report", args.report_json)):
        if value is None:
            continue
        if name not in outputs:
            raise InputError("Ablations write no {}".format(name))
        outputs[name] = Path(os.path.abspath(value))
    return outputs


def run(args: argparse.Namespace) -> None:
    root = Path(os.path.abspath(args.output_root))
    if not root.is_dir():
        raise InputError("--output-root {} is not a directory".format(root))
    outputs = resolve_outputs(args, root)
    read_only = [Path(p) for p in (args.input_net, args.reference_net, args.qualification) if p]
    for path in read_only:
        if not path.is_file():
            raise InputError("{} does not exist".format(path))
    if args.reference_net and sha256_path(args.reference_net) != FROZEN_SHA256[REFERENCE_NET]:
        raise InputError("The reference net is not the frozen OSM net")
    check_output_paths(outputs, root, args.treatment, read_only)
    for binary in ("netconvert", "duarouter", "sumo"):
        find_binary(binary)
    before = snapshot_protected()
    if args.check_only:
        require_clean_journal(root)
        if args.keep_work:
            raise InputError("--check-only writes nothing, so it does not accept --keep-work")
        if args.qualification:
            raise InputError("--check-only uses the evidence in the installed report")
    qualification = None
    if args.qualification:
        try:
            qualification = json.loads(Path(args.qualification).read_text(encoding="utf-8"))
        except ValueError as error:
            raise InputError("The qualification file is not JSON: {}".format(error)) from None
    elif args.treatment == "full" and not args.stage_only and not args.check_only:
        raise BuildError("Publishing 'full' needs --qualification: run tools/qualify_merges.py on a --stage-only build")
    work = None
    if args.keep_work:
        work = Path(os.path.abspath(args.keep_work))
        if work.exists() and (not work.is_dir() or any(work.iterdir())):
            raise InputError("--keep-work needs a new or empty directory")
        work.mkdir(parents=True, exist_ok=True)
    stage_directory = Path(os.path.abspath(args.stage_only)) if args.stage_only else None
    if stage_directory is not None and stage_directory.exists() and (
            not stage_directory.is_dir() or any(stage_directory.iterdir())):
        raise InputError("--stage-only needs a new or empty directory: {}".format(stage_directory))

    output_name = outputs["net"].resolve().relative_to(root.resolve()).as_posix()
    try:
        build = build_treatment(args.treatment, args.input_net, work, output_name)
        verify_protected(before)
        if args.check_only:
            check_installed(build, outputs, root)
            print("OK: the installed {} files match a fresh build".format(args.treatment))
        elif stage_directory is not None:
            placed = stage(build, outputs, root, stage_directory, qualification)
            print("Staged {} in {}".format(args.treatment, stage_directory))
            print("net_sha256 {}  {}".format(sha256_bytes(build.net), placed["net"]))
        else:
            for action in publish(build, outputs, root, qualification, read_only):
                print("Recovery: {}".format(action))
            print("Published {} ({})".format(output_name, sha256_bytes(build.net)))
    finally:
        verify_protected(before)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        prepare_environment()
        run(args)
    except BuildError as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        return error.exit_code
    return 0


if __name__ == "__main__":
    # tools/qualify_merges.py and the tests import this module by its package name.
    sys.modules.setdefault("tools.build_fixed_nyc_map", sys.modules[__name__])
    sys.exit(main())
