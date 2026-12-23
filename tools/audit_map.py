"""Read-only audit of a SUMO network.

    python tools/audit_map.py --net map.net.xml [--osm-net original.net.xml.gz] [--json report.json]

Reports destination strata, dead-end lanes (and whether cropping the original map
caused them), short edges, lane drops, unusual speeds, traffic-light problems,
U-turns and reachability. Nothing is modified. Only passenger traffic counts.
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.demand_manifest import (  # noqa: E402
    MIN_REACHABLE_ORIGINS,
    STRATUM_X,
    build_feeder_map,
    classify_destinations,
    edges_reaching,
    eligible_destinations,
    eligible_origins,
    is_passenger,
    load_net,
    passenger_connections,
    passenger_edges,
    stratum_counts,
)

CROPPING_LOSS = "cropping_loss"
ORIGINAL_OSM = "original_osm"
NOT_IN_ORIGINAL = "not_in_original"
U_TURN = "t"


def _passenger_lanes(edge) -> List[Any]:
    return [lane for lane in edge.getLanes() if is_passenger(lane)]


# --------------------------------------------------------------------------
# Lanes and geometry
# --------------------------------------------------------------------------
def find_dead_lanes(net) -> Dict[str, List[int]]:
    """Lanes without an exit, on edges where another lane does have one."""
    dead = {}
    for edge in passenger_edges(net):
        connected = {c.getFromLane().getIndex() for c in passenger_connections(edge)}
        lanes = [lane.getIndex() for lane in _passenger_lanes(edge) if lane.getIndex() not in connected]
        if connected and lanes:
            dead[edge.getID()] = lanes
    return dead


def classify_dead_lanes(net, original_net=None) -> Dict[str, Dict[str, Any]]:
    """Dead lanes per edge. With an original network, also where they come from.

    ``cropping_loss``: a dead lane had an exit in the original, listed under
    ``lost_connections``. ``original_osm``: it was already dead there.
    """
    result = {}
    for edge_id, lanes in find_dead_lanes(net).items():
        edge = net.getEdge(edge_id)
        entry: Dict[str, Any] = {
            "dead_lanes": lanes,
            "lane_count": len(_passenger_lanes(edge)),
            "length_m": edge.getLength(),
        }
        if original_net is not None:
            if not original_net.hasEdge(edge_id):
                entry["origin"] = NOT_IN_ORIGINAL
            else:
                lost = sorted({
                    (c.getFromLane().getIndex(), c.getTo().getID(), c.getDirection())
                    for c in passenger_connections(original_net.getEdge(edge_id))
                    if c.getFromLane().getIndex() in lanes
                })
                entry["origin"] = CROPPING_LOSS if lost else ORIGINAL_OSM
                entry["lost_connections"] = [
                    {"from_lane": lane, "to_edge": to_edge, "direction": direction}
                    for lane, to_edge, direction in lost]
        result[edge_id] = entry
    return result


def find_short_edges(net, limit_m: float) -> Dict[str, float]:
    return {e.getID(): e.getLength() for e in passenger_edges(net) if e.getLength() < limit_m}


def find_lane_drops(net, min_from_lanes: int = 4, max_to_lanes: int = 1) -> List[Dict[str, Any]]:
    """Turns from a wide edge into a narrow one."""
    drops = []
    for edge in passenger_edges(net):
        from_lanes = len(_passenger_lanes(edge))
        if from_lanes < min_from_lanes:
            continue
        targets = {c.getTo().getID(): c.getTo() for c in passenger_connections(edge)}
        for target_id, target in sorted(targets.items()):
            to_lanes = len(_passenger_lanes(target))
            if to_lanes <= max_to_lanes:
                drops.append({"from": edge.getID(), "to": target_id,
                              "from_lanes": from_lanes, "to_lanes": to_lanes})
    return drops


def find_speed_outliers(net, low: float = 0.5, high: float = 2.0) -> Dict[str, Any]:
    """Lanes slower than ``low`` or faster than ``high`` times the median limit."""
    speeds = {lane.getID(): lane.getSpeed() for edge in passenger_edges(net) for lane in _passenger_lanes(edge)}
    if not speeds:
        return {"median_mps": None, "lanes": {}}
    median = statistics.median(speeds.values())
    return {"median_mps": median,
            "lanes": {k: v for k, v in speeds.items() if v < low * median or v > high * median}}


# --------------------------------------------------------------------------
# Traffic lights
# --------------------------------------------------------------------------
def audit_signals(net) -> Dict[str, Any]:
    """Traffic-light findings.

    * ``single_approach_all_red``: one incoming edge, yet some phase stops everyone.
    * ``unused_links``: signal indices without any connection.
    * ``unserved_green_phases``: phases whose only green links are unused.
    * ``never_green``: connections that no phase ever serves.
    * ``missing_links``: connections whose index is beyond the phase string.
    * ``conflicting_greens``: two crossing links with priority green ("G") at once.
    """
    report: Dict[str, Any] = {
        "signal_count": 0, "single_approach_all_red": {}, "unused_links": {}, "unserved_green_phases": {},
        "never_green": {}, "missing_links": {}, "conflicting_greens": {}}
    connections: Dict[str, List[Any]] = {}
    for edge in net.getEdges():
        for targets in edge.getOutgoing().values():
            for connection in targets:
                if connection.getTLSID():
                    connections.setdefault(connection.getTLSID(), []).append(connection)

    for signal in sorted(net.getTrafficLights(), key=lambda s: s.getID()):
        signal_id = signal.getID()
        report["signal_count"] += 1
        links: Dict[int, List[Any]] = {}
        for connection in connections.get(signal_id, []):
            links.setdefault(connection.getTLLinkIndex(), []).append(connection)
        approaches = {c.getFrom().getID() for group in links.values() for c in group}
        for program_id, program in sorted(signal.getPrograms().items()):
            key = "{}/{}".format(signal_id, program_id)
            states = [phase.state for phase in program.getPhases()]
            if not states:
                continue
            width = len(states[0])
            all_red = [i for i, state in enumerate(states) if set(state) <= set("rs")]
            if len(approaches) == 1 and all_red:
                report["single_approach_all_red"][key] = {
                    "approach": next(iter(approaches)), "phases": all_red,
                    "seconds": sum(program.getPhases()[i].duration for i in all_red)}
            unused = [i for i in range(width) if i not in links]
            if unused:
                report["unused_links"][key] = unused
            missing = sorted(i for i in links if i >= width)
            if missing:
                report["missing_links"][key] = missing
            unserved = []
            for index, state in enumerate(states):
                green = [i for i, light in enumerate(state) if light in "Gg"]
                if green and not any(i in links for i in green):
                    unserved.append(index)
            if unserved:
                report["unserved_green_phases"][key] = unserved
            never = [i for i in sorted(links) if i < width and not any(state[i] in "Ggos" for state in states)]
            if never:
                report["never_green"][key] = never
            conflicts = _conflicting_greens(states, links)
            if conflicts:
                report["conflicting_greens"][key] = conflicts
    return report


def _conflicting_greens(states: Sequence[str], links: Mapping[int, List[Any]]) -> List[Tuple[int, int, int]]:
    found = []
    for phase, state in enumerate(states):
        green = [(i, c) for i in sorted(links) if i < len(state) and state[i] == "G" for c in links[i]]
        for position, (first, a) in enumerate(green):
            for second, b in green[position + 1:]:
                node = a.getJunction()
                # Links from one edge diverge, and a joined signal spans several junctions.
                if a.getFrom() is b.getFrom() or node is not b.getJunction():
                    continue
                if node.areFoes(a.getJunctionIndex(), b.getJunctionIndex()):
                    found.append((phase, first, second))
    return sorted(set(found))


# --------------------------------------------------------------------------
# Reachability and U-turns
# --------------------------------------------------------------------------
def reachable_pairs(net, feeders: Mapping[str, Set[str]]) -> Set[Tuple[str, str]]:
    """Reachable (origin, destination) pairs among eligible edges, without same-edge trips."""
    origins = set(eligible_origins(net))
    return {(origin, destination)
            for destination in eligible_destinations(net)
            for origin in edges_reaching(destination, feeders) & origins if origin != destination}


def audit_uturns(net) -> Dict[str, Any]:
    """List U-turns and what removing all of them would break."""
    uturns = [c for e in passenger_edges(net) for c in passenger_connections(e) if c.getDirection() == U_TURN]
    before = reachable_pairs(net, build_feeder_map(net))
    after = reachable_pairs(net, build_feeder_map(net, use=lambda c: c.getDirection() != U_TURN))
    already_dead = find_dead_lanes(net)
    new_dead: Dict[str, List[int]] = {}
    for edge_id in sorted({c.getFrom().getID() for c in uturns}):
        edge = net.getEdge(edge_id)
        kept = {c.getFromLane().getIndex() for c in passenger_connections(edge) if c.getDirection() != U_TURN}
        lanes = [lane.getIndex() for lane in _passenger_lanes(edge)
                 if lane.getIndex() not in kept and lane.getIndex() not in already_dead.get(edge_id, [])]
        if lanes:
            new_dead[edge_id] = lanes
    return {
        "uturns": sorted("{}->{}".format(c.getFrom().getID(), c.getTo().getID()) for c in uturns),
        "reachable_pairs": len(before),
        "reachable_pairs_without_uturns": len(after),
        "lost_pairs": sorted(before - after)[:20],
        "new_dead_lanes_without_uturns": new_dead,
    }


# --------------------------------------------------------------------------
# Diagnostic lower bound
# --------------------------------------------------------------------------
def cut_crossing_lower_bound(
    releases: Sequence[float],
    earliest_crossings: Sequence[float],
    capacity_vps: float,
    burst: float,
    crosses_cut: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Lower bound on the mean time from release to crossing a destination's cut.

    DIAGNOSTIC ONLY: never use it to stop, route or rank anything. A small gap to
    it shows little headroom; a large gap shows nothing, because it is loose.

    It assumes at most ``capacity_vps * T + burst`` vehicles cross in any window of
    length T; both must be upper envelopes, and one violation voids the result.
    Trips that never cross the cut (``crosses_cut`` False, such as a trip starting
    on its destination edge) use none of its capacity and are left out.
    """
    if capacity_vps <= 0 or burst < 0:
        raise ValueError("capacity_vps must be positive and burst non-negative")
    if crosses_cut is None:
        crosses_cut = [True] * len(releases)
    if not len(releases) == len(earliest_crossings) == len(crosses_cut):
        raise ValueError("releases, earliest_crossings and crosses_cut must have equal length")
    trips = [(s, e) for s, e, crosses in zip(releases, earliest_crossings, crosses_cut) if crosses]
    if any(e < s for s, e in trips):
        raise ValueError("A vehicle cannot cross before its release")
    result = {"diagnostic_only": True, "eligible_trips": len(trips),
              "excluded_trips": len(releases) - len(trips), "mean_lower_bound_s": None}
    if trips:
        earliest = sorted(e for _, e in trips)
        crossings = [
            max(earliest[j] + max(k - j + 1 - burst, 0.0) / capacity_vps for j in range(k + 1))
            for k in range(len(earliest))
        ]
        result["mean_lower_bound_s"] = (sum(crossings) - sum(s for s, _ in trips)) / len(trips)
    return result


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def audit_network(net_path, osm_net_path=None, min_origins: int = MIN_REACHABLE_ORIGINS) -> Dict[str, Any]:
    net = load_net(net_path)
    original = None if osm_net_path is None else load_net(osm_net_path)
    destinations = classify_destinations(net, min_origins)
    dead = classify_dead_lanes(net, original)
    report = {
        "net": str(net_path),
        "original_net": None if osm_net_path is None else str(osm_net_path),
        "passenger_edges": len(passenger_edges(net)),
        "eligible_origins": len(eligible_origins(net)),
        "eligible_destinations": len(destinations),
        "strata": stratum_counts(destinations),
        "destinations": {k: {"stratum": v.stratum, "lanes": v.lanes, "feeder_edges": list(v.feeder_edges),
                             "reachable_origins": v.reachable_origins}
                         for k, v in destinations.items()},
        "dead_lanes": {
            "lane_count": sum(len(entry["dead_lanes"]) for entry in dead.values()),
            "edge_count": len(dead),
            "edges_by_origin": dict(Counter(e["origin"] for e in dead.values() if "origin" in e)),
            "edges": dead,
        },
        "short_edges": {"under_20m": find_short_edges(net, 20.0), "under_33m": find_short_edges(net, 33.0)},
        "lane_drops": find_lane_drops(net),
        "speed_outliers": find_speed_outliers(net),
        "signals": audit_signals(net),
        "uturns": audit_uturns(net),
    }
    return report


def format_report(report: Mapping[str, Any]) -> str:
    lines = ["Map audit: {}".format(report["net"])]
    if report["original_net"]:
        lines.append("Compared with: {}".format(report["original_net"]))
    lines.append("Edges: {} passenger, {} eligible origins, {} eligible destinations".format(
        report["passenger_edges"], report["eligible_origins"], report["eligible_destinations"]))
    lines.append("Strata: " + ", ".join("{}={}".format(k, v) for k, v in report["strata"].items()))
    for edge_id, info in report["destinations"].items():
        if info["stratum"] == STRATUM_X:
            lines.append("  X  {}: reachable from {} other origins".format(edge_id, info["reachable_origins"]))

    dead = report["dead_lanes"]
    lines.append("Dead-end lanes: {} on {} edges {}".format(
        dead["lane_count"], dead["edge_count"], dead["edges_by_origin"] or ""))
    for edge_id, entry in dead["edges"].items():
        lost = sorted({c["to_edge"] for c in entry.get("lost_connections", [])})
        lines.append("  {}: lanes {} of {}{}{}".format(
            edge_id, entry["dead_lanes"], entry["lane_count"],
            " [{}]".format(entry["origin"]) if "origin" in entry else "",
            ", lost exit to " + ", ".join(lost) if lost else ""))

    short = report["short_edges"]
    lines.append("Short edges: {} under 20 m, {} under 33 m".format(len(short["under_20m"]), len(short["under_33m"])))
    if short["under_20m"]:
        shortest = min(short["under_20m"], key=short["under_20m"].get)
        lines.append("  shortest: {} ({:.2f} m)".format(shortest, short["under_20m"][shortest]))
    lines.append("Turns from 4+ lanes into 1 lane: {}".format(len(report["lane_drops"])))
    lines.append("Speed outliers (median {} m/s): {}".format(
        report["speed_outliers"]["median_mps"], report["speed_outliers"]["lanes"] or "none"))

    signals = report["signals"]
    lines.append("Signals: {}".format(signals["signal_count"]))
    for key, label in (("single_approach_all_red", "single approach with an all-red phase"),
                       ("unused_links", "unused links"),
                       ("unserved_green_phases", "green phases serving no connection"),
                       ("never_green", "connections that never get green"),
                       ("missing_links", "connections beyond the phase string"),
                       ("conflicting_greens", "conflicting priority greens")):
        found = signals[key]
        lines.append("  {}: {}{}".format(label, len(found), " ({})".format(", ".join(found)) if found else ""))

    uturns = report["uturns"]
    lines.append("U-turns: {}; reachable pairs {} with them, {} without; new dead lanes without them: {}".format(
        len(uturns["uturns"]), uturns["reachable_pairs"], uturns["reachable_pairs_without_uturns"],
        uturns["new_dead_lanes_without_uturns"] or "none"))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only audit of a SUMO network.")
    parser.add_argument("--net", required=True, help="Network to audit (.net.xml or .net.xml.gz)")
    parser.add_argument("--osm-net", default=None, help="Uncropped original network to compare with")
    parser.add_argument("--min-origins", type=int, default=MIN_REACHABLE_ORIGINS,
                        help="Destinations reachable from fewer origins are stratum X")
    parser.add_argument("--json", default=None, help="Also write the full report to this file")
    args = parser.parse_args(argv)
    report = audit_network(args.net, args.osm_net, args.min_origins)
    print(format_report(report))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
