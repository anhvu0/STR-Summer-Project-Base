"""Per-vehicle outcome contract shared by every run loop and every tripinfo consumer.

Design: docs/fix_design_2026-12.md (F2 and amendments A1 to A3). Every *intended* controlled
vehicle (taken from the demand, never from the live vehicle list) ends in exactly one state:

- ``arrived``               SUMO arrival at the end of a route whose last edge is the destination;
- ``arrived_via_teleport``  the same, but the route ended during a teleport (counted as arrived,
                            reported separately);
- ``ended_elsewhere``       SUMO arrival at the end of a route that does not end at the destination
                            (plan.md P12: vehicles that finish their insertion stub);
- ``capped``                not arrived when the run stopped (still driving, still teleporting,
                            or never inserted; ``never_inserted`` is kept as a flag);
- ``vanished``              left the simulation without an arrival and outside a teleport. With the
                            removal guard below this cannot happen; it is an integrity failure.

Only ``arrived`` and ``arrived_via_teleport`` count as completed. A vehicle that ended elsewhere is
never charged its (short) elapsed time.

Why the route end decides arrival: with vehicle removal disabled (``assert_no_vehicle_removal``),
SUMO puts a vehicle in the arrived list only when it reaches the end of its current route, normally
or by a teleport arrival. A route-ID subscription tells when the route changes (probe A in the design
doc: a different ``setRoute`` and any ``changeTarget`` create a new route ID under traci and libsumo;
an identical ``setRoute`` keeps it), so the cached route end is exact.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ARRIVED = "arrived"
ARRIVED_VIA_TELEPORT = "arrived_via_teleport"
ENDED_ELSEWHERE = "ended_elsewhere"
CAPPED = "capped"
VANISHED = "vanished"

COMPLETED_STATES = (ARRIVED, ARRIVED_VIA_TELEPORT)
ALL_STATES = (ARRIVED, ARRIVED_VIA_TELEPORT, ENDED_ELSEWHERE, CAPPED, VANISHED)

# Bump when the meaning of a state or of the outcome times changes; written next to results.
# v2: fail-closed route evidence, seeded initial route ends, unobserved arrivals (impl review).
OUTCOME_PROTOCOL_VERSION = "outcomes-v2-2026-12-19"


class IntegrityError(RuntimeError):
    """A run that must not be scored, cached or ranked."""


# ---------------------------------------------------------------------------
# Removal guard
# ---------------------------------------------------------------------------

_REMOVAL_OPTION_EXPECTATIONS = (
    # option, predicate on the string value, explanation
    ("time-to-teleport.remove", lambda v: str(v).strip().lower() in ("false", "0", ""),
     "jammed vehicles would be removed and reported as arrived"),
    ("collision.action", lambda v: str(v).strip().lower() != "remove",
     "colliding vehicles would be removed and reported as arrived"),
    ("max-depart-delay", lambda v: float(v) < 0 if str(v).strip() not in ("",) else True,
     "vehicles waiting to depart would be discarded"),
)


def assert_no_vehicle_removal(traci_module) -> Dict[str, str]:
    """Refuse to run if SUMO is configured to remove vehicles (they would appear as arrivals).

    Reads the live options of the running simulation, so it covers the sumocfg and the
    command line together, under traci and libsumo.
    """
    seen: Dict[str, str] = {}
    problems: List[str] = []
    for option, ok, why in _REMOVAL_OPTION_EXPECTATIONS:
        try:
            value = traci_module.simulation.getOption(option)
        except Exception as exc:  # pragma: no cover - older SUMO without getOption
            raise IntegrityError(f"cannot read SUMO option {option!r}: {exc}") from exc
        seen[option] = str(value)
        try:
            good = ok(value)
        except (TypeError, ValueError):
            good = False
        if not good:
            problems.append(f"{option}={value!r}: {why}")
    if problems:
        raise IntegrityError("SUMO vehicle removal is enabled; outcomes would be wrong: " + "; ".join(problems))
    return seen


# ---------------------------------------------------------------------------
# Initial routes from the demand files of the running simulation
# ---------------------------------------------------------------------------

def initial_route_ends_from_files(paths: Iterable[str], vehicle_ids: Iterable[str]) -> Dict[str, str]:
    """Last edge of each listed vehicle's initial route, read from SUMO route files.

    Covers embedded <route edges=...>, a route="id" reference to a named route in the same files,
    and trips (to=...). Vehicles not found are left out (the tracker then relies on what it sees).
    """
    wanted = set(str(v) for v in vehicle_ids)
    named: Dict[str, str] = {}
    pending: Dict[str, str] = {}
    out: Dict[str, str] = {}
    for path in paths:
        for _event, elem in ET.iterparse(path):
            tag = elem.tag
            if tag == "route" and elem.get("id") and elem.get("edges"):
                named[elem.get("id")] = elem.get("edges").split()[-1]
            elif tag in ("vehicle", "trip") and elem.get("id") in wanted:
                vid = elem.get("id")
                child = elem.find("route")
                if child is not None and child.get("edges"):
                    out[vid] = child.get("edges").split()[-1]
                elif elem.get("route"):
                    pending[vid] = elem.get("route")
                elif elem.get("to"):
                    out[vid] = elem.get("to")
                elem.clear()
    for vid, rid in pending.items():
        if rid in named:
            out[vid] = named[rid]
    return out


def initial_route_ends_from_sumo(traci_module, vehicle_ids: Iterable[str]) -> Dict[str, str]:
    """``initial_route_ends_from_files`` on the route files of the running simulation."""
    paths = route_files_of_sumo(traci_module)
    return initial_route_ends_from_files(paths, vehicle_ids) if paths else {}


def demand_roster_from_files(paths: Iterable[str]) -> Tuple[Dict[str, float], bool]:
    """Every vehicle/trip ID with its scheduled departure, and whether any <flow> is present
    (flow-generated IDs cannot be listed in advance)."""
    roster: Dict[str, float] = {}
    has_flows = False
    for path in paths:
        for _event, elem in ET.iterparse(path):
            if elem.tag in ("vehicle", "trip"):
                try:
                    roster[str(elem.get("id"))] = float(elem.get("depart", "nan"))
                except ValueError:
                    roster[str(elem.get("id"))] = float("nan")
                elem.clear()
            elif elem.tag == "flow":
                has_flows = True
    return roster, has_flows


def route_files_of_sumo(traci_module) -> List[str]:
    """Resolved paths of the running simulation's route files."""
    try:
        files = str(traci_module.simulation.getOption("route-files") or "")
    except Exception:
        return []
    try:
        cfg = str(traci_module.simulation.getOption("configuration-file") or "")
    except Exception:
        cfg = ""
    paths = []
    for f in (x.strip() for x in files.split(",")):
        if not f:
            continue
        if os.path.isabs(f):
            cands = [f]
        else:
            # SUMO resolves config entries against the config file and command-line ones against
            # the working directory; refuse to guess when both exist and differ.
            cands = [c for c in ((os.path.join(os.path.dirname(os.path.abspath(cfg)), f) if cfg else None),
                                 os.path.abspath(f)) if c]
        found = [c for c in dict.fromkeys(os.path.abspath(c) for c in cands) if os.path.exists(c)]
        if len(found) > 1 and len({open(c, "rb").read() for c in found}) > 1:
            raise IntegrityError(f"route file {f!r} is ambiguous: {found}")
        if found:
            paths.append(found[0])
    return paths


# ---------------------------------------------------------------------------
# Live tracking (StrSumo and the training loop)
# ---------------------------------------------------------------------------

@dataclass
class _VehicleTrack:
    destination: str
    scheduled_depart: float
    route: Tuple[str, ...] = ()
    route_id: Optional[str] = None
    route_index: int = -1
    seen: bool = False
    first_seen_step: Optional[int] = None
    insertion_lane: Optional[str] = None
    last_normal_edge: Optional[str] = None
    traversed: List[str] = field(default_factory=list)
    traversed_steps: List[int] = field(default_factory=list)
    route_replacements: int = 0
    teleports: int = 0
    state: Optional[str] = None
    end_step: Optional[int] = None
    crosscheck_ok: Optional[bool] = None
    # Set when a route re-read failed: the cached route end may be stale and no longer decides
    # the arrival state (fail closed, Codex impl review round 1).
    route_uncertain: bool = False
    # Normal edges the vehicle was actually seen on (live road ID), in order, no repeats.
    observed_edges: List[str] = field(default_factory=list)
    arrived_unobserved: bool = False


class RouteEndTracker:
    """Tracks each intended vehicle's current route, traversed edges and final state.

    Call order per simulation step:
      1. ``observe(vid, route_id, route_index, road_id, step)`` for every live intended vehicle
         (values from the vehicle subscription);
      2. after the controller acted and before ``simulationStep``: ``refresh(vid)`` for every
         vehicle the controller may have rerouted;
      3. after ``simulationStep``: ``teleport_start(ids)``, ``teleport_end(ids)``,
         ``arrive(vid, step)`` for each intended vehicle in the arrived list, then
         ``check_vanished(prev_live, live_now, step)``;
      4. at the end of the run: ``finalize(step)``.
    """

    def __init__(
        self,
        intended: Mapping[str, Tuple[str, float]],
        get_route: Callable[[str], Sequence[str]],
        get_route_id: Optional[Callable[[str], str]] = None,
        get_route_index: Optional[Callable[[str], int]] = None,
        initial_route_end: Optional[Mapping[str, str]] = None,
    ):
        self._get_route = get_route
        self._get_route_id = get_route_id
        self._get_route_index = get_route_index
        self.tracks: Dict[str, _VehicleTrack] = {}
        for vid, (dest, depart) in intended.items():
            track = _VehicleTrack(destination=str(dest), scheduled_depart=float(depart))
            if initial_route_end and vid in initial_route_end:
                track.route = (str(initial_route_end[vid]),)
            self.tracks[str(vid)] = track
        self.unseeded = sum(1 for t in self.tracks.values() if not t.route)
        self.teleporting: set = set()
        self.counters: Dict[str, int] = {
            "arrival_crosscheck_mismatch": 0,
            "route_refreshes": 0,
            "route_refresh_failures": 0,
            "arrivals_with_uncertain_route": 0,
            "unobserved_arrivals": 0,
        }

    # -- per-step observation -------------------------------------------------
    def _load_route(self, track: _VehicleTrack, vid: str, route_id: Optional[str]) -> None:
        track.route = tuple(str(e) for e in self._get_route(vid))
        track.route_id = route_id
        track.route_uncertain = False
        self.counters["route_refreshes"] += 1

    def observe(self, vid, route_id, route_index, road_id, step, lane_id=None) -> None:
        track = self.tracks.get(str(vid))
        if track is None or track.state is not None:
            return
        vid = str(vid)
        idx = int(route_index) if route_index is not None else -1
        if not track.seen:
            track.seen = True
            track.first_seen_step = int(step)
            track.insertion_lane = lane_id
            self._load_route(track, vid, route_id)
            if 0 <= idx < len(track.route):
                self._append(track, track.route[: idx + 1], step)
            track.route_index = idx
        elif route_id != track.route_id:
            # Replaced since the last refresh (e.g. by SUMO itself); new route starts at the
            # current edge, so nothing in between was skipped.
            self._load_route(track, vid, route_id)
            track.route_replacements += 1
            self._extend_traversed_on_new_route(track, idx, step)
        else:
            if idx > track.route_index >= 0:
                self._append(track, track.route[track.route_index + 1: idx + 1], step)
            track.route_index = max(track.route_index, idx)
        if road_id and not str(road_id).startswith(":"):
            track.last_normal_edge = str(road_id)
            if not track.observed_edges or track.observed_edges[-1] != track.last_normal_edge:
                track.observed_edges.append(track.last_normal_edge)

    @staticmethod
    def _append(track: _VehicleTrack, edges, step) -> None:
        for edge in edges:
            track.traversed.append(edge)
            track.traversed_steps.append(int(step) if step is not None else -1)

    def _extend_traversed_on_new_route(self, track: _VehicleTrack, idx: int, step=None) -> None:
        if 0 <= idx < len(track.route):
            current = track.route[idx]
            if not track.traversed or track.traversed[-1] != current:
                self._append(track, [current], step)
        track.route_index = idx

    def refresh(self, vid, step=None) -> None:
        """Re-read the route after the controller may have changed it (before simulationStep)."""
        track = self.tracks.get(str(vid))
        if track is None or track.state is not None or not track.seen:
            return
        vid = str(vid)
        try:
            route_id = self._get_route_id(vid) if self._get_route_id else None
        except Exception:
            self._mark_uncertain(track)
            return
        if self._get_route_id is not None and route_id == track.route_id:
            return
        try:
            self._load_route(track, vid, route_id)
            idx = int(self._get_route_index(vid)) if self._get_route_index else 0
        except Exception:
            self._mark_uncertain(track)
            return
        track.route_replacements += 1
        self._extend_traversed_on_new_route(track, idx, step)

    def _mark_uncertain(self, track: _VehicleTrack) -> None:
        track.route_uncertain = True
        self.counters["route_refresh_failures"] += 1

    # -- events after simulationStep -------------------------------------------
    def teleport_start(self, ids: Iterable[str]) -> None:
        for vid in ids:
            vid = str(vid)
            track = self.tracks.get(vid)
            if track is not None and track.state is None:
                self.teleporting.add(vid)
                track.teleports += 1

    def teleport_end(self, ids: Iterable[str]) -> None:
        for vid in ids:
            self.teleporting.discard(str(vid))

    def arrive(self, vid, step) -> Optional[str]:
        vid = str(vid)
        track = self.tracks.get(vid)
        if track is None or track.state is not None:
            return None
        route_end = track.route[-1] if track.route else None
        if not track.seen:
            self.counters["unobserved_arrivals"] += 1
            track.arrived_unobserved = True
        if track.route_uncertain:
            # The route may have changed after the last good read: only direct evidence counts.
            self.counters["arrivals_with_uncertain_route"] += 1
            reached = track.last_normal_edge == track.destination and vid not in self.teleporting
            state = ARRIVED if reached else ENDED_ELSEWHERE
        elif route_end == track.destination:
            state = ARRIVED_VIA_TELEPORT if vid in self.teleporting else ARRIVED
        else:
            state = ENDED_ELSEWHERE
        # Cross-check only (never decides the state): the last observed normal edge should be
        # the route end or the edge before it (a short final edge crossed within one step).
        tail = set(track.route[-2:]) if track.route else set()
        track.crosscheck_ok = (vid in self.teleporting) or (track.last_normal_edge in tail) or not track.seen
        if not track.crosscheck_ok:
            self.counters["arrival_crosscheck_mismatch"] += 1
        if route_end and (not track.traversed or track.traversed[-1] != route_end) and state != ENDED_ELSEWHERE:
            # Complete the traversed sequence up to the route end.
            if 0 <= track.route_index < len(track.route):
                self._append(track, track.route[track.route_index + 1:], step)
        track.state = state
        track.end_step = int(step)
        self.teleporting.discard(vid)
        return state

    def check_vanished(self, live_before: Iterable[str], live_after: Iterable[str], arrived_now: Iterable[str], step) -> List[str]:
        after = set(str(v) for v in live_after)
        arrived_now = set(str(v) for v in arrived_now)
        vanished = []
        for vid in live_before:
            vid = str(vid)
            track = self.tracks.get(vid)
            if track is None or track.state is not None:
                continue
            if vid in after or vid in arrived_now or vid in self.teleporting:
                continue
            track.state = VANISHED
            track.end_step = int(step)
            vanished.append(vid)
        return vanished

    def finalize(self, step) -> Dict[str, str]:
        for track in self.tracks.values():
            if track.state is None:
                track.state = CAPPED
                track.end_step = int(step)
        return {vid: t.state for vid, t in self.tracks.items()}

    # -- queries ---------------------------------------------------------------
    def state(self, vid) -> Optional[str]:
        track = self.tracks.get(str(vid))
        return None if track is None else track.state

    def is_completed(self, vid) -> bool:
        return self.state(vid) in COMPLETED_STATES

    def never_inserted(self, vid) -> bool:
        track = self.tracks.get(str(vid))
        return track is not None and not track.seen and not track.arrived_unobserved

    def kept_initial_route(self, vid) -> Optional[bool]:
        track = self.tracks.get(str(vid))
        if track is None or not track.seen:
            return None
        return track.route_replacements == 0

    def summary(self) -> Dict[str, object]:
        counts = {s: 0 for s in ALL_STATES}
        never = 0
        replaced = 0
        teleported = 0
        for vid, t in self.tracks.items():
            if t.state is not None:
                counts[t.state] += 1
            if not t.seen and not t.arrived_unobserved:
                never += 1
            if t.route_replacements > 0:
                replaced += 1
            if t.teleports > 0:
                teleported += 1
        out: Dict[str, object] = {f"outcome_{k}": v for k, v in counts.items()}
        out["outcome_never_inserted"] = never
        out["outcome_intended"] = len(self.tracks)
        out["initial_route_unseeded"] = self.unseeded
        out["vehicles_route_replaced"] = replaced
        out["vehicles_kept_initial_route"] = sum(
            1 for t in self.tracks.values() if t.seen and t.route_replacements == 0)
        out["vehicles_teleported"] = teleported
        out.update(self.counters)
        return out

    def choice_opportunities(self, successors: Mapping[str, Iterable[str]]) -> int:
        """Vehicles that were SEEN on an edge, before their destination, with two or more distinct
        successor edges from which the destination is still reachable (a real fork).

        Independent of any controller counter (Codex impl review rounds 1-2): built from the live
        road IDs the tracker observed and the network's edge successors. A vehicle inserted on its
        destination, or on a corridor without forks, has none.
        """
        succ = {str(e): set(str(x) for x in nxt) for e, nxt in successors.items()}
        pred: Dict[str, set] = {}
        for e, nxt in succ.items():
            for x in nxt:
                pred.setdefault(x, set()).add(e)
        reach_cache: Dict[str, set] = {}

        def can_reach(dest: str) -> set:
            if dest not in reach_cache:
                seen = {dest}
                stack = [dest]
                while stack:
                    for p in pred.get(stack.pop(), ()):
                        if p not in seen:
                            seen.add(p)
                            stack.append(p)
                reach_cache[dest] = seen
            return reach_cache[dest]

        count = 0
        for t in self.tracks.values():
            if not t.seen:
                continue
            reach = can_reach(t.destination)
            for edge in t.observed_edges:
                if edge == t.destination:
                    break
                if len(succ.get(edge, set()) & reach) >= 2:
                    count += 1
                    break
        return count


def executed_prefix_report(tracker: RouteEndTracker, commit_log: Sequence[Tuple[str, int, Tuple[str, ...]]]) -> Dict[str, int]:
    """Compare every applied route commitment with the edges actually driven (design A3).

    A commitment made at step s with route R is checked against the edges first observed in
    (s, s_next], where s_next is the step of the vehicle's next commitment or its end. Those edges
    must equal the start of R[1:]. A commitment that is superseded before its end is normal; only a
    prefix that differs from what was driven is a mismatch. Report-only.
    """
    by_vehicle: Dict[str, List[Tuple[int, Tuple[str, ...]]]] = {}
    for vid, step, route in commit_log:
        by_vehicle.setdefault(str(vid), []).append((int(step), tuple(route)))
    out = {"commits_checked": 0, "commits_prefix_match": 0, "commits_prefix_mismatch": 0,
           "commits_fully_executed": 0, "commits_unobservable": 0}
    for vid, commits in by_vehicle.items():
        track = tracker.tracks.get(vid)
        if track is None:
            out["commits_unobservable"] += len(commits)
            continue
        commits.sort()
        end = track.end_step if track.end_step is not None else (max(track.traversed_steps) if track.traversed_steps else 0)
        for i, (s0, route) in enumerate(commits):
            s1 = commits[i + 1][0] if i + 1 < len(commits) else end
            driven = [e for e, st in zip(track.traversed, track.traversed_steps) if s0 < st <= s1]
            out["commits_checked"] += 1
            expected = list(route[1:1 + len(driven)])
            if driven == expected:
                out["commits_prefix_match"] += 1
                if len(driven) >= len(route) - 1:
                    out["commits_fully_executed"] += 1
            else:
                out["commits_prefix_mismatch"] += 1
    return out


# ---------------------------------------------------------------------------
# Tripinfo consumers
# ---------------------------------------------------------------------------

@dataclass
class TripOutcome:
    vehicle_id: str
    state: str
    destination: str
    arrival_edge: Optional[str]
    scheduled_depart: Optional[float]
    duration: Optional[float]        # SUMO duration (actual departure -> arrival or end)
    depart_delay: Optional[float]
    time_primary: Optional[float]    # scheduled departure -> arrival (arrived) or -> end (capped, lower bound)
    vaporized: str = ""
    never_inserted: bool = False

    @property
    def completed(self) -> bool:
        return self.state in COMPLETED_STATES


def _lane_to_edge(lane_id: Optional[str]) -> Optional[str]:
    if not lane_id:
        return None
    return lane_id.rsplit("_", 1)[0]


def from_tripinfo(
    path: str,
    intended: Mapping[str, str],
    scheduled_depart: Optional[Mapping[str, float]] = None,
    end_time: Optional[float] = None,
) -> Dict[str, TripOutcome]:
    """Classify every intended vehicle from a tripinfo file.

    The run must write ``--tripinfo-output.write-unfinished`` and
    ``--tripinfo-output.write-undeparted``. Raises IntegrityError on duplicate IDs, on a
    non-teleport vaporization, or on an intended vehicle missing from the file whose scheduled
    departure is not after ``end_time``.
    """
    intended = {str(k): str(v) for k, v in intended.items()}
    scheduled_depart = {str(k): float(v) for k, v in (scheduled_depart or {}).items()}
    out: Dict[str, TripOutcome] = {}
    for _event, elem in ET.iterparse(path):
        if elem.tag != "tripinfo":
            continue
        vid = elem.get("id")
        if vid not in intended:
            elem.clear()
            continue
        if vid in out:
            raise IntegrityError(f"{path}: duplicate tripinfo for controlled vehicle {vid}")
        dest = intended[vid]
        arrival = float(elem.get("arrival", "-1"))
        depart = float(elem.get("depart", "-1"))
        duration = float(elem.get("duration", "nan"))
        depart_delay = float(elem.get("departDelay", "nan"))
        vaporized = (elem.get("vaporized") or "").strip()
        arrival_edge = _lane_to_edge(elem.get("arrivalLane"))
        sched = scheduled_depart.get(vid)
        never = depart < 0
        if arrival >= 0:
            if vaporized and vaporized != "teleport":
                state = VANISHED
            elif arrival_edge == dest:
                state = ARRIVED_VIA_TELEPORT if vaporized == "teleport" else ARRIVED
            else:
                state = ENDED_ELSEWHERE
        else:
            state = VANISHED if vaporized and vaporized != "end" else CAPPED
        if state in COMPLETED_STATES:
            if sched is not None:
                time_primary = arrival - sched
            else:
                time_primary = duration + max(depart_delay, 0.0)
        elif state == CAPPED:
            stop = end_time if end_time is not None else (depart + duration if not never else None)
            time_primary = (stop - sched) if (stop is not None and sched is not None) else (
                duration + max(depart_delay, 0.0) if not never and math.isfinite(duration) else None)
        else:
            time_primary = None
        out[vid] = TripOutcome(vid, state, dest, arrival_edge, sched,
                               None if never else duration,
                               None if never else depart_delay,
                               time_primary, vaporized, never)
        elem.clear()
    for vid, dest in intended.items():
        if vid in out:
            continue
        sched = scheduled_depart.get(vid)
        if end_time is not None and sched is not None and sched > end_time:
            out[vid] = TripOutcome(vid, CAPPED, dest, None, sched, None, None, None, "", True)
        else:
            raise IntegrityError(
                f"{path}: controlled vehicle {vid} missing from tripinfo (scheduled {sched}, end {end_time}); "
                "was --tripinfo-output.write-undeparted set?")
    bad = [o.vehicle_id for o in out.values() if o.state == VANISHED]
    if bad:
        raise IntegrityError(f"{path}: {len(bad)} controlled vehicles removed by SUMO (vaporized): {bad[:5]}")
    return out


def summarize_outcomes(outcomes: Mapping[str, TripOutcome]) -> Dict[str, object]:
    counts = {s: 0 for s in ALL_STATES}
    for o in outcomes.values():
        counts[o.state] += 1
    n = max(len(outcomes), 1)
    done = [o.time_primary for o in outcomes.values() if o.completed and o.time_primary is not None]
    dur = [o.duration for o in outcomes.values() if o.completed and o.duration is not None]
    res: Dict[str, object] = {f"ctl_{k}": v for k, v in counts.items()}
    res["ctl_intended"] = len(outcomes)
    res["ctl_never_inserted"] = sum(1 for o in outcomes.values() if o.never_inserted)
    res["ctl_completion"] = round((counts[ARRIVED] + counts[ARRIVED_VIA_TELEPORT]) / n, 6)
    res["ctl_mean_time_completed"] = round(sum(done) / len(done), 3) if done else float("nan")
    res["ctl_mean_duration_completed"] = round(sum(dur) / len(dur), 3) if dur else float("nan")
    return res


def common_completers(outcomes_by_arm: Mapping[str, Mapping[str, TripOutcome]]) -> set:
    """Vehicle IDs completed in every arm (main comparison set, plan.md Phase 2)."""
    sets = [set(v for v, o in outs.items() if o.completed) for outs in outcomes_by_arm.values()]
    return set.intersection(*sets) if sets else set()


def penalized_time(outcome: TripOutcome, penalty_time: float) -> float:
    """Secondary comparison: completed trips keep their time; every other trip is charged
    ``penalty_time`` (fixed in advance), never its short elapsed time."""
    if outcome.completed and outcome.time_primary is not None:
        return float(outcome.time_primary)
    return float(penalty_time)


# ---------------------------------------------------------------------------
# Controller integrity (amendment A2): only zero-count invariants raise
# ---------------------------------------------------------------------------

def check_controller_integrity(stats: Mapping[str, object], arm_kind: str, context: str = "") -> List[str]:
    """Raise IntegrityError when a run must not be scored. Returns a list of report-only notes.

    arm_kind: "mappo", "dijkstra_traveltime", "dijkstra_distance", "assigned_route", "no_control"
    or "other".
    """
    problems: List[str] = []
    notes: List[str] = []
    if stats.get("aborted"):
        problems.append("simulation aborted")
    if int(stats.get("outcome_vanished", 0) or 0) > 0:
        problems.append(f"{stats.get('outcome_vanished')} vehicles vanished")
    metrics = stats.get("controller_runtime_metrics") or {}
    inserted = int(stats.get("outcome_intended", 0) or 0) - int(stats.get("outcome_never_inserted", 0) or 0)
    if (arm_kind in ("mappo", "dijkstra_traveltime", "dijkstra_distance", "assigned_route")
            and "decision_requests" in stats and int(stats.get("decision_requests") or 0) == 0
            and inserted > 0 and int(stats.get("vehicles_with_choice_opportunity", inserted) or 0) > 0):
        problems.append(f"{inserted} controlled vehicles drove but the controller was never asked for a decision")
    # Opportunity measured from the driven edges, not from controller counters. Stats without
    # the field fall back to the inserted count, or to "some opportunity" if that is unknown too.
    if "vehicles_with_choice_opportunity" in stats:
        opportunity = int(stats.get("vehicles_with_choice_opportunity") or 0)
    elif "outcome_intended" in stats:
        opportunity = inserted
    else:
        opportunity = 1
    req = int(stats.get("decision_requests", 0) or 0)
    ret = int(stats.get("decisions_returned", 0) or 0)
    attempts = int(stats.get("apply_attempts", 0) or 0)
    successes = int(stats.get("apply_success", 0) or 0)
    if arm_kind == "mappo":
        epochs = int(metrics.get("epoch_boundaries", 0) or 0)
        if epochs > 0:
            if int(metrics.get("candidate_epochs", 0) or 0) == 0:
                problems.append("MAPPO reached epoch boundaries but never had a feasible candidate")
            elif int(metrics.get("actor_applied_epochs", 0) or 0) == 0:
                problems.append("MAPPO had feasible candidates but the actor never applied a route")
            if int(metrics.get("multi_candidate_epochs", 0) or 0) == 0:
                notes.append("MAPPO never had two or more valid candidates at an epoch boundary")
        elif opportunity > 0:
            # Vehicles drove past points where a route could be chosen and the controller never
            # reached its own epoch logic: it is doing nothing.
            problems.append(f"MAPPO reached no epoch boundary although {opportunity} vehicles had a "
                            "choice opportunity")
        else:
            notes.append("MAPPO reached no epoch boundary; no vehicle had a choice opportunity")
    elif arm_kind in ("dijkstra_traveltime", "dijkstra_distance", "assigned_route"):
        label = "Dijkstra" if arm_kind != "assigned_route" else "assigned-route controller"
        if req > 0 and ret == 0 and opportunity > 0:
            problems.append(f"{label} received decision requests but returned no decision")
        if "apply_success" in stats and attempts > 0 and successes == 0:
            problems.append(f"{label}: all {attempts} route applications failed")
        if arm_kind == "dijkstra_traveltime" and req > 0 and opportunity > 0:
            if int(metrics.get("dynamic_weight_reads", 0) or 0) == 0:
                problems.append("travel-time Dijkstra made no successful live weight read")
    if attempts > 0 and successes == 0 and "apply_success" in stats and arm_kind == "mappo":
        problems.append(f"MAPPO: all {attempts} route applications through the harness failed")
    if problems:
        raise IntegrityError((context + ": " if context else "") + "; ".join(problems))
    return notes


# ---------------------------------------------------------------------------
# Guard for the fleet-metric evaluation scripts (Braess, two-route)
# ---------------------------------------------------------------------------

TRIPINFO_FLAGS = ("--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted")


def arm_kind_for(controller) -> str:
    """Integrity arm kind from the controller object (no import of the controller modules).

    A controller may declare ``integrity_arm_kind``; otherwise the class hierarchy decides, so
    subclasses (Toll-/Reservation-Dijkstra, the split policies) get their parent's checks.
    """
    declared = getattr(controller, "integrity_arm_kind", None)
    if declared:
        return str(declared)
    names = {k.__name__ for k in type(controller).__mro__}
    if "MAPPOPolicy" in names:
        return "mappo"
    if "DijkstraPolicy" in names:
        mode = str(getattr(controller, "weight_mode", "distance"))
        return "dijkstra_traveltime" if mode == "traveltime" else "dijkstra_distance"
    if "_AssignedRoutePolicy" in names:
        return "assigned_route"
    return "other"


def guard_fleet_eval_run(stats: Mapping[str, object], controller, context: str = "",
                         tripinfo_path: Optional[str] = None,
                         intended: Optional[Mapping[str, str]] = None) -> Dict[str, object]:
    """Checks for scripts whose primary metric is tripinfo duration + departDelay over all users.

    Such a metric would charge a controlled vehicle that ended away from its destination its short
    elapsed time (plan.md P12), so a run with one is refused rather than scored. With
    ``tripinfo_path`` and ``intended`` (controlled ID -> destination edge) the tripinfo file is
    classified independently and must agree with the live outcome of every controlled vehicle.
    Returns outcome columns to record next to the metric.
    """
    check_controller_integrity(stats, arm_kind_for(controller), context=context)
    elsewhere = int(stats.get("ended_elsewhere", 0) or 0)
    if elsewhere:
        raise IntegrityError(f"{context}: {elsewhere} controlled vehicles ended away from their destination; "
                             "the fleet travel-time metric cannot score this run")
    parity = None
    if tripinfo_path is not None and intended is not None:
        sched = stats.get("scheduled_depart_by_vehicle") or None
        trip = from_tripinfo(tripinfo_path, intended, scheduled_depart=sched,
                             end_time=float(stats.get("max_step", 0) or 0) or None)
        roster = stats.get("demand_roster")
        if roster:
            # The fleet metric averages every tripinfo row: the scored population must be the
            # realized demand, each vehicle once, none removed by SUMO.
            end = float(stats.get("max_step", 0) or 0)
            ids, removed = [], []
            for _event, elem in ET.iterparse(tripinfo_path):
                if elem.tag == "tripinfo":
                    ids.append(elem.get("id"))
                    vap = (elem.get("vaporized") or "").strip()
                    if vap and vap not in ("teleport", "end"):
                        removed.append(elem.get("id"))
                    elem.clear()
            expected = {v for v, dep in roster.items() if not (dep == dep and end and dep > end)}
            if len(ids) != len(set(ids)) or not expected <= set(ids) or removed:
                raise IntegrityError(f"{context}: tripinfo does not cover the realized demand once each "
                                     f"(rows {len(ids)}, unique {len(set(ids))}, missing "
                                     f"{sorted(expected - set(ids))[:5]}, removed {removed[:5]})")
        live = stats.get("final_state_by_vehicle") or {}
        disagree = [v for v, o in trip.items() if v in live and live[v] != o.state]
        missing = [v for v in intended if v not in live]
        if disagree or missing:
            raise IntegrityError(f"{context}: live outcomes and tripinfo disagree for {len(disagree)} vehicles "
                                 f"({disagree[:5]}), {len(missing)} intended vehicles not tracked ({missing[:5]})")
        elsewhere_trip = [v for v, o in trip.items() if o.state == ENDED_ELSEWHERE]
        if elsewhere_trip:
            raise IntegrityError(f"{context}: tripinfo shows {len(elsewhere_trip)} controlled vehicles ending away "
                                 f"from their destination ({elsewhere_trip[:5]})")
        parity = len(trip)
    return {
        "ctl_arrived": stats.get("outcome_arrived"),
        "ctl_arrived_via_teleport": stats.get("outcome_arrived_via_teleport"),
        "ctl_capped": stats.get("outcome_capped"),
        "ctl_never_inserted": stats.get("outcome_never_inserted"),
        "ctl_tripinfo_parity_checked": parity,
        "outcome_protocol": OUTCOME_PROTOCOL_VERSION,
    }
