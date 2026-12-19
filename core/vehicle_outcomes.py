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
OUTCOME_PROTOCOL_VERSION = "outcomes-v1-2026-12-19"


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
        self.teleporting: set = set()
        self.counters: Dict[str, int] = {
            "arrival_crosscheck_mismatch": 0,
            "route_refreshes": 0,
            "unobserved_arrivals": 0,
        }

    # -- per-step observation -------------------------------------------------
    def _load_route(self, track: _VehicleTrack, vid: str, route_id: Optional[str]) -> None:
        track.route = tuple(str(e) for e in self._get_route(vid))
        track.route_id = route_id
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
            return
        if self._get_route_id is not None and route_id == track.route_id:
            return
        try:
            self._load_route(track, vid, route_id)
            idx = int(self._get_route_index(vid)) if self._get_route_index else 0
        except Exception:
            return
        track.route_replacements += 1
        self._extend_traversed_on_new_route(track, idx, step)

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
        if route_end == track.destination:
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
        return track is not None and not track.seen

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
            if not t.seen:
                never += 1
            if t.route_replacements > 0:
                replaced += 1
            if t.teleports > 0:
                teleported += 1
        out: Dict[str, object] = {f"outcome_{k}": v for k, v in counts.items()}
        out["outcome_never_inserted"] = never
        out["outcome_intended"] = len(self.tracks)
        out["vehicles_route_replaced"] = replaced
        out["vehicles_kept_initial_route"] = sum(
            1 for t in self.tracks.values() if t.seen and t.route_replacements == 0)
        out["vehicles_teleported"] = teleported
        out.update(self.counters)
        return out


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

    arm_kind: "mappo", "dijkstra_traveltime", "dijkstra_distance", "no_control" or "other".
    """
    problems: List[str] = []
    notes: List[str] = []
    if stats.get("aborted"):
        problems.append("simulation aborted")
    if int(stats.get("outcome_vanished", 0) or 0) > 0:
        problems.append(f"{stats.get('outcome_vanished')} vehicles vanished")
    metrics = stats.get("controller_runtime_metrics") or {}
    inserted = int(stats.get("outcome_intended", 0) or 0) - int(stats.get("outcome_never_inserted", 0) or 0)
    if (arm_kind in ("mappo", "dijkstra_traveltime", "dijkstra_distance")
            and "decision_requests" in stats and int(stats.get("decision_requests") or 0) == 0 and inserted > 0):
        problems.append(f"{inserted} controlled vehicles drove but the controller was never asked for a decision")
    if arm_kind == "mappo":
        epochs = int(metrics.get("epoch_boundaries", 0) or 0)
        if epochs > 0:
            if int(metrics.get("candidate_epochs", 0) or 0) == 0:
                problems.append("MAPPO reached epoch boundaries but never had a feasible candidate")
            if int(metrics.get("multi_candidate_epochs", 0) or 0) == 0:
                problems.append("MAPPO never had two or more valid candidates at an epoch boundary")
            if int(metrics.get("actor_applied_epochs", 0) or 0) == 0:
                problems.append("MAPPO actor never applied a route")
        elif int(stats.get("decision_requests", 0) or 0) > 0:
            # A controller that never reaches its own epoch logic is doing nothing.
            problems.append("MAPPO received decision requests but reached no epoch boundary")
        else:
            notes.append("MAPPO reached no epoch boundary")
    elif arm_kind in ("dijkstra_traveltime", "dijkstra_distance"):
        req = int(stats.get("decision_requests", 0) or 0)
        ret = int(stats.get("decisions_returned", 0) or 0)
        if req > 0 and ret == 0:
            problems.append("Dijkstra received decision requests but returned no decision")
        if arm_kind == "dijkstra_traveltime" and req > 0:
            if int(metrics.get("dynamic_weight_reads", 0) or 0) == 0:
                problems.append("travel-time Dijkstra made no successful live weight read")
    if problems:
        raise IntegrityError((context + ": " if context else "") + "; ".join(problems))
    return notes


# ---------------------------------------------------------------------------
# Guard for the fleet-metric evaluation scripts (Braess, two-route)
# ---------------------------------------------------------------------------

TRIPINFO_FLAGS = ("--tripinfo-output.write-unfinished", "--tripinfo-output.write-undeparted")


def arm_kind_for(controller) -> str:
    """Integrity arm kind from the controller object (no import of the controller modules)."""
    name = type(controller).__name__
    if name == "MAPPOPolicy":
        return "mappo"
    if name == "DijkstraPolicy":
        mode = str(getattr(controller, "weight_mode", "distance"))
        return "dijkstra_traveltime" if mode == "traveltime" else "dijkstra_distance"
    return "other"


def guard_fleet_eval_run(stats: Mapping[str, object], controller, context: str = "") -> Dict[str, object]:
    """Checks for scripts whose primary metric is tripinfo duration + departDelay over all users.

    Such a metric would charge a controlled vehicle that ended away from its destination its short
    elapsed time (plan.md P12), so a run with one is refused rather than scored. Returns outcome
    columns to record next to the metric.
    """
    check_controller_integrity(stats, arm_kind_for(controller), context=context)
    elsewhere = int(stats.get("ended_elsewhere", 0) or 0)
    if elsewhere:
        raise IntegrityError(f"{context}: {elsewhere} controlled vehicles ended away from their destination; "
                             "the fleet travel-time metric cannot score this run")
    return {
        "ctl_arrived": stats.get("outcome_arrived"),
        "ctl_arrived_via_teleport": stats.get("outcome_arrived_via_teleport"),
        "ctl_capped": stats.get("outcome_capped"),
        "ctl_never_inserted": stats.get("outcome_never_inserted"),
        "outcome_protocol": OUTCOME_PROTOCOL_VERSION,
    }
