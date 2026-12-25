"""Trip ledger: what really happened to every scheduled trip.

Usage::

    ledger = TripLedger(manifest, horizon=4000)
    command += sumo_output_args(run_dir)       # keep these on the command line
    ... per step: ledger.record_step(...)      # StrSumo(trip_ledger=...) does this
    ... at the end: ledger.finalize_horizon(...)
    traci.close()                              # flushes tripinfo
    ledger.reconcile(tripinfo_path, log_paths=[error_log])
    ledger.summary()

There are two stores. ``RawEventJournal`` is append-only and holds what TraCI
reported. Outcomes are derived from it plus tripinfo, and only after
``traci.close()``: TraCI alone cannot show that a vehicle in the arrived list
really reached its destination.

Behaviour of SUMO 1.27 that this module relies on (checked on libsumo and traci):

* Tripinfo gives a vehicle that teleports past the end of its route an
  ``arrivalLane`` on its destination edge. Only ``vaporized="teleport"`` tells it
  apart from a real arrival, so ``vaporized`` is read before ``arrivalLane``.
* If that teleport starts in the step that removes the vehicle, the vehicle is in the
  arrived list *and* the starting-teleport list of that step. If it was already
  teleporting, ``getArrivedIDList()`` reports it one step late, and
  ``getTeleportingIDList()`` still lists it in between. If the run ends in between,
  there is no arrived event at all.
* A teleport can start and end in the same step. It then never appears in
  ``getTeleportingIDList()``, so only start events are counted.
* Teleporting vehicles are not in ``getIDList()``.
* Vehicles still driving at the end have ``arrival="-1"``, and some also have
  ``vaporized="end"``. That is not a removal.
* A trip scheduled at or before the last time has a tripinfo row, even if it was never
  inserted. Trips scheduled later have none.
* Tripinfo and log times are one step earlier than the TraCI time after the step.
  All times here use the TraCI time after the step. The arrived event of a vehicle
  removed while teleporting can therefore be two steps after its tripinfo time.
* Teleport reasons are written to ``--error-log`` (even with ``--no-warnings``),
  not to ``--message-log``.

Contradictory evidence is never resolved in the vehicle's favour: such a trip is
UNRESOLVED, ``check()`` names it and ``require_integrity()`` raises (stop rule S2).

No SUMO import is needed.
"""

import json
import math
import re
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from core.demand_manifest import BACKGROUND, CONTROLLED, DemandManifest, TripRecord
from core.provenance import run_artifact_paths

DEFAULT_HORIZON = 4000.0
TELEPORT_PENALTY_S = 300.0  # TS2: added per teleport start.
STALL_SPEED = 0.1
SEVERE_WINDOW_S = 120.0
SEVERE_DISCHARGE_FRACTION = 0.20
SEVERE_MIN_UNFINISHED = 50
_TIME_TOLERANCE = 1e-6


class LedgerIntegrityError(RuntimeError):
    """The accounting of a run cannot be trusted (stop rule S2). Never recoverable."""

    def __init__(self, problems: Sequence[str]):
        self.problems = [str(p) for p in problems]
        super().__init__("Ledger problems: {}".format("; ".join(self.problems)))

    def __reduce__(self):
        return type(self), (self.problems,)


class Outcome(str, Enum):
    ARRIVED_CLEAN = "ARRIVED_CLEAN"
    ARRIVED_AFTER_TELEPORT = "ARRIVED_AFTER_TELEPORT"
    TELEPORTED_PAST_DESTINATION = "TELEPORTED_PAST_DESTINATION"
    ARRIVED_WRONG_EDGE = "ARRIVED_WRONG_EDGE"
    REMOVED_OTHER = "REMOVED_OTHER"
    UNFINISHED = "UNFINISHED"
    NOT_INSERTED = "NOT_INSERTED"
    NOT_ROUTED = "NOT_ROUTED"
    UNRESOLVED = "UNRESOLVED"


class Lifecycle(str, Enum):
    """Where a vehicle is right now. Incident history is kept separately."""
    SCHEDULED = "SCHEDULED"
    ON_ROAD = "ON_ROAD"
    TELEPORTING = "TELEPORTING"
    LEFT_NETWORK = "LEFT_NETWORK"


class JournalEvent(NamedTuple):
    sequence: int
    time: float
    kind: str
    vehicle_id: str
    data: Mapping[str, Any]


class RawEventJournal:
    """Append-only event list."""

    def __init__(self):
        self._events: List[JournalEvent] = []

    def append(self, time: float, kind: str, vehicle_id: str, **data) -> JournalEvent:
        event = JournalEvent(len(self._events), float(time), str(kind), str(vehicle_id), data)
        self._events.append(event)
        return event

    def __len__(self):
        return len(self._events)

    def __iter__(self):
        return iter(tuple(self._events))

    def of_kind(self, kind: str) -> Tuple[JournalEvent, ...]:
        return tuple(e for e in self._events if e.kind == kind)

    def for_vehicle(self, vehicle_id: str) -> Tuple[JournalEvent, ...]:
        return tuple(e for e in self._events if e.vehicle_id == str(vehicle_id))

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            for event in self._events:
                handle.write(json.dumps(dict(event._asdict(), data=dict(event.data)), sort_keys=True) + "\n")


# --------------------------------------------------------------------------
# SUMO outputs
# --------------------------------------------------------------------------
def sumo_output_args(run_dir) -> List[str]:
    """Command-line options that reconciliation needs.

    Pass them on the command line, not in the .sumocfg: fast mode removes the
    config's ``<output>`` section, while command-line options survive.
    """
    paths = run_artifact_paths(run_dir)
    return [
        "--tripinfo-output", paths["tripinfo"],
        "--tripinfo-output.write-unfinished", "true",
        "--tripinfo-output.write-undeparted", "true",
        "--message-log", paths["message_log"],
        "--error-log", paths["error_log"],
    ]


@dataclass(frozen=True)
class TripinfoRow:
    """One tripinfo entry, with times as written by SUMO."""
    vehicle_id: str
    depart: float
    depart_delay: float
    arrival: float
    arrival_edge: str
    time_loss: float
    waiting_time: float
    vaporized: str

    @property
    def departed(self) -> bool:
        return self.depart >= 0

    @property
    def left_network(self) -> bool:
        return self.arrival >= 0

    @property
    def removed_by_teleport(self) -> bool:
        return self.left_network and self.vaporized == "teleport"


def parse_tripinfo(path) -> Dict[str, TripinfoRow]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(
            "{} is not complete XML; call traci.close() before reconciling ({})".format(path, exc)) from exc
    rows: Dict[str, TripinfoRow] = {}
    for node in root.iter("tripinfo"):
        vehicle_id = node.get("id")
        if vehicle_id in rows:
            raise ValueError("Duplicate tripinfo for vehicle {!r}".format(vehicle_id))
        lane = node.get("arrivalLane") or ""
        rows[vehicle_id] = TripinfoRow(
            vehicle_id=vehicle_id,
            depart=float(node.get("depart", -1)),
            depart_delay=float(node.get("departDelay", 0)),
            arrival=float(node.get("arrival", -1)),
            arrival_edge=lane.rsplit("_", 1)[0],
            time_loss=float(node.get("timeLoss", 0)),
            waiting_time=float(node.get("waitingTime", 0)),
            vaporized=node.get("vaporized") or "",
        )
    return rows


class TeleportLogEntry(NamedTuple):
    vehicle_id: str
    reason: str
    time: Optional[float]  # As written by SUMO: one step before the TraCI time.


_TELEPORT_START = re.compile(r"Teleporting vehicle '([^']*)'(.*)")
_TELEPORT_PAST_END = re.compile(r"Vehicle '([^']*)' teleports beyond arrival edge")
_LOG_TIME = re.compile(r"time=(\d+(?:\.\d+)?)")
_WAIT_REASON = re.compile(r"waited too long[^(]*\(([^)]*)\)")


def _teleport_reason(detail: str) -> str:
    text = detail.lower()
    match = _WAIT_REASON.search(text)
    if match:
        inner = match.group(1).strip()
        for needle, reason in (("wrong lane", "wrong_lane"), ("yield", "yield"), ("jam", "jam")):
            if needle in inner:
                return reason
        return inner.replace(" ", "_")  # Keep reasons such as "blocked" visible.
    if "collision" in text or " with vehicle '" in text:
        return "collision"
    if "beyond end of lane" in text:
        return "beyond_lane_end"
    return "other"


def parse_teleport_log(path) -> Tuple[List[TeleportLogEntry], Set[str]]:
    """Return teleport starts and the vehicles that teleported past their last edge."""
    starts, past_end = [], set()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = _TELEPORT_START.search(line)
            if match:
                when = _LOG_TIME.search(match.group(2))
                starts.append(TeleportLogEntry(
                    match.group(1), _teleport_reason(match.group(2)),
                    float(when.group(1)) if when else None))
                continue
            match = _TELEPORT_PAST_END.search(line)
            if match:
                past_end.add(match.group(1))
    return starts, past_end


# --------------------------------------------------------------------------
# Ledger
# --------------------------------------------------------------------------
class VehicleObservation(NamedTuple):
    """State of one vehicle after a step. Unknown values are None."""
    edge: Optional[str] = None
    speed: Optional[float] = None
    accumulated_waiting: Optional[float] = None


@dataclass
class TripState:
    trip: TripRecord
    lifecycle: Lifecycle = Lifecycle.SCHEDULED
    first_observed: Optional[float] = None
    departed_at: Optional[float] = None
    # Time of the arrived event, whatever its cause. It can be one step late for
    # vaporized="teleport"; use TripLedger.exit_time() for when the vehicle really left.
    left_at: Optional[float] = None
    teleport_starts: List[float] = field(default_factory=list)
    teleport_ends: List[float] = field(default_factory=list)
    teleport_reasons: List[str] = field(default_factory=list)
    teleport_log_times: List[float] = field(default_factory=list)  # On the TraCI clock.
    last_edge: Optional[str] = None
    installed_route: Optional[Tuple[str, ...]] = None
    max_accumulated_waiting: float = 0.0
    stalled_seconds: float = 0.0
    present_at_end: bool = False  # Either of the two below.
    alive_at_end: bool = False
    teleporting_at_end: bool = False
    past_end_logged: bool = False
    observed_teleporting: bool = False
    tripinfo: Optional[TripinfoRow] = None
    clock_conflict: Optional[str] = None

    @property
    def teleport_count(self) -> int:
        """Teleport starts, for TS2 and incident statistics."""
        return max(len(self.teleport_starts), len(self.teleport_reasons))

    @property
    def has_teleport_evidence(self) -> bool:
        """Any sign of a teleport, whichever source reported it."""
        return bool(
            self.teleport_starts or self.teleport_ends or self.teleport_reasons or self.observed_teleporting
            or self.past_end_logged or (self.tripinfo is not None and self.tripinfo.vaporized == "teleport"))

    @property
    def orphan_teleport(self) -> bool:
        """An end, or a vehicle seen teleporting, that no start in TraCI or in SUMO's log explains."""
        return len(self.teleport_ends) > self.teleport_count or (
            self.observed_teleporting and self.teleport_count == 0)


class TripCost(NamedTuple):
    primary: float  # Option A: only a clean arrival earns its actual time.
    ts1: float      # Teleport-assisted arrivals at their actual time.
    ts2: float      # As TS1, plus 300 s per teleport start, capped at H.


class TripLedger:
    """Event journal plus reconciled outcomes for one simulation run.

    ``trips`` is a ``DemandManifest`` or any iterable of ``TripRecord``. Vehicles
    that are not listed are journaled and reported in ``unknown_vehicle_ids``.
    """

    def __init__(self, trips, horizon: float = DEFAULT_HORIZON, step_length: float = 1.0):
        if horizon <= 0 or step_length <= 0:
            raise ValueError("horizon and step_length must be positive")
        self.manifest = trips if isinstance(trips, DemandManifest) else DemandManifest(tuple(trips))
        self.horizon = float(horizon)
        self.step_length = float(step_length)
        self.journal = RawEventJournal()
        self.trips: Dict[str, TripState] = {t.vehicle_id: TripState(t) for t in self.manifest.trips}
        self.unknown_vehicle_ids: Set[str] = set()
        self.anomalies: List[str] = []
        self.finalized_at: Optional[float] = None
        self.reconciled = False
        self._last_time: Optional[float] = None
        self._has_tripinfo = False
        # Released later first, so trips can be popped as they become due.
        self._not_released = [t for t in reversed(self.manifest.trips) if t.routed]
        self._waiting_insertion: Set[str] = set()
        self._stalls_by_destination: List[Tuple[float, Dict[str, float]]] = []

    @classmethod
    def from_vehicles(cls, vehicles: Mapping[str, Any], **kwargs) -> "TripLedger":
        """Ledger for controlled vehicles only, when no manifest is available.

        Call it before the simulation, while ``start_time`` is still the
        scheduled release. The origin is unknown and left empty.
        """
        return cls([TripRecord(str(vid), CONTROLLED, "", v.destination, v.start_time)
                    for vid, v in vehicles.items()], **kwargs)

    # -- recording ----------------------------------------------------------
    def _state(self, vehicle_id: str) -> Optional[TripState]:
        state = self.trips.get(vehicle_id)
        if state is None:
            self.unknown_vehicle_ids.add(vehicle_id)
        return state

    def record_step(
        self,
        time: float,
        departed: Iterable[str] = (),
        arrived: Iterable[str] = (),
        teleport_started: Iterable[str] = (),
        teleport_ended: Iterable[str] = (),
        teleporting: Iterable[str] = (),
        observations: Optional[Mapping[str, VehicleObservation]] = None,
    ) -> None:
        """Record one step. ``time`` is ``simulation.getTime()`` after the step.

        The lists may overlap; the result does not depend on their order.
        """
        if self.finalized_at is not None:
            raise RuntimeError("The ledger is already finalized")
        time = float(time)
        if self._last_time is not None and time <= self._last_time:
            raise ValueError("Step times must increase: {} after {}".format(time, self._last_time))
        self._last_time = time
        departed, arrived = sorted(set(departed)), sorted(set(arrived))
        started, ended = sorted(set(teleport_started)), sorted(set(teleport_ended))
        teleporting = set(teleporting)

        for vehicle_id in departed:
            self.journal.append(time, "departed", vehicle_id)
            state = self._state(vehicle_id)
            if state is None:
                continue
            if state.departed_at is not None:
                self.anomalies.append("{}: departed twice".format(vehicle_id))
                continue
            state.departed_at = time
            state.lifecycle = Lifecycle.ON_ROAD
            self._waiting_insertion.discard(vehicle_id)

        for vehicle_id in started:
            self.journal.append(time, "teleport_start", vehicle_id)
            state = self._state(vehicle_id)
            if state is None:
                continue
            if state.lifecycle is Lifecycle.TELEPORTING and vehicle_id not in ended:
                self.anomalies.append("{}: teleport start while teleporting at {}".format(vehicle_id, time))
                continue
            state.teleport_starts.append(time)
            state.lifecycle = Lifecycle.TELEPORTING

        for vehicle_id in ended:
            self.journal.append(time, "teleport_end", vehicle_id)
            state = self._state(vehicle_id)
            if state is None:
                continue
            state.teleport_ends.append(time)
            state.lifecycle = Lifecycle.ON_ROAD

        for vehicle_id in sorted(teleporting):
            state = self._state(vehicle_id)
            if state is None:
                continue
            if not state.teleport_starts:
                self.anomalies.append("{}: teleporting without a start event at {}".format(vehicle_id, time))
            state.observed_teleporting = True
            state.lifecycle = Lifecycle.TELEPORTING

        for vehicle_id in arrived:
            self.journal.append(time, "arrived", vehicle_id)
            state = self._state(vehicle_id)
            if state is None:
                continue
            if state.left_at is not None:
                self.anomalies.append("{}: arrived twice".format(vehicle_id))
                continue
            state.left_at = time
            state.lifecycle = Lifecycle.LEFT_NETWORK
            self._waiting_insertion.discard(vehicle_id)

        self._observe(time, observations or {})

    def _observe(self, time: float, observations: Mapping[str, VehicleObservation]) -> None:
        stalled: Dict[str, float] = {}
        for vehicle_id, observation in observations.items():
            state = self._state(vehicle_id)
            if state is None or state.left_at is not None:
                continue
            if state.first_observed is None:
                # Seeing a vehicle is not a departure; those come from their own list.
                state.first_observed = time
                self.journal.append(time, "first_observed", vehicle_id, edge=observation.edge)
            if observation.edge and not observation.edge.startswith(":"):
                state.last_edge = observation.edge
            if observation.accumulated_waiting is not None:
                state.max_accumulated_waiting = max(
                    state.max_accumulated_waiting, float(observation.accumulated_waiting))
            if observation.speed is not None and observation.speed < STALL_SPEED:
                stalled[vehicle_id] = self.step_length

        while self._not_released and self._not_released[-1].scheduled_depart < time:
            vehicle_id = self._not_released.pop().vehicle_id
            state = self.trips[vehicle_id]
            if state.departed_at is None and state.left_at is None:
                self._waiting_insertion.add(vehicle_id)
        for vehicle_id in self._waiting_insertion:
            waited = time - self.trips[vehicle_id].trip.scheduled_depart
            stalled[vehicle_id] = min(self.step_length, waited)
        for vehicle_id, state in self.trips.items():
            if state.lifecycle is Lifecycle.TELEPORTING:
                stalled[vehicle_id] = self.step_length

        by_destination: Dict[str, float] = defaultdict(float)
        for vehicle_id, seconds in stalled.items():
            state = self.trips[vehicle_id]
            state.stalled_seconds += seconds
            if state.trip.vehicle_class == CONTROLLED:
                by_destination[state.trip.destination_edge] += seconds
        if by_destination:
            self._stalls_by_destination.append((time, dict(by_destination)))

    def record_route(self, time: float, vehicle_id: str, installed: Sequence[str],
                     requested: Optional[Sequence[str]] = None) -> None:
        """Record the route SUMO holds after a routing command."""
        installed = tuple(installed)
        self.journal.append(time, "route_installed", vehicle_id, installed=list(installed),
                            requested=None if requested is None else list(requested))
        state = self._state(vehicle_id)
        if state is not None:
            state.installed_route = installed

    def record_route_failure(self, time: float, vehicle_id: str, requested: Sequence[str], error: str) -> None:
        self.journal.append(time, "route_failed", vehicle_id, requested=list(requested), error=str(error))
        self._state(vehicle_id)

    def finalize_horizon(self, time: float, alive: Iterable[str] = (), teleporting: Iterable[str] = ()) -> None:
        """Sweep every trip once at the end of the run, independent of past events.

        ``alive`` is ``getIDList()``. ``teleporting`` is needed separately because
        that list leaves teleporting vehicles out.
        """
        if self.finalized_at is not None:
            raise RuntimeError("The ledger is already finalized")
        time = float(time)
        if time > self.horizon:
            self.anomalies.append("Run ended at {} after the horizon {}".format(time, self.horizon))
        for label, ids in (("alive_at_end", alive), ("teleporting_at_end", teleporting)):
            for vehicle_id in sorted(set(ids)):
                self.journal.append(time, label, vehicle_id)
                state = self._state(vehicle_id)
                if state is not None:
                    state.present_at_end = True
                    setattr(state, label, True)
                    if state.departed_at is None:
                        self.anomalies.append("{}: in the network without a departure".format(vehicle_id))
        self.finalized_at = time

    # -- reconciliation -----------------------------------------------------
    def reconcile(self, tripinfo_path=None, log_paths: Iterable[Any] = ()) -> None:
        """Attach tripinfo and teleport reasons. Call once, after ``traci.close()``."""
        if self.reconciled:
            raise RuntimeError("The ledger is already reconciled")
        # Parse everything first so that a bad file leaves the ledger unchanged.
        rows = {} if tripinfo_path is None else parse_tripinfo(tripinfo_path)
        logs = [parse_teleport_log(path) for path in log_paths]

        for vehicle_id, row in rows.items():
            state = self._state(vehicle_id)
            if state is None:
                continue
            state.tripinfo = row
            if row.left_network and state.left_at is not None:
                removal_time = row.arrival + self.step_length
                expected = [removal_time]
                if row.removed_by_teleport and self._teleport_active_at(state, removal_time):
                    # SUMO reports a vehicle that was already teleporting one step late.
                    expected.append(removal_time + self.step_length)
                if all(abs(time - state.left_at) > _TIME_TOLERANCE for time in expected):
                    state.clock_conflict = "{}: arrival event at {} but tripinfo says {}".format(
                        vehicle_id, state.left_at, row.arrival)
                    self.anomalies.append(state.clock_conflict)
        seen: Set[TeleportLogEntry] = set()  # The same line may be in several logs.
        for starts, past_end in logs:
            for entry in starts:
                if entry in seen:
                    continue
                seen.add(entry)
                state = self._state(entry.vehicle_id)
                if state is not None:
                    state.teleport_reasons.append(entry.reason)
                    if entry.time is not None:
                        state.teleport_log_times.append(entry.time + self.step_length)
            for vehicle_id in past_end:
                state = self._state(vehicle_id)
                if state is not None:
                    state.past_end_logged = True
        if logs:
            for vehicle_id, state in self.trips.items():
                if len(state.teleport_starts) != len(state.teleport_reasons):
                    self.anomalies.append("{}: {} teleport starts from TraCI, {} in the log".format(
                        vehicle_id, len(state.teleport_starts), len(state.teleport_reasons)))
        self._has_tripinfo = tripinfo_path is not None
        self.reconciled = True

    # -- outcomes -----------------------------------------------------------
    @staticmethod
    def _teleport_active_at(state: TripState, time: float) -> bool:
        """A teleport that TraCI reported had started by ``time`` and not ended. Log times do not count."""
        starts = sum(1 for t in state.teleport_starts if t <= time + _TIME_TOLERANCE)
        ends = sum(1 for t in state.teleport_ends if t <= time + _TIME_TOLERANCE)
        return starts > ends

    def _removed_in_last_step(self, state: TripState, exit_time: float) -> bool:
        """Removed while teleporting in the last step, so its arrived event never came."""
        return (state.teleporting_at_end and not state.alive_at_end and state.left_at is None
                and state.tripinfo is not None and state.tripinfo.removed_by_teleport
                and self.finalized_at is not None and abs(exit_time - self.finalized_at) <= _TIME_TOLERANCE
                and self._teleport_active_at(state, exit_time))

    def first_teleport_time(self, vehicle_id: str) -> Optional[float]:
        """Earliest time with evidence of a teleport. From then on a trip cannot be clean."""
        state = self.trips[vehicle_id]
        times = [*state.teleport_starts, *state.teleport_ends, *state.teleport_log_times]
        if times:
            return min(times)
        return self.exit_time(vehicle_id) if state.has_teleport_evidence else None

    def exit_time(self, vehicle_id: str) -> Optional[float]:
        """When the vehicle left the network, on the TraCI after-step clock."""
        state = self.trips[vehicle_id]
        if state.tripinfo is not None and state.tripinfo.removed_by_teleport:
            # The arrived event may be one step late, so left_at is not the removal step.
            return state.tripinfo.arrival + self.step_length
        if state.left_at is not None:
            return state.left_at
        if state.tripinfo is not None and state.tripinfo.left_network:
            return state.tripinfo.arrival + self.step_length
        return None

    def _due_after_the_end(self, state: TripState) -> bool:
        """Scheduled after a run that lasted until H: the only trips without a tripinfo row."""
        return (self.finalized_at is not None and self.finalized_at >= self.horizon - _TIME_TOLERANCE
                and state.trip.scheduled_depart > self.finalized_at)

    def missing_tripinfo(self, vehicle_id: str) -> bool:
        """A routed trip that SUMO must have reported on, but did not."""
        state = self.trips[vehicle_id]
        if not self._has_tripinfo or not state.trip.routed or state.tripinfo is not None:
            return False
        seen = (state.departed_at is not None or state.first_observed is not None or state.left_at is not None
                or state.present_at_end or state.has_teleport_evidence)
        return seen or not self._due_after_the_end(state)

    def outcome(self, vehicle_id: str) -> Outcome:
        """Current outcome. Arrivals stay UNRESOLVED until tripinfo confirms them."""
        state = self.trips[vehicle_id]
        row = state.tripinfo
        if not state.trip.routed:
            return Outcome.NOT_ROUTED
        if state.orphan_teleport or state.clock_conflict or self.missing_tripinfo(vehicle_id):
            return Outcome.UNRESOLVED
        exit_time = self.exit_time(vehicle_id)
        if exit_time is not None and exit_time > self.horizon + _TIME_TOLERANCE:
            return Outcome.UNFINISHED
        if state.present_at_end:
            # Tripinfo must agree that the vehicle was still there, with one exact exception.
            if exit_time is None:
                return Outcome.UNFINISHED
            return (Outcome.TELEPORTED_PAST_DESTINATION if self._removed_in_last_step(state, exit_time)
                    else Outcome.UNRESOLVED)
        if exit_time is None:
            departed = (state.departed_at is not None or state.first_observed is not None
                        or (row is not None and row.departed))
            if not departed:
                ended = self.finalized_at is not None or self._has_tripinfo
                return Outcome.NOT_INSERTED if ended else Outcome.UNRESOLVED
            # Departed and never seen leaving: tripinfo must show it still driving.
            return Outcome.UNFINISHED if row is not None and row.departed else Outcome.UNRESOLVED
        if row is None or not row.left_network:
            return Outcome.UNRESOLVED
        if row.vaporized == "teleport":
            return Outcome.TELEPORTED_PAST_DESTINATION
        if row.vaporized:
            return Outcome.REMOVED_OTHER
        if state.left_at is None:
            return Outcome.UNRESOLVED  # Tripinfo reports an arrival that TraCI never did.
        if row.arrival_edge != state.trip.destination_edge:
            return Outcome.ARRIVED_WRONG_EDGE
        return Outcome.ARRIVED_AFTER_TELEPORT if state.has_teleport_evidence else Outcome.ARRIVED_CLEAN

    def cost(self, vehicle_id: str) -> TripCost:
        """Seconds from scheduled release to arrival, capped at H.

        Primary (Option A): only ARRIVED_CLEAN counts its actual time. TS1 and TS2
        also accept the two teleport-assisted outcomes. A vehicle removed by
        ``--time-to-teleport.remove`` is reported as ``vaporized="teleport"`` too,
        but has no start event and never passed its last edge, so it stays at H.
        """
        state = self.trips[vehicle_id]
        release = state.trip.scheduled_depart
        cap = max(self.horizon - release, 0.0)
        outcome = self.outcome(vehicle_id)
        exit_time = self.exit_time(vehicle_id)
        if outcome is Outcome.ARRIVED_CLEAN:
            actual = exit_time - release
            return TripCost(actual, actual, actual)
        assisted = outcome is Outcome.ARRIVED_AFTER_TELEPORT or (
            outcome is Outcome.TELEPORTED_PAST_DESTINATION
            and (bool(state.teleport_starts) or state.past_end_logged))
        if not assisted:
            return TripCost(cap, cap, cap)
        penalized = min(exit_time + TELEPORT_PENALTY_S * state.teleport_count, self.horizon)
        return TripCost(cap, exit_time - release, penalized - release)

    # -- congestion ---------------------------------------------------------
    def _discharge_times(self, destination: str) -> List[float]:
        """Controlled arrivals at a destination, without teleport removals.

        A removal that SUMO reports late is not at a teleport start, so only tripinfo
        shows it. Before ``reconcile()`` such a removal is still counted.
        """
        return sorted(
            s.left_at for s in self.trips.values()
            if s.trip.vehicle_class == CONTROLLED and s.trip.destination_edge == destination
            and s.left_at is not None and s.left_at not in s.teleport_starts
            and not (s.tripinfo is not None and s.tripinfo.removed_by_teleport))

    def peak_discharge(self, destination: str, window: float = 300.0) -> float:
        """Highest discharge in vehicles per second over any window of this length."""
        times = self._discharge_times(destination)
        best = max((bisect_right(times, t) - bisect_right(times, t - window) for t in times), default=0)
        return best / float(window)

    def severe_congestion_seconds(self, reference_capacity: Mapping[str, float]) -> float:
        """Stalled controlled vehicle-seconds while a destination is nearly blocked.

        A step counts when the last 120 s discharged less than 20% of the reference
        capacity (vehicles per second) and at least 50 released vehicles for that
        destination are unfinished. The first 120 s have no full window.
        """
        total = 0.0
        for destination in {s.trip.destination_edge for s in self.trips.values()
                            if s.trip.vehicle_class == CONTROLLED}:
            states = [s for s in self.trips.values() if s.trip.vehicle_class == CONTROLLED
                      and s.trip.destination_edge == destination and s.trip.routed]
            series = [(t, values[destination]) for t, values in self._stalls_by_destination
                      if destination in values]
            if not series:
                continue
            if destination not in reference_capacity:
                raise KeyError("No reference capacity for destination {!r}".format(destination))
            threshold = SEVERE_DISCHARGE_FRACTION * reference_capacity[destination] * SEVERE_WINDOW_S
            releases = sorted(s.trip.scheduled_depart for s in states)
            # exit_time() rather than left_at, which is late or missing for some teleport removals.
            exit_times = (self.exit_time(s.trip.vehicle_id) for s in states)
            exits = sorted(t for t in exit_times if t is not None)
            discharge = self._discharge_times(destination)
            for time, seconds in series:
                # arrival + step_length is inexact for fractional steps (120.4 + 0.2 > 120.6).
                recent = (bisect_right(discharge, time + _TIME_TOLERANCE)
                          - bisect_right(discharge, time - SEVERE_WINDOW_S + _TIME_TOLERANCE))
                unfinished = (bisect_left(releases, time - _TIME_TOLERANCE)
                              - bisect_right(exits, time + _TIME_TOLERANCE))
                if time >= SEVERE_WINDOW_S - _TIME_TOLERANCE and recent < threshold and unfinished >= SEVERE_MIN_UNFINISHED:
                    total += seconds
        return total

    # -- reporting ----------------------------------------------------------
    def check(self) -> List[str]:
        """Problems that forbid using this run (stop rule S2). Empty means usable."""
        problems = []
        if self.finalized_at is None:
            problems.append("finalize_horizon() was not called")
        if not self._has_tripinfo:
            problems.append("tripinfo was not reconciled")
        for label, ids in (
                ("trips with a teleport end or teleporting state but no start",
                 [v for v, s in self.trips.items() if s.orphan_teleport]),
                ("trips whose TraCI and tripinfo arrival times differ",
                 [v for v, s in self.trips.items() if s.clock_conflict]),
                ("routed trips without a tripinfo record",
                 [v for v in self.trips if self.missing_tripinfo(v)])):
            if ids:
                problems.append("{} {}, e.g. {}".format(len(ids), label, sorted(ids)[:5]))
        unresolved = [v for v in self.trips if self.outcome(v) is Outcome.UNRESOLVED]
        if unresolved:
            problems.append("{} unresolved trips, e.g. {}".format(len(unresolved), sorted(unresolved)[:5]))
        if self.unknown_vehicle_ids:
            problems.append("{} vehicles are not in the manifest, e.g. {}".format(
                len(self.unknown_vehicle_ids), sorted(self.unknown_vehicle_ids)[:5]))
        return problems

    def require_integrity(self) -> None:
        """Raise ``LedgerIntegrityError`` if ``check()`` finds anything."""
        problems = self.check()
        if problems:
            raise LedgerIntegrityError(problems)

    def endpoints(self) -> Dict[str, Any]:
        """Costs and guardrails, named as in ``tools.stats_protocol.GUARDRAIL_MARGINS``.

        The only place that defines them. A verified arrival reached its destination
        edge, with or without a teleport. A vehicle that was removed, or teleported past
        its destination, did not, so it counts as unfinished.
        """
        full = self.summary()
        controlled, background = full[CONTROLLED], full[BACKGROUND]
        trips, outcomes = max(controlled["trips"], 1), controlled["outcomes"]
        clean = outcomes[Outcome.ARRIVED_CLEAN.value]
        verified = clean + outcomes[Outcome.ARRIVED_AFTER_TELEPORT.value]
        return {
            "mean_cost": controlled["mean_cost"], "p50_cost": controlled["p50_cost"],
            "mean_cost_ts1": controlled["mean_cost_ts1"], "mean_cost_ts2": controlled["mean_cost_ts2"],
            "p90": controlled["p90_cost"], "stalled_veh_s": controlled["stalled_vehicle_seconds"],
            "teleports": controlled["teleport_starts"],
            "bg_delay": full["background_delay"]["mean_delay"],  # tripinfo.timeLoss
            "bg_mean_cost": background["mean_cost"],
            "clean_arrivals": clean / trips, "verified_arrivals": verified / trips,
            "unfinished": 1.0 - verified / trips,
            "problems": full["problems"],
        }

    def _class_summary(self, vehicle_class: str) -> Dict[str, Any]:
        ids = [v for v, s in self.trips.items() if s.trip.vehicle_class == vehicle_class]
        outcomes = Counter(self.outcome(v).value for v in ids)
        costs = [self.cost(v) for v in ids]
        reasons = Counter(r for v in ids for r in self.trips[v].teleport_reasons)
        primary = [c.primary for c in costs]
        return {
            "trips": len(ids),
            "outcomes": {o.value: outcomes.get(o.value, 0) for o in Outcome},
            "mean_cost": _mean(primary),
            "mean_cost_ts1": _mean([c.ts1 for c in costs]),
            "mean_cost_ts2": _mean([c.ts2 for c in costs]),
            "p50_cost": _percentile(primary, 50),
            "p90_cost": _percentile(primary, 90),
            "stalled_vehicle_seconds": sum(self.trips[v].stalled_seconds for v in ids),
            "teleport_starts": sum(self.trips[v].teleport_count for v in ids),
            "teleport_reasons": dict(sorted(reasons.items())),
        }

    def background_delay(self) -> Dict[str, Any]:
        """Mean delay of inserted background trips, counted once per vehicle.

        With tripinfo this is ``timeLoss``, plus the insertion delay as a separate
        field. Without it, the largest accumulated waiting time seen per vehicle is
        used; SUMO forgets waiting older than ``--waiting-time-memory`` (100 s by
        default), so that fallback is a lower bound on long stops.
        """
        states = [s for s in self.trips.values() if s.trip.vehicle_class == BACKGROUND and s.trip.routed]
        if self._has_tripinfo:
            rows = [s.tripinfo for s in states if s.tripinfo is not None and s.tripinfo.departed]
            return {"source": "tripinfo.timeLoss", "vehicles": len(rows),
                    "mean_delay": _mean([r.time_loss for r in rows]),
                    "mean_insertion_delay": _mean([r.depart_delay for r in rows])}
        seen = [s for s in states if s.departed_at is not None or s.first_observed is not None]
        return {"source": "max_accumulated_waiting", "vehicles": len(seen),
                "mean_delay": _mean([s.max_accumulated_waiting for s in seen]),
                "mean_insertion_delay": None}

    def summary(self, reference_capacity: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
        """All metrics. Severe congestion is None unless capacities are given."""
        return {
            "manifest_sha256": self.manifest.manifest_hash(),
            "horizon": self.horizon,
            "teleport_policy": "cap",
            "problems": self.check(),
            "anomalies": list(self.anomalies),
            CONTROLLED: self._class_summary(CONTROLLED),
            BACKGROUND: self._class_summary(BACKGROUND),
            "background_delay": self.background_delay(),
            "severe_congestion_vehicle_seconds": (
                None if reference_capacity is None else self.severe_congestion_seconds(reference_capacity)),
        }

    def rows(self) -> List[Dict[str, Any]]:
        """One record per trip, for CSV or JSON output."""
        result = []
        for vehicle_id, state in self.trips.items():
            cost = self.cost(vehicle_id)
            result.append({
                "vehicle_id": vehicle_id,
                "vehicle_class": state.trip.vehicle_class,
                "stratum": state.trip.stratum,
                "origin_edge": state.trip.origin_edge,
                "destination_edge": state.trip.destination_edge,
                "scheduled_depart": state.trip.scheduled_depart,
                "departed_at": state.departed_at,
                "exit_time": self.exit_time(vehicle_id),
                "outcome": self.outcome(vehicle_id).value,
                "cost": cost.primary, "cost_ts1": cost.ts1, "cost_ts2": cost.ts2,
                "teleport_starts": state.teleport_count,
                "teleport_reasons": list(state.teleport_reasons),
                "stalled_seconds": state.stalled_seconds,
                "last_edge": state.last_edge,
                "arrival_edge": state.tripinfo.arrival_edge if state.tripinfo else None,
            })
        return result

    def save(self, path, reference_capacity: Optional[Mapping[str, float]] = None) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"summary": self.summary(reference_capacity), "trips": self.rows()}, handle, indent=1)


def _mean(values: Sequence[float]) -> Optional[float]:
    return math.fsum(values) / len(values) if values else None


def _percentile(values: Sequence[float], percent: float) -> Optional[float]:
    """Linear interpolation, the same as numpy's default."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100.0
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
