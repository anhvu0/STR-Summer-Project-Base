"""Queue externality of controlled vehicles (Part B Plan v3, stage S2b). Measurement only.

Nothing here is a reward. Gate G1-0 (``tools/part_b_replay.py``) first has to show that
the charge below predicts the delay that a vehicle really causes.

Receiver   a physical lane that vehicles enter from another edge.
Server     a receiver with the approach edges that can enter it at the same time. Two
           approaches belong together if some signal phase gives both green, or if one of
           them has no signal, also through a third one (connected components). Two
           feeders with separate phases are therefore two servers of one receiver.
Held       a vehicle is held from its entry onto the approach edge + 1.2 x the free-flow
           time + 2 s until it enters the receiver.
Charge     vehicle i enters r at d. For every second u from d on, omega(u) = 1 if the
           longest-held other vehicle at that server is controlled and r is not full. The
           charge ends for good in the first second in which nobody else is held there.

               E_ir(t) = sum of omega(u) over d <= u < min(t, F_i, H)

           F_i is the first teleport or failure of i. An arrival does not end the charge.
Booking    r counts only if i could have avoided it: a decision before d offered a route
           that cannot use r, and the route held from then on could. The last such decision
           pays. E_i(t) is the largest E_ir(t) over the avoidable receivers.

An edge sequence does not identify a lane: where an edge has several lanes, a movement can
use several receivers. Routes are therefore compared by their *feasible receiver sets*.

``ExternalityLog`` is fed once per second and never looks ahead, so E_i(t) depends only on
what happened before t. ``TraciObserver`` feeds it from a simulation and only reads. This
module does not import TraCI.
"""

import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import (
    Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple,
)

from core.candidate_metrics import JAM_SPACING_M
from core.live_eta import LaneNetwork

HELD_FREE_FLOW_FACTOR = 1.2
HELD_EXTRA_S = 2.0
FULL_STORAGE_SHARE = 0.9
HALTING_SPEED = 0.1

ACCEPTED = "accepted"  # SUMO installed a new route.
RETAINED = "retained"  # The vehicle kept its route, by choice or by a rule of the executor.
REJECTED = "rejected"  # A new route was requested but SUMO did not install it.


def _lane_index(lane: str) -> int:
    return int(lane.rpartition("_")[2])


def edge_of_lane(lane: str) -> str:
    return lane.rpartition("_")[0]


# --------------------------------------------------------------------------
# Topology
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Server:
    server_id: str  # "<receiver>#<number>"
    receiver: str
    approaches: Tuple[str, ...]  # Edges.
    signalized: bool


class ReceiverTopology:
    """Receivers, servers and feasible receiver sets of a net read ``withPrograms=True``."""

    def __init__(self, net=None, network: Optional[LaneNetwork] = None):
        self.network = network or LaneNetwork(net=net)
        feeders: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
        self._receivers: Dict[Tuple[str, str], FrozenSet[str]] = {}
        self._from_lane: Dict[Tuple[str, str], Tuple[str, ...]] = {}
        for (source, target), links in self.network._links.items():
            if any(link.to_lane is None for link in links):
                raise ValueError("Receiving lanes are unknown: build the topology from a net")
            self._receivers[(source, target)] = frozenset(link.to_lane for link in links)
            for link in links:
                feeders[link.to_lane][source].append(link)
                key = link.lane, target
                self._from_lane[key] = tuple(sorted({*self._from_lane.get(key, ()), link.to_lane}, key=_lane_index))
        self.feeders: Dict[str, Tuple[str, ...]] = {r: tuple(sorted(by)) for r, by in sorted(feeders.items())}
        self.servers: Dict[str, Server] = {}
        self._server_of: Dict[Tuple[str, str], Server] = {}
        for receiver, by_approach in sorted(feeders.items()):
            for number, approaches in enumerate(self._components(by_approach)):
                server = Server("{}#{}".format(receiver, number), receiver, approaches, any(
                    link.tls_id for approach in approaches for link in by_approach[approach]))
                self.servers[server.server_id] = server
                self._server_of.update({(receiver, approach): server for approach in approaches})

    def _green_phases(self, links) -> Optional[Set[Tuple[str, int]]]:
        """Phases in which any of these links may be used. None: always."""
        phases = set()
        for link in links:
            if not link.tls_id:
                return None
            if link.tls_id not in self.network._programs:
                raise ValueError("No program for signal {}: read the net withPrograms=True".format(link.tls_id))
            phases.update((link.tls_id, number)
                          for number, (_, state) in enumerate(self.network._programs[link.tls_id])
                          if 0 <= link.tls_index < len(state) and state[link.tls_index] in "gG")
        return phases

    def _components(self, by_approach) -> List[Tuple[str, ...]]:
        green = {approach: self._green_phases(links) for approach, links in by_approach.items()}
        components: List[List[str]] = []
        for approach in sorted(green):
            joined = [c for c in components if any(
                green[approach] is None or green[other] is None or green[approach] & green[other] for other in c)]
            components = [c for c in components if c not in joined] + [sorted([approach, *sum(joined, [])])]
        return sorted(tuple(c) for c in components)

    # -- queries ------------------------------------------------------------
    @property
    def multi_feeder_receivers(self) -> Tuple[str, ...]:
        """Receivers that at least two edges feed."""
        return tuple(r for r, approaches in self.feeders.items() if len(approaches) > 1)

    def receivers(self, source: str, target: str) -> FrozenSet[str]:
        return self._receivers.get((source, target), frozenset())

    def feasible_receivers(self, route: Sequence[str]) -> FrozenSet[str]:
        """Every receiver that a vehicle can enter while it drives ``route``."""
        return frozenset().union(*(self.receivers(a, b) for a, b in zip(route, route[1:])))

    def server_of(self, receiver: str, approach: str) -> Server:
        return self._server_of[(receiver, approach)]

    def _reachable(self, lane: str, target: str) -> Tuple[str, ...]:
        """Receivers of the nearest lane that leads to ``target``; ties go to the lower lane index."""
        source = edge_of_lane(lane)
        if (lane, target) in self._from_lane:
            return self._from_lane[(lane, target)]
        serving = self.network.serving_lanes.get((source, target), ())
        if not serving:
            return ()
        index = _lane_index(lane)
        nearest = min(serving, key=lambda other: (abs(_lane_index(other) - index), _lane_index(other)))
        return self._from_lane[(nearest, target)]

    def active_server(self, lane: str, next_edge: Optional[str]) -> Optional[Server]:
        """The server a vehicle on ``lane`` waits for, if its route continues on ``next_edge``.

        A lane can lead into several lanes of the next edge. The receiver whose index is
        closest to that of the lane is used; ties go to the lower index.
        """
        reachable = () if next_edge is None else self._reachable(lane, next_edge)
        if not reachable:
            return None
        index = _lane_index(lane)
        receiver = min(reachable, key=lambda r: (abs(_lane_index(r) - index), _lane_index(r)))
        return self._server_of[(receiver, edge_of_lane(lane))]

    def entered_receiver(self, approach: str, seen_lane: str) -> Optional[str]:
        """The receiver by which a vehicle from ``approach`` came onto ``seen_lane``.

        It can already have changed lane since. Then the closest possible receiver is taken.
        """
        possible = self.receivers(approach, edge_of_lane(seen_lane))
        index = _lane_index(seen_lane)
        return min(possible, key=lambda r: (abs(_lane_index(r) - index), _lane_index(r)), default=None)

    def storage(self, receiver: str) -> float:
        """Standing vehicles that fit on the lane, at least one."""
        return max(self.network.length[edge_of_lane(receiver)] / JAM_SPACING_M, 1.0)

    def is_full(self, receiver: str, vehicles: int, tail_speed: float) -> bool:
        return vehicles >= FULL_STORAGE_SHARE * self.storage(receiver) and tail_speed < HALTING_SPEED

    def held_from(self, entered: float, edge: str) -> float:
        return entered + HELD_FREE_FLOW_FACTOR * self.network.free_flow_time(edge) + HELD_EXTRA_S


# --------------------------------------------------------------------------
# Log
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Decision:
    """One look at the route of a vehicle, after SUMO answered.

    ``held_route`` is what the vehicle follows afterwards, from its current edge on.
    ``executed_choice`` is the index of the offered route that the executor asked for,
    after fallbacks. None: it kept a route without choosing it, or nothing was offered.
    """

    decision_id: int
    vehicle_id: str
    time: float
    route_version: int  # Number of route changes that SUMO accepted, including this one.
    offered_routes: Tuple[Tuple[str, ...], ...]
    offered_receivers: Tuple[FrozenSet[str], ...]
    executed_choice: Optional[int]
    status: str
    held_route: Tuple[str, ...]
    held_receivers: FrozenSet[str]
    offered_etas: Tuple[float, ...] = ()

    def alternatives(self, receiver: str) -> Tuple[int, ...]:
        """Offered routes that cannot use ``receiver``."""
        return tuple(i for i, receivers in enumerate(self.offered_receivers) if receiver not in receivers)


@dataclass
class Charge:
    """What vehicle ``vehicle_id`` causes at one server, from its crossing at ``crossed`` on."""

    vehicle_id: str
    server: Server
    approach: str
    crossed: float
    commitment: Optional[int]  # Decision that could have avoided the receiver. None: unavoidable.
    queue_length: int  # Others held at the server at the crossing.
    own_wait: float  # Seconds that the vehicle itself was held.
    seconds: List[float] = field(default_factory=list)  # Every second with omega = 1.
    full_seconds: int = 0  # Seconds without a charge because the receiver was full.
    ended: Optional[float] = None

    @property
    def receiver(self) -> str:
        return self.server.receiver

    def value(self, t: float = math.inf) -> int:
        """E_ir(t)."""
        return bisect_left(self.seconds, t)


class Booking(NamedTuple):
    """E_i(t) and the decision that pays for it."""

    value: int
    decision_id: Optional[int]
    charge: Optional[Charge]


@dataclass
class Passage:
    """A vehicle on an approach edge and then on the receiver, until it left that lane.

    ``left`` is the end of the approach: the second of the crossing if ``how`` is "crossed".
    ``receiver_exit`` is the end of the whole passage. A vehicle that teleported, vanished or
    was still there at the end never got through, so its passage lasts until the horizon, as
    in Option A of the trip ledger. None: not known, and the passage must not be measured.
    """

    vehicle_id: str
    approach: str
    target: str
    entered: float
    held_from: float
    left: float
    how: str  # "crossed", "teleport", "removed", "horizon" or "unexplained"
    receiver: Optional[str] = None  # Only if it crossed.
    receiver_exit: Optional[float] = None
    exit_how: Optional[str] = None  # "left" the lane, "arrived", or why it is cut off at the horizon.

    @property
    def passage_time(self) -> Optional[float]:
        """Seconds from entering the approach to leaving the receiver."""
        return None if self.receiver_exit is None else self.receiver_exit - self.entered


class VehicleState(NamedTuple):
    """One vehicle that is on the road.

    ``lane`` may be internal (":..."): the vehicle is then still on its way to the receiver.
    ``entered`` lists the edges it came onto since the last second, the current one last.
    An edge can be shorter than one second of driving. Empty: the current edge, if new.
    """

    lane: str
    next_edge: Optional[str] = None
    entered: Tuple[str, ...] = ()


@dataclass
class _Track:
    edge: str
    lane: str
    entered: float
    held_from: float
    next_edge: Optional[str]
    server: Optional[Server]
    # Controlled held seconds on this edge by receiver; settled when the vehicle leaves it.
    held_seconds: Counter = field(default_factory=Counter)


class ExternalityLog:
    """Servers, crossings, decisions and charges of one run. Call ``observe`` every second."""

    def __init__(self, topology: ReceiverTopology, controlled: Iterable[str], horizon: float):
        self.topology = topology
        self.controlled = frozenset(str(v) for v in controlled)
        self.horizon = float(horizon)
        self.now: Optional[float] = None
        self.decisions: List[Decision] = []
        self.charges: List[Charge] = []
        self.passages: List[Passage] = []
        self.failed_at: Dict[str, float] = {}
        self.ever_held: Set[str] = set()
        self.held_seconds: Counter = Counter()  # "avoidable" and "unavoidable", controlled vehicles only.
        self.unexplained_moves = 0  # Edge changes that fit no connection. Should stay 0.
        self._tracks: Dict[str, _Track] = {}
        self._inside: Dict[str, Passage] = {}  # Who is on a receiver, with the passage that led there.
        self._open: List[Charge] = []
        self._by_vehicle: Dict[str, List[Charge]] = defaultdict(list)
        self._decisions_of: Dict[str, List[Decision]] = defaultdict(list)
        self._version: Counter = Counter()

    # -- decisions ----------------------------------------------------------
    def record_decision(self, vehicle_id: str, time: float, offered_routes: Sequence[Sequence[str]],
                        executed_choice: Optional[int], status: str, held_route: Sequence[str],
                        offered_etas: Sequence[float] = ()) -> Decision:
        if status not in (ACCEPTED, RETAINED, REJECTED):
            raise ValueError("Unknown status {!r}".format(status))
        history = self._decisions_of[vehicle_id]
        if history and time < history[-1].time:
            raise ValueError("Decisions of {} must be recorded in order".format(vehicle_id))
        self._version[vehicle_id] += status == ACCEPTED
        offered = tuple(tuple(route) for route in offered_routes)
        decision = Decision(
            len(self.decisions), vehicle_id, float(time), self._version[vehicle_id], offered,
            tuple(self.topology.feasible_receivers(route) for route in offered), executed_choice, status,
            tuple(held_route), self.topology.feasible_receivers(held_route), tuple(float(e) for e in offered_etas))
        self.decisions.append(decision)
        history.append(decision)
        return decision

    def commitment(self, vehicle_id: str, receiver: str, crossed: float) -> Optional[int]:
        """The last decision before ``crossed`` that could have avoided ``receiver``.

        A later decision that takes the vehicle off the receiver cancels it: whatever
        brings the vehicle back is then responsible. A rejected request does not commit
        the vehicle to anything, and its earlier commitment stays.
        """
        found = None
        for decision in self._decisions_of.get(vehicle_id, ()):
            if decision.time >= crossed:  # In the same second, it is too late to avoid the crossing.
                break
            if decision.status == REJECTED:
                continue
            if receiver not in decision.held_receivers:
                found = None
            elif decision.alternatives(receiver):
                found = decision.decision_id
        return found

    # -- seconds ------------------------------------------------------------
    def observe(self, now: float, vehicles: Mapping[str, VehicleState], teleported: Iterable[str] = (),
                arrived: Iterable[str] = (), removed: Iterable[str] = (),
                is_full: Callable[[str], bool] = lambda receiver: False) -> None:
        """State at second ``now``; it also stands for the time until ``now + 1``.

        ``vehicles`` holds everybody on the road, but nobody who is being teleported.
        ``is_full`` is asked only for the receivers that it matters for.
        """
        now = float(now)
        if self.now is not None and now != self.now + 1:
            raise ValueError("Expected second {}, got {}".format(self.now + 1, now))
        self.now = now
        for vid in sorted(teleported):
            self.failed_at.setdefault(vid, now)
            self._leave(vid, now, "teleport")
        for vid in sorted(removed):
            self.failed_at.setdefault(vid, now)
            self._leave(vid, now, "removed")
        crossings: List[Charge] = []
        for vid in sorted(arrived):
            track = self._tracks.get(vid)
            if track is not None and track.next_edge is not None and track.server is not None:
                self._cross(vid, track, track.next_edge, None, now, crossings)  # Its last edge took less than a second.
            self._exit_receiver(vid, now, "arrived")
            self._leave(vid, now, "removed")
        for vid in sorted(vehicles):
            self._move(vid, vehicles[vid], now, crossings)
        for vid in [v for v in {**self._tracks, **self._inside} if v not in vehicles]:
            self._leave(vid, now, "removed")
        self._accrue(now, crossings, is_full)

    def _move(self, vid: str, state: VehicleState, now: float, crossings: List[Charge]) -> None:
        track = self._tracks.get(vid)
        if vid in self._inside and self._inside[vid].receiver != state.lane:
            self._exit_receiver(vid, now, "left")
        if state.lane.startswith(":"):
            return  # Between two edges: it still waits for the same receiver.
        edge = edge_of_lane(state.lane)
        entered = state.entered or (() if track is not None and track.edge == edge else (edge,))
        if entered and entered[-1] != edge:
            raise ValueError("{} is on {}, but entered {}".format(vid, edge, entered))
        for step, new_edge in enumerate(entered):
            following = state.next_edge if new_edge == edge and step == len(entered) - 1 else entered[step + 1]
            lane = state.lane if step == len(entered) - 1 else None
            if track is not None:
                lane = self._cross(vid, track, new_edge, lane, now, crossings) or lane
            if lane is None:  # Passed within one second, and it is not known on which lane.
                lane = self.topology.network.edge_lanes[new_edge][0]
            track = _Track(new_edge, lane, now, self.topology.held_from(now, new_edge), following, None)
            track.server = self.topology.active_server(lane, following)
            self._tracks[vid] = track
        if vid in self._inside and self._inside[vid].receiver != state.lane:
            self._exit_receiver(vid, now, "left")  # It entered and left the receiver within this second.
        if not entered:
            track.lane, track.next_edge = state.lane, state.next_edge
            track.server = self.topology.active_server(state.lane, state.next_edge)

    def _cross(self, vid: str, track: _Track, target: str, seen_lane: Optional[str], now: float,
               crossings: List[Charge]) -> Optional[str]:
        """``vid`` left its approach and entered ``target``. Returns the receiving lane."""
        self._exit_receiver(vid, now, "left")  # The one before, if it was passed within this second.
        if seen_lane is None:
            server = self.topology.active_server(track.lane, target)
            receiver = None if server is None else server.receiver
        else:
            receiver = self.topology.entered_receiver(track.edge, seen_lane)
        if receiver is None:
            self.unexplained_moves += 1
            self._leave(vid, now, "unexplained")
            return None
        server = self.topology.server_of(receiver, track.edge)
        self._settle_held(vid, track, now)
        del self._tracks[vid]
        self._inside[vid] = Passage(vid, track.edge, target, track.entered, track.held_from, now, "crossed", receiver)
        self.passages.append(self._inside[vid])
        if vid in self.controlled and vid not in self.failed_at and now < self.horizon:
            charge = Charge(vid, server, track.edge, now, self.commitment(vid, receiver, now), 0,
                            max(now - track.held_from, 0.0))
            crossings.append(charge)
        return receiver

    def _exit_receiver(self, vid: str, now: float, how: str) -> None:
        """End of the passage of ``vid``, if it is on a receiver. Only who got through has an exit of its own."""
        passage = self._inside.pop(vid, None)
        if passage is not None:
            passage.receiver_exit = min(now, self.horizon) if how in ("left", "arrived") else self.horizon
            passage.exit_how = how

    def _leave(self, vid: str, now: float, how: str) -> None:
        self._exit_receiver(vid, now, how)
        track = self._tracks.pop(vid, None)
        if track is None:
            return
        self._settle_held(vid, track, now)
        if track.next_edge is not None:
            known = how != "unexplained"  # Then the vehicle drives on, but nobody knows through which receiver.
            self.passages.append(Passage(
                vid, track.edge, track.next_edge, track.entered, track.held_from, now, how, None,
                self.horizon if known else None, how if known else None))

    def _settle_held(self, vid: str, track: _Track, now: float) -> None:
        for receiver, seconds in track.held_seconds.items():
            avoidable = self.commitment(vid, receiver, now) is not None
            self.held_seconds["avoidable" if avoidable else "unavoidable"] += seconds

    def _accrue(self, now: float, crossings: List[Charge], is_full: Callable[[str], bool]) -> None:
        held: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
        for vid, track in self._tracks.items():
            if track.server is not None and now >= track.held_from:
                held[track.server.server_id].append((track.held_from, vid))
                self.ever_held.add(vid)
                if vid in self.controlled and now < self.horizon:
                    track.held_seconds[track.server.receiver] += 1
        for charge in crossings:
            charge.queue_length = sum(vid != charge.vehicle_id for _, vid in held[charge.server.server_id])
            # A passed approach may never have been held for a full second.
            if charge.own_wait > 0:
                self.ever_held.add(charge.vehicle_id)
            self.charges.append(charge)
            self._by_vehicle[charge.vehicle_id].append(charge)
        still_open, full = [], {}
        for charge in self._open + crossings:
            others = [entry for entry in held.get(charge.server.server_id, ()) if entry[1] != charge.vehicle_id]
            if not others or now >= self.horizon or charge.vehicle_id in self.failed_at:
                charge.ended = now
                continue
            if min(others)[1] in self.controlled:
                if charge.receiver not in full:
                    full[charge.receiver] = bool(is_full(charge.receiver))
                if full[charge.receiver]:
                    charge.full_seconds += 1
                else:
                    charge.seconds.append(now)
            still_open.append(charge)
        self._open = still_open

    def finish(self, now: Optional[float] = None) -> None:
        """End of the run: everybody still on the road has waited until now."""
        now = self.now if now is None else float(now)
        for vid in sorted({**self._tracks, **self._inside}):
            self._leave(vid, now, "horizon")

    # -- results ------------------------------------------------------------
    def booked(self, vehicle_id: str, t: float = math.inf) -> Booking:
        """E_i(t): the largest avoidable charge. Ties go to the earlier crossing, then to the receiver ID."""
        limit = min(t, self.horizon)
        found = [c for c in self._by_vehicle.get(vehicle_id, ()) if c.commitment is not None and c.crossed < limit]
        if not found:
            return Booking(0, None, None)
        best = min(found, key=lambda c: (-c.value(limit), c.crossed, c.receiver))
        return Booking(best.value(limit), best.commitment, best)

    def charges_of(self, vehicle_id: str) -> Tuple[Charge, ...]:
        return tuple(self._by_vehicle.get(vehicle_id, ()))

    def coverage(self) -> Dict[str, Any]:
        """Share of the controlled held time that was spent at receivers the vehicle could have avoided."""
        avoidable, total = self.held_seconds["avoidable"], sum(self.held_seconds.values())
        return {"avoidable_held_s": avoidable, "held_s": total,
                "avoidable_share": avoidable / total if total else None,
                "crossings": len(self.charges), "avoidable_crossings": sum(
                    c.commitment is not None for c in self.charges),
                "unexplained_moves": self.unexplained_moves}

    def queue_at(self, server_id: str) -> List[Tuple[str, float, float]]:
        """(vehicle, held from, entered) of all vehicles that crossed at a server, for the slot model."""
        return [(p.vehicle_id, p.held_from, p.left) for p in self.passages
                if p.how == "crossed" and self.topology.server_of(p.receiver, p.approach).server_id == server_id]


# --------------------------------------------------------------------------
# Slot model (Lemma 3)
# --------------------------------------------------------------------------
def fifo_entries(held_from: Mapping[str, float], slots: Iterable[float], horizon: float) -> Dict[str, float]:
    """When each vehicle enters a server that lets one in at each of the ``slots``.

    Vehicles enter in the order in which they became held (then by ID) and are ready from
    then on. A slot without a ready vehicle is lost. Without a slot before the horizon, a
    vehicle waits until the horizon.
    """
    entries, free = {}, iter(sorted(s for s in slots if s < horizon))
    for vid, ready in sorted(held_from.items(), key=lambda item: (item[1], item[0])):
        entries[vid] = float(next((slot for slot in free if slot >= ready), horizon))
    return entries


def removal_gains(held_from: Mapping[str, float], slots: Sequence[float], removed: Iterable[str],
                  horizon: float) -> Dict[str, float]:
    """Seconds that every other vehicle saves in the slot model if ``removed`` had never come."""
    removed = set(removed)
    before = fifo_entries(held_from, slots, horizon)
    after = fifo_entries({v: t for v, t in held_from.items() if v not in removed}, slots, horizon)
    return {vid: before[vid] - entry for vid, entry in after.items()}


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
class TraciObserver:
    """Feeds an ``ExternalityLog`` after every simulation step. Reads only, without subscriptions."""

    def __init__(self, log: ExternalityLog, api):
        self.log, self.api = log, api
        self._edge: Dict[str, str] = {}
        self._next: Dict[str, Optional[str]] = {}
        self._removed: Set[str] = set()
        self._listener: Optional[int] = None

    def install(self) -> "TraciObserver":
        """Listen until ``uninstall``. libsumo keeps its listeners when a simulation is closed."""
        observer = self

        class Listener(self.api.StepListener):
            def step(self, t=0):
                observer.step()
                return True  # Keep listening.

        self._listener = self.api.addStepListener(Listener())
        if self._listener is None:
            raise RuntimeError("The observer could not be installed")
        return self

    def uninstall(self) -> None:
        if self._listener is not None:
            self.api.removeStepListener(self._listener)
            self._listener = None

    def route_changed(self, vehicle_id: str) -> None:
        """Call this after every change of a route: the next edge is read again."""
        self._next.pop(vehicle_id, None)

    def removed(self, vehicle_id: str) -> None:
        self._removed.add(vehicle_id)

    def step(self) -> None:
        api, vehicles = self.api, {}
        teleporting = {*api.simulation.getStartingTeleportIDList(), *api.vehicle.getTeleportingIDList()}
        for vid in api.vehicle.getIDList():
            lane = "" if vid in teleporting or vid in self._removed else api.vehicle.getLaneID(vid)
            if not lane:
                self._edge.pop(vid, None)
                self._next.pop(vid, None)
                continue
            entered: Tuple[str, ...] = ()
            if not lane.startswith(":"):
                edge = edge_of_lane(lane)
                previous = self._edge.get(vid)
                if previous != edge or vid not in self._next:
                    route, index = api.vehicle.getRoute(vid), api.vehicle.getRouteIndex(vid)
                    self._next[vid] = route[index + 1] if index + 1 < len(route) else None
                    if previous != edge:
                        entered = self._edges_since(previous, route, index, edge)
                self._edge[vid] = edge
            vehicles[vid] = VehicleState(lane, self._next.get(vid), entered)
        gone = set(api.simulation.getArrivedIDList())
        self.log.observe(api.simulation.getTime(), vehicles, teleported=teleporting - self._removed,
                         arrived=gone - self._removed - teleporting, removed=self._removed, is_full=self._is_full)
        for vid in gone | self._removed:
            self._edge.pop(vid, None)
            self._next.pop(vid, None)
        self._removed = set()

    @staticmethod
    def _edges_since(previous: Optional[str], route: Sequence[str], index: int, edge: str) -> Tuple[str, ...]:
        """Edges of the route after ``previous``. SUMO keeps the driven edges in front of a new route."""
        if previous is not None and 0 <= index < len(route) and route[index] == edge:
            for position in range(index - 1, -1, -1):
                if route[position] == previous:
                    return tuple(route[position + 1:index + 1])
        return (edge,)

    def _is_full(self, receiver: str) -> bool:
        ids = self.api.lane.getLastStepVehicleIDs(receiver)
        if len(ids) < FULL_STORAGE_SHARE * self.log.topology.storage(receiver):
            return False
        tail = min(ids, key=lambda vid: (self.api.vehicle.getLanePosition(vid), vid))
        return self.log.topology.is_full(receiver, len(ids), self.api.vehicle.getSpeed(tail))
