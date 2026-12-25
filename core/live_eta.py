"""Smooth live travel-time estimates per edge and per lane group.

ETA of a path = sum over edges of driving time + sum over movements of movement delay.

Driving time   tt = L / v_hat. v_hat is a 30 s average of the speed of the vehicles
               that are not halting, kept within [0.1, 1] x speed limit.
Queue delay    d = min(q / mu_hat, 600 s), mu_hat = (N + 1) / (E + 1 / mu_0).
               Over the last 120 s, E is the number of seconds with a queue and N
               the number of vehicles that crossed the stop line. mu_0 is the
               discharge expected without data.
Signal delay   w = 0.5 * (1 - green share)^2 * cycle, the mean wait for green of a
               vehicle that arrives at a random moment (Webster's uniform delay).
Movement delay d + w * exp(-d / w). mu_hat also averages over red phases, so a long
               queue already contains the red time and must not pay for it twice.
               The blend is w without a queue, never falls as the queue grows, and
               approaches d.

With a blocked queue, d grows continuously towards q * (E + 1 / mu_0). There is no
"blocked" switch, so a whole fleet never sees the delay of a road jump at once, and
a single vehicle that slips through does not reset the estimate.

A *lane group* is the set of movements connected through shared lanes. Queue and
discharge are both counted per group, because a lane's queue cannot be split
between the movements it serves.

Where several lanes of one edge lead into the same lane, they cannot all discharge at
once. mu_0 and the number of effective lanes are then the largest flow and the largest
matching between sending and receiving lanes. Queues are still stored on all sending
lanes. Without such a merge, both are plain sums over the sending lanes.

The estimator only reads from TraCI. It never uses subscriptions, which would
replace those of StrSumo.
"""

import math
import warnings
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Hashable, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from core.candidate_metrics import JAM_SPACING_M, log_eta_delta  # noqa: F401 (public re-export)

FALLBACK_SPEED_MPS = 8.33
FLAG_NAMES = ("empty", "censored", "missing", "stale")
Movement = Tuple[str, str]


@dataclass(frozen=True)
class LiveETAConfig:
    speed_ewma_s: float = 30.0
    empty_decay_s: float = 60.0
    min_speed_fraction: float = 0.1
    stale_after_s: float = 10.0
    stale_decay_s: float = 60.0
    queue_window_s: float = 120.0
    max_queue_delay_s: float = 600.0
    # Discharge priors, vehicles per second and lane.
    mu0_straight_signalized: float = 0.45
    mu0_turn_signalized: float = 0.35
    mu0_unsignalized: float = 0.55
    # N counts the whole window but E only its queued seconds, so mu_hat would be
    # far too high when a queue forms after free flow. No lane discharges faster
    # than this. None disables the limit.
    saturation_flow: Optional[float] = 0.6
    # Expected red-light wait (Webster). Needs a net that was read withPrograms=True.
    # Off by default: it improved the calibration on three DEV-cal seeds but made the
    # routing of A4-G2 worse on all three. Policies store the setting they were trained
    # with in ModelInterfaceConfig.include_signal_delay.
    include_signal_delay: bool = False

    def __post_init__(self):
        for name in ("speed_ewma_s", "empty_decay_s", "stale_decay_s", "queue_window_s", "max_queue_delay_s",
                     "mu0_straight_signalized", "mu0_turn_signalized", "mu0_unsignalized"):
            if not getattr(self, name) > 0:
                raise ValueError("{} must be positive".format(name))
        if not 0 < self.min_speed_fraction <= 1:
            raise ValueError("min_speed_fraction must be in (0, 1]")

    def mu0(self, direction: str, signalized: bool) -> float:
        if not signalized:
            return self.mu0_unsignalized
        return self.mu0_straight_signalized if direction == "s" else self.mu0_turn_signalized


@dataclass(frozen=True)
class LaneGroup:
    group_id: str
    edge_id: str
    lanes: Tuple[str, ...]
    movements: Tuple[Movement, ...]
    mu0: float  # Whole group, vehicles per second.
    effective_lanes: Optional[int] = None  # Lanes that can discharge at once. None: all of them.

    def __post_init__(self):
        if self.effective_lanes is None:
            object.__setattr__(self, "effective_lanes", len(self.lanes))


class _Link(NamedTuple):
    lane: str
    direction: str
    tls_id: str
    tls_index: int
    to_lane: Optional[str] = None  # Receiving lane. None: unknown, treated as not shared.


def _has_shared_receiver(links: Iterable[_Link]) -> bool:
    """True if at least two different lanes feed the same known receiving lane."""
    sender_of: Dict[str, str] = {}
    return any(link.to_lane is not None and sender_of.setdefault(link.to_lane, link.lane) != link.lane
               for link in links)


def _receivers(links: Iterable[_Link]) -> Dict[str, Set[Hashable]]:
    """Sending lane -> receiving lanes. Every link without a known receiver gets one of its own."""
    result: Dict[str, Set[Hashable]] = defaultdict(set)
    for index, link in enumerate(links):
        result[link.lane].add(("unknown", index) if link.to_lane is None else ("lane", link.to_lane))
    return result


def _max_flow(receivers: Mapping[str, Set[Hashable]], rates: Mapping[str, float]) -> Fraction:
    """Largest flow from the sending to the receiving lanes (Edmonds-Karp).

    A sending lane carries at most its rate and a receiving lane at most the highest
    rate of its senders. Fractions keep the result exact, so it does not depend on the
    order of the links. With all rates 1 it is the size of a maximum matching.
    """
    source, sink = ("source",), ("sink",)
    residual: Dict[Hashable, Dict[Hashable, Fraction]] = defaultdict(lambda: defaultdict(Fraction))
    for lane, targets in receivers.items():
        rate = Fraction(rates[lane])
        residual[source][("sender", lane)] = rate
        for target in targets:
            residual[("sender", lane)][target] = rate
            residual[target][sink] = max(residual[target][sink], rate)
    total = Fraction(0)
    while True:
        parent: Dict[Hashable, Hashable] = {source: source}
        queue = deque([source])
        while queue and sink not in parent:
            node = queue.popleft()
            for successor, free in residual[node].items():
                if free > 0 and successor not in parent:
                    parent[successor] = node
                    queue.append(successor)
        if sink not in parent:
            return total
        path, node = [], sink
        while node != source:
            path.append((parent[node], node))
            node = parent[node]
        pushed = min(residual[u][v] for u, v in path)
        for u, v in path:
            residual[u][v] -= pushed
            residual[v][u] += pushed
        total += pushed


class LaneNetwork:
    """Static lanes, movements, lane groups and signals of a passenger network."""

    def __init__(self, connection_info=None, net=None, config: Optional[LiveETAConfig] = None):
        if connection_info is None and net is None:
            raise ValueError("connection_info or net is required")
        self.config = config or LiveETAConfig()
        self.length: Dict[str, float] = {}
        self.speed_limit: Dict[str, float] = {}
        self.edge_lanes: Dict[str, Tuple[str, ...]] = {}
        self._links: Dict[Movement, List[_Link]] = defaultdict(list)
        self._programs: Dict[str, List[Tuple[float, str]]] = {}
        self._signal_delay: Dict[Movement, float] = {}
        if net is not None:
            self._read_net(net)
        else:
            self._read_connection_info(connection_info)
        self.serving_lanes: Dict[Movement, Tuple[str, ...]] = {
            movement: tuple(sorted({link.lane for link in links}, key=self._lane_order))
            for movement, links in self._links.items()
        }
        self.successors: Dict[str, Tuple[str, ...]] = defaultdict(tuple)
        for source, target in sorted(self._links):
            self.successors[source] += (target,)
        self.groups: Dict[str, LaneGroup] = {}
        self.group_of_lane: Dict[str, str] = {}
        self.group_of_movement: Dict[Movement, str] = {}
        self._build_groups()
        # Movements whose lanes merge. Empty on a net without merges.
        self._merged_capacity: Dict[Movement, float] = {
            movement: float(_max_flow(_receivers(links), self._movement_rates(links)))
            for movement, links in self._links.items() if _has_shared_receiver(links)}

    def _read_net(self, net) -> None:
        for edge in net.getEdges():
            if not edge.allows("passenger"):
                continue
            edge_id = edge.getID()
            self.length[edge_id] = float(edge.getLength())
            self.speed_limit[edge_id] = float(edge.getSpeed())
            self.edge_lanes[edge_id] = tuple(
                lane.getID() for lane in edge.getLanes() if lane.allows("passenger"))
            for target in edge.getOutgoing():
                if not target.allows("passenger"):
                    continue
                for connection in edge.getConnections(target):
                    if not (connection.getFromLane().allows("passenger")
                            and connection.getToLane().allows("passenger")):
                        continue
                    self._links[(edge_id, target.getID())].append(_Link(
                        connection.getFromLane().getID(), connection.getDirection(),
                        connection.getTLSID() or "", int(connection.getTLLinkIndex()),
                        connection.getToLane().getID()))
        for tls in net.getTrafficLights():
            programs = list(tls.getPrograms().values())
            if programs:  # Only present if the net was read withPrograms=True.
                self._programs[tls.getID()] = [(float(p.duration), p.state) for p in programs[0].getPhases()]

    def _read_connection_info(self, info) -> None:
        for edge_id in info.edge_list:
            self.length[edge_id] = float(info.edge_length_dict[edge_id])
            self.speed_limit[edge_id] = FALLBACK_SPEED_MPS
            lanes = tuple(getattr(info, "edge_lane_ids", {}).get(edge_id, ())) or (edge_id + "_0",)
            self.edge_lanes[edge_id] = lanes
            lane_maps = getattr(info, "lane_outgoing_edges_dict", None)
            for direction, target in info.outgoing_edges_dict.get(edge_id, {}).items():
                serving = [lane for lane in lanes if lane_maps is None
                           or lane_maps.get(lane, {}).get(direction) == target]
                for lane in serving:
                    self._links[(edge_id, target)].append(_Link(lane, str(direction), "", -1))

    @staticmethod
    def _lane_order(lane_id: str):
        edge, _, index = lane_id.rpartition("_")
        return edge, int(index) if index.isdigit() else -1

    def _build_groups(self) -> None:
        by_edge: Dict[str, List[Movement]] = defaultdict(list)
        for movement in sorted(self.serving_lanes):
            by_edge[movement[0]].append(movement)
        for edge_id, movements in by_edge.items():
            components: List[Tuple[set, List[Movement]]] = []
            for movement in movements:
                lanes, members = set(self.serving_lanes[movement]), [movement]
                separate = []
                for other_lanes, other_members in components:
                    if lanes & other_lanes:
                        lanes |= other_lanes
                        members = other_members + members
                    else:
                        separate.append((other_lanes, other_members))
                components = separate + [(lanes, members)]
            for lanes, members in components:
                ordered = tuple(sorted(lanes, key=self._lane_order))
                links = [link for movement in sorted(members) for link in self._links[movement]]
                if _has_shared_receiver(links):
                    receivers = _receivers(links)
                    mu0 = float(_max_flow(receivers, {lane: self._lane_mu0(lane, members) for lane in ordered}))
                    effective_lanes = int(_max_flow(receivers, dict.fromkeys(ordered, 1)))
                else:
                    mu0 = sum(self._lane_mu0(lane, members) for lane in ordered)
                    effective_lanes = len(ordered)
                group = LaneGroup(ordered[0], edge_id, ordered, tuple(sorted(members)), mu0, effective_lanes)
                self.groups[group.group_id] = group
                self.group_of_lane.update({lane: group.group_id for lane in ordered})
                self.group_of_movement.update({movement: group.group_id for movement in members})

    def _lane_mu0(self, lane: str, movements: Iterable[Movement]) -> float:
        """Average prior of the movements that use this lane."""
        rates = [self.config.mu0(link.direction, bool(link.tls_id))
                 for movement in movements for link in self._links[movement] if link.lane == lane]
        return sum(rates) / len(rates)

    # -- queries ------------------------------------------------------------
    def free_flow_time(self, edge_id: str) -> float:
        """Length / speed limit in seconds. Never a length in metres."""
        limit = self.speed_limit.get(edge_id, FALLBACK_SPEED_MPS)
        if not (math.isfinite(limit) and limit > 0):
            limit = FALLBACK_SPEED_MPS
        return self.length[edge_id] / limit

    def is_uturn(self, source: str, target: str) -> bool:
        links = self._links.get((source, target), ())
        return bool(links) and all(link.direction == "t" for link in links)

    def capacity(self, source: str, target: str) -> float:
        """Expected discharge of the lanes that serve a movement, vehicles per second."""
        merged = self._merged_capacity.get((source, target))
        if merged is not None:
            return merged
        return sum(self._movement_rates(self._links.get((source, target), ())).values())

    def _movement_rates(self, links: Iterable[_Link]) -> Dict[str, float]:
        """Prior per sending lane of one movement."""
        per_lane: Dict[str, float] = {}
        for link in links:
            per_lane[link.lane] = self.config.mu0(link.direction, bool(link.tls_id))
        return per_lane

    def lane_shifts(self, lane_index: int, source: str, target: str) -> int:
        """Lane changes to the nearest serving lane."""
        lanes = self.serving_lanes.get((source, target), ())
        return min((abs(self._lane_order(lane)[1] - int(lane_index)) for lane in lanes), default=0)

    def nearest_serving_lane(self, lane_index: int, source: str, target: str) -> Optional[int]:
        indices = [self._lane_order(lane)[1] for lane in self.serving_lanes.get((source, target), ())]
        return min(indices, key=lambda index: (abs(index - int(lane_index)), index), default=None)

    def signal(self, source: str, target: str) -> Optional[Tuple[str, Tuple[int, ...]]]:
        """(traffic light, link indices) or None if the movement has no signal."""
        links = [link for link in self._links.get((source, target), ()) if link.tls_id]
        return (links[0].tls_id, tuple(sorted({link.tls_index for link in links}))) if links else None

    def green_share(self, source: str, target: str) -> float:
        """Green share in the static program; 1.0 without a signal or a known program."""
        signal = self.signal(source, target)
        phases = self._programs.get(signal[0]) if signal else None
        if not phases:
            return 1.0
        cycle = sum(duration for duration, _ in phases)
        green = sum(duration for duration, state in phases if _is_green(state, signal[1]))
        return green / cycle if cycle > 0 else 1.0

    def cycle_length(self, source: str, target: str) -> float:
        """Seconds of one cycle of the static program; 0 without a signal or a known program."""
        signal = self.signal(source, target)
        return sum(duration for duration, _ in self._programs.get(signal[0], ())) if signal else 0.0

    def signal_delay(self, source: str, target: str) -> float:
        """Mean wait for green of a vehicle that arrives at a random moment, in seconds."""
        movement = (source, target)
        if movement not in self._signal_delay:
            red_share = 1.0 - self.green_share(source, target)
            self._signal_delay[movement] = 0.5 * red_share ** 2 * self.cycle_length(source, target)
        return self._signal_delay[movement]


def _is_green(state: str, indices: Sequence[int]) -> bool:
    return any(0 <= index < len(state) and state[index] in "gG" for index in indices)


class EdgeObservation(NamedTuple):
    """One edge at one moment. ``mean_speed`` includes the halting vehicles."""
    mean_speed: float
    vehicle_count: int
    halting_count: int


@dataclass
class _EdgeState:
    speed: float
    observed_at: Optional[float] = None
    count: int = 0


@dataclass
class _GroupState:
    queue: float = 0.0
    observed_at: Optional[float] = None
    window: Any = None  # deque of (time, queued seconds, discharged vehicles)
    queued_seconds: float = 0.0
    discharged: float = 0.0


class LiveETAEstimator:
    """Live ETA. Call ``update`` once per simulation step, before any query."""

    def __init__(self, connection_info=None, net=None, config: Optional[LiveETAConfig] = None,
                 network: Optional[LaneNetwork] = None):
        self.config = config or (network.config if network is not None else LiveETAConfig())
        self.network = network or LaneNetwork(connection_info, net, self.config)
        if self.config.include_signal_delay and not self.network._programs and any(
                link.tls_id for links in self.network._links.values() for link in links):
            warnings.warn("The net has signals but was read without withPrograms=True: "
                          "live ETA leaves out red-light waiting", RuntimeWarning, stacklevel=2)
        self.reset()

    def reset(self) -> None:
        self.now: Optional[float] = None
        self._traci = None
        self._edges = {
            edge: _EdgeState(self._limit(edge)) for edge in self.network.length}
        self._groups = {group: _GroupState(window=deque()) for group in self.network.groups}
        self._lane_halting: Dict[str, float] = {}
        self._vehicle_lane: Dict[str, str] = {}

    def _limit(self, edge_id: str) -> float:
        return self.network.length[edge_id] / self.network.free_flow_time(edge_id)

    # -- update -------------------------------------------------------------
    def update(
        self,
        step: float,
        traci_api=None,
        edge_observations: Optional[Mapping[str, EdgeObservation]] = None,
        lane_halting: Optional[Mapping[str, float]] = None,
        discharges: Optional[Mapping[str, float]] = None,
        vehicle_lanes: Optional[Mapping[str, str]] = None,
        active_vehicles: Optional[Iterable[str]] = None,
        teleported: Iterable[str] = (),
    ) -> bool:
        """Read the state at time ``step``. Repeated calls for one step do nothing.

        With ``traci_api`` everything is read from the simulation. Otherwise pass
        observations directly. Departures then come either from ``vehicle_lanes``
        (vehicle -> lane, compared with the previous call) or from ``discharges``
        (lane group ID -> vehicles). Missing entries count as "not observed".
        """
        now = float(step)
        if self.now is not None and now == self.now:
            return False
        if self.now is not None and now < self.now:
            raise ValueError("Time went back from {} to {}; call reset() first".format(self.now, now))
        if traci_api is not None:
            self._traci = traci_api
            edge_observations, lane_halting, vehicle_lanes, active_vehicles, teleported = self._read(traci_api)
        elapsed = 1.0 if self.now is None else now - self.now
        self.now = now

        for edge_id, observation in (edge_observations or {}).items():
            if edge_id in self._edges:
                self._observe_edge(edge_id, observation, now)

        counts: Dict[str, float] = defaultdict(float, discharges or {})
        if vehicle_lanes is not None:
            for group in self._departures(vehicle_lanes, active_vehicles, teleported):
                counts[group] += 1
            self._vehicle_lane = dict(vehicle_lanes)
        if lane_halting is not None:
            self._lane_halting.update({lane: max(float(n), 0.0) for lane, n in lane_halting.items()
                                       if math.isfinite(float(n))})
        for group_id, state in self._groups.items():
            lanes = self.network.groups[group_id].lanes
            if lane_halting is not None and any(lane in lane_halting for lane in lanes):
                state.queue = sum(self._lane_halting.get(lane, 0.0) for lane in lanes)
                state.observed_at = now
            self._advance_window(state, now, elapsed if state.queue > 0 else 0.0, counts.get(group_id, 0.0))
        return True

    def _observe_edge(self, edge_id: str, observation: EdgeObservation, now: float) -> None:
        mean_speed, count, halting = observation
        if not (math.isfinite(count) and math.isfinite(halting)) or (count > 0 and not math.isfinite(mean_speed)):
            return
        state, limit = self._edges[edge_id], self._limit(edge_id)
        elapsed = 1.0 if state.observed_at is None else now - state.observed_at
        floor = self.config.min_speed_fraction * limit
        if count <= 0:
            target, time_constant = limit, self.config.empty_decay_s
        else:
            moving = count - min(halting, count)
            # Halting vehicles have speed ~0, so the sum of speeds belongs to the others.
            target = floor if moving <= 0 else mean_speed * count / moving
            time_constant = self.config.speed_ewma_s
        target = min(max(target, floor), limit)
        state.speed = target + (state.speed - target) * math.exp(-elapsed / time_constant)
        state.speed = min(max(state.speed, floor), limit)
        state.count = int(count)
        state.observed_at = now

    def _departures(self, vehicle_lanes, active_vehicles, teleported) -> Iterable[str]:
        """Lane groups that vehicles left over the stop line since the last update.

        Lane changes stay on the edge. Arrived and removed vehicles are no longer
        active, and teleported vehicles did not drive off, so none of them count.
        """
        active = set(vehicle_lanes) if active_vehicles is None else set(active_vehicles)
        teleported = set(teleported)
        for vehicle_id, lane in self._vehicle_lane.items():
            group = self.network.group_of_lane.get(lane)
            if group is None or vehicle_id not in active or vehicle_id in teleported:
                continue
            new_lane = vehicle_lanes.get(vehicle_id)
            if new_lane is None or new_lane.rpartition("_")[0] != lane.rpartition("_")[0]:
                yield group

    def _advance_window(self, state: _GroupState, now: float, queued: float, discharged: float) -> None:
        if queued or discharged:
            state.window.append((now, queued, discharged))
            state.queued_seconds += queued
            state.discharged += discharged
        while state.window and state.window[0][0] <= now - self.config.queue_window_s:
            _, old_queued, old_discharged = state.window.popleft()
            state.queued_seconds -= old_queued
            state.discharged -= old_discharged

    def _read(self, api):
        edges, halting, vehicle_lanes = {}, {}, {}
        for edge_id, lanes in self.network.edge_lanes.items():
            count, edge_halting = 0, 0
            for lane in lanes:
                ids = api.lane.getLastStepVehicleIDs(lane)
                count += len(ids)
                stopped = api.lane.getLastStepHaltingNumber(lane) if ids else 0
                halting[lane] = stopped
                edge_halting += stopped
                for vehicle_id in ids:
                    vehicle_lanes[vehicle_id] = lane
            speed = api.edge.getLastStepMeanSpeed(edge_id) if count else 0.0
            edges[edge_id] = EdgeObservation(speed, count, edge_halting)
        teleported = set(api.simulation.getStartingTeleportIDList()) | set(api.vehicle.getTeleportingIDList())
        return edges, halting, vehicle_lanes, api.vehicle.getIDList(), teleported

    # -- queries ------------------------------------------------------------
    def _freshness(self, observed_at: Optional[float]) -> float:
        """1 while data is fresh, then decaying to 0."""
        age = (self.now or 0.0) - observed_at
        if age <= self.config.stale_after_s:
            return 1.0
        return math.exp(-(age - self.config.stale_after_s) / self.config.stale_decay_s)

    def edge_travel_time(self, edge_id: str) -> Tuple[float, Dict[str, bool]]:
        """(seconds to drive the edge, flags). Queue delay is not included."""
        flags = dict.fromkeys(FLAG_NAMES, False)
        if edge_id not in self._edges:
            raise KeyError("Unknown passenger edge {!r}".format(edge_id))
        state = self._edges[edge_id]
        if state.observed_at is None:
            flags["missing"] = True
            return self.network.free_flow_time(edge_id), flags
        limit, fresh = self._limit(edge_id), self._freshness(state.observed_at)
        flags["stale"] = fresh < 1.0
        flags["empty"] = state.count == 0
        return self.network.length[edge_id] / (limit + (state.speed - limit) * fresh), flags

    def discharge_rate(self, group_id: str) -> float:
        """mu_hat of a lane group, vehicles per second."""
        group, state = self.network.groups[group_id], self._groups[group_id]
        rate = (state.discharged + 1.0) / (state.queued_seconds + 1.0 / group.mu0)
        if self.config.saturation_flow is not None:
            rate = min(rate, max(self.config.saturation_flow * group.effective_lanes, group.mu0))
        return rate

    def queue_delay(self, source: str, target: str) -> Tuple[float, Dict[str, bool]]:
        """(seconds lost at the stop line before the movement, flags).

        Queue and red light together, unless ``include_signal_delay`` is off. The
        red-light part is static, so it is also there when the queue is unknown.
        """
        flags = dict.fromkeys(FLAG_NAMES, False)
        red_wait = self.network.signal_delay(source, target) if self.config.include_signal_delay else 0.0
        group_id = self.network.group_of_movement.get((source, target))
        if group_id is None or self._groups[group_id].observed_at is None:
            flags["missing"] = True
            return min(red_wait, self.config.max_queue_delay_s), flags
        state = self._groups[group_id]
        fresh = self._freshness(state.observed_at)
        flags["stale"] = fresh < 1.0
        delay = state.queue / self.discharge_rate(group_id)
        flags["censored"] = delay >= self.config.max_queue_delay_s
        delay = min(delay, self.config.max_queue_delay_s) * fresh
        if red_wait > 0:
            delay += red_wait * math.exp(-delay / red_wait)
        return min(delay, self.config.max_queue_delay_s), flags

    def path_eta(self, route_edges: Sequence[str]) -> Tuple[float, Dict[str, bool]]:
        """ETA from the start of the first edge to the end of the last one.

        Each edge and movement is bounded before the sum. ``empty`` means that all
        edges are empty; the other flags mean that at least one part has them.
        """
        total, flags, all_empty = 0.0, dict.fromkeys(FLAG_NAMES, False), bool(route_edges)
        for index, edge_id in enumerate(route_edges):
            seconds, edge_flags = self.edge_travel_time(edge_id)
            parts = [edge_flags]
            total += seconds
            all_empty = all_empty and edge_flags["empty"]
            if index + 1 < len(route_edges):
                delay, movement_flags = self.queue_delay(edge_id, route_edges[index + 1])
                total += delay
                parts.append(movement_flags)
            for part in parts:
                for name in ("censored", "missing", "stale"):
                    flags[name] = flags[name] or part[name]
        flags["empty"] = all_empty
        return total, flags

    def arc_cost(self, source: str, target: str) -> float:
        """Cost of going on to ``target``; summed along a path it equals ``path_eta``
        minus the time on the first edge."""
        return self.queue_delay(source, target)[0] + self.edge_travel_time(target)[0]

    def movement_queue_ratio(self, source: str, target: str) -> float:
        """Halting vehicles on the serving lanes / vehicles these lanes can store."""
        lanes = self.network.serving_lanes.get((source, target), ())
        if not lanes:
            return 0.0
        storage = len(lanes) * max(self.network.length[source] / JAM_SPACING_M, 1.0)
        return sum(self._lane_halting.get(lane, 0.0) for lane in lanes) / storage

    def total_halting(self) -> float:
        return sum(self._lane_halting.values())

    def time_to_next_green(self, source: str, target: str) -> float:
        """Seconds until the movement gets green, 0 if it has it or has no signal.

        Uses planned phase durations; an actuated signal may change earlier or
        later. Without a running simulation it is the mean wait of a random arrival.
        """
        signal = self.network.signal(source, target)
        if signal is None:
            return 0.0
        tls_id, indices = signal
        phases = self.network._programs.get(tls_id)
        if not phases:
            return 0.0
        if self._traci is not None and self.now is not None:
            current = int(self._traci.trafficlight.getPhase(tls_id))
            if 0 <= current < len(phases):
                if _is_green(phases[current][1], indices):
                    return 0.0
                wait = max(float(self._traci.trafficlight.getNextSwitch(tls_id)) - self.now, 0.0)
                for offset in range(1, len(phases)):
                    duration, state = phases[(current + offset) % len(phases)]
                    if _is_green(state, indices):
                        return wait
                    wait += duration
                return self.network.cycle_length(source, target)
        return self.network.signal_delay(source, target)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def _ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1, with ties sharing their average rank."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return (ends - (counts - 1) / 2.0)[inverse]


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 2:
        return None
    rx, ry = _ranks(np.asarray(x, float)), _ranks(np.asarray(y, float))
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def evaluate_eta_calibration(
    predictions: Sequence[Any],
    realized: Sequence[Any],
    decision_ids: Optional[Sequence[Any]] = None,
    congestion: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Compare predicted with realized travel times.

    ``predictions`` and ``realized`` are either flat, with ``decision_ids`` naming
    the decision each pair belongs to, or one list of candidates per decision.
    Without decision IDs the ranking accuracy is None.

    * ranking_accuracy: share of candidate pairs of one decision whose order is
      right. Equal predictions count one half; equal outcomes are skipped.
    * slope: least-squares slope of realized on predicted (1 is ideal).
    * median_relative_bias: median of (predicted - realized) / realized per tercile
      of ``congestion``, or of the prediction if no congestion is given. Terciles
      of the outcome itself would show a bias even for a perfect predictor.

    Pairs that are not finite or have no positive outcome are dropped and counted.
    """
    if len(predictions) != len(realized):
        raise ValueError("predictions and realized differ in length")
    if len(predictions) and np.ndim(predictions[0]) == 1:
        if decision_ids is not None:
            raise ValueError("decision_ids only applies to flat input")
        if any(len(p) != len(r) for p, r in zip(predictions, realized)):
            raise ValueError("a decision has different numbers of predictions and outcomes")
        sizes = [len(group) for group in predictions]
        decision_ids = [index for index, size in enumerate(sizes) for _ in range(size)]
        if congestion is not None and len(congestion) == len(sizes):
            congestion = [value for value, size in zip(congestion, sizes) for _ in range(size)]
        predictions = [value for group in predictions for value in group]
        realized = [value for group in realized for value in group]
    predicted, actual = np.asarray(predictions, float), np.asarray(realized, float)
    level = predicted if congestion is None else np.asarray(congestion, float)
    if len(level) != len(predicted) or (decision_ids is not None and len(decision_ids) != len(predicted)):
        raise ValueError("decision_ids and congestion need one entry per prediction")
    valid = np.isfinite(predicted) & np.isfinite(actual) & (actual > 0) & np.isfinite(level)

    correct = pairs = 0.0
    if decision_ids is not None:
        members: Dict[Any, List[int]] = defaultdict(list)
        for index, decision in enumerate(decision_ids):
            if valid[index]:
                members[decision].append(index)
        for indices in members.values():
            for position, i in enumerate(indices):
                for j in indices[position + 1:]:
                    outcome = np.sign(actual[i] - actual[j])
                    if outcome == 0:
                        continue
                    pairs += 1
                    guess = np.sign(predicted[i] - predicted[j])
                    correct += 0.5 if guess == 0 else float(guess == outcome)

    predicted, actual, level = predicted[valid], actual[valid], level[valid]
    slope = None
    if len(predicted) >= 2 and np.ptp(predicted) > 0:
        slope = float(np.polyfit(predicted, actual, 1)[0])
    bias: Dict[str, Optional[float]] = {}
    relative = (predicted - actual) / actual if len(actual) else np.zeros(0)
    # Array_split on the stable order keeps the three parts equal even with ties.
    for name, indices in zip(("low", "medium", "high"), np.array_split(np.argsort(level, kind="stable"), 3)):
        bias[name] = float(np.median(relative[indices])) if len(indices) else None
    return {
        "n": int(valid.sum()),
        "dropped": int((~valid).sum()),
        "ranking_accuracy": correct / pairs if pairs else None,
        "ranking_pairs": int(pairs),
        "spearman": spearman(predicted, actual),
        "slope": slope,
        "median_relative_bias": bias,
    }
