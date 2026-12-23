"""Controllers of the matched executor (Plan v3, section 7).

All of them return complete edge lists for ``StrSumo(explicit_route_only=True)`` and
never move a vehicle themselves, except for lane-change requests when the rules ask
for them. Arms therefore differ only in what they choose and when they may choose.

The route a vehicle is on is always read back from SUMO. ``StrSumo`` reports the result
of every route command through ``on_route_apply_result``. Only an accepted route counts
as installed, starts the dwell time, is reserved and gets lane support; a rejected one
does not use up the decision, so the next look at the vehicle retries.
"""

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import traci

from controller.RouteController import RouteController
from core.candidate_metrics import time_to_cap
from core.coordination_throttle import detour_should_fallback
from core.junction_decision_engine import JunctionDecisionEngine
from core.live_eta import LiveETAEstimator
from core.route_authority import (  # noqa: F401 (FIRST_BRANCH and FINALIST_RULES are re-exported)
    FINALIST_RULES, FIRST_BRANCH, LEGACY_CADENCE, AuthorityRules,
)
from core.realized_times import TraversalTimes
from core.route_candidate_generator import (
    RouteCandidate, RouteCandidateGenerator, baseline_index, filter_candidates_by_first_edges,
    pack_route_candidate_features,
)

DENSITY_SCALE_M = 100.0


@dataclass
class DecisionContext:
    vehicle: Any
    step: float
    current_route: List[str]
    candidates: List[RouteCandidate]
    junction: Any  # core.junction_decision_engine.DecisionContext


@dataclass
class PendingRoute:
    """A route that was requested but not yet confirmed by SUMO, and what to undo if it fails."""

    route: Tuple[str, ...]
    step: float
    junction: Any
    edges_since_decision: int
    decided: bool


Selector = Callable[[DecisionContext], int]


def select_live_eta(decision: DecisionContext) -> int:
    """Lowest live ETA. Ties go to the earlier candidate, so to the baseline."""
    return min(range(len(decision.candidates)), key=lambda i: decision.candidates[i].metrics.eta_live_s)


def select_free_flow(decision: DecisionContext) -> int:
    return min(range(len(decision.candidates)), key=lambda i: decision.candidates[i].metrics.eta_ff_s)


def select_baseline(decision: DecisionContext) -> int:
    """The flagged baseline. G1 can lose it to the filter; that is an error here."""
    return next(i for i, candidate in enumerate(decision.candidates) if candidate.is_baseline)


class UniformSelector:
    """A5: every candidate with equal probability, from its own random stream."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(int(seed))

    def __call__(self, decision: DecisionContext) -> int:
        return int(self._rng.integers(len(decision.candidates)))


class MatchedCandidateController(RouteController):
    """Generate feasible candidates, let ``selector`` choose one, return it as edge list."""

    def __init__(self, connection_info, net, generator: RouteCandidateGenerator, selector: Selector,
                 estimator: Optional[LiveETAEstimator] = None, rules: AuthorityRules = LEGACY_CADENCE):
        super().__init__(connection_info)
        if rules.switch_gain_s > 0 and estimator is None:
            raise ValueError("switch_gain_s needs a live ETA estimator")
        self.generator = generator
        self.selector = selector
        self.estimator = estimator
        self.rules = rules
        self.engine = JunctionDecisionEngine(connection_info, net, self.direction_choices)
        self.network = generator.lane_network
        self.horizon = 4000.0  # For the time feature of schema v2.
        self._lane_meters = {
            edge: max(float(connection_info.edge_length_dict[edge]), 5.0)
            * max(len(connection_info.edge_lane_ids.get(edge, ())), 1)
            for edge in connection_info.edge_list
        }
        self.metrics: Counter = Counter()
        self._edge: Dict[str, str] = {}
        self._edges_since_decision: Dict[str, int] = {}
        self._decided: Set[str] = set()
        self._requested: Dict[str, PendingRoute] = {}
        self._last_switch: Dict[str, float] = {}
        self._next_look: Dict[str, float] = {}

    requires_full_routes = True  # StrSumo refuses to run it with one-edge routes.

    # -- hooks for subclasses ------------------------------------------------
    reserved_count_fn: Optional[Callable[[str], float]] = None  # Vehicles that booked an edge (Layer B).

    def begin_step(self, step: float) -> None:
        if self.estimator is not None:
            self.estimator.update(step, traci)

    def edge_density(self, edge_id: str) -> float:
        return self.connection_info.edge_vehicle_count.get(edge_id, 0) * DENSITY_SCALE_M / self._lane_meters[edge_id]

    def time_to_cap(self, step: float) -> float:
        return time_to_cap(step, self.horizon)

    def on_route_installed(self, route: Sequence[str]) -> None:
        """Called once SUMO has accepted ``route``."""

    # -- StrSumo interface ---------------------------------------------------
    def on_route_apply_result(self, vehicle_id: str, requested_route: Sequence[str], accepted: bool,
                              actual_route: Optional[Sequence[str]] = None) -> None:
        """Commit or undo a requested route, right after ``StrSumo`` tried to install it."""
        pending = self._requested.pop(vehicle_id, None)
        if pending is None:
            return
        if not accepted or pending.route != tuple(requested_route):
            self._undo(vehicle_id, pending)
            return
        self._last_switch[vehicle_id] = pending.step
        self.metrics["route_changes_installed"] += 1
        self.on_route_installed(pending.route)
        if self.rules.lane_support:
            self._support_lane(vehicle_id, pending.route, pending.junction)

    def _undo(self, vehicle_id: str, pending: PendingRoute) -> None:
        self.metrics["route_changes_failed"] += 1
        self._edges_since_decision[vehicle_id] = pending.edges_since_decision
        if not pending.decided:
            self._decided.discard(vehicle_id)

    def should_control_vehicle(self, vehicle_id, vehicle, step):
        """Ask for a decision between edge changes, for the F2 retry and the F3 stall rule."""
        now = float(traci.simulation.getTime())
        if now < self._next_look.get(vehicle_id, -math.inf):
            return False
        if self._waiting_for_first_branch(vehicle_id):
            return True
        return self._stalled(vehicle_id)

    def cleanup_vehicle_state(self, vehicle_id):
        for store in (self._edge, self._edges_since_decision, self._requested, self._last_switch, self._next_look):
            store.pop(vehicle_id, None)
        self._decided.discard(vehicle_id)

    def get_runtime_metrics(self):
        return dict(sorted(self.metrics.items()))

    def make_decisions(self, vehicles, connection_info):
        step = float(traci.simulation.getTime())
        self.begin_step(step)
        decisions = {}
        for vehicle in vehicles:
            route = self._decide(vehicle, step)
            if route is not None:
                decisions[vehicle.vehicle_id] = route
        return decisions

    # -- decision ------------------------------------------------------------
    def _waiting_for_first_branch(self, vehicle_id: str) -> bool:
        return self.rules.first_meaningful_branch and vehicle_id not in self._decided

    def _edges_needed(self, vehicle_id: str) -> int:
        first = self.rules.first_decision_edge
        return self.rules.epoch_edges if first is None or vehicle_id in self._decided else first

    def decision_due(self, vehicle) -> bool:
        """Whether ``make_decisions`` will look for a new route for this vehicle now."""
        vid = vehicle.vehicle_id
        edges = self._edges_since_decision.get(vid, 0) + (self._edge.get(vid) != vehicle.current_edge)
        return (edges >= self._edges_needed(vid) or self._waiting_for_first_branch(vid)
                or self._stalled(vid))

    def _stalled(self, vehicle_id: str) -> bool:
        limit = self.rules.stall_wait_s
        return limit is not None and traci.vehicle.getWaitingTime(vehicle_id) > limit

    def _current_route(self, vehicle_id: str) -> List[str]:
        route = traci.vehicle.getRoute(vehicle_id)
        return list(route[max(traci.vehicle.getRouteIndex(vehicle_id), 0):])

    def _decide(self, vehicle, step: float) -> Optional[List[str]]:
        vid, edge = vehicle.vehicle_id, vehicle.current_edge
        current = self._current_route(vid)
        unconfirmed = self._requested.pop(vid, None)
        if unconfirmed is not None:  # The executor never reported on it, so do not assume success.
            self._undo(vid, unconfirmed)
        if self._edge.get(vid) != edge:
            self._edge[vid] = edge
            self._edges_since_decision[vid] = self._edges_since_decision.get(vid, 0) + 1

        stalled = self._stalled(vid)
        epoch_due = self._edges_since_decision[vid] >= self._edges_needed(vid)
        first_branch = self._waiting_for_first_branch(vid)
        junction = None
        if stalled or first_branch or epoch_due:
            dwelling = step - self._last_switch.get(vid, -math.inf) < self.rules.min_dwell_s
            self._next_look[vid] = step + (self.rules.stall_retry_s if stalled else self.rules.retry_on_edge_s)
            if dwelling and not stalled:
                self.metrics["held_by_dwell"] += 1
            else:
                junction = self.engine.build_context(vid, edge, vehicle.destination, int(step))
                before = self._edges_since_decision[vid], vid in self._decided
                route = self._choose(vehicle, step, current, junction, stalled, first_branch)
                if route is not None and route != current:
                    self._requested[vid] = PendingRoute(tuple(route), step, junction, *before)
                    self.metrics["route_changes_requested"] += 1
                    return route
        if self.rules.lane_support:
            self._support_lane(
                vid, current, junction or self.engine.build_context(vid, edge, vehicle.destination, int(step)))
        return None

    def _allowed_first_edges(self, junction) -> Set[str]:
        edges = {self.engine.get_next_edge(junction.edge_id, action) for action in junction.available_actions}
        return edges - {None}

    def _choose(self, vehicle, step, current, junction, stalled, first_branch) -> Optional[List[str]]:
        vid = vehicle.vehicle_id
        allowed = self._allowed_first_edges(junction)
        if stalled and len(current) > 1:
            # Exclude the blocked turn before generating: the routes, their baseline and
            # every relative feature then refer to what is really on offer.
            allowed = allowed - {current[1]}
        candidates = filter_candidates_by_first_edges(
            self.generator.get_candidates(
                vehicle.current_edge, vehicle.destination, self.edge_density,
                prev_route_edges=current, allowed_first_edges=allowed,
                lane_index=junction.lane_index, distance_to_end_m=junction.dist_to_end,
                reserved_count_fn=self.reserved_count_fn, time_to_cap=self.time_to_cap(step),
            ) if allowed else [], allowed)
        # A choice is meaningful only if the next turn differs. A forced U-turn is none.
        # A stalled vehicle can always stay, so any other turn is a choice.
        is_choice = stalled or (len({c.route_edges[1] for c in candidates}) >= 2
                                and not candidates[0].only_uturn_feasible)
        if stalled:
            self.metrics["stall_replans"] += 1
            if not candidates:
                self.metrics["stalled_no_option"] += 1
                return None
        elif first_branch and not is_choice:
            self.metrics["no_choice_yet"] += 1
            return None
        if not candidates:
            self.metrics["no_feasible_candidates"] += 1
            if not self.rules.first_meaningful_branch:
                self._edges_since_decision[vid] = 0
            return None
        self._edges_since_decision[vid] = 0
        self._decided.add(vid)

        index = self.selector(DecisionContext(vehicle, step, current, candidates, junction))
        chosen = candidates[index]
        self.metrics["decisions"] += 1
        self.metrics["decisions_with_choice"] += int(is_choice)
        self.metrics["chose_baseline"] += int(chosen.is_baseline)
        self.metrics["candidates"] += len(candidates)
        if chosen.route_edges != current and (self.rules.switch_gain_s > 0 or stalled):
            gain = self.estimator.path_eta(current)[0] - chosen.metrics.eta_live_s
            # A stalled vehicle takes any gain; its wait is not a reason to go slower.
            if (stalled and gain <= 0) or (not stalled and gain < self.rules.switch_gain_s):
                self.metrics["held_by_hysteresis"] += 1
                return None
        return chosen.route_edges

    def _support_lane(self, vid: str, route: Sequence[str], junction) -> None:
        if len(route) < 2 or junction.commit_window or junction.speed < 0.5:
            return
        target = self.network.nearest_serving_lane(junction.lane_index, route[0], route[1])
        if target is None or self.network.lane_shifts(junction.lane_index, route[0], route[1]) == 0:
            return
        try:
            traci.vehicle.changeLane(vid, target, 70)
            self.metrics["lane_support_requests"] += 1
        except traci.TraCIException:
            self.metrics["lane_support_failures"] += 1


class MatchedMAPPOController(MatchedCandidateController):
    """A trained or untrained MAPPO actor on the matched executor (A6, A8m).

    ``policy`` is a ``MAPPOPolicy``. It supplies observations, the actor, the G1
    generator and Layers A and B; its junction heuristics are not used. Layer A and
    B follow the policy's own settings.
    """

    def __init__(self, policy, estimator=None, rules: AuthorityRules = LEGACY_CADENCE):
        super().__init__(policy.connection_info, policy.net, policy.route_generator, self._select,
                         estimator, rules)
        self.policy = policy
        self.engine = policy.decision_engine
        self.generator_mode = policy.route_generator.generator_mode
        self._coordination = None
        self.horizon = policy.horizon
        if policy._reservation_field.enabled:
            self.reserved_count_fn = policy._reservation_field.reserved_count

    def begin_step(self, step):
        super().begin_step(step)
        self.policy._prepare_step_cache(int(step))
        self.policy._refresh_density_stats(int(step), self.policy.density_refresh_every)
        self.policy._reservation_field.decay()
        self._coordination = self.policy.shared_policy.empty_coordination_state()

    def edge_density(self, edge_id):
        return self.policy._effective_edge_density(edge_id)

    def should_control_vehicle(self, vehicle_id, vehicle, step):
        self.policy._ensure_vehicle_subscription(vehicle_id)  # Waiting time is a feature.
        self.policy.insertion_time.setdefault(str(vehicle_id), float(traci.simulation.getTime()))
        return super().should_control_vehicle(vehicle_id, vehicle, step)

    def cleanup_vehicle_state(self, vehicle_id):
        super().cleanup_vehicle_state(vehicle_id)
        self.policy.forget_vehicle(vehicle_id)

    def on_route_installed(self, route):
        self.policy._reservation_field.seed_route(route)

    def act(self, decision: DecisionContext, state: np.ndarray, etas_s: List[float]) -> int:
        """Ask the actor. Training overrides this to sample and to log the decision."""
        index, logits = self.policy._act_route(state, list(range(len(decision.candidates))), etas_s)
        self._logits = logits
        return index

    def _select(self, decision: DecisionContext) -> int:
        policy, vid = self.policy, decision.vehicle.vehicle_id
        candidates = decision.candidates
        policy._vehicle_route_obs[vid] = pack_route_candidate_features(
            candidates, policy.route_k, policy.route_feature_dim)
        state = policy.getState(vid, decision.vehicle.current_edge, decision.vehicle.destination,
                                context=decision.junction, coordination_state=self._coordination)
        baseline = baseline_index(candidates, self.generator_mode)
        index = self.act(decision, state, [c.metrics.eta_live_s for c in candidates])
        if policy._force_index0:
            index = baseline
        if detour_should_fallback(index, candidates, policy._density_p95, policy._throttle_config, baseline):
            self.metrics["layer_a_fallbacks"] += 1
            index = baseline
        policy._metrics["route_decisions_total"] += 1
        policy._record_route_actor_choice(candidates, index, self._logits, baseline)
        return index


class HashSplitController(RouteController):
    """A9: spread vehicles over the approaches of their destination by a stable hash.

    Each vehicle gets one feeder edge of the destination at departure, with probability
    proportional to the feeder's discharge capacity, then the fastest free-flow route
    through it. Destinations with one reachable feeder get the plain fastest route.
    Only SHA-256 of the vehicle and destination IDs decides, so the split is the same
    in every process and needs no communication.
    """

    def __init__(self, connection_info, generator: RouteCandidateGenerator, salt: str = "A9"):
        super().__init__(connection_info)
        self.generator = generator
        self.network = generator.lane_network
        self.salt = salt
        self.metrics: Counter = Counter()
        self._assigned: Set[str] = set()
        self._feeders: Dict[str, List[str]] = {}
        for source, target in sorted(self.network.serving_lanes):
            self._feeders.setdefault(target, []).append(source)

    def route_for(self, vehicle_id: str, origin: str, destination: str) -> Optional[List[str]]:
        def time_cost(edge):
            return self.network.free_flow_time(edge)

        def route_via(feeder):
            def arc_cost(source, target):
                return math.inf if target == destination and source != feeder else time_cost(target)
            return self.generator._dijkstra(origin, destination, set(), arc_cost_fn=arc_cost)

        options = []
        for feeder in self._feeders.get(destination, ()):
            route = route_via(feeder)
            if route is not None:
                options.append((self.network.capacity(feeder, destination), route))
        if not options:
            return None
        digest = hashlib.sha256("{}\x1f{}\x1f{}".format(self.salt, vehicle_id, destination).encode()).digest()
        point = int.from_bytes(digest[:8], "big") / 2.0 ** 64 * sum(capacity for capacity, _ in options)
        for capacity, route in options:
            point -= capacity
            if point < 0:
                return route
        return options[-1][1]

    def make_decisions(self, vehicles, connection_info):
        decisions = {}
        for vehicle in vehicles:
            if vehicle.vehicle_id in self._assigned:
                continue
            self._assigned.add(vehicle.vehicle_id)
            route = self.route_for(vehicle.vehicle_id, vehicle.current_edge, vehicle.destination)
            if route is not None:
                decisions[vehicle.vehicle_id] = route
                self.metrics["assigned"] += 1
        return decisions

    def get_runtime_metrics(self):
        return dict(self.metrics)


class CalibrationProbe:
    """Wrap a controller and log live-ETA predictions without changing its decisions.

    When a vehicle is first seen and every ``every_edges`` edges after, two things are
    logged: the ETA of the route it will follow after this step (``records``), and the
    ETAs of all G2 candidates it had at that moment (``decisions``). ``traversals`` logs
    the edges of all vehicles, from which the realized times of the candidates follow.
    """

    def __init__(self, controller, estimator: LiveETAEstimator, every_edges: int = 5, net=None):
        self.controller = controller
        self.estimator = estimator
        self.every_edges = int(every_edges)
        self.records: List[Dict[str, Any]] = []
        self.decisions: List[Dict[str, Any]] = []
        self.traversals = TraversalTimes()
        # Of its own, so that logging cannot change what the controller sees. The same
        # candidates are asked of every controller, also of one that has none.
        self._proposer = None if net is None else MatchedCandidateController(
            controller.connection_info, net,
            RouteCandidateGenerator(controller.connection_info, net, generator_mode="G2",
                                    live_eta_estimator=estimator), select_live_eta, estimator)
        self._edges_seen: Counter = Counter()
        self._last_edge: Dict[str, str] = {}

    def __getattr__(self, name):
        if name == "controller":  # Not set yet while unpickling or copying.
            raise AttributeError(name)
        return getattr(self.controller, name)

    def make_decisions(self, vehicles, connection_info):
        step = float(traci.simulation.getTime())
        self.estimator.update(step, traci)
        if self._proposer is not None:
            self.traversals.observe(
                step, {vid: traci.vehicle.getRoadID(vid) for vid in traci.vehicle.getIDList()},
                traci.simulation.getArrivedIDList(), traci.simulation.getStartingTeleportIDList())
        decisions = self.controller.make_decisions(vehicles, connection_info)
        for vehicle in vehicles:
            vid, edge = vehicle.vehicle_id, vehicle.current_edge
            if self._last_edge.get(vid) == edge:
                continue
            self._last_edge[vid] = edge
            self._edges_seen[vid] += 1
            if (self._edges_seen[vid] - 1) % self.every_edges:
                continue
            route = decisions.get(vid)
            if route is None:
                installed = traci.vehicle.getRoute(vid)
                route = installed[max(traci.vehicle.getRouteIndex(vid), 0):]
            eta, flags = self.estimator.path_eta(route)
            self.records.append({
                "time": step, "vehicle_id": vid, "edge": edge, "destination": vehicle.destination,
                "route": list(route), "eta_live_s": eta, "eta_ff_s": self._free_flow(route),
                "network_halting": self.estimator.total_halting(), "flags": flags,
            })
            self._log_candidates(vehicle, step, route)
        return decisions

    def _free_flow(self, route: Sequence[str]) -> float:
        return sum(self.estimator.network.free_flow_time(edge) for edge in route)

    def _log_candidates(self, vehicle, step: float, route: Sequence[str]) -> None:
        proposer = self._proposer
        if proposer is None:
            return
        vid, edge = vehicle.vehicle_id, vehicle.current_edge
        junction = proposer.engine.build_context(vid, edge, vehicle.destination, int(step))
        allowed = proposer._allowed_first_edges(junction)
        candidates = proposer.generator.get_candidates(
            edge, vehicle.destination, proposer.edge_density, prev_route_edges=route,
            allowed_first_edges=allowed) if allowed else []
        if len(candidates) > 1:
            self.decisions.append({
                "time": step, "vehicle_id": vid, "edge": edge, "destination": vehicle.destination,
                "network_halting": self.estimator.total_halting(),
                "candidates": [{
                    "route": list(c.route_edges), "eta_live_s": self.estimator.path_eta(c.route_edges)[0],
                    "eta_ff_s": self._free_flow(c.route_edges)} for c in candidates]})
