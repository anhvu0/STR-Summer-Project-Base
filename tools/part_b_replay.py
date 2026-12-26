"""Decision-time replays and Gate G1-0 of Part B (Plan v3, stage S2b). Measurement only.

    export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 SUMO_HOME=$PWD/.venv/lib/python3.14/site-packages/sumo
    python tools/part_b_replay.py --output-dir runs_part_b/g10 --workers 8

For every scenario, one process
1. drives the champion and records each route change that SUMO took, with the moment it was
   made, the routes on offer and the charges of ``core.externality``;
2. replays these route changes without a controller on the same SUMO seed. The trajectory
   must be identical, checked by its hash. Vehicles start on their original routes and
   change them when the champion did;
3. selects vehicles by their charge on that SUMO seed;
4. on *other* SUMO seeds, replays the scenario with and without an intervention on these
   vehicles and measures the delay of the others.

On another SUMO seed a vehicle may reach an edge at another second. A route change therefore
belongs to a point of the trip: the edge, how often it was visited, and the seconds since it
was entered. On the recorded seed that is exactly the recorded second.

``evaluate_gate`` decides. Missing data and noise never pass: they give UNRESOLVED.
``simulate`` and ``ReplayController`` do not depend on the gate and can serve other replays.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

sys.dont_write_bytecode = True  # Before the imports below: some .pyc files are tracked by git.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from core.provenance import OUTPUT_ROOT_VARIABLE, derive_stream_seed, sha256_file  # noqa: E402
from tools import part_b_eval  # noqa: E402
from tools.stats_protocol import refuse_test_seeds  # noqa: E402

FIXED_NET = "configurations/maps/simple_nyc_fixed.net.xml"
FIXED_SUMOCFG = "configurations/fixed/myconfig_fixed.sumocfg"
CHAMPION = "runs_deliverable_new_NYC/train/93ed94a7/P2_F1F2/seed101/policy.best.pt"
CHAMPION_INTERFACE_HASH = "a37228654d997d4d62f7649085ebdf1267b45ea5fadaaaf0d269bd5753c831fb"
CHAMPION_RUN_NAMES = ("P2_F1F2", "P2_F1F2_confirm")
# policy.best.pt of the frozen archive. Other arms have the same architecture and interface hash.
CHAMPION_SHA256 = {
    "44b66ddfead9c8bfd2ad16ec8e34031cfc1010af964ed1a1d915cc0fdb74f28e": 101,  # Training seed; screening.
    "5185a2635f25c1295876689be25d6215dd03fb9440dd5ecadab2a0b2f750dd70": 102,
    "523e7ff19f67cddccbd20677140f0edc430c195135c04d1692d077539a12baac": 103,
    "0790746af447f8a64c0b029c96843c4ff19c258c781ff63c226a854febe759e9": 201,  # Confirmation.
    "6162f216eff90985cc7cd12103a6b1660b28db978bc3037295028193894328c2": 202,
    "46b68605bde4bad991daa67ff329931366753c9d842ab3dcfb4632b974cf678f": 203,
    "92510d34799e7fe41e5922426311d2c0d9854af4a9561aa35a56e6988175f80d": 204,
    "072478a025ce434165892c3b30b931483d29dcd338c15bae69c7a47d4812e012": 205,
}

# Gate G1-0. Numbers marked "chosen" are not in Plan v3; they are fixed before any outcome is seen.
GATE_SEEDS = "30650-30749"
GATE_QUOTAS = {"M": 20, "L_2f": 14, "L_1f": 6}
GATE_DEMAND = {"controlled": 450, "background": 150, "spawn_interval": 0.5, "pattern": 2, "horizon": 4000}
COVERAGE_SCENARIOS = 10
MIN_AVOIDABLE_SHARE = 0.5
MIN_SLOPE = 0.25
MAX_SLOPE_SE = 0.2
BETAS = (0.25, 0.5, 0.75, 1.0)
GROUP_SIZE, GROUP_WINDOW_S = 4, 60.0
MAX_UNMEASURED_SHARE = 0.10  # Chosen. Of the planned measurements of each kind.
MAX_UNMATCHED_SHARE = 0.10  # Chosen. Local passages that only one of the two runs has.
MAX_MISSED_SWITCH_SHARE = 0.05  # Chosen. Recorded route changes that a replay could not make.
BOOTSTRAP_SAMPLES = 2000
OUTCOME_SEEDS = 3  # SUMO seeds per case.

PASSED, FAILED, UNRESOLVED = "PASSED", "FAILED", "UNRESOLVED"
HIGH, LOW, PLACEBO, GROUP = "high_removal", "low_removal", "placebo_removal", "group_removal"
SWITCH_HIGH, SWITCH_LOW = "high_switch", "low_switch"
SINGLE_KINDS, SWITCH_KINDS = (HIGH, LOW, PLACEBO), (SWITCH_HIGH, SWITCH_LOW)
KINDS = (*SINGLE_KINDS, GROUP, *SWITCH_KINDS)


class ReplayError(RuntimeError):
    """A replay is not what it should be. Its numbers must not be used."""


@contextmanager
def _canonical_output_root():
    """Everything below writes only inside ``runs_part_b/``, whatever the caller's environment says.

    The functions of ``core`` check their paths against PART_B_OUTPUT_ROOT and check nothing
    without it. So it is set here, over any value it had. This module checks its own paths
    with ``part_b_eval.require_writable``, which does not read the environment.
    """
    old = os.environ.get(OUTPUT_ROOT_VARIABLE)
    os.environ[OUTPUT_ROOT_VARIABLE] = os.path.realpath(part_b_eval.PART_B_ROOT)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(OUTPUT_ROOT_VARIABLE, None)
        else:
            os.environ[OUTPUT_ROOT_VARIABLE] = old


# --------------------------------------------------------------------------
# Points of a trip
# --------------------------------------------------------------------------
class TripPoint(NamedTuple):
    """``offset`` seconds after a vehicle was first seen on ``edge`` for the ``occurrence``-th time."""

    edge: str
    occurrence: int
    offset: float = 0.0


class EdgeClock:
    """Which edge every controlled vehicle is on, since when and for how many times."""

    def __init__(self, vehicle_ids):
        self._ids = frozenset(vehicle_ids)
        self.entries: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        self._now: Dict[str, Optional[str]] = {}

    def update(self, now: float, api) -> None:
        self._now = {}
        for vid in sorted(self._ids.intersection(api.vehicle.getIDList())):
            edge = api.vehicle.getRoadID(vid)
            if not edge or edge.startswith(":"):
                continue
            self._now[vid] = edge
            if not self.entries[vid] or self.entries[vid][-1][0] != edge:
                self.entries[vid].append((edge, float(now)))

    def point(self, vehicle_id: str, now: float) -> Optional[TripPoint]:
        """None inside a junction, during a teleport and outside the network."""
        edge = self._now.get(vehicle_id)
        if edge is None:
            return None
        visits = self.entries[vehicle_id]
        return TripPoint(edge, sum(e == edge for e, _ in visits), float(now) - visits[-1][1])

    def entry_point(self, vehicle_id: str, edge: str, entered: float) -> Optional[TripPoint]:
        """The visit of ``edge`` that began at ``entered``. None if it was too short to be seen."""
        count = 0
        for visited, since in self.entries.get(vehicle_id, ()):
            count += visited == edge
            if visited == edge and since == entered:
                return TripPoint(edge, count)
        return None


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
class RouteChange(NamedTuple):
    """A route change that SUMO accepted."""

    index: int
    time: float
    vehicle_id: str
    point: TripPoint
    route: Tuple[str, ...]


class RecordingController:
    """Wraps a ``MAPPOPolicy`` of the matched executor and logs what it decides. Changes nothing."""

    def __init__(self, policy, log, observer, clock: EdgeClock, api):
        executor = getattr(policy, "_executor", None)
        if executor is None:
            raise ValueError("Only policies of the matched executor can be recorded")
        if executor.rules.lane_support:
            raise ValueError("Lane-change requests (F3) are not replayed, so F3 policies cannot be recorded")
        self.policy, self.log, self.observer, self.clock, self.api = policy, log, observer, clock, api
        self.changes: List[RouteChange] = []
        self.points: Dict[int, TripPoint] = {}  # Decision ID -> where it was made.
        self._seen: Dict[str, Tuple[Any, int]] = {}
        self._waiting: Dict[str, Tuple[Any, int]] = {}
        select, decide = executor.selector, executor._decide

        def selector(decision):
            index = select(decision)
            self._seen[decision.vehicle.vehicle_id] = decision, index
            return index

        def decide_and_log(vehicle, step):
            vid = vehicle.vehicle_id
            self._seen.pop(vid, None)
            route = decide(vehicle, step)
            seen = self._seen.pop(vid, None)
            if seen is not None:
                if route is None:
                    decision, index = seen
                    chosen = decision.candidates[index].route_edges == decision.current_route
                    self._log(seen, "retained", index if chosen else None, decision.current_route)
                else:
                    self._waiting[vid] = seen
            return route

        executor.selector, executor._decide = selector, decide_and_log

    def __getattr__(self, name):
        if name == "policy":  # Not set yet while copying.
            raise AttributeError(name)
        return getattr(self.policy, name)

    def _log(self, seen, status: str, choice: Optional[int], held: Sequence[str]) -> None:
        decision, _ = seen
        vid = decision.vehicle.vehicle_id
        recorded = self.log.record_decision(
            vid, decision.step, [c.route_edges for c in decision.candidates], choice, status, held,
            [c.metrics.eta_live_s for c in decision.candidates])
        self.points[recorded.decision_id] = self.clock.point(vid, decision.step)

    def make_decisions(self, vehicles, connection_info):
        self.clock.update(self.api.simulation.getTime(), self.api)
        return self.policy.make_decisions(vehicles, connection_info)

    def on_route_apply_result(self, vehicle_id, requested_route, accepted, actual_route=None):
        now = float(self.api.simulation.getTime())
        self.policy.on_route_apply_result(vehicle_id, requested_route, accepted, actual_route)
        seen = self._waiting.pop(vehicle_id, None)
        if seen is None:
            raise ReplayError("Route change of {} at {} without a recorded decision".format(vehicle_id, now))
        held = requested_route if accepted else seen[0].current_route
        # SUMO keeps the driven edges in front. A rejected request must have left the old route in place:
        # neither the replay nor the commitments could describe a third one.
        if actual_route is not None and list(actual_route[-len(held):]) != list(held):
            raise ReplayError("{} at {}: the request was {}, but SUMO installed {} instead of {}".format(
                vehicle_id, now, "accepted" if accepted else "rejected", list(actual_route), list(held)))
        if accepted:
            self.changes.append(RouteChange(
                len(self.changes), now, vehicle_id, self.clock.point(vehicle_id, now), tuple(requested_route)))
            self.observer.route_changed(vehicle_id)
        self._log(seen, "accepted" if accepted else "rejected", seen[1], held)


# --------------------------------------------------------------------------
# Interventions and replay
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Removal:
    """Take a vehicle out of the network when it reaches ``point``."""

    vehicle_id: str
    point: TripPoint


@dataclass(frozen=True)
class RouteSwitch:
    """Give a vehicle ``route`` at ``point``. Its recorded changes from ``time`` on are dropped."""

    vehicle_id: str
    point: TripPoint
    time: float
    route: Tuple[str, ...]


Intervention = Union[Removal, RouteSwitch]


class ReplayController:
    """Makes recorded route changes at their points of the trip, and the interventions."""

    requires_full_routes = True

    def __init__(self, changes: Sequence[RouteChange], interventions: Sequence[Intervention],
                 observer, clock: EdgeClock, api):
        self.observer, self.clock, self.api = observer, clock, api
        self.removals = {i.vehicle_id: i for i in interventions if isinstance(i, Removal)}
        switches = {i.vehicle_id: i for i in interventions if isinstance(i, RouteSwitch)}
        if len(self.removals) + len(switches) != len(interventions) or set(self.removals) & set(switches):
            raise ValueError("At most one intervention per vehicle")
        self._pending: Dict[str, List[RouteChange]] = defaultdict(list)
        for change in changes:
            switch = switches.get(change.vehicle_id)
            if switch is None or change.time < switch.time:
                self._pending[change.vehicle_id].append(change)
        for number, vid in enumerate(sorted(switches)):  # After all recorded changes of a second.
            switch = switches[vid]
            self._pending[vid].append(RouteChange(len(changes) + number, switch.time, vid, switch.point, switch.route))
        self._first_new = len(changes)
        self.planned = sum(len(pending) for pending in self._pending.values())
        self.metrics: Counter = Counter()
        self.done: Dict[str, float] = {}  # Interventions that took place.
        self._asked: Dict[str, int] = {}

    def make_decisions(self, vehicles, connection_info):
        now = float(self.api.simulation.getTime())
        self.clock.update(now, self.api)
        for vid, removal in list(self.removals.items()):
            point = self.clock.point(vid, now)
            if vid not in self.done and _reached(point, removal.point):
                self.api.vehicle.unsubscribe(vid)  # libsumo would still ask for it in the next step.
                self.api.vehicle.remove(vid)
                self.observer.removed(vid)
                self.done[vid] = now
                self.metrics["dropped_with_removal"] += len(self._pending.pop(vid, ()))
        due = []
        for vid in [v for v, pending in self._pending.items() if pending]:
            point, pending = self.clock.point(vid, now), self._pending[vid]
            for position, change in enumerate(pending):
                if _reached(point, change.point):
                    self.metrics["missed"] += position  # Their points were passed without a chance.
                    self._pending[vid] = pending[position + 1:]
                    due.append(change)
                    break
        due.sort()
        self._asked = {change.vehicle_id: change.index for change in due}
        return {change.vehicle_id: list(change.route) for change in due}

    def on_route_apply_result(self, vehicle_id, requested_route, accepted, actual_route=None):
        if actual_route is not None:
            self.observer.route_changed(vehicle_id)
        self.metrics["applied" if accepted else "rejected"] += 1
        if accepted and self._asked[vehicle_id] >= self._first_new:
            self.done[vehicle_id] = float(self.api.simulation.getTime())

    def missed_share(self) -> float:
        """Share of the planned route changes that did not happen, without those of removed vehicles."""
        planned = self.planned - self.metrics["dropped_with_removal"]
        return 1.0 - self.metrics["applied"] / planned if planned else 0.0


def _reached(point: Optional[TripPoint], target: TripPoint) -> bool:
    return point is not None and point[:2] == target[:2] and point.offset >= target.offset


# --------------------------------------------------------------------------
# One simulation
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ScenarioSpec:
    seed: int
    checkpoint: str = CHAMPION
    net: str = FIXED_NET
    sumocfg: str = FIXED_SUMOCFG
    controlled: int = 450
    background: int = 150
    spawn_interval: float = 0.5
    pattern: int = 2
    horizon: int = 4000


class SumoRun(NamedTuple):
    controller: Any
    log: Any  # ExternalityLog
    ledger: Any  # TripLedger
    hasher: Any  # TrajectoryHasher
    clock: EdgeClock


class ScenarioWorld:
    """Net and demand of one scenario, for any number of simulations in this process.

    ``base_dir`` must be inside ``runs_part_b/``.
    """

    @_canonical_output_root()
    def __init__(self, spec: ScenarioSpec, base_dir):
        refuse_test_seeds([spec.seed], "part_b_replay.py")
        base_dir = part_b_eval.require_writable(base_dir)
        from core.provenance import resolve_traci_backend, seed_all_rngs
        self.api = resolve_traci_backend("libsumo", install=True)
        import sumolib
        from core.Util import ConnectionInfo
        from core.demand_manifest import build_stratum_map
        from core.externality import ReceiverTopology
        from core.target_vehicles_generation_protocols import target_vehicles_generator
        self.spec, self.base_dir = spec, base_dir
        self.net = sumolib.net.readNet(spec.net, withPrograms=True)
        self.topology = ReceiverTopology(self.net)
        self.connection_info = ConnectionInfo(spec.net)
        demand_dir = self._new_dir("demand")
        generated = target_vehicles_generator(spec.net).generate_vehicles(
            spec.controlled, spec.background, spec.pattern, None, spec.net, spawn_interval=spec.spawn_interval,
            seed=spec.seed, run_dir=str(demand_dir), full_initial_route=True, exclude_same_edge=True,
            avoid_double_sampling=True, return_manifest=True, stratum_map=build_stratum_map(self.net))
        if generated is None:
            raise RuntimeError("Demand generation failed for seed {}".format(spec.seed))
        vehicles, self.manifest = generated
        self._vehicles = {str(v.vehicle_id): v for v in vehicles}
        self.routes = str(demand_dir / "routes.rou.xml")
        seed_all_rngs(derive_stream_seed(0, "policy:{}".format(spec.seed)))

    def _new_dir(self, name: str) -> Path:
        # The resolved path: with ``missing/..`` in it, mkdir would also create ``missing``.
        path = part_b_eval.require_writable(self.base_dir / name)
        path.mkdir(parents=True, exist_ok=False)
        return path

    @_canonical_output_root()
    def simulate(self, name: str, sumo_seed: int, build_controller: Callable[..., Any],
                 observe: bool = True) -> SumoRun:
        """Run once in ``base_dir/name``. ``build_controller(vehicles, log, observer, clock)``.

        ``observe=False`` leaves out the log, to show that it does not disturb the simulation.
        """
        from sumolib import checkBinary
        from core.STR_SUMO import StrSumo, build_runtime_sumocfg
        from core.externality import ExternalityLog, TraciObserver
        from core.provenance import TrajectoryHasher, run_artifact_paths
        from core.run_config import EvalProtocolConfig
        from core.trip_ledger import TripLedger, sumo_output_args
        run_dir = self._new_dir(name)
        paths = run_artifact_paths(run_dir)
        for path in paths.values():
            part_b_eval.require_writable(path)
        vehicles = copy.deepcopy(self._vehicles)  # StrSumo changes them.
        for edge in self.connection_info.edge_vehicle_count:
            self.connection_info.edge_vehicle_count[edge] = 0
        log = ExternalityLog(self.topology, vehicles, self.spec.horizon)
        observer, clock = TraciObserver(log, self.api), EdgeClock(vehicles)
        controller = build_controller(vehicles, log, observer, clock)
        ledger, hasher = TripLedger(self.manifest, self.spec.horizon), TrajectoryHasher()
        simulation = StrSumo(
            controller, self.connection_info, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
            max_steps=self.spec.horizon, trajectory_hasher=hasher, explicit_route_only=True)
        protocol = EvalProtocolConfig(horizon=self.spec.horizon)
        self.api.start([
            checkBinary("sumo"), "-c",
            build_runtime_sumocfg(self.spec.sumocfg, True, paths["sumocfg"], self.routes), "--net-file",
            os.path.abspath(self.spec.net), "--no-step-log", "--no-warnings", "--seed", str(int(sumo_seed)),
            *protocol.sumo_args(), *sumo_output_args(run_dir)])
        try:
            if observe:
                observer.install()
            simulation.run(verbose=False, print_runtime_summary=False)
        finally:
            observer.uninstall()
            self.api.close()
        if observe:
            log.finish()
        ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
        ledger.require_integrity()
        return SumoRun(controller, log, ledger, hasher, clock)

    def policy(self, vehicles):
        """The deployed champion, as ``eval_suite`` builds it for L*."""
        from controller.MAPPOController import MAPPOPolicy
        return MAPPOPolicy(vehicles, self.connection_info, self.spec.checkpoint, net_xml_file=self.spec.net,
                           net=self.net)

    def record(self, name: str, sumo_seed: int) -> SumoRun:
        return self.simulate(name, sumo_seed, lambda vehicles, log, observer, clock: RecordingController(
            self.policy(vehicles), log, observer, clock, self.api))

    def replay(self, name: str, sumo_seed: int, changes: Sequence[RouteChange],
               interventions: Sequence[Intervention] = ()) -> SumoRun:
        return self.simulate(name, sumo_seed, lambda vehicles, log, observer, clock: ReplayController(
            changes, interventions, observer, clock, self.api))


def selection_sumo_seed(scenario_seed: int) -> int:
    """The SUMO seed on which charges are computed: replicate 0 of ``eval_suite``."""
    return derive_stream_seed(scenario_seed, "sumo:0")


def outcome_sumo_seeds(scenario_seed: int, count: int) -> List[int]:
    """SUMO seeds for the outcomes, none of them the selection seed."""
    seeds = [derive_stream_seed(scenario_seed, "g10-outcome:{}".format(k)) for k in range(count)]
    if len({selection_sumo_seed(scenario_seed), *seeds}) != count + 1:
        raise ReplayError("SUMO seeds of scenario {} are not disjoint".format(scenario_seed))
    return seeds


def require_identical(recorded: SumoRun, replayed: SumoRun) -> None:
    """The base replay is the recorded run, second by second."""
    if (recorded.hasher.trajectory_hash(), recorded.hasher.event_hash()) != (
            replayed.hasher.trajectory_hash(), replayed.hasher.event_hash()):
        raise ReplayError("The replay differs from the recorded run from second {} on".format(
            recorded.hasher.first_divergence(replayed.hasher)))
    if recorded.log.passages != replayed.log.passages:
        raise ReplayError("The replay has other crossings than the recorded run")


# --------------------------------------------------------------------------
# Selecting the cases
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Case:
    kind: str
    interventions: Tuple[Intervention, ...]
    receiver: str
    approach: str
    booked: float  # E_i on the selection seed. For a group, the sum.
    queue_length: float
    own_wait: float
    strata: Tuple[str, ...]
    slot_prediction: Optional[float] = None  # Groups: Lemma 3, without the delay among the removed.

    @property
    def vehicles(self) -> Tuple[str, ...]:
        return tuple(i.vehicle_id for i in self.interventions)


def _strata(topology, charge) -> Tuple[str, ...]:
    return ("signalized" if charge.server.signalized else "unsignalized",
            "shared_server" if len(charge.server.approaches) > 1 else "single_approach",
            "multi_feeder" if len(topology.feeders[charge.receiver]) > 1 else "one_feeder",
            "spillback" if charge.full_seconds else "no_spillback")


def _approach_point(run: SumoRun, charge) -> Optional[TripPoint]:
    """Where the vehicle entered the approach on which it waited before ``charge``."""
    for passage in run.log.passages:
        if (passage.vehicle_id, passage.left, passage.receiver) == (
                charge.vehicle_id, charge.crossed, charge.receiver):
            return run.clock.entry_point(charge.vehicle_id, charge.approach, passage.entered)
    return None


def select_cases(run: SumoRun) -> List[Case]:
    """The cases of one scenario, from the recorded run alone. Ties go to the smaller vehicle ID.

    high: largest booked charge. low: the lower quartile of the positive ones. Both are
    removed on entering the approach, or sent on the offered route with the lowest live ETA
    that avoids the receiver. placebo: never held and without any charge, removed at the
    middle edge of its trip. group: the four consecutive crossings of one server within 60 s
    with the largest charges. Only trips without a teleport are used.
    """
    log, topology = run.log, run.log.topology
    booked = []
    for vid in sorted(log.controlled):
        booking = log.booked(vid)
        if booking.value > 0 and vid not in log.failed_at:
            point = _approach_point(run, booking.charge)
            if point is not None:
                booked.append((booking.value, vid, booking, point))
    cases: List[Case] = []

    def single(kind, switch_kind, entry):
        value, vid, booking, point = entry
        charge = booking.charge
        common = dict(receiver=charge.receiver, approach=charge.approach, booked=float(value),
                      queue_length=float(charge.queue_length), own_wait=float(charge.own_wait),
                      strata=_strata(topology, charge))
        cases.append(Case(kind, (Removal(vid, point),), **common))
        decision = log.decisions[booking.decision_id]
        best = min(decision.alternatives(charge.receiver), key=lambda i: (decision.offered_etas[i], i))
        cases.append(Case(switch_kind, (RouteSwitch(
            vid, run.controller.points[decision.decision_id], decision.time, decision.offered_routes[best]),), **common))

    if booked:
        booked.sort(key=lambda entry: (entry[0], entry[1]))
        high = min(booked, key=lambda entry: (-entry[0], entry[1]))
        single(HIGH, SWITCH_HIGH, high)
        others = [entry for entry in booked if entry[1] != high[1]]
        if others:
            single(LOW, SWITCH_LOW, others[(len(others) - 1) // 4])
    placebo = _placebo(run)
    if placebo is not None:
        cases.append(placebo)
    group = _group(run)
    if group is not None:
        cases.append(group)
    return cases


def _placebo(run: SumoRun) -> Optional[Case]:
    from core.trip_ledger import Outcome
    log = run.log
    passages = {(p.vehicle_id, p.approach, p.entered): p for p in log.passages if p.how == "crossed"}
    for vid in sorted(log.controlled - log.ever_held):
        visits = run.clock.entries.get(vid, ())
        if (len(visits) < 3 or run.ledger.outcome(vid) is not Outcome.ARRIVED_CLEAN
                or any(charge.value() for charge in log.charges_of(vid))):
            continue
        edge, entered = visits[len(visits) // 2]
        passage = passages.get((vid, edge, entered))
        if passage is None:
            continue
        charge = next(c for c in log.charges_of(vid) if c.crossed == passage.left and c.receiver == passage.receiver)
        return Case(PLACEBO, (Removal(vid, run.clock.entry_point(vid, edge, entered)),), passage.receiver, edge, 0.0,
                    float(charge.queue_length), 0.0, _strata(log.topology, charge))
    return None


def _group(run: SumoRun) -> Optional[Case]:
    from core.externality import removal_gains
    log = run.log
    by_server = defaultdict(list)
    for charge in log.charges:
        by_server[charge.server.server_id].append(charge)
    windows = []
    for server_id, charges in by_server.items():
        charges.sort(key=lambda c: (c.crossed, c.vehicle_id))
        for start in range(len(charges) - GROUP_SIZE + 1):
            window = charges[start:start + GROUP_SIZE]
            if (window[-1].crossed - window[0].crossed <= GROUP_WINDOW_S
                    and len({c.vehicle_id for c in window}) == GROUP_SIZE
                    and not any(c.vehicle_id in log.failed_at for c in window)):
                windows.append((-sum(c.value() for c in window), window[0].crossed, server_id, start, window))
    for total, _, server_id, _, window in sorted(windows, key=lambda w: w[:4]):
        points = [_approach_point(run, charge) for charge in window]
        if total == 0:
            return None
        if None in points:
            continue
        queue = log.queue_at(server_id)
        latest = {vid: (min(ready, entered), entered) for vid, ready, entered in queue}
        gains = removal_gains({vid: ready for vid, (ready, _) in latest.items()},
                              [entered for _, entered in latest.values()],
                              [c.vehicle_id for c in window], log.horizon)
        return Case(
            GROUP, tuple(Removal(c.vehicle_id, point) for c, point in zip(window, points)), window[0].receiver,
            window[0].approach, float(-total), float(window[0].queue_length), float(sum(c.own_wait for c in window)),
            _strata(log.topology, window[0]), float(sum(g for vid, g in gains.items() if vid in log.controlled)))
    return None


# --------------------------------------------------------------------------
# Outcomes
# --------------------------------------------------------------------------
def local_delay_saved(base_log, other_log, receiver: str, approach: str, excluded) -> Dict[str, float]:
    """Seconds that other controlled vehicles save between entering an approach and leaving its receiver.

    Counts every vehicle that entered ``receiver`` in at least one of the two runs. Both
    times are for the same movement, whichever lane it ended on. A vehicle that never got
    through has waited until the horizon, see ``Passage``. Without a vehicle that has both
    times, nothing was measured: the seconds are None, not zero.
    """
    def times(log):
        found, used, visits = {}, set(), Counter()
        for p in sorted(log.passages, key=lambda p: (p.entered, p.left)):
            if (p.vehicle_id not in log.controlled or p.vehicle_id in excluded
                    or receiver not in log.topology.receivers(p.approach, p.target)):
                continue
            movement = p.vehicle_id, p.approach, p.target
            key = (*movement, visits[movement])
            visits[movement] += 1
            if p.passage_time is not None:
                found[key] = p.passage_time
            if p.receiver == receiver:
                used.add(key)
        return found, used

    (base, base_used), (other, other_used) = times(base_log), times(other_log)
    keys = base_used | other_used
    both = sorted(key for key in keys if key in base and key in other)
    counts = {"local_vehicles": len(both), "local_unmatched": len(keys) - len(both)}
    if not both:
        return {"local": None, "local_same_feeder": None, "local_cross_feeder": None, **counts}
    saved = {key: base[key] - other[key] for key in both}
    same = sum(seconds for key, seconds in saved.items() if key[1] == approach)
    total = sum(saved.values())
    return {"local": float(total), "local_same_feeder": float(same), "local_cross_feeder": float(total - same),
            **counts}


def local_problem(measured: Mapping[str, Any]) -> Optional[str]:
    """Why the local delay of an outcome cannot be used. The gate asks again, so it trusts no result file."""
    matched, unmatched = measured.get("local_vehicles"), measured.get("local_unmatched")
    if not matched or unmatched is None:
        return "no local passage in both runs"
    if unmatched > MAX_UNMATCHED_SHARE * (matched + unmatched):
        return "{} of {} local passages are not in both runs".format(unmatched, matched + unmatched)
    return None


def outcome(base: SumoRun, changed: SumoRun, case: Case) -> Dict[str, Any]:
    """What the others gained on one outcome seed. ``problem`` says why it cannot be used."""
    problem = None
    if set(changed.controller.done) != set(case.vehicles):
        problem = "intervention did not take place"
    else:
        first = min(changed.controller.done.values())
        divergence = base.hasher.first_divergence(changed.hasher)
        if divergence is not None and divergence <= first:
            raise ReplayError("The runs differ at {}, before the intervention at {}".format(divergence, first))
        missed = max(base.controller.missed_share(), changed.controller.missed_share())
        if missed > MAX_MISSED_SWITCH_SHARE:
            problem = "{:.1%} of the recorded route changes were not possible".format(missed)
    held = sorted(base.log.ever_held.intersection(case.vehicles))
    if problem is None and case.kind == PLACEBO and held:  # It was chosen on another SUMO seed.
        problem = "placebo {} was held on this seed".format(", ".join(held))
    excluded = frozenset(case.vehicles)
    result: Dict[str, Any] = local_delay_saved(base.log, changed.log, case.receiver, case.approach, excluded)
    result["problem"] = problem or local_problem(result)
    others = sorted(base.log.controlled - excluded)
    costs = [[run.ledger.cost(vid) for vid in others] for run in (base, changed)]
    for name, field in (("ts1", "ts1"), ("ts2", "ts2"), ("option_a", "primary")):
        result[name] = float(sum(getattr(b, field) - getattr(c, field) for b, c in zip(*costs)))
    delays = [run.ledger.background_delay()["mean_delay"] for run in (base, changed)]
    result["bg_mean_delay"] = None if None in delays else float(delays[0] - delays[1])
    result["teleports"] = sum(
        base.ledger.trips[vid].teleport_count - changed.ledger.trips[vid].teleport_count for vid in others)
    return result


@_canonical_output_root()
def run_scenario_job(spec: ScenarioSpec, base_dir, outcome_seeds: int) -> Dict[str, Any]:
    """All runs of one scenario. Without outcome seeds, only recording, base replay and coverage."""
    started = time.perf_counter()
    refuse_test_seeds([spec.seed], "part_b_replay.py")
    base_dir = part_b_eval.require_writable(base_dir)
    check_checkpoint(spec.checkpoint)
    world = ScenarioWorld(spec, base_dir)
    seed = selection_sumo_seed(spec.seed)
    recorded = world.record("record", seed)
    changes = recorded.controller.changes
    base = world.replay("base", seed, changes)
    require_identical(recorded, base)
    statuses = Counter(d.status for d in recorded.log.decisions)
    result = {
        "seed": spec.seed, "stratum": world.manifest.scenario_stratum, "selection_sumo_seed": seed,
        "manifest_sha256": world.manifest.manifest_hash(), "trajectory_hash": recorded.hasher.trajectory_hash(),
        "replay_identical": True, "route_changes": len(changes), "decisions": dict(statuses),
        "coverage": recorded.log.coverage(), "endpoints": recorded.ledger.endpoints(),
        "champion_decisions": [
            {"decision_id": d.decision_id, "time": d.time, "vehicle_id": d.vehicle_id,
             "route_version": d.route_version, "status": d.status, "executed_choice": d.executed_choice,
             "installed_route": d.held_route, "offered_candidates": d.offered_routes,
             "offered_receiver_sets": [sorted(r) for r in d.offered_receivers]} for d in recorded.log.decisions],
        "cases": [], "base_missed_share": []}
    if outcome_seeds:
        cases = select_cases(recorded)
        rows = [dict(asdict(case), vehicles=list(case.vehicles), outcomes=[]) for case in cases]
        for number, sumo_seed in enumerate(outcome_sumo_seeds(spec.seed, outcome_seeds)):
            base = world.replay("o{}_base".format(number), sumo_seed, changes)
            result["base_missed_share"].append(base.controller.missed_share())
            for case, row in zip(cases, rows):
                changed = world.replay("o{}_{}".format(number, case.kind), sumo_seed, changes, case.interventions)
                row["outcomes"].append(dict(outcome(base, changed, case), sumo_seed=sumo_seed))
        result["cases"] = rows
    result["wall_seconds"] = time.perf_counter() - started
    return result


# --------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------
def _slope(x: np.ndarray, y: np.ndarray) -> float:
    centred = x - x.mean()
    spread = float(centred @ centred)
    return float(centred @ (y - y.mean())) / spread if spread > 0 else float("nan")


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    a, b = x - x.mean(), y - y.mean()
    scale = float(np.sqrt((a @ a) * (b @ b)))
    return float(a @ b) / scale if scale > 0 else float("nan")


def _within(scenario: np.ndarray, values: np.ndarray) -> np.ndarray:
    result = values.astype(float).copy()
    for s in np.unique(scenario):
        result[scenario == s] -= result[scenario == s].mean()
    return result


class Estimate(NamedTuple):
    value: Optional[float]
    lower: Optional[float]
    upper: Optional[float]
    standard_error: Optional[float]


def cluster_bootstrap(rows: Sequence[Mapping[str, Any]], statistic: Callable[..., float], fields: Sequence[str],
                      samples: int = BOOTSTRAP_SAMPLES, seed: int = 0) -> Estimate:
    """Percentile interval of ``statistic(*columns)``, resampling whole scenarios.

    No estimate if there are fewer than two scenarios or if more than 1% of the samples
    have no value, for example because a predictor does not vary.
    """
    scenarios = np.array([row["scenario"] for row in rows])
    unique = np.unique(scenarios)
    if len(unique) < 2:
        return Estimate(None, None, None, None)
    columns = [np.array([row[name] for row in rows], dtype=float) for name in fields]
    members = [np.flatnonzero(scenarios == s) for s in unique]
    value, rng, draws = statistic(*columns), np.random.default_rng(seed), []
    for _ in range(samples):
        index = np.concatenate([members[k] for k in rng.integers(len(unique), size=len(unique))])
        draws.append(statistic(*(column[index] for column in columns)))
    finite = np.asarray(draws)[np.isfinite(draws)]
    if not np.isfinite(value) or len(finite) < 0.99 * samples:
        return Estimate(None, None, None, None)
    lower, upper = np.percentile(finite, [2.5, 97.5])
    return Estimate(float(value), float(lower), float(upper), float(finite.std(ddof=1)))


def out_of_sample_losses(rows: Sequence[Mapping[str, Any]], predictor: str) -> Dict[Any, float]:
    """Scenario -> mean squared error of y ~ predictor, fitted on all other scenarios."""
    scenario = np.array([row["scenario"] for row in rows])
    x, y = (np.array([row[name] for row in rows], dtype=float) for name in (predictor, "y"))
    losses = {}
    for s in np.unique(scenario):
        train, test = scenario != s, scenario == s
        slope = _slope(x[train], y[train])
        slope = slope if np.isfinite(slope) else 0.0  # A constant predictor predicts the mean.
        predicted = y[train].mean() + slope * (x[test] - x[train].mean())
        losses[s.item()] = float(np.mean((y[test] - predicted) ** 2))
    return losses


def _sign_verdict(estimate: Estimate) -> str:
    """Whether an estimate that should be positive is."""
    if estimate.value is None:
        return UNRESOLVED
    return PASSED if estimate.lower > 0 else FAILED if estimate.upper < 0 else UNRESOLVED


def coverage_verdict(results: Sequence[Mapping[str, Any]], required: int = COVERAGE_SCENARIOS) -> Dict[str, Any]:
    """Step 1: avoidable receivers must hold at least half of the controlled held time."""
    avoidable = sum(r["coverage"]["avoidable_held_s"] for r in results)
    held = sum(r["coverage"]["held_s"] for r in results)
    share = avoidable / held if held else None
    if len(results) < required or share is None:
        status = UNRESOLVED
    else:
        status = PASSED if share >= MIN_AVOIDABLE_SHARE else FAILED
    return {"status": status, "avoidable_share": share, "held_s": held, "scenarios": len(results)}


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_measured(outcomes: Sequence[Mapping[str, Any]], planned: Sequence[int]) -> bool:
    """Every planned SUMO seed exactly once, no other one, and on each the local and the TS1 savings."""
    seeds = [o.get("sumo_seed") for o in outcomes]
    return (len(seeds) == len(planned) > 0 and set(seeds) == set(planned)
            and all(_is_finite(o.get(name)) for o in outcomes for name in ("local", "ts1"))
            and not any(o["problem"] or local_problem(o) for o in outcomes))


def case_rows(results: Sequence[Mapping[str, Any]], outcome_name: str = "local",
              n_outcome_seeds: int = OUTCOME_SEEDS) -> List[Dict[str, Any]]:
    """One row per usable case: predictors, and the outcome ``y`` averaged over its SUMO seeds.

    ``saved`` has the outcome on every SUMO seed. A case is used only if all of its planned
    outcome seeds were measured, see ``_is_measured``. Otherwise it counts as unmeasured.
    """
    rows = []
    for result in results:
        planned = outcome_sumo_seeds(result["seed"], n_outcome_seeds)
        for case in result["cases"]:
            if not _is_measured(case["outcomes"], planned):
                continue
            saved = {o["sumo_seed"]: o.get(outcome_name) for o in case["outcomes"]}
            values = [saved[sumo_seed] for sumo_seed in planned]
            if all(map(_is_finite, values)):
                rows.append({"scenario": result["seed"], "kind": case["kind"], "booked": case["booked"],
                             "queue_length": case["queue_length"], "own_wait": case["own_wait"],
                             "strata": tuple(case["strata"]), "slot_prediction": case.get("slot_prediction"),
                             "saved": saved, "y": float(np.mean(values))})
    return rows


def switch_pairs(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Per scenario, what the high-charge switch saved more than the low-charge one (``y``).

    The two are compared on each SUMO seed, so both need the same ones. Only scenarios with
    both switches count, and only if their charges differ: otherwise there is no ranking that
    could be right or wrong.
    """
    by_kind: Dict[str, Dict[Any, Mapping[str, Any]]] = {kind: {} for kind in SWITCH_KINDS}
    for row in rows:
        if row["kind"] in by_kind:
            by_kind[row["kind"]][row["scenario"]] = row
    high, low = by_kind[SWITCH_HIGH], by_kind[SWITCH_LOW]
    pairs = []
    for s in sorted(set(high) & set(low)):
        saved, saved_low = high[s]["saved"], low[s]["saved"]
        if high[s]["booked"] > low[s]["booked"] and saved and set(saved) == set(saved_low):
            pairs.append({"scenario": s, "y": float(np.mean([saved[k] - saved_low[k] for k in sorted(saved)]))})
    return pairs


def evaluate_gate(results: Sequence[Mapping[str, Any]], coverage: Mapping[str, Any],
                  planned_scenarios: int = sum(GATE_QUOTAS.values()), blockers: Sequence[str] = (),
                  samples: int = BOOTSTRAP_SAMPLES, n_outcome_seeds: int = OUTCOME_SEEDS) -> Dict[str, Any]:
    """Gate G1-0. ``blockers`` are reasons why these data cannot decide, such as another demand.

    ``n_outcome_seeds`` is the planned number of SUMO seeds per case. It is not inferred from
    the results: replicates that are missing everywhere would then go unnoticed.

    PASSED needs every criterion. One FAILED criterion fails the gate, but only on complete
    data; otherwise it is UNRESOLVED. beta* exists only for a gate that passed.
    """
    rows = {name: case_rows(results, name, n_outcome_seeds) for name in (
        "local", "ts1", "ts2", "option_a", "bg_mean_delay", "local_same_feeder", "local_cross_feeder")}
    single = [row for row in rows["local"] if row["kind"] in SINGLE_KINDS]
    placebo = [row for row in single if row["kind"] == PLACEBO]
    switches = [row for row in rows["local"] if row["kind"] in SWITCH_KINDS]

    def boot(data, statistic, *fields):
        return cluster_bootstrap(data, statistic, fields, samples)

    def slope_of(data, predictor="booked"):
        return boot(data, _slope, predictor, "y")

    def within_slope(x, y, scenario):
        return _slope(_within(scenario, x), _within(scenario, y))

    slope = slope_of(single)
    within = boot(single, within_slope, "booked", "y", "scenario")
    placebo_mean = boot(placebo, lambda y: float(y.mean()), "y")
    high_mean = boot([r for r in single if r["kind"] == HIGH], lambda y: float(y.mean()), "y")
    pairs, ts1_pairs = switch_pairs(rows["local"]), switch_pairs(rows["ts1"])
    switch_gain = boot(pairs, lambda y: float(y.mean()), "y")
    switch_ts1 = boot(ts1_pairs, lambda y: float(y.mean()), "y")
    ts1 = slope_of([row for row in rows["ts1"] if row["kind"] in SINGLE_KINDS])
    advantages = {}
    if len({row["scenario"] for row in single}) >= 3:
        losses = {name: out_of_sample_losses(single, name) for name in ("booked", "queue_length", "own_wait")}
        for name in ("queue_length", "own_wait"):
            advantages[name] = boot(
                [{"scenario": s, "gain": losses[name][s] - losses["booked"][s]} for s in losses["booked"]],
                lambda gain: float(gain.mean()), "gain")

    criteria: Dict[str, str] = {}
    # (a) The booked charge predicts the local delay, with at least a quarter of its size.
    if slope.value is None:
        criteria["slope"] = UNRESOLVED
    elif slope.lower > 0 and slope.value >= MIN_SLOPE:
        criteria["slope"] = PASSED
    else:
        criteria["slope"] = FAILED if slope.upper < MIN_SLOPE else UNRESOLVED
    criteria["within_scenario_slope"] = _sign_verdict(within)
    # (b) An interval that is wider than the effect it should be compared with shows nothing.
    if placebo_mean.value is None or high_mean.value is None:
        criteria["placebo"] = UNRESOLVED
    elif not placebo_mean.lower <= 0 <= placebo_mean.upper:
        criteria["placebo"] = FAILED
    else:
        half_width = (placebo_mean.upper - placebo_mean.lower) / 2
        criteria["placebo"] = PASSED if half_width < high_mean.value else UNRESOLVED
    # (c) Better than both simple predictors on scenarios it was not fitted on.
    for name in ("queue_length", "own_wait"):
        criteria["beats_" + name] = _sign_verdict(advantages.get(name, Estimate(None, None, None, None)))
    # (d) It also ranks the two feasible route switches of a scenario. A correlation over all
    # switches would mostly compare scenarios, and can be high with every pair the wrong way round.
    criteria["switch_ranking"] = _sign_verdict(switch_gain)
    # Secondary outcome: the same sign in the whole network.
    if ts1.value is None or slope.value is None:
        criteria["ts1_sign"] = UNRESOLVED
    else:
        criteria["ts1_sign"] = PASSED if ts1.value * slope.value > 0 else FAILED
    if switch_ts1.value is None:
        criteria["switch_ts1_sign"] = UNRESOLVED
    else:
        criteria["switch_ts1_sign"] = PASSED if switch_ts1.value > 0 else FAILED
    # (e) Noise.
    precise = slope.standard_error is not None and slope.standard_error <= MAX_SLOPE_SE
    criteria["precision"] = PASSED if precise else UNRESOLVED

    scenarios = {r["seed"] for r in results}
    usable = Counter(row["kind"] for row in rows["local"])
    unmeasured = {kind: 1.0 - usable[kind] / planned_scenarios for kind in KINDS}
    unmeasured["switch_pair"] = 1.0 - len(pairs) / planned_scenarios
    reasons = list(blockers)
    if len(scenarios) != len(results) or len(scenarios) < planned_scenarios:
        reasons.append("{} of {} scenarios".format(len(scenarios), planned_scenarios))
    if not all(r["replay_identical"] for r in results):
        reasons.append("a base replay differs from its recording")
    reasons += ["{}: {:.0%} not measured".format(kind, share) for kind, share in unmeasured.items()
                if share > MAX_UNMEASURED_SHARE]
    if coverage["status"] != PASSED:
        reasons.append("coverage {}".format(coverage["status"]))

    if coverage["status"] == FAILED and not blockers:
        status = FAILED
    elif reasons:
        status = UNRESOLVED
    elif FAILED in criteria.values():
        status = FAILED
    else:
        status = UNRESOLVED if UNRESOLVED in criteria.values() else PASSED
    beta = max((b for b in BETAS if slope.value is not None and b <= slope.value), default=None)
    group = [row for row in rows["local"] if row["kind"] == GROUP]
    strata = sorted({name for row in single for name in row["strata"]})
    return {
        "status": status, "beta_star": beta if status == PASSED else None, "criteria": criteria,
        "reasons": reasons, "coverage": dict(coverage), "usable_cases": dict(usable), "unmeasured_share": unmeasured,
        "estimates": {name: estimate._asdict() for name, estimate in {
            "slope": slope, "within_scenario_slope": within, "placebo_mean": placebo_mean,
            "high_removal_mean": high_mean, "switch_gain": switch_gain, "switch_gain_ts1": switch_ts1,
            **{"loss_advantage_over_" + name: value for name, value in advantages.items()}}.items()},
        "secondary_slopes": {name: slope_of([r for r in rows[name] if r["kind"] in SINGLE_KINDS])._asdict()
                             for name in ("ts1", "ts2", "option_a", "bg_mean_delay",
                                          "local_same_feeder", "local_cross_feeder")},
        # Reported, but they do not decide.
        "slopes_by_stratum": {name: slope_of([r for r in single if name in r["strata"]])._asdict()
                              for name in strata},
        "switch_correlation": boot(switches, _correlation, "booked", "y")._asdict(),
        "switch_correlation_ts1": boot([r for r in rows["ts1"] if r["kind"] in SWITCH_KINDS],
                                       _correlation, "booked", "y")._asdict(),
        "group_slope_on_slot_model": slope_of(group, "slot_prediction")._asdict(),
    }


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def select_scenarios(net: str, seeds: Sequence[int], quotas: Mapping[str, int] = GATE_QUOTAS) -> List[int]:
    """The first seeds of every stratum, mixed in the order of the seeds."""
    from tools.stats_protocol import pattern2_classifier
    classify, left, chosen = pattern2_classifier(net), dict(quotas), []
    for seed in seeds:
        stratum = classify(seed).stratum
        if left.get(stratum, 0) > 0:
            left[stratum] -= 1
            chosen.append(seed)
    if any(left.values()):
        raise part_b_eval.PreflightError("Not enough scenarios, missing: {}".format(left))
    return chosen


def check_checkpoint(path: str, allow_other_digest: bool = False) -> Dict[str, Any]:
    """Only the archived P2_F1F2 policies may decide the gate.

    ``allow_other_digest`` is for unit tests, to reach the checks behind the digest. No
    command-line option and no other function sets it.
    """
    sha256 = sha256_file(path)  # Before loading it.
    if sha256 not in CHAMPION_SHA256 and not allow_other_digest:
        raise part_b_eval.PreflightError("{} is not a P2_F1F2 champion: unknown SHA-256 {}".format(path, sha256))
    from core.mappo import describe_checkpoint
    info = describe_checkpoint(path)
    training = info["training"] or {}
    found = {"sha256": info["sha256"], "interface_hash": info["interface_hash"], "actor_arch": info["actor_arch"],
             "reward_mode": training.get("reward_mode"), "run_name": training.get("run_name"),
             "train_seed": training.get("train_seed")}
    if (sha256 != info["sha256"] or found["interface_hash"] != CHAMPION_INTERFACE_HASH
            or found["actor_arch"] != "mlp" or found["reward_mode"] != "legacy"
            or found["run_name"] not in CHAMPION_RUN_NAMES
            or found["train_seed"] != CHAMPION_SHA256.get(sha256, found["train_seed"])):
        raise part_b_eval.PreflightError("{} is not a P2_F1F2 champion: {}".format(path, found))
    return {"path": path, **found}


def _run_worker(spec: ScenarioSpec, job_dir: Path, outcome_seeds: int) -> Dict[str, Any]:
    """One scenario in a fresh process: the SUMO backend can be chosen only once."""
    job_dir = part_b_eval.require_writable(job_dir)
    job = job_dir.parent / (job_dir.name + ".job.json")
    part_b_eval.write_text(job, json.dumps(
        {"spec": asdict(spec), "base_dir": str(job_dir), "outcome_seeds": outcome_seeds}))
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    done = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(job)],
                          cwd=REPO, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise ReplayError("Scenario {} failed:\n{}".format(spec.seed, done.stderr[-3000:]))
    return json.loads((job_dir / "result.json").read_text(encoding="utf-8"))


@_canonical_output_root()
def _worker(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    base_dir = part_b_eval.require_writable(job["base_dir"])
    part_b_eval.require_writable(base_dir / "result.json")
    result = run_scenario_job(ScenarioSpec(**job["spec"]), base_dir, job["outcome_seeds"])
    part_b_eval.write_text(base_dir / "result.json", json.dumps(result))
    return 0


def _run_all(specs: Sequence[ScenarioSpec], stage_dir: Path, outcome_seeds: int, workers: int) -> List[Dict[str, Any]]:
    part_b_eval.require_writable(stage_dir).mkdir()
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(_run_worker, spec, stage_dir / "s{}".format(spec.seed), outcome_seeds) for spec in specs]
        try:
            return [job.result() for job in jobs]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gate G1-0: does the queue charge predict real delay?")
    parser.add_argument("--output-dir", help="New directory inside runs_part_b/.")
    parser.add_argument("--checkpoint", default=CHAMPION)
    parser.add_argument("--net", default=FIXED_NET)
    parser.add_argument("--seeds", nargs="+", default=[GATE_SEEDS],
                        help="Pool of scenario seeds. The gate takes the first of every stratum (20 M, 14 L_2f, 6 L_1f).")
    parser.add_argument("--all-seeds", action="store_true",
                        help="Use every seed as given. For smoke tests: the gate is then UNRESOLVED.")
    parser.add_argument("--outcome-seeds", type=int, default=OUTCOME_SEEDS, choices=(1, 3, 6, 10),
                        help="SUMO seeds per case. If the slope is too noisy, use more in a new directory.")
    parser.add_argument("--coverage-only", action="store_true", help="Stop after the coverage check.")
    parser.add_argument("--workers", type=int, default=6)
    for name, value in GATE_DEMAND.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _worker(args.worker)
    if not args.output_dir:
        build_parser().error("--output-dir is required")
    seeds = part_b_eval.parse_seeds(args.seeds)
    refuse_test_seeds(seeds, "part_b_replay.py")
    part_b_eval.require_workers(args.workers)
    output_dir = part_b_eval.require_new_output_dir(args.output_dir)
    net, checkpoint = (os.path.relpath(os.path.abspath(p), REPO) for p in (args.net, args.checkpoint))
    os.chdir(REPO)
    net_sha256 = sha256_file(net)
    part_b_eval.require_fixed_net(net_sha256)
    champion = check_checkpoint(checkpoint)
    chosen = list(seeds) if args.all_seeds else select_scenarios(net, seeds)
    demand = {name: getattr(args, name) for name in GATE_DEMAND}
    blockers = []
    if args.all_seeds or tuple(seeds) != part_b_eval.parse_seeds([GATE_SEEDS]):
        blockers.append("not the scenarios of the gate")
    if demand != GATE_DEMAND:
        blockers.append("not the demand of the gate")
    if args.outcome_seeds < 3:
        blockers.append("fewer than 3 outcome seeds")
    specs = [ScenarioSpec(seed, checkpoint=checkpoint, net=net, **demand) for seed in chosen]

    with part_b_eval.worker_environment():
        part_b_eval.require_writable(output_dir).mkdir(parents=True)
        part_b_eval.write_text(output_dir / "plan.json", json.dumps({
            "version": 1, "gate": "G1-0", "scenarios": chosen, "demand": demand, "checkpoint": champion,
            "net": {"path": net, "sha256": net_sha256}, "outcome_seeds": args.outcome_seeds, "blockers": blockers,
            "sumo_seeds": {str(s): {"selection": selection_sumo_seed(s),
                                    "outcome": outcome_sumo_seeds(s, args.outcome_seeds)} for s in chosen},
            "code_sha256": {name: sha256_file(REPO / name) for name in (
                "core/externality.py", "core/trip_ledger.py", "tools/part_b_replay.py")},
            "thresholds": {"min_avoidable_share": MIN_AVOIDABLE_SHARE, "min_slope": MIN_SLOPE,
                           "max_slope_se": MAX_SLOPE_SE, "max_unmeasured_share": MAX_UNMEASURED_SHARE,
                           "max_unmatched_share": MAX_UNMATCHED_SHARE,
                           "max_missed_switch_share": MAX_MISSED_SWITCH_SHARE, "group_size": GROUP_SIZE,
                           "group_window_s": GROUP_WINDOW_S}}, indent=1))
        coverage = coverage_verdict(
            _run_all(specs[:COVERAGE_SCENARIOS], output_dir / "coverage", 0, args.workers))
        if args.coverage_only:
            report: Dict[str, Any] = {"status": UNRESOLVED, "reasons": ["coverage only"], "coverage": coverage}
        elif coverage["status"] == FAILED:
            report = {"status": UNRESOLVED if blockers else FAILED, "coverage": coverage,
                      "reasons": [*blockers, "avoidable receivers hold too little of the held time"]}
        else:
            results = _run_all(specs, output_dir / "cases", args.outcome_seeds, args.workers)
            report = evaluate_gate(results, coverage, blockers=blockers, n_outcome_seeds=args.outcome_seeds)
        part_b_eval.write_text(output_dir / "gate_report.json", json.dumps(report, indent=1))
    print("G1-0: {}  coverage {} ({})".format(
        report["status"], coverage["status"], coverage["avoidable_share"]))
    for reason in report.get("reasons", ()):
        print("  " + reason)
    for name, verdict in report.get("criteria", {}).items():
        print("  {:24s} {}".format(name, verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
