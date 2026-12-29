"""The one simulation runner of the multi-map study (Phase 1 Plan v3, stage MM-0). SUMO 1.27.0.

    export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 SUMO_HOME=$PWD/.venv/lib/python3.14/site-packages/sumo
    python tools/multimap_runner.py --verify-inventory
    python tools/multimap_runner.py --toy-roundtrip --output-dir runs_multimap/mm0_toy_roundtrip

It wraps ``StrSumo``, ``TripLedger`` and ``eval_suite.build_controller`` without changing them, and
gives every arm the same SUMO options: collisions are also checked inside junctions, and warnings stay
on. Earlier evaluations on NYC ran without both, so their numbers are not comparable with these.

Importing this module does not import TraCI: the backend is chosen inside the process that simulates.
Use ``run_in_subprocess`` unless you are a fresh process. The fixed-route controllers subclass
``RouteController``, which imports TraCI, so they are only defined when they are first used.
"""

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

sys.dont_write_bytecode = True  # Before the imports below: some .pyc files are tracked by git.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import multimap_provenance as mp  # noqa: E402
from tools.multimap_protocol import (  # noqa: E402
    BUNDLE_ARMS, FIXED_NYC_NET_SHA256, MAX_WORKERS, MULTIMAP_ROOT, MultimapRunKey, canonical_sha256,
    guard_seeds, is_integer, require_numbers, run_key_of, validate_multimap_seed_registry)

SUMO_VERSION = "1.27.0"
HARD_BRAKING_MPS2 = 4.6  # Just above the 4.5 m/s2 that a vehicle uses without an emergency.
REPLAY_ARM = mp.REPLAY_ARM
ARMS = ("A0t", "A3", "A4-G2", "A4*", *mp.LEARNED_ARMS, *mp.FIXED_ROUTE_ARMS)
P2_CHECKPOINT = "runs_deliverable_new_NYC/train/93ed94a7/P2_F1F2_confirm/seed201/policy.best.pt"
T3_CHECKPOINT = "runs_part_b/train/93ed94a7/T3_MIX_V1/seed101/policy.best.pt"
TOY_NET = "configurations/maps/simple_grid1.net.xml"
TOY_SEEDS = (101200, 101201)


# --------------------------------------------------------------------------
# Settings of a run
# --------------------------------------------------------------------------
def repo_path(path) -> str:
    """Absolute path. Relative ones start at the repository."""
    return os.path.abspath(os.path.join(REPO, path))


@dataclass(frozen=True)
class MultimapRunSpec:
    """All settings of one run. ``A4*-F1F2`` is accepted for arm ``A4*`` with finalist ``F1F2``."""

    arm: str
    scenario_seed: int
    net: str
    pattern: int
    controlled: int
    background: int
    spawn_interval: float
    horizon: int = 4000
    sumo_replicate: int = 0
    policy_seed: int = 0
    finalist: str = "F1F2"  # F2/F3 rules of A4* and L*. Other arms ignore it.
    checkpoint: Optional[str] = None  # L* only.
    include_signal_delay: bool = False  # Live ETA of A3, A4-G2 and A4*. For L*, that of the checkpoint.
    time_to_teleport: int = 300  # -1: no teleports.
    backend: str = "libsumo"
    purpose: str = "toy_roundtrip"
    map_key: Optional[str] = None
    stage: str = "mm0"
    load_cell: str = "toy"
    variant_id: str = "primary"
    replay_source: Optional[str] = None  # FR-replay only: as stored in the replay file.
    replay_routes_path: Optional[str] = None
    allow_net_mismatch: bool = True  # Zero-shot: the policy was trained on another net.

    def __post_init__(self):
        from core.route_authority import rules_for_bundle
        require_numbers(vars(self))
        if self.arm.startswith("A4*-"):
            object.__setattr__(self, "finalist", self.arm[len("A4*-"):])
            object.__setattr__(self, "arm", "A4*")
        if self.arm not in ARMS:
            raise ValueError("Unknown arm {!r}, expected one of {}".format(self.arm, ", ".join(ARMS)))
        if self.arm in BUNDLE_ARMS:
            rules_for_bundle(self.finalist)  # Rejects an unknown bundle.
        for name, needed in (("checkpoint", self.arm in mp.LEARNED_ARMS),
                             ("replay_source", self.arm == REPLAY_ARM), ("replay_routes_path", self.arm == REPLAY_ARM)):
            if bool(getattr(self, name)) != needed:
                raise ValueError("Arm {} {} {}".format(self.arm, "needs" if needed else "must not have", name))
        if self.include_signal_delay and self.arm not in (*mp.LIVE_ETA_ARMS, *mp.LEARNED_ARMS):
            raise ValueError("Arm {} has no live ETA, so include_signal_delay has no meaning".format(self.arm))
        if self.time_to_teleport <= 0 and self.time_to_teleport != -1:
            raise ValueError("time_to_teleport must be positive, or -1 to turn teleports off")
        if self.pattern not in (1, 2, 3) or self.controlled < 1 or self.background < 0 or self.horizon < 1:
            raise ValueError("pattern, controlled, background or horizon is out of range")
        if not (math.isfinite(self.spawn_interval) and self.spawn_interval > 0) or self.sumo_replicate < 0:
            raise ValueError("spawn_interval or sumo_replicate is out of range")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MultimapRunSpec":
        unknown = sorted(set(payload) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError("Unknown run settings: {}".format(unknown))
        return cls(**payload)

    def expected(self) -> Dict[str, Any]:
        """What ``validate_multimap_run`` compares a run with. Reads the hashes of the files as they are now."""
        from core.provenance import sha256_file
        return dict(
            self.to_dict(), net_sha256=sha256_file(repo_path(self.net)),
            checkpoint_sha256=sha256_file(repo_path(self.checkpoint)) if self.checkpoint else None,
            replay_sha256=sha256_file(repo_path(self.replay_routes_path)) if self.replay_routes_path else None)

    def run_key(self) -> MultimapRunKey:
        return run_key_of(self.expected())


# --------------------------------------------------------------------------
# Fixed-route controllers
# --------------------------------------------------------------------------
class _FixedRouteControllers(NamedTuple):
    FixedRouteLengthController: type
    FixedRouteTimeController: type
    FixedRouteReplayController: type


@lru_cache(maxsize=1)
def fixed_route_controllers() -> _FixedRouteControllers:
    """The three classes. Call it after the backend was chosen: ``RouteController`` imports TraCI."""
    from controller.DijkstraController import DijkstraPolicy
    from controller.RouteController import RouteController

    class FixedRoute(RouteController):
        requires_full_routes = True

        def __init__(self, connection_info):
            super().__init__(connection_info)
            self.metrics: Counter = Counter()

        def on_route_apply_result(self, vehicle_id, requested_route, accepted, actual_route=None):
            self.metrics["routes_installed" if accepted else "routes_rejected"] += 1

        def get_runtime_metrics(self):
            return dict(sorted(self.metrics.items()))

    class FixedRouteLengthController(FixedRoute):
        """FR-len: vehicles keep their initial route, the shortest one by length."""

        def make_decisions(self, vehicles, connection_info):
            return {}

    class FixedRouteTimeController(FixedRoute):
        """FR-time: the fastest free-flow route, given once when a vehicle is first seen."""

        def __init__(self, connection_info, net):
            super().__init__(connection_info)
            self.router = DijkstraPolicy(connection_info, weight_mode="freeflow_time", explicit_route=True, net=net)
            self._seen = set()

        def make_decisions(self, vehicles, connection_info):
            new = [v for v in vehicles if v.vehicle_id not in self._seen]
            self._seen.update(v.vehicle_id for v in new)
            return self.router.make_decisions(new, connection_info) if new else {}

    class FixedRouteReplayController(FixedRoute):
        """FR-replay: the accepted route commands of an earlier run, from ``build_replay``.

        Mode "recorded_steps" repeats every command at its time, with commands that changed nothing.
        Mode "departure" gives each vehicle its final route when it is first seen. A vehicle that is
        not on the recorded route is left alone and counted in ``replay_misses``.
        """

        def __init__(self, connection_info, replay: Mapping[str, Any], traci_module):
            super().__init__(connection_info)
            self.traci = traci_module
            self.mode = replay["mode"]
            self._by_time: Dict[float, List[Tuple[str, List[str]]]] = {}
            self._at_departure: Dict[str, List[str]] = {}
            for command in replay["commands"]:
                if self.mode == "departure":
                    self._at_departure[command["vehicle_id"]] = command["route"]
                else:
                    self._by_time.setdefault(float(command["time"]), []).append(
                        (command["vehicle_id"], command["route"]))

        def make_decisions(self, vehicles, connection_info):
            if self.mode == "departure":
                due = [(v.vehicle_id, self._at_departure.pop(v.vehicle_id))
                       for v in vehicles if v.vehicle_id in self._at_departure]
            else:
                due = self._by_time.pop(float(self.traci.simulation.getTime()), [])
            present = set(self.traci.vehicle.getIDList()) if due else set()
            decisions = {}
            for vehicle_id, route in due:
                edge = self.traci.vehicle.getRoadID(vehicle_id) if vehicle_id in present else None
                if edge in route:
                    decisions[vehicle_id] = route[route.index(edge):]
                else:
                    self.metrics["replay_misses"] += 1
            return decisions

    return _FixedRouteControllers(FixedRouteLengthController, FixedRouteTimeController, FixedRouteReplayController)


def __getattr__(name):
    if name in _FixedRouteControllers._fields:
        return getattr(fixed_route_controllers(), name)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))


# --------------------------------------------------------------------------
# Replay files
# --------------------------------------------------------------------------
REPLAY_MODES = mp.REPLAY_MODES


def build_replay(run_dir, mode: str = "recorded_steps") -> Dict[str, Any]:
    """The accepted route commands of a finished run, for ``FR-replay``.

    Lane changes that an F3 bundle asked for are not in the journal, so its runs are not reproduced
    exactly. SUMO keeps the edges already driven in front of an installed route, so the last installed
    route of a vehicle is its whole route.
    """
    if mode not in REPLAY_MODES:
        raise ValueError("mode must be one of {}, got {!r}".format(REPLAY_MODES, mode))
    result = json.loads((Path(run_dir) / mp.RESULT).read_text(encoding="utf-8"))
    commands, whole = [], {}
    for event in mp.read_events(run_dir):
        if event["kind"] != "route_installed":
            continue
        requested, installed = event["data"]["requested"], event["data"]["installed"]
        if installed[-len(requested):] == requested:
            commands.append({"time": event["time"], "vehicle_id": event["vehicle_id"], "route": requested})
            whole[event["vehicle_id"]] = {"time": event["time"], "vehicle_id": event["vehicle_id"], "route": installed}
    commands = commands if mode == "recorded_steps" else list(whole.values())
    return {"version": 1, "mode": mode, "replay_source": "{}:{}".format(result["run_id"], mode),
            "net_sha256": result["net_sha256"], "manifest_sha256": result["manifest_sha256"],
            "scenario_seed": result["scenario_seed"], "sumo_replicate": result["sumo_replicate"],
            "source_trajectory_hash": result["trajectory_hash"],
            "commands_sha256": canonical_sha256(commands), "commands": commands}


def save_replay(run_dir, path, mode: str = "recorded_steps", output_root=MULTIMAP_ROOT) -> Dict[str, Any]:
    replay = build_replay(run_dir, mode)
    path = mp.require_inside_multimap_root(path, output_root)
    if path.exists():
        raise FileExistsError(str(path))
    mp.write_atomic(path, json.dumps(replay).encode("utf-8"), output_root)
    return replay


def load_replay(spec: MultimapRunSpec, net_sha256: str) -> Tuple[Dict[str, Any], str]:
    """The replay of a run and the SHA-256 of the bytes it was read from.

    Raises if it was recorded on another net or scenario, or if its mode or commands were changed.
    """
    from core.provenance import sha256_file
    path = repo_path(spec.replay_routes_path)
    digest = sha256_file(path)
    replay = mp.validate_replay_file(  # Reads the file again, and refuses other bytes than those hashed here.
        path, expected_replay_sha256=digest, replay_source=spec.replay_source, net_sha256=net_sha256,
        scenario_seed=spec.scenario_seed, sumo_replicate=spec.sumo_replicate)
    return replay, digest


# --------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------
def tls_conflict_pairs(net) -> Dict[str, Tuple[Tuple[int, int], ...]]:
    """Traffic light -> pairs of its signal indices whose links are foes in the junction's matrix.

    Links from one lane never conflict. A pair with twice the same index is one signal for two foes.
    """
    pairs: Dict[str, set] = {}
    for node in net.getNodes():
        if not node.hasFoes():
            continue
        links = [(c.getTLSID(), c.getTLLinkIndex(), node.getLinkIndex(c), c.getFromLane().getID())
                 for c in node.getConnections() if c.getTLSID() and c.getTLLinkIndex() >= 0]
        links = [link for link in links if link[2] >= 0]
        for i, (tls, signal, index, lane) in enumerate(links):
            for other_tls, other_signal, other_index, other_lane in links[i + 1:]:
                if tls == other_tls and lane != other_lane and (
                        node.areFoes(index, other_index) or node.areFoes(other_index, index)):
                    pairs.setdefault(tls, set()).add(tuple(sorted((signal, other_signal))))
    return {tls: tuple(sorted(found)) for tls, found in sorted(pairs.items())}


class MonitoredController:
    """Wrap a controller and log what happens, without changing its decisions.

    * ``step_hard_braking_events``: a vehicle lost more than 4.6 m/s per second in one step. Steps next to a
      teleport do not count, because the vehicle was moved.
    * ``live_conflicting_greens``: steps times pairs of foes that both had a protected green ("G").
      Pairs with a yielding green ("g") are counted apart, because the yielding link has to wait.
    * ``route_change_log``: every route command that differs from the rest of the vehicle's route.
    """

    def __init__(self, controller, traci_module, conflict_pairs: Mapping[str, Sequence[Tuple[int, int]]]):
        self.controller = controller
        self.traci = traci_module
        self.conflict_pairs = conflict_pairs
        self.step_hard_braking_events: List[Dict[str, Any]] = []
        self.route_change_log: List[Dict[str, Any]] = []
        self.identical_reinstalls = 0
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._speeds: Dict[str, float] = {}
        self._signal_steps: Counter = Counter()  # (traffic light, state) -> steps.
        self._step_length = 1.0

    def __getattr__(self, name):  # Everything else, and whether it exists, is up to the controller.
        if name == "controller":
            raise AttributeError(name)
        return getattr(self.controller, name)

    # -- StrSumo interface ---------------------------------------------------
    def make_decisions(self, vehicles, connection_info):
        decisions = self.controller.make_decisions(vehicles, connection_info)
        now, self._pending = float(self.traci.simulation.getTime()), {}
        present = set(self.traci.vehicle.getIDList()) if decisions else set()
        for vehicle_id, route in decisions.items():
            current = None
            if vehicle_id in present:
                whole = self.traci.vehicle.getRoute(vehicle_id)
                current = list(whole[max(self.traci.vehicle.getRouteIndex(vehicle_id), 0):])
            new = list(route) if isinstance(route, (list, tuple)) else [route]
            if new == current:
                self.identical_reinstalls += 1
                continue
            entry = {"time": now, "vehicle_id": vehicle_id, "old_route": current, "new_route": new, "accepted": False}
            self.route_change_log.append(entry)
            self._pending[vehicle_id] = entry
        return decisions

    def on_route_apply_result(self, vehicle_id, requested_route, accepted, actual_route=None):
        if vehicle_id in self._pending:
            self._pending.pop(vehicle_id)["accepted"] = bool(accepted)
        report = getattr(self.controller, "on_route_apply_result", None)
        if report is not None:
            report(vehicle_id, requested_route, accepted, actual_route)

    # -- after every step ----------------------------------------------------
    def install(self) -> "MonitoredController":
        """Observe after each simulation step, until the connection is closed."""
        monitor = self
        self._step_length = float(self.traci.simulation.getDeltaT())

        class Listener(self.traci.StepListener):
            def step(self, t=0):
                monitor.observe_step()
                return True  # Keep listening.

        if self.traci.addStepListener(Listener()) is None:
            raise RuntimeError("The step monitor could not be installed")
        return self

    def observe_step(self) -> None:
        simulation, vehicle = self.traci.simulation, self.traci.vehicle
        moved = {*simulation.getStartingTeleportIDList(), *simulation.getEndingTeleportIDList()}
        now, speeds = float(simulation.getTime()), {}
        for vehicle_id in sorted(vehicle.getIDList()):  # Without the vehicles that are teleporting.
            speeds[vehicle_id] = speed = float(vehicle.getSpeed(vehicle_id))
            before = self._speeds.get(vehicle_id)
            if before is None or vehicle_id in moved:
                continue
            deceleration = (before - speed) / self._step_length
            if deceleration > HARD_BRAKING_MPS2:
                self.step_hard_braking_events.append({
                    "time": now, "vehicle_id": vehicle_id, "deceleration": deceleration, "speed_before": before,
                    "speed_after": speed, "lane": vehicle.getLaneID(vehicle_id),
                    "lane_position": float(vehicle.getLanePosition(vehicle_id))})
        self._speeds = speeds
        for tls in self.conflict_pairs:
            self._signal_steps[tls, self.traci.trafficlight.getRedYellowGreenState(tls)] += 1

    # -- results -------------------------------------------------------------
    def conflicting_greens(self) -> Dict[str, Any]:
        protected, yielding, states = 0, 0, []
        for (tls, state), steps in sorted(self._signal_steps.items()):
            green = [(i, j) for i, j in self.conflict_pairs[tls] if state[i] in "Gg" and state[j] in "Gg"]
            both = [(i, j) for i, j in green if state[i] == state[j] == "G"]
            protected += steps * len(both)
            yielding += steps * (len(green) - len(both))
            if both:
                states.append({"tls": tls, "state": state, "steps": steps, "pairs": both})
        return {"count": protected, "yielding_count": yielding, "states": states}

    def to_dict(self) -> Dict[str, Any]:
        return {"step_hard_braking_events": self.step_hard_braking_events, "live_conflicting_greens": self.conflicting_greens(),
                "route_change_log": self.route_change_log, "identical_reinstalls": self.identical_reinstalls}


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
@contextlib.contextmanager
def _environment(settings: Mapping[str, str]):
    old = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _check_net_purpose(spec: MultimapRunSpec, net_sha256: str) -> None:
    """The reference runs on NYC need Fixed NYC, and the blocks of a new map must not be spent on it."""
    is_nyc = net_sha256 == FIXED_NYC_NET_SHA256
    if (spec.purpose == "nyc_gate_ref") != is_nyc and (spec.map_key is not None or spec.purpose == "nyc_gate_ref"):
        raise ValueError("Purpose {} on {} does not fit the net {}".format(spec.purpose, spec.map_key, spec.net))


def _describe_policy(spec: MultimapRunSpec, net_path: str) -> Optional[Dict[str, Any]]:
    if spec.arm not in mp.LEARNED_ARMS:
        return None
    policy = mp.describe_multimap_checkpoint(repo_path(spec.checkpoint), net_path)
    problems = mp.promotion_problems(policy)
    if problems:
        raise mp.MultimapValidationError(problems)
    if not spec.allow_net_mismatch and policy["training_net_sha256"] != policy["eval_net_sha256"]:
        raise mp.MultimapValidationError("{} was trained on another net".format(spec.checkpoint))
    if policy["include_signal_delay"] != spec.include_signal_delay:
        raise mp.MultimapValidationError("{} has include_signal_delay={}".format(
            spec.checkpoint, policy["include_signal_delay"]))
    return policy


def _check_embeddings(controller, policy: Mapping[str, Any]) -> None:
    """The live policy reads the saved vectors on old edges and the ID-derived ones on new edges."""
    table = mp.expected_embedding_table(
        policy["saved_edge_embeddings"], policy["eval_passenger_edges"], policy["edge_embedding_dim"])
    if dict(controller.run_config.interface.edge_embeddings) != table:
        raise mp.MultimapValidationError("The edge embeddings of the running policy are not the expected ones")


def execute_multimap_run(spec: MultimapRunSpec, run_dir, output_root=MULTIMAP_ROOT) -> Dict[str, Any]:
    """Simulate one run in this process and write everything into the new directory ``run_dir``.

    Returns the content of ``result.json``. Nothing is written if the seed, the settings or the paths are
    not allowed. If the ledger does not reconcile, the result has ``problems`` and no costs.
    """
    guard_seeds([spec.scenario_seed], spec.purpose, spec.map_key)
    run_dir = mp.require_inside_multimap_root(run_dir, output_root)
    if os.path.lexists(run_dir):
        raise FileExistsError("{} exists already. Results are never overwritten.".format(run_dir))
    from core.provenance import sha256_file
    net_path = repo_path(spec.net)
    net_sha256 = sha256_file(net_path)
    _check_net_purpose(spec, net_sha256)
    # MAPPOController reads ./configurations when it is imported.
    with _environment(mp.multimap_worker_env(output_root)), contextlib.chdir(REPO):
        return _execute(spec, run_dir, Path(output_root), net_path, net_sha256)


def _execute(spec: MultimapRunSpec, run_dir: Path, output_root: Path, net_path: str, net_sha256: str) -> Dict[str, Any]:
    from core.provenance import (
        DEFAULT_EFFECTIVE_OPTIONS, RunProvenance, TrajectoryHasher, create_isolated_run_dir, derive_stream_seed,
        query_effective_options, resolve_traci_backend, run_artifact_paths, seed_all_rngs, sha256_file, sumo_version,
        trip_ledger_sha256)
    started = time.perf_counter()
    traci = resolve_traci_backend(spec.backend, install=True)  # Before anything imports TraCI.
    import sumolib

    import eval_suite
    from core.STR_SUMO import StrSumo, build_runtime_sumocfg
    from core.Util import ConnectionInfo
    from core.demand_manifest import build_stratum_map, depart_defaults_hash, load_net, route_hashes
    from core.run_config import EvalProtocolConfig
    from core.target_vehicles_generation_protocols import target_vehicles_generator
    from core.trip_ledger import LedgerIntegrityError, TripLedger, sumo_output_args

    ledger_sha256 = trip_ledger_sha256()  # Now, while the file is the code that was just imported.
    policy = _describe_policy(spec, net_path)
    replay, replay_sha256 = load_replay(spec, net_sha256) if spec.arm == REPLAY_ARM else (None, None)
    binary = sumolib.checkBinary("sumo")
    version = sumo_version(binary)
    if SUMO_VERSION not in version.split():
        raise RuntimeError("The study needs SUMO {}, found {!r}".format(SUMO_VERSION, version))
    net = load_net(net_path)

    def contained(*paths):
        for path in paths:
            mp.require_inside_multimap_root(path, output_root)

    # -- demand
    contained(run_dir)
    create_isolated_run_dir(run_dir.parent, run_dir.name)
    paths = run_artifact_paths(run_dir)
    own_outputs = [run_dir / name for name in (mp.COLLISIONS, mp.MONITOR, mp.RESULT)]
    contained(*paths.values(), *own_outputs)
    generated = target_vehicles_generator(net_path).generate_vehicles(
        spec.controlled, spec.background, spec.pattern, None, net_path, spawn_interval=spec.spawn_interval,
        seed=spec.scenario_seed, run_dir=str(run_dir), full_initial_route=True, exclude_same_edge=True,
        avoid_double_sampling=True, return_manifest=True, stratum_map=build_stratum_map(net))
    if generated is None:
        raise RuntimeError("Demand generation failed for seed {}".format(spec.scenario_seed))
    vehicle_list, manifest = generated
    vehicles = {str(v.vehicle_id): v for v in vehicle_list}
    if replay is not None and replay["manifest_sha256"] != manifest.manifest_hash():
        raise ValueError("The replay was recorded with other demand")
    demand_hashes = route_hashes(paths["routes"], {vid: v.deadline for vid, v in vehicles.items()})

    # -- controller
    sumo_seed = derive_stream_seed(spec.scenario_seed, "sumo:{}".format(spec.sumo_replicate))
    policy_seed = derive_stream_seed(spec.policy_seed, "policy:{}".format(spec.scenario_seed))
    seeds = dict(seed_all_rngs(policy_seed), scenario=spec.scenario_seed, sumo=sumo_seed, policy=spec.policy_seed)
    connection_info = ConnectionInfo(net_path)
    if spec.arm in mp.FIXED_ROUTE_ARMS:
        arm = eval_suite.ArmSpec(spec.arm, "Fixed route", "fixed-route")
        classes, rules = fixed_route_controllers(), None
        controller = {
            "FR-len": lambda: classes.FixedRouteLengthController(connection_info),
            "FR-time": lambda: classes.FixedRouteTimeController(connection_info, net),
            REPLAY_ARM: lambda: classes.FixedRouteReplayController(connection_info, replay, traci)}[spec.arm]()
    else:
        arm = eval_suite.get_arm(spec.arm)
        rules = asdict(eval_suite.arm_rules(arm, spec.finalist))
        controller = eval_suite.build_controller(
            arm, connection_info, net, vehicles, net_path, None, policy_seed, spec.finalist,
            repo_path(spec.checkpoint) if spec.checkpoint else None, spec.include_signal_delay)
    layers = controller.effective_run_config().protocol if policy else None
    protocol = EvalProtocolConfig(
        horizon=spec.horizon, detour_throttle=bool(layers and layers.detour_throttle),
        route_reservations=bool(layers and layers.route_reservations), time_to_teleport=spec.time_to_teleport,
        backend=spec.backend, net_sha256=net_sha256)
    config = eval_suite.effective_run_config(arm, spec, controller, protocol)
    if policy:
        _check_embeddings(controller, policy)

    # -- simulation
    monitor = MonitoredController(controller, traci, tls_conflict_pairs(net))
    contained(*paths.values(), *own_outputs)
    command = [
        binary, "-c", build_runtime_sumocfg(eval_suite.SUMOCFG, True, paths["sumocfg"], paths["routes"]),
        "--net-file", net_path, *mp.unified_sumo_options(run_dir), "--seed", str(sumo_seed),
        *protocol.sumo_args(), *sumo_output_args(run_dir)]
    ledger, hasher = TripLedger(manifest, spec.horizon), TrajectoryHasher()
    simulation = StrSumo(
        monitor, connection_info, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
        max_steps=spec.horizon, trajectory_hasher=hasher, explicit_route_only=arm.matched)
    traci.start(command)
    try:
        library = traci.getVersion()[1]
        if SUMO_VERSION not in library.split():
            raise RuntimeError("The study needs SUMO {}, {} is {!r}".format(SUMO_VERSION, spec.backend, library))
        options = query_effective_options(
            traci, (*DEFAULT_EFFECTIVE_OPTIONS, *mp.AUDITED_EFFECTIVE_OPTIONS, "emergencydecel.warning-threshold"))
        demand_hashes["depart_defaults_sha256"] = depart_defaults_hash(options)
        monitor.install()
        simulation.run(verbose=False, print_runtime_summary=False)
    finally:
        traci.close()  # Also writes the end of tripinfo and of the collisions.
    contained(*paths.values(), *own_outputs)
    ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
    ledger.save(paths["ledger"])
    ledger.journal.save(paths["journal"])
    observed = monitor.to_dict()
    (run_dir / mp.MONITOR).write_text(json.dumps(observed), encoding="utf-8")

    # -- records
    hashes = {"net_sha256": net_sha256, "checkpoint_sha256": policy["checkpoint_sha256"] if policy else None,
              "replay_sha256": replay_sha256}
    key = run_key_of({**spec.to_dict(), **hashes})
    shared = {
        "spec": spec.to_dict(), "multimap_run_key": key.to_dict(), "run_id": key.run_id(), "rules": rules,
        "manifest_sha256": manifest.manifest_hash(), "interface_hash": config.interface_hash(),
        "edge_embeddings_sha256": mp.edge_embeddings_sha256(config.interface.edge_embeddings),
        "collision_count": mp.count_collisions(run_dir / mp.COLLISIONS),
        "hard_braking_count": len(observed["step_hard_braking_events"]),
        "live_conflicting_greens": observed["live_conflicting_greens"]["count"],
        "route_change_log_summary": mp.summarize_route_changes(
            observed["route_change_log"], observed["identical_reinstalls"]),
        **demand_hashes}
    learned = {name: policy[name] for name in (
        "checkpoint_sha256", "saved_interface_hash", "expected_runtime_interface_hash", "training_net_sha256",
        "recipe_hash", "recipe_identity", "completion_sha256", "train_seed")} if policy else {}
    files = {"net": net_path, "routes": paths["routes"], "sumocfg": paths["sumocfg"],
             "checkpoint": repo_path(spec.checkpoint) if spec.checkpoint else None,
             "replay": repo_path(spec.replay_routes_path) if spec.replay_routes_path else None}
    provenance = RunProvenance.build(
        traci, version, command, options, files=files, run_config=config, seeds=seeds,
        device=str(getattr(controller, "device", "cpu")), trajectory_hasher=hasher, ledger_sha256=ledger_sha256,
        extra=dict(shared, **learned, runner_sha256=sha256_file(__file__), run_config={
            "interface": {k: v for k, v in config.interface.to_dict().items() if k != "edge_embeddings"},
            "protocol": config.protocol.to_dict()}))
    provenance.save(paths["provenance"])
    if provenance.file_hashes["net"] != net_sha256:
        raise RuntimeError("{} changed during the run".format(net_path))
    if provenance.file_hashes["replay"] != replay_sha256:
        raise RuntimeError("{} changed during the run".format(spec.replay_routes_path))

    result = dict(
        shared, **hashes, arm=spec.arm, scenario_seed=spec.scenario_seed, sumo_replicate=spec.sumo_replicate,
        train_seed=policy["train_seed"] if policy else None,
        completion_sha256=policy["completion_sha256"] if policy else None, stratum=manifest.scenario_stratum,
        trajectory_hash=hasher.trajectory_hash(), event_hash=hasher.event_hash(), final_time=ledger.finalized_at,
        trip_ledger_sha256=ledger_sha256)
    try:
        ledger.require_integrity()
    except LedgerIntegrityError as error:  # No costs: none could be trusted.
        result["problems"] = list(error.problems)
    else:
        summary = ledger.summary()
        result.update(ledger.endpoints())  # Option A, TS1, TS2 and the guardrails.
        result.update(
            controlled_outcomes=summary["controlled"]["outcomes"], anomalies=summary["anomalies"],
            teleport_reasons=summary["controlled"]["teleport_reasons"],
            route_failures=len(ledger.journal.of_kind("route_failed")),
            controller_metrics=eval_suite._json_numbers(controller.get_runtime_metrics())
            if hasattr(controller, "get_runtime_metrics") else {})
    result["wall_seconds"] = time.perf_counter() - started
    # Last: a run without it is incomplete.
    mp.write_atomic(run_dir / mp.RESULT, json.dumps(result).encode("utf-8"), output_root)
    return result


# --------------------------------------------------------------------------
# Many runs
# --------------------------------------------------------------------------
def run_in_subprocess(spec: MultimapRunSpec, run_dir, output_root=MULTIMAP_ROOT,
                      timeout: Optional[float] = None) -> Dict[str, Any]:
    """``execute_multimap_run`` in a fresh process. Its output goes to ``<run_dir>.worker.log``."""
    guard_seeds([spec.scenario_seed], spec.purpose, spec.map_key)
    run_dir = mp.require_inside_multimap_root(run_dir, output_root)
    if os.path.lexists(run_dir):
        raise FileExistsError("{} exists already. Results are never overwritten.".format(run_dir))
    env = mp.multimap_worker_env(output_root)
    log = mp.require_inside_multimap_root(str(run_dir) + ".worker.log", output_root)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", json.dumps(spec.to_dict()),
               str(run_dir), os.path.abspath(output_root)]
    with open(log, "w", encoding="utf-8") as handle:
        code = subprocess.run(
            command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout).returncode
    if code != 0:
        raise RuntimeError("The worker of {} failed with code {}:\n{}".format(
            run_dir.name, code, log.read_text(encoding="utf-8", errors="replace")[-2500:]))
    return json.loads((run_dir / mp.RESULT).read_text(encoding="utf-8"))


def _require_workers(workers: int) -> None:
    if not (is_integer(workers) and 1 <= workers <= MAX_WORKERS):
        raise ValueError("The number of workers must be an integer between 1 and {}, got {!r}".format(
            MAX_WORKERS, workers))


def run_group(specs: Sequence[MultimapRunSpec], group_dir, output_root=MULTIMAP_ROOT, workers: int = 1,
              timeout: Optional[float] = None) -> List[Dict[str, Any]]:
    """Run every spec in ``group_dir/<run_id>``. Results keep the order of ``specs``."""
    _require_workers(workers)
    run_ids = [spec.run_key().run_id() for spec in specs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("Two runs have the same key")
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda job: run_in_subprocess(
            job[0], Path(group_dir) / job[1], output_root, timeout), zip(specs, run_ids)))


def toy_specs(seeds: Sequence[int] = TOY_SEEDS) -> Dict[str, List[MultimapRunSpec]]:
    """Campaign group -> its runs, on the small grid that no policy was trained on."""
    load = dict(net=TOY_NET, pattern=2, controlled=60, background=20, spawn_interval=1.0)
    groups = {"fr-ctrl": [{"arm": "FR-len"}, {"arm": "FR-time"}], "base": [{"arm": "A0t"}, {"arm": "A3"}],
              "a4-f1f2": [{"arm": "A4*-F1F2"}], "p2": [{"arm": "L*", "checkpoint": P2_CHECKPOINT}],
              "t3": [{"arm": "L*", "checkpoint": T3_CHECKPOINT}]}
    return {name: [MultimapRunSpec(scenario_seed=seed, **load, **arm) for seed in seeds for arm in arms]
            for name, arms in groups.items()}


def toy_roundtrip(output_dir, output_root=MULTIMAP_ROOT, workers: int = 4, seeds: Sequence[int] = TOY_SEEDS,
                  archive: bool = True) -> Dict[str, Any]:
    """Load, run, validate, reconcile, compare and archive. Raises at the first thing that is wrong."""
    _require_workers(workers)
    output_dir = mp.require_inside_multimap_root(output_dir, output_root)
    if os.path.lexists(output_dir):
        raise FileExistsError("{} exists already. Results are never overwritten.".format(output_dir))
    validate_multimap_seed_registry()
    guard_seeds(seeds, "toy_roundtrip")
    jobs = [(group, spec) for group, specs in toy_specs(seeds).items() for spec in specs]
    expected = [spec.expected() for _, spec in jobs]  # Before the runs, so that a swapped file is noticed.
    policies = {spec.checkpoint: mp.describe_multimap_checkpoint(repo_path(spec.checkpoint), repo_path(spec.net))
                for _, spec in jobs if spec.checkpoint}
    for policy in policies.values():
        mp.validate_checkpoint_group([policy])
    run_dirs = [output_dir / group / spec.run_key().run_id() for group, spec in jobs]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: run_in_subprocess(job[0][1], job[1], output_root), zip(jobs, run_dirs)))

    rows = []
    for (group, spec), want, run_dir in zip(jobs, expected, run_dirs):
        def validate():
            return mp.validate_multimap_run(run_dir, want, policies.get(spec.checkpoint))
        result = validate()
        demand = mp.reconcile_two_chain_demand(
            run_dir, repo_path(spec.net), spec.controlled, spec.background, root=output_root)
        if archive:
            packed = mp.archive_events_jsonl(run_dir, output_root)
            if mp.verify_events_archive(run_dir) != packed or validate() != result:
                raise mp.MultimapValidationError("{} differs after archiving".format(run_dir))
        rows.append({"group": group, "run_dir": os.path.relpath(run_dir, output_dir), "demand": demand, **{
            name: result[name] for name in (
                "arm", "scenario_seed", "train_seed", "mean_cost", "mean_cost_ts1", "mean_cost_ts2", "teleports",
                "unfinished", "collision_count", "hard_braking_count", "live_conflicting_greens",
                "route_change_log_summary", "manifest_sha256", "background_routes_sha256", "trajectory_hash")}})
    for seed in seeds:
        for name in ("manifest_sha256", "background_routes_sha256"):
            if len({row[name] for row in rows if row["scenario_seed"] == seed}) != 1:
                raise mp.MultimapValidationError("seed {}: the arms did not get the same demand".format(seed))
    report = {"runs": rows, "archived": archive, "mean_cost": {
        "{}/{}".format(group, arm): math.fsum(costs) / len(costs) for (group, arm), costs in sorted({
            (r["group"], r["arm"]): [q["mean_cost"] for q in rows if (q["group"], q["arm"]) == (r["group"], r["arm"])]
            for r in rows}.items())}}
    mp.write_atomic(output_dir / "roundtrip_report.json", json.dumps(report, indent=1).encode("utf-8"), output_root)
    return report


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def verify_inventory(baseline_path, full_sha256: bool = False, output_root=MULTIMAP_ROOT) -> int:
    """Check the sealed archive, then record the protected files or compare them with the baseline."""
    baseline_path = mp.require_inside_multimap_root(baseline_path, output_root)
    archive = mp.verify_archive_manifest()
    print("Archive manifest: {}/{} hashes verified".format(archive["verified"], archive["total"]))
    for failure in archive["failures"]:
        print("PROBLEM", failure["path"], failure["reason"])
    violations: List[Dict[str, Any]] = []
    if baseline_path.exists():
        baseline = mp.load_protected_inventory(baseline_path)
        violations = mp.verify_protected_inventory(baseline, full_sha256=full_sha256)
        print("Protected inventory: {} entries, {} violations{}".format(
            len(baseline["entries"]), len(violations), ", content compared" if full_sha256 else ""))
        for violation in violations[:50]:
            print("PROBLEM", json.dumps(violation))
    elif archive["ok"]:
        inventory = mp.capture_protected_inventory(full_sha256=full_sha256)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        mp.save_protected_inventory(inventory, baseline_path, output_root)
        print("Protected inventory: recorded {} entries in {}".format(len(inventory["entries"]), baseline_path))
    else:
        print("No baseline was recorded, because the archive is not intact")
    return 0 if archive["ok"] and not violations else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-inventory", action="store_true",
                      help="check the 76 sealed hashes, and record or compare the protected files")
    mode.add_argument("--toy-roundtrip", action="store_true", help="run and validate all arms on a small grid")
    mode.add_argument("--worker", nargs=3, metavar=("SPEC", "RUN_DIR", "ROOT"), help=argparse.SUPPRESS)
    parser.add_argument("--baseline", default=str(MULTIMAP_ROOT / "protected_inventory.json.gz"), metavar="PATH",
                        help="recorded by the first --verify-inventory, compared by later ones")
    parser.add_argument("--full-sha256", action="store_true", help="also read and hash every protected file")
    parser.add_argument("--output-dir", help="new directory inside runs_multimap/ for --toy-roundtrip")
    parser.add_argument("--workers", type=int, default=4)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        execute_multimap_run(MultimapRunSpec.from_dict(json.loads(args.worker[0])), args.worker[1], args.worker[2])
        return 0
    if args.verify_inventory:
        return verify_inventory(args.baseline, args.full_sha256)
    if not args.output_dir:
        parser.error("--toy-roundtrip needs --output-dir")
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error("--workers must be between 1 and {}".format(MAX_WORKERS))
    report = toy_roundtrip(args.output_dir, workers=args.workers)
    for name, cost in report["mean_cost"].items():
        print("{:16s} mean cost {:.1f} s".format(name, cost))
    print("{} runs validated, reconciled and archived in {}".format(len(report["runs"]), args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
