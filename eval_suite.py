"""Attribution runner for Plan v3, Stage A3 (Phase 0B).

Each (arm, scenario seed, SUMO seed) runs in its own process and directory, with a
demand manifest, trip ledger, event journal and provenance file. Costs come from the
ledger, so a teleport-assisted arrival is charged to the horizon.

    export PYTHONPATH=. SUMO_HOME=.venv/lib/python3.14/site-packages/sumo
    python eval_suite.py --mode g0-smoke --workers 8
    python eval_suite.py --mode dev-cal --workers 8 --output-dir runs/dev_cal
    python eval_suite.py --mode attribution --arms A0t A3 "A4*" --finalist F1F2 --seeds 30200 30201
    python eval_suite.py --mode finalist --finalist-checkpoints s11.pt s12.pt s13.pt s14.pt s15.pt \
        --screening-seeds 1 2 3 --workers 8
    python eval_suite.py --mode attribution --net configurations/maps/simple_nyc_fixed.net.xml \
        --demand-net configurations/maps/simple_nyc.net.xml --workers 8

With --demand-net, trips, routes and deadlines are made on that net and simulated on --net.
Compare runs on two maps only with tools/compare_maps.py, never inside one directory.

If a ledger does not reconcile, a run fails, or a run is not deterministic (stop rules S1
and S2), the results are written but nothing is compared.

Importing this module does not import TraCI or torch. The simulation backend is
chosen inside each worker process.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parent
NYC_NET = "configurations/maps/simple_nyc.net.xml"
SUMOCFG = "configurations/myconfig.sumocfg"
PHASE2B_CHECKPOINT = "configurations/model/mappo_policy_nyc_phase2b.best.pt"
DEFAULT_CHECKPOINT = "configurations/model/mappo_policy_nyc.best.pt"  # What main.py loads.


# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmSpec:
    name: str
    description: str
    kind: str  # "dijkstra", "candidates", "learned", "mappo", "mappo-legacy" or "hash-split"
    # Matched arms start on a full route and only accept explicit edge lists.
    # Legacy arms keep the historical one-edge start and 140 m targets.
    matched: bool = True
    weight_mode: str = "distance"
    generator: str = "G2"
    selector: str = "live_eta"
    # "legacy", "first-branch" or "finalist": the F2 and F3 rules of RunSpec.finalist.
    rules: str = "legacy"
    checkpoint: Optional[str] = None
    layer_a: bool = True
    layer_b: bool = True
    force_index0: bool = False
    untrained: bool = False
    needs_live_eta: bool = False
    uses_policy_seed: bool = False


def _arms() -> Dict[str, ArmSpec]:
    legacy = dict(kind="mappo-legacy", matched=False, generator="G1", selector="actor")
    matched = dict(kind="mappo", generator="G1", selector="actor", checkpoint=PHASE2B_CHECKPOINT)
    specs = [
        ArmSpec("A0-leg", "Legacy Dijkstra: distance, local target", "dijkstra", matched=False),
        ArmSpec("A0", "Shortest distance, full route", "dijkstra"),
        ArmSpec("A0t", "Free-flow time, full route", "dijkstra", weight_mode="freeflow_time"),
        ArmSpec("A2-leg", "Legacy MAPPO stack pinned to index 0", checkpoint=PHASE2B_CHECKPOINT,
                force_index0=True, **legacy),
        ArmSpec("A2m", "Always the feasible baseline (is_baseline)", "candidates", selector="baseline"),
        ArmSpec("A3", "Lowest live ETA, full route, every edge", "dijkstra", weight_mode="live_eta",
                needs_live_eta=True),
        ArmSpec("A4-G1", "Lowest live ETA among G1 candidates", "candidates", generator="G1",
                needs_live_eta=True),
        ArmSpec("A4-G2", "Lowest live ETA among G2 candidates", "candidates", needs_live_eta=True),
        # The estimator only proposes here, so that A4f and A4-G2 choose from the same routes.
        ArmSpec("A4f", "Lowest free-flow ETA among the candidates of A4-G2", "candidates",
                selector="free_flow", needs_live_eta=True),
        ArmSpec("A4e", "A4-G2, deciding from the first meaningful branch", "candidates",
                rules="first-branch", needs_live_eta=True),
        ArmSpec("A4*", "A4-G2 with the finalist's F2/F3 rules", "candidates", rules="finalist",
                needs_live_eta=True),
        ArmSpec("A5", "Uniform random G1 candidate", "candidates", generator="G1", selector="uniform",
                uses_policy_seed=True),
        ArmSpec("A6", "Untrained actor on the matched executor", untrained=True, uses_policy_seed=True, **matched),
        ArmSpec("A8", "phase2b as deployed", checkpoint=PHASE2B_CHECKPOINT, **legacy),
        ArmSpec("A8d", "Default checkpoint of main.py, current Layer A", checkpoint=DEFAULT_CHECKPOINT, **legacy),
        ArmSpec("A8m", "phase2b on the matched executor", **matched),
        ArmSpec("A8m-noA", "A8m without Layer A", layer_a=False, **matched),
        ArmSpec("A8m-noB", "A8m without Layer B", layer_b=False, **matched),
        ArmSpec("A8m-noAB", "A8m without Layers A and B", layer_a=False, layer_b=False, **matched),
        ArmSpec("L*", "Finalist checkpoints with their own settings", "learned", rules="finalist",
                selector="actor"),
        ArmSpec("A9", "Hash split over destination approaches", "hash-split"),
    ]
    return {spec.name: spec for spec in specs}


ARMS = _arms()
SMOKE_ARMS = ("A0", "A0t", "A3", "A4-G2", "A4*")
CALIBRATION_ARMS = ("A0t", "A4-G2")
FINALIST_ARMS = ("L*", "A4*")
L_2F_ONLY_ARMS = ("A9",)
DEFAULT_FINALIST = "F1F2F3"
TEST_LOCK = "configurations/TEST_BLOCK_OPENED.json"

# (question, candidate, reference, strata or None for all)
CONTRASTS = (
    ("Executor effect", "A0", "A0-leg", None),
    ("Metric effect", "A0t", "A0", None),
    ("Candidate membership", "A4-G2", "A4-G1", None),
    ("Live information", "A4-G2", "A4f", None),
    ("Early authority", "A4e", "A4-G2", None),
    ("Finalist rules", "A4*", "A4-G2", None),
    ("Learned beyond baseline", "A8m", "A2m", None),
    ("Learned beyond random", "A8m", "A5", None),
    ("Learned beyond untrained", "A8m", "A6", None),
    ("Learned vs live replanner", "A8m", "A3", None),
    ("Learned vs live choice, same candidates", "A8m", "A4-G1", None),
    ("Layer A", "A8m", "A8m-noA", None),
    ("Layer B", "A8m", "A8m-noB", None),
    ("Finalist vs live choice, same rules", "L*", "A4*", None),
    ("Destination split", "A9", "A0t", ("L_2f",)),
)


def get_arm(name: str) -> ArmSpec:
    if name not in ARMS:
        raise ValueError("Unknown arm {!r}. Known arms: {}".format(name, ", ".join(ARMS)))
    return ARMS[name]


def build_estimator(connection_info, net, include_signal_delay=False):
    from core.live_eta import LiveETAConfig, LiveETAEstimator
    return LiveETAEstimator(connection_info, net, LiveETAConfig(include_signal_delay=include_signal_delay))


def arm_rules(spec: ArmSpec, finalist: str = DEFAULT_FINALIST):
    """When and how an arm may change routes. ``finalist`` is a bundle such as "F1F2"."""
    from core.route_authority import FIRST_BRANCH, LEGACY_CADENCE, rules_for_bundle
    if spec.rules == "finalist":
        return rules_for_bundle(finalist)
    return {"legacy": LEGACY_CADENCE, "first-branch": FIRST_BRANCH}[spec.rules]


def build_controller(arm, connection_info, net, vehicles, net_path=NYC_NET, estimator=None, policy_seed=0,
                     finalist=DEFAULT_FINALIST, checkpoint=None, include_signal_delay=False):
    """Create the controller of an arm. ``net`` must be read with ``withPrograms=True``.

    ``finalist`` sets the F2 and F3 rules of A4* to those of the learned finalist.
    ``checkpoint`` is the policy of L*, which brings all of its settings with it.
    """
    spec = get_arm(arm) if isinstance(arm, str) else arm
    if spec.needs_live_eta and estimator is None:
        estimator = build_estimator(connection_info, net, include_signal_delay)

    if spec.kind == "dijkstra":
        from controller.DijkstraController import DijkstraPolicy
        if not spec.matched:
            return DijkstraPolicy(connection_info, spec.weight_mode)
        return DijkstraPolicy(connection_info, spec.weight_mode, explicit_route=True, net=net,
                              live_eta_estimator=estimator if spec.needs_live_eta else None)

    from controller import MatchedControllers as matched
    rules = arm_rules(spec, finalist)
    if spec.kind in ("candidates", "hash-split"):
        from core.route_candidate_generator import RouteCandidateGenerator
        generator = RouteCandidateGenerator(
            connection_info, net, generator_mode=spec.generator,
            live_eta_estimator=estimator if spec.needs_live_eta else None)
        if spec.kind == "hash-split":
            return matched.HashSplitController(connection_info, generator)
        selector = {
            "live_eta": matched.select_live_eta, "free_flow": matched.select_free_flow,
            "baseline": matched.select_baseline, "uniform": matched.UniformSelector(policy_seed),
        }[spec.selector]
        return matched.MatchedCandidateController(
            connection_info, net, generator, selector, estimator if spec.needs_live_eta else None, rules)

    from controller.MAPPOController import MAPPOPolicy
    from core.ledger_runner import InsertionTimeView
    if spec.kind == "learned":
        if not checkpoint:
            raise ValueError("{} needs a checkpoint".format(spec.name))
        policy = MAPPOPolicy(vehicles, connection_info, checkpoint, net_xml_file=net_path, net=net)
        if policy._executor is None or policy._executor.rules != rules:
            raise ValueError("{} does not have the F2/F3 rules of finalist {}".format(checkpoint, finalist))
        return policy
    policy = MAPPOPolicy(
        {vid: InsertionTimeView(v) for vid, v in vehicles.items()}, connection_info, spec.checkpoint,
        net_xml_file=net_path, deterministic=True,
        detour_throttle=spec.layer_a, route_reservations=spec.layer_b, force_index0=spec.force_index0,
        randomize_actor=spec.untrained, randomize_seed=policy_seed)
    return policy if spec.kind == "mappo-legacy" else matched.MatchedMAPPOController(policy, rules=rules)


def effective_run_config(arm: ArmSpec, run: "RunSpec", controller, protocol):
    """What the run really used, for provenance.

    For policies, this is what the network read. Checkpoints without metadata get the
    values that MAPPOPolicy assumes for them. Arms without a network use only the
    generator, live ETA and executor fields.
    """
    from core.run_config import ModelInterfaceConfig, RunConfig
    executor = "matched" if arm.matched else "junction"
    policy = getattr(controller, "policy", controller)
    if arm.kind in ("learned", "mappo", "mappo-legacy"):
        if policy.run_config is not None:
            interface = policy.run_config.interface
        else:
            interface = ModelInterfaceConfig(
                observation_schema_version="v1", max_simulation_steps=policy.shared_policy.max_simulation_steps,
                route_k=policy.route_k, edge_embedding_dim=policy.edge_embedding_dim,
                loop_window=policy.loop_window, edge_embeddings=policy._edge_embeddings,
                generator_mode=policy.route_generator.generator_mode, route_executor=executor)
        return RunConfig(interface, protocol)
    rules = arm_rules(arm, run.finalist)
    return RunConfig(ModelInterfaceConfig(
        generator_mode=arm.generator, live_eta=arm.needs_live_eta, route_executor=executor,
        first_meaningful_branch=rules.first_meaningful_branch, f3_cadence=rules.switch_gain_s > 0,
        include_signal_delay=arm.needs_live_eta and run.include_signal_delay), protocol)


# --------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------
# Traffic light -> incoming edge of its main links. The repair of the NYC map changes this
# signal, and it is actuated, so its real green time is only known from the simulation.
TIMED_SIGNALS = {"GS_42443676": "226041041#0"}


class SignalTimer:
    """Seconds that each state of the ``TIMED_SIGNALS`` in the network was active.

    ``tls_green_s`` counts steps with any green link. On the Original map that includes a
    phase whose only green link has no connection, so compare maps by ``main_green_s``.
    """

    def __init__(self, traci_module, signals: Mapping[str, str] = TIMED_SIGNALS):
        self._lights = traci_module.trafficlight
        self._step_length = float(traci_module.simulation.getDeltaT())
        present = set(self._lights.getIDList()) if signals else set()
        self.main_links = {
            tls: [index for index, links in enumerate(self._lights.getControlledLinks(tls))
                  if any(link[0].rpartition("_")[0] == edge for link in links)]
            for tls, edge in signals.items() if tls in present}
        self.steps: Dict[str, Counter] = {tls: Counter() for tls in self.main_links}

    def record(self) -> None:
        for tls, steps in self.steps.items():
            steps[self._lights.getRedYellowGreenState(tls)] += 1

    def install(self, traci_module) -> "SignalTimer":
        """Record after every simulation step until the connection is closed."""
        timer = self

        class Listener(traci_module.StepListener):
            def step(self, t=0):
                timer.record()
                return True  # Keep listening.

        if self.steps and traci_module.addStepListener(Listener()) is None:
            raise RuntimeError("The signal timer could not be installed")
        return self

    def _seconds(self, counts) -> Dict[str, float]:
        return {tls: sum(n for state, n in steps.items() if counts(tls, state)) * self._step_length
                for tls, steps in self.steps.items()}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tls_green_s": self._seconds(lambda tls, state: any(c in "Gg" for c in state)),
            "main_green_s": self._seconds(lambda tls, state: any(state[i] in "Gg" for i in self.main_links[tls])),
            "tls_observed_s": self._seconds(lambda tls, state: True),
            "tls_state_s": {tls: {state: n * self._step_length for state, n in sorted(steps.items())}
                            for tls, steps in self.steps.items()},
            "tls_main_links": self.main_links}


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RunSpec:
    arm: str
    scenario_seed: int
    sumo_replicate: int = 0
    policy_seed: int = 0
    hash_seed: int = 0
    controlled: int = 450
    background: int = 150
    spawn_interval: float = 0.5
    pattern: int = 2
    horizon: int = 4000
    time_to_teleport: int = 300
    backend: str = "libsumo"
    calibrate: bool = False
    net: str = NYC_NET
    finalist: str = DEFAULT_FINALIST  # Bundle whose F2/F3 rules A4* and L* use.
    include_signal_delay: bool = False  # Live ETA of the arms without a checkpoint.
    train_seed: int = 0  # L* only.
    checkpoint: Optional[str] = None  # L* only.
    demand_net: Optional[str] = None  # Net on which demand is made; default: ``net``.
    # Set by pin_demand_net, so that a worker notices a net that was replaced meanwhile.
    net_sha256: Optional[str] = None
    demand_net_sha256: Optional[str] = None

    @property
    def run_id(self) -> str:
        name = "{}_s{}_r{}_p{}_h{}".format(
            self.arm.replace("*", "star"), self.scenario_seed, self.sumo_replicate, self.policy_seed, self.hash_seed)
        if self.checkpoint:
            name += "_t{}".format(self.train_seed)
        name += "_cal" if self.calibrate else ""
        if self.demand_net:
            from core.provenance import sha256_file
            name += "_dm" + (self.demand_net_sha256 or sha256_file(self.demand_net))[:8]
        return name

    def to_dict(self) -> Dict[str, Any]:
        """All settings. Without a demand net, its fields are left out, as in older runs."""
        return {k: v for k, v in asdict(self).items()
                if self.demand_net or k not in ("demand_net", "net_sha256", "demand_net_sha256")}

    def identity(self) -> Dict[str, Any]:
        return {"run": self.to_dict(), "run_id": self.run_id, "arm": self.arm, "scenario_seed": self.scenario_seed,
                "sumo_replicate": self.sumo_replicate, "policy_seed": self.policy_seed,
                "hash_seed": self.hash_seed, "train_seed": self.train_seed}


def pin_demand_net(runs: Sequence[RunSpec]) -> List[RunSpec]:
    """Check every pair of net and demand net and store both hashes in the runs.

    Raises ``DemandNetError`` if they do not fit or changed since they were stored.
    """
    from core.demand_manifest import DemandNetError, require_demand_net
    from core.provenance import sha256_file
    hashes = {}
    for net, demand_net in {(run.net, run.demand_net) for run in runs if run.demand_net}:
        hashes[(net, demand_net)] = before = sha256_file(net), sha256_file(demand_net)
        require_demand_net(net, demand_net)
        if (sha256_file(net), sha256_file(demand_net)) != before:
            raise DemandNetError("{} or {} changed while it was read".format(net, demand_net))
    result = []
    for run in runs:
        if run.demand_net:
            found = hashes[(run.net, run.demand_net)]
            for old, new in zip((run.net_sha256, run.demand_net_sha256), found):
                if old not in (None, new):
                    raise DemandNetError("{}: a net file changed since the run was planned".format(run.run_id))
            run = replace(run, net_sha256=found[0], demand_net_sha256=found[1])
        result.append(run)
    return result


def campaign_batches(runs: Sequence[RunSpec]) -> List[Dict[str, Any]]:
    """What a TEST campaign authorizes: all settings of the runs, and the scenarios and run IDs for each.

    Checkpoints and nets are given by the SHA-256 of the files as they are now, not by path.
    """
    from core.provenance import sha256_file
    hashes: Dict[Optional[str], Optional[str]] = {None: None}

    def digest(path):
        if path not in hashes:
            hashes[path] = sha256_file(path)
        return hashes[path]

    batches: Dict[str, Dict[str, Any]] = {}
    for run in runs:
        settings = asdict(run)
        seed = settings.pop("scenario_seed")
        settings.update(checkpoint_sha256=digest(settings.pop("checkpoint") or get_arm(run.arm).checkpoint),
                        net_sha256=digest(settings.pop("net")), demand_net_sha256=digest(settings.pop("demand_net")))
        batch = batches.setdefault(json.dumps(settings, sort_keys=True), {"settings": settings, "runs": []})
        batch["runs"].append((seed, run.run_id))
    return [{"settings": batch["settings"], "scenarios": [seed for seed, _ in sorted(batch["runs"])],
             "run_ids": [run_id for _, run_id in sorted(batch["runs"])]} for _, batch in sorted(batches.items())]


def refuse_unauthorized_seeds(runs: Sequence[RunSpec], where: str, authorization=None,
                              whole_batches: bool = True) -> None:
    """Refuse negative and spent seeds, and reserved ones unless these very runs are authorized."""
    from tools.stats_protocol import refuse_closed_test_seeds
    refuse_closed_test_seeds([run.scenario_seed for run in runs], where, authorization,
                             campaign_batches(runs) if authorization is not None else (), whole_batches)


def execute_run(run: RunSpec, run_dir, campaign_authorization=None, run_token: Optional[str] = None) -> Dict[str, Any]:
    """Simulate one run in this process. Use ``run_many`` unless you are a fresh process:
    the backend must be chosen before anything imports TraCI.

    Reserved TEST seeds need the ``CampaignAuthorization`` of a recorded campaign with this run,
    and the ``run_token`` that ``run_many`` got for this very run. It works once."""
    from core.provenance import (
        RunProvenance, TrajectoryHasher, derive_stream_seed, query_effective_options, require_contained_output,
        resolve_traci_backend, run_artifact_paths, seed_all_rngs, sha256_file, sumo_version, trip_ledger_sha256)
    from tools import stats_protocol
    # Whoever started this process.
    refuse_unauthorized_seeds([run], "execute_run", campaign_authorization, whole_batches=False)
    outputs = [str(run_dir), *run_artifact_paths(run_dir).values(), os.path.join(str(run_dir), "result.json")]
    require_contained_output(*outputs)  # Again before every later group of writes.
    if stats_protocol.is_reserved_test_seed(run.scenario_seed):
        stats_protocol.claim_authorized_run(
            stats_protocol.PART_B_TEST_LOCK, campaign_authorization, run_token, campaign_batches([run]))
    started = time.perf_counter()
    run, = pin_demand_net([run])  # Again, in case a net was replaced since the campaign started.
    traci = resolve_traci_backend(run.backend, install=True)
    import sumolib
    from core.STR_SUMO import StrSumo, build_runtime_sumocfg
    from core.Util import ConnectionInfo
    from core.demand_manifest import build_stratum_map, depart_defaults_hash, route_hashes
    from core.run_config import EvalProtocolConfig
    from core.target_vehicles_generation_protocols import target_vehicles_generator
    from core.trip_ledger import LedgerIntegrityError, TripLedger, sumo_output_args
    from tools.eta_golden import NEW_VERSION, OLD_VERSION

    ledger_sha256 = trip_ledger_sha256()  # Now, while the file is the code that was just imported.
    arm, paths = get_arm(run.arm), run_artifact_paths(run_dir)
    net = sumolib.net.readNet(run.net, withPrograms=True)
    demand_net = run.demand_net or run.net
    require_contained_output(*outputs)
    generated = target_vehicles_generator(demand_net).generate_vehicles(
        run.controlled, run.background, run.pattern, None, demand_net, spawn_interval=run.spawn_interval,
        seed=run.scenario_seed, run_dir=str(run_dir), full_initial_route=arm.matched, exclude_same_edge=True,
        avoid_double_sampling=True, return_manifest=True,
        stratum_map=build_stratum_map(demand_net if run.demand_net else net))
    if generated is None:
        raise RuntimeError("Demand generation failed for seed {}".format(run.scenario_seed))
    vehicle_list, manifest = generated
    vehicles = {str(v.vehicle_id): v for v in vehicle_list}
    # manifest_hash covers the requested trips only. A0 and A0-leg share one manifest.
    demand_hashes = route_hashes(paths["routes"], {vid: v.deadline for vid, v in vehicles.items()})
    if run.demand_net:
        demand_hashes.update(net_sha256=run.net_sha256, demand_net_sha256=run.demand_net_sha256)

    sumo_seed = derive_stream_seed(run.scenario_seed, "sumo:{}".format(run.sumo_replicate))
    policy_seed = derive_stream_seed(run.policy_seed, "policy:{}".format(run.scenario_seed))
    seeds = dict(seed_all_rngs(policy_seed), scenario=run.scenario_seed, sumo=sumo_seed, policy=run.policy_seed)
    connection_info = ConnectionInfo(run.net)
    needs_estimator = arm.needs_live_eta or run.calibrate
    estimator = build_estimator(connection_info, net, run.include_signal_delay) if needs_estimator else None
    # An untrained network is one policy across all scenarios; random choices are not.
    controller = build_controller(arm, connection_info, net, vehicles, run.net, estimator,
                                  run.policy_seed if arm.untrained else policy_seed,
                                  run.finalist, run.checkpoint, run.include_signal_delay)
    layers = controller.effective_run_config().protocol if arm.kind == "learned" else None
    if run.calibrate:
        from controller.MatchedControllers import CalibrationProbe
        controller = CalibrationProbe(controller, estimator, net=net)

    protocol = EvalProtocolConfig(
        horizon=run.horizon,
        detour_throttle=layers.detour_throttle if layers else arm.kind.startswith("mappo") and arm.layer_a,
        route_reservations=layers.route_reservations if layers else arm.kind.startswith("mappo") and arm.layer_b,
        time_to_teleport=run.time_to_teleport, backend=run.backend, net_sha256=sha256_file(run.net))
    config = effective_run_config(
        arm, run, controller.controller if run.calibrate else controller, protocol)
    binary = sumolib.checkBinary("sumo")
    require_contained_output(*outputs)
    command = [
        binary, "-c", build_runtime_sumocfg(SUMOCFG, True, paths["sumocfg"], paths["routes"]), "--net-file",
        os.path.abspath(run.net), "--no-step-log", "--no-warnings", "--seed", str(sumo_seed),
        *protocol.sumo_args(), *sumo_output_args(run_dir)]
    ledger, hasher = TripLedger(manifest, run.horizon), TrajectoryHasher()
    simulation = StrSumo(
        controller, connection_info, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
        max_steps=run.horizon, trajectory_hasher=hasher, explicit_route_only=arm.matched)
    traci.start(command)
    try:
        options = query_effective_options(traci)
        demand_hashes["depart_defaults_sha256"] = depart_defaults_hash(options)
        signals = SignalTimer(traci).install(traci)
        simulation.run(verbose=False, print_runtime_summary=False)
    finally:
        traci.close()  # Also writes the end of tripinfo.
    ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
    require_contained_output(*outputs)
    ledger.save(paths["ledger"])
    ledger.journal.save(paths["journal"])

    rules = asdict(arm_rules(arm, run.finalist))
    files = {"net": run.net, "routes": paths["routes"], "sumocfg": paths["sumocfg"],
             "checkpoint": run.checkpoint or arm.checkpoint}
    if run.demand_net:
        files["demand_net"] = run.demand_net
    interface = config.interface
    interface_hashes = {
        "edge_embeddings_sha256": hashlib.sha256(json.dumps(
            interface.to_dict()["edge_embeddings"], sort_keys=True).encode("utf-8")).hexdigest(),
        # Old runs recorded only interface_hash. Relabelled, it can be compared across ETA versions.
        "interface_hash_by_eta_version": {
            version: replace(interface, eta_estimator_version=version).interface_hash()
            for version in (OLD_VERSION, NEW_VERSION)}}
    provenance = RunProvenance.build(
        traci, sumo_version(binary), command, options, files=files,
        run_config=config, seeds=seeds, trajectory_hasher=hasher, ledger_sha256=ledger_sha256,
        extra={"arm": asdict(arm), "run": run.to_dict(), "rules": rules,
               "run_config": {  # In full, except for the edge embeddings, which the hash covers.
                   "interface": {k: v for k, v in config.interface.to_dict().items() if k != "edge_embeddings"},
                   "protocol": config.protocol.to_dict()},
               "manifest_sha256": manifest.manifest_hash(), **demand_hashes, **interface_hashes})
    require_contained_output(*outputs)
    provenance.save(paths["provenance"])

    result = dict(
        run.identity(), stratum=manifest.scenario_stratum, manifest_sha256=manifest.manifest_hash(),
        trajectory_hash=hasher.trajectory_hash(), event_hash=hasher.event_hash(), rules=rules,
        interface_hash=config.interface_hash(),
        # What must be equal for two arms to differ only in how they choose.
        eta_settings={"include_signal_delay": config.interface.include_signal_delay,
                      "version": config.interface.eta_estimator_version},
        departure_defaults={name: options["default." + name] for name in ("departlane", "departspeed")},
        trip_ledger_sha256=ledger_sha256, **demand_hashes, **interface_hashes, **signals.to_dict())
    try:
        ledger.require_integrity()
    except LedgerIntegrityError as error:
        # No costs: a ledger that does not reconcile has none that can be trusted.
        return dict(result, problems=list(error.problems), wall_seconds=time.perf_counter() - started)
    summary = ledger.summary()
    controlled = summary["controlled"]
    destinations = sorted({t.destination_edge for t in manifest.controlled})
    result.update(ledger.endpoints())  # Named as in tools.stats_protocol.GUARDRAIL_MARGINS.
    result.update({
        "destination": destinations[0] if len(destinations) == 1 else None,
        "problems": [], "anomalies": summary["anomalies"],
        "trips": controlled["trips"], "outcomes": controlled["outcomes"],
        "peak_discharge": {d: ledger.peak_discharge(d) for d in destinations},
        "route_failures": len(ledger.journal.of_kind("route_failed")),
        "controller_metrics": _json_numbers(controller.get_runtime_metrics())
        if hasattr(controller, "get_runtime_metrics") else {},
    })
    if run.calibrate:
        result["calibration"] = _calibration_pairs(controller.records, ledger)
        result["calibration_decisions"] = controller.traversals.realized_decisions(controller.decisions)
    result["wall_seconds"] = time.perf_counter() - started
    return result


def _json_numbers(values: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: float(v) if hasattr(v, "dtype") else v for k, v in values.items()}


def _calibration_pairs(records: Iterable[Mapping[str, Any]], ledger) -> List[Dict[str, Any]]:
    """Attach the realized remaining time to each prediction.

    Only clean arrivals count; for the others the driving time is unknown.
    ``followed`` says whether the vehicle kept the predicted route to the end. Only
    those pairs test the ETA itself, without the effect of later route changes.
    """
    from core.trip_ledger import Outcome
    installs = defaultdict(list)
    for event in ledger.journal.of_kind("route_installed"):
        installs[event.vehicle_id].append((event.time, event.data["installed"]))
    pairs = []
    for record in records:
        vid, route = record["vehicle_id"], record["route"]
        if ledger.outcome(vid) is not Outcome.ARRIVED_CLEAN:
            continue
        # A later route is unchanged if it is the rest of this one. SUMO keeps edges
        # already driven at the front of the installed route.
        followed = all(route[-1] == later[-1] and _is_continuation(route, later)
                       for when, later in installs[vid] if when > record["time"])
        pairs.append({
            "vehicle_id": vid, "route": " ".join(route), "time": record["time"], "eta_live_s": record["eta_live_s"],
            "eta_ff_s": record["eta_ff_s"], "network_halting": record["network_halting"],
            "realized_s": ledger.exit_time(vid) - record["time"], "followed": followed})
    return pairs


def _is_continuation(route: Sequence[str], later: Sequence[str]) -> bool:
    """True if ``later`` ends like ``route`` from some edge of ``route`` on."""
    for start, edge in enumerate(route):
        if edge in later:
            position = len(later) - 1 - list(reversed(later)).index(edge)
            return list(later[position:]) == list(route[start:])
    return False


# --------------------------------------------------------------------------
# Many runs
# --------------------------------------------------------------------------
RUN_TOKEN_VARIABLE = "STR_CAMPAIGN_RUN_TOKEN"  # Only in the environment of workers with reserved TEST seeds.


def _run_in_subprocess(run: RunSpec, output_dir: Path, timeout: Optional[float],
                       campaign_authorization=None, run_token: Optional[str] = None) -> Dict[str, Any]:
    from core.provenance import create_isolated_run_dir, require_contained_output
    run_dir = create_isolated_run_dir(output_dir, run.run_id)
    env = dict(os.environ, PYTHONHASHSEED=str(run.hash_seed), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO)] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    if "SUMO_HOME" in env:
        env["SUMO_HOME"] = os.path.abspath(env["SUMO_HOME"])
    command = [sys.executable, str(REPO / "eval_suite.py"), "--worker", json.dumps(run.to_dict()), str(run_dir)]
    env.pop(RUN_TOKEN_VARIABLE, None)
    if campaign_authorization is not None:  # The worker checks it again. Other users can see its arguments.
        command.append(json.dumps(campaign_authorization._replace(secret="")))
        if run_token is not None:
            env[RUN_TOKEN_VARIABLE] = run_token
    require_contained_output(run_dir / "worker.log")
    with open(run_dir / "worker.log", "w", encoding="utf-8") as log:
        try:
            code = subprocess.run(
                command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    result_path = run_dir / "result.json"
    if code != 0 or not result_path.exists():
        tail = (run_dir / "worker.log").read_text(encoding="utf-8", errors="replace")[-1500:]
        return dict(run.identity(), problems=["worker failed ({})".format(code)], error=tail)
    return json.loads(result_path.read_text(encoding="utf-8"))


def run_many(runs: Sequence[RunSpec], output_dir, workers: int = 1, timeout: Optional[float] = None,
             progress=None, test_block_opened: bool = False, campaign_authorization=None) -> List[Dict[str, Any]]:
    """Run every spec in its own process. Results keep the order of ``runs``.

    A failed worker gives a result with ``problems`` and ``error`` and does not stop
    the others. Directories are never reused, so use a new ``output_dir`` each time.
    TEST seeds need ``test_block_opened``, which ``main`` sets after recording it. Spent
    and negative ones are refused even then. Reserved ones also need the
    ``CampaignAuthorization`` of a recorded campaign whose batches are exactly these runs.
    That consumes the batches: they can never be started again, even if runs fail.
    """
    from core.provenance import require_contained_output
    from tools import stats_protocol
    from tools.stats_protocol import refuse_test_seeds
    refuse_unauthorized_seeds(runs, "run_many", campaign_authorization)
    if not test_block_opened:
        refuse_test_seeds([run.scenario_seed for run in runs], "run_many")
    runs = pin_demand_net(runs)
    ids = Counter(run.run_id for run in runs)
    if any(count > 1 for count in ids.values()):
        raise ValueError("Duplicate runs: {}".format([i for i, n in ids.items() if n > 1][:3]))
    for run in runs:
        get_arm(run.arm)
    require_contained_output(output_dir)  # Before resolve() hides a symlink.
    output_dir = Path(output_dir).resolve()
    run_tokens: Dict[str, str] = {}
    if any(stats_protocol.is_reserved_test_seed(run.scenario_seed) for run in runs):
        if any(os.path.lexists(output_dir / run.run_id) for run in runs):  # This must not cost the batches.
            raise FileExistsError("{} already has directories of these runs".format(output_dir))
        # The last step before the first worker.
        run_tokens = stats_protocol.consume_authorized_batch(
            stats_protocol.PART_B_TEST_LOCK, campaign_authorization, campaign_batches(runs))

    def job(run):
        result = _run_in_subprocess(run, output_dir, timeout, campaign_authorization, run_tokens.get(run.run_id))
        if progress is not None:
            progress(result)
        return result

    try:
        with ThreadPoolExecutor(max(int(workers), 1)) as pool:
            return list(pool.map(job, runs))
    finally:
        if run_tokens:
            stats_protocol.close_consumed_batches(
                stats_protocol.PART_B_TEST_LOCK, campaign_authorization, run_tokens.values())


def check_results(results: Sequence[Mapping[str, Any]]) -> List[str]:
    """Reasons not to use these results (stop rule S2). Empty means usable."""
    problems = ["{}: {}".format(r["run_id"], p) for r in results for p in r["problems"]]
    manifests = defaultdict(set)
    for r in results:
        if "manifest_sha256" in r:
            manifests[r["scenario_seed"]].add(r["manifest_sha256"])
    problems += ["seed {}: arms did not get the same demand".format(seed)
                 for seed, hashes in manifests.items() if len(hashes) > 1]
    return problems


def check_determinism(results: Sequence[Mapping[str, Any]]) -> Dict[str, bool]:
    """Runs that differ only in PYTHONHASHSEED must have the same trajectory."""
    groups = defaultdict(set)
    sizes: Counter = Counter()
    for r in results:
        key = "{arm} seed={scenario_seed} rep={sumo_replicate} policy={policy_seed}".format(**r)
        if r.get("train_seed"):
            key += " train={}".format(r["train_seed"])
        groups[key].add((r.get("trajectory_hash"), r.get("event_hash")))
        sizes[key] += 1
    return {key: len(hashes) == 1 and (None, None) not in hashes
            for key, hashes in groups.items() if sizes[key] > 1}


def paired_differences(results: Sequence[Mapping[str, Any]], candidate: str, reference: str,
                       metric: str = "mean_cost", strata: Optional[Iterable[str]] = None):
    """``PairedDifference`` rows on common scenarios and SUMO seeds.

    Every training seed of a learned candidate gives rows of its own under its real ID,
    so the bootstrap and the t interval see them. A learned reference is matched by
    training seed; any other reference is shared by all of them. Policy seeds of one arm
    are averaged: they are repeats of a random or untrained policy, not training seeds.
    """
    from tools.stats_protocol import PairedDifference
    values, info = defaultdict(lambda: defaultdict(list)), {}
    for r in results:
        if r["arm"] not in (candidate, reference) or r["problems"] or r.get(metric) is None:
            continue
        if strata is None or r["stratum"] in strata:
            scenario = r["arm"], r["scenario_seed"], r["sumo_replicate"]
            learned = bool((r.get("run") or {}).get("checkpoint")) or bool(r.get("train_seed"))
            values[scenario][r.get("train_seed", 0) if learned else None].append(r[metric])
            info[r["scenario_seed"]] = (r["stratum"], r["destination"])
    rows = []
    for (arm, seed, replicate), by_train_seed in sorted(values.items(), key=lambda item: item[0]):
        others = values.get((reference, seed, replicate))
        if arm != candidate or not others:
            continue
        for train_seed, costs in sorted(by_train_seed.items(), key=lambda item: (item[0] is not None, item[0])):
            other = others.get(train_seed) or others.get(None)
            if other:
                rows.append(PairedDifference(
                    sum(costs) / len(costs) - sum(other) / len(other), *info[seed], seed,
                    0 if train_seed is None else train_seed, replicate))
    return rows


def compute_contrasts(results: Sequence[Mapping[str, Any]], contrasts=CONTRASTS, draws: int = 10000,
                      ) -> List[Dict[str, Any]]:
    """Diagnostic contrasts for all arm pairs that were run.

    When strata are missing, the estimate covers the others only and says so in
    ``warnings``. No multiplicity correction: these are not confirmatory tests.
    """
    from tools.stats_protocol import NYC_WEIGHTS, classify_outcome, stratified_estimate
    rows = []
    for question, candidate, reference, strata in contrasts:
        entry: Dict[str, Any] = {"question": question, "candidate": candidate, "reference": reference}
        pairs = paired_differences(results, candidate, reference, strata=strata)
        weights = {h: w for h, w in NYC_WEIGHTS.items() if strata is None or h in strata}
        if not any(p.stratum in weights for p in pairs):
            continue
        estimate = stratified_estimate(pairs, weights, draws=draws, renormalize_missing=True)
        scenarios = sum(estimate.stratum_scenarios.values())
        entry.update(estimate.to_dict(), scenarios=scenarios)
        # Two destinations are the least that shows any variation between destinations.
        testable = all(n >= 2 for n in estimate.stratum_destinations.values())
        entry["category"] = classify_outcome(estimate.lower, estimate.upper) if testable else None
        rows.append(entry)
    return rows


def evaluate_claim(results: Sequence[Mapping[str, Any]], candidate: str = "L*", reference: str = "A4*",
                   screening_seeds: Optional[Sequence[int]] = None, draws: int = 10000) -> Dict[str, Any]:
    """Whether the learned finalist may be called better than its matched reference.

    Needs scenarios from all primary strata. The reference counts as matched if every
    run of both arms had the same F2/F3 rules and live-ETA settings. The training seeds
    count as fresh if there are at least 5 and none is among ``screening_seeds``, the
    seeds from which the finalist was chosen; without that list they do not count.
    """
    from tools.stats_protocol import (
        GUARDRAIL_MARGINS, MIN_CONFIRMATION_SEEDS, NYC_WEIGHTS, check_guardrails, classify_outcome, stratified_estimate,
        stratified_mean)
    arms = {name: [r for r in results if r["arm"] == name and not r["problems"]] for name in (candidate, reference)}

    def estimate(metric):
        pairs = paired_differences(results, candidate, reference, metric)
        return stratified_estimate(pairs, draws=draws) if pairs else None

    primary = estimate("mean_cost")
    if primary is None:
        raise ValueError("{} and {} have no common scenario".format(candidate, reference))
    guardrails = {name: value for name in GUARDRAIL_MARGINS for value in [estimate(name)] if value is not None}
    settings = {json.dumps([r["rules"], r["eta_settings"] if r["rules"]["switch_gain_s"] > 0 else None],
                           sort_keys=True) for rows in arms.values() for r in rows}
    train_seeds = sorted({r["train_seed"] for r in arms[candidate]})
    fresh = (screening_seeds is not None and len(train_seeds) >= MIN_CONFIRMATION_SEEDS
             and not set(train_seeds) & set(screening_seeds))
    verdict = check_guardrails(
        guardrails,
        # Like the estimates, without stratum X, which has no weight.
        {name: stratified_mean((r["stratum"], r[name]) for r in arms[reference] if r["stratum"] in NYC_WEIGHTS)
         for name in guardrails},
        primary, {"TS1": estimate("mean_cost_ts1"), "TS2": estimate("mean_cost_ts2")},
        matched_reference_verified=len(settings) == 1, fresh_confirmation_seeds_verified=fresh)
    return dict(verdict, candidate=candidate, reference=reference, primary=primary.to_dict(),
                category=classify_outcome(primary.lower, primary.upper), train_seeds=train_seeds)


# Ranking has no threshold in the plan. This is the least that makes it evidence at all.
MIN_RANKING_PAIRS = 30
MIN_RANKING_ACCURACY = 0.5  # Chance. Must be exceeded.


def calibration_report(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Live and free-flow ETA quality per arm, and whether the live ETA is calibrated.

    Level, slope and bias use routes that vehicles really drove. Ranking uses all
    candidates that one vehicle had at one moment, with realized times rebuilt from the
    traffic of the same run (core.realized_times). Candidates that nobody could time are
    left out; ``coverage`` is the share of candidates that could be timed. An arm
    without enough ranked pairs does not pass.

    ``calibrated`` needs both traffic regimes, A0t and A4-G2, to pass.
    """
    from core.live_eta import evaluate_eta_calibration
    names = ("eta_live_s", "eta_ff_s")
    report: Dict[str, Any] = {"arms": {}}
    for arm in sorted({r["arm"] for r in results if "calibration" in r}):
        usable = [r for r in results if r["arm"] == arm and not r["problems"]]
        pairs = [p for r in usable for p in r.get("calibration", ())]
        entry: Dict[str, Any] = {}
        for label, rows in (("all", pairs), ("route_followed", [p for p in pairs if p["followed"]])):
            entry[label] = {name: evaluate_eta_calibration(
                [p[name] for p in rows], [p["realized_s"] for p in rows],
                congestion=[p["network_halting"] for p in rows]) for name in names}
        decisions = [d["candidates"] for r in usable for d in r.get("calibration_decisions", ())]
        timed = [[c for c in candidates if c["realized_s"] is not None] for candidates in decisions]
        compared = [candidates for candidates in timed if len(candidates) > 1]
        total = sum(map(len, decisions))
        entry["ranking"] = {
            "decisions": len(decisions), "decisions_compared": len(compared),
            "coverage": sum(map(len, timed)) / total if total else 0.0}
        for name in names:
            scores = evaluate_eta_calibration(
                [[c[name] for c in candidates] for candidates in compared],
                [[c["realized_s"] for c in candidates] for candidates in compared])
            entry["ranking"][name] = {key: scores[key] for key in ("ranking_accuracy", "ranking_pairs")}
        live, ranking = entry["route_followed"]["eta_live_s"], entry["ranking"]["eta_live_s"]
        bias = [b for b in live["median_relative_bias"].values() if b is not None]
        # Plan v2, section 7.3, plus the ranking.
        entry["criteria"] = {
            "spearman": live["spearman"] is not None and live["spearman"] >= 0.6,
            "slope": live["slope"] is not None and 0.7 <= live["slope"] <= 1.3,
            "bias": len(bias) == 3 and all(abs(b) <= 0.30 for b in bias),
            "ranking": ranking["ranking_pairs"] >= MIN_RANKING_PAIRS
            and ranking["ranking_accuracy"] > MIN_RANKING_ACCURACY,
        }
        entry["passes"] = all(entry["criteria"].values())
        report["arms"][arm] = entry
    report["calibrated"] = all(
        name in report["arms"] and report["arms"][name]["passes"] for name in CALIBRATION_ARMS)
    return report


CSV_FIELDS = (
    "run_id", "arm", "scenario_seed", "sumo_replicate", "policy_seed", "hash_seed", "train_seed", "stratum",
    "destination", "trips", "mean_cost", "mean_cost_ts1", "mean_cost_ts2", "p50_cost", "p90", "stalled_veh_s", "teleports",
    "unfinished", "clean_arrivals", "verified_arrivals", "bg_delay", "bg_mean_cost", "route_failures", "wall_seconds", "manifest_sha256",
    "trajectory_hash", "problems")


def write_outputs(output_dir, results: Sequence[Mapping[str, Any]], report: Mapping[str, Any]) -> None:
    output_dir = Path(output_dir)
    with open(output_dir / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(dict(r, problems="; ".join(r["problems"])))
    with open(output_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump({"report": report, "results": list(results)}, handle, indent=1)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def _legacy_recipe(info: Mapping[str, Any]) -> Dict[str, Any]:
    """What a checkpoint without a recipe hash says of its training, except for the training seed."""
    import torch
    from core.mappo import MAPPOConfig
    checkpoint = torch.load(info["path"], map_location="cpu", weights_only=False)
    training = info["training"] or {}
    return {"PPO config": asdict(MAPPOConfig.from_checkpoint(checkpoint.get("config"))),
            **{name: training.get(name) for name in ("reward_mode", "run_name", "frozen_eval_seeds")}}


def _require_one_recipe(infos: Sequence[Mapping[str, Any]]) -> None:
    """The checkpoints differ only in their training seed: equal recipe hashes, or equal old records."""
    hashes = {info.get("recipe_hash") for info in infos}
    if len(hashes) > 1:
        raise SystemExit("The finalist checkpoints {}".format(
            "mix trainings with and without a recipe hash" if None in hashes else "have different recipe hashes"))
    if len(infos) > 1 and hashes == {None}:
        first, *others = map(_legacy_recipe, infos)
        wrong = sorted({name for other in others for name in first if other[name] != first[name]})
        if wrong:
            raise SystemExit("The finalist checkpoints were trained differently: {} differs".format(", ".join(wrong)))


def _require_promotable(info: Mapping[str, Any], allow_non_promotable: bool) -> None:
    """Refuse a smoke run, a pilot and a mixture whose training is not proven complete.

    Older trainings do not store ``promotable`` and are accepted.
    """
    from core import training_mixture as tm
    path, training = info["path"], info["training"] or {}
    mixture = training.get("mixture") or training.get("s4_mixture")
    if training.get("s4_smoke"):
        raise SystemExit("{} is not promotable: a smoke run made it".format(path))
    if mixture is None:
        if training.get("promotable", True) is True or (allow_non_promotable and training.get("p3_pilot")):
            return
        raise SystemExit("{} is not promotable{}".format(
            path, ": it is a policy of the S4 pilot. Only purpose s4_pilot may evaluate it"
            if training.get("p3_pilot") else ""))
    if training.get("promotable") is not True:
        raise SystemExit("{} is not promotable: a smoke run of a mixture made it".format(path))
    try:
        record = tm.load_completion(path, training)
        episodes = tm.resolve_mixture(mixture).episodes
    except (tm.MixtureIntegrityError, tm.PresetError) as error:
        raise SystemExit(str(error))
    if record["promotable"] is not True or record["completed_episodes"] != episodes:
        raise SystemExit("{} is not promotable: its training did not complete the {} episodes of {}".format(
            path, episodes, mixture))


def describe_finalist(paths: Sequence[str], train_seeds: Optional[Sequence[int]] = None,
                      allow_non_promotable: bool = False) -> Dict[str, Any]:
    """Check that the checkpoints are one configuration trained with different seeds, and may be evaluated.

    Returns its bundle, its signal-delay setting and ``{training seed: path}``. Only purpose s4_pilot
    of tools/part_b_eval.py passes ``allow_non_promotable``, which accepts policies of the S4 pilot.
    """
    from core.mappo import describe_checkpoint
    infos = [describe_checkpoint(path) for path in paths]
    for info in infos:
        _require_promotable(info, allow_non_promotable)
    wrong = [i["path"] for i in infos if i["executor"] != "matched"]
    if wrong:
        raise SystemExit("Not trained on the matched executor: {}".format(wrong))
    if len({i["interface_hash"] for i in infos}) > 1:
        raise SystemExit("The finalist checkpoints have different settings")
    _require_one_recipe(infos)
    if train_seeds is None:
        train_seeds = [(i["training"] or {}).get("train_seed") for i in infos]
        if None in train_seeds:
            raise SystemExit("A checkpoint does not say its training seed. Pass --train-seeds.")
    if len(train_seeds) != len(paths) or len(set(train_seeds)) != len(paths):
        raise SystemExit("Every finalist checkpoint needs a training seed of its own, got {}".format(train_seeds))
    first = infos[0]
    bundle = "".join(name for name, on in (
        ("F1", first["live_eta"]), ("F2", first["first_meaningful_branch"]), ("F3", first["f3_cadence"])) if on)
    return {"bundle": bundle, "include_signal_delay": first["include_signal_delay"],
            "checkpoints": dict(zip(map(int, train_seeds), paths)),
            "sha256": {i["path"]: i["sha256"] for i in infos}}


def test_block_of(args):
    """The TEST block these options may open: the planned one or a new replacement."""
    from tools.stats_protocol import SEED_BLOCKS, validate_new_test_block
    return validate_new_test_block(*args.new_test_block) if args.new_test_block else SEED_BLOCKS["TEST"]


def plan_runs(args) -> List[RunSpec]:
    """Turn command-line options into runs."""
    from tools.stats_protocol import (
        DEFAULT_QUOTAS, PRIMARY_STRATA, STRATUM_L_2F, block_of_seed, freeze_seeds, pattern2_classifier,
        refuse_negative_seeds)
    refuse_negative_seeds(args.seeds or (), "eval_suite.py")
    default_arms = {"g0-smoke": SMOKE_ARMS, "dev-cal": CALIBRATION_ARMS, "finalist": FINALIST_ARMS,
                    "attribution": tuple(name for name in ARMS if name != "L*" or args.finalist_checkpoints),
                    }[args.mode]
    arms = [get_arm(name) for name in (args.arms or default_arms)]
    finalist = {"bundle": args.finalist or DEFAULT_FINALIST, "include_signal_delay": args.include_signal_delay,
                "checkpoints": {}}
    if args.finalist_checkpoints:
        finalist = describe_finalist(args.finalist_checkpoints, args.train_seeds)
        if args.finalist and arm_rules(ARMS["A4*"], args.finalist) != arm_rules(
                ARMS["A4*"], finalist["bundle"] or "F1"):
            raise SystemExit("--finalist {} does not match the checkpoints ({})".format(
                args.finalist, finalist["bundle"] or "none of F1 to F3"))
    elif any(arm.kind == "learned" for arm in arms):
        raise SystemExit("L* needs --finalist-checkpoints")
    if args.mode == "finalist" and not {"L*", "A4*"} <= {arm.name for arm in arms}:
        raise SystemExit("--mode finalist compares L* with A4*; both arms are needed")
    # A finalist without F1 to F3 has the plain cadence, which is also that of "F1".
    bundle = finalist["bundle"] or "F1"
    arm_rules(ARMS["A4*"], bundle)  # Rejects an unknown bundle.

    if args.demand_net:  # Before any seed, directory or TEST block is used.
        from core.demand_manifest import DemandNetError
        try:
            pinned, = pin_demand_net([RunSpec("A0", 0, net=args.net, demand_net=args.demand_net)])
        except (DemandNetError, OSError) as error:
            raise SystemExit("--demand-net: {}".format(error))
    classify = pattern2_classifier(args.demand_net or args.net)
    seeds = args.seeds
    if seeds is None:
        if args.new_test_block:
            raise SystemExit("--new-test-block needs --seeds from that block")
        block = {"dev-cal": "DEV-cal", "finalist": "TEST" if args.open_test_block else "VAL-compare"}.get(
            args.mode, "DEV")
        seeds = freeze_seeds(classify, {block: DEFAULT_QUOTAS[block]}).seeds(block)
        if args.mode == "g0-smoke":
            seeds = seeds[:1]
    if any(block_of_seed(seed) == "TEST" for seed in seeds) and not args.open_test_block:
        raise SystemExit("TEST seeds may be opened only once, after everything is locked. "
                         "Pass --open-test-block to confirm.")
    if args.new_test_block:
        block = test_block_of(args)
        if not args.open_test_block or any(seed not in block.seeds for seed in seeds):
            raise SystemExit("--new-test-block needs --open-test-block and only seeds from that block")
    if args.mode == "finalist":
        missing = set(PRIMARY_STRATA) - {classify(seed).stratum for seed in seeds}
        if missing:
            raise SystemExit("A claim needs scenarios from strata {}".format(sorted(missing)))
    base = RunSpec("A0", 0, controlled=args.controlled, background=args.background,
                   spawn_interval=args.spawn_interval, horizon=args.horizon, backend=args.backend, net=args.net,
                   time_to_teleport=args.time_to_teleport, calibrate=args.mode == "dev-cal",
                   finalist=bundle, include_signal_delay=finalist["include_signal_delay"])
    if args.demand_net:
        base = replace(base, demand_net=args.demand_net, net_sha256=pinned.net_sha256,
                       demand_net_sha256=pinned.demand_net_sha256)
    runs = []
    for seed in seeds:
        stratum = classify(seed).stratum
        # One-lane destinations are chaotic, so attribution repeats them with 3 SUMO seeds.
        repeated = args.mode in ("attribution", "finalist") and stratum.startswith("L_")
        for arm in arms:
            if args.arms is None and arm.name in L_2F_ONLY_ARMS and stratum != STRATUM_L_2F:
                continue
            policies = finalist["checkpoints"] if arm.kind == "learned" else {0: None}
            for replicate in range(args.sumo_seeds or (3 if repeated else 1)):
                for train_seed, checkpoint in policies.items():
                    for policy_seed in range(args.policy_seeds if arm.uses_policy_seed else 1):
                        for hash_seed in ((0, 11) if args.mode == "g0-smoke" else (0,)):
                            runs.append(replace(
                                base, arm=arm.name, scenario_seed=seed, sumo_replicate=replicate,
                                policy_seed=policy_seed, hash_seed=hash_seed, train_seed=train_seed,
                                checkpoint=checkpoint))
    return runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=("g0-smoke", "dev-cal", "attribution", "finalist"),
                        default="g0-smoke")
    parser.add_argument("--arms", nargs="+", metavar="ARM", help="default: depends on the mode")
    parser.add_argument("--finalist", metavar="BUNDLE",
                        help="F2/F3 rules of A4*, for example F1F2, F1F3, F2F3 or F1F2F3. Default: those of "
                             "--finalist-checkpoints, else {}".format(DEFAULT_FINALIST))
    parser.add_argument("--finalist-checkpoints", nargs="+", metavar="PATH",
                        help="one checkpoint per training seed of the same configuration: arm L*")
    parser.add_argument("--train-seeds", nargs="+", type=int,
                        help="their training seeds; default: as stored in the checkpoints")
    parser.add_argument("--screening-seeds", nargs="+", type=int,
                        help="training seeds used to choose the finalist. A claim needs this list, to show "
                             "that the finalist checkpoints are fresh")
    parser.add_argument("--include-signal-delay", action="store_true",
                        help="add the Webster red-light wait to the live ETA of arms without a checkpoint")
    parser.add_argument("--seeds", nargs="+", type=int, help="scenario seeds; default: the frozen block of the mode")
    parser.add_argument("--sumo-seeds", type=int, help="SUMO seeds per scenario")
    parser.add_argument("--policy-seeds", type=int, default=3, help="repeats of the random arms A5 and A6")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--controlled", type=int, default=450)
    parser.add_argument("--background", type=int, default=150)
    parser.add_argument("--spawn-interval", type=float, default=0.5)
    parser.add_argument("--horizon", type=int, default=4000)
    parser.add_argument("--time-to-teleport", type=int, default=300)
    parser.add_argument("--backend", choices=("libsumo", "traci"), default="libsumo")
    parser.add_argument("--net", default=NYC_NET)
    parser.add_argument("--demand-net", metavar="PATH",
                        help="make trips, routes and deadlines on this net instead of --net. Refused unless both "
                             "have the same edges, movements, reachable pairs and strata")
    parser.add_argument("--timeout", type=float, help="seconds per run")
    parser.add_argument("--output-dir", help="new directory; default: runs/<mode>_<time>")
    parser.add_argument("--open-test-block", action="store_true",
                        help="use TEST seeds. Recorded in --test-lock before the first run and possible once. Needs a "
                             "--test-lock other than the default, which is frozen")
    parser.add_argument("--test-lock", default=TEST_LOCK, metavar="PATH", help="record of opened TEST blocks")
    parser.add_argument("--new-test-block", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="replacement TEST block after the first was opened; must be unused so far")
    parser.add_argument("--list-arms", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="only print the planned runs")
    return parser


def build_report(mode: str, results: Sequence[Mapping[str, Any]], problems: List[str],
                 screening_seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Compare the arms, unless stop rule S1 or S2 forbids it. Adds S1 failures to ``problems``."""
    deterministic = check_determinism(results)
    problems += ["not deterministic: " + key for key, same in deterministic.items() if not same]
    report: Dict[str, Any] = {"mode": mode, "problems": problems, "runs": len(results)}
    if deterministic:
        report["deterministic"] = deterministic
    if problems:
        if mode != "g0-smoke":
            report["suppressed"] = "{} problem(s) under stop rules S1 and S2; no statistics".format(len(problems))
        return report
    if mode == "dev-cal":
        report["calibration"] = calibration_report(results)
        print(json.dumps(report["calibration"], indent=1))
    elif mode in ("attribution", "finalist"):
        report["contrasts"] = compute_contrasts(results)
        for row in report["contrasts"]:
            print("{question}: {candidate} - {reference} = {estimate:.1f} [{lower:.1f}, {upper:.1f}] {label}".format(
                label=row["category"] or "too few destinations for an interval", **row))
    if mode == "finalist":
        report["claim"] = evaluate_claim(results, screening_seeds=screening_seeds)
        print("Claim of superiority allowed: {}. Missing: {}".format(
            report["claim"]["claim_allowed"], ", ".join(report["claim"]["claim_blockers"]) or "nothing"))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--worker"]:
        run, run_dir = RunSpec(**json.loads(argv[1])), Path(argv[2])
        authorization = None
        if len(argv) > 3:
            from tools.stats_protocol import CampaignAuthorization
            authorization = CampaignAuthorization(*json.loads(argv[3]))
        result = execute_run(run, run_dir, authorization, os.environ.pop(RUN_TOKEN_VARIABLE, None))
        from core.provenance import require_contained_output
        require_contained_output(run_dir / "result.json")
        (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return 0
    args = build_parser().parse_args(argv)
    if args.list_arms:
        for spec in ARMS.values():
            print("{:9s} {}".format(spec.name, spec.description))
        return 0
    runs = plan_runs(args)
    print("{} runs, {} arms, {} scenarios".format(
        len(runs), len({r.arm for r in runs}), len({r.scenario_seed for r in runs})))
    if args.dry_run:
        for run in runs:
            print(run.run_id)
        return 0
    # Before the TEST block is recorded as opened: an existing directory must not cost it.
    output_dir = Path(args.output_dir or "runs/{}_{}".format(args.mode, time.strftime("%Y%m%d_%H%M%S")))
    output_dir.mkdir(parents=True, exist_ok=False)
    test_block = test_block_of(args)
    opens_test = any(run.scenario_seed in test_block.seeds for run in runs)
    if opens_test:
        from core.provenance import sha256_file
        from tools.stats_protocol import SeedProtocolError, record_test_opening
        checkpoints = sorted({run.checkpoint for run in runs if run.checkpoint})
        try:
            record_test_opening(args.test_lock, test_block, {
                "mode": args.mode, "arms": sorted({run.arm for run in runs}), "runs": len(runs),
                "checkpoints": {path: sha256_file(path) for path in checkpoints}})
        except SeedProtocolError as error:
            output_dir.rmdir()
            raise SystemExit(str(error))

    def progress(result):
        cost = result.get("mean_cost")
        print("{:32s} {}".format(result["run_id"], "; ".join(result["problems"]) or
                                 "cost={:.1f} teleports={} {:.0f}s".format(
                                     cost, result["teleports"], result["wall_seconds"])), flush=True)

    results = run_many(runs, output_dir, args.workers, args.timeout, progress, test_block_opened=opens_test)
    problems = check_results(results)
    # Saved first: an error in the statistics must not lose the simulations.
    write_outputs(output_dir, results, {"mode": args.mode, "problems": problems, "incomplete": True})
    report = build_report(args.mode, results, problems, args.screening_seeds)
    write_outputs(output_dir, results, report)
    for problem in problems:
        print("PROBLEM", problem)
    if "suppressed" in report:
        print("NOT COMPARED:", report["suppressed"])
    print("Written to", output_dir)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
