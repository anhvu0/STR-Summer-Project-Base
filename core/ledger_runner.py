"""Run one scenario with a demand manifest and a trip ledger.

Used by clean training, its frozen evaluation and ``main.py --use-ledger``. The
backend must be chosen before this module's functions are called.
"""

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

from core.provenance import derive_stream_seed, run_artifact_paths
from core.run_config import EvalProtocolConfig
from core.trip_ledger import LedgerIntegrityError, TripLedger, sumo_output_args  # noqa: F401 (re-exported)


class InsertionTimeView:
    """A vehicle whose ``start_time`` is the time it entered the network.

    Ledger runs keep ``start_time`` as the scheduled release for scoring. MAPPO was
    trained with the first step a vehicle was seen, which differs when it waits to be
    inserted.
    """

    def __init__(self, vehicle):
        self._vehicle = vehicle

    @property
    def start_time(self):
        return getattr(self._vehicle, "actual_depart_time", self._vehicle.start_time)


@dataclass(frozen=True)
class Scenario:
    sumocfg: str
    net_path: str
    controlled: int
    background: int
    pattern: int
    spawn_interval: float


@dataclass
class LedgerRun:
    ledger: TripLedger
    vehicles: Dict[str, Any]
    controller: Any

    def summary(self) -> Dict[str, Any]:
        """See ``TripLedger.endpoints``."""
        return self.ledger.endpoints()


def run_scenario(
    scenario: Scenario,
    seed: int,
    run_dir: str,
    connection_info,
    build_controller: Callable[[Dict[str, Any]], Any],
    protocol: EvalProtocolConfig,
    matched: bool = True,
    stratum_map: Optional[Mapping[str, str]] = None,
    check_manifest: Optional[Callable[[Any], None]] = None,
) -> LedgerRun:
    """Simulate one scenario in ``run_dir`` and return its reconciled ledger.

    ``build_controller`` receives the controlled vehicles by ID. With ``matched``,
    vehicles start on a full route and the controller must return full routes.
    ``check_manifest`` sees the demand before SUMO starts and raises to refuse it.
    Any error propagates: a run cut short has no valid costs. A ledger that does not
    reconcile raises ``LedgerIntegrityError``, so no caller can use its numbers.
    """
    import traci
    from sumolib import checkBinary
    from core.STR_SUMO import StrSumo, build_runtime_sumocfg
    from core.target_vehicles_generation_protocols import target_vehicles_generator

    paths = run_artifact_paths(run_dir)
    generated = target_vehicles_generator(scenario.net_path).generate_vehicles(
        scenario.controlled, scenario.background, scenario.pattern, None, scenario.net_path,
        spawn_interval=scenario.spawn_interval, seed=int(seed), run_dir=str(run_dir),
        full_initial_route=matched, exclude_same_edge=True, avoid_double_sampling=True,
        return_manifest=True, stratum_map=stratum_map)
    if generated is None:
        raise RuntimeError("Demand generation failed for seed {}".format(seed))
    vehicle_list, manifest = generated
    if check_manifest is not None:
        check_manifest(manifest)
    for edge in connection_info.edge_vehicle_count:  # Reused between runs.
        connection_info.edge_vehicle_count[edge] = 0
    vehicles = {str(vehicle.vehicle_id): vehicle for vehicle in vehicle_list}
    controller = build_controller(vehicles)
    ledger = TripLedger(manifest, protocol.horizon)
    simulation = StrSumo(
        controller, connection_info, vehicles, trip_ledger=ledger, preserve_scheduled_start_time=True,
        max_steps=protocol.horizon, explicit_route_only=matched)
    traci.start([
        checkBinary("sumo"), "-c",
        build_runtime_sumocfg(scenario.sumocfg, True, paths["sumocfg"], paths["routes"]),
        "--net-file", os.path.abspath(scenario.net_path), "--no-step-log", "--no-warnings",
        "--seed", str(derive_stream_seed(int(seed), "sumo:0")),
        *protocol.sumo_args(), *sumo_output_args(run_dir)])
    try:
        simulation.run(verbose=False, print_runtime_summary=False)
    finally:
        traci.close()  # Also writes the end of tripinfo, which the ledger needs.
    ledger.reconcile(paths["tripinfo"], [paths["error_log"], paths["message_log"]])
    ledger.require_integrity()
    return LedgerRun(ledger, vehicles, controller)
