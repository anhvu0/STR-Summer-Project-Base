import os
import sys
import optparse
import xml.etree.ElementTree as ET
from xml.dom.minidom import parse, parseString
from core.Util import *
from core.target_vehicles_generation_protocols import *

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("No environment variable SUMO_HOME!")

import traci
from traci import constants as tc
import sumolib
import numpy as np
from controller.RouteController import *
from core.trip_ledger import VehicleObservation

"""
SUMO Selfless Traffic Routing (STR) Testbed
"""

MAX_SIMULATION_STEPS = 4000

# TODO: decide which file to put these in. Right now they're also defined in RouteController!!
STRAIGHT = "s"
TURN_AROUND = "t"
LEFT = "l"
RIGHT = "r"
SLIGHT_LEFT = "L"
SLIGHT_RIGHT = "R"


# Options whose relative paths SUMO resolves against the config file's directory.
_SUMOCFG_INPUT_PATHS = (
    "net-file", "net", "n", "route-files", "route", "r", "additional-files", "additional", "a",
    "weight-files", "load-state", "gui-settings-file",
)


def build_runtime_sumocfg(sumocfg_path, fast_mode=False, output_path=None, route_file=None):
    """
    Return the path of the config file to run.

    By default the original path is returned, or with fast_mode a copy without the
    <output> section, written next to it as <name>.fast.sumocfg. That file is shared,
    so parallel runs must pass output_path inside their own run directory. Input paths
    are then made absolute, because SUMO resolves them against the config's location.

    :param route_file: optional route file that replaces the configured one. Needs output_path.

    fast_mode removes outputs from the config file only. Options on the command line,
    such as those from core.trip_ledger.sumo_output_args(), are not affected.
    """
    resolved_path = os.path.abspath(sumocfg_path)
    if output_path is None:
        if route_file is not None:
            raise ValueError("route_file needs output_path, so the shared config is not changed")
        if not fast_mode:
            return resolved_path
        runtime_path = os.path.splitext(resolved_path)[0] + ".fast.sumocfg"
    else:
        runtime_path = os.path.abspath(output_path)
        if os.path.realpath(runtime_path) == os.path.realpath(resolved_path):
            raise ValueError("output_path would overwrite the source config " + resolved_path)

    tree = ET.parse(resolved_path)
    root = tree.getroot()
    if fast_mode:
        for output_node in list(root.findall("output")):
            root.remove(output_node)
    if output_path is not None:
        source_dir = os.path.dirname(resolved_path)
        for node in root.iter():
            if node.tag in _SUMOCFG_INPUT_PATHS and node.get("value"):
                node.set("value", ",".join(
                    os.path.normpath(os.path.join(source_dir, part.strip()))
                    for part in node.get("value").split(",")
                ))
        if route_file is not None:
            route_nodes = [n for n in root.iter() if n.tag in ("route-files", "route", "r")]
            if len(route_nodes) != 1:
                raise ValueError("Expected one route-files entry in " + resolved_path)
            route_nodes[0].set("value", os.path.abspath(route_file))
    tree.write(runtime_path, encoding="utf-8", xml_declaration=False)
    return runtime_path

class StrSumo:
    def __init__(self, route_controller, connection_info, controlled_vehicles,
                 trip_ledger=None, preserve_scheduled_start_time=False, max_steps=MAX_SIMULATION_STEPS,
                 trajectory_hasher=None, explicit_route_only=False, exact_horizon=None):
        """
        :param route_controller: object that implements the scheduling algorithm for controlled vehicles
        :param connection_info: object that includes the map information
        :param controlled_vehicles: a dictionary that includes the vehicles under control

        The options below default to the historical behavior.

        :param trip_ledger: core.trip_ledger.TripLedger that receives every event. After run(), call
                            traci.close() and then trip_ledger.reconcile() to get outcomes.
        :param preserve_scheduled_start_time: keep vehicle.start_time as the scheduled release instead of
                            replacing it with the first step the vehicle was seen. The real insertion time
                            is stored in vehicle.actual_depart_time.
        :param max_steps: step limit.
        :param trajectory_hasher: core.provenance.TrajectoryHasher fed after every step.
        :param explicit_route_only: only accept complete edge lists as decisions; a single target edge
                            raises TypeError instead of letting SUMO's router fill in the path.
        :param exact_horizon: run at most max_steps steps. The historical loop runs one more. Defaults to
                            the value of preserve_scheduled_start_time.
        """
        if getattr(route_controller, "requires_full_routes", False) and not explicit_route_only:
            raise ValueError("This controller belongs to the matched executor: vehicles must start on full "
                             "routes and explicit_route_only must be set. Use core.ledger_runner.run_scenario.")
        self.trip_ledger = trip_ledger
        self.preserve_scheduled_start_time = bool(preserve_scheduled_start_time)
        self.max_steps = int(max_steps)
        self.trajectory_hasher = trajectory_hasher
        self.explicit_route_only = bool(explicit_route_only)
        self.exact_horizon = self.preserve_scheduled_start_time if exact_horizon is None else bool(exact_horizon)
        self.direction_choices = [STRAIGHT, TURN_AROUND, SLIGHT_RIGHT, RIGHT, SLIGHT_LEFT, LEFT]
        self.connection_info = connection_info
        self.route_controller = route_controller
        self.controlled_vehicles =  controlled_vehicles # dictionary of Vehicles by id
        self._vehicle_subscription_vars = (
            tc.VAR_ROAD_ID,
            tc.VAR_SPEED,
        )
        self._edge_subscription_vars = (tc.LAST_STEP_VEHICLE_NUMBER,)
        self._active_vehicle_subscriptions = set()
        #print(self.controlled_vehicles)

    def _initialize_edge_subscriptions(self):
        for edge_id in self.connection_info.edge_list:
            traci.edge.subscribe(edge_id, self._edge_subscription_vars)

    def _ensure_vehicle_subscriptions(self, vehicle_ids):
        for vehicle_id in vehicle_ids:
            if vehicle_id in self._active_vehicle_subscriptions:
                continue
            try:
                traci.vehicle.subscribe(vehicle_id, self._vehicle_subscription_vars)
                self._active_vehicle_subscriptions.add(vehicle_id)
            except traci.TraCIException:
                continue

    def _record_step(self):
        """Pass the state after a step to the ledger and the hasher."""
        time = float(traci.simulation.getTime())
        departed = traci.simulation.getDepartedIDList()
        arrived = traci.simulation.getArrivedIDList()
        teleport_started = traci.simulation.getStartingTeleportIDList()
        teleport_ended = traci.simulation.getEndingTeleportIDList()
        vehicle_ids = sorted(traci.vehicle.getIDList())
        edges = {vid: traci.vehicle.getRoadID(vid) for vid in vehicle_ids}
        speeds = {vid: float(traci.vehicle.getSpeed(vid)) for vid in vehicle_ids}

        if self.trip_ledger is not None:
            self.trip_ledger.record_step(
                time,
                departed=departed,
                arrived=arrived,
                teleport_started=teleport_started,
                teleport_ended=teleport_ended,
                teleporting=traci.vehicle.getTeleportingIDList(),
                observations={
                    vid: VehicleObservation(
                        edges[vid], speeds[vid], float(traci.vehicle.getAccumulatedWaitingTime(vid)))
                    for vid in vehicle_ids
                },
            )
        if self.trajectory_hasher is not None:
            self.trajectory_hasher.update_step(time, (
                (vid, edges[vid], traci.vehicle.getLaneID(vid), traci.vehicle.getLanePosition(vid), speeds[vid])
                for vid in vehicle_ids
            ))
            self.trajectory_hasher.update_events(time, {
                "departed": departed,
                "arrived": arrived,
                "teleport_start": teleport_started,
                "teleport_end": teleport_ended,
            })

    def run(self, verbose=True, return_stats=False, print_runtime_summary=True):
        """
        Runs the SUMO simulation.

        At each time-step, cars that have moved edges make a decision based on the user-supplied scheduler algorithm.

        Args:
            verbose: If False, suppress per-vehicle arrival and timeout prints.
            return_stats: If True, append a stats dictionary to the return tuple.
            print_runtime_summary: If True, print controller runtime summaries when available.

        Returns:
            By default: (total_time, number_reached_destination, deadlines_missed_count)
            If return_stats=True: (..., stats_dict)
        """
        total_time = 0
        end_number = 0
        deadlines_missed = []
        completed_travel_times = []
        arrived_controlled_ids = set()
        alive_at_step_cap_ids = set()
        step_limit_reached = False

        step = 0
        vehicles_to_direct = [] #  the batch of controlled vehicles passed to make_decisions()
        vehicle_IDs_in_simulation = set()
        controlled_vehicle_ids = set(self.controlled_vehicles.keys())

        simulation_get_min_expected = traci.simulation.getMinExpectedNumber
        simulation_get_arrived_ids = traci.simulation.getArrivedIDList
        simulation_step = traci.simulationStep
        vehicle_get_ids = traci.vehicle.getIDList
        vehicle_get_road = traci.vehicle.getRoadID
        vehicle_get_speed = traci.vehicle.getSpeed
        vehicle_set_color = traci.vehicle.setColor
        vehicle_set_route = traci.vehicle.setRoute
        vehicle_set_via = traci.vehicle.setVia
        vehicle_change_target = traci.vehicle.changeTarget
        vehicle_get_all_subscription_results = traci.vehicle.getAllSubscriptionResults
        edge_get_all_subscription_results = traci.edge.getAllSubscriptionResults
        self._active_vehicle_subscriptions = set()
        self._initialize_edge_subscriptions()
        # Only used by the opt-in modes, so legacy callers make no extra TraCI calls.
        record_steps = self.trip_ledger is not None or self.trajectory_hasher is not None

        try:
            while simulation_get_min_expected() > 0:
                # Sorted so that decisions never depend on set or TraCI order.
                vehicle_ids = sorted(vehicle_get_ids())
                self._ensure_vehicle_subscriptions([vid for vid in vehicle_ids if vid in controlled_vehicle_ids])
                vehicle_results = vehicle_get_all_subscription_results() or {}
                edge_results = edge_get_all_subscription_results() or {}

                # store edge vehicle counts in connection_info.edge_vehicle_count
                self.get_edge_vehicle_counts(edge_results=edge_results)
                #initialize vehicles to be directed
                vehicles_to_direct = []
                queued_ids = set()

                # iterate through vehicles currently in simulation
                for vehicle_id in vehicle_ids:

                    #should not be added because there is no corresponding -1, this makes edge_vehicle_count becomes the total number of vehicles that used to be on this edge.
                    #self.connection_info.edge_vehicle_count[traci.vehicle.getRoadID(vehicle_id)] += 1

                    # handle newly arrived controlled vehicles
                    if vehicle_id not in vehicle_IDs_in_simulation and vehicle_id in controlled_vehicle_ids:
                        vehicle_IDs_in_simulation.add(vehicle_id)
                        vehicle_set_color(vehicle_id, (255, 0, 0)) # set color so we can visually track controlled vehicles
                        if not self.preserve_scheduled_start_time:
                            self.controlled_vehicles[vehicle_id].start_time = float(step)#Use the detected release time as start time

                    if vehicle_id in controlled_vehicle_ids:
                        result = vehicle_results.get(vehicle_id) or {}
                        try:
                            current_edge = result.get(tc.VAR_ROAD_ID)
                            if current_edge is None:
                                current_edge = vehicle_get_road(vehicle_id)
                        except traci.TraCIException:
                            continue

                        if current_edge not in self.connection_info.edge_index_dict.keys():
                            continue
                        elif current_edge == self.controlled_vehicles[vehicle_id].destination:
                            continue

                        edge_changed = (current_edge != self.controlled_vehicles[vehicle_id].current_edge)

                        should_force_control = False
                        if hasattr(self.route_controller, "should_control_vehicle"):
                            try:
                                should_force_control = bool(
                                    self.route_controller.should_control_vehicle(
                                        vehicle_id,
                                        self.controlled_vehicles[vehicle_id],
                                        step,
                                    )
                                )
                            except Exception:
                                should_force_control = False

                        if edge_changed:
                            self.controlled_vehicles[vehicle_id].current_edge = current_edge

                        if (edge_changed or should_force_control) and vehicle_id not in queued_ids:
                            try:
                                current_speed = result.get(tc.VAR_SPEED)
                                if current_speed is None:
                                    current_speed = vehicle_get_speed(vehicle_id)
                            except traci.TraCIException:
                                continue
                            self.controlled_vehicles[vehicle_id].current_speed = float(current_speed)
                            vehicles_to_direct.append(self.controlled_vehicles[vehicle_id])
                            queued_ids.add(vehicle_id)
                #print(len(vehicles_to_direct))
                vehicle_decisions_by_id = self.route_controller.make_decisions(vehicles_to_direct, self.connection_info)
                live_vehicle_ids = set(vehicle_ids)
                # Tells the controller at once whether SUMO took the route. Reading the route
                # back later cannot tell a rejected request from one whose routes have merged.
                report_result = getattr(self.route_controller, "on_route_apply_result", None)
                for vehicle_id, route_decision in vehicle_decisions_by_id.items():
                    if vehicle_id in live_vehicle_ids:
                        is_edge_list = isinstance(route_decision, (list, tuple))
                        if self.explicit_route_only and not (is_edge_list and len(route_decision) >= 1):
                            raise TypeError("explicit_route_only needs an edge list for vehicle {}, got {!r}".format(
                                vehicle_id, route_decision))
                        try:
                            if is_edge_list and (len(route_decision) >= 2 or self.explicit_route_only):
                                # Preferred path: apply one contiguous explicit route.
                                vehicle_set_route(vehicle_id, list(route_decision))
                                self.controlled_vehicles[vehicle_id].local_destination = route_decision[-1]
                            else:
                                # Backward-compatible fallback for legacy controllers.
                                destination = self.controlled_vehicles[vehicle_id].destination
                                local_target_edge = route_decision
                                if local_target_edge != destination:
                                    vehicle_set_via(vehicle_id, [local_target_edge])
                                else:
                                    vehicle_set_via(vehicle_id, [])
                                vehicle_change_target(vehicle_id, destination)
                                self.controlled_vehicles[vehicle_id].local_destination = local_target_edge
                            if self.trip_ledger is not None or report_result is not None:
                                actual_route = list(traci.vehicle.getRoute(vehicle_id))
                            if self.trip_ledger is not None:
                                self.trip_ledger.record_route(
                                    traci.simulation.getTime(), vehicle_id, actual_route,
                                    requested=list(route_decision) if is_edge_list else [route_decision])
                        except traci.exceptions.TraCIException as err:
                            if self.trip_ledger is not None:
                                self.trip_ledger.record_route_failure(
                                    traci.simulation.getTime(), vehicle_id,
                                    list(route_decision) if is_edge_list else [route_decision], err)
                            if report_result is not None:
                                report_result(vehicle_id, route_decision, False, None)
                            # If SUMO cannot build a route to this local target from
                            # current lane/route context, keep the previous target and
                            # retry on the next control step.
                            continue
                        if report_result is not None:
                            # SUMO keeps the edges already driven in front of the new route.
                            requested_route = list(route_decision) if is_edge_list else [route_decision]
                            report_result(
                                vehicle_id, route_decision,
                                actual_route[-len(requested_route):] == requested_route, actual_route)
                    elif report_result is not None:
                        report_result(vehicle_id, route_decision, False, None)

                simulation_step()
                step += 1

                if self.preserve_scheduled_start_time:
                    for vehicle_id in traci.simulation.getDepartedIDList():
                        if vehicle_id in controlled_vehicle_ids:
                            self.controlled_vehicles[vehicle_id].actual_depart_time = float(step)
                if record_steps:
                    self._record_step()

                arrived_at_destination = simulation_get_arrived_ids()

                for vehicle_id in arrived_at_destination:
                    if vehicle_id not in controlled_vehicle_ids:
                        continue
                    if vehicle_id in arrived_controlled_ids:
                        continue
                    end_number += 1
                    arrived_controlled_ids.add(vehicle_id)
                    time_span = step - self.controlled_vehicles[vehicle_id].start_time
                    completed_travel_times.append(float(time_span))
                    total_time += time_span
                    miss = False
                    if step > self.controlled_vehicles[vehicle_id].deadline:
                        deadlines_missed.append(vehicle_id)
                        miss = True
                    if verbose:
                        print("Vehicle {} reaches the destination: {}, timespan: {}, deadline missed: {}"                                .format(vehicle_id, True, time_span, miss))
                    if hasattr(self.route_controller, "cleanup_vehicle_state"):
                        try:
                            self.route_controller.cleanup_vehicle_state(vehicle_id)
                        except Exception:
                            pass

                if step > self.max_steps or (self.exact_horizon and step == self.max_steps):
                    step_limit_reached = True
                    alive_at_step_cap_ids = set()
                    for vehicle_id in vehicle_get_ids():
                        if vehicle_id not in controlled_vehicle_ids:
                            continue
                        try:
                            current_edge = vehicle_get_road(vehicle_id)
                        except traci.TraCIException:
                            continue
                        if current_edge != self.controlled_vehicles[vehicle_id].destination:
                            alive_at_step_cap_ids.add(vehicle_id)
                    if verbose:
                        print('Ending due to timeout.')
                    break

            if self.trip_ledger is not None:
                self.trip_ledger.finalize_horizon(
                    traci.simulation.getTime(),
                    alive=vehicle_get_ids(),
                    teleporting=traci.vehicle.getTeleportingIDList(),
                )

        except ValueError as err:
            if self.trip_ledger is not None or self.trajectory_hasher is not None:
                raise # A run cut short by an error must not be scored as if it had finished.
            if verbose:
                print('Exception caught.')
                print(err)

        num_deadlines_missed = len(deadlines_missed)
        total_controlled = max(len(self.controlled_vehicles), 1)
        avg_travel_time = (float(total_time) / float(end_number)) if end_number > 0 else float('inf')
        p50_travel_time = (float(np.percentile(completed_travel_times, 50)) if completed_travel_times else float('inf'))
        p90_travel_time = (float(np.percentile(completed_travel_times, 90)) if completed_travel_times else float('inf'))
        if completed_travel_times:
            tail_travel_times = [tt for tt in completed_travel_times if tt >= p90_travel_time]
        else:
            tail_travel_times = []
        unfinished_count = int(len(alive_at_step_cap_ids))
        tail_vehicles_over_p90_count = int(len(tail_travel_times) + unfinished_count)
        tail_reference = (
            float(np.mean(tail_travel_times))
            if tail_travel_times else (p90_travel_time if np.isfinite(p90_travel_time) else float(step))
        )
        if unfinished_count > 0:
            # Treat unresolved controlled vehicles as long-tail outcomes when
            # summarizing frozen inference behavior.
            tail_reference = (
                (tail_reference * len(tail_travel_times)) + (float(step) * unfinished_count)
            ) / max(len(tail_travel_times) + unfinished_count, 1)
        p50_baseline = p50_travel_time if np.isfinite(p50_travel_time) else 0.0
        tail_completion_gap_steps = float(max(tail_reference - p50_baseline, 0.0))
        p95_to_p50_travel_ratio = (
            float(np.percentile(completed_travel_times, 95) / max(p50_travel_time, 1e-6))
            if completed_travel_times else float('inf')
        )
        stats = {
            'completion_rate': float(end_number) / float(total_controlled),
            'avg_travel_time': avg_travel_time,
            'p50_travel_time': p50_travel_time,
            'p90_travel_time': p90_travel_time,
            'deadlines_missed': num_deadlines_missed,
            'vehicles_reached_destination': int(end_number),
            'controlled_vehicle_count': int(len(self.controlled_vehicles)),
            'completed_travel_times': completed_travel_times,
            'step_limit_reached': bool(step_limit_reached),
            'alive_at_step_cap': int(len(alive_at_step_cap_ids)),
            'timeout_rate': float(len(alive_at_step_cap_ids)) / float(total_controlled),
            'tail_vehicles_over_p90_count': tail_vehicles_over_p90_count,
            'tail_completion_gap_steps': tail_completion_gap_steps,
            'p95_to_p50_travel_ratio': p95_to_p50_travel_ratio,
            'max_step': int(step),
        }

        if hasattr(self.route_controller, 'get_runtime_metrics'):
            try:
                stats['controller_runtime_metrics'] = self.route_controller.get_runtime_metrics()
            except Exception:
                pass

        if print_runtime_summary and hasattr(self.route_controller, 'format_runtime_metrics_summary'):
            try:
                for line in self.route_controller.format_runtime_metrics_summary():
                    print(line)
            except Exception:
                pass

        if return_stats:
            return total_time, end_number, num_deadlines_missed, stats
        return total_time, end_number, num_deadlines_missed

    def get_edge_vehicle_counts(self, edge_results=None):
        edge_results = edge_results or {}
        for edge in self.connection_info.edge_list:
            result = edge_results.get(edge) or {}
            count = result.get(tc.LAST_STEP_VEHICLE_NUMBER)
            if count is None:
                count = traci.edge.getLastStepVehicleNumber(edge)
            self.connection_info.edge_vehicle_count[edge] = int(count)
