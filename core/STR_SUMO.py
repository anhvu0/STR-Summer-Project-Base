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
from core.vehicle_outcomes import (
    CAPPED,
    COMPLETED_STATES,
    OUTCOME_PROTOCOL_VERSION,
    IntegrityError,
    RouteEndTracker,
    assert_no_vehicle_removal,
    executed_prefix_report,
    demand_roster_from_files,
    initial_route_ends_from_files,
    route_files_of_sumo,
)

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


def build_runtime_sumocfg(sumocfg_path, fast_mode=False):
    resolved_path = os.path.abspath(sumocfg_path)
    if not fast_mode:
        return resolved_path

    runtime_path = os.path.splitext(resolved_path)[0] + ".fast.sumocfg"
    tree = ET.parse(resolved_path)
    root = tree.getroot()
    for output_node in list(root.findall("output")):
        root.remove(output_node)
    tree.write(runtime_path, encoding="utf-8", xml_declaration=False)
    return runtime_path

class StrSumo:
    def __init__(self, route_controller, connection_info, controlled_vehicles):
        """
        :param route_controller: object that implements the scheduling algorithm for controlled vehicles
        :param connection_info: object that includes the map information
        :param controlled_vehicles: a dictionary that includes the vehicles under control
        """
        self.direction_choices = [STRAIGHT, TURN_AROUND, SLIGHT_RIGHT, RIGHT, SLIGHT_LEFT, LEFT]
        self.connection_info = connection_info
        self.route_controller = route_controller
        self.controlled_vehicles =  controlled_vehicles # dictionary of Vehicles by id
        self._vehicle_subscription_vars = (
            tc.VAR_ROAD_ID,
            tc.VAR_SPEED,
            tc.VAR_ROUTE_ID,
            tc.VAR_ROUTE_INDEX,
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

    def run(self, verbose=True, return_stats=False, print_runtime_summary=True):
        """
        Runs the SUMO simulation.

        At each time-step, cars that have moved edges make a decision based on the user-supplied scheduler algorithm.

        Outcome accounting follows core/vehicle_outcomes.py (docs/fix_design_2026-12.md, F2/A1):
        a controlled vehicle counts as arrived only when SUMO arrives it at the end of a route
        whose last edge is its destination. A SUMO arrival anywhere else is ``ended_elsewhere``
        and is never counted as completed or given a travel time (plan.md P12). A simulator
        error is re-raised (plan.md R3); callers never score an aborted run.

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
        completed_travel_times_scheduled = []
        arrived_controlled_ids = set()
        ended_elsewhere_ids = set()
        alive_at_step_cap_ids = set()
        step_limit_reached = False
        decision_counters = {
            "decision_requests": 0,
            "decisions_returned": 0,
            "apply_attempts": 0,
            "apply_success": 0,
            "apply_failures": 0,
            "teleport_interruptions": 0,
            "control_skipped_unobserved": 0,
        }

        step = 0
        vehicles_to_direct = [] #  the batch of controlled vehicles passed to make_decisions()
        vehicle_IDs_in_simulation = set()
        controlled_vehicle_ids = set(self.controlled_vehicles.keys())
        # Scheduled departures are captured before start_time is overwritten on first sight
        # (legacy behaviour kept for the controllers' elapsed-time observation, design A1).
        scheduled_depart = {
            vid: float(getattr(v, "start_time", 0.0) or 0.0) for vid, v in self.controlled_vehicles.items()
        }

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
        get_starting_teleports = getattr(traci.simulation, "getStartingTeleportIDList", lambda: ())
        get_ending_teleports = getattr(traci.simulation, "getEndingTeleportIDList", lambda: ())
        self._active_vehicle_subscriptions = set()
        self._initialize_edge_subscriptions()

        assert_no_vehicle_removal(traci)
        demand_files = route_files_of_sumo(traci)
        demand_roster, demand_has_flows = demand_roster_from_files(demand_files)
        tracker = RouteEndTracker(
            {vid: (v.destination, scheduled_depart[vid]) for vid, v in self.controlled_vehicles.items()},
            get_route=traci.vehicle.getRoute,
            get_route_id=traci.vehicle.getRouteID,
            get_route_index=traci.vehicle.getRouteIndex,
            # A vehicle inserted and arrived within one step is never observed; its initial
            # route end comes from the demand files (Codex impl review round 1).
            initial_route_end=initial_route_ends_from_files(demand_files, controlled_vehicle_ids),
        )
        self.outcome_tracker = tracker
        aborted = False

        try:
            while simulation_get_min_expected() > 0:
                vehicle_ids = set(vehicle_get_ids())
                live_controlled = vehicle_ids & controlled_vehicle_ids
                self._ensure_vehicle_subscriptions(live_controlled)
                vehicle_results = vehicle_get_all_subscription_results() or {}
                edge_results = edge_get_all_subscription_results() or {}

                # store edge vehicle counts in connection_info.edge_vehicle_count
                self.get_edge_vehicle_counts(edge_results=edge_results)
                #initialize vehicles to be directed
                vehicles_to_direct = []
                queued_ids = set()

                # Route and progress tracking for every live controlled vehicle (also on
                # internal or destination edges), before any control filtering.
                for vehicle_id in live_controlled:
                    result = vehicle_results.get(vehicle_id) or {}
                    try:
                        route_id = result.get(tc.VAR_ROUTE_ID)
                        if route_id is None:
                            route_id = traci.vehicle.getRouteID(vehicle_id)
                        route_index = result.get(tc.VAR_ROUTE_INDEX)
                        if route_index is None:
                            route_index = traci.vehicle.getRouteIndex(vehicle_id)
                        road_id = result.get(tc.VAR_ROAD_ID)
                        if road_id is None:
                            road_id = vehicle_get_road(vehicle_id)
                        lane_id = None
                        if not tracker.tracks[vehicle_id].seen:
                            lane_id = traci.vehicle.getLaneID(vehicle_id)
                    except traci.TraCIException:
                        continue
                    tracker.observe(vehicle_id, route_id, route_index, road_id, step, lane_id=lane_id)

                # iterate through vehicles currently in simulation
                for vehicle_id in vehicle_ids:

                    #should not be added because there is no corresponding -1, this makes edge_vehicle_count becomes the total number of vehicles that used to be on this edge.
                    #self.connection_info.edge_vehicle_count[traci.vehicle.getRoadID(vehicle_id)] += 1

                    # handle newly arrived controlled vehicles
                    if vehicle_id not in vehicle_IDs_in_simulation and vehicle_id in controlled_vehicle_ids:
                        vehicle_IDs_in_simulation.add(vehicle_id)
                        vehicle_set_color(vehicle_id, (255, 0, 0)) # set color so we can visually track controlled vehicles
                        self.controlled_vehicles[vehicle_id].start_time = float(step)#Use the detected release time as start time

                    if vehicle_id in controlled_vehicle_ids and not tracker.tracks[vehicle_id].seen:
                        # Its route could not be read this step: do not reroute a vehicle whose
                        # route evidence the tracker does not hold (Codex impl review round 2).
                        decision_counters["control_skipped_unobserved"] += 1
                        continue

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
                decision_counters["decision_requests"] += len(vehicles_to_direct)
                vehicle_decisions_by_id = self.route_controller.make_decisions(vehicles_to_direct, self.connection_info)
                decision_counters["decisions_returned"] += len(vehicle_decisions_by_id or {})
                live_vehicle_ids = vehicle_ids
                for vehicle_id, route_decision in vehicle_decisions_by_id.items():
                    if vehicle_id in live_vehicle_ids:
                        decision_counters["apply_attempts"] += 1
                        try:
                            if isinstance(route_decision, (list, tuple)) and len(route_decision) >= 2:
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
                            decision_counters["apply_success"] += 1
                        except traci.exceptions.TraCIException:
                            # If SUMO cannot build a route to this local target from
                            # current lane/route context, keep the previous target and
                            # retry on the next control step.
                            decision_counters["apply_failures"] += 1
                            continue

                # Controllers may set routes themselves (MAPPO does): re-read the route of every
                # vehicle that was offered a decision, before the simulation moves.
                for vehicle_id in queued_ids:
                    tracker.refresh(vehicle_id, step)
                for vehicle_id in (vehicle_decisions_by_id or {}):
                    if vehicle_id not in queued_ids:
                        tracker.refresh(vehicle_id, step)

                simulation_step()
                step += 1

                starting_teleports = [v for v in get_starting_teleports() if v in controlled_vehicle_ids]
                tracker.teleport_start(starting_teleports)
                tracker.teleport_end(get_ending_teleports())
                arrived_at_destination = simulation_get_arrived_ids()
                # A teleport is not an end state (design A5): the controller releases the
                # vehicle's open commitments so an off-road vehicle does not steer others, and the
                # vehicle starts afresh where it reappears.
                arrived_now = set(arrived_at_destination)
                for vehicle_id in starting_teleports:
                    if vehicle_id in arrived_now:
                        continue
                    decision_counters["teleport_interruptions"] += 1
                    self.controlled_vehicles[vehicle_id].current_edge = None
                    if hasattr(self.route_controller, "on_teleport_start"):
                        self.route_controller.on_teleport_start(vehicle_id)

                for vehicle_id in arrived_at_destination:
                    if vehicle_id not in controlled_vehicle_ids:
                        continue
                    if vehicle_id in arrived_controlled_ids or vehicle_id in ended_elsewhere_ids:
                        continue
                    outcome_state = tracker.arrive(vehicle_id, step)
                    if hasattr(self.route_controller, "cleanup_vehicle_state"):
                        try:
                            self.route_controller.cleanup_vehicle_state(vehicle_id)
                        except Exception:
                            pass
                    if outcome_state not in COMPLETED_STATES:
                        ended_elsewhere_ids.add(vehicle_id)
                        if verbose:
                            print("Vehicle {} ended its route away from its destination at step {}".format(vehicle_id, step))
                        continue
                    end_number += 1
                    arrived_controlled_ids.add(vehicle_id)
                    time_span = step - self.controlled_vehicles[vehicle_id].start_time
                    completed_travel_times.append(float(time_span))
                    completed_travel_times_scheduled.append(float(step) - scheduled_depart[vehicle_id])
                    total_time += time_span
                    miss = False
                    if step > self.controlled_vehicles[vehicle_id].deadline:
                        deadlines_missed.append(vehicle_id)
                        miss = True
                    if verbose:
                        print("Vehicle {} reaches the destination: {}, timespan: {}, deadline missed: {}"                                .format(vehicle_id, True, time_span, miss))

                live_after_step = set(vehicle_get_ids())
                vanished = tracker.check_vanished(
                    live_controlled, live_after_step, arrived_at_destination, step)
                if vanished:
                    raise IntegrityError(
                        "controlled vehicles left the simulation without arriving: {}".format(sorted(vanished)[:5]))

                if step > MAX_SIMULATION_STEPS:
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

        except ValueError as err:
            # Legacy code swallowed this and returned partial statistics (plan.md R3).
            aborted = True
            self.aborted = True
            raise

        final_states = tracker.finalize(step)
        outcome_summary = tracker.summary()
        # Unfinished = every intended vehicle not finished at the end (still driving, off-road in a
        # teleport, on its final edge, or never inserted), from the final outcomes.
        alive_at_step_cap_ids = {vid for vid, st in final_states.items() if st == CAPPED}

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
            # Outcome contract (docs/fix_design_2026-12.md A1).
            'aborted': bool(aborted),
            'outcome_protocol': OUTCOME_PROTOCOL_VERSION,
            'final_state_by_vehicle': final_states,
            'ended_elsewhere': int(len(ended_elsewhere_ids)),
            'avg_travel_time_scheduled': (
                float(np.mean(completed_travel_times_scheduled)) if completed_travel_times_scheduled else float('inf')),
            'completed_travel_times_scheduled': completed_travel_times_scheduled,
        }
        stats.update(outcome_summary)
        stats.update(decision_counters)
        # Opportunity for the integrity gate, independent of controller counters: vehicles seen on
        # a fork from which their destination stays reachable along two or more successors.
        outgoing = getattr(self.connection_info, "outgoing_edges_dict", None)
        if outgoing is not None:
            stats['vehicles_with_choice_opportunity'] = tracker.choice_opportunities(
                {e: list(d.values()) for e, d in outgoing.items()})
        stats['scheduled_depart_by_vehicle'] = dict(scheduled_depart)
        stats['demand_roster'] = None if demand_has_flows else demand_roster
        commit_log = getattr(self.route_controller, "actor_commit_log", None)
        if commit_log is not None:
            stats.update({"exec_" + k: v for k, v in executed_prefix_report(tracker, commit_log).items()})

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
