from controller.RouteController import RouteController
from core.Util import ConnectionInfo, Vehicle
import numpy as np
import traci
import math
import copy


class DijkstraPolicy(RouteController):

    def __init__(self, connection_info, weight_mode="distance"):
        super().__init__(connection_info)
        # "distance": free-flow shortest path (static baseline, T_static).
        # "traveltime": shortest path on live per-edge travel time, replanned at
        # the same per-edge-change cadence as the fleet's decision points, so it
        # sees exactly the congestion information the MAPPO controller does
        # (information-parity dynamic baseline, an instantaneous DUE proxy).
        self.weight_mode = weight_mode
        # Integrity counters (docs/fix_design_2026-12.md A2): a travel-time arm that never
        # reads a live weight is not the intended baseline.
        self._metrics = {
            "weight_mode": weight_mode,
            "dijkstra_searches": 0,
            "dynamic_weight_reads": 0,
            "dynamic_weight_fallbacks": 0,
            "local_targets_returned": 0,
        }

    def _edge_weight(self, edge_id):
        length = self.connection_info.edge_length_dict[edge_id]
        if self.weight_mode == "distance":
            return length
        # Live travel time = length / current mean speed, floored so an empty or
        # jammed edge stays finite; falls back to free-flow if the query fails.
        try:
            tt = float(traci.edge.getTraveltime(edge_id))
            if not math.isfinite(tt) or tt <= 0.0:
                raise ValueError
            self._metrics["dynamic_weight_reads"] += 1
            return tt
        except Exception:
            self._metrics["dynamic_weight_fallbacks"] += 1
            return length

    def get_runtime_metrics(self):
        return dict(self._metrics)

    def make_decisions(self, vehicles, connection_info):
        """
        make_decisions algorithm uses Dijkstra's Algorithm to find the shortest path to each individual vehicle's destination
        :param vehicles: list of vehicles on the map
        :param connection_info: information about the map (roads, junctions, etc)
        """
        local_targets = {}
        for vehicle in vehicles:
            #print("{}: current - {}, destination - {}".format(vehicle.vehicle_id, vehicle.current_edge, vehicle.destination))
            decision_list = []
            self._metrics["dijkstra_searches"] += 1
            unvisited = {edge: 1000000000 for edge in self.connection_info.edge_list} # map of unvisited edges
            visited = {} # map of visited edges
            current_edge = vehicle.current_edge

            current_distance = self._edge_weight(current_edge)
            unvisited[current_edge] = current_distance
            path_lists = {edge: [] for edge in self.connection_info.edge_list} #stores shortest path to each edge using directions
            while True:
                if current_edge not in self.connection_info.outgoing_edges_dict.keys():
                    continue
                for direction, outgoing_edge in self.connection_info.outgoing_edges_dict[current_edge].items():
                    if outgoing_edge not in unvisited:
                        continue
                    edge_length = self._edge_weight(outgoing_edge)
                    new_distance = current_distance + edge_length
                    if new_distance < unvisited[outgoing_edge]:
                        unvisited[outgoing_edge] = new_distance
                        current_path = copy.deepcopy(path_lists[current_edge])
                        current_path.append(direction)
                        path_lists[outgoing_edge] = copy.deepcopy(current_path)
                        #print("{} + {} : {} + {}".format(path_lists[current_edge], direction, path_edge_lists[current_edge], outgoing_edge))

                visited[current_edge] = current_distance
                del unvisited[current_edge]
                if not unvisited:
                    break
                if current_edge==vehicle.destination:
                    break
                possible_edges = [edge for edge in unvisited.items() if edge[1]]
                current_edge, current_distance = sorted(possible_edges, key=lambda x: x[1])[0]
                #print('{}:{}------------'.format(current_edge, current_distance))
            #current_edge = vehicle.current_edge


            for direction in path_lists[vehicle.destination]:
                decision_list.append(direction)

            local_targets[vehicle.vehicle_id] = self.compute_local_target(decision_list, vehicle)
            self._metrics["local_targets_returned"] += 1
        return local_targets
    
