from controller.RouteController import RouteController
from core.Util import ConnectionInfo, Vehicle
import numpy as np
import traci
import heapq
import math
import copy


FALLBACK_SPEED_MPS = 8.33
WEIGHT_MODES = ("distance", "freeflow_time", "traveltime", "live_eta")


class DijkstraPolicy(RouteController):
    """
    Shortest path to each vehicle's destination, under one of these weights:

    - "distance": edge length (static baseline, T_static; arm A0).
    - "freeflow_time": length / speed limit, in seconds (arm A0t).
    - "traveltime": SUMO's live per-edge travel time, replanned at the same
      per-edge-change cadence as the fleet's decision points, so it sees exactly
      the congestion information the MAPPO controller does (information-parity
      dynamic baseline, an instantaneous DUE proxy).
    - "live_eta": LiveETAEstimator, i.e. smoothed driving time plus the queue delay
      of every turn (arm A3). Needs live_eta_estimator.

    explicit_route=False returns one local target about 140 m ahead and lets SUMO fill
    in the path (historical behavior). explicit_route=True returns the whole edge list
    [current_edge, ..., destination]. A vehicle without any path is left out of the
    result and keeps its route.
    """

    def __init__(self, connection_info, weight_mode="distance", explicit_route=False,
                 live_eta_estimator=None, net=None):
        super().__init__(connection_info)
        if weight_mode not in WEIGHT_MODES:
            raise ValueError("weight_mode must be one of {}, got {!r}".format(WEIGHT_MODES, weight_mode))
        if weight_mode == "live_eta" and live_eta_estimator is None:
            raise ValueError("weight_mode='live_eta' needs a live_eta_estimator")
        self.weight_mode = weight_mode
        self.explicit_route = bool(explicit_route)
        self.live_eta_estimator = live_eta_estimator
        # Speed limits come from net or from the estimator's network. ConnectionInfo has none.
        self._speed_limits = {}
        if net is not None:
            self._speed_limits = {e: float(net.getEdge(e).getSpeed()) for e in connection_info.edge_list}
        elif live_eta_estimator is not None:
            self._speed_limits = dict(live_eta_estimator.network.speed_limit)
        elif weight_mode == "freeflow_time":
            raise ValueError("weight_mode='freeflow_time' needs net or live_eta_estimator for speed limits")
        self._cached_step = None
        self._weight_cache = {}

    def refresh_step_cache(self, step):
        """
        Drop the edge weights of an earlier step and update the estimator. Live weights
        are read once per edge and step; make_decisions() calls this by itself.
        """
        if step is None or step != self._cached_step:
            self._weight_cache = {}
            self._cached_step = step
        if self.live_eta_estimator is not None and step is not None:
            self.live_eta_estimator.update(step, traci)

    def _free_flow_time(self, edge_id):
        speed = self._speed_limits.get(edge_id, FALLBACK_SPEED_MPS)
        if not math.isfinite(speed) or speed <= 0.0:
            speed = FALLBACK_SPEED_MPS
        return self.connection_info.edge_length_dict[edge_id] / speed

    def _edge_weight(self, edge_id):
        if self.weight_mode == "distance":
            return self.connection_info.edge_length_dict[edge_id]
        weight = self._weight_cache.get(edge_id)
        if weight is None:
            weight = self._compute_edge_weight(edge_id)
            self._weight_cache[edge_id] = weight
        return weight

    def _compute_edge_weight(self, edge_id):
        """Seconds to drive one edge. Turn delays are added in _arc_weight."""
        if self.weight_mode == "freeflow_time":
            return self._free_flow_time(edge_id)
        if self.weight_mode == "live_eta":
            return self.live_eta_estimator.edge_travel_time(edge_id)[0]
        # Live travel time = length / current mean speed, floored so an empty or
        # jammed edge stays finite; falls back to free-flow seconds if the query fails.
        try:
            tt = float(traci.edge.getTraveltime(edge_id))
            if not math.isfinite(tt) or tt <= 0.0:
                raise ValueError
            return tt
        except Exception:
            return self._free_flow_time(edge_id)

    def _arc_weight(self, from_edge, to_edge):
        weight = self._edge_weight(to_edge)
        if self.weight_mode == "live_eta":
            weight += self.live_eta_estimator.queue_delay(from_edge, to_edge)[0]
        return weight

    def shortest_route(self, start_edge, destination):
        """
        Edge IDs of the best route including both ends, or None. Never repeats an edge.
        Equal costs are resolved by edge ID, so the result does not depend on dict order.
        """
        if start_edge == destination:
            return [start_edge]
        best = {start_edge: 0.0}
        previous = {}
        done = set()
        heap = [(0.0, start_edge)]
        while heap:
            cost, edge = heapq.heappop(heap)
            if edge in done:
                continue
            done.add(edge)
            if edge == destination:
                route = [edge]
                while route[-1] != start_edge:
                    route.append(previous[route[-1]])
                return route[::-1]
            for successor in sorted(set(self.connection_info.outgoing_edges_dict.get(edge, {}).values())):
                if successor in done:
                    continue
                new_cost = cost + self._arc_weight(edge, successor)
                if new_cost < best.get(successor, math.inf):
                    best[successor] = new_cost
                    previous[successor] = edge
                    heapq.heappush(heap, (new_cost, successor))
        return None

    def _route_directions(self, route):
        directions = []
        for edge, successor in zip(route, route[1:]):
            outgoing = self.connection_info.outgoing_edges_dict[edge]
            directions.append(next(d for d, target in outgoing.items() if target == successor))
        return directions

    def _current_step(self):
        try:
            return float(traci.simulation.getTime())
        except Exception:
            return None  # Not connected: never reuse cached weights.

    def make_decisions(self, vehicles, connection_info):
        """
        make_decisions algorithm uses Dijkstra's Algorithm to find the shortest path to each individual vehicle's destination
        :param vehicles: list of vehicles on the map
        :param connection_info: information about the map (roads, junctions, etc)
        """
        if self.weight_mode != "distance" or self.live_eta_estimator is not None:
            # Before any early return: the estimator has to see every step.
            self.refresh_step_cache(self._current_step())
        local_targets = {}
        if self.explicit_route or self.weight_mode in ("freeflow_time", "live_eta"):
            for vehicle in vehicles:
                route = self.shortest_route(vehicle.current_edge, vehicle.destination)
                if route is None:
                    continue
                local_targets[vehicle.vehicle_id] = (
                    route if self.explicit_route
                    else self.compute_local_target(self._route_directions(route), vehicle))
            return local_targets
        for vehicle in vehicles:
            #print("{}: current - {}, destination - {}".format(vehicle.vehicle_id, vehicle.current_edge, vehicle.destination))
            decision_list = []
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
        return local_targets
    
