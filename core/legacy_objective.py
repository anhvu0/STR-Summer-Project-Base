"""The legacy shaped reward on the matched executor: arm L0 of Plan v3.

L0 uses the harness, candidates, triggers and ledger of the clean arms and differs from
them only in the reward. The formulas are those of ``RLTrainingPipeline``, called with
the state that the matched rollout sees:

* every second on the network: time, density, marginal pressure, externality, team and
  tail-delay terms (``compute_pending_step_reward``), undiscounted within an interval;
* every decision: the route-balance reward of the chosen candidate;
* the end of the trip: the arrival reward of ``compute_reward``, or the penalty that the
  junction stack used for that kind of failure.

Terms that describe junction heuristics have no counterpart here: pending latency, lane
change deferrals, coordination pressure, route mismatch and hard braking.
"""

from bisect import bisect_right
from collections import defaultdict
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import traci

from core.trip_ledger import Outcome

TELEPORT_ASSISTED_ARRIVAL_PENALTY = 8.0


class LegacyObjective:
    """Collects the legacy reward of one episode. Use a new object for every episode."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self._vehicles: Dict[str, SimpleNamespace] = {}
        self._last_edge: Dict[str, str] = {}
        self._steps: Dict[str, Tuple[List[float], List[float]]] = defaultdict(lambda: ([], []))
        self._arrivals: Dict[str, float] = {}

    def begin_step(self, policy, step: float) -> None:
        """Charge the last second to every controlled vehicle on the network."""
        pipeline = self.pipeline
        pipeline._density_mean = float(policy._density_mean)
        present = [vid for vid in traci.vehicle.getIDList() if vid in policy.vehicles]
        slowness = {}
        for vid in present:
            edge = traci.vehicle.getRoadID(vid)
            if edge in policy.connection_info.edge_index_dict:
                self._last_edge[vid] = edge
                slowness[vid] = float(np.clip(
                    1.0 - max(traci.vehicle.getSpeed(vid), 0.0) / pipeline.team_reward_speed_norm, 0.0, 1.0))
        pipeline._fleet_slowness_by_vehicle = slowness
        pipeline._fleet_delay_rate = float(np.mean(list(slowness.values()))) if slowness else 0.0
        for vid in present:
            edge = self._last_edge.get(vid)
            if edge is None:
                continue
            if vid not in self._vehicles:  # The first second on the network starts now.
                self._vehicles[vid] = SimpleNamespace(
                    vehicle_id=vid, destination=policy.vehicles[vid].destination, start_time=step)
                continue
            times, rewards = self._steps[vid]
            times.append(step)
            rewards.append(pipeline.compute_pending_step_reward(
                self._vehicles[vid], edge, elapsed=1, step=step,
                externality_penalty=max(pipeline._edge_density(edge), 0.0)))

    def decision_reward(self, candidates: Sequence[Any], index: int) -> float:
        return float(self.pipeline._route_candidate_balance_components(candidates, index)["reward"])

    def arrived(self, vehicle_id: str, step: float) -> None:
        vehicle = self._vehicles[vehicle_id]
        self._arrivals[vehicle_id] = float(self.pipeline.compute_reward(
            vehicle, vehicle.destination, vehicle.destination, step, arrived=True,
            reached_global_destination=True)[0])

    def interval_reward(self, node, end: float, outcome: Outcome, final: bool) -> float:
        """Reward of the decision ``node`` until ``end``, its last interval if ``final``."""
        times, rewards = self._steps[node.vehicle_id]
        reward = node.decision_reward + sum(rewards[bisect_right(times, node.time):bisect_right(times, end)])
        return float(reward + (self._terminal(node.vehicle_id, outcome) if final else 0.0))

    def _terminal(self, vehicle_id: str, outcome: Outcome) -> float:
        pipeline = self.pipeline
        if outcome in (Outcome.ARRIVED_CLEAN, Outcome.ARRIVED_AFTER_TELEPORT):
            if vehicle_id not in self._arrivals:
                # StrSumo ignores errors while it cleans up after an arrival.
                raise RuntimeError("No arrival reward was computed for vehicle {}".format(vehicle_id))
            reward = self._arrivals[vehicle_id]
            if outcome is Outcome.ARRIVED_CLEAN:
                return reward
            return pipeline._clip_reward(reward - TELEPORT_ASSISTED_ARRIVAL_PENALTY)
        if outcome is Outcome.TELEPORTED_PAST_DESTINATION:
            return pipeline._clip_reward(pipeline.teleport_penalty)
        if outcome is Outcome.UNFINISHED:
            return pipeline._clip_reward(pipeline.pending_timeout_penalty)
        return pipeline._clip_reward(pipeline.stale_disappeared_penalty)
