"""The critic's view of the whole network, shared by both training loops."""

from typing import Any, Mapping, Sequence

import numpy as np

CENTRAL_OBSERVATION_SIZE = 18
NO_PENDING = {"total_open": 0, "mean_age_all": 0.0, "max_age_all": 0.0, "active_monitoring_open": 0}


def build_central_observation(
    *,
    time_feature: float,
    max_steps: float,
    total_controlled: int,
    arrived_count: int,
    speeds: Sequence[float],
    waits: Sequence[float],
    remaining_etas: Sequence[float],
    density_stats: Sequence[float],
    vehicle_densities: Sequence[float],
    open_decision_count: int,
    reserved_agents_share: float = 0.0,
    pending: Mapping[str, Any] = NO_PENDING,
    pending_timeout_steps: float = 1.0,
    jam_density: float = 0.30,
    jam_speed: float = 2.0,
) -> np.ndarray:
    """``time_feature`` is the elapsed or the remaining share of the horizon.

    ``speeds``, ``waits`` and ``vehicle_densities`` have one entry per live controlled
    vehicle, the latter being the density of its edge. ``density_stats`` is the
    network's (mean, standard deviation, 95th percentile).
    """
    total = float(max(int(total_controlled), 1))
    timeout = max(float(pending_timeout_steps), 1.0)
    observation = np.zeros(CENTRAL_OBSERVATION_SIZE, dtype=np.float32)
    observation[0] = np.clip(time_feature, 0.0, 1.0)
    observation[1] = arrived_count / total
    observation[2] = len(speeds) / total
    observation[3] = pending["total_open"] / total
    observation[4] = max(int(open_decision_count), 0) / total
    if len(speeds):
        observation[5] = min(float(np.mean(speeds)) / 20.0, 1.0)
        observation[6] = min(float(np.std(speeds)) / 10.0, 1.0)
        observation[9] = min(float(np.mean(waits)) / 120.0, 1.0)
        observation[17] = float(
            np.mean(vehicle_densities) >= jam_density and np.mean(speeds) <= jam_speed)
    if len(remaining_etas):
        observation[7] = min(float(np.mean(remaining_etas)) / float(max_steps), 1.0)
        observation[8] = min(float(max(remaining_etas)) / float(max_steps), 1.0)
    observation[10:13] = np.clip(density_stats, 0.0, 1.0)
    observation[13] = np.clip(reserved_agents_share, 0.0, 1.0)
    observation[14] = min(pending["mean_age_all"] / timeout, 1.0)
    observation[15] = min(pending["max_age_all"] / timeout, 1.0)
    observation[16] = pending["active_monitoring_open"] / total
    return observation.reshape(1, -1)
