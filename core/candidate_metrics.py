"""Named physical metrics of a route candidate, and the serializers built on them.

Consumers read fields such as ``metrics.eta_live_delta_s`` instead of positions
such as ``features[7]``. Only this module knows the layout of a feature vector.

Two layouts exist:

* v1 (11 values) is exactly what the current checkpoints were trained on. Its
  densities are clipped at 1.0 vehicle/100 m/lane, about 7.5% of a full jam, so
  most busy roads look the same. It is kept only for those checkpoints.
* v2 (22 values) adds live travel time, an unsaturated jam fraction, queues,
  lane, signal and reservation information, and the time left until the horizon.

No SUMO, TraCI or torch dependency.
"""

import math
from dataclasses import dataclass, fields
from typing import Any, Dict, Mapping, Sequence

import numpy as np

ROUTE_FEATURE_DIM_V1 = 11
ROUTE_FEATURE_DIM_V2 = 22
SCHEMA_VERSIONS = ("v1", "v2")

DEFAULT_MAX_ROUTE_LENGTH_M = 8000.0
MAX_ROUTE_EDGES = 40.0
ETA_NORM_S = 4000.0
ETA_DELTA_SCALE_S = 120.0
LENGTH_DELTA_SCALE_M = 600.0

# A standing vehicle takes about 7.5 m, so 100 m of lane hold 13.3 vehicles.
JAM_SPACING_M = 7.5
JAM_FRACTION_PER_DENSITY = JAM_SPACING_M / 100.0
JAM_FRACTION_CAP = 1.5

LOG_DELTA_SCALE_S = 30.0
LOG_DELTA_MAX_S = 4000.0

RELIEF_MEAN_WEIGHT = 0.65
RELIEF_FIRST_WEIGHT = 0.35

FEATURE_NAMES_V1 = (
    "length_norm", "eta_norm", "mean_density", "max_density", "first_edge_density", "edge_count_norm",
    "novelty_vs_prev", "eta_delta", "length_delta", "mean_density_relief", "first_edge_relief",
)
FEATURE_NAMES_V2 = (
    "length_norm", "eta_live_log", "eta_live_delta_log", "eta_ff_delta_log",
    "jam_fraction_mean", "jam_fraction_max", "jam_fraction_first", "movement_queue_ratio",
    "mean_jam_relief", "first_edge_jam_relief",
    "is_baseline", "overlap_with_current", "contains_uturn",
    "lane_shifts_norm", "lane_shift_margin_norm",
    "time_to_next_green_norm", "green_share",
    "reserved_load_next2", "reserved_load_max", "eta_quality_problem",
    "serving_lane_count_norm", "time_to_cap",
)


@dataclass(frozen=True)
class CandidateMetrics:
    """One candidate route, in physical units.

    "Baseline" is the shortest route of the candidate set; every ``*_delta_*`` is
    candidate minus baseline and every ``*_relief`` is baseline minus candidate,
    so positive relief means less traffic than the baseline.

    Raw densities are vehicles per 100 m of lane. They are not clipped. The
    ``legacy_*`` fields hold the same quantities after the historical per-edge clip
    at 1.0; v1 needs them because a mean of clipped values cannot be recovered
    from an unclipped mean.
    """

    length_m: float
    eta_ff_s: float
    eta_live_s: float
    edge_count: int
    novelty_vs_prev: float = 0.0

    # Unweighted over all edges, including the current one.
    mean_density_raw: float = 0.0
    max_density_raw: float = 0.0
    first_edge_density_raw: float = 0.0  # First edge after the current one.

    # Without the current edge. Each edge is capped at 1.5; the mean is weighted by length.
    jam_fraction_mean: float = 0.0
    jam_fraction_max: float = 0.0
    jam_fraction_first: float = 0.0

    # Halting vehicles / storage on the serving lanes, for the worst movement of the route.
    movement_queue_ratio: float = 0.0

    eta_ff_delta_s: float = 0.0
    eta_live_delta_s: float = 0.0
    length_delta_m: float = 0.0
    mean_density_relief: float = 0.0
    first_edge_relief: float = 0.0

    is_baseline: bool = False
    is_current_route: bool = False
    overlap_with_current: float = 0.0  # Share of the length that is on the current route.
    contains_uturn: bool = False

    lane_shifts_required: int = 0  # To the nearest lane that serves the first movement.
    lane_shift_margin_m: float = 0.0  # Distance left after those lane changes.
    serving_lane_count: int = 1  # Lanes of the current edge that serve the first movement.
    min_lane_count: int = 1
    min_downstream_capacity: float = 0.0  # Prior discharge of the tightest movement, veh/s.

    time_to_next_green_s: float = 0.0
    green_share: float = 1.0
    reserved_load_next2: float = 0.0  # Reserved vehicles / storage, next two edges.
    reserved_load_max: float = 0.0
    # (H - t) / H, the same value the critic sees. Equal for all candidates of a decision.
    time_to_cap: float = 1.0

    eta_flag_empty: bool = False  # No vehicle on any edge ahead.
    eta_flag_censored: bool = False  # A queue delay reached its upper bound.
    eta_flag_missing: bool = False  # Free-flow time was used for lack of data.
    eta_flag_stale: bool = False

    legacy_mean_density: float = 0.0
    legacy_max_density: float = 0.0
    legacy_first_edge_density: float = 0.0
    legacy_mean_density_relief: float = 0.0
    legacy_first_edge_relief: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def time_to_cap(now: float, horizon: float) -> float:
    """(H - t) / H in [0, 1]: the time feature of schema v2 for actor and critic."""
    return min(max((float(horizon) - float(now)) / float(horizon), 0.0), 1.0)


def jam_fraction(raw_density: float) -> float:
    """Share of a full jam for a raw density, capped at 1.5."""
    return min(max(JAM_FRACTION_PER_DENSITY * float(raw_density), 0.0), JAM_FRACTION_CAP)


def log_eta_delta(delta_s: float, scale_s: float = LOG_DELTA_SCALE_S, max_s: float = LOG_DELTA_MAX_S) -> float:
    """sign(d) * log1p(|d| / scale) / log1p(max / scale).

    Strictly increasing up to +-max_s, where it reaches +-1, and constant beyond.
    """
    magnitude = min(abs(float(delta_s)), float(max_s))
    return math.copysign(math.log1p(magnitude / scale_s) / math.log1p(max_s / scale_s), delta_s)


def blended_density_relief(metrics: CandidateMetrics, legacy_clipped: bool = False) -> float:
    """Density relief against the baseline: 65% whole route, 35% first edge.

    ``legacy_clipped=True`` gives the value the positional readers use today. Pass
    it when converting one of them, so that the conversion changes no behavior.
    """
    if legacy_clipped:
        mean, first = metrics.legacy_mean_density_relief, metrics.legacy_first_edge_relief
    else:
        mean, first = metrics.mean_density_relief, metrics.first_edge_relief
    return RELIEF_MEAN_WEIGHT * mean + RELIEF_FIRST_WEIGHT * first


def named_features(features: Sequence[float], schema_version: str = "v1") -> Dict[str, float]:
    """Name the values of a serialized vector, for code that only has the array."""
    names = {"v1": FEATURE_NAMES_V1, "v2": FEATURE_NAMES_V2}[_checked(schema_version)]
    values = np.asarray(features).reshape(-1)
    if len(values) != len(names):
        raise ValueError("Schema {} has {} features, got {}".format(schema_version, len(names), len(values)))
    return {name: float(value) for name, value in zip(names, values)}


def legacy_values(candidate: Any) -> Dict[str, float]:
    """The v1 values of a candidate by name, whatever schema its features use.

    Accepts ``CandidateMetrics``, ``RouteCandidate`` or a v1 feature array. For the
    code that must keep its historical scale: Layer A, the legacy reward, telemetry.
    """
    metrics = candidate if isinstance(candidate, CandidateMetrics) else getattr(candidate, "metrics", None)
    if metrics is not None:
        return named_features(serialize_candidate_v1(metrics))
    return named_features(getattr(candidate, "features", candidate))


def legacy_density_relief(values: Mapping[str, float]) -> float:
    """``blended_density_relief`` of ``legacy_values``."""
    return RELIEF_MEAN_WEIGHT * values["mean_density_relief"] + RELIEF_FIRST_WEIGHT * values["first_edge_relief"]


def _checked(schema_version: str) -> str:
    if schema_version not in SCHEMA_VERSIONS:
        raise ValueError("schema_version must be one of {}, got {!r}".format(SCHEMA_VERSIONS, schema_version))
    return schema_version


def feature_dim(schema_version: str) -> int:
    return {"v1": ROUTE_FEATURE_DIM_V1, "v2": ROUTE_FEATURE_DIM_V2}[_checked(schema_version)]


def _clip(value: float, low: float, high: float) -> float:
    return min(max(float(value), low), high)


def serialize_candidate_v1(
    metrics: CandidateMetrics, max_route_length_m: float = DEFAULT_MAX_ROUTE_LENGTH_M,
) -> np.ndarray:
    """The historical layout, bit for bit. Pass the generator's ``max_route_length_m``."""
    return np.array([
        min(metrics.length_m / max(max_route_length_m, 1.0), 1.0),
        min(metrics.eta_ff_s / ETA_NORM_S, 1.0),
        metrics.legacy_mean_density,
        metrics.legacy_max_density,
        metrics.legacy_first_edge_density,
        min(metrics.edge_count / MAX_ROUTE_EDGES, 1.0),
        metrics.novelty_vs_prev,
        _clip(metrics.eta_ff_delta_s / ETA_DELTA_SCALE_S, -1.0, 1.0),
        _clip(metrics.length_delta_m / LENGTH_DELTA_SCALE_M, -1.0, 1.0),
        _clip(metrics.legacy_mean_density_relief, -1.0, 1.0),
        _clip(metrics.legacy_first_edge_relief, -1.0, 1.0),
    ], dtype=np.float32)


def serialize_candidate_v2(
    metrics: CandidateMetrics, max_route_length_m: float = DEFAULT_MAX_ROUTE_LENGTH_M,
) -> np.ndarray:
    """The 22-value layout of ``FEATURE_NAMES_V2``."""
    jam_cap = JAM_FRACTION_CAP
    return np.array([
        min(metrics.length_m / max(max_route_length_m, 1.0), 1.0),
        log_eta_delta(max(metrics.eta_live_s, 0.0)),
        log_eta_delta(metrics.eta_live_delta_s),
        log_eta_delta(metrics.eta_ff_delta_s),
        _clip(metrics.jam_fraction_mean, 0.0, jam_cap),
        _clip(metrics.jam_fraction_max, 0.0, jam_cap),
        _clip(metrics.jam_fraction_first, 0.0, jam_cap),
        _clip(metrics.movement_queue_ratio, 0.0, jam_cap),
        _clip(JAM_FRACTION_PER_DENSITY * metrics.mean_density_relief, -jam_cap, jam_cap),
        _clip(JAM_FRACTION_PER_DENSITY * metrics.first_edge_relief, -jam_cap, jam_cap),
        float(metrics.is_baseline),
        _clip(metrics.overlap_with_current, 0.0, 1.0),
        float(metrics.contains_uturn),
        _clip(metrics.lane_shifts_required / 4.0, 0.0, 1.0),
        _clip(metrics.lane_shift_margin_m / 100.0, -1.0, 1.0),
        _clip(metrics.time_to_next_green_s / 90.0, 0.0, 1.0),
        _clip(metrics.green_share, 0.0, 1.0),
        _clip(metrics.reserved_load_next2, 0.0, jam_cap),
        _clip(metrics.reserved_load_max, 0.0, jam_cap),
        (metrics.eta_flag_censored + metrics.eta_flag_missing + metrics.eta_flag_stale) / 3.0,
        _clip(metrics.serving_lane_count / 5.0, 0.0, 1.0),
        _clip(metrics.time_to_cap, 0.0, 1.0),
    ], dtype=np.float32)


def serialize_candidate(
    metrics: CandidateMetrics, schema_version: str = "v1",
    max_route_length_m: float = DEFAULT_MAX_ROUTE_LENGTH_M,
) -> np.ndarray:
    serializer = {"v1": serialize_candidate_v1, "v2": serialize_candidate_v2}[_checked(schema_version)]
    return serializer(metrics, max_route_length_m)


def pack_candidate_metrics(
    candidates: Sequence[Any], route_k: int, schema_version: str = "v1",
    max_route_length_m: float = DEFAULT_MAX_ROUTE_LENGTH_M,
) -> np.ndarray:
    """Concatenate the first ``route_k`` candidates, padded with zeros.

    Accepts ``CandidateMetrics`` or objects with a ``metrics`` attribute, such as
    ``RouteCandidate``.
    """
    packed = np.zeros((int(route_k), feature_dim(schema_version)), dtype=np.float32)
    for row, candidate in zip(packed, candidates):
        metrics = candidate if isinstance(candidate, CandidateMetrics) else candidate.metrics
        if metrics is None:
            raise ValueError("Candidate has no metrics: {!r}".format(candidate))
        row[:] = serialize_candidate(metrics, schema_version, max_route_length_m)
    return packed.reshape(-1)


def reserved_load(reserved_vehicles: float, lane_meters: float) -> float:
    """Reserved vehicles as a share of what the edge can store."""
    return max(float(reserved_vehicles), 0.0) * JAM_SPACING_M / max(float(lane_meters), JAM_SPACING_M)


def eta_flag_fields(flags: Mapping[str, bool]) -> Dict[str, bool]:
    """Map the flags of ``LiveETAEstimator.path_eta`` to field names."""
    return {"eta_flag_" + name: bool(flags.get(name, False)) for name in ("empty", "censored", "missing", "stale")}
