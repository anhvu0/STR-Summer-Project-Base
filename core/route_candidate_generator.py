from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from core.candidate_metrics import (
    ROUTE_FEATURE_DIM_V1,
    SCHEMA_VERSIONS,
    CandidateMetrics,
    eta_flag_fields,
    jam_fraction,
    reserved_load,
    serialize_candidate,
)
from core.live_eta import LaneNetwork, LiveETAEstimator


@dataclass
class RouteCandidate:
    route_edges: List[str]
    features: np.ndarray
    route_index: int
    metrics: Optional[CandidateMetrics] = None
    # The shortest route of the set. Use this flag rather than position 0: filtering
    # or reordering a list keeps the flag but not the position.
    is_baseline: bool = False
    # G2 only: every feasible continuation starts with a U-turn, so taking one is
    # forced and not a choice. Set on all candidates of the set.
    only_uturn_feasible: bool = False


GENERATOR_MODES = ("G1", "G2")
# Distance reserved for one lane change when reporting lane_shift_margin_m.
_LANE_SHIFT_LENGTH_M = 10.0


# Feature layout:
#   0 length_norm, 1 eta_norm, 2 mean_density, 3 max_density,
#   4 first_edge_density, 5 edge_count_norm, 6 novelty_vs_previous_route,
#   7 eta_delta_vs_baseline, 8 length_delta_vs_baseline,
#   9 mean_density_relief_vs_baseline, 10 first_edge_relief_vs_baseline.
#
# The relative features are intentionally centered on the shortest-route
# baseline. The policy can then learn "sacrifice X seconds for Y congestion
# relief" instead of reacting to raw density in isolation.
#
# This is schema v1. Serialization lives in core/candidate_metrics.py; read
# candidate.metrics by name instead of indexing into the features.
ROUTE_FEATURE_DIM = ROUTE_FEATURE_DIM_V1

# Sentinel for the per-call density memo (see get_candidates). A bare ``None``
# default would be ambiguous because a density of ``0.0`` is a legitimate value.
_DENSITY_MISSING = object()


def baseline_index(candidates: Sequence[RouteCandidate], generator_mode: str = "G1") -> int:
    """Position of the baseline in a filtered list.

    G2 flags it. G1 keeps its historical meaning, position 0, because its filter can
    drop the flagged candidate. Position 0 is also used if a stall rule removed it.
    """
    if generator_mode == "G2":
        return next((i for i, candidate in enumerate(candidates) if candidate.is_baseline), 0)
    return 0


def pack_route_candidate_features(
    candidates: Sequence[RouteCandidate],
    route_k: int,
    route_feature_dim: int = ROUTE_FEATURE_DIM,
) -> np.ndarray:
    parts = []
    for candidate in list(candidates)[:int(route_k)]:
        parts.append(
            np.asarray(candidate.features, dtype=np.float32).reshape(int(route_feature_dim))
        )
    while len(parts) < int(route_k):
        parts.append(np.zeros(int(route_feature_dim), dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def filter_candidates_by_first_edges(
    candidates: Sequence[RouteCandidate],
    allowed_first_edges: Set[str],
) -> List[RouteCandidate]:
    return [
        candidate for candidate in candidates
        if len(candidate.route_edges) > 1 and candidate.route_edges[1] in allowed_first_edges
    ]


class RouteCandidateGenerator:
    """Generate k diverse candidate routes between two edges for route-level policy.

    ``generator_mode`` selects one of two algorithms:

    * G1 (default) is the historical one that existing checkpoints were trained on
      and is frozen. It picks the top k first; the caller then filters by feasible
      first edges. That can remove the shortest feasible route or every route, and
      candidates may drive back over the start edge.
    * G2 restricts the search to ``allowed_first_edges`` before picking the top k.
      The shortest feasible route is always candidate 0 with ``is_baseline=True``,
      no edge is ever repeated, and all relative metrics refer to that baseline. If
      more than one first turn is feasible, at least two are offered.

    With an estimator, ``pin_live_shortest`` also keeps the route with the lowest live
    ETA. Turn it off to get exactly the routes that a generator without an estimator
    offers, so that two arms differ only in how they score them. With k = 2 the pinned
    route takes precedence over a second first turn.

    In G2, ``allowed_first_edges=None`` means no restriction and an empty set means
    that nothing is feasible. G1 treats both as no restriction.
    """

    def __init__(
        self,
        connection_info,
        net=None,
        k_routes: int = 4,
        oversample: int = 8,
        max_route_length_m: float = 8000.0,
        lru_maxsize: int = 2048,
        density_deadband: float = 0.05,
        generator_mode: str = "G1",
        schema_version: str = "v1",
        live_eta_estimator: Optional[LiveETAEstimator] = None,
        pin_live_shortest: bool = True,
    ):
        if generator_mode not in GENERATOR_MODES:
            raise ValueError("generator_mode must be one of {}".format(GENERATOR_MODES))
        if schema_version not in SCHEMA_VERSIONS:
            raise ValueError("schema_version must be one of {}".format(SCHEMA_VERSIONS))
        self.generator_mode = generator_mode
        self.schema_version = schema_version
        self.live_eta_estimator = live_eta_estimator
        self.pin_live_shortest = bool(pin_live_shortest)
        self.connection_info = connection_info
        self.net = net
        self.k_routes = int(k_routes)
        self.oversample = int(oversample)
        self.max_route_length_m = float(max_route_length_m)
        self.density_deadband = max(float(density_deadband), 0.0)

        # Build adjacency: edge_id -> list of next_edge_ids (unique)
        self._adjacency: Dict[str, List[str]] = {}
        for edge_id, dir_map in connection_info.outgoing_edges_dict.items():
            seen: Set[str] = set()
            neighbors: List[str] = []
            for nxt in dir_map.values():
                if nxt not in seen:
                    seen.add(nxt)
                    neighbors.append(nxt)
            self._adjacency[edge_id] = neighbors

        self._length: Dict[str, float] = {
            e: max(float(connection_info.edge_length_dict.get(e, 5.0)), 5.0)
            for e in connection_info.edge_list
        }

        # Speed dict for ETA feature — max speed in m/s per edge
        self._speed: Dict[str, float] = {}
        if net is not None:
            for edge_id in connection_info.edge_list:
                try:
                    self._speed[edge_id] = max(float(net.getEdge(edge_id).getSpeed()), 1.0)
                except Exception:
                    self._speed[edge_id] = 8.33  # ~30 km/h fallback
        else:
            for edge_id in connection_info.edge_list:
                self._speed[edge_id] = 8.33

        self._raw_cache: Dict = {}
        self._lru_maxsize = int(lru_maxsize)
        self.lane_network = (
            live_eta_estimator.network if live_eta_estimator is not None
            else LaneNetwork(connection_info, net)
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_candidates(
        self,
        current_edge_id: str,
        destination_edge_id: str,
        edge_density_fn: Callable[[str], float],
        prev_route_edges: Optional[List[str]] = None,
        allowed_first_edges: Optional[Set[str]] = None,
        current_route_edges: Optional[Sequence[str]] = None,
        lane_index: Optional[int] = None,
        distance_to_end_m: Optional[float] = None,
        reserved_count_fn: Optional[Callable[[str], float]] = None,
        time_to_cap: float = 1.0,
    ) -> List[RouteCandidate]:
        """Return up to k_routes diverse candidates, including congestion-aware routes.

        The last five arguments only affect ``metrics``: the route being driven
        (default ``prev_route_edges``), the vehicle's lane and remaining distance on
        the current edge, the number of vehicles that reserved an edge, and the share
        of the horizon that is left.
        """
        # Per-call density memo. Within a single call the live edge density is frozen
        # (the reservation field is seeded only *after* the action is chosen), yet the
        # same edge is read many times: the density-aware Dijkstra cost functions touch
        # it on every relaxation, and route metrics + the greedy diversity selection
        # re-score the same paths repeatedly. Caching the raw lookup is bit-identical to
        # calling ``edge_density_fn`` every time -- it only removes redundant work.
        _raw_density_fn = edge_density_fn
        _density_memo: Dict[str, float] = {}

        def edge_density_fn(edge_id):
            value = _density_memo.get(edge_id, _DENSITY_MISSING)
            if value is _DENSITY_MISSING:
                value = _raw_density_fn(edge_id)
                _density_memo[edge_id] = value
            return value

        only_uturn = False
        if self.generator_mode == "G2":
            candidate_paths, only_uturn = self._feasible_paths(
                current_edge_id, destination_edge_id, edge_density_fn, allowed_first_edges)
        else:
            structural_paths = self._get_raw_paths_cached(current_edge_id, destination_edge_id)
            density_paths = self._compute_density_aware_paths(
                current_edge_id,
                destination_edge_id,
                edge_density_fn,
                structural_paths,
            )
            first_edge_paths = self._compute_allowed_first_edge_paths(
                current_edge_id,
                destination_edge_id,
                edge_density_fn,
                allowed_first_edges or set(),
            )
            candidate_paths = self._select_paths(
                self._dedupe_paths([*structural_paths, *first_edge_paths, *density_paths]),
                edge_density_fn,
                self.k_routes,
            )
        if not candidate_paths:
            return []
        candidate_paths = candidate_paths[: self.k_routes]

        all_metrics = self._candidate_metrics(
            candidate_paths,
            edge_density_fn,
            prev_route_edges=prev_route_edges,
            current_route_edges=current_route_edges if current_route_edges is not None else prev_route_edges,
            lane_index=lane_index,
            distance_to_end_m=distance_to_end_m,
            reserved_count_fn=reserved_count_fn,
            time_to_cap=time_to_cap,
        )
        return [
            RouteCandidate(
                route_edges=route_edges,
                features=serialize_candidate(metrics, self.schema_version, self.max_route_length_m),
                route_index=i,
                metrics=metrics,
                is_baseline=metrics.is_baseline,
                only_uturn_feasible=only_uturn,
            )
            for i, (route_edges, metrics) in enumerate(zip(candidate_paths, all_metrics))
        ]

    # ------------------------------------------------------------------
    # G2: feasibility first, then top k
    # ------------------------------------------------------------------

    def _feasible_paths(
        self,
        src: str,
        dst: str,
        edge_density_fn: Callable[[str], float],
        allowed_first_edges: Optional[Set[str]],
    ) -> Tuple[List[List[str]], bool]:
        """(selected paths with the baseline first, whether only U-turns are feasible)."""
        if src == dst:
            return [[src]], False
        outgoing = self._adjacency.get(src, [])
        first_edges = tuple(sorted(
            edge for edge in outgoing if allowed_first_edges is None or edge in allowed_first_edges))
        structural = self._get_feasible_structural_cached(src, dst, first_edges)
        if not structural:
            return [], False
        baseline = structural[0]
        by_first_edge = {path[1] for path in structural}
        only_uturn = all(self.lane_network.is_uturn(src, edge) for edge in by_first_edge)

        pinned = [baseline]
        if self.live_eta_estimator is not None and self.pin_live_shortest:
            pinned.append(self._dijkstra(
                src, dst, set(), first_edges=first_edges, arc_cost_fn=self.live_eta_estimator.arc_cost))

        length_density_cost, eta_density_cost, density = self._density_costs(edge_density_fn)
        pool = [*pinned, *structural]
        for cost_fn in (length_density_cost, eta_density_cost):
            pool.append(self._dijkstra(src, dst, set(), edge_cost_fn=cost_fn, first_edges=first_edges))
            for edge in sorted(by_first_edge):
                pool.append(self._dijkstra(src, dst, set(), edge_cost_fn=cost_fn, first_edges=(edge,)))
        for edge in sorted(baseline[1:-1], key=density, reverse=True)[:2]:
            pool.append(self._dijkstra(src, dst, {edge}, first_edges=first_edges))

        simple = [path for path in self._dedupe_paths(pool) if len(set(path)) == len(path)]
        # The pinned routes come first in the pool, so they are the first of ``simple``.
        pinned_count = len(self._dedupe_paths(pinned))
        selected = self._select_paths(simple, edge_density_fn, self.k_routes, pinned=pinned_count)
        if len({path[1] for path in selected}) == 1 and len(selected) > pinned_count:
            # The best routes all start with the same turn. Give the last free slot to
            # the best route with another one, preferably not a U-turn: otherwise a real
            # branch would look like no choice at all.
            others = [path for path in simple if path[1] != selected[0][1]]
            if others:
                selected[-1] = min(others, key=lambda path: (
                    self.lane_network.is_uturn(src, path[1]), self._path_dynamic_score(path, edge_density_fn)))
        return selected, only_uturn

    def _get_feasible_structural_cached(
        self, src: str, dst: str, first_edges: Tuple[str, ...],
    ) -> List[List[str]]:
        """Paths that do not depend on traffic. The shortest feasible one is first."""
        key = ("G2", src, dst, first_edges)
        cached = self._raw_cache.get(key)
        if cached is None:
            cached = self._compute_feasible_structural(src, dst, first_edges)
            if len(self._raw_cache) >= self._lru_maxsize:
                del self._raw_cache[next(iter(self._raw_cache))]
            self._raw_cache[key] = cached
        return cached

    def _compute_feasible_structural(
        self, src: str, dst: str, first_edges: Tuple[str, ...],
    ) -> List[List[str]]:
        baseline = self._dijkstra(src, dst, set(), first_edges=first_edges)
        if baseline is None:
            return []
        paths = [baseline, self._dijkstra(
            src, dst, set(), first_edges=first_edges,
            edge_cost_fn=lambda edge: self._length.get(edge, 5.0) / self._speed.get(edge, 8.33))]
        paths += [self._dijkstra(src, dst, set(), first_edges=(edge,)) for edge in first_edges]
        # Exclude rolling segments, starting after the source edge: excluding the
        # source has no effect and would waste an attempt.
        interior = baseline[1:-1]
        segment_len = max(1, math.ceil(len(interior) / max(self.oversample - 1, 1)))
        for start in range(0, len(interior), segment_len):
            paths.append(self._dijkstra(
                src, dst, set(interior[start:start + segment_len]), first_edges=first_edges))
        return self._dedupe_paths(paths)

    def _density_costs(self, edge_density_fn: Callable[[str], float]):
        """The two congestion-aware edge costs of G1, and the density they use."""
        def density(edge_id: str) -> float:
            return self._effective_density(min(self._raw_density(edge_density_fn, edge_id), 2.0))

        def length_density_cost(edge_id: str) -> float:
            return self._length.get(edge_id, 5.0) * (1.0 + 2.2 * density(edge_id))

        def eta_density_cost(edge_id: str) -> float:
            eta = self._length.get(edge_id, 5.0) / max(self._speed.get(edge_id, 8.33), 1.0)
            return eta * (1.0 + 1.8 * density(edge_id))

        return length_density_cost, eta_density_cost, density

    # ------------------------------------------------------------------
    # Cache layer for raw (unfeaturized) paths
    # ------------------------------------------------------------------

    def _get_raw_paths_cached(self, src: str, dst: str) -> List[List[str]]:
        key = (src, dst)
        cached = self._raw_cache.get(key)
        if cached is not None:
            return cached
        result = self._compute_raw_candidates_uncached(src, dst)
        # Simple LRU eviction: if over capacity, drop oldest (FIFO approximation)
        if len(self._raw_cache) >= self._lru_maxsize:
            oldest_key = next(iter(self._raw_cache))
            del self._raw_cache[oldest_key]
        self._raw_cache[key] = result
        return result

    def _compute_raw_candidates_uncached(self, src: str, dst: str) -> List[List[str]]:
        """Generate up to k diverse raw edge-ID paths from src to dst."""
        # Generate oversample candidate paths with penalized Dijkstra
        candidates: List[List[str]] = []
        excluded_segments: List[Set[str]] = [set()]   # first run: no exclusions

        baseline = self._dijkstra(src, dst, excluded_edges=set())
        if baseline is None:
            return []
        candidates.append(baseline)

        # For each subsequent attempt, exclude a rolling segment of the baseline
        # to force meaningfully different detours
        if len(baseline) > 2:
            segment_len = max(1, len(baseline) // max(self.oversample - 1, 1))
            for i in range(1, self.oversample):
                start = min((i - 1) * segment_len, len(baseline) - 2)
                end = min(start + segment_len, len(baseline) - 1)
                excluded = set(baseline[start:end])
                alt = self._dijkstra(src, dst, excluded_edges=excluded)
                if alt is not None:
                    candidates.append(alt)

        return self._select_diverse(self._dedupe_paths(candidates), self.k_routes)

    def _compute_allowed_first_edge_paths(
        self,
        src: str,
        dst: str,
        edge_density_fn: Callable[[str], float],
        allowed_first_edges: Set[str],
    ) -> List[List[str]]:
        """Generate candidate paths that deliberately cover feasible first turns."""
        if not allowed_first_edges or src == dst:
            return []
        outgoing = set(self._adjacency.get(src, []))
        paths: List[List[str]] = []

        def effective_density(edge_id: str) -> float:
            try:
                density = min(max(float(edge_density_fn(edge_id)), 0.0), 2.0)
            except Exception:
                density = 0.0
            return self._effective_density(density)

        def length_density_cost(edge_id: str) -> float:
            return self._length.get(edge_id, 5.0) * (1.0 + 2.2 * effective_density(edge_id))

        def eta_density_cost(edge_id: str) -> float:
            eta = self._length.get(edge_id, 5.0) / max(self._speed.get(edge_id, 8.33), 1.0)
            return eta * (1.0 + 1.8 * effective_density(edge_id))

        for first_edge in sorted(str(edge_id) for edge_id in allowed_first_edges):
            if first_edge not in outgoing:
                continue
            if first_edge == dst:
                paths.append([src, first_edge])
                continue
            for cost_fn in (None, length_density_cost, eta_density_cost):
                suffix = self._dijkstra(first_edge, dst, excluded_edges=set(), edge_cost_fn=cost_fn)
                if suffix:
                    paths.append([src, *suffix])
        return self._dedupe_paths(paths)

    # ------------------------------------------------------------------
    # Dijkstra with optional edge exclusion
    # ------------------------------------------------------------------

    def _dijkstra(
        self,
        src: str,
        dst: str,
        excluded_edges: Set[str],
        edge_cost_fn: Optional[Callable[[str], float]] = None,
        first_edges: Optional[Sequence[str]] = None,
        arc_cost_fn: Optional[Callable[[str, str], float]] = None,
    ) -> Optional[List[str]]:
        """Return shortest-cost path (list of edge IDs) from src to dst, or None.

        ``first_edges`` restricts the move out of ``src``. The search never returns
        to ``src``, so the result has no repeated edge. ``arc_cost_fn(u, v)``
        replaces the edge cost when the cost also depends on the turn.
        """
        if src == dst:
            return [src]
        if src not in self._adjacency:
            return None
        edge_cost = edge_cost_fn or (lambda edge_id: self._length.get(edge_id, 5.0))

        dist: Dict[str, float] = {src: 0.0}
        prev: Dict[str, Optional[str]] = {src: None}
        heap = [(0.0, src)]

        while heap:
            cost, u = heapq.heappop(heap)
            if cost > dist.get(u, math.inf):
                continue
            if u == dst:
                # Reconstruct path
                path: List[str] = []
                node: Optional[str] = dst
                while node is not None:
                    path.append(node)
                    node = prev[node]
                path.reverse()
                return path

            for v in self._adjacency.get(u, []):
                if v in excluded_edges:
                    continue
                if first_edges is not None and u == src and v not in first_edges:
                    continue
                step_cost = max(float(edge_cost(v) if arc_cost_fn is None else arc_cost_fn(u, v)), 1.0e-6)
                new_cost = cost + step_cost
                if new_cost < dist.get(v, math.inf):
                    dist[v] = new_cost
                    prev[v] = u
                    heapq.heappush(heap, (new_cost, v))

        return None

    def _compute_density_aware_paths(
        self,
        src: str,
        dst: str,
        edge_density_fn: Callable[[str], float],
        structural_paths: Sequence[List[str]],
    ) -> List[List[str]]:
        if src == dst:
            return [[src]]

        def density(edge_id: str) -> float:
            try:
                raw = min(max(float(edge_density_fn(edge_id)), 0.0), 2.0)
            except Exception:
                raw = 0.0
            return self._effective_density(raw)

        def length_density_cost(edge_id: str) -> float:
            return self._length.get(edge_id, 5.0) * (1.0 + 2.2 * density(edge_id))

        def eta_density_cost(edge_id: str) -> float:
            eta = self._length.get(edge_id, 5.0) / max(self._speed.get(edge_id, 8.33), 1.0)
            return eta * (1.0 + 1.8 * density(edge_id))

        paths = [
            self._dijkstra(src, dst, excluded_edges=set(), edge_cost_fn=length_density_cost),
            self._dijkstra(src, dst, excluded_edges=set(), edge_cost_fn=eta_density_cost),
        ]

        if structural_paths:
            baseline = structural_paths[0]
            avoid_edges = sorted(
                baseline[1:-1],
                key=density,
                reverse=True,
            )[:2]
            for edge_id in avoid_edges:
                paths.append(
                    self._dijkstra(src, dst, excluded_edges={edge_id})
                )

        return [path for path in paths if path]

    @staticmethod
    def _dedupe_paths(paths: Sequence[List[str]]) -> List[List[str]]:
        seen_tuples: Set[tuple] = set()
        unique: List[List[str]] = []
        for path in paths:
            if not path:
                continue
            key = tuple(path)
            if key in seen_tuples:
                continue
            seen_tuples.add(key)
            unique.append(list(path))
        return unique

    def _path_dynamic_score(
        self,
        path: List[str],
        edge_density_fn: Callable[[str], float],
    ) -> float:
        if not path:
            return math.inf
        length = sum(self._length.get(edge_id, 5.0) for edge_id in path)
        eta = sum(
            self._length.get(edge_id, 5.0) / max(self._speed.get(edge_id, 8.33), 1.0)
            for edge_id in path
        )
        densities = []
        for edge_id in path:
            try:
                raw_density = min(max(float(edge_density_fn(edge_id)), 0.0), 2.0)
            except Exception:
                raw_density = 0.0
            densities.append(self._effective_density(raw_density))
        mean_density = float(np.mean(densities)) if densities else 0.0
        max_density = float(max(densities)) if densities else 0.0
        return (
            0.45 * min(length / max(self.max_route_length_m, 1.0), 2.0)
            + 0.35 * min(eta / 4000.0, 2.0)
            + 0.55 * mean_density
            + 0.25 * max_density
        )

    def _select_paths(
        self,
        paths: Sequence[List[str]],
        edge_density_fn: Callable[[str], float],
        k: int,
        pinned: int = 1,
    ) -> List[List[str]]:
        """Pick k paths. The first ``pinned`` ones are always kept, in order."""
        remaining = self._dedupe_paths(paths)
        if len(remaining) <= int(k):
            return remaining

        # Keep the structural shortest route as candidate 0. Selfless routing
        # should compare detours against a stable selfish baseline rather than
        # letting small density noise reorder the whole action set.
        pinned = min(max(int(pinned), 1), int(k))
        selected: List[List[str]] = remaining[:pinned]
        remaining = remaining[pinned:]
        while remaining and len(selected) < int(k):
            def score(path: List[str]) -> float:
                diversity_bonus = 0.0
                if selected:
                    diversity_bonus = 0.18 * min(
                        self._jaccard_distance(path, chosen) for chosen in selected
                    )
                return self._path_dynamic_score(path, edge_density_fn) - diversity_bonus

            best_path = min(remaining, key=score)
            selected.append(best_path)
            remaining = [path for path in remaining if tuple(path) != tuple(best_path)]
        return selected

    # ------------------------------------------------------------------
    # Diversity selection (greedy max-Jaccard-distance)
    # ------------------------------------------------------------------

    @staticmethod
    def _jaccard_distance(a: List[str], b: List[str]) -> float:
        sa, sb = set(a), set(b)
        inter = len(sa & sb)
        union = len(sa | sb)
        return 1.0 - (inter / union if union > 0 else 1.0)

    def _select_diverse(self, paths: List[List[str]], k: int) -> List[List[str]]:
        """Greedy: keep the k most pairwise-diverse paths."""
        if len(paths) <= k:
            return paths
        selected = [paths[0]]   # start with shortest (paths[0] == baseline)
        remaining = paths[1:]
        while len(selected) < k and remaining:
            # Pick the path with maximum minimum distance to already-selected paths
            best_idx, best_score = 0, -1.0
            for i, p in enumerate(remaining):
                min_dist = min(self._jaccard_distance(p, s) for s in selected)
                if min_dist > best_score:
                    best_score = min_dist
                    best_idx = i
            selected.append(remaining.pop(best_idx))
        return selected

    # ------------------------------------------------------------------
    # Feature computation
    # ------------------------------------------------------------------

    def _effective_density(self, density: float) -> float:
        return max(float(density) - self.density_deadband, 0.0)

    @staticmethod
    def _raw_density(edge_density_fn: Callable[[str], float], edge_id: str) -> float:
        try:
            return max(float(edge_density_fn(edge_id)), 0.0)
        except Exception:
            return 0.0

    def _candidate_metrics(
        self,
        paths: Sequence[List[str]],
        edge_density_fn: Callable[[str], float],
        prev_route_edges: Optional[Sequence[str]],
        current_route_edges: Optional[Sequence[str]],
        lane_index: Optional[int],
        distance_to_end_m: Optional[float],
        reserved_count_fn: Optional[Callable[[str], float]],
        time_to_cap: float = 1.0,
    ) -> List[CandidateMetrics]:
        """Metrics of all candidates. ``paths[0]`` is the baseline."""
        network, estimator = self.lane_network, self.live_eta_estimator
        source = paths[0][0]
        prev_set = set(prev_route_edges or ())
        current = list(current_route_edges or ())
        if source in current:
            current = current[current.index(source):]
        current_set = set(current)
        if distance_to_end_m is None:
            distance_to_end_m = self._length.get(source, 5.0)

        results: List[CandidateMetrics] = []
        for index, route in enumerate(paths):
            lengths = [self._length.get(edge, 5.0) for edge in route]
            raw = [self._raw_density(edge_density_fn, edge) for edge in route]
            clipped = [min(value, 1.0) for value in raw]
            ahead, ahead_lengths = route[1:], lengths[1:]
            jam = [jam_fraction(value) for value in raw[1:]]
            length_m = float(sum(lengths))
            eta_ff_s = float(sum(
                length / self._speed.get(edge, 8.33) for edge, length in zip(route, lengths)))
            mean_raw, mean_clipped = float(np.mean(raw)), float(np.mean(clipped))
            first_raw = raw[1] if ahead else mean_raw
            first_clipped = clipped[1] if ahead else mean_clipped
            movements = list(zip(route, ahead))

            if estimator is not None:
                eta_live_s, flags = estimator.path_eta(route)
                queue_ratio = max((estimator.movement_queue_ratio(u, v) for u, v in movements), default=0.0)
                next_green = estimator.time_to_next_green(*movements[0]) if movements else 0.0
            else:
                eta_live_s, flags, queue_ratio, next_green = eta_ff_s, {"missing": True}, 0.0, 0.0

            loads = [0.0]
            if reserved_count_fn is not None and ahead:
                loads = [
                    reserved_load(
                        reserved_count_fn(edge), length * max(len(network.edge_lanes.get(edge, ())), 1))
                    for edge, length in zip(ahead, ahead_lengths)
                ]
            shifts = (
                network.lane_shifts(lane_index, *movements[0])
                if movements and lane_index is not None else 0
            )
            novelty = 0.0
            if prev_set:
                route_set = set(route)
                novelty = 1.0 - len(route_set & prev_set) / len(route_set | prev_set)
            overlap = 0.0
            if ahead:
                overlap = sum(
                    length for edge, length in zip(ahead, ahead_lengths) if edge in current_set
                ) / sum(ahead_lengths)

            # Differences refer to the first candidate, or to this one if it is the first.
            base = results[0] if results else None
            results.append(CandidateMetrics(
                length_m=length_m,
                eta_ff_s=eta_ff_s,
                eta_live_s=float(eta_live_s),
                edge_count=len(route),
                novelty_vs_prev=float(novelty),
                mean_density_raw=mean_raw,
                max_density_raw=max(raw),
                first_edge_density_raw=first_raw,
                jam_fraction_mean=(
                    sum(value * length for value, length in zip(jam, ahead_lengths)) / sum(ahead_lengths)
                    if ahead else 0.0
                ),
                jam_fraction_max=max(jam, default=0.0),
                jam_fraction_first=jam[0] if jam else 0.0,
                movement_queue_ratio=float(queue_ratio),
                eta_ff_delta_s=eta_ff_s - base.eta_ff_s if base else 0.0,
                eta_live_delta_s=float(eta_live_s) - base.eta_live_s if base else 0.0,
                length_delta_m=length_m - base.length_m if base else 0.0,
                mean_density_relief=base.mean_density_raw - mean_raw if base else 0.0,
                first_edge_relief=base.first_edge_density_raw - first_raw if base else 0.0,
                is_baseline=index == 0,
                is_current_route=bool(current) and route == current,
                overlap_with_current=overlap,
                contains_uturn=any(network.is_uturn(u, v) for u, v in movements),
                lane_shifts_required=int(shifts),
                lane_shift_margin_m=float(distance_to_end_m) - shifts * _LANE_SHIFT_LENGTH_M,
                serving_lane_count=len(network.serving_lanes.get(movements[0], ())) if movements else 1,
                min_lane_count=min((max(len(network.edge_lanes.get(e, ())), 1) for e in ahead), default=1),
                min_downstream_capacity=min((network.capacity(u, v) for u, v in movements), default=0.0),
                time_to_next_green_s=float(next_green),
                green_share=network.green_share(*movements[0]) if movements else 1.0,
                reserved_load_next2=max(loads[:2]),
                reserved_load_max=max(loads),
                time_to_cap=float(time_to_cap),
                legacy_mean_density=mean_clipped,
                legacy_max_density=max(clipped),
                legacy_first_edge_density=first_clipped,
                legacy_mean_density_relief=base.legacy_mean_density - mean_clipped if base else 0.0,
                legacy_first_edge_relief=base.legacy_first_edge_density - first_clipped if base else 0.0,
                **eta_flag_fields(flags),
            ))
        return results
