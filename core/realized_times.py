"""Travel times that routes really had, rebuilt from the edges that vehicles drove.

A vehicle realizes only one of its candidate routes. To rank all candidates of one
decision, each is followed edge by edge: the time on an edge is that of the vehicles
that entered it at about the moment the route would have, and turned the same way. Both
routes of a comparison are measured like this, also the one that was taken. A route with
an edge that nobody drove at that time has no realized time.
"""

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ARRIVED = None  # Next "edge" of a vehicle whose trip ends.


class TraversalTimes:
    def __init__(self, window_s: float = 120.0, nearest: int = 5):
        self.window_s = float(window_s)
        self.nearest = int(nearest)
        self._on: Dict[str, Tuple[str, float]] = {}
        self._times: Dict[Tuple[str, Optional[str]], List[Tuple[float, float]]] = defaultdict(list)
        self._sorted: Dict[Tuple[str, Optional[str]], Tuple[np.ndarray, np.ndarray]] = {}

    def observe(self, now: float, edges: Mapping[str, str], arrived: Iterable[str] = (),
                teleported: Iterable[str] = ()) -> None:
        """Edge of every vehicle at ``now``. IDs of junctions start with ":" and are skipped.

        A teleported vehicle did not drive, so its current edge gives no time.
        """
        for vid in teleported:
            self._on.pop(vid, None)
        for vid in arrived:
            self._leave(vid, ARRIVED, now)
        for vid, edge in edges.items():
            if not edge or edge.startswith(":"):
                continue
            current = self._on.get(vid)
            if current is None or current[0] != edge:
                self._leave(vid, edge, now)
                self._on[vid] = (edge, now)

    def _leave(self, vid: str, following: Optional[str], now: float) -> None:
        current = self._on.pop(vid, None)
        if current is not None:
            self._times[(current[0], following)].append((current[1], now - current[1]))
            self._sorted.pop((current[0], following), None)

    def path_time(self, route: Sequence[str], start: float) -> Optional[float]:
        """Seconds to drive ``route`` for a vehicle that enters its first edge at ``start``."""
        now = float(start)
        for movement in zip(route, [*route[1:], ARRIVED]):
            if movement not in self._times:
                return None
            if movement not in self._sorted:
                rows = np.asarray(sorted(self._times[movement]), dtype=float)
                self._sorted[movement] = rows[:, 0], rows[:, 1]
            entered, seconds = self._sorted[movement]
            distance = np.abs(entered - now)
            closest = np.argsort(distance, kind="stable")[:self.nearest]
            closest = closest[distance[closest] <= self.window_s]
            if not len(closest):
                return None
            now += float(seconds[closest].mean())
        return now - float(start)

    def realized_decisions(self, decisions: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Add ``realized_s`` to every candidate of every decision; None if unknown."""
        return [dict(decision, candidates=[
            dict(candidate, realized_s=self.path_time(candidate["route"], decision["time"]))
            for candidate in decision["candidates"]]) for decision in decisions]
