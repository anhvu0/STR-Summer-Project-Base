import math
from collections import Counter, deque
from typing import Deque, Dict, Iterable, Optional, Tuple


def is_aba_bounce(history: Iterable[str]) -> bool:
    seq = list(history)
    return len(seq) >= 3 and seq[-1] == seq[-3] and seq[-2] != seq[-1]


def has_short_cycle_repeat(history: Iterable[str], max_cycle_len: int = 4) -> bool:
    seq = list(history)
    n = len(seq)
    for cycle_len in range(2, min(max_cycle_len, n // 2) + 1):
        if seq[-cycle_len:] == seq[-2 * cycle_len:-cycle_len]:
            return True
    return False


def dead_end_reentry_count(
    history: Iterable[str],
    edge_out_degree: Dict[str, int],
    dead_end_max_out: int = 0,
) -> int:
    counts = Counter(history)
    return sum(
        max(count - 1, 0)
        for edge, count in counts.items()
        if edge_out_degree.get(edge, 0) <= dead_end_max_out
    )


def has_long_horizon_revisit(
    history: Iterable[str],
    min_horizon: int = 5,
    max_horizon: int = 12,
    subseq_len: int = 2,
) -> bool:
    seq = list(history)
    n = len(seq)
    if n < (min_horizon + 1):
        return False
    anchor = seq[-1]
    start = max(0, n - max_horizon - 1)
    end = max(0, n - min_horizon)
    if anchor in seq[start:end]:
        return True
    if subseq_len <= 0 or n < (subseq_len + min_horizon):
        return False
    tail = tuple(seq[-subseq_len:])
    for i in range(start, max(start, end - subseq_len + 1)):
        if tuple(seq[i:i + subseq_len]) == tail:
            return True
    return False


def has_revisit_without_progress_history(
    history: Iterable[Tuple[str, float, float]],
    progress_slack: float = 20.0,
    best_distance_seen: Optional[float] = None,
) -> bool:
    """
    True if the last edge was visited before and the vehicle is still not closer.

    ``history`` holds ``(edge, step, remaining_distance)``, oldest first. Remaining
    distance is measured at that moment, so it may include the position on the edge.
    Progress means beating the best distance seen before by at least
    ``progress_slack`` metres. ``best_distance_seen`` adds a best value from before
    the start of ``history``, for callers that only keep a short window.

    Repeated entries for one continuous stay on an edge are a single visit.
    """
    visits = list(history)
    if not visits:
        return False
    current, _, current_dist = visits[-1]
    # Skip the current stay: only leaving the edge and coming back is a revisit.
    last_other = len(visits) - 1
    while last_other >= 0 and visits[last_other][0] == current:
        last_other -= 1
    if not any(edge == current for edge, _, _ in visits[:last_other + 1]):
        return False
    if not math.isfinite(current_dist):
        return False
    earlier = [distance for _, _, distance in visits[:last_other + 1] if math.isfinite(distance)]
    if best_distance_seen is not None and math.isfinite(best_distance_seen):
        earlier.append(best_distance_seen)
    if not earlier:
        return False
    return current_dist > min(earlier) - float(progress_slack)


def has_revisit_without_progress(
    history: Iterable[object],
    edge_distance_lookup: Optional[Dict[str, float]] = None,
    progress_slack: float = 20.0,
    best_distance_seen: Optional[float] = None,
) -> bool:
    """
    True if the last edge is a revisit that brought no progress to the destination.

    ``history`` holds edge IDs, looked up in ``edge_distance_lookup``, or
    ``(edge, step, remaining_distance)`` tuples (see the function above).

    With edge IDs, the distance of an edge is a constant. Coming back to an edge
    therefore always means standing where the vehicle stood before, so every
    revisit with a known distance fires, and an edge seen for the first time never
    does. The old code subtracted the edge's distance from itself, always got 0 and
    never fired. Use tuples to tell a revisit with progress from one without.
    """
    seq = list(history)
    if seq and isinstance(seq[-1], tuple):
        return has_revisit_without_progress_history(seq, progress_slack, best_distance_seen)
    if not edge_distance_lookup or len(seq) < 3:
        return False
    return has_revisit_without_progress_history(
        [(edge, index, edge_distance_lookup.get(edge, float("inf"))) for index, edge in enumerate(seq)],
        progress_slack,
        best_distance_seen,
    )


def transition_signal(
    history: Deque[str],
    current_edge: str,
    edge_out_degree: Dict[str, int],
    edge_distance_lookup: Optional[Dict[str, float]] = None,
    progress_slack: float = 20.0,
    detect_revisits: bool = True,
) -> Dict[str, bool]:
    """Loop signals of moving to ``current_edge``.

    ``detect_revisits=False`` replays the behavior before revisit detection worked:
    ``revisit_without_progress`` never fired.
    """
    probe = deque(history, maxlen=history.maxlen)
    probe.append(current_edge)
    current_out_degree = int(edge_out_degree.get(current_edge, 0))
    return {
        "aba_bounce": is_aba_bounce(probe),
        "short_cycle": has_short_cycle_repeat(probe),
        "dead_end_reentry": dead_end_reentry_count(probe, edge_out_degree) > 0,
        "forced_corridor": current_out_degree == 1,
        "long_horizon_loop": has_long_horizon_revisit(probe),
        "revisit_without_progress": detect_revisits and has_revisit_without_progress(
            probe,
            edge_distance_lookup=edge_distance_lookup,
            progress_slack=progress_slack,
        ),
    }


def would_worsen_distance(
    current_distance: float,
    next_distance: float,
    slack: float,
) -> bool:
    if current_distance == float("inf"):
        return False
    if next_distance == float("inf"):
        return True
    return (next_distance - current_distance) > slack


def short_horizon_trap_score(
    start_edge: str,
    candidate_edge: str,
    destination: str,
    outgoing_lookup: Dict[str, Dict[str, str]],
    edge_distance_lookup: Optional[Dict[str, float]] = None,
    recent_history: Optional[Iterable[str]] = None,
    horizon_steps: int = 3,
    progress_slack: float = 20.0,
) -> float:
    """
    Heuristic trap-corridor score for fallback ranking:
    higher = more loop-prone / weak-progress corridor.
    """
    history = list(recent_history or [])
    score = 0.0
    max_depth = max(1, min(int(horizon_steps), 3))
    best_known_dist = (
        edge_distance_lookup.get(start_edge, float("inf"))
        if edge_distance_lookup else float("inf")
    )

    probe_edge = candidate_edge
    for depth in range(1, max_depth + 1):
        out_map = outgoing_lookup.get(probe_edge, {}) or {}
        out_degree = len(out_map)
        dist = edge_distance_lookup.get(probe_edge, float("inf")) if edge_distance_lookup else float("inf")

        if probe_edge != destination and out_degree == 0:
            score += 10.0 / depth
            break
        if probe_edge != destination and out_degree == 1:
            score += 4.0 / depth

        if probe_edge in history[-8:]:
            score += 5.0 / depth

        if (
            edge_distance_lookup
            and best_known_dist != float("inf")
            and dist != float("inf")
            and (dist - best_known_dist) >= float(progress_slack)
        ):
            score += 6.0 / depth

        if edge_distance_lookup and dist != float("inf"):
            best_known_dist = min(best_known_dist, dist)

        # Deterministic look-ahead path: follow min-distance successor.
        next_edges = [nxt for nxt in out_map.values() if nxt]
        if not next_edges:
            break
        if edge_distance_lookup:
            finite_next = [e for e in next_edges if edge_distance_lookup.get(e, float("inf")) != float("inf")]
            if finite_next:
                probe_edge = min(finite_next, key=lambda e: edge_distance_lookup.get(e, float("inf")))
            else:
                probe_edge = sorted(next_edges)[0]
        else:
            probe_edge = sorted(next_edges)[0]

    return float(score)
