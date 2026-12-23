"""When a routed vehicle may change its route (F2 and F3 of Plan v3).

The replanner A4* and the learned policy use the same rules from here, so a
comparison between them tests only how a route is chosen.
"""

from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class AuthorityRules:
    """When a vehicle may change its route.

    The defaults are the historical cadence: the first decision on the 5th edge a
    vehicle is seen on, then every 5 edges, whether or not there was a choice.
    """

    epoch_edges: int = 5
    # Edge of the first decision, if it differs from epoch_edges. Unused with F2.
    first_decision_edge: Optional[int] = None
    # F2: the first decision comes as soon as two feasible candidates differ in their
    # next turn. An attempt that changes nothing does not use up the epoch.
    first_meaningful_branch: bool = False
    # F3
    min_dwell_s: float = 0.0  # Between two route changes.
    switch_gain_s: float = 0.0  # Live-ETA gain needed to leave the current route.
    stall_wait_s: Optional[float] = None  # Replan after this wait; ignores dwell and epoch.
    stall_retry_s: float = 10.0
    lane_support: bool = False  # Request the nearest lane that serves the next turn.
    retry_on_edge_s: float = 5.0  # F2: look again on the same edge, e.g. after a standing start.


LEGACY_CADENCE = AuthorityRules()
FIRST_BRANCH = AuthorityRules(first_meaningful_branch=True)  # A4e
# A4*: the execution package planned for the learned finalist (F2 + F3).
FINALIST_RULES = AuthorityRules(
    epoch_edges=1, first_meaningful_branch=True, min_dwell_s=20.0, switch_gain_s=15.0,
    stall_wait_s=60.0, lane_support=True)
# F3 without F2 keeps the late first decision, so that the two effects stay separate.
F3_ONLY = replace(FINALIST_RULES, first_meaningful_branch=False, first_decision_edge=5)


def rules_for(first_meaningful_branch: bool, f3_cadence: bool) -> AuthorityRules:
    if f3_cadence:
        return FINALIST_RULES if first_meaningful_branch else F3_ONLY
    return FIRST_BRANCH if first_meaningful_branch else LEGACY_CADENCE


def rules_for_bundle(bundle: str) -> AuthorityRules:
    """Rules of a finalist named by its bundle, such as "F1F2" or "F1F2F3".

    F1 (live ETA) and F4 (prior) do not change when a vehicle may decide.
    """
    parts = [bundle[i:i + 2] for i in range(0, len(bundle), 2)]
    if not parts or parts != sorted(set(parts)) or not set(parts) <= {"F1", "F2", "F3", "F4"}:
        raise ValueError("A bundle names F1 to F4 in ascending order, such as F1F2F3; got {!r}".format(bundle))
    return rules_for("F2" in parts, "F3" in parts)
