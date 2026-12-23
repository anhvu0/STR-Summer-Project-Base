"""Travel-time-only reward (Plan v3, section 8.3, with Option A for teleports).

A decision interval of k seconds costs ``c`` per second. If the trip fails at its end,
at time t_f, the vehicle also pays in advance for every second up to the horizon H:

    R = -c * G(k) - gamma^k * c * G(H - t_f)        G(n) = 1 + gamma + ... + gamma^(n-1)

Because G(k) + gamma^k * G(m) = G(k + m), a trip that fails costs exactly as much as
one that is stuck until H, for every gamma and every failure time. At gamma = 1 the
rewards of a vehicle add up to -c * (ledger cost - seconds before its first decision).

With ``stall_extra`` = e, every second spent waiting beyond 60 s costs an extra
e * c. From the first teleport on, which already rules out a clean arrival, every
second is charged at (1 + e) * c, the most that a stuck vehicle can pay, whether the
vehicle moves or not. The same rate applies after a failure. So neither failing nor
being teleported and driving on is ever cheaper than staying stuck until H.

No simulator dependency. Times are whole seconds of the TraCI clock.
"""

from dataclasses import dataclass
from typing import Iterable, Optional

STALL_WAIT_S = 60.0


def discounted_seconds(seconds: int, gamma: float) -> float:
    """G(n): the discounted number of seconds in an interval of n seconds."""
    seconds = max(int(seconds), 0)
    return float(seconds) if gamma == 1.0 else (1.0 - gamma ** seconds) / (1.0 - gamma)


@dataclass(frozen=True)
class CleanRewardConfig:
    gamma: float = 1.0
    cost_per_second: float = 0.01
    horizon: int = 4000
    stall_extra: float = 0.0

    def __post_init__(self):
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        if self.cost_per_second <= 0 or self.horizon <= 0 or self.stall_extra < 0:
            raise ValueError("cost_per_second and horizon must be positive, stall_extra not negative")

    def interval_reward(self, start: float, end: float, failed: bool = False,
                        stalled_at: Iterable[float] = (), teleported_at: Optional[float] = None) -> float:
        """Reward of the interval [start, end).

        ``stalled_at`` holds the start of every second in which the vehicle had been
        waiting for more than 60 s; seconds outside the interval are ignored. From
        ``teleported_at`` on, every second counts as such a second, once.
        """
        reward = -self.cost_per_second * discounted_seconds(round(end - start), self.gamma)
        if self.stall_extra > 0:
            switch = end if teleported_at is None else min(max(teleported_at, start), end)
            extra = sum(self.gamma ** (second - start) for second in stalled_at if start <= second < switch)
            extra += self.gamma ** (switch - start) * discounted_seconds(round(end - switch), self.gamma)
            reward -= self.stall_extra * self.cost_per_second * extra
        if failed:
            reward += self.gamma ** round(end - start) * self.failure_liability(end)
        return reward

    def failure_liability(self, failed_at: float) -> float:
        """Lambda: the cost of staying unfinished from ``failed_at`` until H."""
        return -(1.0 + self.stall_extra) * self.cost_per_second * discounted_seconds(
            round(self.horizon - failed_at), self.gamma)
