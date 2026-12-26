"""What keeps failing is left alone: clusters, site preparations and work items, by name."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

STRIKES = 2  # failures in a row before a cluster is left alone
PAUSE_S = 2 * 3600.0
FOREVER = math.inf


@dataclass
class Health:
    """Failures in a row per name, and until when (a timestamp) a name that had too many is left alone."""

    strikes: dict[str, int] = field(default_factory=dict)
    blocked: dict[str, float] = field(default_factory=dict)

    def fail(self, name: str, now: float, *, strikes: int = STRIKES, pause_s: float = PAUSE_S) -> None:
        """Count a failure. The `strikes`-th in a row blocks the name for `pause_s`."""
        count = self.strikes.pop(name, 0) + 1
        if count >= strikes:
            self.blocked[name] = now + pause_s
        else:
            self.strikes[name] = count

    def succeed(self, name: str) -> None:
        """Forget the failures of a name."""
        self.strikes.pop(name, None)

    def ok(self, name: str, now: float) -> bool:
        """Whether a name may be used now."""
        return self.blocked.get(name, 0.0) <= now

    def left_alone(self, now: float) -> list[str]:
        """The names not to use now, sorted."""
        return sorted(name for name in self.blocked if not self.ok(name, now))
