"""The time of day, read here and nowhere else (the rule ``one-clock`` in ``.github/rules``).

The time is in UTC, so that a difference of two readings is right on the night the clocks change. Show it in
another zone with ``.astimezone(zone)``. How long something takes is ``time.monotonic``'s job. Stdlib only.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime


def now() -> datetime:
    """The current time, in UTC. It follows ``time.time``, the one a test replaces."""
    return datetime.fromtimestamp(time.time(), UTC)
