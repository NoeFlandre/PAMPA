"""The storage quota of a home: how much may still be written, from what `quota -w` prints on a frontend.

A user may go over the soft limit for some days, then every write fails, those of the running jobs included.
So a launcher keeps RESERVE_GB free under that limit, for logs and what else the user runs,
on top of the results that the work already given out will write.
"""

from __future__ import annotations

import math

RESERVE_GB = 1.0
KB_PER_GB = 1_000_000
NO_QUOTA = ": none"


def room_gb(printed: str) -> float | None:
    """The space left under the soft limit, of the fullest file system. None when nothing can be read.

    A line reads `<file system> <KB used> <soft limit> <hard limit>...`, with a star after what is over.
    """
    rows = filter(_is_quota, map(str.split, printed.splitlines()))
    unread = math.inf if NO_QUOTA in printed else None
    return min((_left_kb(row) / KB_PER_GB for row in rows), default=unread)


def _left_kb(row: list[str]) -> int:
    return int(row[2]) - int(row[1].rstrip("*"))


def _is_quota(row: list[str]) -> bool:
    """Whether a line gives the use and the limit of a file system. A limit of 0 is no limit."""
    counts = [word.rstrip("*") for word in row[1:3]]
    return len(counts) == 2 and all(word.isdigit() for word in counts) and counts[1] != "0"  # noqa: PLR2004
