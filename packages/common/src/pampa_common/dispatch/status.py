"""The progress of a launcher, for a person watching.

The launcher writes its status file every cycle, and `python3 status.py FILE` prints it as a short report.
Standard library only, so a frontend runs it with its own python3.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pampa_common.dispatch.state import State

PARIS = ZoneInfo("Europe/Paris")
WINDOW_S = 3600.0
BAR = 30


class Report(TypedDict):
    """The status file: units done and in all, jobs, speed, end, and what needs attention."""

    name: str
    updated: str
    done: int
    total: int
    groups: Mapping[str, Sequence[int]]  # per group: done, total
    jobs: Mapping[str, Sequence[int]]  # per `site/cluster`: running, waiting
    left_alone: Sequence[str]
    silent: Sequence[str]
    full: Sequence[str]
    given_up: Sequence[str]
    rate_per_hour: float | None
    end: str | None


def record(history: Sequence[tuple[float, int]], now: float, done: int) -> list[tuple[float, int]]:
    """The samples (time, units done) of the last WINDOW_S, with this one."""
    return [*((when, count) for when, count in history if now - when <= WINDOW_S), (now, done)]


def _rate(history: Sequence[tuple[float, int]], now: float, done: int) -> float | None:
    """Units done per hour since the oldest sample, None when it is too early to tell."""
    if not history or now <= history[0][0]:
        return None
    since, before = history[0]
    return (done - before) * 3600 / (now - since)


def _clusters(state: State) -> dict[str, list[int]]:
    """Per `site/cluster`: the jobs running and waiting."""
    counts: dict[str, list[int]] = {}
    for job in sorted(state.jobs, key=lambda job: job.place):
        counts.setdefault(job.place, [0, 0])[not job.started] += 1
    return counts


def summary(
    name: str,
    groups: Mapping[str, tuple[int, int]],
    state: State,
    now: datetime,
    *,
    silent: Sequence[str],
    full: Sequence[str] = (),
    given_up: Sequence[str] = (),
) -> Report:
    """What the report shows: units done and in all, jobs, speed, end, and what needs attention."""
    done, total = (sum(pair[n] for pair in groups.values()) for n in (0, 1))
    rate = _rate(state.history, now.timestamp(), done)
    return {
        "name": name,
        "updated": _minute(now),
        "done": done,
        "total": total,
        "groups": groups,
        "jobs": _clusters(state),
        "left_alone": state.health.left_alone(now.timestamp()),
        "silent": list(silent),
        "full": list(full),
        "given_up": list(given_up),
        "rate_per_hour": rate,
        "end": _minute(now + timedelta(hours=(total - done) / rate)) if rate else None,
    }


def _minute(moment: datetime) -> str:
    """Paris time to the minute, as 2026-11-17 12:30."""
    return moment.astimezone(PARIS).strftime("%Y-%m-%d %H:%M")


def _bar(done: int, total: int) -> str:
    share = done / total if total else 0.0
    filled = round(share * BAR)
    return f"[{'#' * filled}{'.' * (BAR - filled)}] {100 * share:5.1f}%  {done}/{total}"


def _jobs(jobs: Mapping[str, Sequence[int]]) -> list[str]:
    running, waiting = (sum(counts[n] for counts in jobs.values()) for n in (0, 1))
    return [
        "",
        f"jobs running {running}, waiting {waiting}",
        *(f"  {place:<22}{counts[0]:>3} running {counts[1]:>3} waiting" for place, counts in jobs.items()),
    ]


def _speed(data: Report) -> str:
    if data["rate_per_hour"] is None:
        return "speed: measuring..."
    return f"speed: {data['rate_per_hour']:.0f} per hour, done around {data['end'] or '-'} (Paris)"


def notes(data: Report) -> list[str]:
    """What needs attention, one line each."""
    notes = {
        "left alone after failures": data["left_alone"],
        "no answer from": data["silent"],
        "nothing new there, storage nearly full": data["full"],
        "given up, tried again by the next start": data["given_up"],
    }
    return [f"{what}: {', '.join(names)}" for what, names in notes.items() if names]


def render(data: Report) -> str:
    """The status file as text, for a terminal."""
    groups = [f"  {group:<15}{_bar(*pair)}" for group, pair in data["groups"].items() if group]
    return "\n".join(
        [
            f"{data['name']}, at {data['updated']} (Paris)",
            _bar(data["done"], data["total"]),
            *groups,
            *_jobs(data["jobs"]),
            "",
            _speed(data),
            *notes(data),
        ]
    )


def main(argv: Sequence[str]) -> None:
    """Command line: print a launcher's status file."""
    path = Path(argv[0]).expanduser()
    if path.exists():
        print(render(cast("Report", json.loads(path.read_text(encoding="utf-8")))))
    else:
        print(f"no status yet: the launcher writes {path} after its first cycle")


if __name__ == "__main__":
    main(sys.argv[1:])
