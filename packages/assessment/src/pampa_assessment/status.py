"""Print the controller's status file as a small dashboard.

Usage on a frontend, with ``PYTHONPATH=gr-eval/code/src``:
``python3 -m pampa_assessment.status gr-eval/status.json``.
Standard library only.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

BAR_WIDTH = 40


def bar(done: int, total: int) -> str:
    """Return a text progress bar."""
    filled = BAR_WIDTH * done // total
    return "#" * filled + "." * (BAR_WIDTH - filled)


def eta_text(updated: str, hours: float | None) -> str:
    """Return the estimated finish time, or a dash when there is no rate yet."""
    if hours is None:
        return "-"
    finish = datetime.fromisoformat(updated) + timedelta(hours=hours)
    return f"{finish:%a %H:%M} (in {hours:.1f} h)"


def render(status: dict[str, Any]) -> str:
    """Return the dashboard text for one status dict."""
    done, total = status["done"], status["total"]
    lines = [
        f"PAMPA 100k eval   updated {status['updated']}",
        f"[{bar(done, total)}] {done:,} / {total:,} ({100 * done / total:.1f}%)",
        (
            f"rate {status['rate_per_hour']:,} sentences/h   "
            f"ETA {eta_text(status['updated'], status['eta_hours'])}"
        ),
        _gpu_line(status["sites"]),
        "",
        f"{'site':<10}{'running':>8}{'waiting':>8}{'queue':>7}{'claimed':>8}",
    ]
    lines.extend(
        f"{site:<10}{row['running']:>8}{row['waiting']:>8}{row['queue']:>7}{row['claimed']:>8}"
        for site, row in status["sites"].items()
    )
    lines.append("")
    lines.append(
        "clusters (running/waiting): "
        + (", ".join(f"{name} {r}/{w}" for name, (r, w) in status["clusters"].items()) or "none")
    )
    lines.extend(_notes(status))
    return "\n".join(lines)


def _gpu_line(sites: dict[str, Any]) -> str:
    running = sum(row["running"] for row in sites.values())
    waiting = sum(row["waiting"] for row in sites.values())
    return f"GPUs running {running}, waiting {waiting}"


def _notes(status: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    if status["blocked"]:
        notes.append("blocked: " + ", ".join(status["blocked"]))
    if status["unreachable"]:
        notes.append("unreachable: " + ", ".join(status["unreachable"]))
    if status["finished"]:
        notes.append("FINISHED: scoring and publishing")
    return notes


def main(argv: list[str]) -> int:
    """Entry point: print the dashboard of a status file."""
    path = Path(argv[0]).expanduser()
    if not path.exists():
        print(f"no status yet at {path}")
        return 0
    print(render(json.loads(path.read_text(encoding="utf-8"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
