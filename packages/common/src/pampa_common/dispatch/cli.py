"""``python -m pampa_common.dispatch CONFIG``: the launcher of a project described by a TOML file (`free`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from pampa_common.dispatch import free
from pampa_common.dispatch.grid import Grid
from pampa_common.dispatch.launcher import Launcher
from pampa_common.dispatch.policy import paris_now
from pampa_common.dispatch.relay import STATE_DIR

POLL_S = 300.0


def parser() -> argparse.ArgumentParser:
    """Return the command line's parser."""
    out = argparse.ArgumentParser(prog="python -m pampa_common.dispatch", description=__doc__)
    out.add_argument("config", type=Path)
    out.add_argument("--dry-run", action="store_true", help="one cycle, print what it would submit")
    out.add_argument(
        "--hours", type=float, default=11.5, help="stop after this long, for the next job to go on"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the launcher. Its exit status is the one `relay` reads."""
    args = parser().parse_args(argv)
    project = free.load(args.config)
    state = Path.home() / STATE_DIR
    launcher = Launcher(
        project.name,
        [pool.site for pool in project.pools],
        free.Filler(project),
        Grid(),
        state_file=state / f"{project.name}.json",
        status_file=state / f"{project.name}.status.json",
    )
    if args.dry_run:
        print("\n".join(launcher.preview(paris_now())))  # noqa: T201 (a command's result on standard output)
        return 0
    return launcher.run(budget_s=args.hours * 3600, poll_s=POLL_S)
