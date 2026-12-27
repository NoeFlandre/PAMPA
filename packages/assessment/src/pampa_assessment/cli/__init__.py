"""Command-line entry point. The heavy commands run inside an OAR job on Grid'5000.

``pampa-assessment --help`` lists the commands, and ``<command> --help`` their options.
Exit codes: 0 the command finished; 1 it failed (the traceback is in the job log);
2 a usage error, such as an unknown command, a missing option or a value out of its
choices.

The commands live in modules by step, each with its own Typer app, merged here in
the order ``--help`` lists them: ``prepare``, ``answering``, ``neighbours``,
``runs``, ``published`` and ``release``.
``options``, ``hub_io`` and ``files`` hold what several of them share.
"""

from __future__ import annotations

import typer

from pampa_assessment.cli import (
    answering,
    neighbours,
    prepare,
    published,
    release,
    runs,
)
from pampa_assessment.cli.answering import CYCLE_SECONDS, IDLE_MINUTES, STOP_BEFORE_END_MINUTES
from pampa_assessment.cli.files import SHAPES_FILE
from pampa_assessment.cli.options import (
    ROUNDS,
    TASKS,
    Folder,
    Root,
    Round,
    Snapshot,
    Workers,
)
from pampa_assessment.cli.prepare import POOL_COLUMNS, Runs, Translation

__all__ = [
    "CYCLE_SECONDS",
    "IDLE_MINUTES",
    "POOL_COLUMNS",
    "ROUNDS",
    "SHAPES_FILE",
    "STOP_BEFORE_END_MINUTES",
    "TASKS",
    "Folder",
    "Root",
    "Round",
    "Runs",
    "Snapshot",
    "Translation",
    "Workers",
    "app",
    "main",
]

app = typer.Typer(
    help="Evaluate the PAMPA Corpus and photo captions against land-cover maps, one step per command.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,  # job logs keep the plain traceback
    rich_markup_mode=None,
)
for commands in (prepare, answering, neighbours, runs, published, release):
    app.add_typer(commands.app)


def main() -> None:
    """Run the command line: ``pampa-assessment <command> [options]``."""
    app(prog_name="pampa-assessment")
