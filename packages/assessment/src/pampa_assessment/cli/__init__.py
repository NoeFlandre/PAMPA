"""Command-line entry point. Only ``work`` and ``knn-embed`` need a GPU.

``pampa-assessment --help`` lists the commands, and ``<command> --help`` their options.
Exit codes: 0 the command finished; 1 it failed (the traceback is in the job log);
2 a usage error, such as an unknown command, a missing option or a value out of its
choices. ``dispatch`` also exits with 3: its time is up and items are left.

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

__all__ = ["app", "main"]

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
