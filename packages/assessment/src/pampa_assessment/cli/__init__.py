"""Command-line entry point. Every command runs inside an OAR job on Grid'5000.

- ``prepare``: build the pool, the sentence order and the legend (CPU job, once).
- ``prepare-translated``: the translated pool of one round and task, and its English
  pool matched to the same cells, from a local copy of the corpus (CPU job).
- ``work``: answer queued items on one GPU (worker job).
- ``control``: run the controller loop until every item is done (CPU job).
- ``knn-vectors``: keep the corpus embeddings of the sample sentences (CPU job).
- ``sample-shapes``: keep the polygons of the sample, for the map of places (CPU job).
- ``knn-embed``: embed the sample sentences the corpus has no vector for (GPU job).
- ``knn``: experiment 2, split by region, search neighbours on one GPU, vote and score.
- ``knn-places``: experiment 3, the same per place (all its sentences pooled).
- ``knn-geo``: the location-only baseline of experiments 2 and 3, published (CPU job).
- ``location-card``: compare it with the text, and put the gaps into the root card.
- ``fetch``: download a pool's published answers, to rebuild its card from them.
- ``finalize``: score the results and write the dataset card.
- ``publish``: push the answers, metrics and card to the Hub in one commit.
- ``publish-comparison``: push every pool and the root card, then tag the release.
- ``refresh-card``: redraw the root card's charts, the results table and the folder cards
  from the pools already on the Hub, as a pull request; the root card's text is kept.
- ``crosscheck``: check that a release's tables agree with each other and with its card.
- ``folder-cards``: rewrite every pool folder's short card from the Hub, as a pull request.
- ``card-translated``: splice the translated runs' section into the live root card.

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
from pampa_assessment.cli.runs import CARD_ATTEMPTS

__all__ = [
    "CARD_ATTEMPTS",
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
