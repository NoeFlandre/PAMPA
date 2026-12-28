"""The options the commands share, and choices that fail as usage errors (exit 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, cast

import typer
from pampa_common.cli import one_of, pull_request

from pampa_assessment import settings
from pampa_assessment.layout import ROOT_POOLS


def choice(choices: tuple[str, ...], *flags: str, help_text: str | None = None) -> typer.models.OptionInfo:
    """Return an option that accepts only ``choices``, listed as its metavar."""
    option = typer.Option(*flags, parser=one_of(choices), metavar="|".join(choices), help=help_text)
    return cast("typer.models.OptionInfo", option)  # pragma: no mutate (types only)


ROUNDS = tuple(settings.LABELLING_ROUNDS)


TASKS = ("eunis", "worldcover")


Root = Annotated[Path, typer.Option(help="The run root")]


Pool = Annotated[str, choice(ROOT_POOLS, "--pool", help_text="The run's published pool folder")]


Folder = Annotated[Path, typer.Option()]


Workers = Annotated[int, typer.Option()]


Round = Annotated[str, choice(ROUNDS, "--round")]


Snapshot = Annotated[Path, typer.Option("--folder", help="Local copy of the published files")]


# Every command that writes to the Hub opens a pull request, or adds to the one this option names.
PullRequest = Annotated[
    str | None,
    typer.Option(
        "--pr",
        parser=pull_request,
        metavar="N",
        help="Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one",
    ),
]
