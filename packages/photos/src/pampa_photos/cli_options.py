"""The options that many commands share. Each can also be given once for all, by its environment variable.

A command names those that its step reads, and the step gets them from `pampa_photos.config`::

    @app.command()
    @reads(WORK, PULL_REQUEST)
    def maps() -> None: ...

The value goes into the environment variable, so the programs that the step starts read the same.
"""

from __future__ import annotations

import inspect
import os
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NamedTuple

import typer
from pampa_common.cli import pull_request

if TYPE_CHECKING:
    from collections.abc import Callable


class Shared(NamedTuple):
    """An option that several commands have, and the environment variable that also gives it."""

    name: str
    variable: str
    metavar: str
    help: str
    parser: Callable[[str], object] = Path

    @property
    def parameter(self) -> inspect.Parameter:
        """The option as a parameter of a command."""
        option = typer.Option(
            self.name, envvar=self.variable, metavar=self.metavar, parser=self.parser, help=self.help
        )
        return inspect.Parameter(
            self.variable,
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=Annotated[str | None, option],
        )


PULL_REQUEST = Shared(
    "--pr",
    "PHOTOS_PR",
    "N",
    "the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)",
    pull_request,
)
WORK = Shared("--work", "PHOTOS_WORK", "FOLDER", "the work folder (default: work)")
INPUTS = Shared(
    "--inputs",
    "PHOTOS_INPUTS",
    "FOLDER",
    "the folder of the private inputs (default: none, start from the index of the published dataset)",
)
TOKEN_FILE = Shared(
    "--token-file",
    "MLY_TOKEN_FILE",
    "FILE",
    "the file of the Mapillary key (default: ~/.config/pampa/mapillary_token)",
)
REQUESTS_PER_SECOND = Shared(
    "--requests-per-second",
    "EXPLORER_REQUESTS_PER_SECOND",
    "NUMBER",
    "the most requests that one process sends to the Hub in a second (default: 10)",
    float,
)


def reads(*shared: Shared) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """A command that also has these options."""

    def decorate(command: Callable[..., None]) -> Callable[..., None]:
        signature = inspect.signature(command, eval_str=True)

        @wraps(command)
        def run(**given: object) -> None:
            for each in shared:
                value = given.pop(each.variable, None)
                if value is not None:
                    os.environ[each.variable] = str(value)
            command(**given)

        parameters = [*signature.parameters.values(), *(each.parameter for each in shared)]
        vars(run)["__signature__"] = signature.replace(parameters=parameters)
        return run

    return decorate
