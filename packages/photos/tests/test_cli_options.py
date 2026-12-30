"""The options that many commands share, given on the command line or once for all in the environment."""

import inspect
import os

import pytest
import typer
from typer.testing import CliRunner

from pampa_photos import config
from pampa_photos.cli_options import INPUTS, PULL_REQUEST, REQUESTS_PER_SECOND, WORK, reads

SHARED = (INPUTS, PULL_REQUEST, REQUESTS_PER_SECOND, WORK)
app = typer.Typer(rich_markup_mode=None)


@app.command()
@reads(*SHARED)
def step(source: str) -> None:
    """A step."""
    typer.echo(f"{source} {config.inputs_root()} {config.work_root()} {config.pull_request()}")
    typer.echo(os.environ.get(REQUESTS_PER_SECOND.variable, "None"))


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """No shared option in the environment, before and after."""
    for shared in SHARED:
        monkeypatch.setenv(shared.variable, "")
        monkeypatch.delenv(shared.variable)


def run(*args: str):
    return CliRunner().invoke(app, list(args))


def test_the_step_reads_the_options():
    given = ["--inputs", "in", "--work", "w", "--pr", "7", "--requests-per-second", "2"]
    assert run("mapillary", *given).output == "mapillary in w refs/pr/7\n2.0\n"


def test_without_them_the_step_has_its_defaults():
    assert run("mapillary").output == "mapillary None work None\nNone\n"


def test_the_environment_gives_them_and_an_option_wins(monkeypatch):
    monkeypatch.setenv("PHOTOS_WORK", "from-environment")
    monkeypatch.setenv("PHOTOS_PR", "refs/pr/7")
    assert run("mapillary").output == "mapillary None from-environment refs/pr/7\nNone\n"
    assert run("mapillary", "--pr", "refs/pr/8").output == "mapillary None from-environment refs/pr/8\nNone\n"


def test_a_name_that_is_not_a_pull_request_is_a_usage_error():
    result = run("mapillary", "--pr", "main")
    assert result.exit_code == 2
    assert "expected a number or refs/pr/N, got 'main'" in result.output


def test_the_help_names_the_environment_variable():
    assert "PHOTOS_PR" in run("--help").output


def test_the_step_is_called_with_its_own_options_only():
    """Built here: a command made when the file is read is made only once."""
    given = []

    def command(source: str, count: int = 3) -> None:
        given.append((source, count))

    step = reads(WORK, PULL_REQUEST)(command)
    assert list(inspect.signature(step).parameters) == [
        "source",
        "count",
        WORK.variable,
        PULL_REQUEST.variable,
    ]
    assert inspect.signature(step).parameters["count"].annotation is int
    step(source="flickr", count=4, **{WORK.variable: "w", PULL_REQUEST.variable: None})
    assert given == [("flickr", 4)]
    assert os.environ[WORK.variable] == "w"
    assert PULL_REQUEST.variable not in os.environ
