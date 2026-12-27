"""The options that many commands share, given on the command line or once for all in the environment."""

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
    assert run("mapillary").output == "mapillary . work None\nNone\n"


def test_the_environment_gives_them_and_an_option_wins(monkeypatch):
    monkeypatch.setenv("PHOTOS_WORK", "from-environment")
    monkeypatch.setenv("PHOTOS_PR", "refs/pr/7")
    assert run("mapillary").output == "mapillary . from-environment refs/pr/7\nNone\n"
    assert run("mapillary", "--pr", "refs/pr/8").output == "mapillary . from-environment refs/pr/8\nNone\n"


def test_a_name_that_is_not_a_pull_request_is_a_usage_error():
    result = run("mapillary", "--pr", "main")
    assert result.exit_code == 2
    assert "expected a number or refs/pr/N, got 'main'" in result.output


def test_the_help_names_the_environment_variable():
    assert "PHOTOS_PR" in run("--help").output
