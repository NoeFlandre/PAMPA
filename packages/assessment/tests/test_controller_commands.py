"""How the controller runs a command, on Grid'5000 through ssh."""

import subprocess

import pytest

from pampa_assessment.cli import answering
from pampa_assessment.g5k import CommandError


def test_a_command_gives_what_it_prints() -> None:
    assert answering._run(["sh", "-c", "echo held; echo noise >&2"]) == "held\n"


def test_a_command_that_fails_says_which_and_how() -> None:
    with pytest.raises(CommandError, match=r"exit 3.*returned non-zero exit status 3"):
        answering._run(["sh", "-c", "exit 3"])


def test_a_command_that_hangs_is_given_up_after_five_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(command: list[str], *, timeout: float, **_: object) -> None:
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(answering.subprocess, "run", hang)
    with pytest.raises(CommandError, match="timed out after 300 seconds"):
        answering._run(["ssh", "site"])
