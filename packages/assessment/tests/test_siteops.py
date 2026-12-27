import json
from pathlib import Path

import pytest

from pampa_assessment.siteops import _oarstat, execute, parse_names, parse_numbers
from pampa_assessment.workqueue import claim, snapshot


def jobs() -> str:
    return json.dumps({"7": {"name": "gr-w-gres.gr-eval", "state": "Running"}})


def test_parsers_ignore_empty_parts() -> None:
    assert parse_numbers("1,2,") == [1, 2]
    assert parse_numbers("") == []
    assert parse_names("7,,8") == ["7", "8"]


def test_the_jobs_are_what_oarstat_prints_even_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "oarstat"
    program.write_text('#!/bin/sh\nprintf "%s" "$*"\nexit 1\n')
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin:/usr/bin")
    assert _oarstat() == "-u -J"


def test_commands_change_the_queue_and_report(tmp_path: Path) -> None:
    assert execute(tmp_path, "enqueue", "1,2,3", jobs) == {"enqueued": [1, 2, 3]}
    assert execute(tmp_path, "dequeue", "3", jobs) == {"dequeued": [3]}
    claim(tmp_path, "7", 1)
    report = execute(tmp_path, "snapshot", "", jobs)
    assert report["queue"] == [2]
    assert report["claimed"] == {"7": [1]}
    assert report["outbox"] == []
    assert report["jobs"] == json.loads(jobs())
    assert execute(tmp_path, "release", "7", jobs) == {"released": {"7": [1]}}
    assert snapshot(tmp_path).queue == frozenset({1, 2})


def test_snapshot_without_oarstat_output_has_no_jobs(tmp_path: Path) -> None:
    assert execute(tmp_path, "snapshot", "", lambda: " ")["jobs"] == {}


def test_unknown_commands_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown command"):
        execute(tmp_path, "explode", "", jobs)
