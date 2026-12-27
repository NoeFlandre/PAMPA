import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pampa_common import log


def test_say_writes_one_utc_timestamped_line_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr("builtins.print", lambda *args, **kwargs: calls.append((args, kwargs)))
    log.say("shard", 3, "done")
    [(args, kwargs)] = calls
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", str(args[0]))
    assert args[1:] == ("shard", 3, "done")
    assert kwargs == {"flush": True}


def test_say_prints_to_standard_output(capsys: pytest.CaptureFixture[str]) -> None:
    log.say("hello")
    out = capsys.readouterr()
    assert out.out.endswith(" hello\n")
    assert out.err == ""


def _aged(path: Path, days: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    then = time.time() - days * 86_400
    os.utime(path, (then, then))
    return path


def test_prune_removes_only_files_older_than_the_limit(tmp_path: Path) -> None:
    old = _aged(tmp_path / "PAMPA-Corpus" / "1.out", 31)
    edge = _aged(tmp_path / "PAMPA-Corpus" / "2.out", 29.9)
    new = _aged(tmp_path / "PAMPA-Photos" / "3.err", 1)
    assert log.prune(tmp_path) == [old]
    assert not old.exists()
    assert edge.exists()
    assert new.exists()


def test_prune_takes_another_limit_and_a_missing_root(tmp_path: Path) -> None:
    old = _aged(tmp_path / "a" / "1.out", 3)
    assert log.prune(tmp_path, days=2) == [old]
    assert log.prune(tmp_path / "missing") == []


def test_main_prunes_the_root_it_is_given(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = _aged(tmp_path / "a" / "1.out", 40)
    log.main(["prune", str(tmp_path), "--days", "30"])
    assert not old.exists()
    assert capsys.readouterr().out.endswith(" pruned 1 log files older than 30 days\n")


def test_main_defaults_to_the_home_log_root_and_thirty_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    old = _aged(tmp_path / "pampa-logs" / "PAMPA-Corpus" / "1.out", 31)
    kept = _aged(tmp_path / "pampa-logs" / "PAMPA-Corpus" / "2.out", 29)
    log.main(["prune"])
    assert not old.exists()
    assert kept.exists()


@pytest.mark.parametrize("argv", [[], ["clean"]])
def test_main_needs_the_prune_command(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        log.main(argv)
    assert re.search(r"error: .*\bcommand\b", capsys.readouterr().err)


def test_say_tells_utc_time_whatever_the_local_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "Pacific/Kiritimati")  # UTC+14: never the same hour as UTC
    time.tzset()
    lines: list[object] = []
    monkeypatch.setattr("builtins.print", lambda *args, **_: lines.append(args[0]))
    log.say("x")
    monkeypatch.undo()
    time.tzset()
    stamp = datetime.strptime(str(lines[0]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert abs((datetime.now(UTC) - stamp).total_seconds()) < 60
