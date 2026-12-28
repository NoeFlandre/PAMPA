import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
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


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The time that has passed, in seconds: a test moves it."""
    now = [1000.0]
    monkeypatch.setattr("pampa_common.log.time.monotonic", lambda: now[0])
    return now


def _said(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """The lines printed since the last call, without their time."""
    return [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.4, "0 s"),
        (59.4, "59 s"),
        (59.6, "1 min"),
        (89, "1 min"),
        (3569, "59 min"),
        (3571, "1 h 00 min"),
        (7500, "2 h 05 min"),
        (90_000, "25 h 00 min"),
    ],
)
def test_a_duration_is_told_in_the_unit_a_reader_expects(seconds: float, text: str) -> None:
    assert log.duration(seconds) == text


def test_a_stage_says_when_it_starts_and_how_long_it_took(
    clock: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    with log.stage("search index"):
        assert _said(capsys) == ["search index: started"]
        clock[0] += 180
    assert _said(capsys) == ["search index: done in 3 min"]


def test_a_stage_that_fails_never_says_it_is_done(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="broken"), log.stage("search index"):
        raise ValueError("broken")
    assert _said(capsys) == ["search index: started"]


def test_a_whole_function_can_be_a_stage_each_time_it_runs(capsys: pytest.CaptureFixture[str]) -> None:
    @log.stage("sum")
    def add(left: int, right: int) -> int:
        return left + right

    assert [add(1, 2), add(3, 4)] == [3, 7]
    assert _said(capsys) == ["sum: started", "sum: done in 0 s"] * 2


def test_counted_items_say_how_many_are_done_once_a_minute(
    clock: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    seen = []
    for item in log.counted(["a", "b", "c", "d", "e"], "shards"):
        seen.append(item)
        clock[0] += 40
    assert seen == ["a", "b", "c", "d", "e"]
    assert _said(capsys) == [
        "shards: started, 5 to do",
        "shards: 2 of 5 in 1 min",
        "shards: 4 of 5 in 3 min",
        "shards: 5 done in 3 min",
    ]


def test_counted_items_of_unknown_number_say_only_what_is_done(
    clock: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    for _ in log.counted(iter(range(1200)), "polygons", every=600):
        clock[0] += 1
    assert _said(capsys) == [
        "polygons: started",
        "polygons: 600 in 10 min",
        "polygons: 1,200 in 20 min",
        "polygons: 1,200 done in 20 min",
    ]


def test_a_stream_can_be_counted_against_the_number_it_is_known_to_hold(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert list(log.counted(iter("ab"), "files", total=2)) == ["a", "b"]
    assert _said(capsys) == ["files: started, 2 to do", "files: 2 done in 0 s"]


def test_nothing_to_count_is_said_too(capsys: pytest.CaptureFixture[str]) -> None:
    assert list(log.counted([], "files")) == []
    assert _said(capsys) == ["files: started, 0 to do", "files: 0 done in 0 s"]


def test_a_count_starts_when_the_first_item_is_asked_for(capsys: pytest.CaptureFixture[str]) -> None:
    waiting = log.counted("ab", "files")
    assert _said(capsys) == []
    next(waiting)
    assert _said(capsys) == ["files: started, 2 to do"]


def test_items_that_finish_anywhere_can_be_counted(
    clock: list[float], capsys: pytest.CaptureFixture[str]
) -> None:
    count = log.Count("answers", 1500)
    count.add(1000)
    clock[0] += 60
    count.add()
    count.finish()
    assert _said(capsys) == [
        "answers: started, 1,500 to do",
        "answers: 1,001 of 1,500 in 1 min",
        "answers: 1,001 done in 1 min",
    ]


def test_threads_that_count_at_once_lose_no_item_and_say_each_number_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    count = log.Count("photos", every=0)
    with ThreadPoolExecutor(4) as pool:
        for _ in range(400):
            pool.submit(count.add)
    assert [int(line.split()[1]) for line in _said(capsys)[1:]] == list(range(1, 401))
