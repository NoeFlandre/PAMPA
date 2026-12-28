import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pampa_common import watch

on_linux = pytest.mark.skipif(sys.platform != "linux", reason="memory is read from /proc")


def _python(code: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", code])  # noqa: S603  this Python, fixed code


@on_linux
def test_the_memory_of_a_process_and_of_its_children_adds_up():
    child = "import time; held = bytearray(b'x') * 200_000_000; time.sleep(1)"
    start = "import subprocess, sys; held = bytearray(b'x') * 200_000_000"
    code = f"{start}; subprocess.run([sys.executable, '-c', {child!r}])"
    use = watch.watch(_python(code), watch.Limit(gigabytes=5, minutes=1))
    assert use.stopped is None
    assert 0.4 * watch.GIGABYTE < use.peak < 0.5 * watch.GIGABYTE
    assert 1 < use.seconds < 20


def test_files_the_system_keeps_in_its_cache_do_not_count(tmp_path: Path):
    path = tmp_path / "file"
    path.write_bytes(bytes(300_000_000))
    mapped = f"mmap.mmap(open({str(path)!r}, 'rb').fileno(), 0, prot=mmap.PROT_READ)"
    code = f"import mmap, time; m = {mapped}; sum(m[::4096]); time.sleep(0.5)"
    use = watch.watch(_python(code), watch.Limit(gigabytes=5, minutes=1))
    assert use.peak < 0.1 * watch.GIGABYTE


@on_linux
def test_a_process_over_its_memory_is_stopped_with_its_children(tmp_path: Path):
    pid = tmp_path / "pid"
    names = f"import os, time; open({str(pid)!r}, 'w').write(str(os.getpid()))"
    child = f"{names}; held = bytearray(b'x') * 400_000_000; time.sleep(60)"
    code = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    use = watch.watch(_python(code), watch.Limit(gigabytes=0.3, minutes=1))
    assert use.stopped == "memory"
    assert use.peak > 0.3 * watch.GIGABYTE
    assert use.seconds < 20
    child_pid, end = int(pid.read_text()), time.monotonic() + 20
    while watch.memory(child_pid):  # the system takes a moment to free it
        assert time.monotonic() < end, "the child still runs"


def test_a_process_over_its_time_is_stopped():
    start = time.monotonic()
    use = watch.watch(_python("import time; time.sleep(60)"), watch.Limit(gigabytes=1, minutes=0.01))
    assert use.stopped == "time"
    assert 0.6 <= use.seconds <= time.monotonic() - start < 20


def test_a_process_that_fails_is_told_apart():
    use = watch.watch(_python("raise SystemExit(3)"), watch.Limit(gigabytes=1, minutes=1))
    assert use.stopped == "error"


@on_linux
def test_a_process_that_is_gone_holds_nothing():
    gone = _python("")
    gone.wait()
    assert watch.memory(gone.pid) == 0
    assert watch.memory(os.getpid()) > 0


@on_linux
def test_the_command_line_says_what_a_command_used_and_gives_its_status(capfd):
    held = "import time; held = bytearray(b'x') * 300_000_000; time.sleep(0.3)"
    code = f"{held}; print('done'); raise SystemExit(3)"
    assert watch.main(["--gigabytes", "2", "--minutes", "1", "--", sys.executable, "-c", code]) == 3
    out, err = capfd.readouterr()
    assert out == "done\n"
    assert err == "used 0.3 GB of memory and 0.0 minutes\n"


def test_the_command_line_only_measures_without_a_limit():
    assert watch.main(["true"]) == 0


def test_the_command_line_stops_a_command_over_its_limit(capfd):
    assert watch.main(["--minutes", "0.001", "--", "sleep", "60"]) == watch.OVER
    assert capfd.readouterr().err == "used 0.0 GB of memory and 0.0 minutes, stopped over its time limit\n"


def test_a_process_may_use_all_of_its_limit():
    limit = watch.Limit(gigabytes=2, minutes=3)
    assert watch._over(limit, 2 * watch.GIGABYTE, 180) is None
    assert watch._over(limit, 2 * watch.GIGABYTE + 1, 180) == "memory"
    assert watch._over(limit, 2 * watch.GIGABYTE, 180.1) == "time"


def test_the_command_line_names_the_memory_limit_and_counts_in_minutes(
    monkeypatch: pytest.MonkeyPatch, capsys
):
    monkeypatch.setattr(subprocess, "Popen", lambda _: None)
    monkeypatch.setattr(watch, "watch", lambda *_: watch.Use(3_240_000_000, 1830, "memory"))
    assert watch.main(["true"]) == watch.OVER
    err = capsys.readouterr().err
    assert err == "used 3.2 GB of memory and 30.5 minutes, stopped over its memory limit\n"


HELP = (
    "usage: python -m pampa_common.watch [-h] [--gigabytes GIGABYTES] [--minutes MINUTES] command "
    "[command ...] Measure the memory and the time of a command. positional arguments: command the "
    "command and its options, after -- options: -h, --help show this help message and exit --gigabytes "
    "GIGABYTES stop it over this memory --minutes MINUTES stop it after this time"
)


def test_the_help_explains_every_option(capsys):
    with pytest.raises(SystemExit):
        watch.main(["--help"])
    assert " ".join(capsys.readouterr().out.split()) == HELP


def test_the_limits_of_the_command_line_are_those_of_the_watch(monkeypatch: pytest.MonkeyPatch):
    given = []
    monkeypatch.setattr(subprocess, "Popen", lambda _: None)
    monkeypatch.setattr(watch, "watch", lambda _, limit: given.append(limit) or watch.Use(0, 0, "time"))
    watch.main(["--gigabytes", "2", "--minutes", "3", "true"])
    assert given == [watch.Limit(gigabytes=2, minutes=3)]


def test_memory_is_counted_in_bytes(monkeypatch: pytest.MonkeyPatch):
    status = "\n".join(f"{name}\t100 kB" for name in watch.HELD)
    monkeypatch.setattr(watch, "_read", lambda _: status)
    assert watch._held(1) == 100 * 1024 * len(watch.HELD)


def test_a_file_that_is_gone_reads_as_nothing(tmp_path: Path):
    assert watch._read(tmp_path / "gone") == ""


def test_a_child_that_ends_first_does_not_stop_the_end_of_the_others(monkeypatch: pytest.MonkeyPatch):
    process = _python("import time; time.sleep(60)")
    gone = _python("")
    gone.wait()
    monkeypatch.setattr(watch, "_processes", lambda _: [gone.pid, process.pid])
    watch._stop(process)
    assert process.returncode == -9


def test_the_peak_of_a_process_that_holds_nothing_is_zero(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(watch, "memory", lambda _: 0)
    assert watch.watch(_python(""), watch.Limit()).peak == 0
