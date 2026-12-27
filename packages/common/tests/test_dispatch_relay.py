import re
import subprocess

import pytest
from dispatch_fakes import FakeGrid

from pampa_common.dispatch import relay as module
from pampa_common.dispatch.grid import GridError
from pampa_common.dispatch.oar import Job
from pampa_common.dispatch.relay import MAX_FAILURES, Relay


@pytest.fixture(autouse=True)
def pauses(monkeypatch, tmp_path):
    """The pauses between two tries, on a machine of Nancy with an empty home."""
    _set_machine(monkeypatch, tmp_path)
    taken = []
    monkeypatch.setattr(module, "insist", _insist(module.insist, taken))
    return taken


def _set_machine(monkeypatch, tmp_path):
    done = subprocess.CompletedProcess([], 0, stdout="gres-1.nancy.grid5000.fr\n")
    real = subprocess.run
    monkeypatch.setattr(
        module.subprocess, "run", lambda argv, **more: done if argv[0] == "hostname" else real(argv, **more)
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OAR_JOB_ID", "5")


def _insist(real, taken):
    return lambda action: real(action, taken.append)


@pytest.fixture
def grid(tmp_path):
    return FakeGrid(tmp_path)


@pytest.fixture
def relay(grid, tmp_path):
    return Relay("p", "bash launcher.sh", "logs", 12, grid, "nancy", tmp_path / "home")


def running(grid, number):
    grid.add("nancy", Job(number, "p.launcher", "Running", "abaca", 0))
    return number


def test_the_first_launcher_is_submitted_once(relay, grid, capsys):
    relay.start()
    relay.start()
    ((site, request),) = grid.submitted
    assert site == "nancy"
    assert request.argv() == [
        *("oarsub", "-q", "abaca", "-n", "p.launcher", "-p", "gpu_count=0", "-l", "core=4,walltime=12:00"),
        *("-O", "logs/%jobid%.out", "-E", "logs/%jobid%.err", "bash launcher.sh"),
    ]
    assert "launcher 100 is already waiting" in capsys.readouterr().out


def test_a_refused_launcher_is_an_error(relay, grid):
    grid.refuse = {"launcher"}
    with pytest.raises(GridError, match="nancy refused the launcher p"):
        relay.start()


def test_a_launcher_queues_its_successor_before_it_works(relay, grid):
    seen = []
    assert relay.run(running(grid, 5), lambda: seen.append(list(grid.queue["nancy"])) or 3) == 0
    assert seen == [[5, 100]]
    assert grid.submitted[0][1].after == 5
    assert grid.cancelled == []


@pytest.mark.parametrize("status", [0, 4])
def test_the_successor_is_cancelled_when_nothing_is_left_or_the_rest_was_given_up(relay, grid, status):
    assert relay.run(running(grid, 5), lambda: status) == status
    assert grid.cancelled == [("nancy", [100])]
    assert not relay.failures.exists()


def test_a_launcher_leaves_when_an_older_one_runs(relay, grid):
    running(grid, 5)
    assert relay.run(running(grid, 6), lambda: pytest.fail("it ran")) == 0
    assert grid.submitted == []


def test_an_older_launcher_ignores_a_newer_one_and_keeps_the_successor_that_waits(relay, grid):
    running(grid, 6)
    grid.add("nancy", Job(7, "p.launcher", "Waiting", "abaca"))
    grid.add("nancy", Job(1, "other.launcher", "Running", "abaca"))
    relay.run(running(grid, 5), lambda: 0)
    assert grid.submitted == []
    assert grid.cancelled == [("nancy", [7])]


def test_the_chain_stops_after_too_many_failures_in_a_row(relay, grid):
    for number in range(1, MAX_FAILURES):
        assert relay.run(running(grid, number), lambda: 1) == 1
        grid.end("nancy")
    assert grid.cancelled == []
    assert relay.run(running(grid, 9), lambda: 127) == 127
    assert len(grid.cancelled) == 1
    assert not relay.failures.exists()


def test_a_launcher_that_worked_clears_the_failures(relay, grid):
    relay.run(running(grid, 1), lambda: 1)
    assert relay.failures.read_text() == "1"
    relay.run(1, lambda: 3)
    assert not relay.failures.exists()


def test_a_new_start_clears_the_failures(relay, grid):
    relay.run(running(grid, 1), lambda: 1)
    grid.end("nancy")
    relay.start()
    assert not relay.failures.exists()


def test_a_silent_frontend_is_asked_again(relay, grid, pauses, monkeypatch):
    real, silent = grid.submit, [True, True, False]

    def submit(*args):
        if silent.pop(0):
            raise GridError("busy")
        return real(*args)

    monkeypatch.setattr(grid, "submit", submit)
    relay.run(running(grid, 5), lambda: 3)
    assert len(grid.submitted) == 1
    assert pauses == [module.RETRY_S] * 2


def test_a_frontend_that_stays_silent_is_an_error(relay, grid, pauses):
    grid.down = {"nancy"}
    with pytest.raises(GridError):
        relay.run(5, lambda: 0)
    assert len(pauses) == module.TRIES - 1


def test_the_site_is_read_from_the_name_of_the_machine():
    assert module.this_site() == "nancy"


OPTIONS = ["p", "--script", "bash launcher.sh", "--logs", "logs"]


def test_the_command_line_starts_the_chain(grid):
    assert module.main(["start", *OPTIONS, "--hours", "1"], grid) == 0
    argv = grid.submitted[0][1].argv()
    assert "core=4,walltime=1:00" in argv
    assert argv[-4:] == ["logs/%jobid%.out", "-E", "logs/%jobid%.err", "bash launcher.sh"]


def test_the_command_line_runs_the_launcher_and_reads_its_status(grid, tmp_path):
    command = ["sh", "-c", "exit 1"]
    assert module.main(["run", *OPTIONS, "--", *command], grid) == 1
    assert (tmp_path / module.STATE_DIR / "p.failures").read_text() == "1"
    assert grid.submitted[0][1].after == 5


def test_the_name_of_the_machine_is_asked_once_and_not_for_long(monkeypatch):
    asked = []

    def run(argv, **options):
        asked.append((argv, options))
        return subprocess.CompletedProcess(argv, 0, stdout="gres-1.nancy.grid5000.fr\n")

    monkeypatch.setattr(module.subprocess, "run", run)
    module.this_site()
    options = {"capture_output": True, "text": True, "check": True, "timeout": 60}
    assert asked == [(["hostname", "-f"], options)]


def test_each_step_of_the_chain_is_said(relay, grid, capsys):
    relay.run(running(grid, 5), lambda: 3)
    relay.run(running(grid, 6), lambda: 3)
    assert [line.partition("p: ")[2] for line in capsys.readouterr().out.splitlines()] == [
        "launcher 5, successor 100",
        "launcher 5 stopped with status 3",
        "an older launcher is running, leaving",
    ]


def test_a_silent_frontend_and_the_end_of_the_chain_are_said(relay, grid, capsys, monkeypatch):
    relay.failures.parent.mkdir(parents=True)
    relay.failures.write_text(str(MAX_FAILURES - 1))
    real, silent = grid.jobs, [True, False]

    def jobs(site):
        if silent.pop(0):
            raise GridError("busy")
        return real(site)

    monkeypatch.setattr(grid, "jobs", jobs)
    relay.run(running(grid, 5), lambda: 1)
    out = capsys.readouterr().out
    assert "trying again in 60 s: busy" in out
    assert f"p: {MAX_FAILURES} launchers in a row failed. Fix the cause above and start it again" in out


def test_the_help_says_what_each_option_does(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    text = module.parser().format_help()
    assert text.startswith("usage: python3 -m pampa_common.dispatch.relay [-h]")
    assert dict(re.findall(r"^  (--[a-z]+) [A-Z]+ +(.+)$", text, re.MULTILINE)) == {
        "--script": "the job's command line, from the home folder",
        "--logs": "the folder of the job's logs, from the home folder",
        "--hours": "the walltime of a launcher job",
    }
    assert module.parser().parse_args(["start", *OPTIONS]).hours == 12


@pytest.mark.parametrize("argv", [["stop", *OPTIONS], ["start", *OPTIONS[:3]], ["start", "p", *OPTIONS[3:]]])
def test_an_unknown_action_or_a_missing_option_is_refused(argv):
    with pytest.raises(SystemExit):
        module.parser().parse_args(argv)
