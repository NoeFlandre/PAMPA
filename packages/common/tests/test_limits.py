import sys
from pathlib import Path

import pytest

from pampa_common import limits

STEPS = """
import subprocess, sys, time
from pathlib import Path
from pampa_common.limits import Limit, Step


def make(folder: Path, size: int) -> None:
    (folder / "data").write_text(str(size))


def hold(folder: Path) -> int:
    megabytes = int((folder / "data").read_text())
    print("what the step prints", folder)
    held = bytearray(b"x") * (megabytes * 10**6)
    time.sleep(0.4)
    return len(held)


def nothing(folder: Path) -> int:
    return 0


def fails(folder: Path) -> int:
    raise ValueError("broken")


STEPS = {
    "light": Step("Holds a little", make, hold, 50, Limit(gigabytes=2, minutes=1)),
    "heavy": Step("Holds a lot", make, hold, 600, Limit(gigabytes=0.3, minutes=1)),
    "empty": Step("Writes no row", make, nothing, 1, Limit(gigabytes=1, minutes=1)),
    "broken": Step("Stops", make, fails, 1, Limit(gigabytes=1, minutes=1)),
}
"""


@pytest.fixture
def steps(tmp_path: Path) -> Path:
    path = tmp_path / "steps.py"
    path.write_text(STEPS)
    return path


@pytest.mark.skipif(sys.platform != "linux", reason="memory is read from /proc")
def test_every_step_runs_and_the_table_names_those_that_fail(steps: Path, tmp_path: Path, capfd):
    assert limits.main([str(steps), "--folder", str(tmp_path / "very/new")]) == 1
    out, err = capfd.readouterr()
    table = [[cell.strip() for cell in line.split("|")[1:-1]] for line in out.splitlines()]
    assert out.startswith("| Step |")
    assert out.splitlines()[1] == "|---|---:|---:|---:|---:|---:|---|"
    assert table[0] == ["Step", "Size", "Memory", "Limit", "Time", "Limit", "Result"]
    assert [(row[0], row[1], row[3], row[5], row[6]) for row in table[2:]] == [
        ("`light`: Holds a little", "50", "2 GB", "1 min", "pass"),
        ("`heavy`: Holds a lot", "600", "0.3 GB", "1 min", "**over its memory limit**"),
        ("`empty`: Writes no row", "1", "1 GB", "1 min", "**failed**"),
        ("`broken`: Stops", "1", "1 GB", "1 min", "**failed**"),
    ]
    assert f"what the step prints {tmp_path / 'very/new' / 'light-'}" in err  # and not in the table
    assert "ValueError: broken" in err
    assert "empty: the step gave no row" in err
    assert list((tmp_path / "very/new").iterdir()) == []  # each step's data go once it is done


def test_one_step_can_run_alone_at_another_size(steps: Path, tmp_path: Path, capsys):
    (tmp_path / "work").mkdir()
    argv = [str(steps), "--folder", str(tmp_path / "work"), "--step", "heavy", "--size", "5"]
    assert limits.main(argv) == 0
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 3
    assert rows[-1].startswith("| `heavy`: Holds a lot | 5 |")
    assert rows[-1].endswith("| pass |")


def test_a_step_whose_data_cannot_be_made_fails(tmp_path: Path, capfd):
    path = tmp_path / "steps.py"
    path.write_text(STEPS.replace('(folder / "data").write_text(str(size))', 'raise OSError("no space")'))
    assert limits.main([str(path), "--folder", str(tmp_path / "work"), "--step", "light"]) == 1
    out, err = capfd.readouterr()
    assert "OSError: no space" in err
    row = (
        "| `light`: Holds a little | 50 | 0.0 GB | 2 GB | 0.0 min | 1 min | **its data could not be made** |"
    )
    assert out.splitlines()[-1] == row


def test_a_row_gives_what_the_step_used_in_gigabytes_and_minutes():
    step = limits.Step("Reads", lambda *_: None, lambda _: 1, 1_000_000, limits.Limit(4.5, 10))
    row = limits._row("read", step, limits.Use(3_240_000_000, 1830, None), "pass")
    assert row == "| `read`: Reads | 1,000,000 | 3.2 GB | 4.5 GB | 30.5 min | 10 min | pass |"


HELP = (
    "usage: python -m pampa_common.limits [-h] [--folder FOLDER] [--step STEP] [--size SIZE] steps Check "
    "the memory and the time of a package's heavy steps. positional arguments: steps the Python file "
    "whose STEPS are checked options: -h, --help show this help message and exit --folder FOLDER where "
    "the data go --step STEP only this step --size SIZE another size than the step's own"
)


def test_the_help_explains_every_option(capsys):
    with pytest.raises(SystemExit):
        limits.main(["--help"])
    assert " ".join(capsys.readouterr().out.split()) == HELP


def test_the_data_go_to_the_temporary_folder_by_default():
    assert limits._parser().parse_args(["steps.py"]).folder == Path("/tmp/pampa-limits")


def test_a_child_makes_the_data_then_runs_the_step(steps: Path, tmp_path: Path, capsys):
    argv = [str(steps), "--folder", str(tmp_path), "--step"]
    assert limits.main([*argv, "light", "--make", "7"]) == 0
    assert (tmp_path / "data").read_text() == "7"
    assert limits.main([*argv, "light", "--run"]) == 0
    assert limits.main([*argv, "empty", "--run"]) == 1
    assert capsys.readouterr().err == "empty: the step gave no row\n"


def test_the_table_fails_when_any_step_fails_not_only_the_last(monkeypatch, tmp_path: Path):
    step = limits.Step("Reads", lambda *_: None, lambda _: 1, 1, limits.Limit(1, 1))
    results = {"bad": (False, "row"), "good": (True, "row")}
    monkeypatch.setattr(limits, "check", lambda _path, name, *_: results[name])
    assert limits._table(tmp_path, {"bad": step, "good": step}, tmp_path / "work") == 1


def test_the_options_have_the_type_that_the_steps_expect():
    options = limits._parser().parse_args(["steps.py", "--make", "7"])
    assert (options.steps, options.make) == (Path("steps.py"), 7)


def test_a_step_without_data_used_nothing(monkeypatch, tmp_path: Path):
    class Failed:
        def wait(self):
            return 1

    used = []
    monkeypatch.setattr(limits, "_child", lambda *_: Failed())
    monkeypatch.setattr(limits, "_row", lambda _name, _step, use, _result: used.append(use) or "row")
    step = limits.Step("Reads", lambda *_: None, lambda _: 1, 1, limits.Limit(1, 1))
    assert limits.check(tmp_path, "read", step, tmp_path) == (False, "row")
    assert used == [limits.Use(0, 0, None)]
