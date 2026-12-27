"""``pampa_common.made_by``: the code, the command and the inputs of what a process writes."""

import json
import subprocess
from pathlib import Path

import pytest

from pampa_common import made_by

COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse=True)
def _alone(monkeypatch):
    """No commit in the environment, nothing read yet, nothing remembered from another test."""
    monkeypatch.delenv("CODE_COMMIT", raising=False)
    forget_commit = made_by._found.cache_clear  # some tests replace the function
    forget_commit()
    made_by.forget()
    yield
    forget_commit()
    made_by.forget()


def _git(folder: Path, *arguments: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"]
    return subprocess.run(
        ["git", "-C", str(folder), *who, *arguments], check=True, capture_output=True, text=True, timeout=60
    ).stdout.strip()


@pytest.fixture
def checkout(tmp_path):
    """A Git repository with one file of code."""
    _git(tmp_path, "init", "--quiet")
    file = tmp_path / "src" / "code.py"
    file.parent.mkdir()
    file.write_text("1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "--quiet", "-m", "one")
    return file


# --- The code ----------------------------------------------------------------------------------------------


def test_the_commit_of_a_job_wins(monkeypatch):
    monkeypatch.setattr(made_by, "_found", lambda: "from git")
    assert made_by.commit({"CODE_COMMIT": COMMIT}) == COMMIT
    assert made_by.commit({"CODE_COMMIT": COMMIT[:7]}) == COMMIT[:7]


@pytest.mark.parametrize("environ", [{}, {"CODE_COMMIT": "unknown"}, {"CODE_COMMIT": "main"}])
def test_without_a_commit_in_the_environment_the_files_tell_it(monkeypatch, environ):
    monkeypatch.setattr(made_by, "_found", lambda: "from git")
    assert made_by.commit(environ) == "from git"


def test_a_checkout_gives_its_commit_and_says_when_a_tracked_file_changed(checkout):
    head = _git(checkout.parent, "rev-parse", "HEAD")
    (checkout.parent / "note.txt").write_text("not tracked")
    assert made_by._checked_out(checkout) == head
    (checkout.parent.parent / "other.py").write_text("2\n")
    _git(checkout.parent, "add", "../other.py")
    assert made_by._checked_out(checkout) == f"{head}+changes"


def test_a_file_that_git_does_not_track_has_no_commit(checkout, tmp_path_factory):
    installed = checkout.parent / "site-packages" / "made_by.py"
    installed.parent.mkdir()
    installed.write_text("")
    assert made_by._checked_out(installed) is None
    assert made_by._checked_out(tmp_path_factory.mktemp("alone") / "made_by.py") is None


def test_a_machine_without_git_has_no_commit(checkout, monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert made_by._checked_out(checkout) is None


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        (
            json.dumps({"url": "https://github.com/x", "vcs_info": {"vcs": "git", "commit_id": COMMIT}}),
            COMMIT,
        ),
        (json.dumps({"url": "file:///x", "dir_info": {"editable": True}}), None),
        (None, None),
    ],
)
def test_an_installation_from_github_gives_its_commit(monkeypatch, origin, expected):
    asked = []

    class Installed:
        def read_text(self, name):
            asked.append(name)
            return origin

    monkeypatch.setattr(made_by.metadata, "distribution", lambda _: Installed())
    assert made_by._installed("pampa-common") == expected
    assert asked == ["direct_url.json"]


def test_the_checkout_comes_first_then_the_installation_then_nothing(monkeypatch):
    asked = []
    monkeypatch.setattr(made_by, "_checked_out", asked.append)
    assert made_by._installed("no-such-distribution") is None
    monkeypatch.setattr(made_by, "_installed", {"pampa-common": COMMIT}.get)
    assert made_by._found() == COMMIT
    assert asked == [Path(made_by.__file__).resolve()]
    made_by._found.cache_clear()
    monkeypatch.setattr(made_by, "_installed", lambda _: None)
    assert made_by._found() == "unknown"


# --- The command -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["/home/me/.venv/bin/pampa-corpus", "rebuild", "--pr", "3"], "pampa-corpus rebuild --pr 3"),
        (["/home/me/pampa_corpus/label/__main__.py", "run"], "python -m label run"),
        (["x", "--out", "/home/me/data/out", "--root=/tmp/a b", "~/c"], "x --out out '--root=a b' c"),
        (["x", "relative/path", "--where=a=b", "two words"], "x relative/path --where=a=b 'two words'"),
    ],
)
def test_the_command_is_kept_without_the_folders_of_the_machine(argv, expected):
    assert made_by.command(argv) == expected


def test_the_command_is_the_one_of_this_process(monkeypatch):
    monkeypatch.setattr(made_by.sys, "argv", ["/bin/pampa-photos", "card"])
    assert made_by.command() == "pampa-photos card"


# --- The inputs, and the whole record ---------------------------------------------------------------------


def test_a_record_names_each_input_once_in_order(monkeypatch):
    monkeypatch.setenv("CODE_COMMIT", COMMIT)
    monkeypatch.setattr(made_by.sys, "argv", ["/bin/pampa-photos", "card"])
    made_by.note("me/data", "b" * 40)
    made_by.note("me/data", "b" * 40)
    made_by.note("https://example.org/map.zip", "abc", sep="#")
    made_by.note_record({"inputs": json.dumps(["a/first@1", f"me/data@{'b' * 40}"])})
    made_by.note_record({"model": "a file from before the records"})
    names = ["a/first@1", "https://example.org/map.zip#abc", f"me/data@{'b' * 40}"]
    assert made_by.inputs() == names
    assert made_by.record() == {
        "code_commit": COMMIT,
        "command": "pampa-photos card",
        "inputs": json.dumps(names),
    }
    made_by.forget()
    assert made_by.inputs() == []


@pytest.fixture
def now(monkeypatch):
    """The record of this process."""
    monkeypatch.setenv("CODE_COMMIT", COMMIT)
    return made_by.record()


def test_a_table_stamped_by_this_process_keeps_its_model_and_has_no_past(now):
    stamped = {"model": "org/model", "code_commit": COMMIT}
    assert made_by.after(stamped) == {"model": "org/model", **now}
    assert made_by.after(made_by.after(stamped)) == {"model": "org/model", **now}
    assert made_by.after({}) == now


def test_a_file_written_again_keeps_the_record_of_the_code_that_made_its_values(now):
    first = {"code_commit": "abc1234"}
    second = {"code_commit": COMMIT, "command": "pampa-corpus fill", "inputs": "[]"}
    once = made_by.after({"model": "org/model", **first})
    assert once == {"model": "org/model", "earlier": json.dumps([first]), **now}
    twice = made_by.after({"earlier": json.dumps([first]), **second})
    assert twice == {"earlier": json.dumps([first, second]), **now}


# --- What may be published ---------------------------------------------------------------------------------


def test_only_a_commit_is_good_enough_for_a_public_dataset():
    found = made_by.problems(
        {
            "good.parquet": {"code_commit": COMMIT},
            "short.parquet": {"code_commit": "0123abc"},
            "old.parquet": {"model": "m"},
            "changed.parquet": {"code_commit": f"{COMMIT}+changes"},
            "lost.parquet": {"code_commit": "unknown"},
        }
    )
    assert found == {
        name: f"{name}: {problem}"
        for name, problem in {
            "old.parquet": "it does not say which code made it. Write it with pampa_common.parquet",
            "changed.parquet": f"its code had changes that are not committed ({COMMIT}+changes). "
            "Commit them, then run it again",
            "lost.parquet": "the code that made it is 'unknown', not a commit. "
            "Set CODE_COMMIT, then run it again",
        }.items()
    }


def test_a_git_command_that_fails_says_nothing(tmp_path):
    assert made_by._git(tmp_path, "rev-parse", "HEAD") is None
