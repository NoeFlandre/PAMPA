"""``pampa_common.failures``: a failed command says why in a few lines, and a bug keeps its details."""

import errno
import pickle
import sys
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError

import polars as pl
import pytest
from fake_hub import CUT, httpx2, serve
from huggingface_hub.errors import LocalTokenNotFoundError, OfflineModeIsEnabled

from pampa_common import failures
from pampa_common.failures import CannotRunError
from pampa_common.hub import Hub

DATA = "me/data"
MOST_LINES = 4


@pytest.fixture
def fake(monkeypatch):
    with serve(monkeypatch) as found:
        found.publish(DATA, {"README.md": b"# Card\n"})
        yield found


def failed(call) -> Exception:
    with pytest.raises(Exception) as caught:  # noqa: PT011 (whatever the library raises)
        call()
    return caught.value


def told(error: BaseException, program: str = "pampa-common") -> tuple[str, str]:
    found = failures.explain(error, program)
    assert found is not None, repr(error)
    return found.why, found.do


# --- Hugging Face ------------------------------------------------------------------------------------------


def test_an_unknown_version_is_named(fake):
    error = failed(lambda: Hub().snapshot(DATA, ["*"], revision="refs/pr/9"))
    assert told(error) == ("Hugging Face has no version refs/pr/9.", "Check the version's name.")


def test_an_absent_file_is_named(fake):
    error = failed(lambda: Hub().download(DATA, "nope.txt"))
    assert told(error) == (
        "Hugging Face has nothing at https://huggingface.co/datasets/me/data/resolve/main/nope.txt",
        "Check the names and the version you gave.",
    )


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_says_where_the_key_is(fake, status):
    fake.fail("info", status)
    why, do = told(failed(lambda: Hub().revision(DATA)))
    assert why == "Hugging Face refused access to https://huggingface.co/api/datasets/me/data"
    assert do == "Check the name, and that your key gives access to it (HF_TOKEN, or the file ~/.hf_token)."


@pytest.mark.parametrize(
    ("failure", "why", "do"),
    [
        (
            429,
            "Hugging Face is too busy or down (error 429).",
            "Wait a few minutes, then run the command again.",
        ),
        (
            500,
            "Hugging Face is too busy or down (error 500).",
            "Wait a few minutes, then run the command again.",
        ),
        (
            503,
            "Hugging Face is too busy or down (error 503).",
            "Wait a few minutes, then run the command again.",
        ),
        (CUT, "Hugging Face did not answer.", "Check the network, then run the command again."),
    ],
)
def test_a_hub_that_never_answers_well(fake, failure, why, do):
    fake.fail("info", *[failure] * 12)
    assert told(failed(lambda: Hub().revision(DATA))) == (why, do)


def test_a_download_reported_as_a_missing_file_tells_its_cause():
    error = FileNotFoundError("cannot find the requested files in the local cache")
    error.__cause__ = httpx2.ConnectError("refused", request=httpx2.Request("GET", "https://cdn.hf.co/a"))
    assert told(error) == ("Hugging Face did not answer.", "Check the network, then run the command again.")


def test_an_error_without_its_request_names_no_server():
    assert told(httpx2.ConnectError("refused"))[0] == "The server did not answer."


def test_the_hub_switched_off_and_no_key():
    assert told(OfflineModeIsEnabled("off")) == (
        "Hugging Face is switched off by HF_HUB_OFFLINE.",
        "Unset HF_HUB_OFFLINE.",
    )
    assert told(LocalTokenNotFoundError("none")) == (
        "There is no Hugging Face key on this machine.",
        "Put one in HF_TOKEN, or the file ~/.hf_token.",
    )


# --- Other servers -----------------------------------------------------------------------------------------


def refused(code: int) -> HTTPError:
    with HTTPError("https://example.org/a.zip", code, "refused", Message(), None) as error:  # closes its body
        return error


def test_another_server_is_named_and_needs_no_key():
    assert told(refused(404)) == (
        "example.org has nothing at https://example.org/a.zip",
        "Check the names and the version you gave.",
    )
    assert told(refused(403)) == (
        "example.org refused access to https://example.org/a.zip",
        "Check the address.",
    )


@pytest.mark.parametrize(
    "error", [URLError("unknown host"), ConnectionResetError(), TimeoutError(), IncompleteRead(b"")]
)
def test_a_lost_connection(error):
    assert told(error) == ("The server did not answer.", "Check the network, then run the command again.")


# --- This machine ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("read", [lambda path: path.read_text(), pl.read_parquet])
def test_a_missing_file_is_named(tmp_path, monkeypatch, read):
    monkeypatch.chdir(tmp_path)
    path = Path("a.parquet")
    assert told(failed(lambda: read(path))) == (
        f"Not found: {path}",
        "Check the path, and that the step that makes this file has run.",
    )


def test_a_long_path_ends_with_the_name_of_the_missing_file(tmp_path):
    found = told(failed(lambda: pl.read_parquet(tmp_path / ("long" * 50) / "a.parquet")))[0]
    assert found.startswith("Not found: ")
    assert found.endswith("/a.parquet")


def test_a_file_missing_from_the_hub_s_file_system_is_named():
    assert told(FileNotFoundError("datasets/me/data/a.txt"))[0] == "Not found: datasets/me/data/a.txt"


def test_a_folder_in_place_of_a_file(tmp_path):
    assert told(failed(tmp_path.read_text)) == (
        f"Is a directory: '{tmp_path}'",
        "Check the path and your rights on it.",
    )


FULL = ("The disk or your quota on it is full.", "Free some space, then run the command again.")


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.ENOSPC, "No space left on device"),
        OSError(errno.EDQUOT, "Disk quota exceeded"),
        RuntimeError("Data processing error: No space left on device (os error 28)"),
    ],
)
def test_a_full_disk(error):
    assert told(error) == FULL


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="Linux only")
def test_a_disk_that_polars_finds_full():
    assert told(failed(lambda: pl.DataFrame({"a": range(10**6)}).write_parquet("/dev/full"))) == FULL


@pytest.mark.parametrize(
    ("module", "do"),
    [
        ("shapely.geometry", "Install it with: uv sync --extra places"),
        ("radon", "Install it with: uv sync --extra tools"),
        ("no_such_library", "Run `uv sync` in the package's folder."),
    ],
)
def test_a_missing_library_names_the_extra_that_has_it(module, do):
    error = ModuleNotFoundError(f"No module named {module!r}", name=module)
    assert told(error) == (f"The library {module.partition('.')[0]} is not installed.", do)


def test_a_program_without_libraries_can_miss_one(monkeypatch):
    monkeypatch.setattr(failures.metadata, "requires", lambda _: None)
    assert told(ModuleNotFoundError(name="torch"))[1] == "Run `uv sync` in the package's folder."


# --- Bugs --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        ValueError("shapes differ"),
        KeyError("polygon_id"),
        RuntimeError("no cause"),
        OSError(errno.EIO, "Input/output error"),
        refused(400),
        ModuleNotFoundError(name="pampa_common.nope"),
        ModuleNotFoundError("import of x halted"),
    ],
)
def test_an_unexpected_error_is_not_explained(error):
    assert failures.explain(error, "pampa-common") is None


# --- The run of a command ----------------------------------------------------------------------------------

STOPPED = CannotRunError("Work is left.", "Run embed-work.")


def run(capsys, monkeypatch, *, details: bool = False, job: str | None = None) -> str:
    """What ``pampa-x --quick fill --pr 7`` writes when it raises ``STOPPED``."""

    def app(*, args: list[str], prog_name: str) -> None:
        assert args == ["--quick", "fill", "--name", "a b"]
        assert prog_name == "pampa-x"
        failures.DETAILS.set(details)
        raise STOPPED

    for name in ("OAR_JOB_ID", "CI"):
        monkeypatch.delenv(name, raising=False)
    if job:
        monkeypatch.setenv(job, "1")
    monkeypatch.setattr(sys, "argv", ["pampa-x", "--quick", "fill", "--name", "a b"])
    with pytest.raises(SystemExit) as stopped:
        failures.run(app, "pampa-x")
    assert stopped.value.code == 1
    written = capsys.readouterr()
    assert not written.out
    return str(written.err)


def test_a_known_failure_is_four_lines(capsys, monkeypatch):
    text = run(capsys, monkeypatch)
    assert text == (
        "pampa-x fill failed.\n"
        "  Why: Work is left.\n"
        "  Next: Run embed-work.\n"
        "  Full details: pampa-x --details --quick fill --name 'a b'\n"
    )
    assert len(text.splitlines()) == MOST_LINES
    assert "before the command" in failures.DETAILS_HELP  # where that line puts the option


SHORT = "pampa-x fill failed.\n  Why: Work is left.\n  Next: Run embed-work.\n"


def test_the_details_come_before_the_message(capsys, monkeypatch):
    text = run(capsys, monkeypatch, details=True)
    assert text.startswith("Traceback (most recent call last)")
    assert text.endswith("\n" + SHORT)


@pytest.mark.parametrize("job", ["OAR_JOB_ID", "CI"])
def test_the_log_of_a_job_always_has_the_details(capsys, monkeypatch, job):
    text = run(capsys, monkeypatch, job=job)
    assert text.startswith("Traceback (most recent call last)")
    assert text.endswith("\n" + SHORT)


def test_a_command_that_finishes_says_nothing(capsys):
    failures.run(lambda **_: None, "pampa-x")
    assert capsys.readouterr() == ("", "")


def test_an_old_option_name_reaches_the_command_with_its_new_name(capsys, monkeypatch):
    given = []
    monkeypatch.setattr(sys, "argv", ["pampa-corpus", "explorer-build", "--release", "v5.3"])
    failures.run(lambda args, **_: given.extend(args), "pampa-corpus")
    assert given == ["explorer-build", "--revision", "v5.3"]
    assert capsys.readouterr().err.startswith("--release is now --revision.")


def test_a_bug_goes_through(monkeypatch):
    def app(**_: object) -> None:
        raise KeyError("polygon_id")

    with pytest.raises(KeyError, match="polygon_id"):
        failures.run(app, "pampa-x")


def test_the_reason_survives_a_worker_process():
    copy = pickle.loads(pickle.dumps(STOPPED))  # noqa: S301 (made on the line above)
    assert (str(copy), copy.do) == ("Work is left.", "Run embed-work.")


def test_a_library_missing_from_a_command_names_the_extra_of_its_program(capsys, monkeypatch):
    def app(**_: str) -> None:
        raise ModuleNotFoundError(name="shapely")

    monkeypatch.setattr(sys, "argv", ["pampa-common", "--quick"])
    with pytest.raises(SystemExit):
        failures.run(app, "pampa-common")
    said = capsys.readouterr().err
    assert "  Why: The library shapely is not installed.\n" in said
    assert "  Next: Install it with: uv sync --extra places\n" in said


def test_a_library_is_found_however_its_name_is_written(monkeypatch):
    wanted = ["Faiss-CPU>=1 ; extra == 'search'", "open-clip-torch ; extra == 'photos'"]
    monkeypatch.setattr(failures.metadata, "requires", lambda _: wanted)
    assert told(ModuleNotFoundError(name="faiss"))[1] == "Install it with: uv sync --extra search"
    assert told(ModuleNotFoundError(name="open_clip"))[1] == "Install it with: uv sync --extra photos"


def test_a_refusal_whose_address_is_not_known_names_none():
    error = refused(403)
    del error.url
    assert told(error) == ("The server refused access to ", "Check the address.")
