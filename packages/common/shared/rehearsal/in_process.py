"""The fake Hub behind the real client in the test's own process: the commands a test calls count as covered.

The job rehearsals run whole scripts in their own processes (`fixtures.grid`). A test of one command calls it
directly: `hugging_face` gives it a Hub to read and to open pull requests on, and takes it away afterwards.
"""

from __future__ import annotations

import io
import sys
from contextlib import contextmanager, redirect_stderr
from email.message import Message
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import HTTPError

import huggingface_hub
import pytest
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hub
from cluster import TOKEN

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from hub import FakeHub
    from typer import Typer

INSIDE = Path(__file__).resolve().parent / "inside"

# What the packages import by name from `huggingface_hub`, and what stands in for it.
FUNCTIONS = {
    "hf_hub_download": hub._download,  # noqa: SLF001 (the two files are one library)
    "snapshot_download": hub._snapshot,  # noqa: SLF001
    "HfFileSystem": hub._FileSystem,  # noqa: SLF001
}


def runner(app: Typer) -> Callable[..., str]:
    """What runs one command of a package's command line in this process, and returns what it printed."""

    def run(*args: object, code: int = 0) -> str:
        """Run the command `args`, which must end with the exit code `code`."""
        done = CliRunner().invoke(app, [str(arg) for arg in args], catch_exceptions=False)
        assert done.exit_code == code, done.output
        return done.output

    return run


def failure(main: Callable[[], None], program: str, *args: object) -> list[str]:
    """The last lines a user reads when the command `args` of `program` fails at a terminal."""
    written = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, redirect_stderr(written):
        for name in ("OAR_JOB_ID", "CI"):
            patch.delenv(name, raising=False)
        patch.setattr(sys, "argv", [program, *map(str, args)])
        with pytest.raises(SystemExit) as stop:
            main()
    assert stop.value.code == 1, written.getvalue()
    assert "Traceback" not in written.getvalue()
    lines = written.getvalue().splitlines()
    return lines[lines.index(f"{program} {args[0]} failed.") :]


@pytest.fixture
def hugging_face(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    """An empty fake Hub that every call of `huggingface_hub` reaches until the test ends."""
    return stand_in(tmp_path / "hugging-face", monkeypatch)


def stand_in(root: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    """Put the fake Hub kept in `root` behind the client. What an earlier call left there is still there."""
    fake = hub.FakeHub(root / "hub")
    fake.root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("REHEARSAL_ROOT", str(root))
    monkeypatch.setenv("HF_HOME", str(root / "cache"))
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    for name, method in vars(hub._Api).items():  # noqa: SLF001
        if not name.startswith("_") and callable(method):
            monkeypatch.setattr(huggingface_hub.HfApi, name, method)
    for name, function in FUNCTIONS.items():
        _replace(monkeypatch, name, function)
    return fake


def _replace(monkeypatch: pytest.MonkeyPatch, name: str, function: object) -> None:
    """Put `function` everywhere the client's `name` was imported."""
    real = getattr(huggingface_hub, name)
    for module in list(sys.modules.values()):
        if vars(module).get(name) is real:
            monkeypatch.setattr(module, name, function)


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes | int]:
    """What every other site serves, by the start of its address: a test fills it."""
    return serve(monkeypatch)


def serve(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes | int]:
    """The pages `urllib` finds, empty at first. A number is the error a site answers with.

    An address that is not there fails the test.
    """
    pages: dict[str, bytes | int] = {}

    def urlopen(url: str, *_: object, **__: object) -> _Answer:
        found = next((page for start, page in pages.items() if url.startswith(start)), None)
        if found is None:
            raise AssertionError(f"the test serves nothing at {url}")
        if isinstance(found, int):
            raise HTTPError(url, found, "refused", Message(), None)
        return _Answer(found)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return pages


class _Answer(io.BytesIO):
    """An answer of a site, as `urllib` gives it."""

    def info(self) -> dict[str, str]:
        """Its headers: none."""
        return {}


@contextmanager
def gpu_libraries(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Import the stand-ins of the GPU libraries (`inside/`) in place of the real ones, installed or not."""
    names = {path.stem for path in INSIDE.iterdir()} - {"sitecustomize"}
    for name in [name for name in sys.modules if name.partition(".")[0] in names]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(INSIDE)
    yield
    for name, module in list(sys.modules.items()):
        if (getattr(module, "__file__", None) or "").startswith(str(INSIDE)):
            del sys.modules[name]
