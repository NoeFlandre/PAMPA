"""What a command says when it fails: what failed, why, and what to do next, in a few lines.

``run`` runs the command line of a package. ``explain`` knows the failures that the user can act on: no answer
or a refusal from a server, a missing file, a full disk, a missing library, and a step that raises
``CannotRunError``. Any other error is a bug, so it keeps its full details.

The full details of every failure are shown with ``--details``, and in the log of a Grid'5000 job or
a GitHub workflow, where running the command again only to see them is slow. Standard library only.
"""

from __future__ import annotations

import errno
import re
import shlex
import sys
import traceback
from contextvars import ContextVar
from http import HTTPStatus
from http.client import IncompleteRead
from importlib import metadata
from typing import TYPE_CHECKING
from urllib.error import URLError
from urllib.parse import unquote, urlsplit

from pampa_common import option_names, retry
from pampa_common.log import unattended

if TYPE_CHECKING:
    from collections.abc import Callable

# Set by the ``--details`` option of the package that runs.
DETAILS = ContextVar("details", default=False)
DETAILS_HELP = "Show the full details of an error. Goes before the command."

HUB = "Hugging Face"
_HUB_HOSTS = ("huggingface.co", "hf.co")
_KEY = "HF_TOKEN, or the file ~/.hf_token"
_AGAIN = "then run the command again"
_FULL = {errno.ENOSPC, errno.EDQUOT}
_MISSING = (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError)
_ERRNO = re.compile(r"\[Errno \d+\] | \(os error \d+\)")
# Polars and the Hub's downloader keep the system's error number only in their text.
_POLARS_HINT = " (set POLARS_VERBOSE="  # after a long path, of which Polars gives only the end
_OS_ERROR = re.compile(r"\(os error (\d+)\)(?:: )?")
_VERSION = re.compile(r"/(?:revision|resolve|tree)/([^/?]+)")


class CannotRunError(Exception):
    """A step refuses to run for a reason that the user can fix: ``why``, and what to ``do`` about it."""

    def __init__(self, why: str, do: str) -> None:
        super().__init__(why, do)
        self.why, self.do = why, do

    def __str__(self) -> str:  # ty: ignore[missing-override-decorator]
        """The reason."""
        return self.why


def _is_a(error: BaseException, name: str) -> bool:
    """True when a class of ``error`` is called ``name``, so that its library is not a dependency."""
    return any(kind.__name__ == name for kind in type(error).__mro__)


def _extra(library: str, program: str) -> str | None:
    """The extra of ``program`` that installs ``library``, whose name can be the start of it (faiss-cpu)."""
    name = re.escape(library).replace("_", "[-_]")
    wanted = re.compile(rf"{name}\b.*extra == ['\"]([^'\"]+)['\"]", re.IGNORECASE)
    matches = map(wanted.match, metadata.requires(program) or [])
    return next((match[1] for match in matches if match), None)


def _library(error: BaseException, program: str) -> CannotRunError | None:
    """A library that is not installed. One of our own modules missing is a bug."""
    if not isinstance(error, ModuleNotFoundError) or (error.name or "pampa").startswith("pampa"):
        return None
    library = str(error.name).partition(".")[0]
    extra = _extra(library, program)
    do = f"Install it with: uv sync --extra {extra}" if extra else "Run `uv sync` in the package's folder."
    return CannotRunError(f"The library {library} is not installed.", do)


def _disk(error: BaseException) -> CannotRunError | None:
    """A full disk, or a full quota."""
    text = _OS_ERROR.search(str(error))
    code = int(text[1]) if text else getattr(error, "errno", None)
    if code not in _FULL:
        return None
    return CannotRunError("The disk or your quota on it is full.", f"Free some space, {_AGAIN}.")


def _file(error: BaseException) -> CannotRunError | None:
    """A file or a folder that is missing, or that cannot be used."""
    if not isinstance(error, _MISSING):
        return None
    if isinstance(error, FileNotFoundError):
        path = error.filename or _OS_ERROR.split(str(error))[-1].partition(_POLARS_HINT)[0]
        return CannotRunError(
            f"Not found: {path}", "Check the path, and that the step that makes this file has run."
        )
    return CannotRunError(_ERRNO.sub("", str(error)), "Check the path and your rights on it.")


def _address(error: BaseException) -> str:
    """The address that the failed request asked for, or nothing."""
    try:
        found = getattr(error, "response", None) or getattr(error, "request", None) or error
    except RuntimeError:  # httpx: the error knows no request
        return ""
    return str(getattr(found, "url", ""))


def _server(address: str) -> str:
    """The server's name."""
    host = urlsplit(address).hostname or "The server"
    return HUB if host.endswith(_HUB_HOSTS) else host


def _absent(error: BaseException, server: str, address: str) -> CannotRunError:
    """A 404 answer: the version, the repository or the file does not exist."""
    version = _VERSION.search(address)
    if version and _is_a(error, "RevisionNotFoundError"):
        return CannotRunError(f"{server} has no version {unquote(version[1])}.", "Check the version's name.")
    return CannotRunError(f"{server} has nothing at {address}", "Check the names and the version you gave.")


def _refused(server: str, address: str) -> CannotRunError:
    """A 401 or 403 answer. Hugging Face also gives it for a repository that does not exist."""
    key = f"Check the name, and that your key gives access to it ({_KEY})."
    return CannotRunError(
        f"{server} refused access to {address}", key if server == HUB else "Check the address."
    )


def _answer(error: BaseException, status: int) -> CannotRunError | None:
    """A server that refused the request, or that failed. A request that makes no sense is a bug."""
    address = _address(error)
    server = _server(address)
    if status == HTTPStatus.NOT_FOUND:
        return _absent(error, server, address)
    if status in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
        return _refused(server, address)
    if retry.transient(error):
        return CannotRunError(
            f"{server} is too busy or down (error {status}).", f"Wait a few minutes, {_AGAIN}."
        )
    return None


def _no_answer(error: BaseException) -> CannotRunError | None:
    """No network, or a connection that was cut."""
    if _is_a(error, "OfflineModeIsEnabled"):
        return CannotRunError(f"{HUB} is switched off by HF_HUB_OFFLINE.", "Unset HF_HUB_OFFLINE.")
    if _is_a(error, "LocalTokenNotFoundError"):
        return CannotRunError(f"There is no {HUB} key on this machine.", f"Put one in {_KEY}.")
    lost = isinstance(error, URLError | ConnectionError | TimeoutError | IncompleteRead)
    if not lost and not _is_a(error, "TransportError"):
        return None
    return CannotRunError(f"{_server(_address(error))} did not answer.", f"Check the network, {_AGAIN}.")


def _local(error: BaseException, program: str) -> CannotRunError | None:
    """What went wrong on this machine, or before a server answered."""
    return _library(error, program) or _disk(error) or _file(error) or _no_answer(error)


def explain(error: BaseException, program: str) -> CannotRunError | None:
    """Why ``program`` failed and what to do next. None when the error is unexpected, so probably a bug."""
    error = retry.cause(error)
    if isinstance(error, CannotRunError):
        return error
    status = retry.status(error)
    return _local(error, program) if status is None else _answer(error, status)


def _report(failure: CannotRunError, program: str, args: list[str], *, detailed: bool) -> str:
    """The lines that tell a failure."""
    command = next((arg for arg in args if not arg.startswith("-")), "")
    lines = [f"{program} {command} failed.", f"  Why: {failure.why}", f"  Next: {failure.do}"]
    if not detailed:
        lines.append(f"  Full details: {shlex.join([program, '--details', *args])}")
    return "\n".join(lines) + "\n"


def run(app: Callable[..., object], program: str) -> None:
    """Run the Typer ``app`` of the package ``program``. Exit with 1 and a few lines on a known failure.

    The older names of the options still work (``option_names``).
    """
    args = option_names.todays(program, sys.argv[1:])
    try:
        app(args=args, prog_name=program)
    except Exception as error:
        failure = explain(error, program)
        if failure is None:
            raise
        detailed = DETAILS.get() or unattended()
        if detailed:
            traceback.print_exception(error)
        sys.stderr.write(_report(failure, program, args, detailed=detailed))
        sys.exit(1)
