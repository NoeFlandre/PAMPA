"""Retry a call to the Hub, or to any HTTP server, while its failure is worth waiting out.

A failure is transient when no answer came back (an ``OSError`` such as a reset connection, a timeout or
an unknown host, as ``requests`` and ``urllib`` raise, an answer cut short, or the ``TransportError`` of
``httpx``), when the server asks to slow down (429 Too Many Requests) or when it failed (5xx). Any other
answer is final and raised at once: a missing file stays missing, a refused token stays refused. The server's
``Retry-After`` (seconds or a date) or ``RateLimit`` header sets the wait. Without one that asks for a wait,
it doubles from ``first_s``, up to ``MAX_WAIT_S``. Each wait is logged to standard error, so a job's log
shows it. ``Pacer`` keeps a process under a request rate, so that it rarely needs a retry at all.
"""

from __future__ import annotations

import math
import re
import sys
import threading
import time
from datetime import UTC
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from http.client import IncompleteRead
from typing import TYPE_CHECKING, TypeVar, cast

from pampa_common import clock

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

MAX_WAIT_S = 300.0
# Errors of huggingface_hub that are an OSError although trying again changes nothing: matched by name, so
# that the library is not a dependency.
_FINAL = {"OfflineModeIsEnabled", "LocalTokenNotFoundError"}
# Its errors that only report another failure, which they name as their cause.
_REPORTS = {"RevisionResolutionError"}
# In `RateLimit: "resolvers";r=0;t=55`, no request is left (r) and the limit resets in 55 seconds (t).
_RESET = re.compile(r";\s*r=0;\s*t=(\d+)")


def status(error: BaseException) -> int | None:
    """The HTTP status of a failed request: a Hub error's ``response``, or a ``urllib`` error's ``code``."""
    found = getattr(getattr(error, "response", None), "status_code", None)
    code = found if found is not None else getattr(error, "code", None)
    return cast("int | None", code)  # pragma: no mutate (types only)


def _named(error: BaseException, names: set[str]) -> bool:
    """True when a class of ``error`` has one of the ``names``."""
    return any(kind.__name__ in names for kind in type(error).__mro__)


def cause(error: BaseException) -> BaseException:
    """The failure itself, when ``error`` only reports it.

    ``huggingface_hub`` reports a download that the Hub did not answer as a file missing from its cache, and
    an upload that failed as a ``RuntimeError``. Both name the failure as their cause, and so do the errors of
    ``_REPORTS``.
    """
    while error.__cause__ is not None and (
        isinstance(error, FileNotFoundError | RuntimeError) or _named(error, _REPORTS)
    ):
        error = error.__cause__
    return error


def _no_answer(error: BaseException) -> bool:
    """A dropped connection, a timeout or a cut answer.

    ``requests`` and ``urllib`` raise an ``OSError``, or an ``IncompleteRead`` when the answer is cut short.
    ``httpx`` (and the ``httpx2`` of ``huggingface_hub``) raises a ``TransportError``, matched by its name so
    that neither library is a dependency.
    """
    if isinstance(error, FileNotFoundError) or _named(error, _FINAL):
        return False
    return isinstance(error, OSError | IncompleteRead) or _named(error, {"TransportError"})


def transient(error: BaseException) -> bool:
    """True when no answer came back, or the server answered 429 or 5xx; a missing local file is final."""
    error = cause(error)
    code = status(error)
    if code is None:
        return _no_answer(error)
    return code == HTTPStatus.TOO_MANY_REQUESTS or code >= HTTPStatus.INTERNAL_SERVER_ERROR


def _seconds(retry_after: str) -> float | None:
    """The wait a ``Retry-After`` asks for, as seconds or until a date. None when it is neither."""
    try:
        seconds = float(retry_after)
        return None if math.isnan(seconds) else seconds
    except ValueError:
        pass
    try:
        date = parsedate_to_datetime(retry_after)
        return (date if date.tzinfo else date.replace(tzinfo=UTC)).timestamp() - clock.now().timestamp()
    except (ValueError, OverflowError):
        return None


def _headers(error: BaseException) -> Mapping[str, str]:
    """The headers of the answer: on a Hub error's ``response``, or on a ``urllib`` error itself."""
    response = getattr(error, "response", None)
    found = getattr(error if response is None else response, "headers", None) or {}
    return cast("Mapping[str, str]", found)  # pragma: no mutate (types only)


def _asked_s(error: BaseException) -> float | None:
    """The wait the server asks for: its ``Retry-After``, else the reset of its ``RateLimit``."""
    headers = _headers(error)
    after = _seconds(str(headers.get("Retry-After", "")))
    if after is not None and after > 0:  # a busy server may send 0, and is still busy at once
        return after
    reset = _RESET.search(headers.get("RateLimit", ""))
    is_limit = status(error) == HTTPStatus.TOO_MANY_REQUESTS
    return float(reset.group(1)) + 1 if reset and is_limit else None


def _wait_s(error: BaseException, first_s: float, attempt: int) -> float:
    """What the server asks for, else ``first_s`` doubled ``attempt`` times; never above the cap."""
    asked = _asked_s(cause(error))
    return min(MAX_WAIT_S, first_s * 2**attempt if asked is None else asked)


T = TypeVar("T")  # what the retried call returns


def retry(
    call: Callable[[], T],
    *,
    attempts: int = 6,
    first_s: float = 1.0,
    sleep: Callable[[float], None] | None = None,
    again: Callable[[BaseException], bool] = transient,
) -> T:
    """Call ``call`` at most ``attempts`` times while its failure is one ``again`` accepts; return its result.

    ``sleep`` defaults to ``time.sleep``, looked up at each wait.
    """
    for attempt in range(attempts - 1):
        try:
            return call()
        except Exception as error:
            if not again(error):
                raise
            wait = _wait_s(error, first_s, attempt)
            sys.stderr.write(f"{error}: retry {attempt + 1} of {attempts - 1} in {wait:.0f} s\n")
            (sleep or time.sleep)(wait)
    return call()


class Pacer:
    """Spaces the calls of one process so that it makes at most ``per_second`` of them, on average."""

    def __init__(
        self,
        per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._gap = 1.0 / per_second
        self._clock, self._sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next call may start."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self._gap
        if start > now:
            self._sleep(start - now)
