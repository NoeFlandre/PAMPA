"""``pampa_common.retry``: which failures are waited out, how long, and how often."""

import importlib
from email.message import Message
from http.client import IncompleteRead
from importlib.util import find_spec
from urllib.error import HTTPError, URLError

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pampa_common import retry


class Answer:
    def __init__(self, status: int, retry_after: str | None = None, rate_limit: str | None = None) -> None:
        self.status_code = status
        sent = {"Retry-After": retry_after, "RateLimit": rate_limit}
        self.headers = {name: value for name, value in sent.items() if value is not None}


class HttpError(Exception):
    """Shaped as a Hub error: the server's answer is ``response``."""

    def __init__(self, status: int, retry_after: str | None = None, rate_limit: str | None = None) -> None:
        super().__init__(f"HTTP {status}")
        self.response = Answer(status, retry_after, rate_limit)


class UrlError(Exception):
    """Shaped as a ``urllib`` HTTPError: the status is ``code``."""

    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.code = code


class OfflineModeIsEnabled(ConnectionError):  # noqa: N818 (the name huggingface_hub gives it)
    """The Hub is switched off: no request will ever be made."""


def not_found(cause: Exception) -> FileNotFoundError:
    """As huggingface_hub reports a download that failed because of ``cause``: a file missing on the disk."""
    error = FileNotFoundError("cannot find the requested files in the local cache")
    error.__cause__ = cause
    return error


def not_sent(cause: Exception) -> RuntimeError:
    """As huggingface_hub reports a large file whose upload failed because of ``cause``."""
    error = RuntimeError("Error while uploading 'a.parquet' to the Hub.")
    error.__cause__ = cause
    return error


class DroppedError(OSError):
    """Shaped as a ``requests`` connection error or timeout: an ``OSError`` with no answer."""


class Failing:
    """A call that raises ``errors`` in turn, then returns "ok"; ``calls`` counts the calls."""

    def __init__(self, *errors: Exception) -> None:
        self.left = list(errors)
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.left:
            raise self.left.pop(0)
        return "ok"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (HttpError(404), 404),
        (UrlError(503), 503),
        (ConnectionError("reset"), None),
        (ValueError("bug"), None),
    ],
)
def test_the_status_is_read_from_a_hub_or_urllib_error(error, status):
    assert retry.status(error) == status


class TransportError(Exception):
    """As httpx (and huggingface_hub's httpx2) names the failures where no answer came back."""


class ConnectError(TransportError):
    """httpx's reset or refused connection: not an OSError."""


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (HttpError(429), True),
        (HttpError(500), True),
        (HttpError(503), True),
        (ConnectionError("reset"), True),
        (TimeoutError(), True),
        (DroppedError("connection aborted"), True),
        (URLError("name or service not known"), True),
        (ConnectError("[Errno 104] Connection reset by peer"), True),
        (HttpError(404), False),
        (HttpError(401), False),
        (HttpError(412), False),
        (ValueError("a bug"), False),
        (FileNotFoundError("data/missing.parquet"), False),
        (not_found(HttpError(503)), True),
        (not_found(ConnectError("connection refused")), True),
        (not_found(HttpError(404)), False),
        (not_sent(HttpError(500)), True),
        (not_sent(HttpError(403)), False),
        (RuntimeError("a bug"), False),
        (OfflineModeIsEnabled("HF_HUB_OFFLINE=1"), False),
    ],
)
def test_only_a_missing_answer_a_rate_limit_or_a_server_error_is_transient(error, expected):
    assert retry.transient(error) is expected


# The errors of the libraries under our calls that are final when they come without an HTTP status.
FINAL = {
    "http.client": """
        BadStatusLine CannotSendHeader CannotSendRequest HTTPException ImproperConnectionState InvalidURL
        LineTooLong NotConnected ResponseNotReady UnimplementedFileMode UnknownProtocol
        UnknownTransferEncoding
    """,
    "httpx2": """
        CookieConflict DecodingError HTTPError HTTPStatusError InvalidURL RequestError
        RequestNotRead ResponseNotRead StreamClosed StreamConsumed StreamError TooManyRedirects
    """,
    "huggingface_hub.errors": """
        CLIError CLIExtensionInstallError CacheNotFound CachedRepoTreeNotFoundError
        ConfirmationError CorruptedCacheException DDUFCorruptedFileError DDUFError DDUFExportError
        DDUFInvalidEntryNameError DeviceCodeError EntryNotFoundError FileDuplicationError
        GenerationError HFValidationError HTTPError HfUriError IncompleteGenerationError
        IncompleteSnapshotError InferenceEndpointError LocalEntryNotFoundError
        LocalTokenNotFoundError NotASafetensorsRepoError OIDCError OfflineModeIsEnabled
        OverloadedError RevisionResolutionError SafetensorsParsingError SandboxCommandError
        SandboxError StrictDataclassClassValidationError StrictDataclassDefinitionError
        StrictDataclassError StrictDataclassFieldValidationError TextGenerationError UnknownError
        ValidationError XetDownloadError
    """,
}


@pytest.mark.parametrize("library", FINAL)
def test_each_error_of_the_libraries_is_waited_out_or_known_to_be_final(library):
    """A new version can add an error: say here that it is final, or let ``retry`` wait it out."""
    known = set(FINAL[library].split())
    if library == "httpx2" and find_spec(library) is None:
        library = "httpx"  # its older name, which huggingface_hub 1 brings
    module = importlib.import_module(library)
    kinds = [kind for kind in vars(module).values() if isinstance(kind, type) and issubclass(kind, Exception)]
    final = {kind.__name__ for kind in kinds if not retry.transient(kind.__new__(kind))}
    assert final <= known


def test_a_revision_that_could_not_be_resolved_reports_why():
    class RevisionResolutionError(Exception):
        pass

    error = RevisionResolutionError("main")
    assert not retry.transient(error)
    error.__cause__ = ConnectError("connection refused")
    assert retry.transient(error)


def test_a_transient_failure_is_waited_out_doubling_from_the_first_wait():
    slept: list[float] = []
    call = Failing(HttpError(429), HttpError(502), ConnectionError())
    assert retry.retry(call, sleep=slept.append, first_s=2.0) == "ok"
    assert slept == [2.0, 4.0, 8.0]
    assert call.calls == 4


def test_the_server_sets_the_wait_when_it_says_so():
    slept: list[float] = []
    reported = not_sent(HttpError(429, retry_after="18"))
    assert retry.retry(Failing(HttpError(429, retry_after="17"), reported), sleep=slept.append) == "ok"
    assert slept == [17.0, 18.0]


@pytest.mark.parametrize(
    ("error", "wait"),
    [
        (HttpError(429, rate_limit='"resolvers";r=0;t=55'), 56.0),  # one more second, the reset is rounded
        (HttpError(429, rate_limit='"api";r=12;t=55'), 1.0),  # another limit refused the request
        (HttpError(503, rate_limit='"api";r=0;t=55'), 1.0),
        (HttpError(429, retry_after="17", rate_limit='"api";r=0;t=55'), 17.0),
    ],
)
def test_a_rate_limit_is_waited_out_until_it_resets(error, wait):
    slept: list[float] = []
    assert retry.retry(Failing(error), sleep=slept.append) == "ok"
    assert slept == [wait]


def test_a_urllib_error_sets_the_wait_too():
    """``urllib`` puts the answer's headers on the error itself."""
    headers = Message()
    headers["Retry-After"] = "17"
    slept: list[float] = []
    asked = HTTPError("https://example.org", 429, "Too Many Requests", headers, None)
    silent = HTTPError("https://example.org", 503, "Unavailable", Message(), None)
    with asked, silent:
        assert retry.retry(Failing(asked, silent), sleep=slept.append) == "ok"
    assert slept == [17.0, 2.0]


@pytest.mark.parametrize("asked", ["0", "Mon, 01 Jan 2024 00:00:00 GMT"])
def test_a_busy_server_that_asks_for_no_wait_is_given_one(asked):
    """New tries at once would all find it busy, and the call would give up in a fraction of a second."""
    slept: list[float] = []
    assert retry.retry(Failing(*[HttpError(503, asked)] * 3), sleep=slept.append) == "ok"
    assert slept == [1.0, 2.0, 4.0]


def test_the_wait_never_passes_the_cap():
    slept: list[float] = []
    retry.retry(Failing(*[HttpError(503)] * 5), sleep=slept.append, first_s=100.0)
    assert slept == [100.0, 200.0, retry.MAX_WAIT_S, retry.MAX_WAIT_S, retry.MAX_WAIT_S]


def test_any_other_failure_is_raised_at_once():
    slept: list[float] = []
    call = Failing(HttpError(404))
    with pytest.raises(HttpError, match="404"):
        retry.retry(call, sleep=slept.append)
    assert (call.calls, slept) == (1, [])


def test_the_last_attempt_raises_its_failure():
    slept: list[float] = []
    call = Failing(*[HttpError(429)] * 3)
    with pytest.raises(HttpError, match="429"):
        retry.retry(call, attempts=3, sleep=slept.append)
    assert (call.calls, len(slept)) == (3, 2)


def test_the_caller_can_wait_out_more_failures():
    slept: list[float] = []
    call = Failing(HttpError(412))
    assert retry.retry(call, sleep=slept.append, again=lambda e: retry.status(e) == 412) == "ok"
    assert slept == [1.0]


def test_each_wait_is_logged(capsys):
    retry.retry(Failing(HttpError(429)), sleep=lambda _: None, first_s=3.0)
    assert capsys.readouterr().err == "HTTP 429: retry 1 of 5 in 3 s\n"


@given(st.integers(min_value=1, max_value=8), st.floats(min_value=0.1, max_value=100.0))
def test_the_waits_never_shrink_and_stay_under_the_cap(attempts, first_s):
    slept: list[float] = []
    retry.retry(
        Failing(*[HttpError(503)] * (attempts - 1)), attempts=attempts, sleep=slept.append, first_s=first_s
    )
    assert len(slept) == attempts - 1
    assert slept == sorted(slept)
    assert all(0 < wait <= retry.MAX_WAIT_S for wait in slept)


def test_pacer_spaces_the_calls_of_one_process():
    now, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    pacer = retry.Pacer(2.5, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        pacer.wait()
    assert slept == [0.4, 0.4]


@pytest.mark.parametrize(
    ("retry_after", "wait"),
    [
        ("soon", 2.0),
        ("", 2.0),
        ("nan", 2.0),
        ("-5", 2.0),
        ("inf", retry.MAX_WAIT_S),
        ("Thu, 01 Jan 1970 00:01:30 GMT", 60.0),
        ("Thu, 01 Jan 1970 00:01:30 -0000", 60.0),
    ],
)
def test_a_retry_after_that_is_a_date_or_unreadable_still_gives_a_wait(monkeypatch, retry_after, wait):
    monkeypatch.setattr(retry.time, "time", lambda: 30.0)
    slept: list[float] = []
    call = Failing(HttpError(429, retry_after=retry_after))
    assert retry.retry(call, sleep=slept.append, first_s=2.0) == "ok"
    assert slept == [wait]


@given(st.text())
def test_no_retry_after_header_stops_the_retry(retry_after):
    slept: list[float] = []
    assert retry.retry(Failing(HttpError(429, retry_after=retry_after)), sleep=slept.append) == "ok"
    assert 0 <= slept[0] <= retry.MAX_WAIT_S


def test_an_answer_cut_short_is_transient():
    assert retry.transient(IncompleteRead(b"half", 10))


@pytest.mark.parametrize(
    ("asked", "wait"),
    [
        ("0.5", 0.5),
        ("Thu, 01 Jan 1970 01:01:30 +0100", 60.0),
        ("Thu, 01 Jan 1970 00:01:30 -0000", 60.0),
        ("nan", None),
    ],
)
def test_the_wait_asked_for_is_in_seconds_or_until_a_date_of_any_time_zone(monkeypatch, asked, wait):
    monkeypatch.setattr(retry.time, "time", lambda: 30.0)
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    retry.time.tzset()
    try:
        assert retry._seconds(asked) == wait
        assert retry._asked_s(HttpError(429, retry_after=asked)) == wait
    finally:
        monkeypatch.delenv("TZ")
        retry.time.tzset()


def test_a_pacer_uses_the_clock_of_the_machine_by_default():
    pacer = retry.Pacer(1000.0)
    pacer.wait()
    pacer.wait()
