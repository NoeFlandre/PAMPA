"""Read web pages as a polite visitor.

- ``robots.txt`` decides. A page it refuses is not read, nor one whose ``robots.txt`` cannot be read. A site
  without that file accepts every visitor.
- One request at a time to a host, ``gap_s`` apart, or the ``Crawl-delay`` of the site when it is longer. A
  site that asks for more than ``longest_wait_s`` is left out.
- All of Wikimedia is one site, with rules of its own: six requests at a time, 200 per minute.
- A busy site (429, 503) that says when to come back is asked again, up to three times, each time twice as
  late, as long as the wait is within ``longest_wait_s``.
- Only public addresses, at each redirect too: anyone can write an address in OpenStreetMap, also one inside
  the network where this runs.
- HTML and plain text only, up to ``MAX_BYTES``, also once unpacked (``grow.packed``).

A page that cannot be read raises nothing: its ``Page`` says why, in the words of ``texts/website/pages``.
"""

import ipaddress
import socket
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from http.client import HTTPException, HTTPResponse, IncompleteRead
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, cast, override
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pampa_corpus.grow.foreign import foreign
from pampa_corpus.grow.packed import unpacked
from pampa_corpus.grow.page import main_text

if TYPE_CHECKING:
    from protego import Protego

AGENT = "PAMPA"  # the name that a robots.txt can give rules for
USER_AGENT = f"{AGENT}/1.0 (https://github.com/NoeFlandre/PAMPA)"  # who reads, and where to ask
MAX_BYTES, MAX_ROBOTS_BYTES = 20_000_000, 500_000
MAX_REDIRECTS = 3
TIMEOUT_S = 30.0  # without a byte
DEADLINE_S = 120.0  # for the whole answer
TYPES = ("text/html", "application/xhtml+xml", "text/plain")
WIKIMEDIA = (".wikipedia.org", ".wikivoyage.org", ".wikidata.org")
# https://wikitech.wikimedia.org/wiki/Robot_policy allows a reader of pages up to 9 requests at a time and 20
# per second. We stay well below: 200 per minute, like a visitor of the API without an account.
WIKIMEDIA_AT_ONCE, WIKIMEDIA_GAP_S = 6, 0.3
_BUSY = (HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.SERVICE_UNAVAILABLE)
_UNREADABLE = frozenset({"br", "zstd", "compress"})  # what `grow.packed` cannot unpack
_NO_ROBOTS = (HTTPStatus.NOT_FOUND, HTTPStatus.GONE)
_CHUNK = 65_536
_ASKED = MappingProxyType({"Accept": ", ".join(TYPES), "Accept-Encoding": "gzip"})
# Why a page is lost: its site does not answer or has a new owner, or the page is no longer there. A site that
# refuses its visitor is not lost.
LOST = frozenset({"dns_resolution_failed", "URLError", "http_404", "http_410", "squatted"})


class Page(NamedTuple):
    """What reading one address gave: its text, or why there is none."""

    url: str
    text_status: str  # success, empty, invalid_url, unsafe_url, robots_disallowed or fetch_error
    text: str | None = None
    reason: str | None = None


class Answer(NamedTuple):
    """The answer of a site. The names of the ``headers`` are in lower case."""

    status: int
    headers: Mapping[str, str]
    content: bytes = b""


class LeftOutError(Exception):
    """A page that is not read: its ``text_status``, and the reason."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


class _NoRedirect(HTTPRedirectHandler):
    """Gives a redirect back as it is, so that ``Web`` checks its target first."""

    @override
    def redirect_request(self, *_: object, **__: object) -> None:
        return None


def _content(answer: HTTPResponse | HTTPError) -> bytes:
    """The content of ``answer``, up to just over ``MAX_BYTES``."""
    end, content = time.monotonic() + DEADLINE_S, bytearray()
    while len(content) <= MAX_BYTES and (chunk := answer.read(_CHUNK)):
        content += chunk
        if time.monotonic() > end:
            raise TimeoutError
    return bytes(content)


def _refuse_cut(answer: HTTPResponse | HTTPError, content: bytes) -> None:
    """Refuse a page that stopped before the length that its site gave. Nobody reads an error page."""
    if isinstance(answer, HTTPResponse) and answer.length and len(content) <= MAX_BYTES:
        raise IncompleteRead(content, answer.length)


def _site(url: str) -> str:
    """What is asked as one site: a host, or all of Wikimedia, whose hosts are one service."""
    host = urlsplit(url).netloc
    return "wikimedia" if host.endswith(WIKIMEDIA) else host


def ask(url: str, headers: Mapping[str, str] = _ASKED) -> Answer:
    """One request, without following a redirect. The content stops just over ``MAX_BYTES``."""
    request = Request(url, headers={"User-Agent": USER_AGENT, **headers})  # noqa: S310 (`address`)
    try:
        answer = build_opener(_NoRedirect).open(request, timeout=TIMEOUT_S)
    except HTTPError as error:
        answer = error
    with answer:
        given = {name.lower(): value for name, value in answer.headers.items()}
        content = _content(answer)
        _refuse_cut(answer, content)
        if answer.status == HTTPStatus.OK:  # neither an error page nor a part of a file (``grow.archive``)
            content = unpacked(content, given.get("content-encoding", ""), MAX_BYTES + 1)
        return Answer(int(answer.status or 0), given, content)


@contextmanager
def stream(url: str) -> Generator[HTTPResponse]:
    """The content of a large file, to be read bit by bit."""
    request = Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 (`crawls.HOST`)
    try:
        answer = build_opener(_NoRedirect).open(request, timeout=TIMEOUT_S)
    except HTTPError as error:
        error.close()
        raise ConnectionError(f"{url}: http_{error.code}") from None
    with answer:
        yield cast("HTTPResponse", answer)  # pragma: no mutate (types only)


def _of_a_page(url: str) -> bool:
    """Whether a page can be at ``url``: not when it holds a password, for one."""
    parts = urlsplit(url)
    return (
        parts.scheme in {"http", "https"} and bool(parts.hostname) and not parts.username and parts.port != 0
    )


def address(raw: str) -> str:
    """The address to ask for a ``website`` tag, which often has no ``https://``."""
    url = raw.strip()
    try:
        from w3lib.url import safe_url_string  # the `grow` extra

        safe = safe_url_string(url if "://" in url else f"https://{url.removeprefix('//')}").partition("#")[0]
        right = _of_a_page(safe)
    except ValueError:
        raise LeftOutError("invalid_url", "not an address") from None
    if not right:
        raise LeftOutError("invalid_url", "not the address of a web page")
    return safe


def _target(url: str, location: str) -> str:
    """The address where a redirect of ``url`` leads.

    Python reads a header as Latin-1, but a site that does not escape its letters most often writes UTF-8.
    """
    with suppress(UnicodeError):
        location = location.encode("latin-1").decode()
    try:
        return address(urljoin(url, location))
    except ValueError:
        raise LeftOutError("invalid_url", "not an address") from None


def hosts(name: str) -> list[str]:
    """The network addresses of a host."""
    return [str(found[4][0]) for found in socket.getaddrinfo(name, None)]


@dataclass
class _Host:
    """When a host can be asked again, and by how many threads at a time."""

    least_s: float
    at_once: int = 1
    rules: threading.Lock = field(default_factory=threading.Lock)  # held while its robots.txt is read

    def __post_init__(self) -> None:
        self.asking, self.gap_s = threading.Semaphore(self.at_once), self.least_s
        self._turn, self._free_at = threading.Lock(), 0.0

    def wait(self) -> None:
        """Wait for the next turn. The one after is ``gap_s`` later."""
        with self._turn:
            start = max(self._free_at, time.monotonic())
            self._free_at = start + self.gap_s
        time.sleep(max(start - time.monotonic(), 0.0))

    def rest(self, seconds: float) -> None:
        """Give no turn for this long."""
        with self._turn:
            self._free_at = max(self._free_at, time.monotonic() + seconds)


class Web:
    """A visitor of web sites, which remembers their rules and when it last asked them."""

    def __init__(
        self,
        *,
        gap_s: float = 1.0,
        longest_wait_s: float = 30.0,
        ask: Callable[[str], Answer] = ask,
        hosts: Callable[[str], Sequence[str]] = hosts,
    ) -> None:
        self.longest_wait_s = longest_wait_s
        self._ask, self._hosts = ask, hosts
        self._visited: defaultdict[str, _Host] = defaultdict(partial(_Host, gap_s))
        self._visited["wikimedia"] = _Host(min(gap_s, WIKIMEDIA_GAP_S), WIKIMEDIA_AT_ONCE)
        self._rules: dict[str, Protego | LeftOutError] = {}

    def page(self, url: str) -> Page:
        """The text of the page of a ``website`` tag."""
        try:
            final, answer = self.read(url, TYPES)
        except LeftOutError as left:
            return Page(url, left.status, reason=left.reason)
        text = main_text(answer.content, url=final, content_type=answer.headers["content-type"])
        if reason := foreign(text):
            return Page(url, "fetch_error", reason=reason)
        return Page(url, "success", text) if text else Page(url, "empty", "")

    def read(self, url: str, types: Collection[str]) -> tuple[str, Answer]:
        """The answer of ``url``, one of these ``types``, and the address where its redirects end."""
        final, answer = self._follow(address(url), self._refuse_robots)
        kind = answer.headers.get("content-type", "")
        if kind.partition(";")[0].strip().lower() not in types:
            raise LeftOutError("fetch_error", "unsupported_content_type")
        return final, answer

    def _follow(self, url: str, check: Callable[[str], None]) -> tuple[str, Answer]:
        """The answer at the end of the redirects of ``url``, each address first given to ``check``."""
        for _ in range(MAX_REDIRECTS + 1):
            self._refuse_private(url)
            check(url)
            answer = self._politely(url)
            if not 300 <= answer.status < 400:  # noqa: PLR2004 (the redirects of HTTP)
                return url, _good(answer)
            url = _target(url, answer.headers.get("location", ""))
        raise LeftOutError("fetch_error", "redirect_limit")

    def _refuse_private(self, url: str) -> None:
        try:
            found = self._hosts(str(urlsplit(url).hostname))
        except (OSError, UnicodeError):
            raise LeftOutError("fetch_error", "dns_resolution_failed") from None
        if not all(ipaddress.ip_address(ip.partition("%")[0]).is_global for ip in found):
            raise LeftOutError("unsafe_url", "not a public address")

    def _refuse_robots(self, url: str) -> None:
        """Refuse what the ``robots.txt`` of ``url`` does, and take over its ``Crawl-delay``."""
        parts = urlsplit(url)
        origin, host = f"{parts.scheme}://{parts.netloc}", self._visited[_site(url)]
        with host.rules:
            if origin not in self._rules:
                self._rules[origin] = self._robots(f"{origin}/robots.txt")
            rules = self._rules[origin]
            if isinstance(rules, LeftOutError):
                raise LeftOutError(rules.status, rules.reason)
            host.gap_s = max(host.least_s, _delay(rules, url))
            if host.gap_s > self.longest_wait_s:
                raise LeftOutError("robots_disallowed", "crawl_delay_too_long")

    def _robots(self, url: str) -> "Protego | LeftOutError":
        """The rules at ``url``: those of an empty file when there is none."""
        from protego import Protego  # the `grow` extra

        try:
            _, answer = self._follow(url, lambda _: None)
        except LeftOutError as left:
            if left.reason in {f"http_{status}" for status in _NO_ROBOTS}:
                return Protego.parse("")
            return left if left.reason in LOST else LeftOutError(left.status, "robots_unavailable")
        return Protego.parse(answer.content[:MAX_ROBOTS_BYTES].decode("utf-8", "replace"))

    def _politely(self, url: str) -> Answer:
        """Ask ``url`` once its host is free, and again while it says to come back soon: each time later."""
        host = self._visited[_site(url)]
        with host.asking:
            answer = self._ask_in_turn(url, host)
            for longer in (1, 2, 4):
                wait = _wait(answer) * longer
                if not 0 < wait <= self.longest_wait_s:
                    break
                host.rest(wait)
                answer = self._ask_in_turn(url, host)
            return answer

    def _ask_in_turn(self, url: str, host: _Host) -> Answer:
        host.wait()
        try:
            return self._ask(url)
        except (OSError, HTTPException, ValueError) as error:
            raise LeftOutError("fetch_error", type(error).__name__) from error
        finally:
            if host.at_once == 1:
                host.rest(host.gap_s)  # after its answer, so that a slow host has a pause too


def _wait(answer: Answer) -> float:
    """The seconds after which a busy site wants to be asked again: 0 when it is not busy, or does not say."""
    wait = answer.headers.get("retry-after", "")
    return max(float(wait), 1.0) if answer.status in _BUSY and wait.isdecimal() else 0.0


def _good(answer: Answer) -> Answer:
    """``answer``, refused when it is an error, too large, or packed in a way that cannot be read."""
    if answer.status != HTTPStatus.OK:
        raise LeftOutError("fetch_error", f"http_{answer.status}")
    if len(answer.content) > MAX_BYTES:
        raise LeftOutError("fetch_error", "response_too_large")
    packed = answer.headers.get("content-encoding", "").lower().replace(" ", "").split(",")
    if not _UNREADABLE.isdisjoint(packed):
        raise LeftOutError("fetch_error", "unsupported_content_encoding")
    return answer


def _delay(rules: "Protego", url: str) -> float:
    """The seconds that a site wants between two requests, when its ``rules`` allow ``url``."""
    if not rules.can_fetch(url, AGENT):
        raise LeftOutError("robots_disallowed", "robots_disallowed")
    return rules.crawl_delay(AGENT) or 0.0
