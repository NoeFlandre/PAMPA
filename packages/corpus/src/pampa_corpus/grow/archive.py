"""Read copies of lost web pages in Common Crawl, a public archive of the web.

Each crawl has an index of its copies, sorted by address, and cut into compressed blocks. ``cluster.idx`` says
which address starts each block. So a lookup reads one block, usually, and a copy is one more small read.

One request at a time, ``PER_SECOND``. Common Crawl refuses a faster reader for a while, with a 403.

The crawls below hold 84% of the copies that 13 crawls of 2017 to 2026 have for a sample of 400 lost pages.
"""

import gzip
import json
import re
import threading
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache
from http import HTTPStatus
from itertools import islice
from mmap import ACCESS_READ, mmap
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote, unquote_to_bytes, urlsplit

from pampa_common import pinned, retry

from pampa_corpus.grow import web
from pampa_corpus.grow.foreign import foreign
from pampa_corpus.grow.page import main_text

HOST = "https://data.commoncrawl.org"
# The newest first: its copy is the closest to the place of today. Each with the checksum of its cluster.idx.
CRAWLS = {
    "CC-MAIN-2023-50": "5920b6c08c9e1f30a36a26b54c6ce9e2f22e83fa658b33865a7e0117b74b8d57",
    "CC-MAIN-2021-31": "b23d03bd9f9fa7ab38b9b8760ff5675cbee97f99eacba4fa58bc04b5b5864222",
    "CC-MAIN-2019-35": "2db94c5b09ff4459d7919d8c18c2639f5b5bce931c2766ac5a0a585538218a8b",
    "CC-MAIN-2018-34": "d702fcc12f98b9ba3f1ab7a70afc65a1630707beb363285db9a980d3fbc3b9d2",
    "CC-MAIN-2017-34": "4a461ba874b8959ef44e82690be0831d741ba915cc0464236a9c951cf9ee7501",
}
PER_SECOND = 1.0
_ATTEMPTS, _FIRST_WAIT_S = 10, 5.0  # half an hour in all, when it refuses
_BLOCKS = 3  # the most read for one address: a home page can have many copies
_KEPT_BLOCKS = 64  # addresses are read in order, so the next ones are often in the same block
_TIME = 14  # characters
_USUAL_PORTS = (None, 80, 443)
_AS_THEY_ARE = "!\"$&'()*+,-./:;<=>?@[\\]^_`{|}~"


class Copy(NamedTuple):
    """What the archive gave for one address: the text of a copy, or why there is none."""

    url: str
    text_status: str  # success, empty or fetch_error
    text: str | None = None
    reason: str | None = None
    captured: str | None = None  # when, as 20231204153000
    crawl: str | None = None


class _Block(NamedTuple):
    """Where a block of an index is."""

    file: str
    start: int
    length: int


def _same(part: str) -> str:
    """``part`` of an address, written the one way that the index writes it."""
    return quote(unquote_to_bytes(part), safe=_AS_THEY_ARE).lower()


def key(url: str) -> str:
    """The name of ``url`` in an index: ``fr,lac)/plan?a=1`` for ``https://www.lac.fr/Plan/?a=1``."""
    parts = urlsplit(url)
    host = re.sub(r"^www\d*\.", "", (parts.hostname or "").rstrip("."))
    port = "" if parts.port in _USUAL_PORTS else f":{parts.port}"
    path = re.sub("/+", "/", _same(parts.path)).rstrip("/") or "/"
    query = "&".join(sorted(_same(parts.query).split("&"), key=lambda pair: pair.partition("=")[::2]))
    return f"{','.join(reversed(host.split('.')))}{port}){path}{query and f'?{query}'}"


def _blocks(clusters: mmap, wanted: bytes) -> Iterator[_Block]:
    """The blocks that can hold the lines that start with ``wanted``."""

    def line_at(position: int) -> bytes:
        end = clusters.find(b"\n", position)
        return clusters[clusters.rfind(b"\n", 0, position) + 1 : end if end >= 0 else None]

    position = bisect_left(range(len(clusters)), wanted, key=line_at)
    line = line_at(max(position - 1, 0))  # the lines may start inside the block before
    while True:
        _, file, start, length, *_ = line.decode().split("\t")
        yield _Block(file, int(start), int(length))
        line = line_at(position) if position < len(clusters) else b""
        position += len(line) + 1
        if not line.startswith(wanted):
            return


def _is_page(copy: Mapping[str, str]) -> bool:
    return copy.get("status") == "200" and "html" in copy.get("mime-detected", copy.get("mime", ""))


def _content(record: bytes) -> tuple[bytes, str]:
    """The page in a record of the archive (WARC), and the ``Content-Type`` that its site gave."""
    _, answer, content = gzip.decompress(record).split(b"\r\n\r\n", 2)
    for line in answer.decode("latin-1").splitlines():
        name, _, value = line.partition(":")
        if name.lower() == "content-type":
            return content, value.strip()
    return content, ""


class CommonCrawl:
    """A reader of ``CRAWLS``, which keeps their lists of blocks (750 MB) in ``folder``."""

    def __init__(
        self, folder: Path, *, ask: Callable[[str, Mapping[str, str]], web.Answer] = web.ask
    ) -> None:
        self._ask, self._lock, self._pacer = ask, threading.Lock(), retry.Pacer(PER_SECOND)
        self._clusters = {crawl: self._cluster(crawl, sha256, folder) for crawl, sha256 in CRAWLS.items()}
        self._lines = lru_cache(_KEPT_BLOCKS)(self._read_lines)

    @staticmethod
    def _cluster(crawl: str, sha256: str, folder: Path) -> mmap:
        url = f"{HOST}/cc-index/collections/{crawl}/indexes/cluster.idx"
        with pinned.fetch(url, sha256, folder / crawl).open("rb") as file:
            return mmap(file.fileno(), 0, access=ACCESS_READ)

    def page(self, url: str) -> Copy:
        """The text of the newest copy of ``url`` that has one and is still the page of its owner."""
        try:
            wanted = f"{key(web.address(url))} ".encode()
        except web.LeftOutError as left:
            return Copy(url, "fetch_error", reason=left.reason)
        found = Copy(url, "fetch_error", reason="no_copy")
        with self._lock:
            for found in self._copies(url, wanted):
                if found.text:
                    break
        return found

    def _copies(self, url: str, wanted: bytes) -> Iterator[Copy]:
        """The copies of ``url``, the newest first, each read when it is asked for."""
        for crawl in CRAWLS:
            for captured, about in self._listed(crawl, wanted):
                text = self._text(url, about)
                if reason := foreign(text):
                    yield Copy(url, "fetch_error", reason=reason)
                else:
                    yield Copy(url, "success", text, None, captured, crawl) if text else Copy(url, "empty")

    def _listed(self, crawl: str, wanted: bytes) -> list[tuple[str, dict[str, str]]]:
        """What the index of ``crawl`` says of the copies of a page, the newest first, with their time."""
        # A line is the time and then what is told, so the text order is that of the times.
        lines = sorted(self._lines_of(crawl, wanted), reverse=True)
        told = [(line[:_TIME], json.loads(line[_TIME:])) for line in lines]
        return [copy for copy in told if _is_page(copy[1])]

    def _lines_of(self, crawl: str, wanted: bytes) -> Iterator[str]:
        """The lines of the index of ``crawl`` that start with ``wanted``, without it."""
        for block in islice(_blocks(self._clusters[crawl], wanted), _BLOCKS):
            for line in self._lines(crawl, block):
                if line.startswith(wanted):
                    yield line.removeprefix(wanted).decode()

    def _read_lines(self, crawl: str, block: _Block) -> list[bytes]:
        where = f"cc-index/collections/{crawl}/indexes/{block.file}"
        return gzip.decompress(self._read(where, block.start, block.length)).splitlines()

    def _text(self, url: str, copy: Mapping[str, str]) -> str:
        content, kind = _content(self._read(copy["filename"], int(copy["offset"]), int(copy["length"])))
        return main_text(content, url=url, content_type=kind)

    def _read(self, path: str, start: int, length: int) -> bytes:
        """A part of a file of the archive. It is asked again, later and later, while it says to slow down."""

        def ask() -> bytes:
            self._pacer.wait()
            answer = self._ask(f"{HOST}/{path}", {"Range": f"bytes={start}-{start + length - 1}"})
            if answer.status != HTTPStatus.PARTIAL_CONTENT:  # it slows a reader down with a 403 too
                raise ConnectionError(f"{path}: http_{answer.status}")
            return answer.content

        return retry.retry(ask, attempts=_ATTEMPTS, first_s=_FIRST_WAIT_S)
