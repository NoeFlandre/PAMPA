"""Read the copies of lost web pages in Common Crawl (``grow.crawls``).

Each copy is one small read of a file of the archive. The newest that has a text is taken, unless the site has
a new owner.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

from pampa_corpus.grow import web
from pampa_corpus.grow.crawls import Files, key, listed
from pampa_corpus.grow.foreign import foreign
from pampa_corpus.grow.page import main_text


class Copy(NamedTuple):
    """What the archive gave for one address: the text of a copy, or why there is none."""

    url: str
    text_status: str  # success, empty or fetch_error
    text: str | None = None
    reason: str | None = None
    captured: str | None = None  # when, as 20231204153000
    crawl: str | None = None


def _content(record: bytes) -> tuple[bytes, str]:
    """The page in a record of the archive (WARC), and the ``Content-Type`` that its site gave."""
    _, answer, content = record.split(b"\r\n\r\n", 2)
    for line in answer.decode("latin-1").splitlines():
        name, _, value = line.partition(":")
        if name.lower() == "content-type":
            return content, value.strip()
    return content, ""


class CommonCrawl:
    """The copies of ``urls``. What the indexes say is kept in ``folder``, with 750 MB of lists of blocks."""

    def __init__(self, folder: Path, urls: Iterable[str], files: Files | None = None) -> None:
        self._files = files or Files()
        self._listed = listed({key(web.address(url)) for url in urls}, folder, self._files)

    def page(self, url: str) -> Copy:
        """The text of the newest copy of ``url`` that has one and is still the page of its owner."""
        found = Copy(url, "fetch_error", reason="no_copy")
        for found in self._copies(url):
            if found.text:
                break
        return found

    def _copies(self, url: str) -> Iterator[Copy]:
        """The copies of ``url``, the newest first, each read when it is asked for."""
        for captured, block, crawl in self._listed[key(web.address(url))]:
            content, kind = _content(self._files.read(block))
            text = main_text(content, url=url, content_type=kind)
            if reason := foreign(text):
                yield Copy(url, "fetch_error", reason=reason)
            else:
                yield Copy(url, "success", text, None, captured, crawl) if text else Copy(url, "empty")
