"""Open every link of the pages a reader of PAMPA meets (``pampa_common.pages``), and name the broken ones.

A link to a file of one of our repositories is looked up in the list of its files. Any other link is opened.
It is broken when the site says the page is gone or asks to sign in, when its name no longer exists, and when
it still gives an error after seven minutes of retries. Some sites refuse robots, and some cannot be reached
from the machine of the check: their links are listed as not checked, and do not make it fail. The part of a
link after ``#`` is not checked.

The report is Markdown, for the summary of the Readers workflow. Usage, which exits 1 on a broken link:
``python -m pampa_common.links ROOT``, where ``ROOT`` is the PAMPA repository.
"""

import errno
import html
import re
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.client import HTTPException
from itertools import chain
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen

from pampa_common import pages, retry
from pampa_common.pages import Page, Source

_CODE = re.compile(
    r"^ *```.*?^ *```|`[^`\n]+`", re.MULTILINE | re.DOTALL
)  # a fenced block, or code in a line
_LINK = re.compile(
    r"""\]\(\s*<?(?P<markdown>(?:[^()\s<>]|\([^()\s]*\))+)  # [text](address "title"); it may hold (brackets)
    |\b(?:href|src)=["'](?P<html>[^"']+)
    |^\[[^\]]+\]:\s*(?P<reference>\S+)                       # [name]: address
    |(?P<bare>https?://[^\s<>"'`)\]}]+)""",
    re.MULTILINE | re.VERBOSE,
)

# What is said of a site to which no connection opens. Some sites drop those of a part of GitHub's machines.
_UNREACHED = "no connection"
_NO_ROUTE = {errno.ENETUNREACH, errno.EHOSTUNREACH}
# What says nothing about the page: no connection, or what a site answers to a robot it does not want.
_UNCHECKED: set[int | str] = {HTTPStatus.FORBIDDEN, HTTPStatus.TOO_MANY_REQUESTS, _UNREACHED}
_PER_SECOND = 1 / 3  # to one site: the Hub allows 100 pages in 5 minutes without an account
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; link-check/1.0)", "Accept": "text/html,*/*"}


def links(page: Page) -> list[str]:
    """The web addresses that ``page`` links to, in order, without repeats or the part after ``#``."""
    whole = [
        urldefrag(urljoin(page.url, link)).url for link in _written(page.text) if not link.startswith("#")
    ]
    return list(dict.fromkeys(link for link in whole if link.startswith("http")))


def _written(text: str) -> list[str]:
    """The links of ``text`` as they are written, code left out."""
    found = _LINK.finditer(_CODE.sub("", text))
    return [html.unescape(match[match.lastgroup or 0]).rstrip(".,:;*") for match in found]


def fetch(url: str) -> int:
    """The HTTP status of ``url`` once redirects are followed; an answer worth a retry is raised."""
    request = Request(quote(url, safe="%/:=&?~#+!$,;'@()*[]"), headers=_HEADERS)  # noqa: S310 (http only: `links`)
    try:
        with urlopen(request, timeout=30) as answer:  # noqa: S310
            return int(answer.status)
    except HTTPError as error:
        error.close()
        if retry.transient(error):
            raise
        return error.code


def opened(url: str, get: Callable[[str], int] = fetch) -> int | str:
    """What ``url`` answers in the end: an HTTP status, or why there is no answer."""
    try:
        return retry.retry(lambda: get(url), attempts=5, first_s=30)  # waits 30, 60, 120 and 240 s
    except (OSError, HTTPException, ValueError) as error:  # the last: an address that is not one
        return _UNREACHED if _unreached(error) else retry.status(error) or str(error)


def _unreached(error: Exception) -> bool:
    """Whether no connection to the site opened, which says nothing about the page.

    A machine without IPv6 names the last address it tried, and so says that the network is unreachable.
    """
    reason = error.reason if isinstance(error, URLError) else None
    return isinstance(reason, TimeoutError) or (isinstance(reason, OSError) and reason.errno in _NO_ROUTE)


def answers(found: Iterable[str], sources: list[Source], get: Callable[[str], int]) -> dict[str, int | str]:
    """What each of the links ``found`` answers, read side by side but slowly from any one site."""
    waiting = list(found)
    pacers = {urlsplit(url).netloc: retry.Pacer(_PER_SECOND) for url in waiting}

    def paced(url: str) -> int:
        pacers[urlsplit(url).netloc].wait()
        return get(url)

    with ThreadPoolExecutor(max_workers=32) as pool:
        return dict(zip(waiting, pool.map(lambda url: _answer(url, sources, paced), waiting), strict=True))


def _answer(url: str, sources: list[Source], get: Callable[[str], int]) -> int | str:
    """What ``url`` answers: from the list of files of the source it belongs to, else from its site."""
    for source in sources:
        held = source.holds(url)
        if held is not None:
            return HTTPStatus.OK if held else "no such file"
    return opened(url, get)


def _linked(read: Iterable[Page]) -> dict[str, list[str]]:
    """Each link of the pages ``read``, with the addresses of the pages that hold it."""
    found: dict[str, list[str]] = {}
    for page in read:
        for link in links(page):
            found.setdefault(link, []).append(page.url)
    return found


def check(sources: list[Source], get: Callable[[str], int] = fetch) -> tuple[list[str], list[str], int]:
    """The broken links and those not checked, as lines of the report, and how many links there are."""
    found = _linked(chain.from_iterable(source.pages for source in sources))
    broken: list[str] = []
    refused: list[str] = []
    for link, state in sorted(answers(found, sources, get).items()):
        if state != HTTPStatus.OK:
            lines = refused if state in _UNCHECKED else broken
            lines.append(f"- {link} ({state}), on {', '.join(found[link])}")
    return broken, refused, len(found)


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.links ROOT``."""
    broken, refused, total = check(pages.sources(Path(argv[0])))
    report = [f"## Links: {len(broken)} broken of {total}", "", *broken]
    if refused:
        report += [
            "",
            f"Not checked, because the site refuses robots or cannot be reached: {len(refused)}",
            "",
            *refused,
        ]
    print("\n".join(report))  # noqa: T201
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
