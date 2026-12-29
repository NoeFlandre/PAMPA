import errno
import io
import socket
from email.message import Message
from http.client import BadStatusLine
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from pampa_common import links as module
from pampa_common import retry
from pampa_common.links import answers, check, fetch, links, main, opened
from pampa_common.pages import Page, Source

CARD = "https://huggingface.co/datasets/me/data"
README = f"{CARD}/blob/main/README.md"


@pytest.fixture(autouse=True)
def waits(monkeypatch) -> list[float]:
    """The waits between retries, noted and not slept."""
    noted: list[float] = []
    monkeypatch.setattr(retry, "time", SimpleNamespace(sleep=noted.append))
    monkeypatch.setattr(module, "_PER_SECOND", 1e6)
    return noted


def failed(code: int) -> HTTPError:
    error = HTTPError("https://a.org", code, "no", Message(), io.BytesIO())
    error.close()  # as `fetch` leaves it
    return error


def test_links_reads_every_way_to_write_a_link() -> None:
    text = """
[![badge](https://a.org/badge.svg)](https://a.org/ci?a=1&amp;b=2) and [a title](https://a.org/titled "Title").
[brackets](https://a.org/Foo_(bar)), <https://a.org/angle>, bare https://a.org/bare. **https://a.org/bold**
<a href="https://a.org/html"><img src='assets/map.png'></a>
[named]: https://a.org/named
url={https://a.org/bibtex}} [this folder](.)
"""
    assert links(Page(README, text)) == [
        "https://a.org/badge.svg",
        "https://a.org/ci?a=1&b=2",
        "https://a.org/titled",
        "https://a.org/Foo_(bar)",
        "https://a.org/angle",
        "https://a.org/bare",
        "https://a.org/bold",
        "https://a.org/html",
        f"{CARD}/blob/main/assets/map.png",
        "https://a.org/named",
        "https://a.org/bibtex",
        README,
    ]


def test_links_resolves_relative_links_and_drops_repeats_sections_and_mail() -> None:
    text = "[a](texts/README.md#top) [b](texts/README.md) [c](#top) [d](mailto:me@a.org) [e](../v1.0/a.md)"
    assert links(Page(README, text)) == [f"{CARD}/blob/main/texts/README.md", f"{CARD}/blob/v1.0/a.md"]


def test_links_leaves_code_out() -> None:
    text = "`https://a.org/<sha>`\n```bash\ncurl https://a.org/code\n```\nhttps://a.org/kept\n"
    assert links(Page(README, text)) == ["https://a.org/kept"]


def test_fetch_gives_the_status_and_asks_with_a_quoted_address(monkeypatch) -> None:
    asked = []

    def urlopen(request, timeout):
        asked.append((request.full_url, request.get_header("User-agent"), timeout))
        answer = io.BytesIO()
        answer.status = 200  # ty: ignore[missing-attribute]
        return answer

    monkeypatch.setattr(module, "urlopen", urlopen)
    assert fetch("https://a.org/é%20(b)?c=d") == 200
    assert asked == [("https://a.org/%C3%A9%20(b)?c=d", "Mozilla/5.0 (compatible; link-check/1.0)", 30)]


def test_fetch_returns_a_final_answer_and_raises_one_worth_a_retry(monkeypatch) -> None:
    def answering(code: int) -> None:
        def urlopen(*_, **__):
            raise failed(code)

        monkeypatch.setattr(module, "urlopen", urlopen)

    answering(404)
    assert fetch("https://a.org") == 404
    answering(503)
    with pytest.raises(HTTPError):
        fetch("https://a.org")


def test_opened_waits_out_a_failure_that_ends(waits: list[float]) -> None:
    replies = iter([failed(503), URLError("reset"), 200])

    def get(url: str) -> int:
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert opened("https://a.org", get) == 200
    assert waits == [30, 60]


def test_opened_says_why_there_is_no_answer(waits: list[float]) -> None:
    def down(url: str) -> int:
        raise failed(502)

    def unknown(url: str) -> int:
        raise URLError("unknown host")

    assert opened("https://a.org", down) == 502
    assert waits == [30, 60, 120, 240]
    assert opened("https://a.org", unknown) == "<urlopen error unknown host>"


@pytest.mark.parametrize(
    ("reason", "said"),
    [
        (TimeoutError("timed out"), "no connection"),
        (OSError(errno.ENETUNREACH, "Network is unreachable"), "no connection"),
        (OSError(errno.EHOSTUNREACH, "No route to host"), "no connection"),
        (OSError(errno.ECONNREFUSED, "refused"), f"<urlopen error [Errno {errno.ECONNREFUSED}] refused>"),
        (
            socket.gaierror(socket.EAI_NONAME, "unknown"),
            f"<urlopen error [Errno {socket.EAI_NONAME}] unknown>",
        ),
    ],
)
def test_opened_tells_a_site_that_cannot_be_reached_from_one_that_is_gone(
    waits: list[float], reason: OSError, said: str
) -> None:
    def closed(url: str) -> int:
        raise URLError(reason)

    assert opened("https://a.org", closed) == said
    assert waits == [30, 60, 120, 240]


def test_check_does_not_call_broken_a_link_to_a_site_that_cannot_be_reached() -> None:
    def closed(url: str) -> int:
        raise URLError(TimeoutError("timed out"))

    page = Page(README, "https://a.org/far")
    lines = [f"- https://a.org/far (no connection), on {README}"]
    assert check([Source(CARD, frozenset(), (page,))], closed) == ([], lines, 1)


def test_opened_reports_an_answer_or_an_address_that_makes_no_sense(waits: list[float]) -> None:
    def garbled(url: str) -> int:
        raise BadStatusLine("x")

    def invalid(url: str) -> int:
        raise ValueError("bad address")

    assert opened("https://a.org", garbled) == "x"
    assert opened("https://a.org", invalid) == "bad address"
    assert waits == []


def test_answers_keeps_each_address_with_its_answer_and_paces_each_site(monkeypatch) -> None:
    paced = []

    class Pacer:
        def __init__(self, per_second: float) -> None:
            self.per_second = per_second

        def wait(self) -> None:
            paced.append(self)

    monkeypatch.setattr(module.retry, "Pacer", Pacer)
    codes = {"https://a.org/1": 200, "https://a.org/2": 404, "https://b.org/1": 403}
    assert answers(codes, [], codes.__getitem__) == codes
    assert len(paced) == 3
    assert len(set(paced)) == 2
    assert {pacer.per_second for pacer in paced} == {1e6}


def test_check_sorts_broken_links_from_those_a_site_refuses_to_robots() -> None:
    codes = {
        "https://a.org/ok": 200,
        "https://a.org/gone": 404,
        "https://a.org/no": 403,
        "https://a.org/in": 401,
    }
    asked = []

    def get(url: str) -> int:
        asked.append(url)
        return codes[url]

    card = Page(
        README, "[a](data/a.parquet) [b](gone.md) https://a.org/ok https://a.org/gone https://a.org/no"
    )
    folder = Page(f"{CARD}/blob/main/texts/README.md", "https://a.org/gone https://a.org/in")
    source = Source(CARD, frozenset({"README.md", "data/a.parquet"}), (card, folder))
    broken, refused, total = check([source], get)
    assert broken == [
        f"- https://a.org/gone (404), on {README}, {folder.url}",
        f"- https://a.org/in (401), on {folder.url}",
        f"- {CARD}/blob/main/gone.md (no such file), on {README}",
    ]
    assert refused == [f"- https://a.org/no (403), on {README}"]
    assert total == 6
    assert sorted(asked) == sorted(codes)


def test_main_fails_on_a_broken_link_only(monkeypatch, capsys) -> None:
    monkeypatch.setattr(module.pages, "sources", lambda root: [str(root)])
    monkeypatch.setattr(module, "check", lambda sources: ([f"- gone from {sources[0]}"], ["- refused"], 7))
    assert main(["here"]) == 1
    assert capsys.readouterr().out == (
        "## Links: 1 broken of 7\n\n- gone from here\n\n"
        "Not checked, because the site refuses robots or cannot be reached: 1\n\n- refused\n"
    )
    monkeypatch.setattr(module, "check", lambda sources: ([], [], len(sources)))
    assert main(["here"]) == 0
    assert capsys.readouterr().out == "## Links: 0 broken of 1\n\n"


def test_links_does_not_join_the_words_around_code_and_drops_the_last_mark_only() -> None:
    assert links(Page(README, "https://a.org/X`code` and https://a.org/fooX.")) == [
        "https://a.org/X",
        "https://a.org/fooX",
    ]
