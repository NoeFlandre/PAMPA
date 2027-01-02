import gzip
import io
import json
import threading
from contextlib import contextmanager
from http.client import BadStatusLine
from types import SimpleNamespace

import pytest

from pampa_corpus.grow import archive
from pampa_corpus.grow import crawls as index
from pampa_corpus.grow.archive import CommonCrawl, Copy
from pampa_corpus.grow.crawls import Files, key
from pampa_corpus.grow.web import Answer

TEXT = "Un grand lac entouré de forêts, où vivent des castors et des loutres depuis longtemps."
SALE = "This domain is for sale. Contact the owner of the domain to know its price and its history."
NEW, OLD = "CC-MAIN-2023-50", "CC-MAIN-2021-31"


@pytest.mark.parametrize(
    ("url", "name"),
    [
        ("https://www.lac.fr", "fr,lac)/"),
        ("http://WWW2.Lac.fr:80/Plan//Accès/", "fr,lac)/plan/acc%c3%a8s"),
        ("https://lac.fr:8443/a%20b?z=1&A=2&a=10", "fr,lac:8443)/a%20b?a=10&a=2&z=1"),
        ("https://lac.fr./?c1=1&c=2", "fr,lac)/?c=2&c1=1"),
        ("https://lac.fr/?c1=0&c=x=1", "fr,lac)/?c=x=1&c1=0"),
    ],
)
def test_an_address_has_the_name_that_the_index_gives_it(url, name):
    assert key(url) == name


def record(text, content_type="Content-Type: text/html; charset=utf-8"):
    """A copy of a page as the archive holds it."""
    page = f"<html><body><article><p>{text}</p></article></body></html>".encode()
    return gzip.compress(b"WARC/1.0\r\n\r\nHTTP/1.1 200 OK\r\n" + content_type.encode() + b"\r\n\r\n" + page)


class Archive:
    """An archive in memory. ``add`` puts copies in a crawl, in blocks of ``per_block`` lines."""

    def __init__(self, tmp_path, monkeypatch):
        self.files, self.asked, self.whole, self.folder, self.busy = {}, [], [], tmp_path, 0
        self.crawls = {}
        self.at_once = threading.Lock()
        monkeypatch.setattr(index, "CRAWLS", {NEW: f"sha of {NEW}", OLD: f"sha of {OLD}"})
        monkeypatch.setattr(index.pinned, "fetch", self._clusters)
        self.waits, self.others, self.paces, self.cuts = [], [], [], []
        monkeypatch.setattr(index.retry, "Pacer", self._pacer)
        monkeypatch.setattr(index.retry.time, "sleep", self.waits.append)

    def _pacer(self, per_second):
        assert per_second == 1
        return SimpleNamespace(wait=lambda: self.paces.append(len(self.asked)))

    def _clusters(self, url, sha256, folder):
        assert sha256 == f"sha of {folder.name}"
        assert url == f"{index.HOST}/cc-index/collections/{folder.name}/indexes/cluster.idx"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "cluster.idx"
        path.write_text(self.crawls[folder.name], encoding="utf-8")
        return path

    def add(self, crawl, *copies, per_block=2):
        """``copies`` are the name, the time, the text and what the index says otherwise."""
        lines = []
        for number, (name, captured, text, about) in enumerate(copies):
            file = f"crawl-data/{crawl}/{number}.warc.gz"
            data = text if isinstance(text, bytes) else record(text)
            self.files[file] = b"before" + data + b"after"
            where = {"filename": file, "offset": "6", "length": str(len(data))}
            said = {"status": "200", "mime-detected": "text/html", **where, **about}
            told = json.dumps({key: value for key, value in said.items() if value is not None})
            lines.append(f"{name} {captured} {told}")
        lines.sort()
        blocks, clusters = b"", ""
        for start in range(0, len(lines), per_block):
            block = gzip.compress("\n".join(lines[start : start + per_block]).encode())
            first = " ".join(lines[start].split(" ")[:2])
            clusters += f"{first}\tcdx-00000.gz\t{len(blocks)}\t{len(block)}\t{start}\n"
            blocks += block
        self.crawls[crawl] = clusters
        self.files[f"cc-index/collections/{crawl}/indexes/cdx-00000.gz"] = blocks

    def ask(self, url, headers):
        assert self.at_once.acquire(blocking=False), "two requests at once"
        try:
            path = url.removeprefix(f"{index.HOST}/")
            self.asked.append(path)
            if self.busy:
                self.busy -= 1
                return Answer(403, {})
            first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            return Answer(206, {}, self.files[path][first : last + 1])
        finally:
            self.at_once.release()

    @contextmanager
    def stream(self, url):
        path = url.removeprefix(f"{index.HOST}/")
        self.asked.append(path)
        self.whole.append(path)
        if self.busy:
            self.busy -= 1
            raise ConnectionError(f"{url}: http_403")
        cut = self.cuts.pop() if self.cuts else None
        yield io.BytesIO(self.files[path][:cut])

    def page(self, *urls):
        reader = CommonCrawl(self.folder, urls, Files(ask=self.ask, stream=self.stream))
        return [reader.page(url) for url in urls]

    def forget(self):
        """Remove the answers of the indexes that were kept."""
        for kept in self.folder.rglob("*.parquet"):
            kept.unlink()


@pytest.fixture
def crawls(tmp_path, monkeypatch):
    made = Archive(tmp_path, monkeypatch)
    others = [(f"fr,{letter})/", "20230101000000", "Autre", {}) for letter in "abyz"]
    made.add(NEW, *others)
    made.add(OLD, *others)
    made.others = others
    return made


def test_the_newest_copy_with_a_text_is_read(crawls):
    crawls.add(OLD, *crawls.others, ("fr,lac)/", "20210101000000", "Plus ancien que l'autre.", {}))
    crawls.add(
        NEW,
        *crawls.others,
        ("fr,lac)/", "20231201000000", "Une page plus ancienne du même mois que l'autre page.", {}),
        ("fr,lac)/", "20231204000000", TEXT, {}),
        ("fr,lac)/", "20231205000000", "Refusée", {"status": "403"}),
        ("fr,lac)/", "20231206000000", "Image", {"mime-detected": "image/png"}),
        ("fr,lac)/plan", "20231207000000", "Une autre page", {}),
    )
    assert crawls.page("https://www.lac.fr") == [
        Copy("https://www.lac.fr", "success", TEXT, None, "20231204000000", NEW)
    ]
    assert not any("crawl-data" in path and OLD in path for path in crawls.asked)


def test_an_older_crawl_is_read_when_the_newer_has_no_copy_or_not_the_owner_s(crawls):
    crawls.add(OLD, *crawls.others, ("fr,lac)/", "20210101000000", TEXT, {}))
    assert crawls.page("lac.fr")[0][1:] == ("success", TEXT, None, "20210101000000", OLD)
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", SALE, {}))
    crawls.forget()
    assert crawls.page("lac.fr")[0].crawl == OLD


@pytest.mark.parametrize(
    ("text", "status", "reason"), [(SALE, "fetch_error", "squatted"), ("", "empty", None)]
)
def test_a_page_whose_copies_say_nothing_has_no_text(crawls, text, status, reason):
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", text, {}))
    assert crawls.page("lac.fr") == [Copy("lac.fr", status, None, reason)]


def test_a_page_without_a_copy_says_so(crawls):
    # Before the first line, between two blocks and after the last line.
    urls = ["https://lac.aaa", "https://lac.fr", "https://lac.zz"]
    assert crawls.page(*urls) == [Copy(url, "fetch_error", None, "no_copy") for url in urls]


@pytest.mark.parametrize("per_block", [1, 2, 3, 10])
def test_the_copies_of_a_page_can_be_in_several_blocks(crawls, per_block):
    copies = [("fr,lac)/", f"2023120{day}000000", SALE if day != 1 else TEXT, {}) for day in (1, 2)]
    crawls.add(NEW, *crawls.others, *copies, per_block=per_block)
    found = crawls.page("lac.fr")[0]
    # With one line in a block, the block before and the two copies are the three that are read.
    assert (found.text, found.captured) == (TEXT, "20231201000000")


def test_only_the_two_newest_copies_of_a_crawl_are_read(crawls):
    copies = [("fr,lac)/", f"2023120{day}000000", SALE if day != 1 else TEXT, {}) for day in (1, 2, 3)]
    crawls.add(NEW, *crawls.others, *copies)
    assert crawls.page("lac.fr")[0].reason == "squatted"


def test_a_block_is_read_once_for_the_pages_it_holds(crawls):
    crawls.page("https://lac.fr", "https://lac.fr/plan")
    assert len(crawls.asked) == len(index.CRAWLS)


def test_a_second_run_looks_up_only_the_new_addresses(crawls):
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", TEXT, {}))
    first = crawls.page("https://lac.fr", "https://lac.zz")
    del crawls.asked[:]
    assert crawls.page("https://lac.fr", "https://lac.zz") == first
    assert [path for path in crawls.asked if "cc-index" in path] == []
    assert crawls.page("https://lac.fr", "https://lac.aaa")[0] == first[0]
    assert len([path for path in crawls.asked if "cc-index" in path]) == len(index.CRAWLS)


@pytest.mark.parametrize("chunk", [7, 1 << 20])
def test_a_file_with_many_wanted_blocks_is_read_whole_once(crawls, monkeypatch, chunk):
    monkeypatch.setattr(index, "WHOLE_FROM", 2)
    monkeypatch.setattr(index, "_CHUNK", chunk)
    names = "bcdefghijklmnopqrstuvwx"
    crawls.add(NEW, *((f"fr,{name})/", "20231204000000", f"{TEXT} {name}", {}) for name in names))
    found = crawls.page("https://c.fr", "https://m.fr", "https://w.fr", "https://lac.fr")
    assert [copy.text for copy in found] == [f"{TEXT} c", f"{TEXT} m", f"{TEXT} w", None]
    assert crawls.whole == [f"cc-index/collections/{NEW}/indexes/cdx-00000.gz"]
    assert len(crawls.asked) == 1 + 1 + 3  # that file, the one block of the older crawl, and the copies


def test_a_whole_file_that_is_refused_or_arrives_cut_is_read_again(crawls, monkeypatch):
    monkeypatch.setattr(index, "WHOLE_FROM", 1)
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", TEXT, {}))
    crawls.busy, crawls.cuts = 1, [30]
    assert crawls.page("https://lac.fr")[0].text == TEXT
    assert crawls.waits == [5, 10]
    assert len(crawls.whole) == 4
    crawls.forget()
    crawls.cuts = [30] * 10
    with pytest.raises(ConnectionError, match=r"^a file of the archive arrived cut$"):
        crawls.page("https://lac.fr")


def test_a_busy_archive_is_asked_again_later_and_later(crawls):
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", TEXT, {}))
    crawls.busy = 2
    assert crawls.page("lac.fr")[0].text == TEXT
    assert crawls.waits == [5, 10]
    assert crawls.paces == list(range(len(crawls.asked)))  # a second passes before each request
    crawls.forget()
    crawls.busy = 100
    with pytest.raises(ConnectionError, match="http_403"):
        crawls.page("lac.fr")
    assert sum(crawls.waits[2:]) == 5 + 10 + 20 + 40 + 80 + 160 + 300 * 3


def test_the_encoding_that_the_site_gave_is_used(crawls):
    latin = record("x", "content-type: text/html; charset=windows-1251\r\nServer: x")
    page = "<html><body><article><p>Большое озеро и лес вокруг него.</p></article></body></html>"
    head = gzip.decompress(latin).rpartition(b"\r\n\r\n")[0]
    data = gzip.compress(head + b"\r\n\r\n" + page.encode("cp1251"))
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", data, {}))
    assert crawls.page("lac.fr")[0].text == "Большое озеро и лес вокруг него."
    crawls.forget()
    bare = record(TEXT, "Server: x")
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", bare, {}))
    assert crawls.page("lac.fr")[0].text == TEXT


def test_the_reader_of_a_page_is_told_its_address_and_its_type(crawls, monkeypatch):
    asked = []
    monkeypatch.setattr(archive, "main_text", lambda page, **told: asked.append((page, told)) or TEXT)
    page = b"<p>Un lac.</p>\r\n\r\n<p>Un bois.</p>\r\n\r\n"
    for head in (b"Server: x\r\nContent-TYPE:  text/html; about=a:b ", b"Server: x"):
        data = gzip.compress(b"WARC/1.0\r\n\r\nHTTP/1.1 200 OK\r\n" + head + b"\r\n\r\n" + page)
        crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", data, {}))
        crawls.page("lac.fr")
        crawls.forget()
    assert asked == [
        (page, {"url": "lac.fr", "content_type": "text/html; about=a:b"}),
        (page, {"url": "lac.fr", "content_type": ""}),
    ]


@pytest.mark.parametrize(("kind", "status"), [("text/html", "success"), ("image/png", "fetch_error")])
def test_an_old_crawl_gives_only_the_type_that_the_site_said(crawls, kind, status):
    about = {"mime-detected": None, "mime": kind}
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", TEXT, about))
    assert crawls.page("lac.fr")[0].text_status == status


def test_a_copy_without_a_type_is_not_a_page(crawls):
    crawls.add(NEW, *crawls.others, ("fr,lac)/", "20231204000000", TEXT, {"mime-detected": None}))
    assert crawls.page("lac.fr")[0].reason == "no_copy"


def test_at_most_three_blocks_are_read_for_one_address(crawls, steps):
    copies = [("fr,lac)/", f"2023120{day}000000", TEXT, {}) for day in range(1, 7)]
    crawls.add(NEW, *crawls.others, *copies, per_block=1)
    crawls.page("lac.fr")
    assert len([path for path in crawls.asked if NEW in path and "cc-index" in path]) == 3
    assert steps() == {f"files of the index of {crawl} read: started, 1 to do" for crawl in (NEW, OLD)}


def test_an_answer_that_is_not_http_is_asked_again(crawls):
    answers = [BadStatusLine("x"), Answer(206, {}, gzip.compress(b"Un lac."))]

    def ask(_url, _headers):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert Files(ask=ask).read(index.Block("a.gz", 0, 9)) == b"Un lac."
    assert crawls.waits == [5]
