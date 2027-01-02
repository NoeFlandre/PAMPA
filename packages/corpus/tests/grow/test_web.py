import gzip
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import override
from urllib.error import URLError

import pytest

from pampa_corpus.grow import web
from pampa_corpus.grow.web import Answer, Page, Web

HTML = {"content-type": "text/html; charset=utf-8"}
TEXT = "Un grand lac entouré de forêts, où vivent des castors et des loutres depuis longtemps."
PAGE = Answer(200, HTML, f"<html><body><article><p>{TEXT}</p></article></body></html>".encode())
MISSING = Answer(404, {})
FOR_SALE = PAGE.content.replace(b"Un grand lac", b"This domain is for sale")
WAIT = PAGE.content.replace(b"Un grand lac", b"Checking your browser")


def robots(text):
    return Answer(200, {"content-type": "text/plain"}, text.encode())


def moved(to):
    return Answer(302, {"location": to})


class Sites:
    """Sites that answer from a dictionary. Several answers of one address come one after the other."""

    def __init__(self, answers):
        self.answers = {url: list(a) if isinstance(a, list) else [a] for url, a in answers.items()}
        self.asked = []

    def __call__(self, url):
        self.asked.append(url)
        answers = self.answers.get(url, [MISSING])
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def waits(monkeypatch):
    """A clock that only waiting moves, and the waits."""
    now, waited = [100.0], []

    def sleep(seconds):
        waited.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(web.time, "sleep", sleep)
    monkeypatch.setattr(web.time, "monotonic", lambda: now[0])
    return waited


def visit(answers, *urls, **settings):
    """What a visitor finds at ``urls`` (default: https://a.org), and the sites it asked."""
    sites = Sites(answers)
    settings.setdefault("hosts", lambda _: ["93.184.216.34"])
    visitor = Web(ask=sites, **settings)
    return [visitor.page(url) for url in urls or ["https://a.org"]], sites.asked


def reason(answers, *urls, **settings):
    """The status and the reason of one page."""
    (page,), _ = visit(answers, *urls, **settings)
    assert page.text is None
    return page.text_status, page.reason


def test_the_text_of_a_page_is_read_after_the_rules_of_its_site(waits):
    pages, asked = visit({"https://a.org/": PAGE}, " a.org ")
    assert pages == [Page(" a.org ", "success", TEXT)]
    assert asked == ["https://a.org/robots.txt", "https://a.org/"]
    assert visit({"https://a.org/": Answer(200, HTML)})[0] == [Page("https://a.org", "empty", "")]


def test_a_page_that_robots_txt_refuses_is_never_asked(waits):
    rules = robots("User-agent: *\nDisallow: /private\nDisallow: /*?print")
    answers = {"https://a.org/robots.txt": rules, "https://a.org/": PAGE}
    urls = ["https://a.org/private/x", "https://a.org/b?print=1", "https://a.org"]
    pages, asked = visit(answers, *urls)
    assert [page.text_status for page in pages] == ["robots_disallowed", "robots_disallowed", "success"]
    assert asked == ["https://a.org/robots.txt", "https://a.org/"]  # the rules are read once


def test_rules_for_github_are_not_for_us(waits):
    rules = robots("User-agent: github\nDisallow: /")
    pages, _ = visit({"https://a.org/robots.txt": rules, "https://a.org/": PAGE}, "https://a.org")
    assert [page.text_status for page in pages] == ["success"]


def test_the_rules_for_this_visitor_come_before_those_for_all(waits):
    rules = robots(f"User-agent: *\nDisallow:\n\nUser-agent: {web.AGENT}\nDisallow: /")
    assert reason({"https://a.org/robots.txt": rules, "https://a.org/": PAGE})[0] == "robots_disallowed"


@pytest.mark.parametrize("answer", [Answer(500, {}), Answer(403, {}), TimeoutError()])
def test_a_site_whose_rules_cannot_be_read_is_left_out(waits, answer):
    answers = {"https://a.org/robots.txt": answer, "https://a.org/": PAGE}
    pages, asked = visit(answers, "https://a.org", "https://a.org/b")
    assert {(page.text_status, page.reason) for page in pages} == {("fetch_error", "robots_unavailable")}
    assert asked == ["https://a.org/robots.txt"]


@pytest.mark.parametrize(
    ("answers", "lost"),
    [
        ({"https://a.org/": MISSING}, True),
        ({"https://a.org/": Answer(410, {})}, True),
        ({"https://a.org/robots.txt": URLError("refused")}, True),  # no site at this address
        ({"https://a.org/": Answer(200, HTML, FOR_SALE)}, True),
        ({"https://a.org/": Answer(200, HTML, WAIT)}, False),
        ({"https://a.org/": Answer(403, {})}, False),
        ({"https://a.org/": TimeoutError()}, False),  # some sites keep a robot waiting
        ({"https://a.org/robots.txt": Answer(403, {})}, False),
        ({"https://a.org/robots.txt": robots("User-agent: *\nDisallow: /")}, False),
    ],
)
def test_a_page_is_lost_when_its_site_is_gone_and_not_when_it_refuses(waits, answers, lost):
    assert (reason(answers)[1] in web.LOST) is lost


def test_a_site_without_an_address_is_lost(waits):
    def none(_name):
        raise OSError

    assert reason({}, hosts=none)[1] in web.LOST


@pytest.mark.parametrize("status", [404, 410])
def test_a_site_without_rules_accepts_every_visitor(waits, status):
    answers = {"https://a.org/robots.txt": Answer(status, {}), "https://a.org/": PAGE}
    assert visit(answers)[0][0].text_status == "success"


def test_a_host_is_asked_slowly_and_as_slowly_as_it_wants(waits):
    visit({"https://a.org/": PAGE}, "https://a.org", "https://b.org", gap_s=2)
    assert waits == [0, 2, 0, 2]
    waits.clear()
    slow = robots("User-agent: *\nCrawl-delay: 9")
    visit({"https://a.org/robots.txt": slow, "https://a.org/": PAGE}, "https://a.org", "https://a.org")
    assert waits == [0, 1, 9]


def test_a_site_that_wants_a_long_delay_is_left_out(waits):
    slow = robots("User-agent: *\nCrawl-delay: 31")
    answers = {"https://a.org/robots.txt": slow, "https://a.org/": PAGE}
    assert reason(answers) == ("robots_disallowed", "crawl_delay_too_long")
    assert visit(answers, longest_wait_s=31)[0][0].text_status == "success"


@pytest.mark.parametrize("status", [429, 503])
def test_a_busy_site_is_asked_again_later_and_later(waits, status):
    busy = Answer(status, {"retry-after": "5"})
    pages, asked = visit({"https://a.org/": [busy, busy, PAGE]})
    assert pages[0].text_status == "success"
    assert waits == [0, 1, 5, 10]
    waits.clear()
    _, asked = visit({"https://a.org/": busy})
    assert waits == [0, 1, 5, 10, 20]
    assert asked.count("https://a.org/") == 4
    assert visit({"https://a.org/": busy}, longest_wait_s=10)[1].count("https://a.org/") == 3
    assert reason({"https://a.org/": busy}) == ("fetch_error", f"http_{status}")


@pytest.mark.parametrize("after", ["9" * 5000, "31", "Wed, 21 Oct 2026 07:28:00 GMT", ""])
def test_a_site_busy_for_long_is_not_asked_again(waits, after):
    _, asked = visit({"https://a.org/": Answer(429, {"retry-after": after})})
    assert asked.count("https://a.org/") == 1


def test_redirects_are_followed_with_the_rules_of_each_site(waits):
    answers = {
        "https://a.org/": moved("//b.org/x"),
        "https://b.org/x": moved("y#part"),
        "https://b.org/y": PAGE,
    }
    pages, asked = visit(answers)
    assert pages == [Page("https://a.org", "success", TEXT)]
    assert "https://b.org/robots.txt" in asked
    refused = {**answers, "https://b.org/robots.txt": robots("User-agent: *\nDisallow: /y")}
    assert reason(refused)[0] == "robots_disallowed"


def test_redirects_end(waits):
    chain = {f"https://a.org/{i}": moved(f"/{i + 1}") for i in range(9)}
    assert reason(chain, "https://a.org/0") == ("fetch_error", "redirect_limit")
    three = {**chain, "https://a.org/3": PAGE}
    assert visit(three, "https://a.org/0")[0][0].text_status == "success"


def test_a_redirect_with_letters_that_are_not_escaped_is_followed(waits):
    as_read = "/forêt".encode().decode("latin-1")  # how Python reads the bytes of a header
    pages, asked = visit({"https://a.org/": moved(as_read), "https://a.org/for%C3%AAt": PAGE})
    assert asked[-1] == "https://a.org/for%C3%AAt"
    assert pages[0].text == TEXT
    assert visit({"https://a.org/": moved("/forêt"), "https://a.org/for%C3%AAt": PAGE})[0] == pages


def test_a_redirect_to_no_address_is_invalid(waits):
    assert reason({"https://a.org/": moved("http://[")}) == ("invalid_url", "not an address")


@pytest.mark.parametrize("private", ["10.0.0.1", "127.0.0.1", "169.254.169.254", "::1", "fe80::1%eth0"])
def test_an_address_inside_a_network_is_never_asked(waits, private):
    inside = lambda name: ["93.184.216.34", private] if name == "in.org" else ["93.184.216.34"]  # noqa: E731
    pages, asked = visit(
        {"https://a.org/": moved("https://in.org/")}, "https://in.org", "https://a.org", hosts=inside
    )
    assert [page.text_status for page in pages] == ["unsafe_url", "unsafe_url"]
    assert not [url for url in asked if "in.org" in url]


def test_a_host_that_does_not_exist_is_an_error(waits):
    def unknown(_name):
        raise OSError

    assert reason({}, hosts=unknown) == ("fetch_error", "dns_resolution_failed")


@pytest.mark.parametrize(
    "url",
    ["", "ftp://a.org", "mailto://x", "https://me:secret@a.org", "https://a.org:0", "http://[::1", "a.org:x"],
)
def test_what_is_not_the_address_of_a_page_is_invalid(waits, url):
    assert reason({}, url)[0] == "invalid_url"


def test_an_address_is_written_as_the_web_wants():
    assert web.address("//a.org/forêt a#top") == "https://a.org/for%C3%AAt%20a"
    assert web.address("http://forêt.fr/") == "http://xn--fort-ipa.fr/"


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (Answer(500, HTML), "http_500"),
        (Answer(200, {"content-type": "application/pdf"}), "unsupported_content_type"),
        (Answer(200, {}), "unsupported_content_type"),
        (Answer(200, HTML, b"x" * 11), "response_too_large"),
        (ConnectionResetError(), "ConnectionResetError"),
    ],
)
def test_a_page_that_cannot_be_read_says_why(waits, monkeypatch, answer, why):
    monkeypatch.setattr(web, "MAX_BYTES", 10)
    assert reason({"https://a.org/": answer}) == ("fetch_error", why)


@pytest.mark.parametrize("encoding", ["br", "zstd", "gzip, BR"])
def test_a_page_packed_in_a_way_we_cannot_read_is_not_empty(waits, encoding):
    packed = Answer(200, {**HTML, "content-encoding": encoding}, b"\x8b\x02")
    assert reason({"https://a.org/": packed}) == ("fetch_error", "unsupported_content_encoding")
    answers = {"https://a.org/robots.txt": packed, "https://a.org/": PAGE}
    assert reason(answers) == ("fetch_error", "robots_unavailable")


def test_all_of_wikimedia_is_asked_as_one_site(waits):
    articles = ["https://ca.wikipedia.org/wiki/A", "https://fr.wikivoyage.org/wiki/A"]
    pages, _ = visit(dict.fromkeys(articles, PAGE), *articles)
    assert [page.text_status for page in pages] == ["success", "success"]
    assert waits == pytest.approx([0, 0.3, 0.3, 0.3])
    waits.clear()
    visit(dict.fromkeys(articles, PAGE), *articles, gap_s=0)
    assert waits == [0, 0, 0, 0]


def test_wikimedia_answers_a_few_requests_at_a_time():
    together = threading.Barrier(web.WIKIMEDIA_AT_ONCE)

    def ask(url):
        if url.endswith("robots.txt"):
            return MISSING
        together.wait(timeout=5)
        return PAGE

    visitor = Web(gap_s=0, ask=ask, hosts=lambda _: ["93.184.216.34"])
    urls = [f"https://fr.wikipedia.org/wiki/{name}" for name in range(web.WIKIMEDIA_AT_ONCE)]
    with ThreadPoolExecutor(len(urls)) as pool:
        assert [page.text_status for page in pool.map(visitor.page, urls)] == ["success"] * len(urls)


# --- one request, to a real server on this computer


PACKED = gzip.compress(b"y" * 100)
CONTENT = {"/packed": PACKED, "/packed-part": PACKED, "/packed-gone": PACKED[:-9]}
STATUS = {"/moved": 302, "/gone": 410, "/gone-cut": 410, "/packed-part": 206, "/packed-gone": 410}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/slow":
            time.sleep(0.5)
        self.send_response(STATUS.get(self.path, 200))
        self.send_header("Location", "/elsewhere")
        self.send_header("X-Agent", self.headers["User-Agent"])
        if self.path in CONTENT:
            self.send_header("Content-Encoding", self.headers["Accept-Encoding"])
        if self.path.endswith("cut"):
            self.send_header("Content-Length", "101")
        self.end_headers()
        self.wfile.write(CONTENT.get(self.path, b"x" * 100))

    @override
    def log_message(self, format, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.delenv(name, raising=False)
    with HTTPServer(("127.0.0.1", 0), _Handler) as serving:
        threading.Thread(target=serving.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{serving.server_port}"
        serving.shutdown()


@pytest.mark.parametrize(("path", "status"), [("/", 200), ("/moved", 302), ("/gone", 410)])
def test_one_request_gives_the_answer_as_it_is(server, path, status):
    answer = web.ask(server + path)
    assert (answer.status, answer.content) == (status, b"x" * 100)
    assert answer.headers["x-agent"] == "PAMPA/1.0 (https://github.com/NoeFlandre/PAMPA)"


def test_a_large_file_is_read_bit_by_bit(server):
    with web.stream(server + "/page") as file:
        assert file.read(3) == web.ask(server + "/page").content[:3]
        assert file.headers["X-Agent"] == web.USER_AGENT
    with pytest.raises(ConnectionError, match="http_410"), web.stream(server + "/gone"):
        pass


def test_a_page_that_arrives_cut_is_an_error(server, monkeypatch):
    with pytest.raises(IncompleteRead) as cut:
        web.ask(f"{server}/cut")
    assert (cut.value.partial, cut.value.expected) == (b"x" * 100, 1)
    assert web.ask(f"{server}/gone-cut").status == 410
    monkeypatch.setattr(web, "MAX_BYTES", 99)
    assert len(web.ask(f"{server}/cut").content) == 100
    monkeypatch.setattr(web, "MAX_BYTES", 100)
    with pytest.raises(IncompleteRead):
        web.ask(f"{server}/cut")


def test_a_site_that_says_nothing_for_long_is_an_error(server, monkeypatch):
    monkeypatch.setattr(web, "TIMEOUT_S", 0.05)
    with pytest.raises(TimeoutError):
        web.ask(f"{server}/slow")


def test_only_a_whole_page_is_unpacked(server, monkeypatch):
    assert web.ask(f"{server}/packed").content == b"y" * 100
    assert web.ask(f"{server}/packed-part").content == PACKED  # the part of a file that was asked for
    assert web.ask(f"{server}/packed-gone").status == 410
    monkeypatch.setattr(web, "MAX_BYTES", 50)
    assert len(web.ask(f"{server}/packed").content) == 51


def test_one_request_stops_after_the_largest_page_and_the_longest_time(server, monkeypatch):
    monkeypatch.setattr(web, "_CHUNK", 10)
    monkeypatch.setattr(web, "MAX_BYTES", 25)
    assert len(web.ask(server).content) == 30
    monkeypatch.setattr(web, "MAX_BYTES", 30)
    assert len(web.ask(server).content) == 40  # one more part shows that the page is too large
    monkeypatch.setattr(web, "DEADLINE_S", -1.0)
    with pytest.raises(TimeoutError):
        web.ask(server)


def test_the_addresses_of_a_host_are_those_of_the_system():
    assert "127.0.0.1" in web.hosts("127.0.0.1")
