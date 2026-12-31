"""The daily visit of the live pages (``tools/visitors/live.py``), on made-up pages.

Shared by both explorer Spaces (each links it into its tests/). Its visit of an explorer is in
``test_browser.py``.
"""

import json
from pathlib import Path

import live
import pytest
from playwright.sync_api import sync_playwright
from visitor import chromium

WEBSITE = """<h1>PAMPA</h1><a href="map.svg"><img class="logo" src="map.svg"></a>
<input type="checkbox" id="f-tool"><label for="f-tool">Tools</label>
<ul class="tl"><li class="data">Corpus</li><li class="tool">Explorer</li></ul>
<style>#f-tool:checked ~ .tl .data { display: none }</style>"""
PICTURE = '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"/>'
SITE = live.Live("Website", "https://site.test/", live.website)


@pytest.fixture
def website():
    """A visit of a website with this page and this picture."""

    def visit(html: str = WEBSITE, picture: str = PICTURE, status: int = 200) -> str | None:
        with sync_playwright() as playwright, chromium(playwright) as browser:
            page = browser.new_page()
            page.route(
                "**/*", lambda route: route.fulfill(body=html, status=status, content_type="text/html")
            )
            page.route("**/map.svg", lambda route: route.fulfill(body=picture, content_type="image/svg+xml"))
            return live.failure(page, SITE)

    return visit


def test_a_website_that_works(website):
    assert website() is None


@pytest.mark.parametrize(
    ("broken", "step"),
    [
        ({"status": 503}, "Open the page"),
        ({"html": "Sleeping"}, "Read the title"),
        ({"picture": "gone"}, "Load every picture"),
        ({"html": WEBSITE.replace(".data {", ".none {")}, "Filter the timeline"),
        ({"html": WEBSITE.replace('<a href="map.svg">', "<a>")}, "Click the map"),
    ],
)
def test_a_broken_website_names_the_step(website, monkeypatch, broken, step):
    monkeypatch.setattr(live, "PATIENCE", 1)
    found = website(**broken)
    assert found.startswith(step)
    assert "Aria snapshot" not in found  # the text of the whole page


def spoken(*places: str) -> dict:
    """What a tool answers with these results."""
    return {"content": [{"type": "text", "text": json.dumps({"results": places})}]}


TOOLS = {"tools": [{"name": "Explorer_search"}, {"name": "Explorer_around"}]}
WORKS = {"tools/list": TOOLS, "Explorer_search": spoken("a park"), "Explorer_around": spoken("Paris")}


@pytest.fixture
def assistant():
    """A visit of the tools of an explorer that gives these answers."""

    def visit(**answers: dict) -> str | None:
        def fulfill(route) -> None:
            if route.request.method == "GET":
                return route.fulfill(body="Gradio MCP Server", content_type="text/html")
            asked = route.request.post_data_json
            result = (WORKS | answers)[asked["params"].get("name", asked["method"])]
            body = (
                f"event: message\r\ndata: {json.dumps({'jsonrpc': '2.0', 'id': 1, 'result': result})}\r\n\r\n"
            )
            return route.fulfill(body=body, content_type="text/event-stream")

        with sync_playwright() as playwright, chromium(playwright) as browser:
            page = browser.new_page()
            page.route("**/*", fulfill)
            return live.failure(page, live.Live("Tools", "https://site.test/mcp/", live.tools))

    return visit


def test_tools_that_work(assistant):
    assert assistant() is None


@pytest.mark.parametrize(
    ("broken", "step", "why"),
    [
        ({"tools/list": {"tools": TOOLS["tools"][:1]}}, "List the tools", "Explorer_search"),
        ({"Explorer_search": spoken()}, "Search for “a park”", "nothing"),
        ({"Explorer_around": spoken() | {"isError": True}}, "Look around Paris", "isError"),
    ],
)
def test_broken_tools_name_the_step(assistant, broken, step, why):
    found = assistant(**broken)
    assert found.startswith(step)
    assert why in found


class Pages:
    """Live pages that fail as many times as told, with no browser and no wait."""

    def __init__(self, monkeypatch, **failures: int) -> None:
        self.failures = failures
        self.visits: list[str] = []
        self.waits: list[float] = []
        monkeypatch.setattr(
            live, "PAGES", [live.Live(name, "https://a.test/", live.website) for name in failures]
        )
        monkeypatch.setattr(live, "visit", self.visit)
        monkeypatch.setattr(live.time, "sleep", self.waits.append)

    def visit(self, page: live.Live) -> str | None:
        self.visits.append(page.name)
        self.failures[page.name] -= 1
        return "Click the map\n\n@someone ```" if self.failures[page.name] >= 0 else None


def test_only_the_page_that_fails_is_tried_again_and_a_recovery_is_no_failure(monkeypatch, tmp_path: Path):
    pages = Pages(monkeypatch, corpus=0, photos=1)
    live.main([str(tmp_path)])
    assert pages.visits == ["corpus", "photos", "photos"]
    assert pages.waits == [live.WAITS[0]]
    assert {file.name: file.read_text() for file in tmp_path.iterdir()} == {"corpus.md": "", "photos.md": ""}


def test_a_page_that_never_works_gets_a_report(monkeypatch, tmp_path: Path):
    pages = Pages(monkeypatch, corpus=0, photos=99)
    live.main([str(tmp_path)])
    assert pages.visits == ["corpus"] + ["photos"] * (len(live.WAITS) + 1)
    assert pages.waits == list(live.WAITS)
    assert (tmp_path / "corpus.md").read_text() == ""
    report = (tmp_path / "photos.md").read_text()
    assert "https://a.test/" in report
    assert (
        report.count("```") == 2
    )  # what the page says stays inside the code block, where it notifies nobody
    assert report.index("```") < report.index("@someone") < report.rindex("```")
