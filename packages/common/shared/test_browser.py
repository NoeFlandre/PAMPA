"""A robot visitor: a real browser that uses the whole page, on a computer and on a phone.

Shared by both explorer Spaces (each links it into its tests/). The page is served as on the Space, on the
small data of ``conftest.everywhere``. The map's libraries are the real ones, and its basemap is an empty
stand-in. Any error in the browser fails the visit.

It needs Chromium: ``uv run playwright install chromium``, or ``CHROMIUM=/path/to/chromium``.
"""

import functools
import os
import re
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from playwright.sync_api import Browser, Locator, Page, Request, Route, expect, sync_playwright
from serving import served

PARIS = (48.85, 2.35)
BASEMAP = {"version": 8, "sources": {}, "layers": [{"id": "sea", "type": "background"}]}
SCREENS: dict[str, dict[str, Any]] = {
    "computer": {"viewport": {"width": 1280, "height": 900}},
    "phone": {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True},
}
# Keeps the page's map in reach of the test, as ``window.theMap``.
KEEP_THE_MAP = """
let library;
Object.defineProperty(window, "maplibregl", {
  get: () => library,
  set: (value) => {
    library = Object.create(value, { Map: { value: class extends value.Map {
      constructor(options) { super(options); window.theMap = this; }
    } } });
  },
});
"""
# The buttons of the map that something else covers, or that stick out of the screen.
OUT_OF_REACH = """() => [...document.querySelectorAll("#gx-world button")].filter((button) => {
  if (!button.checkVisibility()) return false;
  const { x, y, width, height } = button.getBoundingClientRect();
  return !button.contains(document.elementFromPoint(x + width / 2, y + height / 2));
}).map((button) => button.textContent || button.title)"""


@functools.cache
def library(url: str) -> tuple[str, bytes]:
    """A library of the page, from its real address: its content type and content, downloaded once."""
    with urllib.request.urlopen(url, timeout=60) as answer:  # noqa: S310  an address of the page's own
        return answer.headers["content-type"], answer.read()


def outside(route: Route) -> None:
    """Answer a request that leaves the machine."""
    url = route.request.url
    if url.startswith("https://unpkg.com/"):
        kind, body = library(url)
        route.fulfill(content_type=kind, body=body, headers={"access-control-allow-origin": "*"})
    elif "basemaps.cartocdn.com" in url:
        route.fulfill(json=BASEMAP, headers={"access-control-allow-origin": "*"})
    else:
        route.fulfill(body="")  # fonts


@dataclass
class Visitor:
    """A visitor on the page, and what went wrong in their browser."""

    page: Page
    errors: list[str] = field(default_factory=list)
    maps: list[Request] = field(default_factory=list)  # the downloads of the map's cells

    def __post_init__(self) -> None:
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.on("request", lambda r: self.maps.append(r) if "/cells?" in r.url else None)

    @property
    def panel(self) -> Locator:
        return self.page.locator("#gx-panel")

    @property
    def legend(self) -> Locator:
        return self.page.locator(".gx-legend")

    @property
    def alike(self) -> Locator:
        return self.page.get_by_role("button", name="Places like this")

    def press(self, locator: Locator) -> None:
        """A click, or a tap on a phone."""
        if self.page.evaluate("navigator.maxTouchPoints > 0"):
            locator.tap()
        else:
            locator.click()

    def press_on(self, place: tuple[float, float], seconds: float = 0) -> None:
        """Click the map at ``place``, once it has stopped moving. ``seconds`` holds the button down."""
        self.still()
        world = self.page.locator(".gx-map")
        world.scroll_into_view_if_needed()
        box = world.bounding_box()
        assert box
        at = self.page.evaluate("([lat, lon]) => theMap.project([lon, lat])", list(place))
        x, y = box["x"] + at["x"], box["y"] + at["y"]
        if self.page.evaluate("navigator.maxTouchPoints > 0") and not seconds:
            self.page.touchscreen.tap(x, y)
        else:
            self.page.mouse.click(x, y, delay=1_000 * seconds)

    def still(self) -> None:
        """Wait for the end of the map's flight."""
        self.page.wait_for_function("!theMap.isMoving() && theMap.loaded()")

    def look_at(self, place: tuple[float, float], zoom: float) -> None:
        """Move the map to ``place``."""
        self.page.evaluate(
            "([lat, lon, zoom]) => theMap.jumpTo({ center: [lon, lat], zoom })", [*place, zoom]
        )

    def search(self, words: str, box: int = 0) -> None:
        """Type ``words`` in the search box, or in the comparison box (1), and press Enter."""
        text = self.page.locator("#gx-search").locator("textarea, input").nth(box)
        text.fill(words)
        text.press("Enter")

    def choose_detail(self, option: int) -> None:
        """Pick an option of the Detail menu."""
        self.press(self.page.get_by_label("Detail").first)
        self.press(self.page.get_by_role("option").nth(option))


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(
            executable_path=os.environ.get("CHROMIUM"),
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],  # WebGL with no graphics card
        )
        yield chromium
        chromium.close()


@pytest.fixture(params=SCREENS)
def visitor(everywhere, browser: Browser, request, monkeypatch) -> Iterator[Visitor]:
    """A visitor who has just opened the page, on each kind of screen."""
    with served(everywhere, monkeypatch) as url, browser.new_context(**SCREENS[request.param]) as context:
        context.add_init_script(KEEP_THE_MAP)
        context.route(re.compile(r"^https://"), outside)
        visitor = Visitor(context.new_page())
        visitor.page.goto(url)
        expect(visitor.legend).to_contain_text("fewer", timeout=60_000)
        yield visitor
        assert visitor.errors == []


def test_every_button_of_the_map_is_in_reach_and_nothing_is_wider_than_the_screen(visitor):
    for layer in visitor.page.locator(".gx-layers button").all():
        visitor.press(layer)
        expect(layer).to_have_class(re.compile("on"))
    visitor.press_on(PARIS)
    expect(visitor.alike).to_be_visible()
    visitor.search("a park")
    # Without this wait both searches may compare, and the answer of the later one hides the tap's.
    expect(visitor.panel).to_contain_text("“a park”")
    visitor.search("a mine", box=1)
    expect(visitor.legend).to_contain_text("second query")
    visitor.press_on(PARIS)
    expect(visitor.alike).to_be_visible()
    assert visitor.page.evaluate(OUT_OF_REACH) == []
    width, screen = visitor.page.evaluate("[document.documentElement.scrollWidth, innerWidth]")
    assert width <= screen
    world = visitor.page.locator(".gx-map").bounding_box()
    assert world
    assert world["width"] > min(500, 0.75 * screen)


def test_a_click_shows_the_place_then_the_places_like_it(visitor):
    visitor.press_on(PARIS)
    expect(visitor.panel).to_contain_text("in this cell")
    visitor.press(visitor.alike)
    expect(visitor.panel).to_contain_text("that read alike")
    expect(visitor.legend).to_contain_text("places alike")


def test_a_slow_press_opens_the_place_too(visitor):
    """A slow device makes any press slow: the click must count however long it takes."""
    visitor.press_on(PARIS, seconds=0.6)
    expect(visitor.panel).to_contain_text("in this cell")


def test_a_search_shows_its_matches_even_from_far_away(visitor):
    visitor.look_at((-80, -150), 6)
    visitor.search("a park")
    expect(visitor.panel).to_contain_text("“a park”")
    expect(visitor.legend).to_contain_text("search matches")
    visitor.still()
    south = visitor.page.evaluate("theMap.getBounds().getSouth()")
    north = visitor.page.evaluate("theMap.getBounds().getNorth()")
    assert north > -40  # it left the South Pole
    assert south < north


def test_the_pictures_of_a_search_come_when_they_are_on_the_screen(visitor):
    visitor.search("a park")
    expect(visitor.panel).to_contain_text("“a park”")
    for picture in visitor.panel.locator("img").all():
        picture.scroll_into_view_if_needed()
        expect(picture).to_have_js_property("complete", True)
        assert picture.evaluate("(image) => image.naturalWidth") > 0


def test_a_comparison_stays_when_the_map_zooms_and_its_places_can_be_read(visitor):
    visitor.search("a park")
    expect(visitor.panel).to_contain_text("“a park”")
    visitor.search("a mine", box=1)
    expect(visitor.panel).to_contain_text("matched either")
    expect(visitor.legend).to_contain_text("second query")
    visitor.look_at(PARIS, 5)
    visitor.press_on(PARIS)
    expect(visitor.panel).to_contain_text("in this cell")


def test_the_filters_the_examples_the_surprise_and_clear_answer(visitor):
    page = visitor.page
    visitor.press(page.locator("#gx-sources label").first)
    visitor.press_on(PARIS)
    expect(visitor.panel).to_contain_text("in this cell")
    visitor.press(page.locator(".gx-chip").first)
    expect(visitor.panel).to_contain_text("closest")
    visitor.press(page.locator("#gx-clear"))
    expect(visitor.panel).to_contain_text("Click a cell")
    expect(page.locator("#gx-search").locator("textarea, input").first).to_have_value("")
    visitor.press(page.locator("#gx-surprise"))
    expect(visitor.panel).to_contain_text("in this cell")
    visitor.press(page.locator("#gx-about button").first)
    expect(page.locator("#gx-about")).to_contain_text("Cite")


def test_a_new_cell_size_drops_the_cell_of_the_old_size(visitor):
    visitor.press_on(PARIS)
    expect(visitor.panel).to_contain_text("in this cell")
    visitor.choose_detail(3)
    expect(visitor.panel).to_contain_text("Click a cell")
    visitor.look_at(PARIS, 5)
    visitor.press_on(PARIS)
    expect(visitor.panel).to_contain_text("in this cell")


def test_the_cells_are_downloaded_once_for_each_size(visitor):
    assert len(visitor.maps) == 1
    visitor.look_at(PARIS, 8)
    expect(visitor.page.locator("#gx-world")).to_be_visible()
    visitor.page.wait_for_timeout(1000)
    assert [re.findall(r"resolution=(\d)", r.url) for r in visitor.maps] == [["2"], ["6"]]
    visitor.press_on(PARIS)
    expect(visitor.panel).to_contain_text("in this cell")
    visitor.search("a park")
    expect(visitor.panel).to_contain_text("“a park”")
    visitor.look_at((28, 10), 1.4)
    visitor.page.wait_for_timeout(1000)
    assert len(visitor.maps) == 2
