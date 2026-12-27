"""A robot visitor: a real browser that uses the whole page, on a computer and on a phone.

Shared by both explorer Spaces (each links it into its tests/). The page is served as on the Space, on the
small data of ``conftest.everywhere``. The map's libraries are the real ones, and its basemap is an empty
stand-in. Any error in the browser fails the visit.

It needs Chromium: ``uv run playwright install chromium``, or ``CHROMIUM=/path/to/chromium``.
"""

import functools
import re
import urllib.request
from collections.abc import Iterator

import live
import pytest
from accessible import problems, stops
from playwright.sync_api import Browser, Route, expect, sync_playwright
from serving import served
from visitor import KEEP_THE_MAP, SCREENS, Visitor, chromium

PARIS = (48.85, 2.35)
BASEMAP = {"version": 8, "sources": {}, "layers": [{"id": "sea", "type": "background"}]}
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


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright, chromium(playwright) as chrome:
        yield chrome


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
        expect(layer).to_have_attribute("aria-pressed", "true")
        expect(visitor.page.locator(".gx-layers [aria-pressed=true]")).to_have_count(1)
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


def test_a_card_opens_a_report_on_hugging_face_in_a_new_tab(visitor):
    visitor.press_on(PARIS)
    link = visitor.panel.locator(".gx-report").first
    with visitor.page.expect_popup() as opened:
        visitor.press(link)
    expect(opened.value).to_have_url(
        re.compile(r"^https://huggingface\.co/datasets/.+/discussions/new\?title=")
    )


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


def test_no_step_of_a_visit_has_a_barrier(visitor):
    assert problems(visitor.page) == []
    visitor.press_on(PARIS)
    expect(visitor.panel).to_contain_text("in this cell")
    assert problems(visitor.page) == []
    visitor.press(visitor.alike)
    expect(visitor.panel).to_contain_text("that read alike")
    assert problems(visitor.page) == []
    visitor.search("a park")
    expect(visitor.panel).to_contain_text("“a park”")
    assert problems(visitor.page) == []
    visitor.search("a mine", box=1)
    expect(visitor.panel).to_contain_text("matched either")
    visitor.press(visitor.page.locator("#gx-about button").first)
    expect(visitor.page.locator("#gx-about pre")).to_be_visible()
    assert problems(visitor.page) == []


def test_the_keyboard_reaches_every_control_and_is_seen_there(visitor):
    reached = stops(visitor.page)
    names = [name for name, _ in reached]
    assert len(names) == len(set(names))  # no two controls have the same name
    for control in ("Describe a landscape", "Compare with", "Detail", "World map", "Zoom in", "Density"):
        assert any(name.startswith(control) for name in names), control
    assert [name for name, seen in reached if not seen] == []


def test_the_keyboard_opens_the_place_nearest_to_the_middle_of_the_map(visitor):
    world = visitor.page.locator(".gx-map canvas")
    said = visitor.page.locator("#gx-world").get_by_role("status")
    visitor.look_at((-60, -150), 3)
    visitor.still()
    world.press("Enter")
    expect(said).to_contain_text("No place near the middle of the map")
    visitor.look_at((PARIS[0] + 1.5, PARIS[1]), 3)  # beside the cell, not on it
    visitor.still()
    world.press("Enter")
    expect(visitor.panel).to_contain_text("in this cell")
    expect(said).to_contain_text("in this cell")


# How much lighter the example text of the search box is than the box, as WCAG measures it. axe-core skips it.
CONTRAST = """() => {
  const box = document.querySelector("#gx-search textarea");
  const colours = [getComputedStyle(box, "::placeholder").color, getComputedStyle(box).backgroundColor];
  const light = colours.map((colour) => {
    const [r, g, b] = colour.match(/\\d+/g).map((value) => value / 255)
      .map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05;
  });
  return light[0] / light[1];
}"""


def test_the_example_text_of_the_search_box_can_be_read(visitor):
    assert visitor.page.evaluate(CONTRAST) >= 4.5


def test_a_comparison_has_the_same_two_colours_on_the_map_and_in_the_panel(visitor):
    visitor.search("a park")
    expect(visitor.panel).to_contain_text("“a park”")
    visitor.search("a mine", box=1)
    expect(visitor.legend).to_contain_text("second query")
    swatches = visitor.page.locator(".gx-legend .gx-round")
    for swatch, name, colour in (
        (swatches.first, ".gx-first", "rgb(156, 207, 106)"),
        (
            swatches.last,
            ".gx-second",
            "rgb(199, 125, 255)",
        ),  # not gold: colour-blind people see it as the green
    ):
        expect(swatch).to_have_css("background-color", colour)
        expect(visitor.panel.locator(name)).to_have_css("color", colour)


def test_what_a_search_finds_is_said(visitor):
    said = visitor.page.locator("#gx-world").get_by_role("status")
    visitor.search("a park")
    expect(said).to_contain_text("“a park”. ")
    expect(said).to_contain_text("best first")
    visitor.press(visitor.page.locator("#gx-clear"))
    expect(said).to_contain_text("Click a cell")


def test_the_daily_visit_works_on_the_explorer(visitor):
    page = live.Live("Explorer", visitor.page.url, live.explorer)
    assert live.failure(visitor.page, page) is None


def test_the_daily_visit_names_the_step_that_fails(visitor, monkeypatch):
    # Only the wait for the answer that never comes is short: every other step can be slow on a busy machine.
    monkeypatch.setattr(live, "ANSWER", 1)
    monkeypatch.setattr(live, "CLICKS", 1)
    page = live.Live("Explorer", visitor.page.url, live.explorer)
    visitor.page.route("**/queue/join*", lambda route: route.abort())
    found = live.failure(visitor.page, page)
    assert found
    assert found.startswith("Click the map")
    assert "in this cell" in found
    visitor.errors.clear()  # those of the answer that never comes
