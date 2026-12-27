"""The website (docs/index.html) can be used by everyone: see ``accessible.py``. ``make website`` runs it."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from accessible import problems, stops
from playwright.sync_api import Page, expect, sync_playwright
from visitor import SCREENS, chromium

WEBSITE = Path(__file__).parents[4] / "docs/index.html"


@pytest.fixture(params=SCREENS)
def page(request) -> Iterator[Page]:
    """The website, just opened, on each kind of screen."""
    with sync_playwright() as playwright, chromium(playwright) as browser:
        page = browser.new_page(**SCREENS[request.param])
        page.goto(WEBSITE.as_uri())
        yield page


def test_the_website_has_no_barrier(page):
    assert problems(page) == []


def test_the_keyboard_filters_the_timeline_and_is_seen_everywhere(page):
    reached = stops(page)
    assert {"Data", "Tools"} <= {name for name, _ in reached}
    assert [name for name, seen in reached if not seen] == []
    page.get_by_role("checkbox", name="Tools").press("Space")
    expect(page.locator(".tl .tool").first).to_be_visible()
    expect(page.locator(".tl .data").first).to_be_hidden()
