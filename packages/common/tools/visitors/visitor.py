"""A visitor on an explorer's page, in a real browser: what they press, type and see.

Both the tests' robot visitor (``shared/test_browser.py``) and the daily visit of the live pages (``live.py``)
are one.
"""

import os
from dataclasses import dataclass, field
from typing import Any

from playwright.sync_api import Browser, Locator, Page, Playwright, Request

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


def chromium(playwright: Playwright) -> Browser:
    """Playwright's Chromium, or the one at ``CHROMIUM``."""
    return playwright.chromium.launch(
        executable_path=os.environ.get("CHROMIUM"),
        args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],  # WebGL with no graphics card
    )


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
        """The reading panel beside the map."""
        return self.page.locator("#gx-panel")

    @property
    def legend(self) -> Locator:
        """The legend of the map, which appears with its cells."""
        return self.page.locator(".gx-legend")

    @property
    def alike(self) -> Locator:
        """The button that searches from the selected place."""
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
        """Wait for the map (Gradio loads it again when its server fails), then for the end of its flight."""
        self.page.wait_for_function("window.theMap && !theMap.isMoving() && theMap.loaded()")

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
