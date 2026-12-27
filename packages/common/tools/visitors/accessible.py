"""What keeps some people from using a page: a check by axe-core, the standard one, and one of the keyboard.

axe-core reads the page as a screen reader does and compares the colours of the texts. It cannot tell whether
the keyboard's place on the page can be seen, so ``stops`` looks at that.
"""

import base64
import functools
import hashlib
import urllib.request

from playwright.sync_api import Page

AXE = "https://unpkg.com/axe-core@4.14.1/axe.min.js"
AXE_HASH = "sha384-xt1SFg49QaDwsyt0Xfs2XAyBtYPClXl3X2q5OOLeGAUmq9jZTYIMdztpF99WdhiH"
# Gradio writes its own footer, which an app cannot change.
RUN = """() => axe.run({ exclude: ['[aria-label="Gradio footer navigation"]'] }).then(({ violations }) =>
  violations.flatMap(({ id, help, nodes }) => nodes.map(({ target }) => `${id}: ${help} (${target})`)))"""
# Gradio fades what waits for an answer, and the answer fades in: its texts are pale for half a second.
STILL = """() => !document.querySelector(".pending") &&
  !document.getAnimations().some((change) => change instanceof CSSTransition)"""
# The element that has the keyboard, and whether a line around it, or around its label, says so. Nothing at
# the end of the page, or when the keyboard is back on an element it has already been on.
STOP = """() => {
  const stop = document.activeElement;
  if (stop === document.body || stops.has(stop)) return null;
  if (stop.closest('[aria-label="Gradio footer navigation"]')) return null;
  stops.add(stop);
  const seen = [stop, ...(stop.labels ?? [])].some((element) => {
    const { outlineStyle, outlineWidth } = getComputedStyle(element);
    const line = outlineStyle !== "none" && parseFloat(outlineWidth) >= 2;
    return line && element.checkVisibility({ opacityProperty: true });
  });
  const name = stop.getAttribute("aria-label") || stop.labels?.[0]?.textContent || stop.textContent;
  return [name.trim(), seen];
}"""


@functools.cache
def _axe() -> str:
    """The script of axe-core, downloaded once."""
    with urllib.request.urlopen(AXE, timeout=60) as answer:
        script = answer.read()
    if "sha384-" + base64.b64encode(hashlib.sha384(script).digest()).decode() != AXE_HASH:
        raise ValueError(f"{AXE} has changed")
    return script.decode()


def problems(page: Page) -> list[str]:
    """What axe-core finds wrong on ``page``, once nothing fades on it: the rule, and the element."""
    page.wait_for_function(STILL)
    page.evaluate(_axe())
    return page.evaluate(RUN)


def stops(page: Page) -> list[tuple[str, bool]]:
    """Each element that the Tab key reaches from the top of ``page``: its name, and whether it is seen."""
    page.evaluate("() => { document.activeElement.blur(); window.stops = new Set(); }")
    found = []
    page.keyboard.press("Tab")
    while stop := page.evaluate(STOP):
        found.append(tuple(stop))
        page.keyboard.press("Tab")
    return found
