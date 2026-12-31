"""One visit to each live page, as a reader makes it: both explorers, their assistant tools, and the website.

The visit of an explorer clicks the map and runs one search. The visit of its tools calls each one, as an
assistant does. The visit of the website filters its timeline and clicks its map. Hugging Face can be slow, or
have to wake the explorer up, so a page that fails is tried again for 35 minutes. Every day the Live workflow
runs this and opens an issue for each page that never worked (``.github/scripts/live-issues.sh``).

It writes one Markdown file per page to a folder: what failed, or nothing when the page works. From the root:

    make live
"""

import json
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

from playwright.sync_api import Error, Page, expect, sync_playwright
from visitor import KEEP_THE_MAP, Visitor, chromium

PARIS = (48.85, 2.35)
PATIENCE = 120  # seconds for each step: a search may wait for a GPU, then load the model on the processor
CLICKS = 3  # on a map that is still settling, a reader clicks again
TOOLS = 2  # of each explorer: the search, then what is around a point
ANSWER = PATIENCE / CLICKS  # seconds for the cell of each click
WAITS = (5 * 60, 10 * 60, 20 * 60)  # seconds before each new try

# Asks the tools at the address of the page, as an assistant does, and gives the result.
ASK = """async ([method, params, patience]) => {
  const answer = await fetch(location.href, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
    signal: AbortSignal.timeout(patience),
  });
  const text = await answer.text();
  const [, data] = text.match(/^data: (.*)$/m) ?? [];
  const result = data && JSON.parse(data).result;
  if (!result || result.isError) throw new Error(`The tools answer ${answer.status}: ${text.slice(0, 500)}`);
  return result;
}"""


@dataclass(frozen=True)
class Live:
    """A live page, and its visit: it names each step just before it takes it."""

    name: str
    url: str
    visit: Callable[[Page], Iterator[str]]


def explorer(page: Page) -> Iterator[str]:
    """Click the map of an explorer, then search."""
    visitor = Visitor(page)
    yield "Load the map"
    expect(visitor.legend).to_contain_text("fewer", timeout=1_000 * PATIENCE)
    yield "Click the map"
    for click in range(CLICKS):
        visitor.press_on(PARIS)
        try:
            expect(visitor.panel).to_contain_text("in this cell", timeout=1_000 * ANSWER)
            break
        except AssertionError:
            if click == CLICKS - 1:
                raise
    yield "Search for “a park”"
    visitor.search("a park")
    expect(visitor.panel).to_contain_text("“a park”", timeout=1_000 * PATIENCE)
    expect(visitor.legend).to_contain_text("search matches", timeout=1_000 * PATIENCE)


def tools(page: Page) -> Iterator[str]:
    """Call both tools of an explorer: the search, then what is around a point."""

    def ask(method: str, **params: object) -> dict:
        return page.evaluate(ASK, [method, params, 1_000 * PATIENCE])

    def call(tool: str, **arguments: object) -> None:
        [content] = ask("tools/call", name=tool, arguments=arguments)["content"]
        if not json.loads(content["text"])["results"]:
            raise AssertionError(f"{tool} finds nothing.")

    yield "List the tools"
    names = [tool["name"] for tool in ask("tools/list")["tools"]]
    if len(names) != TOOLS:
        raise AssertionError(f"The tools are {names}.")
    search, around = names
    yield "Search for “a park”"
    call(search, query="a park")
    yield "Look around Paris"
    call(around, lat=PARIS[0], lon=PARIS[1])


def website(page: Page) -> Iterator[str]:
    """Filter the timeline of the website, then open its map."""
    yield "Read the title"
    expect(page.locator("h1")).to_have_text("PAMPA")
    yield "Load every picture"
    page.wait_for_function("[...document.images].every((image) => image.complete && image.naturalWidth)")
    yield "Filter the timeline"
    page.get_by_text("Tools", exact=True).click()
    expect(page.locator(".tl .tool").first).to_be_visible()
    expect(page.locator(".tl .data").first).to_be_hidden()
    yield "Click the map"
    picture = page.locator("img.logo").get_attribute("src") or ""
    page.locator("img.logo").click()
    page.wait_for_url(f"**/{picture}")


PAGES = [
    Live("Corpus Explorer", "https://noeflandre-pampa-corpus-explorer.hf.space/", explorer),
    Live("Photos Explorer", "https://noeflandre-pampa-photos-explorer.hf.space/", explorer),
    Live("Corpus Explorer tools", "https://noeflandre-pampa-corpus-explorer.hf.space/gradio_api/mcp/", tools),
    Live("Photos Explorer tools", "https://noeflandre-pampa-photos-explorer.hf.space/gradio_api/mcp/", tools),
    Live("Website", "https://noeflandre.github.io/PAMPA/", website),
]


def failure(page: Page, live: Live) -> str | None:
    """The step of the visit of ``live`` that failed and why, or None when the page works."""
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(f"Error of the page: {error}"))
    page.set_default_timeout(1_000 * PATIENCE)
    step = "Open the page"
    try:
        answer = page.goto(live.url)
        if answer and answer.status >= HTTPStatus.BAD_REQUEST:
            return f"{step}\n\nThe site answers {answer.status}."
        for step in live.visit(page):  # noqa: B007  the last one is the one that fails
            pass
    except (AssertionError, Error) as error:
        why = str(error).partition("\n\nAria snapshot")[0]  # without the text of the whole page
        return "\n\n".join([step, why, *errors])
    return None


def visit(live: Live) -> str | None:
    """``failure`` of ``live``, in a new browser."""
    with sync_playwright() as playwright, chromium(playwright) as browser:
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.add_init_script(KEEP_THE_MAP)
        return failure(page, live)


def report(live: Live, found: str) -> str:
    """What failed on ``live``, as the text of an issue."""
    step, _, why = found.replace("```", "'''").partition("\n\n")
    return f"""{live.url} does not work for a visitor. The step that fails: **{step}**.

```text
{why}
```
"""


def main(argv: list[str]) -> None:
    """Entry point: ``live.py FOLDER``."""
    folder = Path(argv[0])
    folder.mkdir(parents=True, exist_ok=True)
    found = {live: visit(live) for live in PAGES}
    for wait in WAITS:
        broken = [live for live in PAGES if found[live]]
        if not broken:
            break
        print(f"{', '.join(live.name for live in broken)}: next try in {wait // 60} minutes", flush=True)
        time.sleep(wait)
        found |= {live: visit(live) for live in broken}
    for live, failed in found.items():
        print(f"{live.name}: {failed or 'works'}")
        (folder / f"{live.name}.md").write_text(report(live, failed) if failed else "")


if __name__ == "__main__":
    main(sys.argv[1:])
