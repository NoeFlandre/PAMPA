"""The tools for AI assistants, called over HTTP as an assistant calls them.

Shared by both explorer Spaces (each links it into its tests/). What a result holds is in each ``test_ui.py``.
"""

import asyncio
import json

import live
import pytest
from mcp import ClientSession, types
from mcp.client.streamable_http import streamable_http_client
from playwright.sync_api import sync_playwright
from serving import served
from visitor import chromium

from explorer_base.tools import FARTHEST, LONGEST, MOST, NOTE, quoted

SEARCH, AROUND = 0, 1  # the order of an explorer's tools


@pytest.fixture
def session(everywhere, monkeypatch):
    """Runs a conversation of an assistant with the served explorer."""

    async def connected(url: str, conversation):
        async with (
            streamable_http_client(f"{url}gradio_api/mcp/") as (read, write, _),
            ClientSession(read, write) as assistant,
        ):
            await assistant.initialize()
            tools = (await assistant.list_tools()).tools
            return await conversation(assistant, tools)

    with served(everywhere, monkeypatch) as url:
        yield lambda conversation: asyncio.run(connected(url, conversation))


@pytest.fixture
def call(session):
    """Calls one tool, and gives whether it failed and what it says."""

    def called(tool: int, **arguments) -> tuple[bool, str]:
        async def conversation(assistant: ClientSession, tools: list[types.Tool]) -> types.CallToolResult:
            return await assistant.call_tool(tools[tool].name, arguments)

        answer = session(conversation)
        [content] = answer.content
        return bool(answer.isError), content.text

    return called


def test_an_assistant_finds_two_tools_that_say_what_to_give_them(session):
    async def listed(_assistant: ClientSession, tools: list[types.Tool]) -> list[types.Tool]:
        return tools

    tools = session(listed)
    assert [tool.inputSchema["required"] for tool in tools] == [["query"], ["lat", "lon"]]
    for tool in tools:
        assert "PAMPA" in (tool.description or "")
        assert all(asked["description"] for asked in tool.inputSchema["properties"].values())


def test_an_assistant_searches_by_meaning(call):
    failed, said = call(SEARCH, query="a river", limit=2)
    answer = json.loads(said)
    assert not failed
    assert answer["note"] == NOTE
    assert "sample" in answer["covers"]
    scores = [result["similarity"] for result in answer["results"]]
    assert len(scores) == 2
    assert scores == sorted(scores, reverse=True)
    assert all(result["link"].startswith("https://") for result in answer["results"])


def test_an_assistant_looks_around_a_point(call):
    failed, said = call(AROUND, lat=48.85, lon=2.35, radius_km=2, limit=1)
    answer = json.loads(said)
    assert not failed
    assert answer["found"] > 1  # more than it asked to see
    [closest] = answer["results"]
    assert closest["km"] == 0
    assert (closest["lat"], closest["lon"]) == (48.85, 2.35)


def test_nothing_around_a_point_is_an_answer(call):
    failed, said = call(AROUND, lat=-60, lon=0)
    assert not failed
    assert (json.loads(said)["found"], json.loads(said)["results"]) == (0, [])


@pytest.mark.parametrize(
    ("tool", "arguments", "why"),
    [
        (SEARCH, {"query": "  "}, "Say what to look for"),
        (AROUND, {"lat": 91, "lon": 0}, "lat goes from -90 to 90"),
        (AROUND, {"lat": 0, "lon": -181}, "lon from -180 to 180"),
        (AROUND, {"lat": 0, "lon": 0, "radius_km": 0}, f"radius_km from 0 to {FARTHEST}"),
        (AROUND, {"lat": 0, "lon": 0, "radius_km": FARTHEST + 1}, f"radius_km from 0 to {FARTHEST}"),
    ],
)
def test_a_wrong_question_is_told_what_to_change(call, tool, arguments, why):
    failed, said = call(tool, **arguments)
    assert failed
    assert why in said


@pytest.mark.parametrize(("asked", "given"), [(-3, 1), (0, 1), (3, 3), (10_000, MOST)])
def test_an_answer_has_one_to_twenty_results(everywhere, monkeypatch, asked, given):
    _, explorer = everywhere
    limits = []
    search = explorer.corpus.search
    monkeypatch.setattr(explorer.corpus, "search", lambda vector, k: limits.append(k) or search(vector, k))
    explorer.tools()[SEARCH]("a river", asked)
    assert limits == [given]


def test_a_long_text_is_cut_and_a_short_one_is_not():
    assert quoted(" a river ") == "a river"
    assert quoted("a" * LONGEST) == "a" * LONGEST
    assert quoted("a" * (LONGEST + 1)) == "a" * LONGEST + "…"


def test_the_daily_visit_works_on_the_tools(everywhere, monkeypatch):
    with (
        served(everywhere, monkeypatch) as url,
        sync_playwright() as playwright,
        chromium(playwright) as browser,
    ):
        page = live.Live("Tools", f"{url}gradio_api/mcp/", live.tools)
        assert live.failure(browser.new_page(), page) is None
