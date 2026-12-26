"""Many visitors at once on a local explorer: how long each action takes, and which ones fail.

Each visitor speaks to Gradio as the page's script does, with no browser: it opens the page, then zooms,
clicks a cell, searches, filters, compares and presses "Surprise me", with a pause between two actions as a
reader makes. Serve an explorer with ``serve.py`` first. Never point this at the live Spaces.

Run it in an explorer's environment, from ``packages/<corpus or photos>/space``:

    uv run python ../../common/tools/visitors/crowd.py http://127.0.0.1:7861 --visitors 1 20 50
"""

import argparse
import asyncio
import json
import random
import time
import uuid
from collections import defaultdict
from urllib.parse import urlsplit

import h3
import httpx

PAUSE = (1.0, 4.0)  # seconds a visitor looks at the page between two actions
ARRIVAL = 10  # seconds in which the whole crowd arrives
PATIENCE = 120  # seconds before an action counts as failed
QUERIES = ("rice paddies", "olive groves", "salt flats", "wind farm", "glacier", "city park with a lake")
PLACES = ((48.8, 2.3), (40.4, -3.7), (35.7, 139.7), (-23.5, -46.6), (51.5, -0.1), (40.7, -74.0))
LOCAL = {"127.0.0.1", "localhost"}


class Visitor:
    """One browser tab: the page's components with their values, and the events it can send."""

    def __init__(
        self, client: httpx.AsyncClient, times: dict[str, list[float]], sizes: dict[str, list[int]]
    ) -> None:
        self.client, self.times, self.sizes = client, times, sizes
        self.session = uuid.uuid4().hex[:11]
        self.failures: list[str] = []

    async def open(self) -> None:
        """Load the page: its HTML holds the first map."""
        start = time.perf_counter()
        page = await self.client.get("/")
        page.raise_for_status()
        config = (await self.client.get("/config")).json()
        self.events = config["dependencies"]
        self.parts = {c["id"]: c["props"] for c in config["components"]}
        self.values = {key: props.get("value") for key, props in self.parts.items()}
        # A browser sends an empty text box as "", where the page's config has no value.
        self.maps: set[str] = set()  # the maps whose cells this visitor has
        self.values |= {k: "" for k, p in self.parts.items() if "placeholder" in p and p.get("value") is None}
        world = self.part(elem_id="gx-world")
        size = len(page.content) + await self._cells(world, json.loads(self.values[world]))
        self._note("open", start, size)

    def part(self, **wanted: str) -> int:
        """The component whose properties are ``wanted``."""
        return next(key for key, p in self.parts.items() if all(p.get(k) == v for k, v in wanted.items()))

    async def act(self, name: str, part: int, event: str, data: dict | None = None) -> None:
        """Send ``event`` of ``part``, then every event that follows it, and time the whole."""
        start, size = time.perf_counter(), 0
        chain = [d for d in self.events if [part, event] in d["targets"]]
        try:
            async with asyncio.timeout(PATIENCE):
                while chain:
                    size += await self._send(chain[0], part, data)
                    chain = [d for d in self.events if d["trigger_after"] == chain[0]["id"]]
        except (TimeoutError, httpx.HTTPError, RuntimeError) as error:
            self.failures.append(f"{name}: {type(error).__name__} {error}"[:200])
            return
        self._note(name, start, size)

    async def _send(self, event: dict, part: int, data: dict | None) -> int:
        """Queue one event, wait for its result, and return how many bytes came back."""
        body = {
            "data": [self.values.get(key) for key in event["inputs"]],
            "event_data": data,
            "fn_index": event["id"],
            "trigger_id": part,
            "session_hash": self.session,
        }
        (await self.client.post("/gradio_api/queue/join", json=body)).raise_for_status()
        size, message = await self._result()
        if not message["success"]:
            raise RuntimeError(str(message["output"]))
        for key, value in zip(event["outputs"], message["output"]["data"], strict=False):
            if isinstance(value, str):
                size += await self._show(key, value)
        return size

    async def _result(self) -> tuple[int, dict]:
        """The end of the event under way, and how many bytes the server sent until then."""
        size, params = 0, {"session_hash": self.session}
        async with self.client.stream("GET", "/gradio_api/queue/data", params=params) as stream:
            async for line in stream.aiter_lines():
                size += len(line)
                if '"process_completed"' in line[:200]:
                    return size, json.loads(line.removeprefix("data:"))
        raise RuntimeError("the answer stopped before its end")

    async def _show(self, part: int, value: str) -> int:
        """Show the new ``value`` of a part of the page. Returns the bytes the page downloads for it."""
        if "placeholder" in self.parts[part]:
            self.values[part] = value
        if self.parts[part].get("elem_id") == "gx-world":
            return await self._cells(part, json.loads(value))
        return 0

    async def _cells(self, world: int, state: dict) -> int:
        """Download the cells of a map's state, unless this visitor has them, and return their bytes."""
        asked = {key: state[key] for key in ("resolution", "filters")}
        if str(asked) in self.maps:
            return 0
        self.maps.add(str(asked))
        body = {"data": asked, "component_id": world, "fn_name": "cells", "session_hash": self.session}
        answer = await self.client.post("/gradio_api/component_server/", json=body)
        answer.raise_for_status()
        return len(answer.content)

    def _note(self, name: str, start: float, size: int) -> None:
        self.times[name].append(time.perf_counter() - start)
        self.sizes[name].append(size)


async def visit(visitor: Visitor, rng: random.Random, delay: float) -> None:
    """One visit, started after ``delay`` seconds."""
    await asyncio.sleep(delay)
    await visitor.open()
    world, sources = visitor.part(elem_id="gx-world"), visitor.part(elem_id="gx-sources")
    other = visitor.part(elem_id="gx-other")
    query = next(k for k, p in visitor.parts.items() if str(p.get("placeholder")).startswith("Describe"))
    surprise, clear = visitor.part(elem_id="gx-surprise"), visitor.part(elem_id="gx-clear")

    async def act(name: str, part: int, event: str, data: dict | None = None) -> None:
        await visitor.act(name, part, event, data)
        await asyncio.sleep(rng.uniform(*PAUSE))

    def zoom(level: float, resolution: int) -> dict:
        return {"zoom": level, "resolution": resolution}  # Photos reads the first, Corpus the second

    def cell(resolution: int) -> dict:
        return {"cell": h3.latlng_to_cell(*rng.choice(PLACES), resolution)}

    await act("zoom to the opening size", world, "zoom", zoom(1.4, 2))
    await act("click a cell", world, "pick", cell(2))
    await act("places like this", world, "similar", cell(2))
    # Half of the visitors try an example, the others something nobody typed before.
    visitor.values[query] = rng.choice(QUERIES) + rng.choice(("", f" {visitor.session}"))
    await act("search", query, "submit")
    visitor.values[sources] = [rng.choice([value for _, value in visitor.parts[sources]["choices"]])]
    await act("filter", sources, "change")
    visitor.values[other] = "open-pit mine"
    await act("compare", other, "submit")
    await act("clear", clear, "click")
    visitor.values[sources] = []
    await act("no filter", sources, "change")
    await act("surprise", surprise, "click")
    await act("zoom to a country", world, "zoom", zoom(5, 4))
    await act("zoom to a city", world, "zoom", zoom(8, 6))
    await act("click a small cell", world, "pick", cell(6))


async def crowd(url: str, visitors: int) -> int:
    """``visitors`` visits that start within ``ARRIVAL`` seconds, with their table. Returns the failures."""
    times, sizes = defaultdict(list), defaultdict(list)
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(base_url=url, timeout=PATIENCE, limits=limits) as client:
        everyone = [Visitor(client, times, sizes) for _ in range(visitors)]
        rngs = [random.Random(i) for i in range(visitors)]  # noqa: S311  the same visits every time
        starts = [rng.uniform(0, ARRIVAL) if visitors > 1 else 0 for rng in rngs]
        start = time.perf_counter()
        await asyncio.gather(*map(visit, everyone, rngs, starts))
    failures = [failure for visitor in everyone for failure in visitor.failures]
    print(f"\n{visitors} visitors, {time.perf_counter() - start:.0f} s, {len(failures)} failed actions")
    print(f"{'action':26}{'median s':>10}{'95% s':>10}{'worst s':>10}{'MB':>8}")
    for name, taken in times.items():
        ordered = sorted(taken)
        p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
        size = sum(sizes[name]) / len(taken) / 1e6
        print(f"{name:26}{ordered[len(ordered) // 2]:10.2f}{p95:10.2f}{ordered[-1]:10.2f}{size:8.2f}")
    print("\n".join(sorted(set(failures))[:5]))
    return len(failures)


def main() -> None:
    """Send each crowd in turn. Exits 1 when an action failed."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("url")
    parser.add_argument("--visitors", type=int, nargs="+", default=[1, 20, 50])
    args = parser.parse_args()
    if urlsplit(args.url).hostname not in LOCAL:
        parser.error("only a local explorer: the live Spaces share Hugging Face limits with everyone")
    raise SystemExit(sum([asyncio.run(crowd(args.url, n)) for n in args.visitors]) > 0)


if __name__ == "__main__":
    main()
