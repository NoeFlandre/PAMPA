"""An explorer served on this machine for a test, as its Space serves it. Linked into both Spaces' tests."""

import functools
import gzip
import json
from collections.abc import Generator
from contextlib import contextmanager

import h3


@contextmanager
def served(everywhere, monkeypatch) -> Generator[str]:
    """The address of the page of ``conftest.everywhere``, until the test ends."""
    ui, explorer = everywhere
    demo = ui.blocks(explorer)
    serve = functools.partial(demo.launch, prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
    monkeypatch.setattr(demo, "launch", serve)
    ui.launch(demo, explorer)
    try:
        yield demo.local_url
    finally:
        demo.close()


def drawn(explorer, world: str) -> list[list]:
    """The cells the page draws for the map's state ``world``, asked for and unpacked as its script does."""
    state = json.loads(world)
    steps, *columns = json.loads(gzip.decompress(explorer.cells(state)))
    ids, free = [], 3 * (15 - state["resolution"])  # the bits that a cell of this size leaves at 1
    for step in steps:
        ids.append((ids[-1] if ids else 0) + step)
    cells = [f"8{state['resolution']:x}{((i + 1) << free) - 1:013x}" for i in ids]
    assert all(map(h3.is_valid_cell, cells))
    return [list(row) for row in zip(cells, *columns, strict=True)]
