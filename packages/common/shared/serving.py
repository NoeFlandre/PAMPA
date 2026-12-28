"""An explorer served on this machine for a test, as its Space serves it. Linked into both Spaces' tests."""

import functools
import gzip
import json
import socket
from collections.abc import Generator
from contextlib import contextmanager

import h3


def free_port() -> int:
    """A port that nothing uses.

    Tests that run side by side would all try Gradio's first port. The one that loses the race cannot try the
    next: the tools for assistants start once per page.
    """
    with socket.socket() as asked:
        asked.bind(("127.0.0.1", 0))
        return asked.getsockname()[1]


@contextmanager
def served(everywhere, monkeypatch) -> Generator[str]:
    """The address of the page of ``conftest.everywhere``, until the test ends."""
    ui, explorer = everywhere
    demo = ui.blocks(explorer)
    here = {"server_name": "127.0.0.1", "server_port": free_port()}
    serve = functools.partial(demo.launch, prevent_thread_lock=True, quiet=True, **here)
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
