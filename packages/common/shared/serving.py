"""An explorer served on this machine for a test, as its Space serves it. Linked into both Spaces' tests."""

import functools
from collections.abc import Generator
from contextlib import contextmanager


@contextmanager
def served(everywhere, monkeypatch) -> Generator[str]:
    """The address of the page of ``conftest.everywhere``, until the test ends."""
    ui, explorer = everywhere
    demo = ui.blocks(explorer)
    serve = functools.partial(demo.launch, prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
    monkeypatch.setattr(demo, "launch", serve)
    ui.launch(demo)
    try:
        yield demo.local_url
    finally:
        demo.close()
