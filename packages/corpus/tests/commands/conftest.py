"""The tiny Corpus of the rehearsals on the fake Hub, for the commands a test runs in its own process."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import release
from pampa_common import worldmap
from rehearsal.in_process import gpu_libraries, hugging_face, runner

from pampa_corpus.cli import app
from pampa_corpus.translate import jobs, recheck

__all__ = ["hugging_face"]


def _threads(workers, mp_context, initializer):
    """Threads in place of the worker processes, which must start clean (``mp_context``)."""
    assert mp_context.get_start_method() == "spawn"
    return ThreadPoolExecutor(workers, initializer=initializer)


@pytest.fixture
def published(hugging_face, monkeypatch):
    """The fake Hub with a published Corpus and a pull request that adds sentences (1).

    The commands' worker processes are threads, and their maps draw no land: it takes 20 seconds a map.
    """
    for module, identifier in ((jobs, "_IDENTIFY"), (recheck, "_LID")):
        monkeypatch.setattr(module, "ProcessPoolExecutor", _threads)
        monkeypatch.setattr(module, identifier, None)
    monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: [])
    release.publish(hugging_face)
    with gpu_libraries(monkeypatch):
        yield hugging_face


# The commands that need not say where they are (`runner`).
QUICK = {
    "benchmark-fetch",
    "benchmark-put",
    "embed-pending",
    "explorer-publish",
    "gpu-check-clear",
    "label-remove",
    "label-report",
    "repair-open",
    "translate-pending",
}


@pytest.fixture
def run():
    """Run one command of `pampa-corpus` in this process, and return what it printed."""
    return runner(app, QUICK)
