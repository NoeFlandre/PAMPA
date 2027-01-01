"""A tiny evaluation on the fake Hub, for the commands a test runs in its own process."""

from __future__ import annotations

import hashlib
import shutil
from functools import partial

import pools
import pytest
import world
from pampa_common import worldmap
from rehearsal.in_process import gpu_libraries, hugging_face, runner, serve, stand_in, web

from pampa_assessment import settings
from pampa_assessment.cli import answering, app
from pampa_assessment.prepare import worldcover
from pampa_assessment.publish import pools as publish
from pampa_assessment.publish.comparison.figures import BY_K_FIGURE, HELD_OUT_FIGURE, TEXTS_FIGURE
from pampa_assessment.publish.pools import HERO

__all__ = ["hugging_face", "web"]

# The root card, written by hand on the Hub: some text, the drawing and the charts it shows.
CARD = "# PAMPA Assessment\n\n" + "\n".join(
    f"![Figure]({path})" for path in (HERO, BY_K_FIGURE, TEXTS_FIGURE, HELD_OUT_FIGURE)
)


# The commands that need not say where they are (`runner`).
QUICK = {
    "fetch",
    "folder-cards",
    "knn-root",
    "photo-root",
    "publish-comparison",
    "publish-corpus-labels",
    "retag",
    "root-files",
}
run_command = runner(app, QUICK)


@pytest.fixture
def run():
    """Run one command of `pampa-assessment` in this process, and return what it printed."""
    return run_command


def serve_legend(pages, monkeypatch) -> None:
    """Serve the tiny EUNIS legend, and expect its checksum."""
    legend = world.legend_csv()
    pages[settings.LEGEND_URL] = legend
    monkeypatch.setattr(settings, "LEGEND_SHA256", hashlib.sha256(legend).hexdigest())


def set_up(hub, pages, tile, monkeypatch) -> None:
    """The Corpus of `world` on the fake Hub, the maps on the sites that serve them, a run sized to both."""
    world.publish(hub)
    serve_legend(pages, monkeypatch)
    pages.update(world.tile_pages())
    monkeypatch.setattr(worldcover, "TILES_SHA256", world.tiles_sha256())
    world.worldcover_tile(tile)
    monkeypatch.setattr(worldcover, "tile_url", lambda _key: str(tile))
    size_run(monkeypatch)


def size_run(monkeypatch) -> None:
    """The settings of a run of a few texts, scored after 50 and after all."""
    monkeypatch.setattr(settings, "ITEM_SIZE", 20)
    monkeypatch.setattr(settings, "LIMIT", world.LIMIT)
    monkeypatch.setattr(
        publish, "finalize", partial(publish.finalize, prefixes=(world.LIMIT // 2, world.LIMIT))
    )
    monkeypatch.setattr(answering, "IDLE_MINUTES", 0)


@pytest.fixture
def published(hugging_face, web, tmp_path, monkeypatch):
    """The fake Hub with the tiny Corpus published."""
    set_up(hugging_face, web, tmp_path / "tile.tif", monkeypatch)
    return hugging_face


@pytest.fixture(scope="session")
def every_pool(tmp_path_factory):
    """The folder of a run root per pool of the root card and of the Hub they are published on.

    The commands make them all. It takes some seconds, so the tests share it and copy its Hub (`results`).
    """
    folder = tmp_path_factory.mktemp("pools")
    with pytest.MonkeyPatch.context() as monkeypatch, gpu_libraries(monkeypatch):
        hub = stand_in(folder / "hugging-face", monkeypatch)
        set_up(hub, serve(monkeypatch), folder / "tile.tif", monkeypatch)
        monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: [])
        monkeypatch.setattr(worldmap, "DPI", 50)
        pools.make(run_command, hub, folder, monkeypatch)
        hub.publish(settings.RESULTS_DATASET, {"README.md": CARD.encode()})
        run_command("publish-comparison", *pools.roots(folder))
        hub.merge(settings.RESULTS_DATASET, 1)
    return folder


@pytest.fixture
def results(every_pool, web, tmp_path, monkeypatch):
    """A fake Hub of its own for a test, where every pool and the root card are published."""
    shutil.copytree(
        every_pool / "hugging-face", tmp_path / "hugging-face", ignore=shutil.ignore_patterns("cache")
    )
    serve_legend(web, monkeypatch)
    size_run(monkeypatch)
    return stand_in(tmp_path / "hugging-face", monkeypatch)
