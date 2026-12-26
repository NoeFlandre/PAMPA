"""A tiny published Corpus on the fake Hub, and the sites' clones and images of the code."""

from __future__ import annotations

import pytest
import release
from lines import cpu, gpu
from rehearsal.fixtures import code, grid

__all__ = ["code", "corpus", "grid"]
IMAGE = "noeflandre/pampa-corpus"


@pytest.fixture
def corpus(grid):
    """The grid with the Corpus published, a pull request that adds sentences (1), and every site set up."""
    grid.clone("pampa-repo")
    for site in ("nancy", "grenoble", "rennes", "sophia"):
        home = grid.cluster.home(site)
        (home / "pampa-src").symlink_to("pampa-repo/packages/corpus")
        (home / "pampa-logs" / "PAMPA-Corpus").mkdir(parents=True)
    grid.push_images(IMAGE, "", "label", "vllm")
    release.publish(grid.hub)
    return grid


@pytest.fixture
def planned(corpus):
    """The model converted, and the new rows planned."""
    corpus.job(cpu("convert_model.sh"))
    corpus.job(cpu("PR=1 WORKERS=1", "plan_job.sh"))
    return corpus


@pytest.fixture
def translated(planned):
    """The new rows translated, and their texts queued for the vectors."""
    planned.job(gpu("translate_job.sh"))
    planned.job(cpu("PR=1", "translate_fill_job.sh"))
    return planned
