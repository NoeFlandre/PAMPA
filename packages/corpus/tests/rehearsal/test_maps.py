"""The jobs that draw a release: the PCA maps, the card, and the explorer's data."""

from __future__ import annotations

import json

import pytest
from lines import cpu
from release import REPO

from pampa_corpus.build.release import EXPLORER_SPACE

PULL = "refs/pr/1"


@pytest.fixture
def corpus(corpus):
    """The corpus with pull request 2, the release as it is: the card and the maps are made from it."""
    assert corpus.hub.open_pull_request(REPO) == 2
    return corpus


@pytest.fixture
def mapped(corpus):
    """The two PCA maps computed on the published release."""
    corpus.job(cpu("PR=2", "pca_compute_job.sh"))
    return corpus


def test_the_maps_can_die_at_any_write(corpus):
    corpus.survives(cpu("PR=2", "pca_compute_job.sh"))
    summaries = corpus.hub.bucket_files("NoeFlandre/georeset-pca", "themes/")
    assert {path.split("/")[1] for path in summaries} == {"landuse", "english_pool"}


def test_the_card_of_a_release_can_die_at_any_write(mapped):
    mapped.survives(cpu("PR=2", "card_render_job.sh"))
    files = mapped.hub.files(REPO, "refs/pr/2")
    assert {"README.md", "CITATION.cff", "assets/map.png"} <= files.keys()
    assert "assets/pipeline.svg" in mapped.hub.read(REPO, "README.md", "refs/pr/2").decode()


def test_the_maps_are_proposed(mapped):
    mapped.job(cpu("pca_propose_job.sh v5.3"))
    [message, last] = mapped.hub.messages(REPO, "refs/pr/3")
    assert (message, last) == ("Upload assets", "Update dataset card and citation")


def test_the_explorer_is_built_and_proposed(corpus):
    corpus.job(cpu("explorer_job.sh v5.3"))
    assert corpus.hub.pull_requests(EXPLORER_SPACE, "space") == [PULL]
    manifest = json.loads(corpus.hub.read(REPO, "explorer/manifest.json", "refs/pr/3"))
    assert manifest["revision"] == corpus.hub.sha(REPO, revision="v5.3")
    assert manifest["sentences"] == 168
