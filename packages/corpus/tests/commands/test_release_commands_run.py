"""The commands that draw a release: the PCA maps, the card, the explorer's data, the text lengths."""

from __future__ import annotations

import json

import polars as pl
import pytest
from release import REPO, parquet, shard

from pampa_corpus.build.release import EXPLORER_SPACE


@pytest.fixture
def mapped(published, run, tmp_path):
    """The Corpus with pull request 2, the release as it is, and the two PCA maps computed on it."""
    assert published.open_pull_request(REPO) == 2
    run("pca-compute", "--pr", 2, "--scratch", tmp_path / "pca", "--work", tmp_path / "pca-work")
    return published


def test_the_card_of_a_release_is_drawn_with_the_maps_and_proposed(mapped, run, tmp_path):
    maps = mapped.bucket_files("NoeFlandre/georeset-pca", "themes/")
    assert {path.split("/")[1] for path in maps} == {"landuse", "english_pool"}

    run("card-render", "--pr", 2, "--out", tmp_path / "card", "--work", tmp_path / "card-work")
    files = mapped.files(REPO, "refs/pr/2")
    assert {"README.md", "CITATION.cff", "stac/collection.json", "assets/map.png"} <= files.keys()
    assert "assets/pipeline.svg" in mapped.read(REPO, "README.md", "refs/pr/2").decode()
    # The card gives the numbers of this file, which is written again from the labels of the pull request.
    drawn = (tmp_path / "card" / "labels" / "agreement.json").read_bytes()
    assert mapped.read(REPO, "labels/agreement.json", "refs/pr/2") == drawn

    run("pca-propose", "--release", "v5.3", "--out", tmp_path / "out", "--work", tmp_path / "out-work")
    assert mapped.pull_requests(REPO)[-1] == "refs/pr/3"
    assert "assets/map.png" in mapped.files(REPO, "refs/pr/3")


def test_the_explorer_is_built_and_proposed(published, run, tmp_path):
    run("explorer-build", "--release", "v5.3", "--scratch", tmp_path / "release", "--out", tmp_path / "data")
    run("explorer-publish", "--data", tmp_path / "data")
    assert published.pull_requests(EXPLORER_SPACE, "space") == ["refs/pr/1"]
    manifest = json.loads(published.read(REPO, "explorer/manifest.json", "refs/pr/2"))
    assert (manifest["revision"], manifest["sentences"]) == (published.sha(REPO, revision="v5.3"), 168)


def test_the_texts_of_each_source_are_measured(published, run, tmp_path):
    pages = pl.DataFrame(
        {
            "url": ["a", "a", "b", "c"],
            "field": ["website"] * 4,
            "text": ["two words", "two words", " ", "lost"],
            "text_status": ["success", "success", "success", "failed"],
        }
    )
    published.publish(REPO, {shard("texts/website/pages"): parquet(pages), "texts/README.md": b"no table"})
    out = tmp_path / "lengths.json"
    printed = run(
        "text-lengths", "--revision", published.sha(REPO), "--out", out, "--work", tmp_path / "work"
    )
    assert printed.splitlines()[-1] == f"wrote {out}"
    [unit] = json.loads(out.read_text())["units"]
    assert (unit["source"], unit["n"], unit["words_median"]) == ("Websites", 1, 2.0)
