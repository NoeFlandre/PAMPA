"""The commands that prepare a run, from the published Corpus to the files its workers read."""

from __future__ import annotations

import hashlib
import re

import polars as pl
import pytest
import world
from pampa_common import parquet

from pampa_assessment import settings
from pampa_assessment.prepare import eunis
from pampa_assessment.publish.record import RunRecord

ROUND = settings.DEFAULT_ROUND
CORPUS = settings.SOURCE_DATASET


TIME = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"


def read(root, name="order"):
    return pl.read_parquet(root / f"{name}.parquet")


def test_prepare_keeps_the_english_land_use_sentences_with_a_habitat(published, run, tmp_path):
    root = tmp_path / "root"
    printed = run("prepare", "--root", root, "--parts", 2)
    assert re.fullmatch(rf"{TIME} pool 108 sentences, order 100 rows", printed.splitlines()[-1])
    order = read(root)
    assert (order.height, read(root, "pool").height) == (world.LIMIT, world.LAND_USE)
    assert set(order["text"].str.head(9)) == {"Salt mars"}
    assert set(order["id"].str.head(8)) == {"eng_Latn"}
    assert order["gold_codes"].explode().unique().sort().to_list() == list(world.EUNIS_CODES)
    assert read(root, "legend").height == 5
    assert RunRecord.read(root).labelling_round == ROUND
    assert not (root / "eunis_legend_detailed.csv").exists()


def test_prepare_worldcover_reads_the_classes_under_the_polygons(published, run, tmp_path):
    root = tmp_path / "root"
    run(
        "prepare-worldcover",
        "--root",
        root,
        "--round",
        ROUND,
        "--parts",
        2,
        "--workers",
        1,
        "--landuse",
        "no",
    )
    order = read(root)
    assert order["position"].to_list() == list(range(world.LIMIT))
    assert set(order["text"].str.head(7)) == {"Opening"}
    assert order["gold_codes"].explode().unique().sort().to_list() == [10, 50, 80]
    assert RunRecord.read(root).folder == "worldcover/sentences/no/lfm25"


@pytest.mark.parametrize("task", ["eunis", "worldcover"])
def test_prepare_translated_matches_the_places_of_the_translated_sentences(published, run, tmp_path, task):
    source = tmp_path / "corpus"
    for path in published.files(CORPUS):
        (source / path).parent.mkdir(parents=True, exist_ok=True)
        (source / path).write_bytes(published.read(CORPUS, path))
    translated, matched = tmp_path / "translated", tmp_path / "matched"
    run(
        "prepare-translated", "--folder", source, "--round", ROUND, "--task", task,
        "--translated", translated, "--matched", matched, "--workers", 1,
    )  # fmt: skip
    ours, theirs = read(translated), read(matched)
    assert set(ours["language"]) == {"fra_Latn"}
    assert ours["text"].str.contains("nllb").all()
    assert ours["source_text"].str.starts_with("Phrase").all()
    assert theirs["text"].str.contains("original").all()
    assert set(ours["cell"]) == set(theirs["cell"])
    assert RunRecord.read(translated).folder == f"{task}/sentences/translated/lfm25"
    assert RunRecord.read(matched).pool == world.LAND_USE


def test_photos_are_kept_when_stored_and_captioned_by_both_models(published, run, tmp_path):
    shards = world.photos(tmp_path / "photos")
    habitats = world.eunis_map(tmp_path / "habitats.tif")
    folders = ("--compact", shards, "--index", shards, "--out")
    run("prepare-photos", *folders, tmp_path / "eunis", "--raster", habitats)
    run("prepare-photos-worldcover", *folders, tmp_path / "land", "--workers", 1)
    for name, codes in (("eunis", list(world.EUNIS_CODES)), ("land", [10, 50, 80])):
        order = read(tmp_path / name)
        assert read(tmp_path / name, "pool").height == len(world.PLACES) - 1  # one photo is gone
        assert order.height == world.LIMIT
        assert order["gold_codes"].explode().unique().sort().to_list() == codes
        assert order["lfm3_vl"].str.starts_with("lfm3_vl sees").all()


def test_the_corpus_is_labelled_by_file_and_its_labels_proposed(published, web, run, tmp_path, monkeypatch):
    head = published.sha(CORPUS)
    archive = world.eunis_archive(world.eunis_map(tmp_path / "habitats.tif"))
    web[eunis.MAP_URL] = archive
    monkeypatch.setattr(eunis, "MAP_CHECKSUM", hashlib.sha256(archive).hexdigest())
    for task, codes in (("eunis", set(world.EUNIS_CODES)), ("worldcover", {10, 50, 80})):
        out = tmp_path / task
        for part in world.SHAPES:
            run(f"label-corpus-{task}", "--file", part, "--revision", head, "--out", out, "--workers", 1)
        assert "done already" in run(
            f"label-corpus-{task}", "--file", world.SHAPES[0], "--revision", head, "--out", out
        )
        run("publish-corpus-labels", "--folder", out, "--revision", head, "--task", task)
        pull = published.pull_requests(CORPUS)[-1]
        labels = [path for path in published.files(CORPUS, pull) if path.startswith(f"polygons/{task}/")]
        assert sorted(labels) == [path.replace("shapes", task) for path in world.SHAPES]
        table = pl.read_parquet(published.read(CORPUS, labels[0], pull))
        assert set(table[f"max_{task}_share_code"]) == codes


def test_labels_of_other_polygons_are_refused(published, run, tmp_path):
    before = published.sha(CORPUS)
    held = {path: published.read(CORPUS, path) for path in published.files(CORPUS)}
    published.publish(CORPUS, {**held, world.SHAPES[0]: held[world.SHAPES[1]]})
    out = tmp_path / "eunis"
    printed = run("publish-corpus-labels", "--folder", out, "--revision", before, "--task", "eunis", code=2)
    assert "changed since" in printed
    assert published.pull_requests(CORPUS) == []


def test_the_labels_of_both_maps_can_share_a_pull_request(published, run, tmp_path):
    head = published.sha(CORPUS)
    for path in world.SHAPES:
        parquet.save(tmp_path / path.rpartition("/")[2], pl.read_parquet(published.read(CORPUS, path)))
    options = ("publish-corpus-labels", "--folder", tmp_path, "--revision", head, "--task")
    assert run(*options, "eunis").splitlines()[-1].endswith("/discussions/1")
    run(*options, "worldcover", "--pr", 1)
    assert published.pull_requests(CORPUS) == ["refs/pr/1"]
    assert len(published.messages(CORPUS, "refs/pr/1")) == 2
