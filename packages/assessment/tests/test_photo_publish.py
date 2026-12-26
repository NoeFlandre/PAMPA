"""The photo card, a run's folder names, and a root cleanup that keeps photo folders."""

from dataclasses import replace

import polars as pl

from pampa_assessment import settings
from pampa_assessment.card import render_photo_card, takeaway
from pampa_assessment.legend import Legend
from pampa_assessment.publish import CardInputs, _card, legacy_deletions, sentences_folder
from pampa_assessment.scoring import score_prefixes, summarize
from support import knn_results, make_results, place_results


def test_photo_card_names_the_captioner_and_the_source(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    text = render_photo_card(
        metrics,
        summarize(rows),
        pool=10,
        captioner="gemma4",
        source_revision="2d89d7c40c3f",
    )
    assert "EUNIS habitats, photo captions: Gemma 4 E4B-it captions" in text
    assert "single EUNIS class of the map's pixel" in text
    assert "revision `2d89d7c`" in text
    assert "Scores on the first 1 photos are in `llm/metrics.parquet`." in text


def test_photo_card_for_lfm_names_lfm(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    text = render_photo_card(metrics, summarize(rows), pool=10, captioner="lfm3_vl", source_revision="abc")
    assert "photo captions: LFM3-VL-2B captions" in text


def test_takeaway_speaks_of_the_unit(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    summary = summarize(rows)
    assert "per photo" in takeaway(metrics, summary, "photo")
    assert "per sentence" in takeaway(metrics, summary)


def test_legacy_cleanup_keeps_the_photo_and_landuse_folders() -> None:
    paths = [
        "README.md",
        "eunis/photos/gemma4/README.md",
        "eunis/sentences/yes/lfm25/README.md",
        "old.parquet",
    ]
    deleted = [operation.path_in_repo for operation in legacy_deletions(paths)]
    assert deleted == ["old.parquet"]


def test_legacy_cleanup_removes_every_folder_outside_the_layout() -> None:
    paths = [
        "README.md",
        "eunis/sentences/yes/lfm25/llm/metrics.parquet",
        "landuse-yes/metrics.parquet",
        "landuse-yes-gemma/data/item-00000.parquet",
        "photos-lfm/README.md",
    ]
    deleted = [operation.path_in_repo for operation in legacy_deletions(paths)]
    assert deleted == [
        "landuse-yes-gemma/data/item-00000.parquet",
        "landuse-yes/metrics.parquet",
        "photos-lfm/README.md",
    ]


def test_card_of_a_photo_run_is_the_photo_card(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(
        legend,
        10,
        landuse="photos",
        unit="photo",
        captioner="lfm3_vl",
        source_revision="abc1234",
    )
    text = _card(metrics, summarize(rows), inputs)
    assert "photo captions: LFM3-VL-2B captions" in text


def test_card_of_a_worldcover_run_is_the_worldcover_card(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(
        legend,
        10,
        landuse="yes",
        task="worldcover",
        labelling_round="gemma4-e4b-p2fb4856",
    )
    text = _card(metrics, summarize(rows), inputs)
    assert "WorldCover land cover, corpus sentences: Gemma 4 E4B-it" in text
    assert "marked as describing land use by Gemma 4 E4B-it" in text
    assert "| 2 |" not in text


def test_worldcover_card_of_a_no_pool_says_not_land_use(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(legend, 10, landuse="no", task="worldcover")
    text = _card(metrics, summarize(rows), inputs)
    assert "marked as not describing land use by LFM2.5-2.6B" in text


def test_worldcover_card_of_a_translated_run_has_its_languages(
    legend: Legend,
) -> None:
    from pampa_assessment.publish import CardInputs, _card
    from pampa_assessment.scoring import language_scores

    rows = make_results(legend).with_columns(pl.Series("language", ["fra_Latn", "deu_Latn", "deu_Latn"]))
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    languages = language_scores(rows, legend, ["deu_Latn", "fra_Latn"], "URBAN")
    inputs = CardInputs(legend, 10, landuse="yes", task="worldcover", sentences="translated")
    text = _card(metrics, summarize(rows), inputs, languages)
    assert "corpus sentences: LFM2.5-2.6B, describes land use, translated" in text
    assert "| `deu_Latn` | 2 |" in text
    assert "L2 micro F1" not in text


def test_legacy_cleanup_keeps_worldcover_folders() -> None:
    deleted = legacy_deletions(["worldcover/sentences/yes/lfm25/README.md"])
    assert deleted == []


def test_card_of_a_worldcover_photo_run_is_a_worldcover_photo_card(
    legend: Legend,
) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    inputs = CardInputs(
        legend,
        10,
        landuse="photos",
        task="worldcover",
        unit="photo",
        captioner="gemma4",
        source_revision="f5e6790298c97426c132489d1e5489139421cbc9",
    )
    text = _card(metrics, summarize(rows), inputs)
    assert "WorldCover land cover, photo captions: Gemma 4 E4B-it captions" in text
    assert "the single WorldCover class of the map's pixel under the photo" in text
    assert "prompt `worldcover-zero-shot-v1`" in text
    assert "sentences labelled by" not in text
    assert "EUNIS" not in text
    assert "| 2 |" not in text


def test_translated_and_matched_runs_name_their_folders() -> None:
    gemma = "gemma4-e4b-p2fb4856"
    assert sentences_folder("eunis", "translated", gemma) == ("eunis/sentences/translated/gemma4")
    lfm = "lfm25-dspark-p2fb4856"
    assert sentences_folder("worldcover", "matched", lfm) == ("worldcover/sentences/matched/lfm25")
    assert legacy_deletions(["eunis/sentences/matched/lfm25/README.md"]) == []


def test_each_kind_of_card_shows_the_neighbours_its_run_has(legend: Legend) -> None:
    rows = make_results(legend)
    metrics, summary = score_prefixes(rows, legend, prefixes=(3,)), summarize(rows)
    photo = CardInputs(legend, 10, landuse="photos", unit="photo", captioner="gemma4", knn=knn_results())
    assert "## Nearest neighbours per caption\n" in _card(metrics, summary, photo)
    cover = CardInputs(legend, 10, "yes", knn_results(), place_results(), task="worldcover")
    text = _card(metrics, summary, cover)
    assert "## Nearest neighbours per sentence\n" in text
    assert "## Nearest neighbours per place\n" in text


def test_a_worldcover_card_names_the_revision_of_its_sentences(legend: Legend) -> None:
    rows = make_results(legend)
    metrics, summary = score_prefixes(rows, legend, prefixes=(3,)), summarize(rows)
    inputs = CardInputs(legend, 10, "yes", task="worldcover", source_revision="abcdef0123")
    assert "revision `abcdef0`." in _card(metrics, summary, inputs)
    pinned = _card(metrics, summary, replace(inputs, source_revision=""))
    assert f"revision `{settings.SOURCE_DATASET_REVISION[:7]}`." in pinned
