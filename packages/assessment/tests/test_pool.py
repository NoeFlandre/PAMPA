import h3
import polars as pl

from pampa_assessment.prepare.pool import (
    NLLB,
    add_cells,
    attach_gold,
    landuse_ids,
    select_sentences,
)


def make_sentences() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ["keep", "nllb", "not_land", "multi"],
            "text": ["t1", "t2", "t3", "t4"],
            "translation": ["original", "nllb", "original", "original"],
            "polygon_ids": [["way/1"], ["way/2"], ["way/3"], ["way/4", "way/5"]],
            "region": ["r", "r", "r", "r"],
            "lat": [45.0, 45.0, 45.0, 45.0],
            "lon": [5.0, 5.0, 5.0, 5.0],
        },
    )


LANDUSE = pl.DataFrame({"id": ["keep", "nllb", "multi", "keep"]})


def make_pool() -> pl.DataFrame:
    return select_sentences(make_sentences(), LANDUSE)


def test_landuse_ids_keeps_only_the_chosen_decision() -> None:
    decisions = pl.LazyFrame(
        {"id": ["a", "b", "c", "d"], "decision": ["yes", "no", "failed", "yes"]},
    )
    everyone = pl.Series(["d", "c", "b", "a"])
    assert sorted(landuse_ids(decisions, "yes", everyone)["id"]) == ["a", "d"]
    assert landuse_ids(decisions, "no", everyone)["id"].to_list() == ["b"]


def test_landuse_ids_leaves_out_the_decisions_on_other_sentences() -> None:
    decisions = pl.LazyFrame({"id": ["a", "b"], "decision": ["yes", "yes"]})
    assert landuse_ids(decisions, "yes", pl.Series(["b", "z"]))["id"].to_list() == ["b"]


def test_select_keeps_only_original_landuse_single_polygon() -> None:
    selected = make_pool()
    assert selected["id"].to_list() == ["keep"]
    assert selected["polygon_id"].to_list() == ["way/1"]


def test_select_ignores_sentences_without_a_landuse_decision() -> None:
    none = pl.DataFrame({"id": []}, schema={"id": pl.String})
    assert select_sentences(make_sentences(), none).height == 0


def test_attach_gold_keeps_codes_at_or_above_minimum_share() -> None:
    pool = make_pool()
    labels = pl.DataFrame(
        {
            "polygon_id": ["way/1"],
            "eunis_code": [[1101, 1200, 0]],
            "eunis_shares": [[0.5, 0.09, 0.1]],
        },
    )
    gold = attach_gold(pool, labels)
    assert gold["gold_codes"].to_list() == [[1101, 0]]
    assert "eunis_code" not in gold.columns


def test_attach_gold_drops_polygons_without_any_code_above_minimum() -> None:
    pool = make_pool()
    labels = pl.DataFrame(
        {
            "polygon_id": ["way/1"],
            "eunis_code": [[1101]],
            "eunis_shares": [[0.05]],
        },
    )
    assert attach_gold(pool, labels).height == 0


def test_attach_gold_drops_polygons_without_labels() -> None:
    pool = make_pool()
    labels = pl.DataFrame(
        {"polygon_id": ["way/9"], "eunis_code": [[1101]], "eunis_shares": [[1.0]]},
    )
    assert attach_gold(pool, labels).height == 0


def test_add_cells_uses_h3_resolution_five() -> None:
    cells = add_cells(make_pool())["cell"].to_list()
    assert cells == [h3.latlng_to_cell(45.0, 5.0, 5)]


def test_select_keeps_translated_sentences_with_their_english_and_source() -> None:
    sentences = make_sentences().with_columns(
        pl.Series("text_en", ["e1", "e2", "e3", "e4"]),
        pl.Series("translation_language", [None, "fra_Latn", None, None]),
    )
    selected = select_sentences(sentences, LANDUSE, translation=NLLB)
    assert selected.select("id", "text", "source_text", "language").rows() == [
        ("nllb", "e2", "t2", "fra_Latn")
    ]


def test_select_keeps_original_sentences_without_source_columns() -> None:
    assert make_pool().columns == [
        "id",
        "text",
        "region",
        "lat",
        "lon",
        "polygon_id",
    ]
