import io
from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from pampa_assessment import settings
from pampa_assessment.configs import (
    TAGS,
    folder,
    kind,
    listing,
    method_tables,
    tagged,
    tagged_operations,
)
from pampa_assessment.embedding import MODEL_ID as EMBEDDING_MODEL
from pampa_assessment.embedding import MODEL_REVISION as EMBEDDING_REVISION


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("eunis/sentences/yes/lfm25/llm/predictions.parquet", "llm_predictions"),
        ("eunis/sentences/translated/gemma4/llm/predictions.parquet", "translated_predictions"),
        ("worldcover/photos/gemma4/llm/predictions.parquet", "llm_predictions"),
        ("eunis/sentences/no/lfm25/knn/neighbours.parquet", "knn_neighbours"),
        ("eunis/sentences/matched/lfm25/knn_places/metrics.parquet", "places_metrics"),
        ("eunis/photos/lfm3_vl/knn/regions.parquet", "knn_regions"),
        ("worldcover/sentences/translated/lfm25/knn/languages.parquet", "languages_knn"),
        ("eunis/sentences/yes/lfm25/location/gap.parquet", None),
        ("eunis/sentences/yes/lfm25/analyses/balanced/metrics.parquet", None),
        ("eunis/sentences/yes/lfm25/summary.json", None),
        ("quality/summary.parquet", None),
        ("eunis/sentences/maybe/lfm/predictions.parquet", None),
    ],
)
def test_kind_is_the_config_of_a_folder_table(path: str, expected: str | None) -> None:
    assert kind(path) == expected


SUMMARY = {
    "labelling_round": "gemma4-e4b-p2fb4856",
    "captioner": "lfm3_vl",
    "source_revision": "2d89d7c40c3fc7f87b4d34f94eeb172a7182a49e",
    "model": "Qwen/Qwen3.5-9B",
    "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}


def test_tagged_leads_with_the_inputs_of_its_folder_and_keeps_the_table() -> None:
    frame = pl.DataFrame({"id": ["a", "b"], "k": [1, 2]})
    path = "worldcover/sentences/no/gemma4/knn/metrics.parquet"
    rows = tagged(frame, path, SUMMARY)
    assert rows.columns == [*TAGS, "id", "k"]
    assert rows.row(0, named=True) == {
        "task": "worldcover",
        "unit": "sentences",
        "pool": "no",
        "labelling_round": "gemma4-e4b-p2fb4856",
        "captioner": None,
        "source_dataset": settings.SOURCE_DATASET,
        "source_revision": "2d89d7c40c3fc7f87b4d34f94eeb172a7182a49e",
        "model": "microsoft/harrier-oss-v1-0.6b",  # nearest neighbours answer by the embedding model
        "model_revision": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
        "id": "a",
        "k": 1,
    }
    assert rows.drop(TAGS).equals(frame)
    assert tagged(rows, path, SUMMARY).equals(rows)


def test_tagged_photo_tables_name_their_captioner_and_a_photo_revision_that_exists() -> None:
    summary = {**SUMMARY, "source_revision": "67fb36de102a1f0c49e1a011dafeb5fde3a30795"}
    rows = tagged(pl.DataFrame({"id": ["a"]}), "eunis/photos/lfm3_vl/llm/metrics.parquet", summary)
    assert rows.schema["pool"] == pl.String
    assert rows.row(0, named=True) | {"model": "", "model_revision": ""} == {
        "task": "eunis",
        "unit": "photos",
        "pool": None,
        "labelling_round": None,
        "captioner": "lfm3_vl",
        "source_dataset": settings.PHOTO_DATASET,
        "source_revision": settings.PHOTO_DATASET_REVISION,
        "model": "",
        "model_revision": "",
        "id": "a",
    }


def test_tagged_tables_name_the_model_that_answers_by_method() -> None:
    frame = pl.DataFrame({"id": ["a"]})

    def model(table: str) -> tuple[object, object]:
        row = tagged(frame, f"eunis/sentences/yes/lfm25/{table}", SUMMARY).row(0, named=True)
        return row["model"], row["model_revision"]

    assert model("llm/predictions.parquet") == (SUMMARY["model"], SUMMARY["model_revision"])
    assert model("knn_places/metrics.parquet") == (EMBEDDING_MODEL, EMBEDDING_REVISION)


def test_tagged_keeps_a_table_no_config_lists() -> None:
    frame = pl.DataFrame({"pool": ["x"]})
    assert tagged(frame, "eunis/sentences/yes/lfm25/analyses/balanced/metrics.parquet", SUMMARY) is frame
    assert tagged(frame, "legend.parquet", SUMMARY) is frame


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("eunis/sentences/yes/lfm25/knn/metrics.parquet", "eunis/sentences/yes/lfm25"),
        ("eunis/photos/gemma4/llm/predictions.parquet", "eunis/photos/gemma4"),
        ("eunis/sentences/yes/lfm25/location/gap.parquet", None),
    ],
)
def test_folder_of_a_listed_table(path: str, expected: str | None) -> None:
    assert folder(path) == expected


def test_listing_gives_results_then_the_answers_and_results_is_the_default() -> None:
    paths = [
        "eunis/sentences/yes/lfm25/llm/metrics.parquet",
        "eunis/sentences/yes/lfm25/knn/predictions.parquet",
        "eunis/photos/gemma4/llm/predictions.parquet",
        "eunis/sentences/yes/lfm25/llm/predictions.parquet",
        "eunis/sentences/translated/lfm25/llm/predictions.parquet",
        "eunis/sentences/yes/lfm25/location/gap.parquet",
        "results/metrics.parquet",
        "README.md",
    ]
    assert listing(paths) == (
        "- config_name: results\n"
        "  data_files:\n"
        "  - results/metrics.parquet\n"
        "  default: true\n"
        "- config_name: llm_predictions\n"
        "  data_files:\n"
        "  - eunis/photos/gemma4/llm/predictions.parquet\n"
        "  - eunis/sentences/yes/lfm25/llm/predictions.parquet\n"
        "- config_name: knn_predictions\n"
        "  data_files:\n"
        "  - eunis/sentences/yes/lfm25/knn/predictions.parquet\n"
    )


def test_listing_without_results_makes_the_answers_the_default() -> None:
    assert listing(["eunis/photos/gemma4/llm/predictions.parquet"]).endswith("  default: true\n")


def test_listing_without_listed_tables_is_empty() -> None:
    assert listing(["README.md", "eunis/sentences/translated/lfm25/llm/predictions.parquet"]) == ""


def test_tagged_operations_tag_the_uploads_of_listed_tables_only(tmp_path: Path) -> None:
    table = tmp_path / "metrics.parquet"
    pl.DataFrame({"k": [1]}).write_parquet(table)
    asked: list[str] = []

    def summary_of(where: str) -> dict[str, str]:
        asked.append(where)
        return SUMMARY

    readme = CommitOperationAdd("README.md", b"card")
    gone = CommitOperationDelete("old.parquet")
    other = CommitOperationAdd("eunis/sentences/yes/lfm25/analyses/balanced/metrics.parquet", str(table))
    listed = CommitOperationAdd("eunis/sentences/yes/lfm25/llm/metrics.parquet", str(table))
    out = tagged_operations([readme, gone, other, listed], summary_of)
    assert out[:2] == [readme, gone]
    assert isinstance(out[2], CommitOperationAdd)
    assert isinstance(out[2].path_or_fileobj, bytes)
    assert pl.read_parquet(io.BytesIO(out[2].path_or_fileobj)).columns == ["k"]  # not listed: not tagged
    assert asked == ["eunis/sentences/yes/lfm25"]
    assert isinstance(out[3], CommitOperationAdd)
    assert out[3].path_in_repo == listed.path_in_repo
    assert isinstance(out[3].path_or_fileobj, bytes)
    rows = pl.read_parquet(io.BytesIO(out[3].path_or_fileobj))
    assert rows.columns == [*TAGS, "k"]


def test_every_table_upload_names_the_code_commit_in_its_footer(tmp_path: Path) -> None:
    table = tmp_path / "rerun.parquet"
    pl.DataFrame({"k": [1]}).write_parquet(table)
    other = CommitOperationAdd("eunis/sentences/yes/lfm25/analyses/balanced/metrics.parquet", str(table))
    listed = CommitOperationAdd("eunis/sentences/yes/lfm25/llm/metrics.parquet", str(table))
    for upload in tagged_operations([other, listed], lambda _: SUMMARY):
        assert isinstance(upload, CommitOperationAdd)
        assert isinstance(upload.path_or_fileobj, bytes)
        assert pl.read_parquet_metadata(io.BytesIO(upload.path_or_fileobj))["code_commit"] == "0123abc"


def test_uploads_other_than_tables_are_kept_as_they_are() -> None:
    card = CommitOperationAdd("README.md", b"card")
    figure = CommitOperationAdd("eunis/sentences/yes/lfm25/worldmap.png", b"png")
    assert tagged_operations([card, figure], lambda _: SUMMARY) == [card, figure]


def test_method_tables_are_the_folder_tables_outside_llm() -> None:
    pool = "eunis/sentences/yes/lfm25"
    paths = [
        f"{pool}/llm/predictions.parquet",
        f"{pool}/knn/predictions.parquet",
        f"{pool}/knn_places/metrics.parquet",
        f"{pool}/location/gap.parquet",  # no config lists it: not tagged
        "results/metrics.parquet",
    ]
    assert method_tables(paths) == [
        f"{pool}/knn/predictions.parquet",
        f"{pool}/knn_places/metrics.parquet",
    ]
