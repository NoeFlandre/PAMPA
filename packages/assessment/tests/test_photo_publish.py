"""A run's folder names, and a root cleanup that keeps photo folders."""

from pampa_assessment.publish.pools import legacy_deletions, sentences_folder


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


def test_legacy_cleanup_keeps_worldcover_folders() -> None:
    deleted = legacy_deletions(["worldcover/sentences/yes/lfm25/README.md"])
    assert deleted == []


def test_translated_and_matched_runs_name_their_folders() -> None:
    gemma = "gemma4-e4b-p2fb4856"
    assert sentences_folder("eunis", "translated", gemma) == ("eunis/sentences/translated/gemma4")
    lfm = "lfm25-dspark-p2fb4856"
    assert sentences_folder("worldcover", "matched", lfm) == ("worldcover/sentences/matched/lfm25")
    assert legacy_deletions(["eunis/sentences/matched/lfm25/README.md"]) == []
