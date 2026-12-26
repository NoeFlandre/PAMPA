"""The shared Hub reads and the summary reader of commits, with the Hub calls replaced."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from pampa_assessment import hub, settings
from pampa_assessment.cli import hub_io


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Two source files, served by a stand-in for the Hub download."""
    files = {
        "data/a.parquet": pl.DataFrame({"id": ["a1", "a2"], "text": ["one", "two"], "x": [1, 2]}),
        "data/b.parquet": pl.DataFrame({"id": ["b1"], "text": ["three"], "x": [3]}),
    }
    paths = {}
    for name, frame in files.items():
        paths[name] = tmp_path / name
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(paths[name])

    def snapshot(repo: str, patterns: list[str], *, revision: str) -> Path:
        assert (repo, revision) == (settings.SOURCE_DATASET, settings.SOURCE_DATASET_REVISION)
        assert set(patterns) <= set(files)
        return tmp_path

    monkeypatch.setattr(hub, "snapshot", snapshot)
    return paths


def test_read_source_reads_the_columns_of_every_file_then_deletes_them(downloads: dict[str, Path]) -> None:
    table = hub_io.read_source(list(downloads), ["id", "text"])

    assert table.to_dict(as_series=False) == {"id": ["a1", "a2", "b1"], "text": ["one", "two", "three"]}
    assert not any(path.exists() for path in downloads.values())


def test_read_source_deletes_the_downloads_when_a_read_fails(downloads: dict[str, Path]) -> None:
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        hub_io.read_source(list(downloads), ["missing"])

    assert not any(path.exists() for path in downloads.values())


def test_kept_rows_returns_the_wanted_rows_of_every_file_then_deletes_them(
    downloads: dict[str, Path],
) -> None:
    wanted = pl.Series(["b1", "a2", "zz"])

    rows = hub_io.kept_rows(list(downloads), settings.SOURCE_DATASET_REVISION, "id", wanted)

    assert rows.to_dict(as_series=False) == {"id": ["a2", "b1"], "text": ["two", "three"], "x": [2, 3]}
    assert not any(path.exists() for path in downloads.values())


def test_kept_rows_never_holds_more_than_a_few_files_on_the_disk(
    downloads: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub_io, "FILES_AT_ONCE", 1)
    asked: list[tuple[list[str], int]] = []
    snapshot = hub.snapshot

    def counted(repo: str, patterns: list[str], *, revision: str) -> Path:
        asked.append((patterns, sum(path.exists() for path in downloads.values())))
        return snapshot(repo, patterns, revision=revision)

    monkeypatch.setattr(hub, "snapshot", counted)

    rows = hub_io.kept_rows(list(downloads), settings.SOURCE_DATASET_REVISION, "id", pl.Series(["b1", "a1"]))

    assert rows["id"].to_list() == ["a1", "b1"]
    assert asked == [(["data/a.parquet"], 2), (["data/b.parquet"], 1)]  # the first is gone by then


def test_summary_reader_prefers_the_uploaded_summary_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub, "download", pytest.fail)
    summary = {"model": "m", "model_revision": "r"}
    operations = [
        CommitOperationAdd("eunis/a/summary.json", json.dumps(summary).encode()),
        CommitOperationDelete("eunis/a/old.parquet"),
    ]

    assert hub_io.summary_reader(operations, "parent")("eunis/a") == summary


def test_summary_reader_reads_an_uploaded_summary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub, "download", pytest.fail)
    path = tmp_path / "summary.json"
    path.write_text('{"model": "m"}', encoding="utf-8")

    reader = hub_io.summary_reader([CommitOperationAdd("eunis/a/summary.json", str(path))], None)

    assert reader("eunis/a") == {"model": "m"}


def test_summary_reader_falls_back_to_the_summary_at_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "summary.json"
    path.write_text('{"model": "hub"}', encoding="utf-8")
    asked: list[tuple[str, str, str | None]] = []

    def download(repo: str, name: str, *, revision: str | None) -> Path:
        asked.append((repo, name, revision))
        return path

    monkeypatch.setattr(hub, "download", download)

    assert hub_io.summary_reader([], "parent")("eunis/b") == {"model": "hub"}
    assert asked == [(settings.RESULTS_DATASET, "eunis/b/summary.json", "parent")]


@pytest.fixture
def shapes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Polygon shapes published at the pinned corpus revision only; returns the revisions read."""
    table = pl.DataFrame({"polygon_id": ["way/1", "way/2"], "geometry": [b"a", b"b"], "x": [1, 2]})
    read: list[str] = []

    def files(prefix: str, revision: str) -> list[str]:
        return [f"{prefix}part-0.parquet"] if revision == settings.SOURCE_DATASET_REVISION else []

    def kept(_names: list[str], revision: str, key: str, wanted: pl.Series) -> pl.DataFrame:
        read.append(revision)
        return table.filter(pl.col(key).is_in(wanted.implode()))

    monkeypatch.setattr(hub_io, "source_files", files)
    monkeypatch.setattr(hub_io, "kept_rows", kept)
    return read


def test_polygon_shapes_fall_back_to_the_pinned_revision_when_one_has_none(shapes: list[str]) -> None:
    found = hub_io.polygon_shapes(pl.Series(["way/2"]), "older")

    assert found.to_dict(as_series=False) == {"polygon_id": ["way/2"], "geometry": [b"b"]}
    assert shapes == [settings.SOURCE_DATASET_REVISION]


def test_polygon_shapes_refuse_a_sample_with_missing_polygons(shapes: list[str]) -> None:
    with pytest.raises(ValueError, match="1 of 2 polygons"):
        hub_io.polygon_shapes(pl.Series(["way/1", "way/9"]), settings.SOURCE_DATASET_REVISION, complete=True)


@pytest.mark.parametrize(
    ("pr", "target", "url"),
    [
        (None, {"revision": None, "create_pr": True}, "https://hf.co/pr/9"),
        ("refs/pr/4", {"revision": "refs/pr/4", "create_pr": False}, "https://hf.co/commit/1"),
    ],
)
def test_a_commit_opens_a_pull_request_or_joins_the_one_named_and_never_goes_to_main(
    monkeypatch: pytest.MonkeyPatch, pr: str | None, target: dict[str, Any], url: str
) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    def create_commit(repo: str, **options: Any) -> SimpleNamespace:
        sent.append((repo, options))
        opened = "https://hf.co/pr/9" if options["create_pr"] else None
        return SimpleNamespace(pr_url=opened, commit_url="https://hf.co/commit/1")

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(hub_io, "HfApi", lambda token: SimpleNamespace(create_commit=create_commit))
    upload = CommitOperationAdd("a.txt", b"text")

    assert hub_io.commit_to_hub([upload], "Add a text", parent="abc", pr=pr) == url

    assert sent == [
        (
            settings.RESULTS_DATASET,
            {
                "repo_type": "dataset",
                "operations": [upload],
                "commit_message": "Add a text",
                "parent_commit": "abc",
                **target,
            },
        )
    ]
