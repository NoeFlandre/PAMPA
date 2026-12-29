"""The shared Hub reads and commits, against a fake Hub."""

import json
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
from pampa_common.hub import CommitOperationAdd, CommitOperationDelete, Hub, MovedError

from fake_hub import FakeHub, serve
from pampa_assessment import settings
from pampa_assessment.cli import hub_io


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHub]:
    """An empty fake Hub."""
    with serve(monkeypatch) as found:
        yield found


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

    def snapshot(_: Hub, repo: str, patterns: list[str], *, revision: str) -> Path:
        assert (repo, revision) == (settings.SOURCE_DATASET, settings.SOURCE_DATASET_REVISION)
        assert set(patterns) <= set(files)
        return tmp_path

    monkeypatch.setattr(Hub, "snapshot", snapshot)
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
    snapshot = Hub.snapshot

    def counted(hub: Hub, repo: str, patterns: list[str], *, revision: str) -> Path:
        asked.append((patterns, sum(path.exists() for path in downloads.values())))
        return snapshot(hub, repo, patterns, revision=revision)

    monkeypatch.setattr(Hub, "snapshot", counted)

    rows = hub_io.kept_rows(list(downloads), settings.SOURCE_DATASET_REVISION, "id", pl.Series(["b1", "a1"]))

    assert rows["id"].to_list() == ["a1", "b1"]
    assert asked == [(["data/a.parquet"], 2), (["data/b.parquet"], 1)]  # the first is gone by then


def test_summary_reader_prefers_the_uploaded_summary_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Hub, "download", pytest.fail)
    summary = {"model": "m", "model_revision": "r"}
    operations = [
        CommitOperationAdd("eunis/a/summary.json", json.dumps(summary).encode()),
        CommitOperationDelete("eunis/a/old.parquet"),
    ]

    assert hub_io.summary_reader(operations, "parent")("eunis/a") == summary


def test_summary_reader_reads_an_uploaded_summary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Hub, "download", pytest.fail)
    path = tmp_path / "summary.json"
    path.write_text('{"model": "m"}', encoding="utf-8")

    reader = hub_io.summary_reader([CommitOperationAdd("eunis/a/summary.json", str(path))], None)

    assert reader("eunis/a") == {"model": "m"}


def test_summary_reader_falls_back_to_the_summary_at_the_parent(fake: FakeHub) -> None:
    parent = fake.publish(settings.RESULTS_DATASET, {"eunis/b/summary.json": b'{"model": "hub"}'})
    fake.publish(settings.RESULTS_DATASET, {"eunis/b/summary.json": b'{"model": "later"}'})

    assert hub_io.summary_reader([], parent)("eunis/b") == {"model": "hub"}


def test_source_files_are_the_parquet_files_under_a_prefix(fake: FakeHub) -> None:
    files = {"data/a.parquet": b"", "data/notes.md": b"", "polygons/b.parquet": b""}
    revision = fake.publish(settings.SOURCE_DATASET, files)

    assert hub_io.source_files("data/", revision) == ["data/a.parquet"]


def test_the_head_of_a_pull_request_is_downloaded_and_named(fake: FakeHub, tmp_path: Path) -> None:
    main = fake.publish(settings.RESULTS_DATASET, {"README.md": b"main", "a.txt": b""})
    hub_io.commit_to_hub([CommitOperationAdd("b/README.md", b"pull request")], "Add b")

    assert hub_io.snapshot_head(tmp_path / "main", ["*README.md"]) == main
    assert [path.name for path in (tmp_path / "main").glob("*.*") if path.is_file()] == ["README.md"]
    assert hub_io.snapshot_head(tmp_path / "pr", ["*README.md"], "refs/pr/1") != main
    assert (tmp_path / "pr" / "b" / "README.md").read_bytes() == b"pull request"


NEWER = "newer"


@pytest.fixture
def shapes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Polygon shapes published at the pinned corpus revision and a newer one; returns the revisions read."""
    table = pl.DataFrame({"polygon_id": ["way/1", "way/2"], "geometry": [b"a", b"b"], "x": [1, 2]})
    read: list[str] = []

    def files(prefix: str, revision: str) -> list[str]:
        return [f"{prefix}part-0.parquet"] if revision in (settings.SOURCE_DATASET_REVISION, NEWER) else []

    def kept(names: list[str], revision: str, key: str, wanted: pl.Series) -> pl.DataFrame:
        assert names == ["polygons/shapes/part-0.parquet"]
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


def test_a_commit_opens_a_pull_request_or_joins_the_one_named(fake: FakeHub) -> None:
    fake.publish(settings.RESULTS_DATASET, {"README.md": b""})
    page = f"https://huggingface.co/datasets/{settings.RESULTS_DATASET}"

    assert hub_io.commit_to_hub([CommitOperationAdd("a.txt", b"a")], "Add a") == f"{page}/discussions/1"
    url = hub_io.commit_to_hub([CommitOperationAdd("b.txt", b"b")], "Add b", pr="refs/pr/1")
    assert url.startswith(f"{page}/commit/")
    assert hub_io.commit_to_hub([CommitOperationAdd("c.txt", b"c")], "Add c") == f"{page}/discussions/2"

    assert fake.files(settings.RESULTS_DATASET, "refs/pr/1").keys() == {"README.md", "a.txt", "b.txt"}
    assert fake.files(settings.RESULTS_DATASET).keys() == {"README.md"}


def test_a_commit_is_refused_when_the_dataset_moved(fake: FakeHub) -> None:
    parent = fake.publish(settings.RESULTS_DATASET, {"README.md": b""})
    fake.publish(settings.RESULTS_DATASET, {"README.md": b"later"})

    with pytest.raises(MovedError):
        hub_io.commit_to_hub([CommitOperationAdd("a.txt", b"a")], "Add a", parent=parent)
    assert fake.pulls(settings.RESULTS_DATASET) == []


def test_source_files_are_those_of_the_revision_asked(fake: FakeHub) -> None:
    first = fake.publish(settings.SOURCE_DATASET, {"data/a.parquet": b""})
    fake.publish(settings.SOURCE_DATASET, {"data/b.parquet": b""})

    assert hub_io.source_files("data/", first) == ["data/a.parquet"]


def test_polygon_shapes_are_read_at_the_revision_asked_when_it_has_them(shapes: list[str]) -> None:
    hub_io.polygon_shapes(pl.Series(["way/2"]), NEWER)

    assert shapes == [NEWER]


def _published_texts(monkeypatch: pytest.MonkeyPatch, texts: dict[str, list[str]]) -> list[str]:
    """Serve the ids of each folder of the source dataset; return the list of the files read."""
    read: list[str] = []

    def kept(names: list[str], revision: str, key: str, wanted: pl.Series) -> pl.DataFrame:
        assert (revision, key) == ("rev", "id")
        read.extend(names)
        ids = pl.Series("id", [text for name in names for text in texts[name]], dtype=pl.String)
        return pl.DataFrame({"id": ids}).filter(pl.col("id").is_in(wanted.implode()))

    monkeypatch.setattr(
        hub_io, "source_files", lambda prefix, revision: [f for f in texts if f.startswith(prefix)]
    )
    monkeypatch.setattr(hub_io, "kept_rows", kept)
    return read


FOLDERS = {
    "data/wikipedia/eng_Latn/a.parquet": ["w1", "w2"],
    "data/website/eng_Latn/a.parquet": ["s1"],
    "data/website/fra_Latn/a.parquet": ["s2"],
}


def test_the_source_of_a_text_is_the_folder_that_holds_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _published_texts(monkeypatch, FOLDERS)
    found = hub_io.text_sources(pl.Series(["w2", "s1", "s2"]), "rev")
    assert sorted(found.rows()) == [("s1", "website"), ("s2", "website"), ("w2", "wikipedia")]


def test_the_other_languages_are_read_only_for_the_texts_left(monkeypatch: pytest.MonkeyPatch) -> None:
    read = _published_texts(monkeypatch, FOLDERS)
    hub_io.text_sources(pl.Series(["w1", "s1"]), "rev")
    assert sorted(read) == sorted(name for name in FOLDERS if "/eng_Latn/" in name)


def test_a_text_without_a_source_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _published_texts(monkeypatch, FOLDERS)
    with pytest.raises(ValueError, match="found the source of 1 of 2 texts at corpus revision rev"):
        hub_io.text_sources(pl.Series(["w1", "lost"]), "rev")
