from typing import override

import pyarrow.parquet as pq
from fakes import FakeHub
from hypothesis import given
from hypothesis import strategies as st
from tables import manifest

from pampa_photos import schema
from pampa_photos.download import Fetched
from pampa_photos.fetch import photos
from pampa_photos.hub import CommitBuffer
from pampa_photos.schema import Link


def _result(status="ok", content: bytes | None = b"IMG", ext: str | None = "jpg") -> Fetched:
    return {
        "platform": "flickr",
        "photo_id": "1",
        "status": status,
        "url": "https://x/1.jpg",
        "fetch_url": "https://x/1.jpg",
        "lat": 1.0,
        "lon": 2.0,
        "captured_at": "2020-01-01",
        "license": "CC BY 2.0",
        "country": "Peru",
        "continent": "south-america",
        "content": content,
        "ext": ext,
    }


def _row(platform: str, photo_id: str) -> Link:
    return {
        "platform": platform,
        "photo_id": photo_id,
        "url": f"https://i/{photo_id}.jpg",
        "lat": 0.0,
        "lon": 0.0,
        "captured_at": "",
        "license": "CC BY 2.0",
        "country": "",
        "continent": "",
    }


def _fake_download(item, tmp_dir):
    if item["photo_id"] == "bad":
        return {**item, "status": "http_404", "content": None, "ext": None}
    return {**item, "status": "ok", "content": b"DATA" * 10, "ext": "jpg"}


def test_pending_skips_stored_photos():
    rows = [_row("flickr", "1"), _row("flickr", "2")]
    assert photos.pending(rows, {("flickr", "1")}) == rows[1:]


def test_to_row_stores_bytes_and_path_when_ok():
    row = photos.to_row(_result())
    assert row["image"] == {"bytes": b"IMG", "path": "flickr__1.jpg"}
    assert row["bytes"] == 3
    assert row["status"] == "ok"
    assert row["country"] == "Peru"


def test_to_row_for_a_failure_has_no_image_and_zero_bytes():
    row = photos.to_row(_result(status="http_404", content=None, ext=None))
    assert row["image"] is None
    assert row["bytes"] == 0
    assert row["status"] == "http_404"


def test_to_row_keeps_every_other_attribute():
    result = _result()
    row = photos.to_row(result)
    others = set(row) - {"image", "bytes"}
    assert {name: value for name, value in row.items() if name in others} == {
        name: value for name, value in result.items() if name in others
    }


def test_the_type_of_a_row_has_the_columns_of_the_shards():
    assert set(schema.PhotoRow.__annotations__) == set(schema.COLUMNS)


def test_write_shard_round_trips_with_the_image_feature(tmp_path):
    path = tmp_path / "shard-00000.parquet"
    photos.write_shard(
        [photos.to_row(_result()), photos.to_row(_result(status="http_404", content=None, ext=None))], path
    )
    table = pq.read_table(path)
    assert table.num_rows == 2
    assert table.column("status").to_pylist() == ["ok", "http_404"]
    assert table.column("image").to_pylist()[0] == {"bytes": b"IMG", "path": "flickr__1.jpg"}
    assert b"huggingface" in table.schema.metadata


def test_cut_shards_closes_at_the_budget_and_keeps_the_rest():
    results = [_result(content=b"x" * n) for n in (30, 30, 30, 10)]
    shards, rest = photos.cut_shards(results, budget=60)
    assert [len(s) for s in shards] == [2]
    assert [len(r["content"] or b"") for r in rest] == [30, 10]


def test_cut_shards_with_nothing_complete_keeps_everything():
    results = [_result(content=b"x" * 5)]
    assert photos.cut_shards(results, budget=100) == ([], results)


def test_run_source_stores_all_rows_in_shards_under_the_budget(tmp_path, monkeypatch, hub_root, steps):
    monkeypatch.setattr(photos, "CHUNK_ROWS", 2)
    monkeypatch.setattr(photos, "SHARD_IMAGE_BYTES", 40)
    rows = [_row("flickr", str(i)) for i in range(5)]

    def download(item, tmp_dir):
        return {**item, "status": "ok", "content": b"x" * 10, "ext": "jpg"}

    hub = FakeHub(hub_root)
    count = photos.run_source(
        "flickr",
        rows,
        first_shard=3,
        workers=2,
        work=tmp_path,
        download=download,
        publish=CommitBuffer(hub, "flickr"),
    )
    assert count == 2
    assert [p for p, _ in hub.uploads] == [
        "data/flickr/shard-00003.parquet",
        "data/flickr/shard-00004.parquet",
    ]
    assert pq.read_table(hub_root / "data/flickr/shard-00003.parquet").num_rows == 4
    assert pq.read_table(hub_root / "data/flickr/shard-00004.parquet").num_rows == 1
    assert list((tmp_path / "shards" / "flickr").iterdir()) == []
    assert not (tmp_path / "tmp" / "flickr").exists()
    assert "chunks of 2 photos fetched: started, 3 to do" in steps()


def test_run_source_keeps_failures_in_the_shard_without_image(tmp_path, hub_root):
    rows = [_row("flickr", "1"), _row("flickr", "bad")]
    hub = FakeHub(hub_root)
    photos.run_source(
        "flickr",
        rows,
        first_shard=0,
        workers=1,
        work=tmp_path,
        download=_fake_download,
        publish=CommitBuffer(hub, "flickr"),
    )
    table = pq.read_table(hub_root / "data/flickr/shard-00000.parquet")
    assert table.column("status").to_pylist() == ["ok", "http_404"]
    assert table.column("image").to_pylist()[1] is None


def test_run_source_without_rows_writes_nothing(tmp_path, hub_root):
    hub = FakeHub(hub_root)
    count = photos.run_source(
        "flickr",
        [],
        first_shard=0,
        workers=1,
        work=tmp_path,
        download=_fake_download,
        publish=CommitBuffer(hub, "flickr"),
    )
    assert count == 0
    assert hub.uploads == []


def test_main_fetches_only_what_is_missing(tmp_path, monkeypatch, hub_root):
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    manifest(tmp_path, ["flickr", "flickr", "kartaview"], ["1", "2", "3"])
    hub = FakeHub(hub_root)
    monkeypatch.setattr("pampa_photos.hub.connect", lambda: (hub, hub))
    monkeypatch.setattr(photos.hub, "stored_photos", lambda api, fs, source: ({("flickr", "1")}, []))
    seen = []

    def download(item, tmp_dir):
        seen.append(item["photo_id"])
        return _fake_download(item, tmp_dir)

    monkeypatch.setattr(photos, "download_one", download)
    photos.main(source="flickr", workers=2)
    assert seen == ["2"]
    assert hub.uploads == [("data/flickr/shard-00000.parquet", "flickr: new shards")]


def test_main_reads_the_manifest_in_slices_and_numbers_the_shards_across_them(
    tmp_path, monkeypatch, hub_root
):
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(photos, "MANIFEST_SLICE_ROWS", 2)
    manifest(tmp_path, ["flickr", "flickr", "flickr"], ["1", "2", "3"])
    hub = FakeHub(hub_root)
    monkeypatch.setattr("pampa_photos.hub.connect", lambda: (hub, hub))
    monkeypatch.setattr(photos.hub, "stored_photos", lambda api, fs, source: ({("flickr", "1")}, []))
    seen = []

    def download(item, tmp_dir):
        seen.append(item["photo_id"])
        return _fake_download(item, tmp_dir)

    monkeypatch.setattr(photos, "download_one", download)
    photos.main(source="flickr", workers=2)
    assert seen == ["2", "3"]
    assert [path for path, _ in hub.uploads] == [
        "data/flickr/shard-00000.parquet",
        "data/flickr/shard-00001.parquet",
    ]


class _RecordingBuffer(CommitBuffer):
    """A CommitBuffer that records when each shard is staged, to order it against the downloads."""

    def __init__(self, hub, events):
        super().__init__(hub, "recording")
        self.events = events

    @override
    def add(self, local, repo_path):
        self.events.append(("staged", repo_path))
        super().add(local, repo_path)


def test_run_source_stages_each_shard_as_soon_as_it_is_full(tmp_path, monkeypatch, hub_root):
    monkeypatch.setattr(photos, "CHUNK_ROWS", 2)
    monkeypatch.setattr(photos, "SHARD_IMAGE_BYTES", 10)
    events = []

    def download(item, tmp_dir):
        events.append(("downloaded", item["photo_id"]))
        return {**item, "status": "ok", "content": b"x" * 10, "ext": "jpg"}

    rows = [_row("flickr", str(i)) for i in range(4)]
    publish = _RecordingBuffer(FakeHub(hub_root), events)
    assert (
        photos.run_source(
            "flickr", rows, first_shard=0, workers=1, work=tmp_path, download=download, publish=publish
        )
        == 4
    )
    assert events.index(("staged", "data/flickr/shard-00000.parquet")) < events.index(("downloaded", "3"))


def test_cut_shards_keeps_each_shard_within_the_budget_unless_one_result_is_bigger():
    results = [_result(content=b"x" * n) for n in (50, 30, 30, 20)]
    shards, rest = photos.cut_shards(results, budget=60)
    assert [[len(r["content"] or b"") for r in shard] for shard in shards] == [[50], [30, 30]]
    assert [len(r["content"] or b"") for r in rest] == [20]


@given(
    st.lists(st.integers(min_value=0, max_value=100), max_size=40), st.integers(min_value=1, max_value=150)
)
def test_cut_shards_keeps_every_result_in_order(sizes, budget):
    results = [_result(content=b"x" * n) for n in sizes]
    shards, rest = photos.cut_shards(results, budget)
    assert [r for shard in shards for r in shard] + rest == results


def test_fetch_rows_download_the_source_link_as_it_is(tmp_path):
    items = photos._fetch_chunk([_row("flickr", "1")], tmp_path, 1, _fake_download)
    assert items[0]["fetch_url"] == "https://i/1.jpg"
