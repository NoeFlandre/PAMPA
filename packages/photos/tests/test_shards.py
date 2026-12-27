from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub

from pampa_photos import parts, shards


def test_parse_part_reads_k_over_n_and_refuses_the_rest():
    assert parts.parse_part("1/4") == parts.Part(1, 4)
    for bad in ["4/4", "-1/4", "x/4", "1/0", "1"]:
        with pytest.raises(ValueError, match="expected K/N"):
            parts.parse_part(bad)


def test_in_part_takes_the_shards_whose_number_is_k_modulo_n():
    assert [shards.in_part(f"shard-{n:05d}.parquet", (1, 3)) for n in range(4)] == [False, True, False, False]
    assert shards.in_part("shard-00007.parquet", (0, 1))


def test_todo_keeps_the_shards_of_the_part_that_have_no_output_yet_in_order():
    paths = ["data/a/shard-00000.parquet", "data/a/shard-00001.parquet", "data/a/shard-00002.parquet"]
    assert shards.todo(paths, {"shard-00002.parquet"}, (0, 2)) == ["data/a/shard-00000.parquet"]


def test_budget_left_without_a_deadline_is_always_true_and_past_a_deadline_it_is_false():
    assert shards.budget_left(None)
    assert not shards.budget_left(0.0)


def test_the_budget_of_a_share_ends_its_minutes_after_the_start(monkeypatch):
    monkeypatch.setattr(shards.time, "monotonic", lambda: 1000.0)
    assert shards.Share(budget_minutes=2).deadline() == 1120.0
    assert shards.WHOLE.deadline() is None


def test_run_shards_builds_each_pending_shard_of_the_part_and_commits_it(tmp_path, hub_root, write_table):

    for n in (1, 2, 3):
        write_table(hub_root / f"data/flickr/shard-{n:05d}.parquet", {"photo_id": [str(n)]})
    write_table(hub_root / "out/flickr/shard-00003.parquet", {"photo_id": ["3"]})
    fake = FakeHub(hub_root)
    built = []

    def build(path):
        built.append(path)
        return pa.table({"photo_id": [Path(path).stem]})

    count = shards.run_shards(
        fake,
        "flickr",
        shards.Step(listing="data/flickr/", out_folder="out", label="test", verb="built", commit_bytes=10**9),
        build,
        tmp_path / "w",
    )
    assert count == 2
    assert [p.rsplit("/", 1)[-1] for p in built] == ["shard-00001.parquet", "shard-00002.parquet"]
    assert pq.read_table(hub_root / "out/flickr/shard-00002.parquet").column("photo_id").to_pylist() == [
        "shard-00002"
    ]


def test_run_shards_counts_a_pack_as_done_and_never_builds_from_one(tmp_path, hub_root, write_table):

    for n in (1, 2, 3):
        write_table(hub_root / f"captions/m/flickr/shard-{n:05d}.parquet", {"photo_id": [str(n)]})
    write_table(hub_root / "captions/m/flickr/shards-00004-00005.parquet", {"photo_id": ["4", "5"]})
    write_table(hub_root / "out/flickr/shards-00001-00002.parquet", {"photo_id": ["1", "2"]})
    built = []

    def build(path):
        built.append(path)
        return pa.table({"photo_id": [Path(path).stem]})

    shards.run_shards(
        FakeHub(hub_root),
        "flickr",
        shards.Step(
            listing="captions/m/flickr/", out_folder="out", label="test", verb="built", commit_bytes=10**9
        ),
        build,
        tmp_path / "w",
    )
    assert built == ["captions/m/flickr/shard-00003.parquet"]
