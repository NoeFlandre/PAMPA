from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from pampa_photos.curate import private
from pampa_photos.hub import PRIVATE_REPO

ARR = "All Rights Reserved"
FEATURES = {b"huggingface": b'{"info": {"features": {"image": {"_type": "Image"}}}}'}


def _image(data: bytes | None) -> dict[str, Any] | None:
    return None if data is None else {"bytes": data, "path": None}


def _shard(rows: list[tuple[str, str, bytes | None]]) -> pa.Table:
    """A data shard of (photo id, license, image bytes) rows, with the Hub's Image feature in its metadata."""
    table = pa.table(
        {
            "image": pa.array(
                [_image(data) for _, _, data in rows],
                pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
            ),
            "platform": ["flickr"] * len(rows),
            "photo_id": [photo for photo, _, _ in rows],
            "license": [name for _, name, _ in rows],
            "status": ["ok" if data else "http_404" for _, _, data in rows],
        }
    )
    return table.replace_schema_metadata(FEATURES)


def _images(table: pa.Table) -> list[bytes | None]:
    return [None if image is None else image["bytes"] for image in table["image"].to_pylist()]


def test_split_moves_the_closed_images_and_empties_them_in_the_public_table():
    table = _shard(
        [("1", ARR, b"a"), ("2", "CC BY 2.0", b"b"), ("3", "Do not reuse", b"c"), ("4", " ", None)]
    )
    parts = private.split(table)
    assert parts is not None
    public, closed = parts
    assert public["photo_id"].to_pylist() == ["1", "2", "3", "4"]
    assert _images(public) == [None, b"b", None, None]
    assert closed["photo_id"].to_pylist() == ["1", "3"]
    assert _images(closed) == [b"a", b"c"]
    assert public.schema.metadata == closed.schema.metadata == FEATURES
    assert public.schema == table.schema


def test_split_of_a_table_with_nothing_to_move_is_none():
    assert private.split(_shard([("1", "CC BY 2.0", b"a"), ("2", ARR, None)])) is None


def test_targets_are_the_data_shards_of_the_stored_closed_photos_each_once():
    index = pl.DataFrame(
        {
            "license": [ARR, ARR, "CC0", ARR, "Do not reuse", " "],
            "status": ["ok", "ok", "ok", "http_404", "ok", "ok"],
            "shard": [
                "flickr/shard-00002.parquet",
                "flickr/shard-00002.parquet",
                "flickr/shard-00003.parquet",
                "flickr/shard-00004.parquet",
                "wikimedia/shard-00001.parquet",
                "wildobs/shard-00007.parquet",
            ],
        }
    )
    assert private.targets(index) == [
        "data/flickr/shard-00002.parquet",
        "data/wikimedia/shard-00001.parquet",
        "data/wildobs/shard-00007.parquet",
    ]


def test_closed_rows_keeps_the_stored_closed_photos_of_an_index_part():
    index = pa.table(
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3"],
            "license": [ARR, "CC0", ARR],
            "status": ["ok", "ok", "http_410"],
            "shard": ["flickr/shard-00000.parquet"] * 3,
        }
    )
    assert private.closed_rows(index)["photo_id"].to_list() == ["1"]


def _hubs(tmp_path, files: dict[str, pa.Table]) -> tuple[FakeHub, FakeHub]:
    seeded = {}
    for path, table in files.items():
        local = tmp_path / "seed" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, local)
        seeded[path] = local
    public = FakeHub(tmp_path / "public", seeded)
    return public, FakeHub(tmp_path / "private", repo=PRIVATE_REPO)


def test_move_copies_the_closed_images_to_the_private_repo_before_emptying_them(tmp_path, steps):
    public, closed = _hubs(
        tmp_path,
        {
            "data/flickr/shard-00000.parquet": _shard([("1", ARR, b"a"), ("2", "CC BY 2.0", b"b")]),
            "data/flickr/shard-00001.parquet": _shard([("3", "CC0", b"c")]),
        },
    )
    order: list[str] = []
    public.create_commit = _recorded(public.create_commit, order, "public")
    closed.create_commit = _recorded(closed.create_commit, order, "private")
    paths = ["data/flickr/shard-00000.parquet", "data/flickr/shard-00001.parquet"]

    report = private.move(public, public, closed, paths, tmp_path / "work")

    assert report == {"moved": 1, "photos": 1, "skipped": 1}
    assert order == ["private", "public"]
    kept = pq.read_table(tmp_path / "public/data/flickr/shard-00000.parquet")
    assert _images(kept) == [None, b"b"]
    moved = pq.read_table(tmp_path / "private/data/flickr/shard-00000.parquet")
    assert moved["photo_id"].to_pylist() == ["1"]
    assert _images(moved) == [b"a"]
    assert not (tmp_path / "private/data/flickr/shard-00001.parquet").exists()
    assert not list((tmp_path / "work").rglob("*.parquet"))
    assert "files checked: started, 2 to do" in steps()


def _recorded(create_commit, order: list[str], name: str):
    def record(*args, **kwargs):
        order.append(name)
        return create_commit(*args, **kwargs)

    return record


def test_move_again_skips_the_files_already_moved(tmp_path):
    public, closed = _hubs(tmp_path, {"data/flickr/shard-00000.parquet": _shard([("1", ARR, b"a")])})
    paths = ["data/flickr/shard-00000.parquet"]
    private.move(public, public, closed, paths, tmp_path / "work")
    assert private.move(public, public, closed, paths, tmp_path / "work") == {
        "moved": 0,
        "photos": 0,
        "skipped": 1,
    }
    assert len(closed.uploads) == 1


def test_move_commits_once_the_private_files_reach_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(private, "COMMIT_BYTES", 1)
    public, closed = _hubs(
        tmp_path,
        {
            "data/flickr/shard-00000.parquet": _shard([("1", ARR, b"a")]),
            "data/flickr/shard-00001.parquet": _shard([("2", ARR, b"b")]),
        },
    )
    order: list[str] = []
    public.create_commit = _recorded(public.create_commit, order, "public")
    closed.create_commit = _recorded(closed.create_commit, order, "private")
    paths = ["data/flickr/shard-00000.parquet", "data/flickr/shard-00001.parquet"]
    private.move(public, public, closed, paths, tmp_path / "work")
    assert [path for path, _ in closed.uploads] == paths
    assert len({message for _, message in public.uploads}) == 1
    assert order == ["private", "public", "private", "public"]


def test_check_finds_the_closed_photos_missing_from_private_and_their_images_left_in_public(tmp_path, steps):
    public, closed = _hubs(
        tmp_path,
        {"data/flickr/shard-00000.parquet": _shard([("1", ARR, b"a"), ("2", ARR, b"b"), ("3", "CC0", b"c")])},
    )
    path = "data/flickr/shard-00000.parquet"
    assert private.check(public, closed, [path]) == {
        "private_photos": 0,
        "missing": 2,
        "unexpected": 0,
        "public_closed_images": 2,
    }
    private.move(public, public, closed, [path], tmp_path / "work")
    assert private.check(public, closed, [path]) == {
        "private_photos": 2,
        "missing": 0,
        "unexpected": 0,
        "public_closed_images": 0,
    }
    assert "files compared: started, 1 to do" in steps()


def test_paths_are_the_data_shards_of_the_closed_photos_across_every_index_part(tmp_path, steps):
    parts = {
        f"index/part-{number:05d}.parquet": pa.table(
            {
                "platform": ["flickr", "wikimedia"],
                "photo_id": [f"{number}a", f"{number}b"],
                "license": [ARR, "CC0"] if number % 2 else ["CC0", ARR],
                "status": ["ok", "ok"],
                "shard": [f"flickr/shard-{number:05d}.parquet", f"wikimedia/shard-{number:05d}.parquet"],
            }
        )
        for number in range(private.READ_BATCH + 1)
    }
    public, _ = _hubs(tmp_path, parts)

    paths = private._paths(public, public)

    assert paths == sorted(
        f"data/flickr/shard-{number:05d}.parquet"
        if number % 2
        else f"data/wikimedia/shard-{number:05d}.parquet"
        for number in range(private.READ_BATCH + 1)
    )
    assert "batches of index parts read: started, 2 to do" in steps()


def test_both_commits_of_a_move_say_why(tmp_path):
    path = "data/flickr/shard-00000.parquet"
    public, closed = _hubs(tmp_path, {path: _shard([("1", ARR, b"a")])})
    private.move(public, public, closed, [path], tmp_path / "work")
    assert public.uploads == closed.uploads == [(path, private.MESSAGE)]


def test_the_command_moves_the_files_of_its_part_and_says_how_many(tmp_path, monkeypatch, capsys):
    index = pa.table(
        {
            "platform": ["flickr", "flickr"],
            "photo_id": ["1", "2"],
            "license": [ARR, "CC0"],
            "status": ["ok", "ok"],
            "shard": ["flickr/shard-00000.parquet", "flickr/shard-00001.parquet"],
        }
    )
    public, _ = _hubs(tmp_path, {"index/part-00000.parquet": index})
    ran = []
    monkeypatch.setattr(private.hub, "connect", lambda: (public, public))
    monkeypatch.setattr(private, "job_work", lambda name: tmp_path / name)
    monkeypatch.setattr(private, "move", lambda *args: ran.append(args) or "report")
    private.main()
    assert ran == [(public, public, public, ["data/flickr/shard-00000.parquet"], tmp_path / "private")]
    said = capsys.readouterr().out
    assert "{'closed_photos': 1, 'by_platform': {'flickr': 1}}" in said
    assert "{'files': 1}" in said
