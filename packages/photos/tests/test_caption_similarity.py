import numpy as np
import polars as pl
import pytest
from tables import caption_embeddings

from pampa_photos import layout
from pampa_photos.caption import caption_similarity
from pampa_photos.curate import shape


def test_similarity_is_the_cosine_of_the_two_embeddings_of_each_photo():
    gemma = caption_embeddings([("a", [1.0, 0.0]), ("b", [0.0, 2.0])])
    lfm = caption_embeddings([("b", [0.0, 1.0]), ("a", [1.0, 1.0])])
    found = caption_similarity.similarity(gemma, lfm).sort("photo_id")
    assert found.schema == pl.Schema(
        {"platform": pl.String, "photo_id": pl.String, **caption_similarity.COLUMNS}
    )
    assert found["photo_id"].to_list() == ["a", "b"]
    assert np.allclose(found["caption_similarity"].to_numpy(), [np.sqrt(0.5), 1.0], atol=1e-3)


def test_similarity_skips_a_photo_with_only_one_caption():
    gemma = caption_embeddings([("a", [1.0, 0.0]), ("only-gemma", [1.0, 0.0])])
    lfm = caption_embeddings([("a", [1.0, 0.0]), ("only-lfm", [1.0, 0.0])])
    assert caption_similarity.similarity(gemma, lfm)["photo_id"].to_list() == ["a"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("shards-00000-00009.parquet", ["shards-00000-00010.parquet"]),
        ("shards-00010-00019.parquet", ["shards-00000-00010.parquet", "shards-00011-00019.parquet"]),
        ("shards-00020-00029.parquet", []),
        ("shard-00004.parquet", ["shards-00000-00010.parquet"]),
    ],
)
def test_overlapping_keeps_the_files_whose_shard_range_meets_this_one(name, expected):
    others = ["shards-00000-00010.parquet", "shards-00011-00019.parquet"]
    assert caption_similarity.overlapping(name, others) == expected


def _write(root, model: str, name: str, frame: pl.DataFrame) -> None:
    folder = root / "caption_embeddings" / model / "flickr"
    folder.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(folder / name)


def test_read_pairs_the_files_of_the_two_models_even_when_they_pack_shards_differently(tmp_path, steps):
    _write(tmp_path, layout.GEMMA, "shards-00000-00001.parquet", caption_embeddings([("a", [1.0, 0.0])]))
    _write(tmp_path, layout.GEMMA, "shards-00002-00003.parquet", caption_embeddings([("b", [0.0, 1.0])]))
    _write(
        tmp_path,
        layout.LFM,
        "shards-00000-00002.parquet",
        caption_embeddings([("a", [1.0, 0.0]), ("b", [1.0, 0.0])]),
    )
    _write(tmp_path, layout.LFM, "shards-00003-00003.parquet", caption_embeddings([]))
    _write(
        tmp_path,
        layout.GEMMA,
        "shards-00004-00004.parquet",
        caption_embeddings([("no-lfm-file", [1.0, 0.0])]),
    )
    found = caption_similarity.read(tmp_path / "caption_embeddings").sort("photo_id")
    assert found["photo_id"].to_list() == ["a", "b"]
    assert np.allclose(found["caption_similarity"].to_numpy(), [1.0, 0.0], atol=1e-3)
    assert "caption files compared: started" in steps()


def test_read_is_empty_without_files(tmp_path):
    found = caption_similarity.read(tmp_path / "caption_embeddings")
    assert found.is_empty()
    assert found.schema == pl.Schema(
        {"platform": pl.String, "photo_id": pl.String, **caption_similarity.COLUMNS}
    )


def test_the_flags_table_holds_the_similarity_and_with_found_fills_it():
    measured = pl.DataFrame(
        [
            ("flickr", "a", "data/flickr/shard-00000.parquet"),
            ("flickr", "b", "data/flickr/shard-00000.parquet"),
        ],
        schema=["platform", "photo_id", "shard"],
        orient="row",
    )
    found = caption_similarity.similarity(
        caption_embeddings([("a", [1.0, 0.0])]), caption_embeddings([("a", [1.0, 0.0])])
    )
    once = shape.with_found(shape.unset(measured), found)
    assert shape.with_found(once, found).equals(once)
    assert once.schema == shape.FLAGS_SCHEMA
    assert once["caption_similarity"].to_list()[1] is None
    assert once["caption_similarity"].to_list()[0] == pytest.approx(1.0, abs=1e-3)


def test_both_caption_folders_are_downloaded_at_one_revision(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(caption_similarity.hub, "head", lambda: "refs/pr/4")
    monkeypatch.setattr(
        caption_similarity.hub, "download_folders", lambda *args: asked.append(args) or tmp_path
    )
    monkeypatch.setattr(caption_similarity, "read", lambda folder: folder)
    assert caption_similarity.compute(tmp_path) == tmp_path / caption_similarity.FOLDER
    [(_, into, revision)] = asked
    assert (into, revision) == (tmp_path / "caption-similarity-hub", "refs/pr/4")
