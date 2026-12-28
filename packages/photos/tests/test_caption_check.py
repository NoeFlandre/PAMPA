"""A worker's captions and embeddings compared with the published ones."""

import polars as pl
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from pampa_common.hub import Revision

from pampa_photos import layout
from pampa_photos.caption import caption_check
from pampa_photos.g5k.models import PROFILES

ITEM = "flickr/shard-00001.parquet"
PACK = "flickr/shards-00000-00001.parquet"


def captions(**changes):
    """Two published captions, with some columns changed."""
    columns = {
        "platform": ["flickr", "flickr"],
        "photo_id": ["1", "2"],
        "caption": ["a field", "a lake"],
        "model": "m",
        "model_revision": "r",
        "prompt_sha256": "p",
        "temperature": 1.0,
        "image_budget": 280,
        "seed": [3, 4],
        "n_new_tokens": [10, 30],
        "finish_reason": "stop",
    }
    return pl.DataFrame({**columns, **changes})


def failed(marks):
    """What the marks that fail are about."""
    return [mark.what for mark in marks if not mark.passes]


def test_other_words_are_told_and_fail_nothing():
    marks = caption_check.compare_captions(captions(), captions(caption=["a field", "a pond"]))
    assert failed(marks) == []
    assert marks[-1].line == "NOTE: captions the same as published: 0.5000"


@pytest.mark.parametrize(
    ("changes", "what"),
    [
        ({"photo_id": ["1", "3"]}, "photos captioned"),
        ({"seed": [3, 5]}, "captions with the same model, prompt and seed"),
        ({"prompt_sha256": "q"}, "captions with the same model, prompt and seed"),
        ({"finish_reason": ["stop", "length"]}, "captions that end by themselves"),
        ({"caption": ["a field", " "]}, "captions that end by themselves"),
        ({"n_new_tokens": [10, 80]}, "mean length, shorter over longer"),
        ({"n_new_tokens": [10, 5]}, "mean length, shorter over longer"),
    ],
)
def test_each_thing_that_must_hold_fails_alone(changes, what):
    marks = caption_check.compare_captions(captions(), captions(**changes))
    assert failed(marks) == [what]


def vectors(ids, first):
    """One vector of two numbers per photo."""
    rows = pl.Series([[first, 1.0]] * len(ids), dtype=pl.Array(pl.Float32, 2))
    return pl.DataFrame({"platform": "flickr", "photo_id": ids, "vector": rows})


def test_vectors_must_all_be_there_and_close():
    before = vectors(["1", "2"], 0.0)
    assert failed(caption_check.compare_vectors(before, vectors(["2", "1"], 0.001))) == []
    assert failed(caption_check.compare_vectors(before, vectors(["1"], 0.0))) == ["captions embedded"]
    assert len(failed(caption_check.compare_vectors(before, vectors(["1", "2"], 1.0)))) == 2


@pytest.mark.parametrize(("item", "photos"), [(ITEM, ["2"]), (PACK, ["1", "2"])])
def test_the_published_rows_of_an_item_are_found_in_its_pack(tmp_path, item, photos):
    folder = PROFILES["gemma"].folder
    assert folder == f"captions/{layout.GEMMA}"
    fs = FakeHub(tmp_path)
    for number, name in enumerate((PACK, "flickr/shards-00002-00009.parquet")):
        path = tmp_path / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shards = [f"flickr/shard-0000{2 * number}.parquet", f"flickr/shard-0000{2 * number + 1}.parquet"]
        pq.write_table(captions(shard=shards).to_arrow(), path)
    found = caption_check.published(fs, fs, folder, item, Revision("v1"))
    assert found["photo_id"].to_list() == photos
