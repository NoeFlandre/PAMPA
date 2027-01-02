import inspect
import io
import json
import sys
import typing
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fake_hub import serve
from huggingface_hub import HfApi
from pampa_common import harrier
from pampa_common.digest import sha256_text
from pampa_common.failures import CannotRunError
from pampa_common.vectors import vector_column

from pampa_corpus import embedding
from pampa_corpus.hub import Revision
from pampa_corpus.publish import themes


def test_pending_counts_the_work_left_and_done(bucket):
    bucket.data.update(
        {"work/embeddings/00001.parquet": b"", "results/embeddings/00000.parquet": b"", "plan.json": b""}
    )
    assert json.loads(embedding.pending(bucket)) == [
        {
            "key": "embed",
            "memory_gb": 16,
            "remaining": 1,
            "claimed": 0,
            "given_up": [],
            "fp16_ok": True,
            "done": 1,
        }
    ]


@pytest.mark.parametrize(
    ("given", "used"), [("float16", "float32"), ("bfloat16", "bfloat16"), (None, "bfloat16")]
)
def test_torch_dtype_avoids_float16(given, used):
    assert embedding.torch_dtype(given) == used


class FakeModel:
    """Records how it was built and called; returns one 2-d vector per text."""

    made: typing.ClassVar[list[Any]] = []

    def __init__(self, name, revision, device, model_kwargs):
        self.made.append((name, revision, device, model_kwargs))
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return np.ones((len(texts), 2), dtype=np.float32)


def test_encoder_loads_the_model_on_the_gpu_with_the_settings_of_embeddings(monkeypatch):

    FakeModel.made = []
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeModel))
    encode = embedding.encoder("bfloat16")
    assert FakeModel.made == [(harrier.MODEL, harrier.REVISION, "cuda", {"dtype": "bfloat16"})]
    model = inspect.getclosurevars(encode).nonlocals["model"]
    assert model.max_seq_length == 512
    assert encode(["a", "b"]).shape == (2, 2)
    assert model.calls == [
        (
            ["a", "b"],
            {
                "prompt": harrier.PROMPT,
                "batch_size": 256,
                "normalize_embeddings": True,
                "convert_to_numpy": True,
            },
        )
    ]


def test_work_runs_a_queue_worker_with_the_dispatchers_dtype(tmp_path, monkeypatch):
    made = []

    class Worker:
        def __init__(self, *args):
            made.append(args)

        def run(self):
            return 4

    monkeypatch.setattr(embedding, "encoder", lambda dtype: f"encode in {dtype}")
    monkeypatch.setattr(embedding, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(embedding.workqueue, "Worker", Worker)
    assert embedding.work(tmp_path, 3, 60.0, "float16") == 4
    ((bucket, transform, *rest),) = made
    assert (bucket, rest) == (f"bucket {embedding.BUCKET}", [tmp_path, 3, 60.0])
    assert (transform.func, transform.args) == (embedding.embed_shard, ("encode in float32",))


def test_the_new_vectors_read_back_as_themes_reads_embeddings(tmp_path):
    work = pl.DataFrame({"folder": ["embeddings"], "key": ["k"], "text": ["t"]})
    table = embedding.embed_shard(lambda texts: np.ones((1, 4), dtype=np.float32), work).drop(["folder"])
    pq.write_table(table.rename_columns(["text_sha256", "vector"]), tmp_path / "v.parquet")
    keys, vectors = themes.read_vectors(tmp_path / "v.parquet")
    assert keys.to_list() == ["k"]
    assert vectors.tolist() == [[1.0] * 4]


def _data():
    """a, b relevant and translated (b repeats a's text); c relevant English; d relevant by Gemma alone; e
    relevant by Gemma, LFM2.5 having failed; f failed by LFM2.5, no by Gemma."""
    return pl.LazyFrame(
        {
            "text": ["x", "x", "Hello", "z", "w", "v"],
            "text_en": ["X", "X", "Hello", "Z", "W", "V"],
            "region": ["austria", "portugal", "austria", "albania", "portugal", "austria"],
            "translation": ["nllb", "nllb", "original", "nllb", "nllb", "nllb"],
            "landuse": [True, True, True, False, False, False],
            "lfm_failed": [False, False, False, False, True, True],
            "gemma": ["no", "no", "no", "yes", "yes", "no"],
        }
    )


def test_needed_texts_are_the_distinct_relevant_texts_and_their_translations():
    needed = embedding.needed(_data())
    assert needed["embeddings"].sort("text").rows() == [
        (sha256_text("Hello"), "Hello"),
        (sha256_text("w"), "w"),
        (sha256_text("x"), "x"),
        (sha256_text("z"), "z"),
    ]
    assert needed["embeddings_en"]["text"].to_list() == ["X", "Z", "W"]
    assert needed["embeddings_en"]["key"].to_list() == [sha256_text(text) for text in ("X", "Z", "W")]


def test_the_home_of_a_text_is_that_of_its_relevant_rows():
    assert embedding.homes(_data(), "embeddings").rows() == [
        (sha256_text("x"), "several"),
        (sha256_text("z"), "albania"),
        (sha256_text("Hello"), "austria"),
        (sha256_text("w"), "portugal"),
    ]
    assert embedding.homes(_data(), "embeddings_en")["key"].to_list() == [sha256_text(t) for t in "XZW"]


def _vectors(path, keys, column="text_sha256", value=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({column: pa.array(keys, pa.large_string())})
    table = table.append_column("vector", vector_column(np.full((len(keys), 2), value, dtype=np.float32)))
    pq.write_table(table, path)
    return path


def test_embed_shard_keeps_each_texts_folder_and_key():
    work = pl.DataFrame({"folder": ["embeddings"], "key": ["k"], "text": ["t"]})
    table = embedding.embed_shard(lambda texts: np.ones((len(texts), 2), dtype=np.float32), work)
    assert table.column_names == ["folder", "key", "vector"]
    assert table.column("vector").type == pa.list_(pa.float16(), 2)


def _release(scratch, held=("x", "gone")):
    data = scratch / "release" / "data" / "wikipedia" / "fra_Latn"
    data.mkdir(parents=True)
    pl.DataFrame(
        {
            "id": ["1", "2"],
            "text": ["x", "y"],
            "text_en": ["X", "Y"],
            "region": ["austria", "portugal"],
            "translation": ["nllb", "nllb"],
            "label_lfm25": ["yes", "no"],
            "label_gemma4": ["no", "yes"],
        }
    ).write_parquet(data / "train-0.parquet")
    keys = [key if key == "gone" else sha256_text(key) for key in held]
    _vectors(scratch / "release" / "embeddings" / "train-00000-of-00001.parquet", keys)
    _vectors(
        scratch / "release" / "embeddings_en" / "train-00000-of-00001.parquet", ["old"], "text_en_sha256"
    )


def test_plan_queues_the_missing_texts_and_cleans_up(bucket, tmp_path, monkeypatch, steps):
    scratch, calls = tmp_path / "scratch", []
    monkeypatch.setattr(embedding.hub, "pull_request_revision", lambda repo, pr: Revision(f"{repo}#{pr}"))
    monkeypatch.setattr(embedding.hub, "snapshot", lambda *a: calls.append(a) or _release(scratch))
    summary = embedding.plan(4, scratch, bucket)
    assert calls == [
        (
            embedding.REPO,
            f"{embedding.REPO}#4",
            scratch / "release",
            [
                "data/*",
                "embeddings/*",
                "embeddings_en/*",
            ],
        )
    ]
    assert summary["embeddings"] == {
        "needed": 2,
        "new": 1,
    }
    assert summary["embeddings_en"]["new"] == 2
    assert bucket.calls == [
        ("create",),
        ("put", ["work/embeddings/00000.parquet"]),
        ("put", ["plan/embeddings.json"]),
        ("put", ["work/embeddings_en/00000.parquet"]),
        ("put", ["plan/embeddings_en.json"]),
    ]
    for folder, texts in [("embeddings", ["y"]), ("embeddings_en", ["X", "Y"])]:
        work = pl.read_parquet(io.BytesIO(bucket.data[f"work/{folder}/00000.parquet"]))
        assert work.rows() == [(folder, sha256_text(text), text) for text in texts]
    for folder in embedding.FOLDERS:
        assert bucket.data[f"plan/{folder}.json"] == json.dumps(summary[folder], indent=2).encode()
    assert not scratch.exists()
    assert embedding.plan(4, scratch, bucket) == summary
    assert len(calls) == 1  # the plans in the bucket are read, not made again
    assert {"folders of vectors planned: started, 2 to do"} <= steps()


def test_plan_queues_nothing_when_every_relevant_text_has_its_vector(bucket, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(embedding.hub, "pull_request_revision", lambda repo, pr: Revision(f"{repo}#{pr}"))
    monkeypatch.setattr(embedding.hub, "snapshot", lambda *a: _release(scratch, held=("x", "y")))
    summary = embedding.plan(4, scratch, bucket, ["embeddings"])["embeddings"]
    assert (summary["needed"], summary["new"]) == (2, 0)
    assert not bucket.files("work/")


def test_plan_of_one_folder_reads_and_queues_only_that_folder(bucket, tmp_path, monkeypatch):
    scratch, calls = tmp_path / "scratch", []
    monkeypatch.setattr(embedding.hub, "pull_request_revision", lambda repo, pr: Revision(f"{repo}#{pr}"))
    monkeypatch.setattr(embedding.hub, "snapshot", lambda *a: calls.append(a[3]) or _release(scratch))
    assert list(embedding.plan(4, scratch, bucket, ["embeddings"])) == ["embeddings"]
    assert list(embedding.plan(4, scratch, bucket, ["embeddings_en"])) == ["embeddings_en"]
    assert [patterns[-1] for patterns in calls] == ["embeddings/*", "embeddings_en/*"]
    assert {"plan/embeddings.json", "plan/embeddings_en.json"} <= bucket.data.keys()
    del bucket.data["plan/embeddings_en.json"]
    assert list(embedding.plan(4, scratch, bucket)) == ["embeddings", "embeddings_en"]  # one read, one made


OLD = [f"embeddings/train-0000{n}-of-00002.parquet" for n in range(2)]


@pytest.fixture
def pull(tmp_path, monkeypatch):
    """Pull request 1: the rows x (austria) and y (portugal), a vector for x and one no text needs."""
    _release(tmp_path / "hub", held=["gone"])
    release = tmp_path / "hub" / "release"
    (release / "embeddings/train-00000-of-00001.parquet").rename(release / OLD[0])
    _vectors(release / OLD[1], [sha256_text("x")])
    with serve(monkeypatch) as fake:
        files = {
            path.relative_to(release).as_posix(): path.read_bytes() for path in release.rglob("*.parquet")
        }
        fake.publish(embedding.REPO, files)
        HfApi().create_pull_request(embedding.REPO, title="v5.5", repo_type="dataset")
        yield fake


def _changed(fake):
    """The files the pull request adds or changes, and the names of those it deletes."""
    before, after = fake.files(embedding.REPO), fake.files(embedding.REPO, "refs/pr/1")
    return {name: data for name, data in after.items() if before.get(name) != data}, before.keys() - after


def _result(bucket, tmp_path, text, name="results/embeddings/00000.parquet"):
    work = pl.DataFrame({"folder": ["embeddings"], "key": [sha256_text(text)], "text": [text]})
    table = embedding.embed_shard(lambda texts: np.full((len(texts), 2), 2, dtype=np.float32), work)
    pq.write_table(table, tmp_path / "r.parquet")
    bucket.data[name] = (tmp_path / "r.parquet").read_bytes()


def test_fill_needs_every_shard_of_its_folders_embedded(bucket, tmp_path):
    bucket.data["work/embeddings/00000.parquet"] = b""
    with pytest.raises(
        CannotRunError, match=r"^embeddings: work shards are left, embedding is not finished"
    ) as e:
        embedding.fill(1, tmp_path, bucket)
    assert e.value.do == "Run embed-work until none is left."


def test_fill_writes_the_vectors_needed_by_region_old_and_new_in_one_commit(bucket, tmp_path, pull, capsys):
    bucket.data["work/embeddings_en/00000.parquet"] = b""  # the other folder can wait
    _result(bucket, tmp_path, "y")
    embedding.fill(1, tmp_path / "scratch", bucket, ["embeddings"])
    one = "embeddings/train-00000-of-00001.parquet"
    assert pull.messages(embedding.REPO) == ["embeddings: one vector per relevant text, sorted by region"]
    changed, deleted = _changed(pull)
    assert (list(changed), deleted) == ([one], set(OLD))
    found = pq.read_table(pa.BufferReader(changed[one]))
    assert found.column("text_sha256").to_pylist() == [sha256_text("x"), sha256_text("y")]
    assert found.column("region").to_pylist() == ["austria", "portugal"]
    assert found.column("vector").to_pylist() == [[1, 1], [2, 2]]
    assert not (tmp_path / "scratch").exists()
    said = capsys.readouterr().out
    for line in (
        "regions of the texts: started",
        "vector files whose keys are read: started, 2 to do",
        "old vector files read: started, 2 to do",
        "embeddings: 2 vectors in 1 files",
    ):
        assert f"Z {line}\n" in said


def test_fill_leaves_a_folder_that_holds_its_texts_in_order(bucket, tmp_path, pull, capsys):
    _result(bucket, tmp_path, "y")
    for _ in range(2):  # the second stands for a job started again after the commit
        embedding.fill(1, tmp_path / "scratch", bucket, ["embeddings"])
    assert len(pull.messages(embedding.REPO)) == 1
    assert "Z embeddings: nothing to change\n" in capsys.readouterr().out


def test_fill_writes_again_a_folder_whose_texts_changed_region(bucket, tmp_path, pull, monkeypatch):
    _result(bucket, tmp_path, "y")
    embedding.fill(1, tmp_path / "scratch", bucket, ["embeddings"])
    homes = embedding.homes

    def moved(data, folder):
        return homes(data, folder).with_columns(region=pl.lit("albania")).sort("key")

    monkeypatch.setattr(embedding, "homes", moved)
    embedding.fill(1, tmp_path / "scratch", bucket, ["embeddings"])
    [only] = _changed(pull)[0].values()
    assert pl.read_parquet(only, columns=["region"])["region"].to_list() == ["albania"] * 2


def test_fill_refuses_results_that_miss_texts(bucket, tmp_path, pull):
    with pytest.raises(RuntimeError, match=r"^1 of the 2 texts have no vector$"):
        embedding.fill(1, tmp_path / "scratch", bucket, ["embeddings"])
    assert pull.messages(embedding.REPO) == []


def test_keyed_texts_are_distinct_in_order_and_typed_even_when_none():
    texts = pl.LazyFrame({"text": ["b", None, "a", "b"]})
    assert embedding._keyed(texts).rows() == [(sha256_text("b"), "b"), (sha256_text("a"), "a")]
    many = [str(i) for i in range(500, 0, -1)]
    assert embedding._keyed(pl.LazyFrame({"text": many * 2}))["text"].to_list() == many
    none = embedding._keyed(pl.LazyFrame({"text": [None]}, schema={"text": pl.String}))
    assert none.schema == pl.Schema({"key": pl.String, "text": pl.String})


def test_work_shards_hold_a_shard_size_each_and_name_their_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "ROWS_PER_SHARD", 2)
    todo = pl.DataFrame({"key": ["a", "b", "c"], "text": ["A", "B", "C"]})
    for _ in range(2):  # a second plan writes over the first
        pairs = embedding._work_shards(todo, "embeddings", tmp_path)
    assert [name for _, name in pairs] == ["work/embeddings/00000.parquet", "work/embeddings/00001.parquet"]
    shards = [pl.read_parquet(local) for local, _ in pairs]
    assert [shard.columns for shard in shards] == [["folder", "key", "text"]] * 2
    assert [shard["key"].to_list() for shard in shards] == [["a", "b"], ["c"]]
