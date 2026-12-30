import inspect
import io
import json
import os
import shutil
import sys
import typing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pampa_common import harrier
from pampa_common.digest import sha256_text
from pampa_common.failures import CannotRunError
from pampa_common.layout import read_provenance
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


def _vectors(path, keys, column="text_sha256"):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({column: pa.array(keys, pa.large_string())})
    table = table.append_column("vector", vector_column(np.ones((len(keys), 2), dtype=np.float32)))
    pq.write_table(table, path)
    return path


def test_orphans_are_the_vectors_no_needed_text_has_with_their_file(tmp_path):
    files = [_vectors(tmp_path / "a.parquet", ["k1", "k2"]), _vectors(tmp_path / "b.parquet", ["k3"])]
    needed = pl.DataFrame({"key": ["k1", "k3", "k4"]})
    orphans = embedding.orphans(files, "text_sha256", needed)
    assert orphans.rows() == [("a.parquet", "k2")]


def test_embed_shard_keeps_each_texts_folder_and_key():
    work = pl.DataFrame({"folder": ["embeddings"], "key": ["k"], "text": ["t"]})
    table = embedding.embed_shard(lambda texts: np.ones((len(texts), 2), dtype=np.float32), work)
    assert table.column_names == ["folder", "key", "vector"]
    assert table.column("vector").type == pa.list_(pa.float16(), 2)


def _release(scratch, held=("x", "gone")):
    data = scratch / "release" / "data" / "wikipedia" / "fra_Latn"
    data.mkdir(parents=True)
    pl.DataFrame(
        {"id": ["1", "2"], "text": ["x", "y"], "text_en": ["X", "Y"], "translation": ["nllb", "nllb"]}
    ).write_parquet(data / "train-0.parquet")
    labels = scratch / "release" / embedding.attach.folder(embedding.attach.CURRENT)
    labels.mkdir(parents=True)
    pl.DataFrame({"id": ["1", "2"], "decision": ["yes", "no"]}).write_parquet(labels / "decisions.parquet")
    gemma = scratch / "release" / embedding.attach.folder(embedding.attach.GEMMA)
    gemma.mkdir(parents=True)
    pl.DataFrame({"id": ["1", "2"], "decision": ["no", "yes"]}).write_parquet(gemma / "decisions.parquet")
    keys = [key if key == "gone" else sha256_text(key) for key in held]
    _vectors(scratch / "release" / "embeddings" / "train-00000-of-00001.parquet", keys)
    _vectors(
        scratch / "release" / "embeddings_en" / "train-00000-of-00001.parquet", ["old"], "text_en_sha256"
    )


def test_plan_queues_the_missing_texts_records_the_orphans_and_cleans_up(
    bucket, tmp_path, monkeypatch, steps
):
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
                f"{embedding.attach.folder(embedding.attach.CURRENT)}/decisions.parquet",
                f"{embedding.attach.folder(embedding.attach.GEMMA)}/decisions.parquet",
                "embeddings/*",
                "embeddings_en/*",
            ],
        )
    ]
    assert summary["embeddings"] == {
        "needed": 2,
        "new": 1,
        "orphans": 1,
        "files": ["embeddings/train-00000-of-00001.parquet"],
    }
    assert summary["embeddings_en"]["new"] == 2
    assert bucket.calls == [
        ("create",),
        ("put", ["work/embeddings/00000.parquet"]),
        ("put", ["orphans/embeddings.parquet"]),
        ("put", ["plan/embeddings.json"]),
        ("put", ["work/embeddings_en/00000.parquet"]),
        ("put", ["orphans/embeddings_en.parquet"]),
        ("put", ["plan/embeddings_en.json"]),
    ]
    for folder, texts in [("embeddings", ["y"]), ("embeddings_en", ["X", "Y"])]:
        work = pl.read_parquet(io.BytesIO(bucket.data[f"work/{folder}/00000.parquet"]))
        assert work.rows() == [(folder, sha256_text(text), text) for text in texts]
    for folder, key in [("embeddings", "gone"), ("embeddings_en", "old")]:
        orphans = pl.read_parquet(io.BytesIO(bucket.data[f"orphans/{folder}.parquet"]))
        assert orphans.rows() == [(f"{folder}/train-00000-of-00001.parquet", key)]
        assert orphans.columns == ["file", "key"]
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
    assert (summary["needed"], summary["new"], summary["orphans"]) == (2, 0, 0)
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


def _plan_files(bucket, tmp_path, summary, dropped, results):
    for folder, part in summary.items():
        bucket.data[f"plan/{folder}.json"] = json.dumps(part).encode()
        rows = [(file, key) for in_folder, file, key in dropped if in_folder == folder]
        orphans = tmp_path / f"o-{folder}.parquet"
        pl.DataFrame(rows, schema={"file": pl.String, "key": pl.String}, orient="row").write_parquet(orphans)
        bucket.data[f"orphans/{folder}.parquet"] = orphans.read_bytes()
    for i, (folder, keys) in enumerate(results):
        table = pa.table({"folder": [folder] * len(keys), "key": keys})
        table = table.append_column("vector", vector_column(np.ones((len(keys), 2), dtype=np.float32)))
        pq.write_table(table, tmp_path / f"r{i}.parquet")
        bucket.data[f"results/{folder}/{i:05d}.parquet"] = (tmp_path / f"r{i}.parquet").read_bytes()


def _summary(new, orphans, needed, files):
    return {"needed": needed, "new": new, "orphans": orphans, "files": files}


def test_fill_needs_every_shard_of_its_folders_embedded(bucket, tmp_path):
    bucket.data["work/embeddings/00000.parquet"] = b""
    with pytest.raises(
        CannotRunError, match=r"^embeddings: work shards are left, embedding is not finished"
    ) as e:
        embedding.fill(1, tmp_path, bucket)
    assert e.value.do == "Run embed-work until none is left."


def test_fill_of_one_folder_leaves_the_other_alone(bucket, tmp_path, monkeypatch):
    summary = {"embeddings": _summary(0, 0, 1, ["embeddings/train-00000-of-00001.parquet"])}
    _plan_files(bucket, tmp_path, summary, [], [])
    bucket.data["work/embeddings_en/00000.parquet"] = b""
    monkeypatch.setattr(embedding.hub, "commit_to_pr", lambda *a: pytest.fail("nothing to commit"))
    embedding.fill(1, tmp_path / "scratch", bucket, ["embeddings"])


def test_fill_drops_orphans_renames_clean_files_and_adds_the_new_vectors(
    bucket, tmp_path, monkeypatch, capsys
):
    old = ["embeddings/train-00000-of-00002.parquet", "embeddings/train-00001-of-00002.parquet"]
    hub_files = {
        old[0]: _vectors(tmp_path / "hub" / old[0], ["a", "b"]),
        old[1]: _vectors(tmp_path / "hub" / old[1], ["c", "gone"]),
    }
    summary = {
        "embeddings": _summary(2, 1, 5, old),
        "embeddings_en": _summary(0, 0, 1, ["embeddings_en/train-00000-of-00001.parquet"]),
    }
    _plan_files(
        bucket,
        tmp_path,
        summary,
        [("embeddings", old[1], "gone")],
        [("embeddings", ["d", "e"]), ("embeddings_en", [])],
    )
    commits, added, downloads, written = [], {}, [], []
    here = tmp_path / "scratch" / "embeddings"

    def download(repo, path, rev, dest):
        assert (repo, rev, dest) == (embedding.REPO, "head", here / "old")
        downloads.append(path)
        (dest / path).parent.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(hub_files[path], dest / path))

    def commit(repo, pr, operations, message):
        assert repo == embedding.REPO
        commits.append((pr, message, [(type(op).__name__, op.path_in_repo) for op in operations]))
        added.update({op.path_in_repo: pq.read_table(op.path_or_fileobj) for op in operations[:2]})
        written.extend(Path(op.path_or_fileobj).parent for op in operations[:2])

    def revision(repo, pr):
        assert (repo, pr) == (embedding.REPO, 9)
        return Revision("head")

    monkeypatch.setattr(embedding.hub, "pull_request_revision", revision)
    monkeypatch.setattr(embedding.hub, "list_files", lambda repo, rev: frozenset(old))
    monkeypatch.setattr(embedding.hub, "download", download)
    monkeypatch.setattr(embedding.hub, "commit_to_pr", commit)
    embedding.fill(9, tmp_path / "scratch", bucket)
    said = capsys.readouterr().out
    assert "Z vector files that lose vectors: started, 1 to do\n" in said
    assert "Z files of new vectors: started, 1 to do\n" in said
    assert "Z embeddings: 2 vectors in, 1 out\n" in said
    assert commits == [
        (
            9,
            embedding.MESSAGE.format(folder="embeddings"),
            [
                ("CommitOperationAdd", "embeddings/train-00001-of-00003.parquet"),
                ("CommitOperationAdd", "embeddings/train-00002-of-00003.parquet"),
                ("CommitOperationCopy", "embeddings/train-00000-of-00003.parquet"),
                ("CommitOperationDelete", old[0]),
                ("CommitOperationDelete", old[1]),
            ],
        )
    ]
    assert added["embeddings/train-00001-of-00003.parquet"].column("text_sha256").to_pylist() == ["c"]
    new = added["embeddings/train-00002-of-00003.parquet"]
    assert new.column("text_sha256").to_pylist() == ["d", "e"]
    assert new.schema == pq.read_schema(hub_files[old[0]])
    assert downloads == [old[0], old[1]]  # the first file gives the schema, then the one to rewrite
    assert written == [here / "out" / "embeddings"] * 2  # every file built in scratch, then cleaned up
    for table in added.values():
        assert {
            "model": harrier.MODEL,
            "model_revision": harrier.REVISION,
            "code_commit": os.environ["CODE_COMMIT"],
        }.items() <= read_provenance(table.schema.metadata).items()


def test_fill_skips_a_folder_an_interrupted_fill_committed(bucket, tmp_path, monkeypatch):
    old = "embeddings/train-00000-of-00001.parquet"
    _plan_files(bucket, tmp_path, {"embeddings": _summary(1, 0, 2, [old])}, [], [("embeddings", ["a"])])
    listed = []

    def list_files(repo, rev):
        listed.append((repo, rev))
        return frozenset({f"embeddings/train-0000{i}-of-00002.parquet" for i in range(2)})

    monkeypatch.setattr(embedding.hub, "pull_request_revision", lambda repo, pr: Revision(f"head of {pr}"))
    monkeypatch.setattr(embedding.hub, "list_files", list_files)
    monkeypatch.setattr(embedding.hub, "commit_to_pr", lambda *a: pytest.fail("committed twice"))
    embedding.fill(9, tmp_path / "scratch", bucket, ["embeddings"])
    assert listed == [(embedding.REPO, "head of 9")]


def test_fill_refuses_results_that_miss_texts(bucket, tmp_path):
    summary = {
        folder: _summary(1, 0, 1, [f"{folder}/train-00000-of-00001.parquet"]) for folder in embedding.FOLDERS
    }
    _plan_files(bucket, tmp_path, summary, [], [])
    with pytest.raises(RuntimeError, match=r"^embeddings: 0 new vectors for 1 texts$"):
        embedding.fill(1, tmp_path / "scratch", bucket)


def test_keyed_texts_are_distinct_in_order_and_typed_even_when_none():
    texts = pl.LazyFrame({"text": ["b", None, "a", "b"]})
    assert embedding._keyed(texts).rows() == [(sha256_text("b"), "b"), (sha256_text("a"), "a")]
    many = [str(i) for i in range(500, 0, -1)]
    assert embedding._keyed(pl.LazyFrame({"text": many * 2}))["text"].to_list() == many
    none = embedding._keyed(pl.LazyFrame({"text": [None]}, schema={"text": pl.String}))
    assert none.schema == pl.Schema({"key": pl.String, "text": pl.String})


def test_new_files_cut_the_vectors_evenly_into_compressed_files_in_new_folders(tmp_path):
    new = pa.table({"text_sha256": ["a", "b", "c"], "vector": vector_column(np.ones((3, 2), np.float32))})
    names = ["embeddings/train-00001-of-00003.parquet", "embeddings/train-00002-of-00003.parquet"]
    files = embedding._new_files(new, names, new.schema, tmp_path / "out" / "deep")
    assert list(files) == names
    tables = [pq.read_table(files[name]) for name in names]
    assert [t.column("text_sha256").to_pylist() for t in tables] == [["a", "b"], ["c"]]
    meta = pq.ParquetFile(files[names[0]]).metadata.row_group(0).column(0)
    assert meta.compression == "ZSTD"


def test_vector_files_are_cut_into_row_groups_the_hub_viewer_can_read(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "VECTOR_ROW_GROUP", 1)
    table = pa.table({"text_sha256": ["a", "b"], "vector": vector_column(np.ones((2, 2), np.float32))})
    [new] = embedding._new_files(table, ["e/n.parquet"], table.schema, tmp_path / "n").values()
    kept = embedding._without(new, "text_sha256", pl.Series(["z"]), tmp_path / "k.parquet")
    for path in (new, kept):
        meta = pq.ParquetFile(path).metadata
        assert meta.num_row_groups == 2
        assert meta.row_group(0).column(0).has_offset_index


def test_orphans_of_no_file_are_an_empty_typed_frame():
    assert embedding.orphans([], "text_sha256", pl.DataFrame({"key": ["a"]})).schema == pl.Schema(
        {"file": pl.String, "key": pl.String}
    )


def test_work_shards_hold_a_shard_size_each_and_name_their_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "ROWS_PER_SHARD", 2)
    todo = pl.DataFrame({"key": ["a", "b", "c"], "text": ["A", "B", "C"]})
    for _ in range(2):  # a second plan writes over the first
        pairs = embedding._work_shards(todo, "embeddings", tmp_path)
    assert [name for _, name in pairs] == ["work/embeddings/00000.parquet", "work/embeddings/00001.parquet"]
    shards = [pl.read_parquet(local) for local, _ in pairs]
    assert [shard.columns for shard in shards] == [["folder", "key", "text"]] * 2
    assert [shard["key"].to_list() for shard in shards] == [["a", "b"], ["c"]]


def test_new_vectors_alone_fill_files_the_size_of_the_old_ones(tmp_path, monkeypatch):
    old = [f"embeddings/train-{i:05d}-of-00002.parquet" for i in range(2)]
    for name in old:
        _vectors(tmp_path / "hub" / name, ["k"])
    committed = []
    monkeypatch.setattr(embedding.hub, "pull_request_revision", lambda repo, pr: Revision("head"))
    monkeypatch.setattr(embedding.hub, "list_files", lambda repo, rev: frozenset(old))
    monkeypatch.setattr(embedding.hub, "download", lambda repo, path, rev, dest: tmp_path / "hub" / path)
    monkeypatch.setattr(embedding.hub, "commit_to_pr", lambda repo, pr, ops, message: committed.extend(ops))
    keys = ["a", "b", "c", "d"]
    new = pa.table({"key": keys, "vector": vector_column(np.ones((4, 2), np.float32))})
    dropped = pl.DataFrame(schema={"file": pl.String, "key": pl.String})
    (tmp_path / "scratch").mkdir()
    embedding.fill_folder(
        1, "embeddings", tmp_path / "scratch", summary=_summary(4, 0, 6, old), dropped=dropped, new=new
    )
    # Two files of one vector each, and four new vectors: four files more.
    added = [op.path_in_repo for op in committed if type(op).__name__ == "CommitOperationAdd"]
    assert added == [f"embeddings/train-{i:05d}-of-00006.parquet" for i in range(2, 6)]
