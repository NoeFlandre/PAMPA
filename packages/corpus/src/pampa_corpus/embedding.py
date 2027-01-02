"""Give a pull request's relevant sentences their vectors, in files sorted by region (``vector_files``).

Both vector folders are keyed by the SHA-256 of the text they embed (``label.text.KEY_COLUMN``):
``embeddings`` holds one vector per distinct ``text`` of the relevant sentences, ``embeddings_en`` one per
distinct ``text_en`` of those NLLB translated. Relevant means that LFM2.5 or Gemma said yes (``needed``).

    plan (CPU job)   the pull request's rows and vectors: per folder, the texts needed with no vector, in
                     work shards in the bucket ``BUCKET``; ``plan/<folder>.json`` last, the mark of its end
    work (GPU jobs)  ``pampa_corpus.workqueue``, one job per free GPU (``pampa_common.dispatch``):
                     ``embed_shard`` with the model, instruction and settings of both folders, so the new
                     vectors share their space
    fill (CPU job)   per folder, one commit to the pull request: every file written again, the new vectors in
                     their region and those that no text needs left out

Each step can take one folder: ``embeddings`` needs no translation, so it can run while ``translate`` fills
``text_en`` for ``embeddings_en``.
"""

import json
import shutil
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common import clock, harrier, parquet
from pampa_common.failures import CannotRunError
from pampa_common.log import counted, say, stage
from pampa_common.text_keys import text_key
from pampa_common.vectors import vector_column

from pampa_corpus import hub, vector_files, workqueue
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.label import attach
from pampa_corpus.label.text import KEY_COLUMN

BUCKET = "NoeFlandre/georeset-embeddings"
FOLDERS = tuple(KEY_COLUMN)
ROWS_PER_SHARD = 50_000  # a few minutes on one GPU
BATCH = 256
MEMORY_GB = 16
MESSAGE = "{folder}: one vector per relevant text, sorted by region"

Encode = Callable[[list[str]], np.ndarray]


def pending(bucket: Bucket) -> str:
    """The launcher's work item (``pampa_common.dispatch``) of the embedding job."""
    return workqueue.pending(bucket, key="embed", memory_gb=MEMORY_GB, now=clock.now().timestamp())


def torch_dtype(dtype: str | None) -> str:
    """bf16 as for ``embeddings``; float32 where the launcher reports no bf16 (float16 may overflow)."""
    return "float32" if dtype == "float16" else "bfloat16"


def encoder(
    dtype: str,
    model_path: str = harrier.MODEL,
    revision: str | None = harrier.REVISION,
    device: str = "cuda",
) -> Encode:
    """A sentence encoder on ``device``, in ``dtype``, truncating at the model's token limit."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_path, revision=revision, device=device, model_kwargs={"dtype": dtype})
    model.max_seq_length = harrier.MAX_TOKENS

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            texts, prompt=harrier.PROMPT, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True
        )

    return encode


def work(scratch: Path, offset: int, budget_s: float, dtype: str | None = None) -> int:
    """Embed work shards until the queue is empty or ``budget_s`` runs out; return the shards done.

    ``dtype`` is what the launcher says the GPU can do (``torch_dtype``).
    """
    encode = encoder(torch_dtype(dtype))
    return workqueue.Worker(Bucket(BUCKET), partial(embed_shard, encode), scratch, offset, budget_s).run()


def _keyed(texts: pl.LazyFrame) -> pl.DataFrame:
    """The distinct non-null ``text`` of ``texts``, each with its ``key`` (``text_key``)."""
    distinct = texts.drop_nulls("text").unique("text", maintain_order=True).collect(engine="streaming")
    return distinct.select(text_key().alias("key"), "text")


def _relevant(data: pl.LazyFrame) -> dict[str, pl.LazyFrame]:
    """Per vector folder, the ``text`` and ``region`` of each row that needs a vector.

    A sentence is relevant when at least one model, LFM2.5 or Gemma, said yes.
    """
    relevant = data.filter(pl.col("landuse") | (pl.col("gemma") == "yes"))
    translated = relevant.filter(pl.col("translation") == "nllb")
    return {
        "embeddings": relevant.select("text", "region"),
        "embeddings_en": translated.select("region", text="text_en"),
    }


@stage("texts that need a vector")
def needed(data: pl.LazyFrame) -> dict[str, pl.DataFrame]:
    """Per vector folder, the texts the release needs a vector of: ``key`` and ``text``."""
    return {folder: _keyed(rows.select("text")) for folder, rows in _relevant(data).items()}


@stage("regions of the texts")
def homes(data: pl.LazyFrame, folder: str) -> pl.DataFrame:
    """The texts that ``folder`` needs a vector of: ``key`` and ``region`` (``vector_files.homes``)."""
    return vector_files.homes(_relevant(data)[folder])


def embed_shard(encode: Encode, work: pl.DataFrame) -> pa.Table:
    """A work shard's ``folder``, ``key`` and ``vector`` (fixed-size list of float16)."""
    table = work.select("folder", "key").to_arrow()
    return table.append_column("vector", vector_column(encode(work["text"].to_list())))


def _work_shards(todo: pl.DataFrame, folder: str, scratch: Path) -> list[tuple[Path, str]]:
    """``todo`` in work shards of ``ROWS_PER_SHARD`` texts: ``(local file, path in the bucket)`` pairs."""
    (scratch / folder).mkdir(parents=True, exist_ok=True)
    pairs = []
    for i, start in enumerate(range(0, todo.height, ROWS_PER_SHARD)):
        local = scratch / folder / f"{i:05d}.parquet"
        shard = todo.slice(start, ROWS_PER_SHARD).select(pl.lit(folder).alias("folder"), "key", "text")
        parquet.save(local, shard)
        pairs.append((local, f"work/{folder}/{i:05d}.parquet"))
    return pairs


class FolderPlan(TypedDict):
    """``plan/<folder>.json``: how many texts need a vector, and how many have none."""

    needed: int
    new: int


def _plan_folder(
    folder: str, files: list[Path], texts: pl.DataFrame, bucket: Bucket, scratch: Path
) -> FolderPlan:
    """Queue ``folder``'s ``texts`` with no vector in ``files``; returns its summary."""
    key = KEY_COLUMN[folder]
    existing = pl.concat([pl.DataFrame(pq.read_table(p, columns=[key])) for p in files]).rename({key: "key"})
    todo = texts.join(existing, on="key", how="anti")
    if todo.height:
        bucket.put(_work_shards(todo, folder, scratch / "work"))
    summary: FolderPlan = {"needed": texts.height, "new": todo.height}
    bucket.put([(json.dumps(summary, indent=2).encode(), f"plan/{folder}.json")])
    return summary


def _planned(bucket: Bucket, folders: Sequence[str], scratch: Path) -> dict[str, FolderPlan]:
    """The ``plan/<folder>.json`` of each of ``folders`` whose planning is done."""
    done: dict[str, FolderPlan] = {}
    for folder in folders:
        name = f"plan/{folder}.json"
        if bucket.files(name):
            bucket.get([(name, scratch / name)])
            done[folder] = cast("FolderPlan", json.loads((scratch / name).read_text(encoding="utf-8")))
    return done


def plan(pr: int, scratch: Path, bucket: Bucket, folders: Sequence[str] = FOLDERS) -> dict[str, FolderPlan]:
    """Queue the texts to embed of ``folders``; returns each one's summary.

    Done once per folder: a folder already planned is not planned again.
    """
    bucket.create()
    done = _planned(bucket, folders, scratch)
    if todo := [folder for folder in folders if folder not in done]:
        done |= _plan_folders(pr, todo, bucket, scratch)
    shutil.rmtree(scratch)
    return {folder: done[folder] for folder in folders}


def _plan_folders(pr: int, folders: list[str], bucket: Bucket, scratch: Path) -> dict[str, FolderPlan]:
    """Plan ``folders`` from the pull request's rows and vectors; returns each one's summary."""
    release = scratch / "release"
    hub.snapshot(REPO, hub.pull_request_revision(REPO, pr), release, ["data/*", *(f"{f}/*" for f in folders)])
    texts = needed(attach.corpus(release))
    return {
        f: _plan_folder(f, sorted((release / f).glob("*.parquet")), texts[f], bucket, scratch)
        for f in counted(folders, "folders of vectors planned")
    }


def _held(names: Sequence[str], key: str, rev: hub.Revision) -> pl.DataFrame:
    """The ``key`` and ``region`` of the vectors in the files ``names``, in their order.

    Empty when a file has no regions, as up to v5.4.
    """
    tables = [
        hub.read_columns(REPO, rev, name, [key, "region"])
        for name in counted(names, "vector files whose keys are read")
    ]
    if any(table.column_names != [key, "region"] for table in tables):
        return pl.DataFrame(schema={"key": pl.String, "region": pl.String})
    return pl.DataFrame(pa.concat_tables(tables)).rename({key: "key"})


def _vectors(names: Sequence[str], results: Path, key: str, rev: hub.Revision) -> Iterator[pa.Table]:
    """The ``key`` and ``vector`` of each old file of the folder, then of each file of ``results``.

    An old file is deleted once read, so that only one is on the disk at a time.
    """
    for name in counted(names, "old vector files read"):
        path = hub.download(REPO, name, rev, results / "old")
        yield pq.read_table(path, columns=[key, "vector"]).rename_columns(["key", "vector"])
        path.unlink()
    for path in sorted((results / "results").rglob("*.parquet")):
        yield pq.read_table(path, columns=["key", "vector"])


def fill_folder(pr: int, folder: str, texts: pl.DataFrame, scratch: Path) -> None:
    """One commit of ``folder``'s files, with a vector for each of ``texts`` (``homes``) and no other.

    The new vectors are in ``scratch``, under ``results``. A folder that already holds these texts in this
    order, committed by a job that died later for one, is left as it is.
    """
    key, rev = KEY_COLUMN[folder], hub.pull_request_revision(REPO, pr)
    old = sorted(name for name in hub.list_files(REPO, rev) if name.startswith(f"{folder}/train-"))
    if _held(old, key, rev).equals(texts):
        say(f"{folder}: nothing to change")
        return
    files = vector_files.write(_vectors(old, scratch, key, rev), texts, key, scratch / "out" / folder)
    adds = {f"{folder}/{path.name}": path for path in files}
    hub.commit_to_pr(
        REPO, pr, hub.operations(adds, sorted(set(old) - set(adds))), MESSAGE.format(folder=folder)
    )
    say(f"{folder}: {texts.height:,} vectors in {len(files):,} files")


def fill(pr: int, scratch: Path, bucket: Bucket, folders: Sequence[str] = FOLDERS) -> None:
    """Commit each of ``folders`` of pull request ``pr``: a vector per text needed, sorted by region."""
    for folder in folders:
        if bucket.files(f"work/{folder}/"):
            raise CannotRunError(
                f"{folder}: work shards are left, embedding is not finished.",
                "Run embed-work until none is left.",
            )
    release = scratch / "release"
    hub.snapshot(REPO, hub.pull_request_revision(REPO, pr), release, ["data/*"])
    for folder in folders:
        here = scratch / folder
        bucket.get([(name, here / name) for name in bucket.files(f"results/{folder}/")])
        fill_folder(pr, folder, homes(attach.corpus(release), folder), here)
        shutil.rmtree(here, ignore_errors=True)
    shutil.rmtree(scratch)
