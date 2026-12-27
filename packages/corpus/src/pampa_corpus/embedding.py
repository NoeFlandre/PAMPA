"""Give a pull request's new and edited relevant sentences their vectors; drop the vectors no text needs.

Both vector folders are keyed by the SHA-256 of the text they embed (``label.text.KEY_COLUMN``):
``embeddings`` holds one vector per distinct ``text`` of the relevant sentences, ``embeddings_en`` one per
distinct ``text_en`` of those NLLB translated. Relevant means LFM2.5 said yes, as in v3, or, from v4.0, that
it gave no usable answer and Gemma said yes (``needed``).

    plan (CPU job)   the pull request's rows and vectors: per folder, the texts needed that have no vector
                     (work shards in the bucket ``BUCKET``) and the vectors no text needs, with the file
                     that holds each (``orphans/<folder>.parquet``); ``plan/<folder>.json`` last, the mark
                     it is done
    work (GPU jobs)  ``pampa_corpus.workqueue``, one job per free GPU (``pampa_common.dispatch``):
                     ``embed_shard`` with the model, instruction and settings of both folders, so the new
                     vectors share their space
    fill (CPU job)   per folder, one commit to the pull request: the files holding orphans rewritten without
                     them, the others renamed on the Hub (copied, not uploaded), the new vectors in new files

Each step can take one folder: ``embeddings`` needs no translation, so it can run while ``translate`` fills
``text_en`` for ``embeddings_en``.
"""

import json
import math
import os
import shutil
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common import parquet
from pampa_common.failures import CannotRunError
from pampa_common.layout import code_commit, provenance, shard_file
from pampa_common.log import counted, say, stage
from pampa_common.text_keys import text_key

from pampa_corpus import hub, workqueue
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.build.write import VECTOR_ROW_GROUP, write_table
from pampa_corpus.label import attach
from pampa_corpus.label.text import KEY_COLUMN
from pampa_corpus.publish import themes

BUCKET = "NoeFlandre/georeset-embeddings"
FOLDERS = tuple(KEY_COLUMN)
ROWS_PER_SHARD = 50_000  # a few minutes on one GPU
BATCH = 256
MEMORY_GB = 16
# What planning reads, besides the vectors of its folders: the rows, both rounds' decisions.
READ = ["data/*", *(f"{attach.folder(name)}/decisions.parquet" for name in (attach.CURRENT, attach.GEMMA))]
MESSAGE = "Vectors of the new and edited relevant sentences in {folder}; vectors no sentence uses dropped"

Encode = Callable[[list[str]], np.ndarray]


def pending(bucket: Bucket) -> str:
    """The launcher's work item (``pampa_common.dispatch``) of the embedding job."""
    return workqueue.pending(bucket, key="embed", memory_gb=MEMORY_GB, now=time.time())


def torch_dtype(dtype: str | None) -> str:
    """bf16 as for ``embeddings``; float32 where the launcher reports no bf16 (float16 may overflow)."""
    return "float32" if dtype == "float16" else "bfloat16"


def encoder(
    dtype: str,
    model_path: str = themes.MODEL,
    revision: str | None = themes.MODEL_REVISION,
    device: str = "cuda",
) -> Encode:
    """A sentence encoder on ``device``, in ``dtype``, truncating at the model's token limit."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_path, revision=revision, device=device, model_kwargs={"dtype": dtype})
    model.max_seq_length = themes.MAX_TOKENS

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            texts, prompt=themes.PROMPT, batch_size=BATCH, normalize_embeddings=True, convert_to_numpy=True
        )

    return encode


def work(scratch: Path, offset: int, budget_s: float) -> int:
    """Embed work shards until the queue is empty or ``budget_s`` runs out; return the shards done."""
    encode = encoder(torch_dtype(os.environ.get("DTYPE")))
    return workqueue.Worker(Bucket(BUCKET), partial(embed_shard, encode), scratch, offset, budget_s).run()


def vector_column(vectors: np.ndarray) -> pa.FixedSizeListArray:
    """The rows of ``vectors`` as a fixed-size list of float16: the stored form."""
    flat = pa.array(vectors.astype(np.float16).reshape(-1), type=pa.float16())  # pragma: no mutate (same)
    return pa.FixedSizeListArray.from_arrays(flat, vectors.shape[1])


def _keyed(texts: pl.LazyFrame) -> pl.DataFrame:
    """The distinct non-null ``text`` of ``texts``, each with its ``key`` (``text_key``)."""
    distinct = texts.drop_nulls("text").unique("text", maintain_order=True).collect(engine="streaming")
    return distinct.select(text_key().alias("key"), "text")


@stage("texts that need a vector")
def needed(data: pl.LazyFrame) -> dict[str, pl.DataFrame]:
    """Per vector folder, the texts the release needs a vector of: ``key`` and ``text``.

    A sentence is relevant when LFM2.5 said yes, or when it gave no usable answer and Gemma said yes.
    """
    relevant = data.filter(pl.col("landuse") | (pl.col("lfm_failed") & (pl.col("gemma") == "yes")))
    translated = relevant.filter(pl.col("translation") == "nllb")
    return {
        "embeddings": _keyed(relevant.select("text")),
        "embeddings_en": _keyed(translated.select(text="text_en")),
    }


def orphans(files: list[Path], key: str, needed_keys: pl.DataFrame) -> pl.DataFrame:
    """``file`` (its name) and ``key`` of each vector in ``files`` whose key ``needed_keys`` lacks."""
    parts = [
        pl.DataFrame(pq.read_table(path, columns=[key]))
        .select(file=pl.lit(path.name), key=key)
        .join(needed_keys, on="key", how="anti")
        for path in files
    ]
    return pl.concat(parts) if parts else pl.DataFrame(schema={"file": pl.String, "key": pl.String})


@dataclass(frozen=True)
class Layout:
    """How one vector folder's files change: Hub copies, rewrites and new files (new name -> old name)."""

    copies: dict[str, str]
    rewrites: dict[str, str]
    added: list[str]
    deletes: list[str]


def _names(folder: str, total: int) -> list[str]:
    """The ``total`` file names of ``folder``."""
    return [f"{folder}/{shard_file(i, total)}" for i in range(total)]


def layout(folder: str, old: list[str], dirty: set[str], new_files: int) -> Layout:
    """``old`` files renumbered for ``new_files`` more: ``dirty`` ones rewritten, the others copied."""
    names = _names(folder, len(old) + new_files)
    renamed = set(zip(names, old, strict=False))
    clean = {(new, was) for new, was in renamed if was not in dirty}
    return Layout(
        copies=dict(sorted(clean - set(zip(old, old, strict=True)))),
        rewrites=dict(sorted(renamed - clean)),
        added=names[len(old) :],
        deletes=sorted(set(old) - set(names)),
    )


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
    """``plan/<folder>.json``: how many texts need a vector, how many vectors go, and the files to rewrite."""

    needed: int
    new: int
    orphans: int
    files: list[str]


def _plan_folder(
    folder: str, files: list[Path], texts: pl.DataFrame, bucket: Bucket, scratch: Path
) -> FolderPlan:
    """Queue ``folder``'s ``texts`` with no vector in ``files``, record its orphans; returns its summary."""
    key = KEY_COLUMN[folder]
    existing = pl.concat([pl.DataFrame(pq.read_table(p, columns=[key])) for p in files]).rename({key: "key"})
    todo = texts.join(existing, on="key", how="anti")
    if todo.height:
        bucket.put(_work_shards(todo, folder, scratch / "work"))
    dropped = orphans(files, key, texts.select("key"))
    local = scratch / f"{folder}.parquet"
    parquet.save(local, dropped.select(pl.format(f"{folder}/{{}}", "file").alias("file"), "key"))
    bucket.put([(local, f"orphans/{folder}.parquet")])
    summary: FolderPlan = {
        "needed": texts.height,
        "new": todo.height,
        "orphans": dropped.height,
        "files": [f"{folder}/{p.name}" for p in files],
    }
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
    """Queue the texts to embed and record the orphans of ``folders``; returns each one's summary.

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
    hub.snapshot(REPO, hub.pull_request_revision(REPO, pr), release, [*READ, *(f"{f}/*" for f in folders)])
    texts = needed(attach.corpus(release, scratch))
    return {
        f: _plan_folder(f, sorted((release / f).glob("*.parquet")), texts[f], bucket, scratch)
        for f in counted(folders, "folders of vectors planned")
    }


def stamped(table: pa.Table) -> pa.Table:
    """``table`` with the encoder and this code's commit in its footer, beside what it already holds."""
    footer = provenance(model=themes.MODEL, model_revision=themes.MODEL_REVISION, code_commit=code_commit())
    return table.replace_schema_metadata({**(table.schema.metadata or {}), **footer})


def _without(path: Path, key: str, dropped: pl.Series, out: Path) -> Path:
    """The vectors file at ``path`` written to ``out`` without the vectors keyed ``dropped``."""
    table = pq.read_table(path)
    kept = table.filter(pl.DataFrame(table.select([key]))[key].is_in(dropped.implode()).not_().to_arrow())
    return write_table(stamped(kept), out, row_group_size=VECTOR_ROW_GROUP)


def _new_files(new: pa.Table, names: list[str], schema: pa.Schema, out: Path) -> dict[str, Path]:
    """The ``new`` vectors in ``schema``, cut evenly into the files ``names``."""
    size = math.ceil(new.num_rows / len(names)) if names else 0
    files = {}
    for i, name in enumerate(counted(names, "files of new vectors")):
        part = stamped(new.slice(i * size, size).cast(schema))
        files[name] = write_table(part, out / name, row_group_size=VECTOR_ROW_GROUP)
    return files


def _committed(names: Collection[str], rev: hub.Revision) -> bool:
    """Whether a pull request already holds the files of the new vectors."""
    return bool(names) and hub.list_files(REPO, rev).issuperset(names)


def _rewritten(
    rewrites: Mapping[str, str], key: str, dropped: pl.DataFrame, rev: hub.Revision, scratch: Path
) -> dict[str, Path]:
    """The old files that lose vectors, without them: new name -> file."""
    adds: dict[str, Path] = {}
    for name, was in counted(rewrites.items(), "vector files that lose vectors"):
        path = hub.download(REPO, was, rev, scratch / "old")
        adds[name] = _without(path, key, dropped.filter(pl.col("file") == was)["key"], scratch / "out" / name)
    return adds


def fill_folder(
    pr: int, folder: str, scratch: Path, *, summary: FolderPlan, dropped: pl.DataFrame, new: pa.Table
) -> None:
    """One commit of ``folder``'s files: ``dropped`` (``file``, ``key``) out, the ``new`` vectors in.

    A folder that already holds the files of the new vectors was committed by a job that died later: it is
    left as it is.
    """
    key, old = KEY_COLUMN[folder], summary["files"]
    if new.num_rows != summary["new"]:
        raise RuntimeError(f"{folder}: {new.num_rows:,} new vectors for {summary['new']:,} texts")
    if not new.num_rows and not dropped.height:
        return
    rows_per_file = math.ceil((summary["needed"] - summary["new"] + summary["orphans"]) / len(old))
    plan_ = layout(folder, old, set(dropped["file"]), math.ceil(new.num_rows / rows_per_file))
    rev = hub.pull_request_revision(REPO, pr)
    if _committed(plan_.added, rev):
        return
    sample = hub.download(REPO, old[0], rev, scratch / "old")
    schema = pq.read_schema(sample)
    adds = _rewritten(plan_.rewrites, key, dropped, rev, scratch)
    renamed = new.rename_columns([key, "vector"])
    adds |= _new_files(renamed, plan_.added, schema, scratch / "out")
    message = MESSAGE.format(folder=folder)
    hub.commit_to_pr(REPO, pr, hub.operations(adds, plan_.deletes, plan_.copies), message)
    shutil.rmtree(scratch)


def _results(scratch: Path) -> pa.Table:
    """Every embedded result shard downloaded into ``scratch``, in one table."""
    results = [pq.read_table(p) for p in sorted((scratch / "results").rglob("*.parquet"))]
    return pa.concat_tables(results).drop(["folder"]) if results else _NONE


def fill(pr: int, scratch: Path, bucket: Bucket, folders: Sequence[str] = FOLDERS) -> None:
    """Commit each of ``folders`` of pull request ``pr`` with its orphans out and its new vectors in."""
    for folder in folders:
        if bucket.files(f"work/{folder}/"):
            raise CannotRunError(
                f"{folder}: work shards are left, embedding is not finished.",
                "Run embed-work until none is left.",
            )
    for folder in folders:
        here = scratch / folder
        names = [f"plan/{folder}.json", f"orphans/{folder}.parquet", *bucket.files(f"results/{folder}/")]
        bucket.get([(name, here / name) for name in names])
        summary = json.loads((here / "plan" / f"{folder}.json").read_text(encoding="utf-8"))
        dropped = pl.read_parquet(here / "orphans" / f"{folder}.parquet")
        fill_folder(pr, folder, here, summary=summary, dropped=dropped, new=_results(here))
        say(f"{folder}: {summary['new']:,} vectors in, {summary['orphans']:,} out")


_NONE = pa.table(
    {
        "key": pa.array([], pa.string()),
        "vector": pa.array([], pa.list_(pa.float16())),
    }
)
