"""Label the sentences that a pull request of the dataset adds, with both models.

A sentence is new for a model while its column of ``data/`` (``attach.COLUMNS``) is empty. A text that the
model has already labelled keeps that label. The others are labelled as the rounds were: LFM2.5 greedily and
Gemma sampled, once each. An answer that cannot be read stays ``failed``
(docs/adr/0004-repaired-labels-stay-in-their-round.md).

    plan (CPU job)   per model, the distinct texts without a decision, in work shards
    work (GPU jobs)  ``pampa_corpus.workqueue``, one job per free GPU (``pampa_common.dispatch``)
    fill (CPU job)   one commit: the new decisions after the published ones, the new outputs in their own
                     file, and the labels beside the sentences
"""

import asyncio
import dataclasses
import hashlib
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from pampa_common import clock, parquet
from pampa_common.failures import CannotRunError
from pampa_common.layout import code_commit, provenance
from pampa_common.log import counted, say, stage
from pampa_common.text_keys import text_key

from pampa_corpus import hub, workqueue
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.build.rewrite import Layout, layout, write_columns
from pampa_corpus.build.write import COMPRESSION, write_table
from pampa_corpus.label import attach, config, repair, tokenizer
from pampa_corpus.label.engine import SGLangEngine

BUCKET = "NoeFlandre/georeset-labels"
TEXTS_PER_SHARD = 4_000  # about 10 minutes on one GPU
MEMORY_GB = 24  # the smallest GPU of the published rounds
MESSAGE = "Label the new sentences (LFM2.5 and Gemma)"

# Both rounds as they labelled the corpus. LFM2.5's in ``repair`` samples, which is for a second try.
ROUNDS = {
    "lfm25": dataclasses.replace(repair.ROUNDS["lfm25"], sampling=config.SAMPLING),
    "gemma4": repair.ROUNDS["gemma4"],
}
DECISION = ["decision", "failure", "answer"]
RAW = ["text_sha256", "raw_output", "finish_reason", "truncated", "generated_tokens"]

Label = Callable[[pl.DataFrame], pl.DataFrame]  # a work shard -> its answers


def _decisions(alias: str) -> str:
    return f"labels/{alias}/decisions.parquet"


def _release(pr: int, folder: Path) -> Path:
    """The sentences and the decisions of pull request ``pr``, downloaded in ``folder``."""
    wanted = ["data/*", *map(_decisions, ROUNDS)]
    return hub.snapshot(REPO, hub.pull_request_revision(REPO, pr), folder, wanted)


@stage("sentences without a label")
def unlabelled(release: Path, alias: str) -> pl.DataFrame:
    """``id``, ``text_sha256`` and ``text`` of the sentences that model ``alias`` has not labelled."""
    rows = pl.scan_parquet(attach.data_files(release)).filter(pl.col(f"label_{alias}").is_null())
    return rows.select("id", text_key().alias("text_sha256"), "text").collect(engine="streaming")


def _known(release: Path, alias: str, new: pl.DataFrame) -> pl.DataFrame:
    """The decision that model ``alias`` already gave to each text of ``new``, where it gave one."""
    made = pl.scan_parquet(release / _decisions(alias)).select("text_sha256", *DECISION)
    found = made.join(new.lazy().select("text_sha256"), on="text_sha256", how="semi")
    return found.collect(engine="streaming").unique("text_sha256").sort("text_sha256")


def _shards(todo: pl.DataFrame, alias: str, folder: Path) -> dict[str, Path]:
    """``todo`` in work shards, each named by its texts: another plan never takes its place."""
    shards = {}
    for part in todo.sort("text_sha256").iter_slices(TEXTS_PER_SHARD):
        name = hashlib.sha256("".join(part["text_sha256"]).encode()).hexdigest()[:16]
        shards[f"{alias}/{name}.parquet"] = parquet.save(folder / alias / f"{name}.parquet", part)
    return shards


def plan(pr: int, scratch: Path, bucket: Bucket) -> dict[str, int]:
    """Queue the new texts of pull request ``pr``; returns how many each model has to label."""
    bucket.create()
    release = _release(pr, scratch / "release")
    done = set(bucket.files("results/"))
    queued: dict[str, int] = {}
    for alias in ROUNDS:
        new = unlabelled(release, alias).select(repair.TODO.names()).unique("text_sha256")
        todo = new.join(_known(release, alias, new), on="text_sha256", how="anti")
        shards = _shards(todo, alias, scratch / "work")
        bucket.put([(file, f"work/{name}") for name, file in shards.items() if f"results/{name}" not in done])
        queued[alias] = todo.height
    return queued


def pending(bucket: Bucket) -> str:
    """The launcher's work item (``pampa_common.dispatch``): the published labels were made in bfloat16."""
    return workqueue.pending(bucket, "label", MEMORY_GB, clock.now().timestamp(), fp16_ok=False)


@contextmanager
def _model(rnd: repair.Round) -> Generator[Label]:
    """The model of ``rnd`` on this node's GPU, whose memory is released at the end.

    SGLang answers in the event loop of its first request, so every shard runs in the same one.
    """
    encode = tokenizer.chat_encoder(rnd.model, rnd.revision, rnd.template)
    engine = SGLangEngine(rnd.engine, rnd.sampling)
    try:
        with asyncio.Runner() as loop:
            yield lambda shard: loop.run(repair.resolve(engine, shard.to_dicts(), rnd, encode))
    finally:
        engine.shutdown()


def work(scratch: Path, offset: int, budget_s: float, bucket: Bucket) -> int:
    """Label work shards with one model, within ``budget_s``; returns how many.

    ``offset`` says which model comes first, so that jobs share both. The other is used when no shard is free.
    """
    aliases = list(ROUNDS)
    first = offset % len(aliases)
    for alias in [*aliases[first:], *aliases[:first]]:
        # The offset is halved so that two jobs of the same model start on two shards.
        place = offset // len(aliases)
        queue = workqueue.Worker(bucket, pl.DataFrame, scratch, place, budget_s, folder=f"{alias}/")
        queue.sweep()
        if queue.next_shard():
            say(f"labelling with {alias}")
            with _model(ROUNDS[alias]) as queue.transform:
                return queue.run()
    return 0


def _answers(bucket: Bucket, alias: str, scratch: Path) -> pl.DataFrame:
    """Every answer of model ``alias`` in ``bucket``, one per text."""
    files = [(name, scratch / name) for name in sorted(bucket.files(f"results/{alias}/"))]
    bucket.get(files)
    made = [repair.RESULT.to_frame(), *(pl.read_parquet(file) for _, file in files)]
    return pl.concat(made).unique("text_sha256", keep="first", maintain_order=True)


def with_decisions(old: Path, new: pl.DataFrame, out: Path) -> Path:
    """The decisions of ``old`` then those of ``new``, in ``out``.

    The file is read again: the published decisions must be there as they were.
    """
    if pl.scan_parquet(old).select(pl.col("id").is_in(new["id"].implode()).any()).collect().item():
        raise ValueError(f"{old}: some new sentences already have a decision")
    table = pq.ParquetFile(old)
    schema = table.schema_arrow
    groups = range(table.num_row_groups)
    with parquet.writer(out, schema, compression=COMPRESSION) as file:
        for i in groups:
            file.write_table(table.read_row_group(i))
        file.write_table(new.select(schema.names).to_arrow().cast(schema))
    written = pq.ParquetFile(out)
    if not all(written.read_row_group(i).equals(table.read_row_group(i)) for i in groups):
        raise ValueError(f"{out}: the published decisions changed")
    return out


def _raw(answers: pl.DataFrame, alias: str, out: Path) -> Path:
    """The model's outputs, as ``labels/<model>/raw`` publishes them, with what made them in the footer."""
    rnd = ROUNDS[alias]
    table = answers.with_columns(truncated=pl.col("finish_reason") == "length").select(RAW).to_arrow()
    footer = provenance(
        model=rnd.model, model_revision=rnd.revision, code_commit=code_commit(), round=rnd.name
    )
    return write_table(table.replace_schema_metadata(footer), out)


def _decided(new: pl.DataFrame, alias: str, known: pl.DataFrame, answers: pl.DataFrame) -> pl.DataFrame:
    """The decision of model ``alias`` on each sentence of ``new``: the one its text had, or its answer."""
    made = pl.concat([known, answers.select(known.columns)])
    rows = new.select("id", "text_sha256").join(made, on="text_sha256", how="left", maintain_order="left")
    if missing := rows["decision"].null_count():
        raise CannotRunError(
            f"{alias}: {missing} new sentences have no answer.", "Run label-new-plan, then label-new-work."
        )
    return rows


def _beside(file: Path, decided: dict[str, pl.DataFrame]) -> bool:
    """Give the sentences of ``file`` their missing labels; False when none is missing."""
    old = pq.read_table(file)
    columns = {}
    for alias, rows in decided.items():
        label = f"label_{alias}"
        found = pl.DataFrame(old.select(["id", label])).join(
            rows.select("id", "decision"), on="id", how="left", maintain_order="left"
        )
        columns[label] = found.select(pl.coalesce(label, "decision").alias(label))[label]
    changed = any(old.column(label).null_count for label in columns)
    if changed:
        write_columns(file, old, columns)
    return changed


def _raw_files(files: frozenset[str], alias: str, *, new: bool) -> Layout:
    """How the files of a model's outputs change: renumbered when there is a ``new`` one."""
    folder = f"labels/{alias}/raw"
    return layout(folder, sorted(file for file in files if file.startswith(f"{folder}/")), set(), int(new))


@dataclasses.dataclass(frozen=True)
class Change:
    """What one model says of the new sentences, and how its files change."""

    rows: pl.DataFrame
    adds: dict[str, Path]
    raw: Layout


def _change(alias: str, release: Path, published: frozenset[str], bucket: Bucket, scratch: Path) -> Change:
    """The files of model ``alias`` with its new decisions and outputs; no file when nothing is new."""
    new = unlabelled(release, alias)
    known = _known(release, alias, new)
    answers = _answers(bucket, alias, scratch).join(new, on="text_sha256", how="semi")
    answers = answers.join(known, on="text_sha256", how="anti").sort("text_sha256")
    rows, name, adds = _decided(new, alias, known, answers), _decisions(alias), {}
    if new.height:
        adds[name] = with_decisions(release / name, rows, scratch / "out" / name)
    raw = _raw_files(published, alias, new=not answers.is_empty())
    adds |= {file: _raw(answers, alias, scratch / "out" / file) for file in raw.added}
    return Change(rows, adds, raw)


def _labelled(release: Path, changes: dict[str, Change]) -> dict[str, Path]:
    """The files of ``data/`` that get labels: name -> file."""
    rows = {alias: change.rows for alias, change in changes.items()}
    files = counted(attach.data_files(release), "files given their labels")
    return {str(file.relative_to(release)): file for file in files if _beside(file, rows)}


def _refuse_unfinished(bucket: Bucket) -> None:
    if bucket.files("work/"):
        raise CannotRunError(
            "Work shards are left: labelling is not finished.", "Run label-new-work until none is left."
        )


def fill(pr: int, scratch: Path, bucket: Bucket) -> dict[str, int]:
    """Commit the labels of the new sentences to pull request ``pr``; returns how many each model gave."""
    _refuse_unfinished(bucket)
    published = hub.list_files(REPO, hub.pull_request_revision(REPO, pr))
    release = _release(pr, scratch / "release")
    changes = {alias: _change(alias, release, published, bucket, scratch) for alias in ROUNDS}
    if data := _labelled(release, changes):
        operations = hub.operations(data, [])
        for change in changes.values():
            operations += hub.operations(change.adds, change.raw.deletes, change.raw.copies)
        hub.commit_to_pr(REPO, pr, operations, MESSAGE)
    return {alias: change.rows.height for alias, change in changes.items()}
