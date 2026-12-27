"""Give every corpus sentence a decision from both rounds: re-read or relabel what failed.

Each round is repaired in its benchmarked mode, in place, in its folder (``labels/<model>/``):

* Gemma answers given without thinking were read as unclosed thinking: their stored outputs are re-read.
* Gemma labels every text it has no decision for (its own failures and LFM2.5's) without thinking, greedily:
  the mode the benchmark scored.
* LFM2.5's failures are labelled again, sampled, once the benchmark shows that this recovers them.

Reasoning cut at the token budget is not closed for the model: forced that way, LFM2.5's answers scored below
chance on the benchmark's cut items (ADR 0004).

``answer`` says how each decision was reached: ``reasoned`` or ``direct``.

shard      (GPU job) plan one round's shard from the Hub, run it, stage its results in a pull request
residual   (GPU job) label again what no staged result decides
benchmark  (GPU job) score a round's modes on the benchmark, before any run, and time them
"""

import asyncio
import dataclasses
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from pampa_common import parquet
from pampa_common.log import counted, say, stage
from pampa_common.retry import Pacer
from pampa_common.text_keys import text_key

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.label import attach, config, prompt, tokenizer
from pampa_corpus.label.engine import SGLangEngine
from pampa_corpus.label.parse import (
    GEMMA,
    LFM,
    Decision,
    Markers,
    Verdict,
    parse_generation,
)
from pampa_corpus.label.records import Generation
from pampa_corpus.label.tokenizer import Encoder
from pampa_corpus.label.worker import AsyncEngine, Item, label

# The shards of a round read the raw outputs file by file, all at once: 2.5 files a second each, well below
# what pampa_common.hub allows one process, keeps them together under the Hub's limit.
PACER = Pacer(2.5)
DECIDED = pl.col("decision").is_in([str(Decision.YES), str(Decision.NO)])
# The kinds of results of the texts v4.0 adds to ``data/`` (``pampa_corpus.leftovers``), by round.
LEFTOVER_KINDS = {"lfm25": "lfm25-leftovers", "gemma4": "gemma4-leftovers"}
# The staged result kinds of each round, oldest first: a later failure replaces an earlier one.
KINDS = {
    "lfm25": ("lfm25", LEFTOVER_KINDS["lfm25"], "lfm25-residual"),
    "gemma4": ("gemma4-reread", "gemma4", LEFTOVER_KINDS["gemma4"], "gemma4-residual"),
}
TODO = pl.Schema({"text_sha256": pl.String, "text": pl.String})
REREAD = pl.Schema(dict.fromkeys(("text_sha256", "decision", "failure", "answer"), pl.String))
RESULT = pl.Schema(
    {
        "text_sha256": pl.String,
        "raw_output": pl.String,
        "finish_reason": pl.String,
        "generated_tokens": pl.Int64,
        "decision": pl.String,
        "failure": pl.String,
        "answer": pl.String,
    }
)


@dataclass(frozen=True)
class Round:
    """A labelling round as the repair runs it: model, chat template, sampling and thinking markers."""

    name: str
    model: str
    revision: str
    template: Mapping[str, Any]
    engine: Mapping[str, Any]
    sampling: Mapping[str, Any]  # of a text labelled from scratch
    markers: Markers


ROUNDS = {
    "lfm25": Round(
        name=attach.CURRENT,
        model=config.MODEL_ID,
        revision=config.MODEL_REVISION,
        template={"enable_thinking": False},
        engine=config.engine_kwargs(),
        # Greedy decoding would give a finished but unreadable answer again: these few texts are sampled.
        sampling=config.LFM_RETRY_SAMPLING,
        markers=LFM,
    ),
    "gemma4": Round(
        name=attach.GEMMA,
        model=config.GEMMA_ID,
        revision=config.GEMMA_REVISION,
        # As its round ran: 0.80 on the whole benchmark, and 0.79 greedy without thinking (ADR 0004).
        template=config.GEMMA_TEMPLATE,
        engine=config.gemma_engine_kwargs(),
        sampling=config.GEMMA_SAMPLING,
        markers=GEMMA,
    ),
}


DRAFTS = {config.GEMMA_ID: config.GEMMA_DRAFT}  # the multi-token-prediction draft of each model that has one


def variant(rnd: Round, *, running: int | None, draft: bool = False) -> Round:
    """``rnd`` with ``running`` requests at once (None: SGLang's own), and Gemma's draft if ``draft``.

    Only for the speed canary (#149): neither setting changes what the answers are scored on. Only Gemma has a
    multi-token-prediction draft (LFM2.5 already runs with its DSpark draft): any other model is a KeyError.
    """
    engine = {**rnd.engine, "max_running_requests": running, **(DRAFTS[rnd.model] if draft else {})}
    return dataclasses.replace(rnd, engine={key: value for key, value in engine.items() if value is not None})


def window(engine: Mapping[str, Any], requests: int) -> int:
    """Requests to keep in flight: the engine's running requests, else all of them (SGLang schedules)."""
    return int(engine.get("max_running_requests", max(requests, 1)))


def speed(results: pl.DataFrame, seconds: float) -> dict[str, float]:
    """Texts and generated tokens per second of a run that took ``seconds``."""
    return {
        "seconds": seconds,
        "texts_per_s": results.height / seconds,
        "generated_tokens_per_s": float(results["generated_tokens"].sum()) / seconds,
    }


# Every mode the benchmark can score: the repair's rounds, and Gemma greedy without thinking.
MODES = {
    **ROUNDS,
    "gemma4-direct": Round(
        name=attach.GEMMA,
        model=config.GEMMA_ID,
        revision=config.GEMMA_REVISION,
        template=config.GEMMA_DIRECT_TEMPLATE,
        engine=config.gemma_engine_kwargs(),
        sampling=config.GEMMA_DIRECT_SAMPLING,
        markers=GEMMA,
    ),
}


def reread(raw: pl.DataFrame, markers: Markers) -> pl.DataFrame:
    """Each stored output (``text_sha256``, ``raw_output``, ``truncated``) parsed again: its verdict."""
    verdicts = [
        parse_generation(out, truncated=cut, markers=markers)
        for out, cut in zip(raw["raw_output"], raw["truncated"], strict=True)
    ]
    labels = [_labels(verdict) for verdict in verdicts]
    return pl.DataFrame(
        [(sha, *rest) for sha, rest in zip(raw["text_sha256"], labels, strict=True)],
        schema=REREAD,
        orient="row",
    )


def failed_texts(unlabelled: pl.LazyFrame) -> pl.LazyFrame:
    """The distinct texts LFM2.5 gave no usable answer for (``status = failed``), keyed by their hash."""
    failed = unlabelled.filter(pl.col("status") == "failed").unique("text", keep="first")
    return failed.select("text", "failure_reason", text_sha256=text_key())


def todo(texts: pl.LazyFrame) -> pl.LazyFrame:
    """Rows of ``TODO``: each text and its hash."""
    return texts.select(TODO.names())


def share(frame: pl.LazyFrame, part: int, parts: int) -> pl.LazyFrame:
    """Part ``part`` of ``parts``, by text hash: the same text always lands in the same part."""
    bucket = pl.col("text_sha256").str.slice(0, 8).str.to_integer(base=16) % parts
    return frame.filter(bucket == part)


async def resolve(
    engine: AsyncEngine,
    rows: Sequence[Mapping[str, Any]],
    rnd: Round,
    encode: Encoder,
) -> pl.DataFrame:
    """Rows of ``RESULT`` for rows of ``TODO``: each text labelled, read with the round's markers."""
    template = prompt.text()
    ids = encode([prompt.render(template, row["text"]) for row in rows])
    items = [Item(row["text_sha256"], row["text"], ids_) for row, ids_ in zip(rows, ids, strict=True)]
    generations = await label(engine, items, window(rnd.engine, len(items)))
    records = [
        _record(row, g, parse_generation(g.raw_output, truncated=g.truncated, markers=rnd.markers))
        for row, g in zip(rows, generations, strict=True)
    ]
    return pl.DataFrame(records, schema=RESULT, orient="row")


def _record(row: Mapping[str, Any], generation: Generation, verdict: Verdict) -> tuple[Any, ...]:
    """One row of ``RESULT``."""
    output = (generation.raw_output, generation.finish_reason, generation.generated_tokens)
    return (row["text_sha256"], *output, *_labels(verdict))


def _labels(verdict: Verdict) -> tuple[str | None, ...]:
    """``decision``, ``failure`` and ``answer`` of a verdict, as text."""
    return tuple(
        None if value is None else str(value) for value in (verdict.decision, verdict.failure, verdict.answer)
    )


def work(todo_path: Path, out: Path, engine: AsyncEngine, rnd: Round, encode: Encoder) -> int:
    """Resolve the rows of ``todo_path`` and write their results to ``out``; returns the rows still failed."""
    rows = pl.read_parquet(todo_path).to_dicts()
    results = asyncio.run(resolve(engine, rows, rnd, encode))
    out.parent.mkdir(parents=True, exist_ok=True)
    parquet.save(out, results)
    return results.filter(pl.col("decision") == str(Decision.FAILED)).height


# --- Grid'5000 jobs: the Hub I/O around the functions above ---------------------------------------------

RELEASE = "v3.0"  # the release whose failures are repaired
STAGING = "repair"  # folder of the staging pull request: one file per shard and kind
LEFTOVERS = f"{STAGING}/leftovers"  # the rows, edits and texts to label that v4.0 adds (leftovers.py)
# The relevance benchmark the rounds were chosen on, in this dataset, at the revision that holds it.
BENCHMARK = "benchmarks/relevance"
BENCHMARK_REVISION = hub.Revision("e2faa73bd86931ce9fe89ceb9bbc6c067be651fc")
BENCHMARK_RUN = "LiquidAI__LFM2.5-2.6B+DSpark-throughput-b16"


def best(results: pl.LazyFrame) -> pl.LazyFrame:
    """One verdict per text across shards and retries: a decided one, else the latest failure."""
    ranked = results.with_row_index("order").sort(DECIDED, "order", descending=[True, True])
    return ranked.unique("text_sha256", keep="first").select("text_sha256", "decision", "failure", "answer")


def undecided(texts: pl.LazyFrame, verdicts: pl.LazyFrame) -> pl.LazyFrame:
    """The ``texts`` (``text_sha256``, ``text``) that no verdict decides: what a residual run labels again."""
    decided = verdicts.filter(DECIDED).select("text_sha256")
    return texts.join(decided, on="text_sha256", how="anti").unique("text_sha256", keep="first")


def staged_name(kind: str, index: int, count: int) -> str:
    """Where shard ``index`` of ``count`` stages one kind of result in the staging pull request."""
    return f"{STAGING}/{kind}/shard-{index:05d}-of-{count:05d}.parquet"


def mine[T](items: Sequence[T], index: int, count: int) -> list[T]:
    """Every ``count``-th item, from ``index``: one shard's files."""
    return list(items[index::count])


# What one shard of a round stages: its labels, and for Gemma its stored outputs read again.
SHARD_KINDS = {"lfm25": ("lfm25",), "gemma4": ("gemma4", "gemma4-reread")}


def shard(key: str, index: int, count: int, pr: int, scratch: Path) -> None:
    """One GPU job: label a shard of LFM2.5's failed texts in round ``key``, staged in the pull request."""
    names = {kind: staged_name(kind, index, count) for kind in SHARD_KINDS[key]}
    if set(names.values()) <= hub.list_files(REPO, hub.Revision(f"refs/pr/{pr}")):
        say(f"{key} shard {index}: done already")
        return
    corpus = hub.revision_of(REPO, RELEASE)
    hub.snapshot(REPO, corpus, scratch / "corpus", ["unlabelled/*"])
    failed = failed_texts(pl.scan_parquet(scratch / "corpus" / "unlabelled" / "*.parquet"))
    out = scratch / "out"
    with stage("texts to label again"):
        parquet.save(scratch / "todo.parquet", todo(share(failed, index, count)).collect())
    work_on_gpu(ROUNDS[key], scratch / "todo.parquet", out / f"{key}.parquet")
    files = {names[key]: out / f"{key}.parquet"}
    if "gemma4-reread" in names:
        files[names["gemma4-reread"]] = _reread_gemma(corpus, index, count, scratch, out / "reread.parquet")
    hub.add_to_pr(REPO, pr, files, f"Repair {key} shard {index}")


def residual(pr: int, keys: Sequence[str], index: int, count: int, scratch: Path) -> None:
    """Shard ``index`` of ``count``, after the shards: label again what no staged verdict decides."""
    revision = hub.Revision(f"refs/pr/{pr}")
    names = {key: staged_name(f"{key}-residual", index, count) for key in keys}
    if set(names.values()) <= hub.list_files(REPO, revision):
        say(f"residual shard {index}: done already")
        return
    hub.snapshot(REPO, revision, scratch / "staged", [f"{STAGING}/*"])
    corpus = hub.revision_of(REPO, RELEASE)
    hub.snapshot(REPO, corpus, scratch / "corpus", ["unlabelled/*", "data/*"])
    failed = failed_texts(pl.scan_parquet(scratch / "corpus" / "unlabelled" / "*.parquet")).select(
        "text_sha256", "text"
    )
    reread_failed = staged(scratch / "staged", ("gemma4-reread",)).filter(~DECIDED).select("text_sha256")
    texts = pl.scan_parquet(scratch / "corpus" / "data" / "*" / "*" / "*.parquet").select("text").unique()
    data_texts = texts.with_columns(text_sha256=text_key())
    added = pl.scan_parquet(scratch / "staged" / LEFTOVERS / "texts.parquet").select("text_sha256", "text")
    gemma_texts = pl.concat(
        [
            failed,
            added,
            data_texts.join(reread_failed, on="text_sha256", how="semi").select("text_sha256", "text"),
        ]
    )
    out = scratch / "out"
    files = {}
    targets = {"lfm25": pl.concat([failed, added]), "gemma4": gemma_texts}
    for key in keys:
        texts_of = targets[key]
        verdicts = staged(scratch / "staged", KINDS[key])
        part = share(undecided(texts_of, verdicts), index, count)
        with stage(f"texts to label again with {key}"):
            parquet.save(scratch / f"{key}.parquet", todo(part).collect())
        work_on_gpu(ROUNDS[key], scratch / f"{key}.parquet", out / f"{key}.parquet")
        files[names[key]] = out / f"{key}.parquet"
    hub.add_to_pr(REPO, pr, files, f"Repair residual {index}")


def staged(folder: Path, kinds: Sequence[str]) -> pl.LazyFrame:
    """The staged verdicts of ``kinds`` (in that order, the shards of each in name order), one per text."""
    parts = [
        pl.scan_parquet(path)
        for kind in kinds
        for path in sorted((folder / STAGING / kind).glob("*.parquet"))
    ] or [pl.LazyFrame(schema=RESULT)]
    return best(pl.concat([part.select("text_sha256", "decision", "failure", "answer") for part in parts]))


def parquet_files(repo: str, rev: str, folder: str) -> list[str]:
    """The Parquet files under ``folder`` of the dataset ``repo`` at ``rev``, sorted."""
    files = hub.list_files(repo, hub.Revision(rev))
    return sorted(f for f in files if f.startswith(folder) and f.endswith(".parquet"))


def _reread_gemma(corpus: str, index: int, count: int, scratch: Path, out: Path) -> Path:
    """Gemma's outputs in this shard's raw files, read again: those not answered after thinking."""
    files = parquet_files(REPO, corpus, f"{attach.folder(ROUNDS['gemma4'].name)}/raw/")
    parts = [pl.DataFrame(schema=REREAD)]
    for name in counted(mine(files, index, count), "files of raw answers read again"):
        PACER.wait()
        path = hub.download(REPO, name, corpus, scratch / "raw")
        raw = pl.read_parquet(path, columns=["text_sha256", "raw_output", "truncated"])
        parts.append(reread(raw, GEMMA).filter(pl.col("answer").ne_missing("reasoned")))
        path.unlink()
    parquet.save(out, pl.concat(parts))
    return out


def work_on_gpu(rnd: Round, todo_path: Path, out: Path) -> int:
    """``work`` with the round's SGLang engine and chat template; GPU memory is released at the end."""
    encode = tokenizer.chat_encoder(rnd.model, rnd.revision, rnd.template)
    engine = SGLangEngine(rnd.engine, rnd.sampling)
    try:
        return work(todo_path, out, engine, rnd, encode)
    finally:
        engine.shutdown()


def benchmark_rows(items: pl.DataFrame, predictions: pl.DataFrame) -> pl.DataFrame:
    """Every benchmark item as a row of ``TODO``, with its ``expected`` label and ``cut`` (LFM2.5 ran out).

    ``predictions`` are the benchmark's, of every run: only BENCHMARK_RUN's cut items count.
    """
    cut = predictions.filter(pl.col("run") == BENCHMARK_RUN, "truncated")["item_id"]
    return items.select(
        text_sha256="item_id", text="sentence", expected="label", cut=pl.col("item_id").is_in(cut)
    )


def benchmark_report(rows: pl.DataFrame, results: pl.DataFrame) -> dict[str, Any]:
    """How a round's answers compare with the benchmark's labels: on every item, and on LFM2.5's cut ones."""
    joined = rows.join(results.select("text_sha256", "decision", "failure"), on="text_sha256")
    return {"all": _scores(joined), "cut": _scores(joined.filter("cut"))}


def _scores(joined: pl.DataFrame) -> dict[str, Any]:
    """Count, unanswered and cut-off shares, accuracy, balanced accuracy (unanswered counts as wrong)."""
    right = pl.col("decision") == pl.col("expected")
    recall = joined.group_by("expected").agg(right.mean()).sort("expected")
    return {
        "items": joined.height,
        "no_answer_rate": joined.select((pl.col("decision") == str(Decision.FAILED)).mean()).item(),
        "truncated_rate": joined.select(pl.col("failure").eq_missing("truncated").mean()).item(),
        "accuracy": joined.select(right.mean()).item(),
        "balanced_accuracy": recall["decision"].mean(),
        "by_label": dict(recall.iter_rows()),
    }


def benchmark(
    keys: Sequence[str],
    scratch: Path,
    *,
    cut_only: bool,
    limit: int | None = None,
    running: int | None = config.MAX_RUNNING_REQUESTS,
    draft: bool = False,
) -> dict[str, Any]:
    """Label the benchmark (or LFM2.5's cut items) in each mode of ``keys``; report the scores (GPU job).

    For the speed canary (#149): only the first ``limit`` items by hash, ``running`` requests at once
    (None: SGLang's own), Gemma's draft if ``draft``; each report says how fast its run went.
    """
    folder = (
        hub.snapshot(REPO, BENCHMARK_REVISION, scratch / "benchmark", [f"{BENCHMARK}/*.parquet"]) / BENCHMARK
    )
    items = pl.read_parquet(folder / "items.parquet", columns=["item_id", "sentence", "label"])
    predictions = pl.read_parquet(folder / "predictions.parquet", columns=["run", "item_id", "truncated"])
    rows = benchmark_rows(items, predictions).filter(pl.col("cut") | (not cut_only))
    rows = rows.sort("text_sha256").head(limit) if limit else rows
    parquet.save(scratch / "todo.parquet", rows.select(TODO.names()))
    reports = {}
    for key in keys:
        rnd = variant(MODES[key], running=running, draft=draft)
        start = time.perf_counter()
        work_on_gpu(rnd, scratch / "todo.parquet", scratch / f"{key}.parquet")
        seconds = time.perf_counter() - start
        results = pl.read_parquet(scratch / f"{key}.parquet")
        reports[key] = {**benchmark_report(rows, results), "speed": speed(results, seconds)}
    return reports
