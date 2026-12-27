"""Score both labelling rounds on the relevance benchmark, and time them (GPU job).

Each round runs in the mode that the label repair of v4.0 chose with these scores (ADR 0004): Gemma as its
round ran, LFM2.5 sampled on what it failed. Gemma can also be scored greedy, without thinking.
The repair itself is done and its code is in git history (``docs/pipeline.md``, "Repairing failed labels").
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

TODO = pl.Schema({"text_sha256": pl.String, "text": pl.String})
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
    """A labelling round as the benchmark scores it: model, chat template, sampling and thinking markers."""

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


# Every mode the benchmark can score: the rounds, and Gemma greedy without thinking.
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

# The relevance benchmark the rounds were chosen on, in this dataset, at the revision that holds it.
BENCHMARK = "benchmarks/relevance"
BENCHMARK_REVISION = hub.Revision("e2faa73bd86931ce9fe89ceb9bbc6c067be651fc")
BENCHMARK_RUN = "LiquidAI__LFM2.5-2.6B+DSpark-throughput-b16"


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
