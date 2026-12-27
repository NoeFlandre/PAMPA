"""Label a sample of the PAMPA Corpus with the benchmark's model, through a private bucket.

plan    (CPU) sample rows, render one prompt per distinct text and tokenize it; upload both
work    (GPU) label the distinct texts with SGLang and the DSpark draft; upload the generations
report  compare each sampled row's decision with its existing ``landuse`` label
remove  delete the bucket

Nothing is written to the dataset: its existing labels are only read.
"""

import asyncio
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TypedDict

import polars as pl
from pampa_common import parquet
from pampa_common.digest import sha256_text
from pampa_common.log import stage
from pampa_common.rows import rows

from pampa_corpus import hub
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.label import attach, config, prompt, tokenizer, worker
from pampa_corpus.label.engine import SGLangEngine
from pampa_corpus.label.parse import parse_generation
from pampa_corpus.label.records import Generation

SAMPLE = "work/sample.parquet"  # id, text_sha256, landuse of every sampled row
TEXTS = "work/texts.parquet"  # text_sha256, text, input_ids of every distinct sampled text
RESULTS = "results/texts.parquet"  # one generation per distinct text, with its decision

Encoder = Callable[[list[str]], list[list[int]]]  # rendered prompts -> token ids


def plan(rows: pl.DataFrame, bucket: Bucket, scratch: Path, encode: Encoder) -> None:
    """Upload the sampled rows and one tokenized prompt per distinct text."""
    template = prompt.text()
    texts = rows["text"].unique(maintain_order=True).to_list()
    sample = pl.DataFrame(
        {
            "id": rows["id"],
            "text_sha256": [sha256_text(text) for text in rows["text"]],
            "landuse": rows["landuse"],
        }
    )
    with stage("prompts cut into tokens"):
        input_ids = encode([prompt.render(template, text) for text in texts])
    distinct = pl.DataFrame(
        {"text_sha256": [sha256_text(text) for text in texts], "text": texts, "input_ids": input_ids}
    )
    _put(bucket, scratch, sample, SAMPLE)
    _put(bucket, scratch, distinct, TEXTS)


def work(bucket: Bucket, scratch: Path, engine: worker.AsyncEngine) -> None:
    """Generate every distinct text of the plan with ``engine`` and upload the generations."""
    shard = _get(bucket, scratch, TEXTS)
    items = [
        worker.Item(row["text_sha256"], row["text"], row["input_ids"]) for row in shard.iter_rows(named=True)
    ]
    generations = asyncio.run(worker.label(engine, items))
    _put(bucket, scratch, _results(generations), RESULTS)


class Mismatch(TypedDict):
    """A sampled row whose decision is not its existing label."""

    id: str
    decision: str | None
    landuse: bool | None


class Report(TypedDict):
    """The agreement of a sample's decisions with the existing labels."""

    rows: int
    matches: int
    failed: int
    mismatches: list[Mismatch]


def report(bucket: Bucket, scratch: Path) -> Report:
    """Agreement of each sampled row's decision with its existing ``landuse`` label."""
    sample = _get(bucket, scratch, SAMPLE)
    results = _get(bucket, scratch, RESULTS).select("text_sha256", "decision")
    joined = sample.join(results, on="text_sha256", how="left")
    expected = pl.when(pl.col("landuse")).then(pl.lit("yes")).otherwise(pl.lit("no"))
    agrees = (pl.col("decision") == expected).fill_null(False)
    return {
        "rows": joined.height,
        "matches": joined.filter(agrees).height,
        "failed": joined.filter(pl.col("decision") == "failed").height,
        "mismatches": rows(joined.filter(~agrees).select("id", "decision", "landuse"), Mismatch),
    }


def remove(bucket: Bucket) -> None:
    """Delete the bucket and everything left in it."""
    bucket.remove()


def plan_corpus(bucket: Bucket, scratch: Path, sample: int, seed: int) -> None:
    """``plan`` on a sample of the corpus, tokenized with the benchmark's chat template."""
    bucket.create()
    encode = tokenizer.chat_encoder(config.MODEL_ID, config.MODEL_REVISION)
    plan(_corpus_sample(sample, seed, scratch / "corpus"), bucket, scratch, encode)


def work_on_gpu(bucket: Bucket, scratch: Path) -> None:
    """``work`` with the benchmark's SGLang engine; GPU memory is released at the end."""
    engine = SGLangEngine(config.engine_kwargs(), config.SAMPLING)
    try:
        work(bucket, scratch, engine)
    finally:
        engine.shutdown()


def spread(files: list[str], count: int) -> list[str]:
    """At most ``count`` of ``files``, evenly spaced from the first."""
    return files[:: max(1, len(files) // count)][:count]


def balanced(frame: pl.DataFrame, n: int, seed: int) -> pl.DataFrame:
    """``n`` rows of ``frame``, half labelled relevant (``landuse``) and half not, drawn with ``seed``."""
    half = n // 2
    relevant = frame.filter(pl.col("landuse")).sample(half, seed=seed)
    other = frame.filter(~pl.col("landuse")).sample(n - half, seed=seed)
    return pl.concat([relevant, other])


def _corpus_sample(n: int, seed: int, folder: Path) -> pl.DataFrame:
    """``n`` corpus rows, half labelled relevant and half not, from four data files spread over the repo."""
    rev = hub.revision(REPO)
    files = sorted(f for f in hub.list_files(REPO, rev) if f.startswith("data/") and f.endswith(".parquet"))
    hub.snapshot(REPO, rev, folder, [*spread(files, 4), f"{attach.folder(attach.CURRENT)}/decisions.parquet"])
    rows = (
        attach.corpus(folder, folder / "scratch").select("id", "text", "landuse").collect(engine="streaming")
    )
    return balanced(rows, n, seed)


def _results(generations: list[Generation]) -> pl.DataFrame:
    rows = []
    for generation in generations:
        verdict = parse_generation(generation.raw_output, truncated=generation.truncated)
        rows.append(
            {
                **asdict(generation),
                "decision": str(verdict.decision),
                "failure": None if verdict.failure is None else str(verdict.failure),
            }
        )
    return pl.from_dicts(
        rows,
        schema_overrides={
            "verify_steps": pl.Int64,
            "accepted_drafts": pl.Int64,
            "proposed_drafts": pl.Int64,
            "latency_s": pl.Float64,
            "failure": pl.String,
        },
    )


def _put(bucket: Bucket, scratch: Path, frame: pl.DataFrame, path: str) -> None:
    local = scratch / path
    local.parent.mkdir(parents=True, exist_ok=True)
    parquet.save(local, frame)
    bucket.put([(local, path)])


def _get(bucket: Bucket, scratch: Path, path: str) -> pl.DataFrame:
    local = scratch / "download" / path
    local.parent.mkdir(parents=True, exist_ok=True)
    bucket.get([(path, local)])
    return pl.read_parquet(local)
