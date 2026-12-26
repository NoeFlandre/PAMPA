"""The translation benchmark's jobs: plan what a model lacks, translate it, score it, publish it."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import polars as pl
import pytest
from lines import cpu, gpu
from release import REPO, parquet

from pampa_corpus.translation_benchmark import config, generate, jobs, testsets
from pampa_corpus.translation_benchmark.score import FLAGS

LANGUAGES = config.read_languages()
LLM = "qwen3.5-4b"
METRICS = Path(__file__).parents[2] / "scripts" / "translation_metrics.py"
MISSING = "fra_Latn"  # the language the two models have still to translate in FLORES+


def lines(benchmark: str, code: str, sentence: str) -> dict[str, bytes]:
    """The file of one language of a test set, with one sentence."""
    if benchmark == "flores_plus_devtest":
        return {f"devtest/{code}.jsonl": json.dumps({"id": 1, "text": sentence}).encode()}
    if benchmark == "ntrex_128":
        return {f"data/{code}/newstest.txt": sentence.encode()}
    if benchmark == "tatoeba_xen":
        rows = f"sourceLang\ttargetlang\tsourceString\ttargetString\n{code}\teng\t{sentence}\tA FOREST.\n"
        return {f"data/test/tatoeba-test.{code}-eng.tsv": rows.encode()}
    pair = {f"{code}-en": [{code: sentence, "en": "A FOREST."}]}
    return {f"{code}-en/test-00000-of-00001.parquet": parquet(pl.DataFrame(pair))}


def files_of(benchmark: str) -> dict[str, bytes]:
    """The files of a test set in every language it shares with the corpus, and in English."""
    files: dict[str, bytes] = {}
    for code in LANGUAGES[benchmark].drop_nulls().to_list():
        files |= lines(benchmark, code, "une forest.")
    if benchmark in testsets.ENGLISH:
        files |= lines(benchmark, "eng_Latn", "A FOREST.")
    return files


def published() -> dict[str, bytes]:
    """The score rows of every model: all there but the French of FLORES+ for the two models to run."""
    every = [
        (
            benchmark,
            row["corpus_lang"],
            row[benchmark],
            "1" if benchmark == "flores_plus_devtest" else "0",
            row["neural"],
        )
        for row in LANGUAGES.iter_rows(named=True)
        for benchmark in config.TESTSETS
        if row[benchmark]
    ]
    names = ["benchmark", "corpus_lang", "bench_lang", "segment_id", "neural_covered"]
    segments = pl.DataFrame(every, schema=names, orient="row").with_columns(
        source=pl.lit("une forest."),
        reference=pl.lit("A FOREST."),
        hypothesis=pl.lit("A FOREST."),
        finish_reason=pl.lit("stop"),
        chrf_pp=pl.lit(90.0),
        comet22=pl.when("neural_covered").then(0.8),
        metricx24=pl.when("neural_covered").then(2.0),
        detected_lang=pl.lit("eng_Latn"),
        truncated=pl.lit(value=False),
        **{flag: pl.lit(value=False) for flag in FLAGS},
    )
    files: dict[str, bytes] = {}
    models = config.read_models().sort("parameters", "model")["model"]
    for place, name in enumerate(models):  # the smaller, the better: no frontier made of ties
        run = generate.provenance(config.model(name), "NVIDIA L40S", ())
        rows = segments.with_columns(
            pl.col("chrf_pp", "comet22") * (1 - place / 100),
            pl.col("metricx24") * (1 + place / 100),
            **{key: pl.lit(value) for key, value in run.items()},
        )
        if name == config.NLLB:
            rows = rows.filter(pl.col("corpus_lang") != "fry_Latn")  # it does not know it
        if name in (config.NLLB, LLM):
            wanted = (pl.col("benchmark") == "flores_plus_devtest") & (pl.col("corpus_lang") == MISSING)
            rows = rows.filter(~wanted)
        for (benchmark,), part in rows.group_by("benchmark"):
            files[f"{jobs.FOLDER}/scores/{name}/{benchmark}.parquet"] = parquet(part)
    return files


@pytest.fixture
def benchmark(corpus):
    """The benchmark as published, its test sets and COMET's two models."""
    corpus.hub.publish(REPO, published())
    for name, (repo, revision) in testsets.REPOS.items():
        corpus.hub.publish(repo, files_of(name), tags=(revision,))
    pins = re.compile(r'^(?:COMET|XLMR), .* = "(.+)", "(.+)"$', re.MULTILINE)
    for repo, revision in pins.findall(METRICS.read_text()):
        files = {"checkpoints/model.ckpt": b"COMET", "config.json": b"{}"}
        corpus.hub.publish(repo, files, "model", tags=(revision,))
    return corpus


@pytest.fixture
def translated(benchmark):
    """The missing segments planned and translated."""
    benchmark.job(cpu("benchmark_plan_job.sh"))
    benchmark.job(gpu(f"MODEL={LLM}", "benchmark_translate_job.sh"))
    benchmark.job(gpu(f"MODEL={config.NLLB}", "benchmark_translate_job.sh"))
    return benchmark


def test_a_benchmark_plan_can_die_at_any_write(benchmark):
    benchmark.survives(cpu("benchmark_plan_job.sh"))
    work = benchmark.hub.bucket_files(jobs.BUCKET, "work/")
    assert f"work/{LLM}/flores_plus_devtest.{MISSING}.parquet" in work
    assert {path.split("/")[1] for path in work} == {LLM, config.NLLB}


def test_a_benchmark_translation_can_die_at_any_write(benchmark):
    benchmark.job(cpu("benchmark_plan_job.sh"))
    benchmark.survives(gpu(f"MODEL={LLM}", "benchmark_translate_job.sh"))


def test_the_metrics_can_die_at_any_write_then_the_rows_are_proposed(translated):
    translated.survives(gpu("BATCH=2", "benchmark_metrics_job.sh"))
    assert "nothing to score" in translated.job(gpu("benchmark_metrics_job.sh")).output()
    translated.job(cpu("benchmark_assemble_job.sh"))
    content = translated.hub.read(
        REPO, f"{jobs.FOLDER}/scores/{LLM}/flores_plus_devtest.parquet", "refs/pr/2"
    )
    row = pl.read_parquet(io.BytesIO(content)).filter(pl.col("corpus_lang") == MISSING)
    assert row["comet22"].to_list() == [0.5]
