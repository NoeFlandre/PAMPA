"""The translation benchmark's commands: plan what a model lacks, translate it, join its scores, propose."""

from __future__ import annotations

import polars as pl
import pytest
from pampa_common.failures import CannotRunError
from release import REPO
from test_benchmark import LLM, MISSING, files_of
from test_benchmark import published as scores

from pampa_corpus.translation_benchmark import config, jobs, testsets


@pytest.fixture
def benchmark(published):
    """The benchmark as published, and its test sets."""
    published.publish(REPO, scores())
    for name, (repo, revision) in testsets.REPOS.items():
        published.publish(repo, files_of(name), tags=(revision,))
    return published


def test_what_two_models_lack_is_translated_scored_and_proposed(benchmark, run, tmp_path):
    assert f"{LLM}: 1\n" in run("benchmark-plan", "--scratch", tmp_path / "plan")
    work = benchmark.bucket_files(jobs.BUCKET, "work/")
    assert {path.split("/")[1] for path in work} == {LLM, config.NLLB}
    run("benchmark-plan", "--scratch", tmp_path / "again")
    assert benchmark.bucket_files(jobs.BUCKET, "work/") == work

    model = tmp_path / "nllb"
    model.mkdir()
    (model / "model.bin").touch()
    for name, options in ((LLM, ()), (config.NLLB, ("--nllb", model))):
        run("benchmark-translate", "--model", name, "--scratch", tmp_path / name, *options)
    assert benchmark.bucket_files(jobs.BUCKET, "work/") == []

    fetched = run("benchmark-fetch", "results", tmp_path / "in").split()
    assert len(fetched) == len(work)
    for path in fetched:  # what `scripts/translation_metrics.py` adds in its own environment
        scored = pl.read_parquet(path).with_columns(comet22=pl.lit(0.5), metricx24=pl.lit(1.0))
        scored.write_parquet(path)
    run("benchmark-put", tmp_path / "in" / "results", "scored")
    assert run("benchmark-fetch", "results", tmp_path / "in") == ""

    run("benchmark-assemble", "--scratch", tmp_path / "assemble", "--out", tmp_path / "out")
    path = f"{jobs.FOLDER}/scores/{LLM}/flores_plus_devtest.parquet"
    rows = pl.read_parquet(benchmark.read(REPO, path, "refs/pr/2")).filter(pl.col("corpus_lang") == MISSING)
    assert rows["comet22"].to_list() == [0.5]


def test_nllb_needs_its_converted_model(benchmark, run, tmp_path):
    with pytest.raises(CannotRunError, match="CTranslate2 conversion"):
        run("benchmark-translate", "--model", config.NLLB, "--scratch", tmp_path)


def test_a_test_set_that_differs_from_the_published_segments_is_refused(benchmark, run, tmp_path):
    changed = {path: benchmark.read(REPO, path) for path in benchmark.files(REPO)}
    path = f"{jobs.FOLDER}/scores/{LLM}/ntrex_128.parquet"
    other = pl.read_parquet(changed[path]).with_columns(source=pl.lit("autre"))
    other.write_parquet(tmp_path / "other.parquet")
    benchmark.publish(REPO, changed | {path: (tmp_path / "other.parquet").read_bytes()})
    with pytest.raises(ValueError, match="differ from the test sets"):
        run("benchmark-plan", "--scratch", tmp_path / "plan")
    assert benchmark.bucket_files(jobs.BUCKET) == []
