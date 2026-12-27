"""The commands that label sentences: the check of a round on a sample, and the repair of what it left."""

from __future__ import annotations

import json

import polars as pl
import pytest
import release
from release import REPO

from pampa_corpus.label import repair

STAGING = "refs/pr/2"


def test_a_sample_is_labelled_and_compared(published, run, tmp_path):
    options = ("--bucket", "NoeFlandre/check", "--scratch", tmp_path)
    run("label-plan", *options, "--sample", 8)
    run("label-work", *options)
    found = json.loads(run("label-report", *options))
    assert (found["rows"], found["matches"], found["failed"]) == (8, 8, 0)
    assert "PASS: labels the same as published" in run("label-report", *options, "--at-least", 1)
    run("label-remove", "--bucket", "NoeFlandre/check")
    assert published.state()["buckets"] == {}


@pytest.fixture
def staging(published, run):
    """The release before the repair, and the pull request its shards stage their results in."""
    release.publish_before_the_repair(published)
    assert run("repair-open") == "2\n"
    return published


def staged(hub, kind: str) -> pl.DataFrame:
    """The results of one kind."""
    paths = [path for path in hub.files(REPO, STAGING) if path.startswith(f"repair/{kind}/")]
    return pl.concat(pl.read_parquet(hub.read(REPO, path, STAGING)) for path in paths)


def test_every_failed_text_gets_a_decision(staging, run, tmp_path):
    run("leftovers-plan", "--pr", 2, "--scratch", tmp_path / "plan")
    commands = [
        (command, "--pr", 2, "--index", 0, "--count", 1, "--round", name)
        for command in ("repair-shard", "leftovers-shard", "repair-residual")
        for name in ("gemma4", "lfm25")
    ]
    for number, command in enumerate(commands):
        run(*command, "--scratch", tmp_path / str(number))
    for name in ("gemma4", "lfm25"):
        assert staged(staging, name)["decision"].to_list() == ["yes"]
        assert set(staged(staging, repair.LEFTOVER_KINDS[name])["decision"]) == {"yes", "no"}
        assert staged(staging, f"{name}-residual").height == 0
    assert staged(staging, "gemma4-reread").height == 1

    commits = staging.messages(REPO, STAGING)
    for command in commands:
        run(*command, "--scratch", tmp_path / "again")
    assert staging.messages(REPO, STAGING) == commits, "a shard already staged is skipped"
    assert not (tmp_path / "again").exists()


def test_the_leftovers_can_be_split_without_a_gpu(staging, run, tmp_path, monkeypatch):
    monkeypatch.setenv("REHEARSAL_GPU", "")
    run("leftovers-plan", "--pr", 2, "--scratch", tmp_path)
    sentences = pl.read_parquet(staging.read(REPO, f"{repair.LEFTOVERS}/rows.parquet", STAGING))
    assert {"Une page.", "Elle parle du lieu.", "petite forest"} == set(sentences["text"])


def _report(printed):
    """The JSON report that follows the lines of the log."""
    return json.loads(printed[printed.index("{") :])


def test_the_modes_are_scored_on_the_benchmark(staging, run, tmp_path):
    modes = ("--mode", "gemma4", "--mode", "lfm25")
    report = _report(run("repair-benchmark", *modes, "--limit", 2, "--scratch", tmp_path / "first"))
    assert {name: found["all"]["items"] for name, found in report.items()} == {"gemma4": 2, "lfm25": 2}
    cut = _report(run("repair-benchmark", "--mode", "gemma4", "--cut-only", "--scratch", tmp_path / "cut"))
    assert cut["gemma4"]["all"]["items"] == 1
