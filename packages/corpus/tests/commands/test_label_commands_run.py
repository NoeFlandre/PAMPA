"""The commands that label sentences: the check of a round on a sample, and the scores of the rounds."""

from __future__ import annotations

import json

import release


def test_a_sample_is_labelled_and_compared(published, run, tmp_path):
    options = ("--bucket", "NoeFlandre/check", "--scratch", tmp_path)
    run("label-plan", *options, "--sample", 8)
    run("label-work", *options)
    found = json.loads(run("label-report", *options))
    assert (found["rows"], found["matches"], found["failed"]) == (8, 8, 0)
    assert "PASS: labels the same as published" in run("label-report", *options, "--at-least", 1)
    run("label-remove", "--bucket", "NoeFlandre/check")
    assert published.state()["buckets"] == {}


def _report(printed):
    """The JSON report that follows the lines of the log."""
    return json.loads(printed[printed.index("{") :])


def test_the_modes_are_scored_on_the_benchmark(published, run, tmp_path):
    release.publish_benchmark(published)
    modes = ("--mode", "gemma4", "--mode", "lfm25")
    report = _report(run("repair-benchmark", *modes, "--limit", 2, "--scratch", tmp_path / "first"))
    assert {name: found["all"]["items"] for name, found in report.items()} == {"gemma4": 2, "lfm25": 2}
    cut = _report(run("repair-benchmark", "--mode", "gemma4", "--cut-only", "--scratch", tmp_path / "cut"))
    assert cut["gemma4"]["all"]["items"] == 1
