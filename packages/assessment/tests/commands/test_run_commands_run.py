"""The commands of one run, on a pool answered already: the controller, the scores and the publication."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import polars as pl
import pytest
from pools import root_of

from pampa_assessment import settings
from pampa_assessment.cli import answering
from pampa_assessment.layout import LLM_METRICS, LLM_PREDICTIONS

POOL = "eunis/sentences/yes/lfm25"
RESULTS = settings.RESULTS_DATASET
LATE = "item-00004.parquet"


@pytest.fixture
def root(every_pool, tmp_path, monkeypatch):
    """The run root of one pool, in a home of its own."""
    monkeypatch.setenv("HOME", str(tmp_path))
    return Path(shutil.copytree(root_of(every_pool, POOL), tmp_path / "gr-eval"))


class Sites:
    """The Grid'5000 sites as the controller sees them: Sophia is down, the others are idle.

    The last item is not in yet: it reaches an outbox after the first look at them.
    """

    def __init__(self, root: Path) -> None:
        self.results = root / "results"
        self.late = root.parent / LATE
        (self.results / LATE).rename(self.late)
        self.looks = 0

    def run(self, command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        """Answer one command of the controller, as `subprocess.run` does."""
        if "sophia" in command[-2]:
            raise subprocess.CalledProcessError(255, command)
        if command[0] == "rsync":
            self._collect()
        seen = {"queue": [], "claimed": {}, "outbox": [], "jobs": {}}
        return subprocess.CompletedProcess(command, 0, json.dumps(seen))

    def _collect(self) -> None:
        self.looks += 1
        if self.looks > len(settings.CLUSTERS):
            shutil.copy(self.late, self.results)


@pytest.fixture
def sites(root, monkeypatch):
    """`Sites` in place of ssh and rsync."""
    made = Sites(root)
    monkeypatch.setattr(subprocess, "run", made.run)
    monkeypatch.setattr(answering, "CYCLE_SECONDS", 0)
    return made


def test_control_waits_for_the_last_item_then_scores_and_publishes(results, sites, root, run):
    opened = len(results.pull_requests(RESULTS))
    run("control", "--root", root, "--hours", 1)
    status = json.loads((root / "status.json").read_text())
    assert (status["finished"], status["done"]) == (True, settings.LIMIT)
    assert "sophia" in status["unreachable"]
    assert (root / "PUBLISHED").exists()
    assert len(results.pull_requests(RESULTS)) == opened + 1


def test_control_can_score_without_publishing(results, sites, root, run):
    opened = len(results.pull_requests(RESULTS))
    run("control", "--root", root, "--hours", 1, "--no-publish")
    assert (root / "COLLECTED").exists()
    assert len(results.pull_requests(RESULTS)) == opened


def test_control_stops_when_its_time_is_over(results, sites, root, run):
    run("control", "--root", root, "--hours", 0)
    assert not (root / "status.json").exists()
    assert sites.looks == 0


def test_fetch_takes_the_published_answers_back_to_be_scored_again(results, root, run):
    published = pl.read_parquet(results.read(RESULTS, f"{POOL}/{LLM_METRICS}"))
    for folder in ("results", "final"):
        shutil.rmtree(root / folder)
    run("fetch", "--root", root)
    assert [path.name for path in (root / "results").iterdir()] == ["item-00000.parquet"]
    assert not (root / "published" / POOL / LLM_PREDICTIONS).exists()
    run("finalize", "--root", root)
    scored = pl.read_parquet(root / "final" / LLM_METRICS)
    assert scored.equals(published.select(scored.columns))  # the published table also names its inputs


def test_a_run_like_the_published_one_passes_the_check(results, root, run):
    said = run("answers-check", "--root", root, "--pool", POOL)
    assert said.count("PASS") == 2
    assert "NOTE: answers with the published words: 1.0000" in said


def test_a_shorter_sample_has_the_first_texts_of_the_published_one(results, root, tmp_path, run):
    run("knn-root", "--root", tmp_path / "short", "--pool", POOL, "--limit", 5)
    whole = pl.read_parquet(root / "order.parquet")
    assert pl.read_parquet(tmp_path / "short" / "order.parquet")["id"].to_list() == whole["id"].to_list()[:5]
