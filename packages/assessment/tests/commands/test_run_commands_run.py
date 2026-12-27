"""The commands of one run, on a pool answered already: the launcher, the scores and the publication."""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from pampa_common.dispatch.grid import GridError
from pampa_common.dispatch.launcher import HAND_OVER
from pampa_common.dispatch.relay import STATE_DIR
from pools import root_of

from pampa_assessment import settings
from pampa_assessment.cli import answering
from pampa_assessment.layout import LLM_METRICS, LLM_PREDICTIONS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pampa_common.dispatch.oar import Job, Request

POOL = "eunis/sentences/yes/lfm25"
RESULTS = settings.RESULTS_DATASET
LATE = "item-00004.parquet"


@pytest.fixture
def root(every_pool, tmp_path, monkeypatch):
    """The run root of one pool, in a home of its own."""
    monkeypatch.setenv("HOME", str(tmp_path))
    return Path(shutil.copytree(root_of(every_pool, POOL), tmp_path / "gr-eval"))


class Sites:
    """The Grid'5000 sites as the launcher sees them: Sophia is down, the others are idle and take no job.

    The last item is not in yet: it reaches an outbox after the first look at them.
    """

    def __init__(self, root: Path) -> None:
        self.late = root.parent / LATE
        (root / "results" / LATE).rename(self.late)
        self.looks: Counter[str] = Counter()

    def jobs(self, site: str) -> list[Job]:
        """No job of the user, on the sites that answer."""
        if site == "sophia":
            raise GridError("sophia: no answer")
        return []

    def room_gb(self, _site: str) -> float:
        """Every home has room."""
        return math.inf

    def folder(self, site: str, root: str, command: str, items: Sequence[str] = ()) -> dict[str, Any]:
        """An empty folder of work, but for the last item in the outbox from the second look on."""
        assert (root, command, items) == ("gr-eval", "snapshot", ())
        self.looks[site] += 1
        return {"outbox": [LATE] if self.looks[site] > 1 else []}

    def pull(self, site: str, source: str, dest: Path) -> None:
        """Copy the last item."""
        shutil.copy(self.late, dest)

    def submit(self, site: str, request: Request) -> None:
        """Every job is refused."""


@pytest.fixture
def sites(root, monkeypatch):
    """`Sites` in place of ssh and rsync."""
    made = Sites(root)
    monkeypatch.setattr(answering, "Grid", lambda: made)
    return made


def dispatch(root: Path, minutes: float, *options: str) -> tuple[object, ...]:
    """The launcher's command, without a wait between two looks."""
    named = ("--root", root, "--name", "run", "--budget-minutes", minutes, "--poll-seconds", 0)
    return "dispatch", *named, *options


def test_the_launcher_waits_for_the_last_item_then_scores_and_publishes(results, sites, root, run):
    opened = len(results.pull_requests(RESULTS))
    run(*dispatch(root, 60))
    status = json.loads((root.parent / STATE_DIR / "run.status.json").read_text())
    assert (status["done"], status["total"]) == (5, 5)
    assert status["silent"] == ["sophia"]
    assert (root / "PUBLISHED").exists()
    assert len(results.pull_requests(RESULTS)) == opened + 1


def test_the_launcher_can_score_without_publishing(results, sites, root, run):
    opened = len(results.pull_requests(RESULTS))
    run(*dispatch(root, 60, "--no-publish"))
    assert (root / "COLLECTED").exists()
    assert len(results.pull_requests(RESULTS)) == opened


def test_the_launcher_stops_when_its_time_is_over(results, sites, root, run):
    run(*dispatch(root, 0), code=HAND_OVER)
    assert not (root / "COLLECTED").exists()
    assert not sites.looks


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


def test_a_broken_sample_only_lacks_the_classes_of_its_last_text(results, tmp_path, run):
    order = tmp_path / "short" / "order.parquet"
    run("knn-root", "--root", order.parent, "--pool", POOL, "--limit", 5)
    whole = pl.read_parquet(order)
    run("knn-root", "--root", order.parent, "--pool", POOL, "--limit", 5, "--broken")
    broken = pl.read_parquet(order)
    assert broken["gold_codes"].is_null().to_list() == [False] * 4 + [True]
    assert broken.head(4).equals(whole.head(4))
    assert broken.drop("gold_codes").equals(whole.drop("gold_codes"))
