"""The labelling run: prepare the sentences, answer them on every site's GPUs, score and publish them."""

from __future__ import annotations

import signal

import polars as pl
import pytest
from corpus import LIMIT
from lines import cpu

from pampa_assessment import settings

FOLDER = "eunis/sentences/yes/lfm25"


@pytest.fixture
def prepared(deployed):
    """Every site holds the model, the sentences and the legend."""
    deployed.job(cpu("prepare.sh llm"))
    return deployed


def answers(grid, name="gr-eval"):
    """The ids answered, in the results the controller collected."""
    folder = grid.cluster.home() / name / "results"
    return sorted(pl.read_parquet(folder / "*.parquet")["id"])


def published(grid):
    """The pull requests on the results, and that the last one holds the run."""
    pulls = grid.hub.pull_requests(settings.RESULTS_DATASET)
    assert f"{FOLDER}/llm/predictions.parquet" in grid.hub.files(settings.RESULTS_DATASET, pulls[-1])
    return pulls


def test_the_controller_answers_every_sentence_and_publishes_once(prepared):
    prepared.job(cpu("controller.sh"))
    assert len(answers(prepared)) == len(set(answers(prepared))) == LIMIT
    assert published(prepared) == ["refs/pr/1"]
    assert (prepared.cluster.home() / "gr-eval" / "PUBLISHED").exists()
    prepared.cluster.run_queue()  # the successor was cancelled, or leaves at once
    assert published(prepared) == ["refs/pr/1"]


def test_a_dead_worker_and_a_dead_controller_lose_no_answer(prepared):
    """A worker dies while it computes, and the controller at its walltime: its successor goes on."""
    prepared.cluster.lose_next_gpu_job()
    controller = prepared.cluster.run(prepared.cluster.submit(cpu("controller.sh")), walltime=90)
    prepared.cluster.run_queue()
    assert controller.status == -signal.SIGKILL
    killed = [job.name for job in prepared.cluster.jobs("Terminated") if job.status == -signal.SIGKILL]
    assert any(name.startswith("gr-w-") for name in killed)
    assert len(answers(prepared)) == len(set(answers(prepared))) == LIMIT
    assert published(prepared) == ["refs/pr/1"]


def test_a_controller_that_cannot_start_gives_up(prepared):
    """Without its image it fails at once, and so do its successors: three times, then no more."""
    for image in (prepared.cluster.root / "images").iterdir():
        image.unlink()
    prepared.cluster.submit(cpu("controller.sh"))
    ran = prepared.cluster.run_queue(limit=6)
    assert [job.status for job in ran] == [5, 5, 5, 1]
    assert "three fast failures in a row" in ran[-1].output()
