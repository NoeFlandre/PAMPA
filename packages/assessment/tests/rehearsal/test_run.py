"""The labelling run: prepare the sentences, answer them on every site's GPUs, score and publish them."""

from __future__ import annotations

import signal

import polars as pl
import pytest
from corpus import LIMIT
from lines import cpu, launcher

from pampa_assessment import settings

FOLDER = "eunis/sentences/yes/lfm25"


@pytest.fixture
def prepared(deployed):
    """Every site holds the model, the sentences and the legend."""
    deployed.job(cpu("prepare.sh llm"))
    return deployed


def answers(grid, name="gr-eval"):
    """The ids answered, in the results the launcher collected."""
    folder = grid.cluster.home() / name / "results"
    return sorted(pl.read_parquet(folder / "*.parquet")["id"])


def published(grid):
    """The pull requests on the results, and that the last one holds the run."""
    pulls = grid.hub.pull_requests(settings.RESULTS_DATASET)
    assert f"{FOLDER}/llm/predictions.parquet" in grid.hub.files(settings.RESULTS_DATASET, pulls[-1])
    return pulls


def jobs(grid, role):
    return [job for job in grid.cluster.jobs() if job.name.endswith(f".{role}")]


def test_the_launcher_answers_every_sentence_and_publishes_once(prepared):
    prepared.job(launcher())
    assert len(answers(prepared)) == len(set(answers(prepared))) == LIMIT
    assert published(prepared) == ["refs/pr/1"]
    assert (prepared.cluster.home() / "gr-eval" / "PUBLISHED").exists()
    assert prepared.cluster.run_queue() == []  # the successor was cancelled
    assert prepared.job(launcher()).output().count("already done") == 1  # started again by mistake
    assert published(prepared) == ["refs/pr/1"]


def test_a_dead_worker_and_a_dead_launcher_lose_no_answer(prepared):
    """A worker dies while it computes, and the launcher at its walltime: its successor goes on."""
    prepared.cluster.lose_next_gpu_job()
    prepared.cluster.run(prepared.cluster.submit(launcher()), walltime=90)
    prepared.cluster.run_queue()
    assert [job.status for job in jobs(prepared, "launcher")][:2] == [-signal.SIGKILL, 0]
    killed = [job.name for job in prepared.cluster.jobs("Terminated") if job.status == -signal.SIGKILL]
    assert any(not name.endswith(".launcher") for name in killed)
    assert len(answers(prepared)) == len(set(answers(prepared))) == LIMIT
    assert published(prepared) == ["refs/pr/1"]


def test_a_launcher_that_cannot_start_gives_up(prepared):
    """Without its image it fails at once, and so do its successors: five times, then no more."""
    for image in (prepared.cluster.root / "images").iterdir():
        image.unlink()
    prepared.cluster.submit(launcher())
    ran = prepared.cluster.run_queue(limit=6)
    assert len(ran) == 5
    assert all(job.status for job in ran)
    assert "5 launchers in a row failed" in ran[-1].output()
