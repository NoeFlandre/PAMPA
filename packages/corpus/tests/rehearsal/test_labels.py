"""The labelling jobs: the check of a round on a sample, and the repair of what it left undecided."""

from __future__ import annotations

import io
import json

import polars as pl
import pytest
import release
from lines import cpu, gpu
from release import REPO

from pampa_corpus.label import repair

BUCKET = "LABEL_BUCKET=NoeFlandre/label-check"
STAGING = "refs/pr/2"


def test_a_sample_is_labelled_and_compared(corpus):
    corpus.survives(cpu(f"{BUCKET} LABEL_SAMPLE=8", "label_plan_job.sh"))
    corpus.survives(gpu(BUCKET, "label_job.sh"))
    report = corpus.job(cpu(f"{BUCKET} LABEL_REMOVE=1 LABEL_AT_LEAST=1", "label_report_job.sh")).output()
    found = json.loads(report[report.index("{\n") : report.rindex("}") + 1])
    assert (found["rows"], found["matches"], found["failed"]) == (8, 8, 0)
    assert corpus.hub.state()["buckets"] == {}


@pytest.fixture
def staging(corpus):
    """The release before the repair, and the pull request its shards stage their results in."""
    release.publish_before_the_repair(corpus.hub)
    assert corpus.hub.open_pull_request(REPO) == 2
    return corpus


def staged(hub, kind: str) -> pl.DataFrame:
    """The results of one kind."""
    paths = [path for path in hub.files(REPO, STAGING) if path.startswith(f"repair/{kind}/")]
    return pl.concat(pl.read_parquet(io.BytesIO(hub.read(REPO, path, STAGING))) for path in paths)


def submit(grid, settings: str, first: int = 0, last: int = 1) -> None:
    """Submit the shards of a round from the frontend, as documented, and run them."""
    done = grid.cluster.shell(
        f"{settings} PR=2 COUNT=2 bash ~/pampa-src/scripts/g5k/repair_submit.sh {first} {last}"
    )
    assert done.returncode == 0, done.stderr
    for job in grid.cluster.run_queue():
        assert job.status == 0, job.output()


def test_every_failed_text_gets_a_decision(staging):
    staging.job(gpu("PR=2", "leftovers_plan_job.sh"))
    for name in ("gemma4", "lfm25"):
        submit(staging, f"ROUND={name}")
        submit(staging, f"ROUND={name} JOB=leftovers")
        submit(staging, f"ROUND={name} JOB=repair_residual")
        assert staged(staging.hub, name)["decision"].to_list() == ["yes"]
        assert set(staged(staging.hub, repair.LEFTOVER_KINDS[name])["decision"]) == {"yes", "no"}
        assert staged(staging.hub, f"{name}-residual").height == 0
    commits = staging.hub.messages(REPO, STAGING)
    submit(staging, "ROUND=gemma4")
    assert staging.hub.messages(REPO, STAGING) == commits, "a shard already staged is skipped"


def test_a_repair_shard_can_die_at_any_write(staging):
    settings = "ROUND=gemma4 PR=2 INDEX=0 COUNT=1"
    staging.survives(gpu("PR=2", "leftovers_plan_job.sh"))
    staging.survives(gpu(settings, "repair_job.sh"))
    staging.survives(gpu(settings, "leftovers_job.sh"))
    staging.survives(gpu(settings, "repair_residual_job.sh"))


def test_the_modes_are_scored_on_the_benchmark(staging):
    job = staging.job(gpu("MODES='gemma4 lfm25' LIMIT=2 RUNNING='64 0'", "repair_benchmark_job.sh"))
    assert job.output().count("peak_gpu_memory_mib=30000") == 2
