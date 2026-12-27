"""The labelling jobs: the check of a round on a sample, and the scores of the rounds."""

from __future__ import annotations

import json

import release
from lines import cpu, gpu

BUCKET = "LABEL_BUCKET=NoeFlandre/label-check"


def test_a_sample_is_labelled_and_compared(corpus):
    corpus.survives(cpu(f"{BUCKET} LABEL_SAMPLE=8", "label_plan_job.sh"))
    corpus.survives(gpu(BUCKET, "label_job.sh"))
    report = corpus.job(cpu(f"{BUCKET} LABEL_REMOVE=1 LABEL_AT_LEAST=1", "label_report_job.sh")).output()
    found = json.loads(report[report.index("{\n") : report.rindex("}") + 1])
    assert (found["rows"], found["matches"], found["failed"]) == (8, 8, 0)
    assert corpus.hub.state()["buckets"] == {}


def test_the_modes_are_scored_on_the_benchmark(corpus):
    release.publish_benchmark(corpus.hub)
    job = corpus.job(gpu("MODES='gemma4 lfm25' LIMIT=2 RUNNING='64 0'", "repair_benchmark_job.sh"))
    assert job.output().count("peak_gpu_memory_mib=30000") == 2
