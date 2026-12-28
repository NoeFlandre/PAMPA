"""The labelling jobs: the check of a round on a sample, and the scores of the rounds."""

from __future__ import annotations

import json

import polars as pl
import release
from lines import cpu, dispatch, gpu

from pampa_corpus.label import new

BUCKET = "LABEL_BUCKET=NoeFlandre/label-check"
FREE_GPUS = """
state: Alive
properties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO
"""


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


def test_new_sentences_are_labelled_by_jobs_that_can_die(corpus):
    release.propose_unlabelled(corpus.hub)
    corpus.survives(cpu("PR=2", "label_new_plan_job.sh"))
    corpus.cluster.run(corpus.cluster.submit(gpu("label_new_job.sh")), kill_after=2)
    corpus.cluster.sleep(2 * 3600)  # what the dead job had claimed is free again
    (corpus.cluster.root / "oarnodes-nancy").write_text(FREE_GPUS)
    corpus.job(dispatch("label.toml"))
    assert corpus.hub.bucket_files(new.BUCKET, "work/") == []
    corpus.survives(cpu("PR=2", "label_new_fill_job.sh"))
    made = pl.read_parquet(corpus.hub.read(release.REPO, release.shard("data/website/eng_Latn"), "refs/pr/2"))
    assert made["label_gemma4"].to_list()[-4:] == ["yes", "no", "yes", "yes"]
