"""The jobs that translate and embed a pull request's new sentences, up to the last commit."""

from __future__ import annotations

import io

import polars as pl
from lines import cpu, dispatch, gpu
from pampa_common.dispatch.launcher import GAPS
from pampa_common.dispatch.worksite import MAX_CRASHES
from release import REPO, parquet, shard

PULL = "refs/pr/1"
TRANSLATION = "NoeFlandre/georeset-translation"
FREE_GPUS = """
state: Alive
properties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO
"""


def table(hub, path: str) -> pl.DataFrame:
    """A file of the pull request."""
    return pl.read_parquet(io.BytesIO(hub.read(REPO, path, PULL)))


def test_the_new_rows_are_translated_then_embedded(planned):
    (planned.cluster.root / "oarnodes-nancy").write_text(FREE_GPUS)
    planned.job(dispatch("translate.toml"))
    planned.job(cpu("PR=1", "translate_fill_job.sh"))
    french = table(planned.hub, shard("data/wikipedia/fra_Latn"))
    assert french["translation"].null_count() == 0
    assert french["text_en"].to_list()[-3:] == [f"UNE NOUVELLE FOREST {i}." for i in range(3)]

    planned.job(cpu("PR=1", "embed_plan_job.sh"))
    planned.job(dispatch("embed.toml"))
    planned.job(cpu("PR=1", "embed_fill_job.sh"))
    for folder, new in (("embeddings", 6), ("embeddings_en", 5)):
        files = sorted(path for path in planned.hub.files(REPO, PULL) if path.startswith(f"{folder}/"))
        kept = sum(table(planned.hub, path).height for path in files)
        assert kept == {"embeddings": 168, "embeddings_en": 84}[folder] + new


def test_the_translation_goes_on_after_its_launcher_and_a_gpu_job_died(planned):
    (planned.cluster.root / "oarnodes-nancy").write_text(FREE_GPUS)
    planned.cluster.run(planned.cluster.submit(gpu("translate_job.sh")), kill_after=1)
    planned.cluster.sleep(2 * 3600)  # what the dead job had claimed is free again
    launcher = planned.cluster.run(planned.cluster.submit(dispatch("translate.toml")), kill_at="pampa-corpus")
    assert launcher.status == -9
    planned.cluster.run_queue()
    assert planned.hub.bucket_files(TRANSLATION, "work/") == []


def test_a_shard_that_crashes_every_job_is_given_up_until_the_next_start(planned):
    (planned.cluster.root / "oarnodes-nancy").write_text(FREE_GPUS)
    planned.cluster.crash_gpu_jobs("neue forest")
    launcher = planned.cluster.run(planned.cluster.submit(dispatch("translate.toml")))
    assert launcher.status == GAPS, launcher.output()
    assert planned.hub.bucket_files(TRANSLATION, "work/") == ["work/deu_Latn/00000.parquet"]
    assert "given up, tried again by the next start: deu_Latn/00000\n" in launcher.output()
    crashed = [job for job in planned.cluster.jobs("Terminated") if job.gpu and job.status]
    assert len(crashed) == MAX_CRASHES

    planned.cluster.crash_gpu_jobs("")
    again = planned.cluster.run(planned.cluster.submit(dispatch("translate.toml")))
    assert again.status == 0, again.output()
    assert planned.hub.bucket_files(TRANSLATION, "work/") == []


def test_no_job_goes_to_a_site_whose_storage_is_nearly_full(planned):
    (planned.cluster.root / "oarnodes-nancy").write_text(FREE_GPUS)
    planned.cluster.fill_home("nancy", 24.5)
    waiting = planned.cluster.run(planned.cluster.submit(dispatch("translate.toml")), walltime=3600)
    assert "nothing new there, storage nearly full: nancy" in waiting.output()
    assert not [job for job in planned.cluster.jobs() if job.gpu]
    planned.cluster.fill_home("nancy", 3)
    planned.cluster.run_queue()
    assert planned.hub.bucket_files(TRANSLATION, "work/") == []


def test_a_planning_job_can_die_at_any_write(corpus):
    corpus.survives(cpu("PR=1 WORKERS=1", "plan_job.sh"))


def test_a_translation_job_can_die_at_any_write(planned):
    planned.survives(gpu("translate_job.sh"))
    assert planned.hub.bucket_files(TRANSLATION, "work/") == []


def test_a_translation_fill_can_die_at_any_write(planned):
    planned.job(gpu("translate_job.sh"))
    planned.survives(cpu("PR=1", "translate_fill_job.sh"))


def test_the_language_of_the_translations_is_checked_again(corpus):
    data = corpus.hub.read(REPO, shard("data/wikipedia/fra_Latn"))
    wrong = pl.read_parquet(io.BytesIO(data)).with_columns(text_en=pl.col("text_en").str.to_lowercase())
    files = {path: corpus.hub.read(REPO, path) for path in corpus.hub.files(REPO)}
    corpus.hub.publish(REPO, files | {shard("data/wikipedia/fra_Latn"): parquet(wrong)})
    corpus.job(cpu("WORKERS=1", "translate_recheck_job.sh"))
    checked = pl.read_parquet(
        io.BytesIO(corpus.hub.read(REPO, shard("data/wikipedia/fra_Latn"), "refs/pr/2"))
    )
    flags = ["untranslated_copy", "wrong_language"]
    assert checked["translation_flags"].to_list() == [flags] * checked.height
