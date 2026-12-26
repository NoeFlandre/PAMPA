"""The jobs that embed a pull request's new sentences, killed at any write."""

from lines import cpu, gpu


def test_an_embedding_plan_can_die_at_any_write(translated):
    translated.survives(cpu("PR=1", "embed_plan_job.sh"))


def test_an_embedding_job_and_fill_can_die_at_any_write(translated):
    translated.job(cpu("PR=1", "embed_plan_job.sh"))
    translated.survives(gpu("embed_job.sh"))
    translated.survives(cpu("PR=1", "embed_fill_job.sh"))
