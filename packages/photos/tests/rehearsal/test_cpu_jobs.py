"""The other steps: one command in a CPU job, and a command that waits for jobs."""

import signal

from pampa_photos.hub import REPO

LOGS = "-O pampa-logs/PAMPA-Photos/%jobid%.out -E pampa-logs/PAMPA-Photos/%jobid%.err"
CARD = "bash pampa/scripts/g5k/cpu_job.sh card"


def cpu(command):
    """The oarsub line of the documentation."""
    return f'oarsub -q abaca -p gpu_count=0 -l host=1,walltime=1:00 {LOGS} "{command}"'


def test_a_killed_card_job_can_run_again(dataset):
    dataset.job(cpu(CARD))
    assert dataset.hub.messages(REPO, "refs/pr/1") == ["Update the dataset card"]
    killed = dataset.cluster.run(dataset.cluster.submit(cpu(CARD)), kill_at="in_image python")
    assert killed.status == -signal.SIGKILL
    dataset.job(cpu(f"PHOTOS_PR=refs/pr/1 {CARD}"))
    assert dataset.hub.pull_requests(REPO) == ["refs/pr/1"]


def test_a_cpu_job_reports_a_command_that_fails(dataset):
    job = dataset.cluster.run(dataset.cluster.submit(cpu("bash pampa/scripts/g5k/cpu_job.sh nothing")))
    assert job.status != 0


def test_when_done_waits_for_the_jobs_then_runs_the_command(dataset):
    first = dataset.cluster.submit(cpu("sleep 100; echo first > order"))
    second = dataset.cluster.submit(cpu("sleep 300; echo second >> order"))
    wait = f'bash pampa/scripts/g5k/when_done.sh "{first.id} {second.id}" cat order'
    done = dataset.cluster.shell(wait)
    assert (done.returncode, done.stdout) == (0, "first\nsecond\n"), done.stderr
    late = dataset.cluster.shell(wait)
    assert (late.returncode, late.stdout) == (1, "")
    assert f"job {first.id} is not running or waiting" in late.stderr
