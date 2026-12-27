"""dispatch_job.sh on the fake Grid'5000: it runs a project's GPU jobs, and gives up when it cannot."""

from __future__ import annotations

import pytest

CONFIG = """
name = "toy"
pending = "bash $HOME/toy/pending.sh"
job = "bash $HOME/toy/job.sh"
ready = "test -d $HOME/toy"

[limits]
per_site = 2
total = 4
besteffort = 4
per_item = 4
items_per_job = 1

[[sites]]
site = "nancy"
queue = "besteffort"
cluster = "gres"
gpu_model = "L40S"
memory_gb = 48
"""
PENDING = """
left=$(ls "$HOME/toy/left" | wc -l)
echo "[{\\"key\\": \\"toy\\", \\"memory_gb\\": 16, \\"remaining\\": $left, \\"fp16_ok\\": true}]"
"""
JOB = 'nvidia-smi --query-gpu=name --format=csv && rm "$HOME/toy/left/$(ls "$HOME/toy/left" | head -1)"\n'
FREE_GPU = """
state: Alive
properties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO
"""
LINE = (
    "oarsub -q abaca -p 'gpu_count=0' -l nodes=1,walltime=1:00 -O %jobid%.out -E %jobid%.err "
    '"bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh ~/toy/toy.toml"'
)


@pytest.fixture
def toy(grid):
    """A project of three one-job items, on a site with two free GPUs."""
    grid.clone("pampa-repo", "nancy")
    folder = grid.cluster.home() / "toy"
    (folder / "left").mkdir(parents=True)
    for name in ("a", "b", "c"):
        (folder / "left" / name).touch()
    for name, text in {"toy.toml": CONFIG, "pending.sh": PENDING, "job.sh": JOB}.items():
        (folder / name).write_text(text)
    (grid.cluster.root / "oarnodes-nancy").write_text(FREE_GPU * 2)
    return folder


def test_the_dispatcher_runs_the_jobs_until_nothing_is_pending(grid, toy):
    grid.job(LINE)
    assert not list((toy / "left").iterdir())
    assert [job.name for job in grid.cluster.jobs()] == ["", "toy", "toy", "toy"]
    log = grid.cluster.home() / "pampa-logs" / "dispatch" / "toy.log"
    assert "nothing pending; not resubmitting" in log.read_text()


def test_a_dispatcher_killed_halfway_is_followed_by_one_that_finishes(grid, toy):
    killed = grid.cluster.run(grid.cluster.submit(LINE), kill_at="timeout 3000")
    assert killed.status == -9
    grid.job(LINE)
    assert not list((toy / "left").iterdir())


def test_a_dispatcher_that_cannot_start_gives_up(grid, toy):
    (toy / "toy.toml").write_text("not TOML")
    grid.cluster.submit(LINE)
    grid.cluster.run_queue(limit=10)
    log = grid.cluster.home() / "pampa-logs" / "dispatch" / "toy.log"
    assert "5 dispatchers in a row stopped at once" in log.read_text()


def test_the_dispatcher_starts_at_noon_whatever_the_time_of_the_test(grid):
    """In the hour before 09:00 or 19:00 it submits no job to the default queue, and a test would wait."""
    code = "from pampa_common.dispatch.policy import paris_now; print(paris_now().hour)"
    done = grid.cluster.shell(f"{grid.cluster.python()} -c '{code}'")
    assert done.stdout.strip() == "12", done.stderr
