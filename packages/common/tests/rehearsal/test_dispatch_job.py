"""dispatch_job.sh on the fake Grid'5000: it runs a project's GPU jobs to the end, whatever dies meanwhile."""

from __future__ import annotations

import pytest

from pampa_common.dispatch.launcher import GAPS

CONFIG = """
name = "toy"
pending = "bash $HOME/toy/pending.sh"
job = "bash $HOME/toy/job.sh"
ready = "test -d $HOME/toy"
logs = "pampa-logs/toy"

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
PENDING = r"""
left=$(ls "$HOME/toy/left" | wc -l)
printf '[{"key": "toy", "memory_gb": 16, "remaining": %d, "done": %d, "fp16_ok": true}]' "$left" $((3 - left))
"""
JOB = """
nvidia-smi --query-gpu=name --format=csv
for item in "$HOME"/toy/left/*; do rm "$item" 2>/dev/null && exit; done  # two jobs may run at once
"""
FREE_GPU = """
state: Alive
properties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO
"""
LINE = "bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh start ~/toy/toy.toml"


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


def ended(grid, name):
    """How the jobs of this name ended, in their order."""
    return [(job.state, job.status) for job in grid.cluster.jobs() if job.name == name]


def test_the_launcher_runs_the_jobs_until_nothing_is_pending(grid, toy):
    grid.job(LINE)
    assert not list((toy / "left").iterdir())
    assert ended(grid, "toy.gres") == [("Terminated", 0)] * 3
    assert ended(grid, "toy.launcher") == [("Terminated", 0), ("Error", None)]  # the successor was cancelled


def test_a_launcher_killed_halfway_is_followed_by_the_one_it_queued(grid, toy):
    dies_once = '[ "$(ls "$HOME/toy/left" | wc -l)" = 1 ] && mkdir "$HOME/toy/died" && kill -9 0\n'
    (toy / "pending.sh").write_text(dies_once + PENDING)
    killed = grid.cluster.run(grid.cluster.submit(LINE))
    assert killed.status == -9
    assert len(list((toy / "left").iterdir())) == 1
    grid.cluster.run_queue()
    assert not list((toy / "left").iterdir())
    assert ended(grid, "toy.launcher") == [("Terminated", -9), ("Terminated", 0), ("Error", None)]


def test_jobs_that_die_are_replaced(grid, toy):
    (toy / "job.sh").write_text(f'mkdir "$HOME/toy/died" 2>/dev/null && kill -9 $$\n{JOB}')
    grid.cluster.submit(LINE)
    grid.cluster.run_queue()
    assert not list((toy / "left").iterdir())
    assert sorted(status for _, status in ended(grid, "toy.gres")) == [-9, 0, 0, 0]


def test_a_full_site_is_waited_for(grid, toy):
    free = grid.cluster.root / "oarnodes-nancy"
    free.unlink()
    third_look = f"""
    echo >> "$HOME/toy/looks"
    [ "$(wc -l < "$HOME/toy/looks")" = 3 ] && echo "{FREE_GPU}" > "{free}"
    """
    (toy / "pending.sh").write_text(third_look + PENDING)
    grid.job(LINE)
    assert not list((toy / "left").iterdir())


def test_a_silent_site_does_not_stop_the_others(grid, toy):
    silent = CONFIG[CONFIG.index("[[sites]]") :].replace("nancy", "strasbourg")  # no such host in the fake
    (toy / "toy.toml").write_text(CONFIG + silent)
    grid.job(LINE)
    assert not list((toy / "left").iterdir())
    assert "strasbourg" in grid.cluster.jobs()[0].output()


def test_a_launcher_that_cannot_start_gives_up(grid, toy):
    (toy / "toy.toml").write_text("not TOML")
    grid.cluster.submit(LINE)
    grid.cluster.run_queue(limit=10)
    launchers = [job for job in grid.cluster.jobs() if job.name == "toy.launcher"]
    assert ended(grid, "toy.launcher") == [("Terminated", 1)] * 5 + [("Error", None)]
    assert "5 launchers in a row failed" in launchers[4].output()


def test_a_nearly_full_site_gets_no_job_until_there_is_room(grid, toy):
    grid.cluster.fill_home("nancy", 24.5)
    first_look = f"""
    [ -e "$HOME/toy/looked" ] && rm -f "{grid.cluster.root}/quota-nancy"
    ls "$HOME/toy/left" > "$HOME/toy/looked"
    """
    (toy / "pending.sh").write_text(first_look + PENDING)
    grid.job(LINE)
    assert not list((toy / "left").iterdir())
    assert "nothing new there, storage nearly full: nancy" in grid.cluster.jobs()[0].output()


def test_work_given_up_is_listed_and_tried_again_by_the_next_start(grid, toy):
    """The project of `toy` leaves item b out until it is told to try again."""
    (toy / "pending.sh").write_text("""
    [ "${1:-}" = --try-again ] && touch "$HOME/toy/again"
    left=$(ls "$HOME/toy/left" | grep -cv b)
    given_up='"b"'
    [ -e "$HOME/toy/again" ] && left=$(ls "$HOME/toy/left" | wc -l) && given_up=
    printf '[{"key": "toy", "memory_gb": 16, "remaining": %d, "done": 0,' "$left"
    printf '"given_up": [%s]}]' "$given_up"
    """)
    (toy / "job.sh").write_text("""
    nvidia-smi --query-gpu=name --format=csv
    for item in $(ls "$HOME/toy/left" | grep "$([ -e "$HOME/toy/again" ] && echo . || echo '[ac]')"); do
        rm "$HOME/toy/left/$item" 2>/dev/null && exit
    done
    """)
    ended_with_gaps = grid.cluster.run(grid.cluster.submit(LINE))
    assert ended_with_gaps.status == GAPS
    assert "given up, tried again by the next start: b" in ended_with_gaps.output()
    assert [path.name for path in (toy / "left").iterdir()] == ["b"]
    assert not grid.cluster.jobs("Waiting")
    again = grid.cluster.run(grid.cluster.submit(LINE))
    assert again.status == 0
    assert not list((toy / "left").iterdir())


def test_the_dispatcher_starts_at_noon_whatever_the_time_of_the_test(grid):
    """In the hour before 09:00 or 19:00 it submits no job to the default queue, and a test would wait."""
    code = "from pampa_common.dispatch.policy import paris_now; print(paris_now().hour)"
    done = grid.cluster.shell(f"{grid.cluster.python()} -c '{code}'")
    assert done.stdout.strip() == "12", done.stderr
