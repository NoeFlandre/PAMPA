import subprocess
from datetime import timedelta

import pytest

from pampa_common.dispatch import grid as module
from pampa_common.dispatch.grid import Grid, GridError
from pampa_common.dispatch.oar import Job, Request

REQUEST = Request("p.gres", "bash job.sh", "abaca", "gpu=1", "cluster='gres'", timedelta(hours=1), "logs/P")


class Runner:
    """Answers every command with `answer`, or fails with `error`."""

    def __init__(self, answer="", error=None):
        self.answer, self.error, self.calls = answer, error, []

    def __call__(self, argv, stdin):
        self.calls.append((list(argv), stdin))
        if self.error:
            raise self.error
        return self.answer


def failed(status, stderr=""):
    return subprocess.CalledProcessError(status, ["ssh"], "", stderr)


def test_a_command_runs_on_the_frontend_of_the_site():
    runner = Runner("hello\n")
    assert Grid(runner).on("nancy", "echo hello", "in") == "hello\n"
    assert runner.calls == [([*module.SSH, "nancy.grid5000.fr", "echo hello"], "in")]


@pytest.mark.parametrize("error", [failed(255, "no route\n"), subprocess.TimeoutExpired(["ssh"], 300)])
def test_a_site_that_does_not_answer_raises(error):
    with pytest.raises(GridError, match=r"no route|timed out"):
        Grid(Runner(error=error)).jobs("nancy")


def test_the_jobs_of_a_site_are_read_and_an_unreadable_list_raises():
    runner = Runner('{"3": {"name": "a", "state": "Running"}}')
    assert Grid(runner).jobs("nancy") == [Job(3, "a", "Running", "default")]
    assert runner.calls[0][0][-1] == "oarstat -u -J"
    with pytest.raises(GridError, match="unreadable job list"):
        Grid(Runner("oops")).jobs("nancy")


def test_free_gpus_are_counted():
    text = "state: Alive\nproperties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO\n"
    runner = Runner(text)
    assert Grid(runner).free_gpus("nancy") == {"gres|L40S": 1}
    assert runner.calls[0][0][-1] == "oarnodes"


def test_a_check_passes_or_not():
    runner = Runner("yes\n")
    assert Grid(runner).passes("nancy", "test -d x")
    assert runner.calls[0][0][-1] == "if test -d x; then echo yes; fi"
    assert not Grid(Runner("")).passes("nancy", "test -d x")


def test_the_usage_policy_check_is_one_line():
    runner = Runner("fine\n")
    assert Grid(runner).usage("nancy") == "fine"
    assert runner.calls[0][0][-1] == "usagepolicycheck --sites nancy 2>&1 | tail -1"


def test_a_job_is_submitted_with_its_log_folder():
    runner = Runner("OAR_JOB_ID=12\n")
    assert Grid(runner).submit("nancy", REQUEST) == 12
    line = runner.calls[0][0][-1]
    assert line.startswith("mkdir -p logs/P && oarsub -q abaca -n p.gres -p 'cluster='\"'\"'gres'\"'\"''")
    assert line.endswith("'bash job.sh'")


def test_a_refused_job_has_no_id_and_is_no_silence():
    assert Grid(Runner(error=failed(1, "not enough resources"))).submit("nancy", REQUEST) is None
    assert Grid(Runner("nothing")).submit("nancy", REQUEST) is None


@pytest.mark.parametrize("error", [failed(255), subprocess.TimeoutExpired(["ssh"], 300)])
def test_a_submission_without_an_answer_raises(error):
    with pytest.raises(GridError, match="nancy"):
        Grid(Runner(error=error)).submit("nancy", REQUEST)


def test_jobs_are_cancelled_together():
    runner = Runner()
    Grid(runner).cancel("nancy", [1, 2])
    assert runner.calls[0][0][-1] == "oardel 1 2"


def test_a_work_folder_command_runs_with_the_python_of_the_frontend(tmp_path):
    def frontend(argv, stdin):
        assert argv[-1] == "python3 -"
        return subprocess.run(
            ["python3", "-"], input=stdin, capture_output=True, text=True, check=True, cwd=tmp_path
        ).stdout

    grid = Grid(frontend)
    assert grid.folder("nancy", "work", "enqueue", ["a/it's.parquet"]) == {}
    assert (tmp_path / "work/queue/a/it's.parquet").exists()
    assert grid.folder("nancy", "work", "snapshot")["queue"] == ["a/it's.parquet"]


def test_an_unreadable_work_folder_raises():
    with pytest.raises(GridError, match="unreadable work folder"):
        Grid(Runner("oops")).folder("nancy", "work", "snapshot")


def test_results_are_pulled_and_code_is_pushed(tmp_path):
    runner = Runner()
    grid = Grid(runner)
    grid.pull("nancy", "work/outbox", tmp_path)
    grid.push_code("nancy", tmp_path, "code")
    (pull, _), (push, _) = runner.calls
    shell = " ".join(module.SSH)
    assert pull[:4] == push[:4] == ["rsync", "-a", "-e", shell]
    assert pull[4:] == [
        *("--ignore-existing", "--exclude=.*", "nancy.grid5000.fr:work/outbox/", f"{tmp_path}/"),
    ]
    assert push[4:6] == ["--delete", "--copy-unsafe-links"]  # a site gets the scripts shared through links
    assert push[6:-2] == [f"--exclude={name}" for name in module.NOT_CODE]
    assert push[-2:] == [f"{tmp_path}/", "nancy.grid5000.fr:code/"]


def test_the_default_runner_gives_the_output_of_a_command():
    assert module.run(["cat"], "text") == "text"
    with pytest.raises(subprocess.CalledProcessError):
        module.run(["false"], "")


def test_the_room_left_in_a_home_is_read_and_an_unreadable_answer_raises():
    runner = Runner("nfs:/home/me  9000000  25000000  100000000  12  0  0\n")
    assert Grid(runner).room_gb("nancy") == 16.0
    assert runner.calls[0][0][-1] == "quota -w 2>&1 || true"
    with pytest.raises(GridError, match="nancy: unreadable storage quota"):
        Grid(Runner("bash: quota: command not found")).room_gb("nancy")


QUOTA = "nfs:/home/me  9000000  25000000  100000000  12  0  0\n"


@pytest.mark.parametrize(
    ("answer", "ask"),
    [
        ("{}", lambda grid: grid.jobs("nancy")),
        ("", lambda grid: grid.free_gpus("nancy")),
        ("", lambda grid: grid.passes("nancy", "true")),
        ("", lambda grid: grid.usage("nancy")),
        (QUOTA, lambda grid: grid.room_gb("nancy")),
        ("", lambda grid: grid.submit("nancy", REQUEST)),
        ("", lambda grid: grid.cancel("nancy", [1])),
        ("", lambda grid: grid.on("nancy", "true")),
    ],
)
def test_every_question_goes_to_the_frontend_of_its_site_without_input(answer, ask):
    runner = Runner(answer)
    ask(Grid(runner))
    ((argv, stdin),) = runner.calls
    assert (argv[:-1], stdin) == ([*module.SSH, "nancy.grid5000.fr"], "")


def test_the_program_of_the_work_folder_goes_to_the_frontend_of_its_site():
    runner = Runner("{}")
    Grid(runner).folder("nancy", "work", "snapshot")
    assert runner.calls[0][0] == [*module.SSH, "nancy.grid5000.fr", "python3 -"]


def test_files_are_copied_without_input_and_only_the_end_of_an_error_is_kept(tmp_path):
    runner = Runner()
    Grid(runner).pull("nancy", "work", tmp_path)
    assert runner.calls[0][1] == ""
    with pytest.raises(GridError) as stop:
        Grid(Runner(error=failed(255, "ab" + "c" * 299 + "\n"))).on("nancy", "true")
    assert str(stop.value) == "b" + "c" * 299


def test_a_command_has_a_time_limit(monkeypatch):
    asked = []

    def run(argv, **options):
        asked.append(options["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout="")

    monkeypatch.setattr(module.subprocess, "run", run)
    module.run(["true"], "")
    assert asked == [module.TIMEOUT_S]
