"""The fake Grid'5000: sites with a home each, OAR's queue, and the commands the job scripts call.

A job script runs with bash, unchanged. Around it, PATH starts with stand-ins for what the tests cannot have
(oarsub, ssh, rsync, apptainer, curl, nvidia-smi and the like), all served by `commands`. Everything lives
under one folder, so a test can read the homes, the queue and the logs. Node-local /tmp is the real one: each
job keeps its files in a folder named after its id there, and `Cluster.close` deletes them.

Time is fake too. Nobody waits for a sleep: the jobs of the queue and the other sleepers run meanwhile, one at
a time, and the clock jumps to the first one to wake.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

HERE = Path(__file__).resolve().parent
SITES = ("nancy", "grenoble", "rennes", "sophia")
TOKEN = "hf_rehearsal"  # noqa: S105 (the fake Hub's only token)
# What a machine has: `frontend` alone has OAR, `gpu` the GPU driver, and only a container has `image`'s.
COMMANDS = {
    "node": (
        "apptainer", "curl", "hostname", "make", "python3", "rsync", "sleep", "ssh", "zstd",
    ),
    "frontend": ("oardel", "oarnodes", "oarstat", "oarsub", "quota", "usagepolicycheck"),
    "gpu": ("nvidia-smi",),
    "image": ("ct2-transformers-converter", "osmium"),
    "uv": ("uv",),
}  # fmt: skip
NOT_ENDED = ("Waiting", "Running")
_MONOTONIC, _SLEEP = time.monotonic, time.sleep  # the real ones: a job's Python has fake ones
# The time and the language of the tests' machine, which a job shares (.github/scripts/other-times.sh).
FAKE_CLOCK = ("LD_PRELOAD", "FAKETIME", "NO_FAKE_STAT", "TZ", "LC_ALL")
LIMIT_S = 300  # a rehearsed job takes seconds: one that takes this long hangs


class Job(SimpleNamespace):
    """One OAR job: what oarsub was given, and what became of it.

    Not a dataclass: each of the hundreds of fake commands of a test would wait for that import.
    """

    id: int
    site: str
    name: str
    queue: str
    resources: str
    command: str
    folder: str  # where oarsub ran: OAR starts the job there and resolves the log paths from it
    stdout: str
    stderr: str
    after: int | None = None
    state: str = "Waiting"
    status: int | None = None

    @property
    def gpu(self) -> bool:
        """Whether the job asked for a GPU."""
        return "gpu=" in self.resources

    def log(self, stream: str) -> Path:
        """The file of one of its two outputs."""
        path = {"out": self.stdout, "err": self.stderr}[stream]
        return Path(self.folder) / path.replace("%jobid%", str(self.id))

    def output(self) -> str:
        """Everything the job printed."""
        return "".join(self.log(stream).read_text() for stream in ("out", "err") if self.log(stream).exists())


class Cluster:
    """The fake Grid'5000 kept under `root`. Its fake commands open the same folder (`Cluster.current`)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def current(cls) -> Cluster:
        """The cluster the running command belongs to."""
        return cls(Path(os.environ["REHEARSAL_ROOT"]))

    @classmethod
    def create(cls, root: Path, first_job: int) -> Cluster:
        """An empty cluster. `first_job` is its first job id: two test runs at once need different ones."""
        cluster = cls(root)
        for site in SITES:
            cluster.home(site).mkdir(parents=True)
            (cluster.home(site) / ".hf_token").write_text(TOKEN + "\n")
        for folder in ("jobs", "hub", "images", "web", "asleep"):
            (root / folder).mkdir()
        cluster._install_commands()
        (root / "next-job").write_text(str(first_job))
        (root / "python").write_text(sys.executable)
        return cluster

    def _install_commands(self) -> None:
        for machine, names in COMMANDS.items():
            folder = self.root / "bin" / machine
            folder.mkdir(parents=True)
            for name in names:
                command = folder / name
                base = Path(sys.executable).resolve()
                command.write_text(f'#!/bin/sh\nexec "{base}" -S -E "{HERE / "command.py"}" {name} "$@"\n')
                command.chmod(0o755)

    # --- The sites ---------------------------------------------------------------------------------------

    def home(self, site: str = "nancy") -> Path:
        """The home folder of a site."""
        return self.root / "home" / site

    def bin(self, machine: str) -> Path:
        """The folder of a machine's own fake commands."""
        return self.root / "bin" / machine

    def python(self) -> str:
        """The Python that has the package and its libraries: the one the tests run with."""
        return (self.root / "python").read_text()

    def environment(self, site: str, machines: Iterable[str], **more: str) -> dict[str, str]:
        """The environment of a shell on a site: the system's tools and the clock come from the test's own."""
        path = [str(self.bin(machine)) for machine in machines]
        return {
            "HOME": str(self.home(site)),
            "PATH": os.pathsep.join([*path, "/usr/local/bin", "/usr/bin", "/bin", *_git()]),
            "LANG": "C.UTF-8",
            "USER": "rehearsal",
            "PYTHONPATH": str(HERE / "inside"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",  # other tests run beside this one, on the same cores
            "OMP_NUM_THREADS": "1",
            "MPLCONFIGDIR": str(self.root / "matplotlib"),  # its list of fonts, else made again by every job
            "HF_HUB_DISABLE_UPDATE_CHECK": "1",
            "REHEARSAL_ROOT": str(self.root),
            "REHEARSAL_SITE": site,
            **{name: os.environ[name] for name in FAKE_CLOCK if name in os.environ},
            **more,
        }

    def shell(self, command: str, site: str = "nancy", **more: str) -> subprocess.CompletedProcess[str]:
        """Run a command line on a site's frontend, from its home, as ssh does."""
        return subprocess.run(  # noqa: S603
            ["/bin/bash", "-c", command],
            cwd=self.home(site),
            env=self.environment(site, ("frontend", "node"), **more),
            stdin=None,
            capture_output=True,
            text=True,
            check=False,
        )

    # --- OAR ---------------------------------------------------------------------------------------------

    @contextmanager
    def locked(self, name: str) -> Generator[None]:
        """Hold the lock `name` of the cluster."""
        with (self.root / f"{name}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _save(self, job: Job) -> None:
        path = self.root / "jobs" / f"{job.id}.json"
        path.with_suffix(".part").write_text(json.dumps(vars(job)))
        path.with_suffix(".part").replace(path)

    def job(self, number: int) -> Job:
        """One job by its id."""
        return Job(**json.loads((self.root / "jobs" / f"{number}.json").read_text()))

    def jobs(self, *states: str, site: str | None = None) -> list[Job]:
        """The jobs in these states (all by default), in the order they were submitted."""
        found = [self.job(int(path.stem)) for path in (self.root / "jobs").glob("*.json")]
        found = [job for job in found if site in (None, job.site) and (not states or job.state in states)]
        return sorted(found, key=lambda job: job.id)

    def add(self, **fields: Any) -> Job:
        """Queue a job. The fake oarsub calls this."""
        with self.locked("queue"):
            number = int((self.root / "next-job").read_text())
            (self.root / "next-job").write_text(str(number + 1))
        job = Job(id=number, **fields)
        self._save(job)
        return job

    def cancel(self, number: int) -> None:
        """Delete a job that has not ended."""
        job = self.job(number)
        if job.state in NOT_ENDED:
            job.state = "Error"
            self._save(job)

    def submit(self, line: str, site: str = "nancy", **more: str) -> Job:
        """Type an oarsub line on a frontend, as the documentation gives it, and return the job."""
        done = self.shell(line, site, **more)
        match = re.search(r"OAR_JOB_ID=(\d+)", done.stdout)
        assert match, f"oarsub refused {line!r}: {done.stdout}{done.stderr}"
        return self.job(int(match[1]))

    def run(self, job: Job, *, kill_after: int | None = None, kill_at: str = "", walltime: float = 0) -> Job:
        """Run a waiting job to its end, and those it left running beside it, and return it.

        A kill is what a node does at the end of the walltime or when it dies: every process of the job
        stops at once and nothing is cleaned up. `kill_after=n` kills the job after its n-th write to the
        Hub, `kill_at` just before the first shell command that holds this text, and `walltime=s` when it
        wakes from a sleep `s` seconds after its start.
        """
        with self.locked("turn"):
            self._start(job)
        more = {}
        if kill_after is not None:
            more["REHEARSAL_KILL_AFTER"] = str(kill_after)
        if kill_at:
            more |= {"REHEARSAL_KILL_AT": kill_at, "BASH_ENV": str(HERE / "kill_at.sh")}
        if walltime:
            more["REHEARSAL_END"] = str(self.ahead() + walltime)
        self.follow(job, more)
        _wait(lambda: not self.jobs("Running"))
        return self.job(job.id)

    def _start(self, job: Job) -> None:
        """Mark a job as running, and give it the turn."""
        job.state = "Running"
        self._save(job)
        self._give_turn(str(job.id))

    def follow(self, job: Job, more: dict[str, str]) -> None:
        """Run the command of a job that has started, until it ends."""
        out, err = job.log("out"), job.log("err")
        for log in (out, err):
            if not log.parent.is_dir():
                self._end(job, 1)
                raise FileNotFoundError(f"job {job.id} cannot open its log {log}: no such folder")
        machines = ("gpu", "node") if job.gpu else ("node",)
        with out.open("w") as stdout, err.open("w") as stderr:
            process = subprocess.Popen(  # noqa: S603
                ["/bin/bash", "-c", job.command],
                cwd=job.folder,
                env=self.environment(job.site, machines, OAR_JOB_ID=str(job.id), **more),
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            try:
                process.wait(LIMIT_S)
            finally:
                _kill_group(process.pid)
                self._end(job, process.wait())

    def _end(self, job: Job, status: int) -> None:
        """Record how a job ended, and give its turn to one that sleeps."""
        with self.locked("turn"):
            job.status, job.state = status, "Terminated"
            self._save(job)
            for sleeper in self._sleepers():
                if _owner(sleeper) == str(job.id):
                    (self.root / "asleep" / sleeper).unlink()
            if _owner(self._turn()) == str(job.id):
                self._wake_next()

    def ready(self) -> Job | None:
        """The next waiting job that may start: the one it follows, if any, has ended."""
        for job in self.jobs("Waiting"):
            if job.after is None or self.job(job.after).state not in NOT_ENDED:
                return job
        return None

    def run_queue(self, limit: int = 50) -> list[Job]:
        """Run the waiting jobs, those they submit included, until none is left, at most `limit` jobs."""
        done = []
        while job := self.ready():
            assert len(done) < limit, f"more than {limit} jobs ran: {[job.name for job in done]}"
            done.append(self.run(job))
        return done

    # --- Time ---------------------------------------------------------------------------------------------

    def ahead(self) -> float:
        """How far the fake clock is ahead of the real one, in seconds."""
        path = self.root / "clock"
        return float(path.read_text()) if path.exists() else 0.0

    def sleep(self, seconds: float) -> None:
        """Let the waiting jobs start, and the other sleepers wake, until these seconds have passed for all.

        One job runs at a time, and the clock moves only when all of them sleep. So jobs that watch each
        other (a controller and its workers) meet in the same order in every run.
        """
        me = f"{os.environ.get('OAR_JOB_ID', 'test')}-{os.getpid()}-{threading.get_ident()}"
        with self.locked("turn"):
            (self.root / "asleep" / me).write_text(str(self.ahead() + seconds))
            if job := self.ready():
                self._start(job)
                _in_background(self.root, job)
            else:
                self._wake_next()
        _wait(lambda: self._turn() == me)
        with self.locked("turn"):
            (self.root / "asleep" / me).unlink()
        if self.ahead() >= float(os.environ.get("REHEARSAL_END", "inf")):
            os.killpg(os.getpgrp(), signal.SIGKILL)

    def _sleepers(self) -> dict[str, float]:
        """Who sleeps, and until when."""
        return {path.name: float(path.read_text()) for path in (self.root / "asleep").iterdir()}

    def _wake_next(self) -> None:
        """Move the clock to the first sleeper's time, and give it the turn."""
        sleepers = self._sleepers()
        first = min(sleepers, key=lambda name: (sleepers[name], name), default="")
        if first:
            self._replace("clock", str(max(self.ahead(), sleepers[first])))
        self._give_turn(first)

    def _turn(self) -> str:
        path = self.root / "turn"
        return path.read_text() if path.exists() else ""

    def _give_turn(self, name: str) -> None:
        self._replace("turn", name)

    def _replace(self, name: str, text: str) -> None:
        """Write a file at once: other processes read it meanwhile."""
        part = self.root / f"{name}.part"
        part.write_text(text)
        part.replace(self.root / name)

    # --- What a test prepares -----------------------------------------------------------------------------

    def configure(self, module: str, **values: Any) -> None:
        """Give constants of a module other values in every job: the size of a run, to fit tiny data."""
        (self.root / "settings.json").write_text(json.dumps(self.settings() | {module: values}))

    def settings(self) -> dict[str, dict[str, Any]]:
        """The constants given by `configure`, by module."""
        path = self.root / "settings.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def serve(self, name: str) -> Path:
        """Where to write the file that the web gives for any address ending in `name`."""
        return self.root / "web" / name

    def fill_home(self, site: str, used_gb: float) -> None:
        """What `quota` says the user keeps in a site's home, of the 25 GB allowed."""
        (self.root / f"quota-{site}").write_text(str(round(used_gb * 1e6)))

    def crash_gpu_jobs(self, text: str) -> None:
        """Every job that asks a model about this text stops with an error there. An empty text: none does."""
        (self.root / "crash-gpu-jobs").write_text(text)

    def lose_next_gpu_job(self) -> None:
        """The next job that asks a model for something dies there, as when its node does."""
        (self.root / "lose-gpu-job").touch()

    # --- The registry and the end -------------------------------------------------------------------------

    def push_image(self, name: str, tag: str) -> None:
        """Publish a container image, as CI does for each commit of main."""
        (self.root / "images" / f"{name.replace('/', '__')}__{tag}").touch()

    def close(self) -> None:
        """Delete what the jobs left in the node-local folders: a killed job cleans nothing up."""
        for job in self.jobs():
            for base in (Path("/tmp"), Path("/dev/shm")):  # noqa: S108 (the jobs' own folders)
                for path in base.glob(f"*{job.id}*"):
                    shutil.rmtree(path, ignore_errors=True)
        for sif in (self.root / "pulled").read_text().split() if (self.root / "pulled").exists() else []:
            Path(sif).unlink(missing_ok=True)


def _owner(name: str) -> str:
    """The job a turn or a sleeper belongs to."""
    return name.partition("-")[0]


def _wait(done: Callable[[], bool]) -> None:
    """Wait, in real time, until something is done."""
    end = _MONOTONIC() + 2 * LIMIT_S
    while not done():
        assert _MONOTONIC() < end, "the rehearsal is stuck"
        _SLEEP(0.005)


def _in_background(root: Path, job: Job) -> None:
    """Follow a job from a process of its own: whoever let it start may die before it."""
    base = str(Path(sys.executable).resolve())
    subprocess.Popen(  # noqa: S603
        [base, "-S", "-E", str(Path(__file__).resolve()), str(root), str(job.id)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _git() -> list[str]:
    """The folder of git, last on the path, when the system's folders do not hold it."""
    git = shutil.which("git")
    return [str(Path(git).parent)] if git else []


def _kill_group(leader: int) -> None:
    """Kill what a job left running: OAR ends every process of a job with it."""
    try:
        os.killpg(leader, signal.SIGKILL)
    except ProcessLookupError:
        return


if __name__ == "__main__":
    GRID = Cluster(Path(sys.argv[1]))
    GRID.follow(GRID.job(int(sys.argv[2])), {})
