"""The commands of the fake Grid'5000: `main(NAME, *ARGS)` does what the job scripts need of NAME.

Each one refuses what the real one refuses (a missing log folder, a wrong token, an image CI has not pushed),
so that a script that would fail on Grid'5000 fails here. Standard library only: they start in milliseconds.
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import json
import os
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from cluster import NOT_ENDED, SITES, TOKEN, Cluster, Job

if TYPE_CHECKING:
    from collections.abc import Callable

CLUSTER = Cluster.current()
SITE = os.environ["REHEARSAL_SITE"]


def fail(message: str, status: int = 1) -> NoReturn:
    """Stop as a command that failed."""
    sys.stderr.write(f"{message}\n")
    raise SystemExit(status)


def split(args: list[str], valued: str) -> tuple[dict[str, str], list[str]]:
    """The options and the other arguments of a command. `valued` lists the options that take a value."""
    options, rest, queue = {}, [], list(args)
    while queue:
        arg = queue.pop(0)
        if arg in valued.split():
            options[arg] = queue.pop(0)
        elif arg.startswith("--") and "=" in arg:
            name, _, value = arg.partition("=")
            options[name] = value
        elif arg.startswith("-") and not rest:
            options[arg] = ""
        else:
            rest.append(arg)
    return options, rest


# --- OAR ----------------------------------------------------------------------------------------------------


def oarsub(args: list[str]) -> None:
    """Queue a job, and print its id as OAR does."""
    options, rest = split(args, "-q -n -p -l -O -E -a -t")
    if len(rest) != 1:
        fail(f"oarsub: expected one command, got {rest}")
    if "-l" not in options:
        fail("oarsub: the rehearsal wants the resources (-l) of every job")
    job = CLUSTER.add(
        site=SITE,
        name=options.get("-n", ""),
        queue=options.get("-q", "default"),
        resources=options["-l"],
        command=rest[0],
        folder=str(Path.cwd()),
        stdout=options.get("-O", "OAR.%jobid%.stdout"),
        stderr=options.get("-E", "OAR.%jobid%.stderr"),
        after=int(options["-a"]) if "-a" in options else None,
    )
    print(f"OAR_JOB_ID={job.id}")


def _described(job: Job) -> dict[str, Any]:
    hours, minutes, *_ = [*job.resources.partition("walltime=")[2].split(":"), "0"]
    return {
        "id": job.id,
        "name": job.name,
        "state": job.state,
        "queue": job.queue,
        "types": ["besteffort"] if job.queue == "besteffort" else [],
        "walltime": int(hours) * 3600 + int(minutes) * 60,
        "properties": "",
        "command": job.command,
    }


def oarstat(args: list[str]) -> None:
    """The jobs that have not ended, as JSON (-J) or one line each. `-j ID` shows that job, ended or not."""
    options, _ = split(args, "-j")
    if "-j" in options:
        shown = [job for job in CLUSTER.jobs(site=SITE) if str(job.id) == options["-j"]]
        if not shown:
            fail("No such job")
    else:
        shown = CLUSTER.jobs(*NOT_ENDED, site=SITE)
    if "-J" in options:
        print(json.dumps({str(job.id): _described(job) for job in shown}))
        return
    print("Job id     S User     Name\n---------- - -------- ----")
    for job in shown:
        print(f"{job.id:<10} {job.state[0]} rehearsal {job.name}")


def oardel(args: list[str]) -> None:
    """Delete jobs."""
    for number in args:
        CLUSTER.cancel(int(number))


def oarnodes(_args: list[str]) -> None:
    """The GPUs a test gave the site (a file `oarnodes-<site>` of the cluster), none by default."""
    path = CLUSTER.root / f"oarnodes-{SITE}"
    print(path.read_text() if path.exists() else "")


def quota(_args: list[str]) -> None:
    """What a test put in the home (`Cluster.fill_home`), nothing by default. It fails over the limit."""
    path, limit = CLUSTER.root / f"quota-{SITE}", 25_000_000
    used = int(path.read_text()) if path.exists() else 4
    over, grace = ("*", "6days") if used > limit else ("", "")
    print("Disk quotas for user rehearsal (uid 1000): ")
    print("     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace")
    print(f"nfs:/export/home/rehearsal {used}{over} {limit} 100000000 {grace}  120  0  0")
    raise SystemExit(1 if over else 0)


def usagepolicycheck(_args: list[str]) -> None:
    """Nothing breaks the usage policy."""
    print("OK")


# --- Reaching the other sites -------------------------------------------------------------------------------


def _site(host: str) -> str:
    name = host.rpartition("@")[2].partition(".")[0]
    if name not in SITES:
        fail(f"ssh: could not resolve hostname {host}", 255)
    return name


def ssh(args: list[str]) -> None:
    """Run a command line on a site's frontend, from its home."""
    while args[0] in ("-o", "-J"):  # past the host, the options are the remote command's
        args = args[2:]
    host, *command = args
    site = _site(host)
    environment = CLUSTER.environment(site, ("frontend", "node"))
    os.chdir(CLUSTER.home(site))
    os.execve("/bin/bash", ["bash", "-c", " ".join(command)], environment)  # noqa: S606


def _place(argument: str) -> Path:
    """The local path of an rsync source or destination, `host:path` ones included."""
    host, colon, path = argument.partition(":")
    return CLUSTER.home(_site(host)) / path if colon else Path(argument)


def rsync(args: list[str]) -> None:
    """Copy files. A source folder with a trailing slash gives its content, and --delete mirrors it."""
    excluded = [arg.partition("=")[2] for arg in args if arg.startswith("--exclude=")]
    args = [arg for arg in args if not arg.startswith("--exclude=")]
    while "--exclude" in args:
        at = args.index("--exclude")
        excluded.append(args[at + 1])
        del args[at : at + 2]
    options, rest = split(args, "-e")
    *sources, last = rest
    target = _place(last)
    for source in sources:
        origin = _place(source)
        if not origin.exists():
            fail(f"rsync: {source}: No such file or directory", 23)
        if origin.is_file():
            into = target / origin.name if last.endswith("/") else target
            _copy(origin, into)
        else:
            into = target if source.endswith("/") else target / origin.name
            _mirror(origin, into, excluded, delete="--delete" in options)


def _copy(origin: Path, into: Path) -> None:
    if not into.parent.parent.exists():
        fail(f"rsync: mkdir {into.parent}: No such file or directory", 11)
    into.parent.mkdir(exist_ok=True)
    part = into.with_name(f".{into.name}.part")
    shutil.copy2(origin, part)
    part.replace(into)


def _files(folder: Path, excluded: list[str]) -> set[Path]:
    """The files of a folder, relative to it, without those an --exclude pattern names."""
    files = (path.relative_to(folder) for path in folder.rglob("*") if not path.is_dir())
    return {path for path in files if not any(fnmatch.filter(path.parts, pattern) for pattern in excluded)}


def _mirror(origin: Path, into: Path, excluded: list[str], *, delete: bool) -> None:
    if not into.parent.exists():
        fail(f"rsync: mkdir {into}: No such file or directory", 11)
    into.mkdir(exist_ok=True)
    files = _files(origin, excluded)
    for path in sorted(files):
        (into / path).parent.mkdir(parents=True, exist_ok=True)
        _copy(origin / path, into / path)
    if delete:
        for path in _files(into, excluded) - files:
            (into / path).unlink()


# --- A node's own commands ----------------------------------------------------------------------------------


def hostname(args: list[str]) -> None:
    """The node's name, with its site's domain for `-f` (and without an option, as on Grid'5000)."""
    print("node-1" if "-s" in args else f"node-1.{SITE}.grid5000.fr")


def sleep(args: list[str]) -> None:
    """Move the fake clock forward, and run the jobs that wait."""
    CLUSTER.sleep(float(args[0]))


def zstd(args: list[str]) -> None:
    """Pass the bytes through: what is written is what is read back."""
    options, rest = split(args, "-o")
    content = Path(rest[0]).read_bytes() if rest else sys.stdin.buffer.read()
    if "-o" in options:
        Path(options["-o"]).write_bytes(content)
    else:
        sys.stdout.buffer.write(content)


def make(args: list[str]) -> None:
    """Say what would run, and where: the checks of a package are not run inside its own checks."""
    if not Path("Makefile").exists():
        fail("make: no makefile found", 2)
    print(f"make {' '.join(args)} in {Path.cwd()}")


def nvidia_smi(args: list[str]) -> None:
    """One 48 GB GPU. `-l N` repeats the answer until it is killed."""
    options, _ = split(args, "-l -i")
    values = {"name": "NVIDIA L40S", "memory.total": "49140", "memory.used": "30000"}
    fields = options["--query-gpu"].split(",")
    unit = "" if "nounits" in options.get("--format", "") else " MiB"
    line = ", ".join(values[field] + (unit if field.startswith("memory") else "") for field in fields)
    print(line, flush=True)
    while "-l" in options:
        time.sleep(0.05)
        print(line, flush=True)


def python3(args: list[str]) -> None:
    """The system's Python: the standard library alone. `-m venv` makes one with a fake pip."""
    if args[:2] == ["-m", "venv"]:
        folder = Path(args[2]) / "bin"
        folder.mkdir(parents=True)
        shim = folder / "pip"
        shim.write_text(f'#!/bin/sh\nln -s "{CLUSTER.bin("uv") / "uv"}" "{folder / "uv"}"\n')
        shim.chmod(0o755)
        return
    os.execv(sys.executable, [sys.executable, *args])  # noqa: S606


def uv(args: list[str]) -> None:
    """`sync` makes an environment, `run` runs a command in one: always the tests' own Python."""
    options, rest = split(args[1:], "--project --python --group")
    if "--project" in options and not (Path(options["--project"]) / "uv.lock").exists():
        fail(f"uv: no uv.lock in {options['--project']}")
    if args[0] == "sync":
        folder = Path(os.environ["UV_PROJECT_ENVIRONMENT"]) / "bin"
        folder.mkdir(parents=True, exist_ok=True)
        python = folder / "python"
        inside = Path(__file__).with_name("inside")  # before what the scripts set
        path = f'PYTHONPATH="{inside}${{PYTHONPATH:+:$PYTHONPATH}}"'
        python.write_text(f'#!/bin/sh\n{path} exec "{CLUSTER.python()}" "$@"\n')
        python.chmod(0o755)
        return
    if "--script" in options and not Path(f"{rest[0]}.lock").exists():
        fail(f"uv: {rest[0]} has no lock")
    if rest[0] == "python":
        rest = rest[1:]
    os.execv(CLUSTER.python(), [CLUSTER.python(), *rest])  # noqa: S606


# --- Container images ---------------------------------------------------------------------------------------


def _registry_token(credentials: str | None) -> None:
    if credentials != f"oauth2:{TOKEN}":
        fail("curl: (22) The requested URL returned error: 401", 22)
    print(json.dumps({"token": "registry"}, separators=(",", ":")))


def _digest(url: str) -> None:
    name, _, tag = url.partition("/v2/")[2].partition("/manifests/")
    if not (CLUSTER.root / "images" / f"{name.replace('/', '__')}__{tag}").exists():
        fail("curl: (22) The requested URL returned error: 404", 22)
    digest = hashlib.sha256(f"{CLUSTER.root}{name}{tag}".encode()).hexdigest()
    print(f"HTTP/2 200\r\ndocker-content-digest: sha256:{digest}\r\n\r")


def _whoami() -> None:
    """Whether the Hub knows the token of the curl configuration on the standard input."""
    if f'"Authorization: Bearer {TOKEN}"' not in sys.stdin.read():
        fail("curl: (22) The requested URL returned error: 401", 22)


def curl(args: list[str]) -> None:
    """The registry's token and digests, the Hub's `whoami`, and uv's installer. Any other request fails."""
    options, rest = split(args, "-u -H -K")
    url = next(arg for arg in [*rest, *options] if "://" in arg)
    if "/api/registry/token" in url:
        _registry_token(options.get("-u"))
    elif "/manifests/" in url:
        _digest(url)
    elif url.endswith("/api/whoami-v2"):
        _whoami()
    elif url.startswith("https://astral.sh/uv/"):
        print(f'mkdir -p "$UV_INSTALL_DIR" && ln -sf "{CLUSTER.bin("uv") / "uv"}" "$UV_INSTALL_DIR/uv"')
    else:
        fail(f"curl: the rehearsal has no answer for {url}")


def _pull(sif: str, reference: str) -> None:
    if os.environ.get("APPTAINER_DOCKER_PASSWORD") != TOKEN:
        fail("FATAL: unauthorized")
    Path(sif).write_text(reference, encoding="utf-8")
    with (CLUSTER.root / "pulled").open("a") as pulled:
        pulled.write(sif.removesuffix(".partial") + "\n")


def _exec(image: str, command: list[str], *, gpu: bool) -> None:
    if not Path(image).stat().st_size:
        fail(f"FATAL: {image} is empty")
    path = [str(CLUSTER.bin("image")), str(Path(CLUSTER.python()).parent), os.environ["PATH"]]
    environment = os.environ | {"PATH": os.pathsep.join(path), "REHEARSAL_GPU": "1" if gpu else ""}
    program = shutil.which(command[0], path=environment["PATH"])
    if program is None:
        fail(f"FATAL: {command[0]}: executable file not found in $PATH", 255)
    os.execve(program, command, environment)  # noqa: S606


def apptainer(args: list[str]) -> None:
    """`pull` writes the image's file, `exec` runs a command as the image does: with the package installed."""
    action, *args = [arg for arg in args if arg != "--quiet"]
    options, rest = split(args, "--bind")
    if action == "pull":
        _pull(*rest)
    elif action == "exec":
        _exec(rest[0], rest[1:], gpu="--nv" in options)


def ct2_transformers_converter(args: list[str]) -> None:
    """Write a converted model: its weights, and the files it was told to copy."""
    folder = Path(args[args.index("--output_dir") + 1])
    folder.mkdir()
    for name in ("model.bin", *args[args.index("--copy_files") + 1 :]):
        (folder / name).write_bytes(base64.b64encode(name.encode()))


def osmium(args: list[str]) -> None:
    """Export the polygons of an extract. The tests' extracts are what osmium would print."""
    if args[0] != "export":
        fail(f"osmium {args[0]}: the rehearsal only knows export")
    with Path(args[1]).open("rb") as extract:
        shutil.copyfileobj(extract, sys.stdout.buffer)


def main(name: str, *arguments: str) -> None:
    """Run the command `name`."""
    known: Callable[[list[str]], None] = globals()[name.replace("-", "_")]
    try:
        known(list(arguments))
    except KeyError as missing:
        fail(f"{name} {shlex.join(arguments)}: the rehearsal does not know {missing}")
