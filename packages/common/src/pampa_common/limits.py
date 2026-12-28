"""Run the heavy steps of a package on large made-up data, and fail when one goes over its limits.

``python -m pampa_common.limits tests/limits/steps.py`` runs every step of ``STEPS`` in that file, one after
the other. Each ``Step`` makes its data in an empty folder, then runs on them in a process of its own, which
``pampa_common.watch`` stops as soon as it holds more memory, or runs for longer, than its ``Limit``. A step
that gives no row fails too, because it measured nothing. The table it prints says what each step used.
"""

import argparse
import runpy
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from pampa_common.watch import GIGABYTE, Limit, Use, watch

RESULTS = {
    None: "pass",
    "memory": "**over its memory limit**",
    "time": "**over its time limit**",
    "error": "**failed**",
}


@dataclass(frozen=True)
class Step:
    """A heavy step, its made-up data, and its limits on them."""

    what: str
    make: Callable[[Path, int], None]  # writes the data of a size in an empty folder
    run: Callable[[Path], int]  # runs the step on that folder, and returns how many rows it gave
    size: int
    limit: Limit


def _steps(path: Path) -> dict[str, Step]:
    found = runpy.run_path(str(path))["STEPS"]
    return cast("dict[str, Step]", found)  # pragma: no mutate (types only)


def _child(path: Path, name: str, folder: str, *more: str) -> subprocess.Popen[bytes]:
    """Make the data of a step (``--make SIZE``), or run it, in a new process of this Python.

    What it prints goes to the error stream (2), so that the output is the table alone.
    """
    command = [sys.executable, "-m", "pampa_common.limits", str(path), "--step", name, "--folder", folder]
    return subprocess.Popen([*command, *more], stdout=2)  # noqa: S603  this module


def check(path: Path, name: str, step: Step, work: Path) -> tuple[bool, str]:
    """Whether a step stays within its limits, and its row of the table."""
    with TemporaryDirectory(dir=work, prefix=f"{name}-") as folder:
        if _child(path, name, folder, "--make", str(step.size)).wait():
            return False, _row(name, step, Use(0, 0, None), "**its data could not be made**")
        use = watch(_child(path, name, folder, "--run"), step.limit)
    return use.stopped is None, _row(name, step, use, RESULTS[use.stopped])


def _row(name: str, step: Step, use: Use, result: str) -> str:
    cells = [
        f"`{name}`: {step.what}",
        f"{step.size:,}",
        f"{use.peak / GIGABYTE:.1f} GB",
        f"{step.limit.gigabytes:g} GB",
        f"{use.seconds / 60:.1f} min",
        f"{step.limit.minutes:g} min",
        result,
    ]
    return f"| {' | '.join(cells)} |"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pampa_common.limits",
        description="Check the memory and the time of a package's heavy steps.",
    )
    parser.add_argument("steps", type=Path, help="the Python file whose STEPS are checked")
    parser.add_argument("--folder", type=Path, default=Path("/tmp/pampa-limits"), help="where the data go")  # noqa: S108
    parser.add_argument("--step", help="only this step")
    parser.add_argument("--size", type=int, help="another size than the step's own")
    parser.add_argument("--make", type=int, help=argparse.SUPPRESS)  # what a child process does
    parser.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str]) -> int:
    """Check the steps, print their table, and return 1 if one fails."""
    options = _parser().parse_args(argv)
    steps = _steps(options.steps)
    if options.make is not None:
        steps[options.step].make(options.folder, options.make)
        return 0
    if options.run:
        return _run(options.step, steps[options.step], options.folder)
    chosen = {options.step: steps[options.step]} if options.step else steps
    return _table(options.steps, _sized(chosen, options.size), options.folder)


def _sized(steps: Mapping[str, Step], size: int | None) -> dict[str, Step]:
    return {name: replace(step, size=size or step.size) for name, step in steps.items()}


def _table(path: Path, steps: Mapping[str, Step], work: Path) -> int:
    """Check ``steps`` one after the other, print each one's row, and return 1 if one fails."""
    work.mkdir(parents=True, exist_ok=True)
    _say("| Step | Size | Memory | Limit | Time | Limit | Result |")
    _say("|---|---:|---:|---:|---:|---:|---|")
    failed = 0
    for name, step in steps.items():
        good, row = check(path, name, step, work)
        _say(row)
        failed += not good
    return min(failed, 1)


def _run(name: str, step: Step, folder: Path) -> int:
    if step.run(folder):
        return 0
    sys.stderr.write(f"{name}: the step gave no row\n")
    return 1


def _say(line: str) -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
