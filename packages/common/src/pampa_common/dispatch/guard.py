"""Runs a worker, and notes the items it was busy with when it crashes.

`python -m pampa_common.dispatch.guard ROOT JOB COMMAND...` runs COMMAND, the worker of the OAR job JOB on the
work folder ROOT, and ends with its status. The items the worker still holds then go back to the queue. If it
crashed, they get one more crash each (`WorkSite.crashed`). A worker that was killed did not crash: its site
took the job back, or its time was over. The launcher then gives its items back without a word against them.

The worker itself runs inside `ends_at_once`, so that a crash ends it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from pampa_common.dispatch.worksite import WorkSite

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

SHELL_SIGNAL = 128  # a shell reports a command that a signal ended as 128 + the signal
KILLED = {SHELL_SIGNAL + number for number in (signal.SIGHUP, signal.SIGINT, signal.SIGKILL, signal.SIGTERM)}


@contextmanager
def ends_at_once() -> Generator[None]:
    """End the process on an error, without the usual clean-up of Python.

    That clean-up can wait forever for the threads of a library (PyArrow just after a read, for one). The
    worker would then hold its GPU and its items until the end of its walltime, and no crash would be noted.
    """
    try:
        yield
    except Exception:  # noqa: BLE001 (whatever it is, the worker is over)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def main(argv: Sequence[str]) -> int:
    """Run the worker, and return its status as a shell would."""
    root, job, *command = argv
    # The worker ends by itself before the walltime of its job.
    # ast-grep-ignore: timeouts
    code = subprocess.run(command, check=False).returncode  # noqa: S603 (the project's own worker)
    status = SHELL_SIGNAL - code if code < 0 else code
    if status not in KILLED:
        site = WorkSite(Path(root))
        (site.crashed if status else site.give_back)(job)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
