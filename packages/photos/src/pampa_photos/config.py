"""Where the inputs and the work files live. Set from the environment, never hard-coded."""

import os
from pathlib import Path


def inputs_root() -> Path | None:
    """Folder of the private inputs, raw/ and ananthu/ (see manifest.py for the files read).

    None, the default: the steps start from the index of the published dataset (see source.py).
    """
    folder = os.environ.get("PHOTOS_INPUTS")
    return Path(folder) if folder else None


def work_root() -> Path:
    """Folder for the manifest and the temporary files of the run."""
    return Path(os.environ.get("PHOTOS_WORK", "work"))


def pull_request() -> str | None:
    """The open pull request of the dataset to read and add to (``refs/pr/N``), read from PHOTOS_PR.

    None, the default: a step reads main, and its first commit opens a pull request of its own.
    """
    return os.environ.get("PHOTOS_PR") or None


def job_work(step: str) -> Path:
    """The folder where a step of a Grid'5000 job keeps its temporary files: one per job.

    Outside a job it is `local`.
    """
    return work_root() / step / os.environ.get("OAR_JOB_ID", "local")
