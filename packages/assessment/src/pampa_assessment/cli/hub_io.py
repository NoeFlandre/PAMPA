"""The Hub reads and commits the commands share: downloads in groups, backed off, one commit at a time."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl
from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
)
from pampa_common import pinned

from pampa_assessment import hub, settings
from pampa_assessment.configs import tagged_operations
from pampa_assessment.legend import Legend, load_legend
from pampa_assessment.prepare import (
    legend_table_from_csv,
)
from pampa_assessment.publish import locked
from pampa_assessment.worldcover import legend_table as worldcover_legend

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from huggingface_hub import CommitOperation


def source_files(
    prefix: str, revision: str = settings.SOURCE_DATASET_REVISION
) -> list[str]:  # pragma: no cover
    """Return the Parquet files of the source dataset under ``prefix``, at ``revision``."""
    files = HfApi().list_repo_files(settings.SOURCE_DATASET, repo_type="dataset", revision=revision)
    return [name for name in files if name.startswith(prefix) and name.endswith(".parquet")]


@contextmanager
def downloaded(names: list[str], revision: str) -> Generator[list[Path]]:
    """Files of the source dataset, downloaded together and deleted at the end to free the disk."""
    folder = hub.snapshot(settings.SOURCE_DATASET, names, revision=revision)
    paths = [folder / name for name in names]
    try:
        yield paths
    finally:
        for path in paths:
            path.resolve().unlink()


def read_source(
    names: list[str],
    columns: list[str],
    revision: str = settings.SOURCE_DATASET_REVISION,
) -> pl.DataFrame:
    """Read the given columns of source dataset files, then delete the downloads."""
    with downloaded(names, revision) as paths:
        return pl.read_parquet(paths, columns=columns)


# Files on the disk at once while ``kept_rows`` reads a folder: 3 GB of the corpus' vectors, not all 47 GB.
FILES_AT_ONCE = 8


def kept_rows(names: list[str], revision: str, key: str, wanted: pl.Series) -> pl.DataFrame:
    """Return the wanted rows of source files; only those are read into memory.

    The files are downloaded, read and deleted a few at a time, so a folder larger than the disk can be read.
    """
    kept = []
    for start in range(0, len(names), FILES_AT_ONCE):
        with downloaded(names[start : start + FILES_AT_ONCE], revision) as paths:
            kept.append(pl.scan_parquet(paths).filter(pl.col(key).is_in(wanted.implode())).collect())
    return pl.concat(kept)


POLYGON_SHAPES = "polygons/shapes/"


def polygon_shapes(wanted: pl.Series, revision: str, *, complete: bool = False) -> pl.DataFrame:
    """Return ``polygon_id`` and ``geometry`` (WKB) of the wanted polygons of the source at ``revision``.

    Corpus revisions older than the pinned one published no shapes; there the pinned revision's
    shapes stand in, as polygon ids are OpenStreetMap ids (``way/N``). With ``complete``, a missing polygon
    is an error.
    """
    names = source_files(POLYGON_SHAPES, revision)
    if not names:
        revision = settings.SOURCE_DATASET_REVISION
        names = source_files(POLYGON_SHAPES, revision)
    found = kept_rows(names, revision, "polygon_id", wanted)
    if complete and found.height != wanted.len():
        msg = f"found {found.height} of {wanted.len()} polygons at corpus revision {revision}"
        raise ValueError(msg)
    return found.select("polygon_id", "geometry")


def eunis_legend(folder: Path) -> pl.DataFrame:  # pragma: no cover
    """Download the pinned detailed EUNIS legend and return its hierarchy table."""
    legend_csv = pinned.fetch(settings.LEGEND_URL, settings.LEGEND_SHA256, folder)
    table = legend_table_from_csv(legend_csv)
    legend_csv.unlink()
    return table


def uploads_of(paths: list[Path], snapshot: Path) -> list[CommitOperationAdd]:
    """Return one upload per file, at its path relative to the dataset snapshot."""
    return [CommitOperationAdd(path.relative_to(snapshot).as_posix(), str(path)) for path in paths]


def snapshot_head(
    snapshot: Path, patterns: list[str], pr: str | None = None
) -> str | None:  # pragma: no cover
    """Download the published files that match, at the head of main or of the pull request ``pr``.

    Return that head.
    """
    head = HfApi(token=hub_token()).repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=pr).sha
    hub.snapshot(settings.RESULTS_DATASET, patterns, revision=head, local_dir=snapshot)
    return head


def load_legends(snapshot: Path) -> dict[str, Legend]:  # pragma: no cover
    """Return the EUNIS and WorldCover legends, by task."""
    return {
        "eunis": load_legend(eunis_legend(snapshot)),
        "worldcover": load_legend(worldcover_legend()),
    }


def hub_token() -> str:
    """Return the Hub token: ``HF_TOKEN``, else the file ``HF_TOKEN_PATH`` (default ``~/.hf_token``)."""
    path = os.environ.get("HF_TOKEN_PATH") or Path.home() / ".hf_token"
    return os.environ.get("HF_TOKEN") or Path(path).read_text(encoding="utf-8").strip()


def commit_to_hub(
    commit_operations: Sequence[CommitOperation],
    message: str,
    parent: str | None = None,
    *,
    pr: str | None = None,
) -> str:
    """Make one commit on a Hub pull request and return its URL, refused if ``parent`` is not the head.

    The commit opens a pull request for the dataset's owner to merge, or is added to the open one
    ``pr`` (``refs/pr/N``). Nothing is ever committed to main.

    Folder tables go up ``tagged`` with their inputs, from the folder's ``summary.json``:
    the one this commit uploads, else the one on the Hub.
    """
    info = HfApi(token=hub_token()).create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=tagged_operations(locked(commit_operations), summary_reader(commit_operations, parent)),
        commit_message=message,
        parent_commit=parent,
        revision=pr,
        create_pr=pr is None,
    )
    return info.pr_url or info.commit_url


def summary_reader(
    commit_operations: Sequence[CommitOperation], parent: str | None
) -> Callable[[str], dict[str, str]]:
    """Return a reader of a folder's ``summary.json``: the commit's upload, else the file at ``parent``."""
    uploaded = {
        operation.path_in_repo: operation.path_or_fileobj
        for operation in commit_operations
        if isinstance(operation, CommitOperationAdd)
    }

    def summary_of(folder: str) -> dict[str, str]:
        path = f"{folder}/summary.json"
        local = uploaded.get(path) or hub.download(settings.RESULTS_DATASET, path, revision=parent)
        text = local.decode() if isinstance(local, bytes) else Path(str(local)).read_text(encoding="utf-8")
        summary = json.loads(text)
        return cast("dict[str, str]", summary)  # pragma: no mutate (types only)

    return summary_of
