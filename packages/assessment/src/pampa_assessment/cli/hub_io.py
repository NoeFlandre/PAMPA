"""The Hub reads and commits the commands share: downloads in groups, backed off, one commit at a time."""

from __future__ import annotations

import json
from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl
from pampa_common import pinned
from pampa_common.hub import CommitOperationAdd, Hub
from pampa_common.log import counted

from pampa_assessment import settings
from pampa_assessment.legend import Legend, load_legend
from pampa_assessment.prepare.corpus import (
    legend_table_from_csv,
)
from pampa_assessment.prepare.worldcover import legend_table as worldcover_legend
from pampa_assessment.publish.configs import tagged_operations
from pampa_assessment.publish.polygon_ids import current_ids, possible_ids

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from pampa_common.hub import CommitOperation


def source_files(prefix: str, revision: str = settings.SOURCE_DATASET_REVISION) -> list[str]:
    """Return the Parquet files of the source dataset under ``prefix``, at ``revision``."""
    files = Hub().list_repo_files(settings.SOURCE_DATASET, revision=revision)
    return [name for name in files if name.startswith(prefix) and name.endswith(".parquet")]


@contextmanager
def downloaded(names: list[str], revision: str) -> Generator[list[Path]]:
    """Files of the source dataset, downloaded together and deleted at the end to free the disk."""
    folder = Hub().snapshot(settings.SOURCE_DATASET, names, revision=revision)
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


def kept_rows(
    names: list[str], revision: str, key: str, wanted: pl.Series, columns: Sequence[str] = ("*",)
) -> pl.DataFrame:
    """Return the ``columns`` of the wanted rows of source files; only those are read into memory.

    The files are downloaded, read and deleted a few at a time, so a folder larger than the disk can be read.
    """
    kept = []
    for start in counted(range(0, len(names), FILES_AT_ONCE), f"groups of {FILES_AT_ONCE} Corpus files read"):
        with downloaded(names[start : start + FILES_AT_ONCE], revision) as paths:
            kept.append(
                pl.scan_parquet(paths).filter(pl.col(key).is_in(wanted.implode())).select(*columns).collect()
            )
    return pl.concat(kept)


ENGLISH = "/eng_Latn/"


def text_sources(wanted: pl.Series, revision: str) -> pl.DataFrame:
    """Return the ``id`` and the ``source`` of the wanted sentences of the source dataset at ``revision``.

    A folder ``data/<source>/<language>/`` holds the sentences of one source. The English ones hold nearly
    all of the texts of a pool. The others are read only for what is left: English sentences on pages in
    another language. A sentence found in no folder is an error.
    """
    # The English folders first, then the others, each group by source.
    files = sorted(source_files("data/", revision), key=lambda name: (ENGLISH not in name, name))
    found = pl.DataFrame(schema={"id": pl.String, "source": pl.String})
    for (_, source), names in groupby(files, key=lambda name: (ENGLISH in name, name.split("/")[1])):
        left = wanted.filter(~wanted.is_in(found["id"].implode()))
        if not left.is_empty():
            rows = kept_rows(list(names), revision, "id", left)
            found = pl.concat([found, rows.select("id", source=pl.lit(source))])
    if found.height != wanted.len():
        msg = f"found the source of {found.height} of {wanted.len()} texts at corpus revision {revision}"
        raise ValueError(msg)
    return found


POLYGON_SHAPES = "polygons/shapes/"


def polygon_shapes(wanted: pl.Series, revision: str, *, complete: bool = False) -> pl.DataFrame:
    """Return ``polygon_id`` and ``geometry`` (WKB) of the wanted polygons of the source at ``revision``.

    With ``complete``, a missing polygon is an error.
    """
    found = kept_rows(source_files(POLYGON_SHAPES, revision), revision, "polygon_id", wanted)
    if complete and found.height != wanted.len():
        msg = f"found {found.height} of {wanted.len()} polygons at corpus revision {revision}"
        raise ValueError(msg)
    return found.select("polygon_id", "geometry")


def polygons_of(answers: pl.DataFrame, revision: str) -> pl.DataFrame:
    """Return the ids that the source at ``revision`` gives the polygons of ``answers`` (``current_ids``).

    The shapes are read only for the sentences that it no longer holds.
    """
    columns = ["id", "polygon_ids"]
    corpus = kept_rows(source_files("data/", revision), revision, "id", answers["id"].unique(), columns)
    possible = possible_ids(answers.join(corpus, on="id", how="anti"))
    names = source_files(POLYGON_SHAPES, revision)
    shapes = kept_rows(names, revision, "polygon_id", possible, ["polygon_id"])
    return current_ids(answers, corpus, shapes["polygon_id"])


def eunis_legend(folder: Path) -> pl.DataFrame:
    """Download the pinned detailed EUNIS legend and return its hierarchy table."""
    legend_csv = pinned.fetch(settings.LEGEND_URL, settings.LEGEND_SHA256, folder)
    table = legend_table_from_csv(legend_csv)
    legend_csv.unlink()
    return table


def uploads_of(paths: list[Path], snapshot: Path) -> list[CommitOperationAdd]:
    """Return one upload per file, at its path relative to the dataset snapshot."""
    return [CommitOperationAdd(path.relative_to(snapshot).as_posix(), str(path)) for path in paths]


def snapshot_head(snapshot: Path, patterns: list[str], pr: str | None = None) -> str:
    """Download the published files that match, at the head of main or of the pull request ``pr``.

    Return that head.
    """
    head = Hub().revision(settings.RESULTS_DATASET, pr)
    Hub().snapshot(settings.RESULTS_DATASET, patterns, revision=head, dest=snapshot)
    return head


def load_legends(snapshot: Path) -> dict[str, Legend]:
    """Return the EUNIS and WorldCover legends, by task."""
    return {
        "eunis": load_legend(eunis_legend(snapshot)),
        "worldcover": load_legend(worldcover_legend()),
    }


def commit_to_hub(
    commit_operations: Sequence[CommitOperation],
    message: str,
    parent: str | None = None,
    *,
    pr: str | None = None,
) -> str:
    """Make one commit on a Hub pull request and return its URL.

    The commit opens a pull request for the dataset's owner to merge, or is added to the open one
    ``pr`` (``refs/pr/N``). ``pampa_common.hub.MovedError`` if ``parent`` is not the head.

    Folder tables go up ``tagged`` with their inputs, from the folder's ``summary.json``:
    the one this commit uploads, else the one on the Hub.
    """
    tagged = tagged_operations(commit_operations, summary_reader(commit_operations, parent))
    return commit_as_is(tagged, message, parent, pr=pr)


def commit_as_is(
    commit_operations: Sequence[CommitOperation], message: str, parent: str | None, *, pr: str | None
) -> str:
    """Make the commit of ``commit_to_hub`` with the files as they are, their tables not tagged again."""
    info = Hub().create_commit(
        settings.RESULTS_DATASET,
        commit_operations,
        commit_message=message,
        parent_commit=parent,
        revision=pr,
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
        local = uploaded.get(path) or Hub().download(settings.RESULTS_DATASET, path, revision=parent)
        text = local.decode() if isinstance(local, bytes) else Path(str(local)).read_text(encoding="utf-8")
        summary = json.loads(text)
        return cast("dict[str, str]", summary)  # pragma: no mutate (types only)

    return summary_of
