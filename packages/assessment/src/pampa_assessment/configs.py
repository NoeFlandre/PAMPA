"""The dataset configs of the root card, and the tags that lead every folder table.

The card lists three configs, the tables a reader needs: ``results`` (every
pool's scores in one table, see ``results``), the language model's answers
(``predictions``) and the nearest neighbours' answers (``knn_predictions``). Each
of the last two lists that file of every pool folder
(``<task>/<unit>/[<pool>/]<labeller or captioner>/``), so its files share one
schema; the predictions of translated sentences carry two more columns, so they
stay files. Every other table of a folder (``KINDS``) stays a file too.

Before a folder table goes to the Hub, ``tagged`` puts ``TAGS`` first: the
folder's eval, its texts and their exact source (dataset and revision, labelling
round or captioner) and the language model with its revision, read from the
folder's ``summary.json``. Rows can so be filtered by run, and every number
traces back to its inputs. The tables' own columns and values are kept as they are.
"""

from __future__ import annotations

import io
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from pampa_common import layout
from pampa_common.hub import CommitOperationAdd

from pampa_assessment import settings
from pampa_assessment.embedding import MODEL_ID as EMBEDDING_MODEL
from pampa_assessment.embedding import MODEL_REVISION as EMBEDDING_REVISION
from pampa_assessment.layout import (
    KNN_DIR,
    LANGUAGES,
    LLM_DIR,
    LLM_LANGUAGES,
    LLM_METRICS,
    LLM_PREDICTIONS,
    METRICS,
    PLACES_DIR,
    PREDICTIONS,
)
from pampa_assessment.publish import RESULTS

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from pampa_common.hub import CommitOperation

TAGS = (
    "task",
    "unit",
    "pool",
    "labelling_round",
    "captioner",
    "source_dataset",
    "source_revision",
    "model",
    "model_revision",
)
# A pool folder and the file in it; photo folders have no pool.
_FOLDER = re.compile(
    r"^(?P<task>eunis|worldcover)/(?P<unit>sentences|photos)/(?:(?P<pool>yes|no|matched|translated)/)?"
    r"(?P<alias>lfm25|lfm3_vl|gemma4)/(?P<file>.+\.parquet)$"
)
TRANSLATED = "translated"
# (kind, file in the folder): the folder tables that are tagged.
KINDS = (
    ("llm_predictions", LLM_PREDICTIONS),
    (f"{TRANSLATED}_predictions", LLM_PREDICTIONS),
    ("metrics", LLM_METRICS),
    ("knn_predictions", f"{KNN_DIR}/{PREDICTIONS}"),
    ("knn_neighbours", f"{KNN_DIR}/neighbours.parquet"),
    ("knn_metrics", f"{KNN_DIR}/{METRICS}"),
    ("knn_regions", f"{KNN_DIR}/regions.parquet"),
    ("places_predictions", f"{PLACES_DIR}/{PREDICTIONS}"),
    ("places_metrics", f"{PLACES_DIR}/{METRICS}"),
    ("languages", LLM_LANGUAGES),
    ("languages_knn", f"{KNN_DIR}/{LANGUAGES}"),
)
RESULTS_CONFIG = "results"  # the card's first config: ``RESULTS``, every pool's scores
CONFIGS = ("llm_predictions", "knn_predictions")  # the kinds of folder table the card lists after it
_KIND_OF_FILE = {file: name for name, file in reversed(KINDS)}


def kind(path: str) -> str | None:
    """Return the kind of a folder table, or None for any other file."""
    match = _FOLDER.match(path)
    if match is None or match["file"] not in _KIND_OF_FILE:
        return None
    name = _KIND_OF_FILE[match["file"]]
    return f"{TRANSLATED}_predictions" if name == "llm_predictions" and match["pool"] == TRANSLATED else name


def folder(path: str) -> str | None:
    """Return the pool folder of a folder table, or None for any other file."""
    match = _FOLDER.match(path)
    return None if match is None or kind(path) is None else path.removesuffix(f"/{match['file']}")


def tagged(frame: pl.DataFrame, path: str, summary: Mapping[str, str]) -> pl.DataFrame:
    """Return the table at ``path`` led by its ``TAGS``, from its folder's ``summary``.

    Any other table is returned as it is.
    """
    match = _FOLDER.match(path)
    if match is None or kind(path) is None:
        return frame
    values = {
        **match.groupdict(),
        **_inputs(summary, photos=match["unit"] == "photos"),
        **_answering(match["file"], summary),
    }
    tags = [pl.lit(values[tag], dtype=pl.String).alias(tag) for tag in TAGS]
    return frame.select(*tags, pl.exclude(TAGS))


def _inputs(summary: Mapping[str, str], *, photos: bool) -> dict[str, str | None]:
    """Return the tags read from a folder's ``summary``: the texts' source and the language model."""
    source = (
        {"captioner": summary["captioner"], "source_dataset": settings.PHOTO_DATASET}
        if photos
        else {"labelling_round": summary["labelling_round"], "source_dataset": settings.SOURCE_DATASET}
    )
    return {
        "labelling_round": None,
        "captioner": None,
        **source,
        "source_revision": _loadable(summary["source_revision"]),
    }


def _answering(file: str, summary: Mapping[str, str]) -> dict[str, str | None]:
    """Return the model that answers the table ``file`` of a pool folder, by its method's folder.

    The language model's tables name the run's model; the nearest neighbours' name the embedding model.
    """
    if file.split("/", 1)[0] == LLM_DIR:
        return {"model": summary["model"], "model_revision": summary["model_revision"]}
    return {"model": EMBEDDING_MODEL, "model_revision": EMBEDDING_REVISION}


def method_tables(paths: Collection[str]) -> list[str]:
    """Return the folder tables of ``paths`` that a method other than the language model wrote, sorted.

    These are the tables whose ``model`` tags name the embedding model: ``retag`` writes
    them again when that rule changes.
    """
    return sorted(
        path for path in paths if (where := folder(path)) and not path.startswith(f"{where}/{LLM_DIR}/")
    )


def tagged_operations(
    operations: Sequence[CommitOperation], summary_of: Callable[[str], Mapping[str, str]]
) -> list[CommitOperation]:
    """Return a commit's operations with each listed table's upload ``tagged``.

    Every table upload also names, in its Parquet footer, the code commit that wrote it (``code_commit``).
    ``summary_of`` gives the ``summary.json`` of a pool folder.
    """
    return [_tagged_upload(operation, summary_of) for operation in operations]


def _tagged_upload(
    operation: CommitOperation, summary_of: Callable[[str], Mapping[str, str]]
) -> CommitOperation:
    """Return the upload of a table from a local file with ``code_commit`` in its footer, tagged when listed.

    Any other operation is returned as it is.
    """
    local = operation.path_or_fileobj if isinstance(operation, CommitOperationAdd) else None
    if not operation.path_in_repo.endswith(".parquet") or not isinstance(local, (str, Path)):
        return operation
    table = pl.read_parquet(local)
    where = folder(operation.path_in_repo)
    if where is not None:
        table = tagged(table, operation.path_in_repo, summary_of(where))
    buffer = io.BytesIO()
    table.write_parquet(buffer, metadata={"code_commit": layout.code_commit()})
    return CommitOperationAdd(operation.path_in_repo, buffer.getvalue())


def _loadable(revision: str) -> str:
    """Return a source revision that still exists: the photo results' squashed one maps to its tag."""
    gone = revision.startswith(settings.PHOTO_RESULTS_REVISION)
    return settings.PHOTO_DATASET_REVISION if gone else revision


def listing(paths: Collection[str]) -> str:
    """Return the card's config entries: ``results``, then each of ``CONFIGS`` that has files in ``paths``.

    The first entry is the default config, the one the Hub viewer opens on.
    """
    files = _listed(paths)
    names = [name for name in (RESULTS_CONFIG, *CONFIGS) if name in files]
    return "".join(_entry(name, files[name], default=name == names[0]) for name in names)


def _listed(paths: Collection[str]) -> dict[str, list[str]]:
    """Return the files of each config among ``paths``."""
    files: defaultdict[str, list[str]] = defaultdict(list)
    if RESULTS in paths:
        files[RESULTS_CONFIG].append(RESULTS)
    for path in sorted(paths):
        if (name := kind(path)) in CONFIGS:
            files[name].append(path)
    return files


def _entry(name: str, paths: list[str], *, default: bool) -> str:
    listed = "".join(f"  - {path}\n" for path in paths)
    marked = "  default: true\n" if default else ""
    return f"- config_name: {name}\n  data_files:\n{listed}{marked}"
