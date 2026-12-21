"""Refresh what the live root card shows from the pool folders already on the Hub.

``publish-comparison`` writes the card from local run roots. Once the runs are
published, this module works from the Hub alone: it reads each pool's small files
(summary, metrics, nearest-neighbour scores, per-source and gold tables) and redraws
the card's figures, the results table and every folder card. The root card's text is
edited by hand on the Hub since its review, so it is kept as it is: it is only checked
against the files, and the root figures it no longer shows are deleted.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import polars as pl
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from pampa_common import retry

from pampa_assessment import hub, settings
from pampa_assessment.balanced import BALANCED, read_balanced
from pampa_assessment.card import (
    KnnResults,
    PlaceResults,
)
from pampa_assessment.comparison import (
    Variant,
)
from pampa_assessment.comparison.figures import card_figures
from pampa_assessment.folder_readme import folder_readme
from pampa_assessment.held_out import LLM_HELD_OUT, read_held_out
from pampa_assessment.layout import (
    GEO_DIR,
    KNN_DIR,
    LLM_METRICS,
    METRICS,
    PLACES_DIR,
    SUMMARY,
)
from pampa_assessment.location import GAP
from pampa_assessment.publish import (
    ASSETS_FOLDER,
    HERO,
    RESULTS,
    legacy_deletions,
    locked,
)
from pampa_assessment.results import results_operation
from pampa_assessment.scoring import Summary

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

# The pools of the root card, in the order it lists them.
ROOT_POOLS = (
    "eunis/sentences/yes/lfm25",
    "eunis/sentences/no/lfm25",
    "eunis/sentences/yes/gemma4",
    "eunis/sentences/no/gemma4",
    "eunis/photos/gemma4",
    "eunis/photos/lfm3_vl",
    "worldcover/sentences/yes/lfm25",
    "worldcover/sentences/no/lfm25",
    "worldcover/sentences/yes/gemma4",
    "worldcover/sentences/no/gemma4",
    "worldcover/photos/gemma4",
    "worldcover/photos/lfm3_vl",
    "eunis/sentences/translated/lfm25",
    "eunis/sentences/translated/gemma4",
    "eunis/sentences/matched/lfm25",
    "eunis/sentences/matched/gemma4",
    "worldcover/sentences/translated/lfm25",
    "worldcover/sentences/translated/gemma4",
    "worldcover/sentences/matched/lfm25",
    "worldcover/sentences/matched/gemma4",
)
REGIONS = "regions.parquet"
# The only files a refresh reads: no predictions are downloaded.
SMALL_FILES = [
    "README.md",
    f"*/{SUMMARY}",
    f"*/{LLM_METRICS}",
    f"*/{KNN_DIR}/{METRICS}",
    f"*/{KNN_DIR}/{REGIONS}",
    f"*/{PLACES_DIR}/{METRICS}",
    f"*/{LLM_HELD_OUT}",
    f"*/{BALANCED}",
    f"*/{GEO_DIR}/{GAP}",
    f"*/{GEO_DIR}/{METRICS}",
]
# A Markdown link or image target, without its anchor; a bare anchor matches nothing.
_LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
_FIGURE = (".png", ".jpg", ".svg")


def hub_variant(folder: Path, name: str | None = None) -> Variant:
    """Return the pool whose files the Hub keeps in ``folder``."""
    record = json.loads((folder / SUMMARY).read_text(encoding="utf-8"))
    knn, places = folder / KNN_DIR, folder / PLACES_DIR
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(folder / LLM_METRICS),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        knn=KnnResults(pl.read_parquet(knn / METRICS), {}, pl.read_parquet(knn / REGIONS))
        if (knn / METRICS).exists()
        else None,
        places=PlaceResults(pl.read_parquet(places / METRICS), {}) if (places / METRICS).exists() else None,
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        folder=f"{name or folder.name}/",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        sentences=record.get("sentences", "original"),
        source_revision=record.get("source_revision", ""),
        location=_table(folder / GEO_DIR / GAP),
        location_metrics=_table(folder / GEO_DIR / METRICS),
        held_out=read_held_out(folder),
        balanced=read_balanced(folder),
    )


def _table(path: Path) -> pl.DataFrame | None:
    """Read the table at ``path``, or ``None`` when the folder has none."""
    return pl.read_parquet(path) if path.exists() else None


def broken_links(card: str, files: Sequence[str]) -> list[str]:
    """Return the files ``card`` links to, in the order it does, that ``files`` does not hold."""
    held = set(files)
    return [link for link in _links(card) if link not in held]


def orphan_figures(card: str, files: Sequence[str]) -> list[str]:
    """Return the root card's figures in ``files`` (under ``assets/``) that ``card`` never links to."""
    linked = set(_links(card))
    return sorted(
        path
        for path in files
        if path.startswith(ASSETS_FOLDER) and path.endswith(_FIGURE) and path not in linked
    )


def checked(card: str, files: Sequence[str]) -> str:
    """Return ``card``, refused if it links to a file the repo lacks or leaves a figure unlinked."""
    problems = [f"no such file: {path}" for path in broken_links(card, files)]
    problems += [f"not on the card: {path}" for path in orphan_figures(card, files)]
    if problems:
        raise ValueError("; ".join(problems))
    return card


def _links(card: str) -> list[str]:
    """Return the repository files ``card`` links to: no web addresses, no bare anchors."""
    return [
        target for target in _LINK.findall(card) if "://" not in target and not target.startswith("mailto:")
    ]


def refresh_operations(root: Path, files: Sequence[str]) -> list[CommitOperationAdd | CommitOperationDelete]:
    """Return the root card's figures, the results table and every pool folder's card, from ``root``.

    ``root`` is a download of the dataset's ``SMALL_FILES``, ``files`` its file list. The live
    root card (``root / "README.md"``) is never rewritten: only the figures it shows are drawn,
    root figures it no longer shows are deleted, and the refresh is refused if it links to a file
    the repo lacks.
    """
    pools = {name: hub_variant(root / name, name) for name in ROOT_POOLS if (root / name).is_dir()}
    card = (root / "README.md").read_text(encoding="utf-8")
    figures = _shown_figures(card, list(pools.values()))
    listed = sorted({*files, RESULTS, *figures})
    stale = orphan_figures(card, listed)
    checked(card, sorted({*listed, HERO} - set(stale)))
    return [
        *(CommitOperationAdd(path, image) for path, image in figures.items()),
        *(CommitOperationDelete(path) for path in stale),
        results_operation(root, pools),
        *_folder_cards(pools, files),
    ]


def _shown_figures(card: str, pools: list[Variant]) -> dict[str, bytes]:
    """Return the root figures ``card`` links to, drawn from ``pools``."""
    shown = set(_links(card))
    return {path: image for path, image in card_figures(pools).items() if path in shown}


def folder_operations(root: Path, files: Sequence[str]) -> list[CommitOperationAdd | CommitOperationDelete]:
    """Return every pool folder's short card, from its files in ``root``, and the retired files' deletions.

    ``root`` is a download of the dataset's ``SMALL_FILES``, ``files`` its file list. The root card
    and its figures are left as they are.
    """
    pools = {name: hub_variant(root / name, name) for name in ROOT_POOLS if (root / name).is_dir()}
    return [*_folder_cards(pools, files), *legacy_deletions(files)]


def _folder_cards(pools: dict[str, Variant], files: Sequence[str]) -> list[CommitOperationAdd]:
    """Return every pool folder's short card, from its pool and the files of its folder."""
    return [
        CommitOperationAdd(f"{name}/README.md", folder_readme(pool, in_folder(files, name)).encode("utf-8"))
        for name, pool in pools.items()
    ]


def in_folder(files: Sequence[str], name: str) -> list[str]:
    """Return the paths of ``files`` inside folder ``name``, relative to it."""
    prefix = f"{name}/"
    return [path.removeprefix(prefix) for path in files if path.startswith(prefix)]


def publish_root_card(pr: str | None = None) -> str:  # pragma: no cover
    """Refresh the figures, the results table and the folder cards, refused if the target moved since.

    The commit opens a Hub pull request for the dataset's owner to merge, or goes to the open
    pull request ``pr`` (``refs/pr/N``) when given; it never goes to main. Return its URL or id.
    """
    api = HfApi()
    target = pr or "main"
    head = retry.retry(
        lambda: api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    )
    root = hub.snapshot(settings.RESULTS_DATASET, list(SMALL_FILES), revision=head)
    files = retry.retry(
        lambda: api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head)
    )
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=locked(refresh_operations(root, files)),
        commit_message="Refresh the figures, the results table and the folder cards from the published pools",
        parent_commit=head,
        revision=pr,
        create_pr=pr is None,
    )
    return info.pr_url or info.oid
