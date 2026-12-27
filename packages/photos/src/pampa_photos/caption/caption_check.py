"""Check real captions and caption embeddings against the published ones.

A caption worker (``scripts/g5k/caption_worker.sh``) writes the file of each item of its site's queue to the
outbox. This compares one of these files with what the dataset holds for the same photos, after a library
update or to try the launcher. It writes nothing.

The captions are drawn at random, with a seed per photo. Another batch or another GPU moves the last digits,
so the same seed can give another caption. How many are the same is told, and never fails. What must hold is
the model, the prompt and the seeds, and that the captions end by themselves and are about as long.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common.log import stage
from pampa_common.marks import Mark, settle, share, vector_marks

from pampa_photos import hub, packs
from pampa_photos.g5k.models import PROFILES
from pampa_photos.schema import VECTOR

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_photos.hub import HubApi, HubFs, Revision

KEYS = ["platform", "photo_id"]
SETTINGS = ("model", "model_revision", "prompt_sha256", "temperature", "image_budget", "seed")
WHOLE = 0.95  # captions that end by themselves, not at the longest length allowed
SAME_LENGTH = 0.9  # the shorter mean length over the longer one


@stage("published rows of the item")
def published(api: HubApi, fs: HubFs, folder: str, item: str, revision: Revision) -> pl.DataFrame:
    """The rows of ``item`` (``<source>/<shard or pack>``) in a folder of the dataset at ``revision``."""
    wanted = packs.expand([item])
    source = item.partition("/")[0]
    held = hub.list_files(api, f"{folder}/{source}/", revision=revision)
    path = next(path for path in held if wanted <= packs.expand([path.removeprefix(f"{folder}/")]))
    rows = pl.DataFrame(hub.read_columns(fs, path, None, revision))
    return rows if packs.is_single(path) else rows.filter(pl.col("shard").is_in(sorted(wanted)))


def compare_captions(before: pl.DataFrame, made: pl.DataFrame) -> list[Mark]:
    """Whether the captions ``made`` are of the same photos as ``before``, made the same way, and as whole."""
    both = before.join(made, on=KEYS, suffix="_new")
    alike = both.filter(pl.all_horizontal(pl.col(name) == pl.col(f"{name}_new") for name in SETTINGS))
    whole = both.filter(pl.col("finish_reason_new") == "stop", pl.col("caption_new").str.strip_chars() != "")
    shorter, longer = sorted([int(both["n_new_tokens"].sum()), int(both["n_new_tokens_new"].sum())])
    same = both.filter(pl.col("caption") == pl.col("caption_new"))
    return [
        Mark("photos captioned", share(both.height, before.height), 1.0),
        Mark("captions with the same model, prompt and seed", share(alike.height, both.height), 1.0),
        Mark("captions that end by themselves", share(whole.height, both.height), WHOLE),
        Mark("mean length, shorter over longer", share(shorter, longer), SAME_LENGTH),
        Mark("captions the same as published", share(same.height, both.height)),
    ]


def compare_vectors(before: pl.DataFrame, made: pl.DataFrame) -> list[Mark]:
    """Whether every caption of ``before`` has its vector in ``made``, close to the published one."""
    both = before.join(made, on=KEYS, suffix="_new")
    return [
        Mark("captions embedded", share(both.height, before.height), 1.0),
        *vector_marks(both[VECTOR].to_numpy(), both[f"{VECTOR}_new"].to_numpy()),
    ]


def main(*, results: Path, model: str, item: str, revision: Revision) -> None:
    """Compare the file of ``item`` in the outbox ``results`` with the dataset. Exits with 1 on a miss."""
    api, fs = hub.connect()
    before = published(api, fs, PROFILES[model].folder, item, revision)
    compare = compare_vectors if PROFILES[model].items.startswith("captions/") else compare_captions
    settle(compare(before, pl.read_parquet(results / item)))
