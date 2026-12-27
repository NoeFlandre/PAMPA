"""The density cap: in each H3 cell (resolution 5), keep at most CAP photos per platform and drop the rest.

Every platform is capped. Within a cell over the cap, the photos kept are the CAP whose SHA-256 key (fixed
seed, platform and photo id) sorts first, so the choice is deterministic and ignores the order of the rows.
The iNaturalist subset is already the best CAP per cell by contrast (`landscape.py`), so the cap keeps all of
it. The dropped photos are removed from every table of the dataset; nothing records them.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import TYPE_CHECKING, Any, cast

import h3.api.basic_int as h3_int
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common.files import replacing
from pampa_common.log import say

from pampa_photos import hub
from pampa_photos.index import INDEX_PREFIX

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

CAP = 1000  # photos per platform per H3 cell
RESOLUTION = 5  # H3 resolution of the capped cells (about 250 km²), as in the iNaturalist subset
SEED = "pampa-cap-v1"


def rank_key(platform: str, photo_id: str) -> str:
    """The sort key of a photo within its cell: fixed by the seed, the platform and the photo id."""
    return hashlib.sha256(f"{SEED}:{platform}:{photo_id}".encode()).hexdigest()


def select_drops(rows: Iterable[tuple[str, str, int]], *, cap: int = CAP) -> set[tuple[str, str]]:
    """The (platform, photo id) of the photos to drop, from (platform, photo id, H3 cell) rows.

    In each cell where a platform has more than `cap` photos, all but its `cap` with the smallest keys.
    """
    cells: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
    for platform, photo_id, cell in rows:
        cells[(platform, cell)].append((platform, photo_id))
    dropped: set[tuple[str, str]] = set()
    for members in cells.values():
        if len(members) > cap:
            ranked = sorted(members, key=lambda pair: rank_key(*pair))
            dropped.update(ranked[cap:])
    return dropped


def located(row: dict[str, Any]) -> bool:
    """True for a stored photo with coordinates."""
    located = row["status"] == "ok" and row["lat"] is not None and row["lon"] is not None
    return cast("bool", located)  # pragma: no mutate (types only)


LOCATED_COLUMNS = ["status", "lat", "lon"]  # what `located` reads


def located_rows(api: hub.HubApi, fs: hub.HubFs, columns: list[str]) -> list[dict[str, Any]]:
    """`columns` of the index rows that are stored photos with coordinates, read part by part from the Hub."""
    read = list(dict.fromkeys([*columns, *LOCATED_COLUMNS]))
    return [
        {name: row[name] for name in columns}
        for path in hub.list_files(api, INDEX_PREFIX)
        for row in hub.read_columns(fs, path, read).to_pylist()
        if located(row)
    ]


def dropped_photos(api: hub.HubApi, fs: hub.HubFs, *, cap: int = CAP) -> list[tuple[str, str, str]]:
    """(platform, photo id, shard) of every photo above `cap`, read from the index on the Hub."""
    rows = located_rows(api, fs, ["platform", "photo_id", "lat", "lon", "shard"])
    cells = [
        (r["platform"], r["photo_id"], h3_int.latlng_to_cell(r["lat"], r["lon"], RESOLUTION)) for r in rows
    ]
    shard_of = {(r["platform"], r["photo_id"]): r["shard"] for r in rows}
    return [(p, i, shard_of[(p, i)]) for p, i in sorted(select_drops(cells, cap=cap))]


def main(*, out: Path) -> None:
    """Write the photos above the cap to `dropped.parquet` in the folder `out`.

    Nothing is changed on the Hub here: the drop itself is `pampa-photos rewrite-cap`.
    """
    api, fs = hub.connect()
    drops = dropped_photos(api, fs)
    table = pa.table(
        {
            "platform": [p for p, _, _ in drops],
            "photo_id": [i for _, i, _ in drops],
            "shard": [s for _, _, s in drops],
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    with replacing(out / "dropped.parquet") as part:
        pq.write_table(table, part)
    per_platform: dict[str, int] = {}
    for platform, _, _ in drops:
        per_platform[platform] = per_platform.get(platform, 0) + 1
    say({"dropped": len(drops), "per_platform": per_platform})
