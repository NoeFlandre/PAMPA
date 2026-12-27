"""The raw OpenStreetMap input of the Corpus: the 386 Geofabrik extracts kept as ``EXTRACTS`` on the Hub.

``fetch`` downloads them as the Corpus read them, each checked against the snapshot's SHA-256 (Geofabrik
itself serves only current extracts). The map of their polygons per H3 cell counts every polygon, whether or
not the Corpus kept it, with the polygon selection of the Corpus extraction (``osmium export`` of polygon
geometries, ``area_tags`` and ``linear_tags`` on, see ``OSMIUM_CONFIG``):

1. ``count`` (one Grid'5000 job per batch of extracts): each polygon's centroid, as its H3 cell of
   ``geo.CELL_RESOLUTION``, with its OSM type and id, in one Parquet file per extract;
2. ``write_counts``: polygons per cell over all those files, each OSM object counted once (an object that
   crosses an extract's border is in several extracts), in one small file. ``draw`` draws it with the Corpus
   map code.

    pampa-corpus geofabrik-fetch --out pbf/ --region andorra-latest  # the inputs, checked (all by default)
    pampa-corpus geofabrik-index --pbf pbf/ --manifests manifests/ --out extracts.csv  # the dataset's index
    pampa-corpus geofabrik-count --out cells/ --shard 0 --shards 40
    pampa-corpus geofabrik-map --cells cells/ --counts polygons_per_cell.parquet --out polygons_map.png
"""

import io
import json
import subprocess
from collections.abc import Iterable, Iterator
from importlib.resources import files
from pathlib import Path
from typing import IO

import numpy as np
import polars as pl
import shapely
from pampa_common import worldmap
from pampa_common.files import replacing, save
from pampa_common.log import say
from pampa_common.pinned import checksum

from pampa_corpus import hub
from pampa_corpus.publish import geo

EXTRACTS = "NoeFlandre/osm-geofabrik-raw-pbf-extracts"
EXTRACTS_REVISION = "v1.0"  # the snapshot the Corpus was built from (data identical to 9424ac4)
OSMIUM_CONFIG = files("pampa_corpus").joinpath("osmium-export.json")
CHUNK_BYTES = 1 << 26  # osmium's output is parsed 64 MiB at a time
OSM_TYPE = pl.Enum(["way", "relation"])  # an area is a closed way or a multipolygon relation
SCHEMA = {"osm_type": OSM_TYPE, "osm_id": pl.Int64, "cell": pl.UInt64}
MAP = "assets/polygons_map.png"  # the map of the extracts' card, as draw writes it
COUNTS = "assets/polygons_per_cell.parquet"  # the counts it is drawn from: cell and polygons
INDEX = "extracts.csv"  # one row per extract, as INDEX_SCHEMA
INDEX_SCHEMA = {
    "file": pl.String, "geofabrik_region": pl.String, "continent": pl.String, "size_bytes": pl.Int64,
    "sha256": pl.String, "osm_timestamp": pl.String, "replication_sequence": pl.Int64,
    "bbox_west": pl.Float64, "bbox_south": pl.Float64, "bbox_east": pl.Float64, "bbox_north": pl.Float64,
    "polygons": pl.Int64,
}  # fmt: skip
GEOFABRIK = "https://download.geofabrik.de/"


def fetch(dest: Path, stems: Iterable[str] = ()) -> list[Path]:
    """Download the extracts ``<stem>.osm.pbf`` (all of them by default) of the snapshot into ``dest``.

    Each file's SHA-256 is checked against ``extracts.csv``; a file that differs is an error.
    """
    patterns = [f"{stem}.osm.pbf" for stem in stems] or ["*.osm.pbf"]
    hub.snapshot(EXTRACTS, hub.revision_of(EXTRACTS, EXTRACTS_REVISION), dest, [INDEX, *patterns])
    paths = sorted(dest.glob("*.osm.pbf"))
    check(paths, dest / INDEX)
    return paths


def check(paths: Iterable[Path], index: Path) -> None:
    """Fail unless each file's SHA-256 is the one ``index`` (``extracts.csv``) gives for its name."""
    expected = dict(pl.read_csv(index).select("file", "sha256").iter_rows())
    if bad := [path.name for path in paths if checksum(path) != expected.get(path.name)]:
        raise ValueError(f"SHA-256 differs from {INDEX}: {', '.join(bad)}")


def fileinfo_command(pbf: Path) -> list[str]:
    """``osmium fileinfo`` of ``pbf`` as JSON: its header only, without reading the data."""
    return ["osmium", "fileinfo", "--json", str(pbf)]


def header(pbf: Path) -> dict[str, str | int | float]:
    """The Geofabrik region, OSM data timestamp, replication sequence and bounding box in ``pbf``'s header."""
    run = subprocess.run(fileinfo_command(pbf), capture_output=True, check=True, timeout=600)  # noqa: S603  fixed arguments
    info = json.loads(run.stdout)["header"]
    option = info["option"]
    region = option["osmosis_replication_base_url"].removeprefix(GEOFABRIK).removesuffix("-updates")
    west, south, east, north = info["boxes"][0]
    return {
        "geofabrik_region": region,
        "continent": region.split("/")[0],
        "osm_timestamp": option["osmosis_replication_timestamp"],
        "replication_sequence": int(option["osmosis_replication_sequence_number"]),
        "bbox_west": west, "bbox_south": south, "bbox_east": east, "bbox_north": north,
    }  # fmt: skip


def index(pbfs: Iterable[Path], manifests: Path) -> pl.DataFrame:
    """``extracts.csv``: one row per extract, its polygon count from the Corpus manifest in ``manifests``.

    Each file's SHA-256 must be the one its manifest recorded: the index lists only what the Corpus read.
    """
    rows, bad = [], []
    for pbf in sorted(pbfs):
        manifest = json.loads(
            (manifests / f"{pbf.name.removesuffix('.osm.pbf')}.manifest.json").read_text(encoding="utf-8")
        )
        digest = checksum(pbf)
        if digest != manifest["source"]["sha256"]:
            bad.append(pbf.name)
        rows.append({
            "file": pbf.name, **header(pbf), "size_bytes": pbf.stat().st_size, "sha256": digest,
            "polygons": manifest["counts"]["emitted_features"],
        })  # fmt: skip
    if bad:
        raise ValueError(f"SHA-256 differs from the Corpus manifest: {', '.join(bad)}")
    return pl.DataFrame(rows, schema=INDEX_SCHEMA)


def export_command(pbf: Path) -> list[str]:
    """``osmium export`` of every polygon of ``pbf``, as PostgreSQL COPY text on stdout."""
    return [
        "osmium", "export", str(pbf), "--output-format", "pg", "--config", str(OSMIUM_CONFIG),
        "--geometry-types", "polygon", "--output", "-",
        "--index-type", f"sparse_file_array,{nodes_file(pbf)}",
    ]  # fmt: skip


def nodes_file(pbf: Path) -> Path:
    """Where ``export`` keeps the places of the nodes of ``pbf``: on disk, 16 bytes each, not in memory."""
    return pbf.with_name(f"{pbf.name}.nodes")


def chunks(stream: IO[bytes], size: int = CHUNK_BYTES) -> Iterator[bytes]:
    """``stream`` in pieces of about ``size`` bytes, each ending at a line end."""
    rest = b""
    while block := stream.read(size):
        block = rest + block
        cut = block.rfind(b"\n") + 1
        rest = block[cut:]
        if cut:
            yield block[:cut]
    if rest:
        yield rest


def export(pbf: Path) -> Iterator[bytes]:
    """The output of ``export_command(pbf)`` in ``chunks``; fails once read if osmium failed."""
    try:
        with subprocess.Popen(export_command(pbf), stdout=subprocess.PIPE) as proc:  # noqa: S603  fixed arguments
            assert proc.stdout is not None  # noqa: S101  stdout=PIPE always sets it
            yield from chunks(proc.stdout)
    finally:
        nodes_file(pbf).unlink(missing_ok=True)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, export_command(pbf))


def rows(chunk: bytes) -> pl.DataFrame:
    """COPY rows: hex WKB, OSM type, id, and tags as JSON (COPY doubles its backslashes: undone here)."""
    return pl.read_csv(
        io.BytesIO(chunk), separator="\t", has_header=False, quote_char=None,
        schema={"wkb": pl.String, "osm_type": OSM_TYPE, "osm_id": pl.Int64, "tags": pl.String},
    ).with_columns(pl.col("tags").str.replace_all("\\\\", "\\", literal=True))  # fmt: skip


def parse(chunk: bytes) -> pl.DataFrame:
    """The OSM type, id and centroid cell of each polygon in COPY rows (see ``rows``) that has a shape."""
    polygons = rows(chunk)
    centres = shapely.centroid(shapely.from_wkb(polygons["wkb"].to_numpy(), on_invalid="ignore"))
    placed = ~(shapely.is_missing(centres) | shapely.is_empty(centres))
    lon, lat = shapely.get_coordinates(centres[placed]).T
    return polygons.filter(placed).select(
        "osm_type", "osm_id", cell=pl.Series(geo.h3_cells(lon, lat, geo.CELL_RESOLUTION), dtype=pl.UInt64)
    )


def count(pbf: Path, out: Path) -> int:
    """Write the cell of each polygon of ``pbf`` to ``out`` (Parquet); return the number of polygons."""
    frames = [parse(chunk) for chunk in export(pbf)]
    cells = pl.concat(frames) if frames else pl.DataFrame(schema=SCHEMA)
    out.parent.mkdir(parents=True, exist_ok=True)
    with replacing(out) as tmp:  # a file in place counts as done: a killed job must not leave half of one
        cells.write_parquet(tmp)
    return cells.height


def stems(shard: int = 0, shards: int = 1) -> list[str]:
    """The extracts' names without ``.osm.pbf``, sorted, every ``shards``-th from ``shard``."""
    names = hub.list_files(EXTRACTS, hub.revision_of(EXTRACTS, EXTRACTS_REVISION))
    return sorted(name.removesuffix(".osm.pbf") for name in names if name.endswith(".osm.pbf"))[shard::shards]


def count_regions(stems: Iterable[str], out: Path, work: Path) -> None:
    """``count`` each extract ``<stem>.osm.pbf`` into ``out/<stem>.parquet``, skipping those already done.

    Each extract is downloaded into ``work``, checked against ``extracts.csv`` and deleted once counted, so
    the node holds one at a time.
    """
    expected = hub.download(EXTRACTS, INDEX, EXTRACTS_REVISION, work)
    for stem in stems:
        target = out / f"{stem}.parquet"
        if target.exists():
            continue
        pbf = hub.download(EXTRACTS, f"{stem}.osm.pbf", EXTRACTS_REVISION, work)
        check([pbf], expected)
        say(f"{stem}: {count(pbf, target):,} polygons")
        pbf.unlink()


PARTS = 32  # the objects are counted once in this many parts: 846 million at once need 40 GB of memory


def cell_counts(paths: Iterable[Path], parts: int = PARTS) -> tuple[np.ndarray, np.ndarray]:
    """Each H3 cell holding polygons and its number of distinct OSM objects (``osm_type``, ``osm_id``).

    One of ``parts`` parts of the ids is in memory at a time: every copy of an object is in the same part.
    """
    polygons = pl.scan_parquet(list(paths))
    counts = pl.concat(
        polygons.filter(pl.col("osm_id") % parts == part)
        .unique(["osm_type", "osm_id"], keep="any")
        .group_by("cell")
        .agg(n=pl.len())
        .collect(engine="streaming")
        for part in range(parts)
    )
    counts = counts.group_by("cell").agg(pl.col("n").sum()).sort("cell")
    return counts["cell"].to_numpy(), counts["n"].to_numpy()


MAP_LABEL = f"Polygons per H3 cell (resolution {geo.CELL_RESOLUTION}). Light grey: land with no polygon."


def write_counts(cells_dir: Path, path: Path) -> int:
    """Write the polygons per H3 cell counted in ``cells_dir`` to ``path``; return the number of polygons."""
    cells, values = cell_counts(sorted(cells_dir.glob("*.parquet")))
    save(path, pl.DataFrame({"cell": cells, "polygons": values}).write_parquet, compression="zstd")
    return int(values.sum())


def draw(counts: Path, path: Path, *, label: str = MAP_LABEL) -> None:
    """The map of the polygons per H3 cell in ``counts``, with ``label`` under its key."""
    table = pl.read_parquet(counts)
    worldmap.counts_map(table["cell"].to_numpy(), table["polygons"].to_numpy(), path, label)
