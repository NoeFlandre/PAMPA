"""Data of the corpus explorer Space (``space/``): map cells, a balanced sample and its search index.

``build`` reads one release of the corpus and writes, into ``out``:

* ``cells.parquet``: every H3 cell (resolution ``RESOLUTION``) holding relevant sentences, with their count
  in total and per source over the whole release, its most frequent language, and how many of them are in
  the sample;
* ``sentences.parquet``: the sample, ``SENTENCE_COLUMNS``, one row per distinct text. It holds the relevant
  sentences of at least ``MIN_CHARS`` with a vector in ``embeddings``, at most the same number per
  (cell, source) pair, chosen by ``id`` (a hash, so an unbiased draw): sparse places and small sources
  keep all theirs;
* ``index.faiss``: up to two vectors per sampled sentence, its text's (``embeddings``) and its English
  translation's (``embeddings_en``), under ``vector_id(row, kind)``, both found by the SHA-256 of their text
  (``label.text.KEY_COLUMN``). A sentence already in English has one; so a query in any language meets a
  sentence in either;
* ``places.parquet`` and ``places.npy``: each cell with at least ``PLACE_MIN`` relevant texts with a vector,
  the PCA of their mean text vectors (one per cell, unit length; each text counted once): the first three
  components as a colour (``r``, ``g``, ``b``, each scaled between its 2nd and 98th percentile, as on the
  dataset card), and the first ``PLACE_DIMS`` as unit vectors (float16, row for row), to find places that
  read alike;
* ``breakdown.parquet`` and ``breakdown.npy``: the relevant sentences per resolution, cell, source and
  language (``relevant``), so the map's layers follow its filters, and the PCA of any filter's places: how
  many texts of each have a vector (``embedded``) and their mean, centred and projected on the sample's first
  ``REDUCED_DIMS`` principal axes (float16, row for row). A filter's place pools its rows, weighted by
  ``embedded``, so its PCA covers every relevant text, not only the sample;
* ``manifest.json``: the release, and the model and instruction to embed queries with.

The vectors are inner-product searchable (they are L2-normalised). ``FACTORY`` compresses them to a few
hundred bytes each, so the same build scales from the sample to the whole corpus.
"""

import json
import tempfile
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from pampa_common import harrier, parquet
from pampa_common.files import replacing, save_text
from pampa_common.log import counted, stage
from pampa_common.vectors import unit_rows
from pampa_common.world import EXPLORER_RESOLUTION, EXPLORER_RESOLUTIONS

if TYPE_CHECKING:
    import faiss

from pampa_common.cells import with_cells
from pampa_common.text_keys import text_key
from pampa_common.vectors import Sums, prefetched

from pampa_corpus import hub
from pampa_corpus.build.release import EXPLORER_SPACE, REPO
from pampa_corpus.defaults import EXPLORER_SAMPLE
from pampa_corpus.hub import Revision
from pampa_corpus.label import attach
from pampa_corpus.label.text import KEY_COLUMN
from pampa_corpus.publish import geo, stats, themes

RESOLUTION = EXPLORER_RESOLUTION  # the map opens at cells of about 1,770 km²: coarser than the card maps
RESOLUTIONS = EXPLORER_RESOLUTIONS  # the cells the map can show: its own, and coarser and finer ones
MIN_PLACES = 2  # a PCA of the places needs at least two
FACTORY = "OPQ128,IVF4096,PQ128"  # 128 bytes per vector, rotated for PQ; about 3M vectors in 4096 lists
TRAIN = 262_144  # vectors the index is trained on
MIN_CHARS = 40  # shorter texts are mostly names and fragments ("Rice paddies."): counted, not sampled
SOURCES = ("website", "osm_description", "wikipedia", "wikivoyage")
SENTENCE_COLUMNS = (
    "id", "text", "text_en", "translation", "language", "source", "url", "name", "osm_tag",
    "lat", "lon", "cell",
)  # fmt: skip
TEXT, ENGLISH = 0, 1  # the kinds of vector of a sentence
PLACE_MIN = 5  # texts with a vector a cell needs for a mean vector
PLACE_DIMS = 128  # principal components kept to compare places
REDUCED_DIMS = 64  # principal axes kept per place, source and language, for the PCA of any filter's places


def vector_id[T: (int, pl.Expr)](row: T, kind: int) -> T:
    """The index id of a sampled sentence's vector: its row in the sample and the vector's kind."""
    return 2 * row + kind


def relevant(release: Path, scratch: Path) -> pl.LazyFrame:
    """The release's rows labelled relevant by the current round, with their ``text_sha256``.

    ``scratch`` keeps the hashes found for each row (``attach.beside``).
    """
    labels = pl.scan_parquet(release / attach.folder(attach.CURRENT) / "decisions.parquet")
    yes = labels.filter(pl.col("decision") == "yes").select("id", "text_sha256")
    rows = attach.beside(attach.data_files(release), [yes], scratch / "relevant")
    return rows.filter(pl.col("text_sha256").is_not_null())


def cell_column(resolution: int) -> str:
    """The column of the sample's cells at ``resolution``: ``cell`` for the map's own."""
    return "cell" if resolution == RESOLUTION else f"cell_r{resolution}"


def with_resolutions(sentences: pl.DataFrame) -> pl.DataFrame:
    """``sentences`` with a ``cell_r<resolution>`` column for each of ``RESOLUTIONS``.

    The map's own resolution stays ``cell``. Each column holds the cell the sentence is in, so a coarser cell
    can list its sentences.
    """
    for resolution in RESOLUTIONS:
        if resolution != RESOLUTION:
            sentences = with_cells(sentences, resolution, cell_column(resolution))
    return sentences


@stage("sentences per cell")
def cell_counts(rows: pl.LazyFrame) -> pl.DataFrame:
    """Per cell: the relevant sentences, in total (``relevant``) and per source; its top ``language``."""
    per_source = [(pl.col("source") == s).sum().cast(pl.Int64).alias(s) for s in SOURCES]
    spots = rows.group_by("lat", "lon", "language").agg(pl.len().alias("relevant"), *per_source)
    placed = with_cells(spots.collect(engine="streaming"), RESOLUTION).drop("lat", "lon")
    languages = placed.group_by(hexagon="cell", language="language").agg(n=pl.col("relevant").sum())
    top = stats.dominant_language(languages).rename({"hexagon": "cell"})
    counts = placed.drop("language").group_by("cell").agg(pl.all().sum())
    return counts.join(top, on="cell").sort("cell")


def cap(sizes: np.ndarray, target: int) -> int:
    """The largest per-group number keeping the total of ``min(size, cap)`` within ``target`` (1 at least).

    With no group at all (no text to sample), 1.
    """
    low, high = 1, int(sizes.max(initial=1))
    while low < high:
        mid = (low + high + 1) // 2
        if np.minimum(sizes, mid).sum() <= target:
            low = mid
        else:
            high = mid - 1
    return low


@stage("sample of the sentences")
def sample(
    rows: pl.LazyFrame, embeddings: Path, scratch: Path, target: int = EXPLORER_SAMPLE
) -> pl.DataFrame:
    """At most ``cap`` texts with a vector per (cell, source), the smallest ``id``s; sorted by ``id``.

    A text written more than once counts once, at the row with its smallest ``id``; texts shorter than
    ``MIN_CHARS`` are left out. They pass through a file of ``scratch``, because polars would keep in memory
    every text it read to find them.
    """
    embedded = pl.scan_parquet(embeddings / "*.parquet").select(text_sha256=KEY_COLUMN["embeddings"])
    long = rows.filter(pl.col("text").str.len_chars() >= MIN_CHARS)
    texts = stats.smallest_ids(long.select("id", "text_sha256", "source", "lat", "lon"), "text_sha256")
    pool = texts.lazy().join(embedded, on="text_sha256", how="semi").select("id", "source", "lat", "lon")
    del texts
    pool = with_cells(pool.collect(engine="streaming"), RESOLUTION)
    keep = cap(pool.group_by("cell", "source").len()["len"].to_numpy(), target)
    chosen = pool.filter(pl.col("id").rank("ordinal").over("cell", "source") <= keep).select("id", "cell")
    path = scratch / "sample.parquet"
    parquet.save(path, rows.join(chosen.lazy(), on="id").select(SENTENCE_COLUMNS))
    return pl.read_parquet(path).sort("id")


def _keys(sentences: pl.DataFrame, column: str, kind: int) -> pl.DataFrame:
    """Each row's index id for ``kind`` and the SHA-256 of its ``column`` (English: translated rows only)."""
    numbered = sentences.with_row_index("row")
    if kind == ENGLISH:
        numbered = numbered.filter(pl.col("translation") == "nllb")
    return numbered.select(vector=vector_id(pl.col("row"), kind).cast(pl.Int64), key=text_key(column))


def _found(folder: Path, keys: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``keys`` whose ``key`` has a vector in ``folder``, sorted by index id (``vector``)."""
    held = pl.scan_parquet(folder / "*.parquet").select(key=KEY_COLUMN[folder.name])
    return keys.lazy().join(held, on="key", how="semi").sort("vector").collect(engine="streaming")


def _copy(folder: Path, found: pl.DataFrame, into: np.ndarray) -> None:
    """The vector of each row of ``found`` (``_found``), in its order, into the rows of ``into``."""
    rows = found.select("key").with_row_index("row")
    for shard in sorted(folder.glob("*.parquet")):
        keys, held = themes.read_vectors(shard)
        match = keys.rename("key").to_frame().with_row_index("at").join(rows, on="key")
        into[match["row"].to_numpy()] = held[match["at"].to_numpy()]


def on_disk(path: Path, rows: int, dims: int) -> np.ndarray:
    """A float32 matrix in the file ``path``: the system keeps in memory only the part that fits."""
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(rows, dims))


@stage("vectors of the sample")
def vectors(sentences: pl.DataFrame, release: Path, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Index ids and vectors of the sample: each row's text vector, then the translated ones' translation's.

    The vectors are float32, on disk in ``path``: 12 GB for the sample of a release.
    """
    texts, english = release / "embeddings", release / "embeddings_en"
    found = {
        texts: _found(texts, _keys(sentences, "text", TEXT)),
        english: _found(english, _keys(sentences, "text_en", ENGLISH)),
    }
    ids = np.concatenate([rows["vector"].to_numpy() for rows in found.values()])
    schema = pq.read_schema(next(texts.glob("*.parquet")))
    matrix, start = on_disk(path, len(ids), schema.field("vector").type.list_size), 0
    for folder, rows in found.items():
        _copy(folder, rows, matrix[start : start + rows.height])
        start += rows.height
    return ids, matrix


ADDED = 1 << 16  # vectors added to the index at a time: FAISS copies them to rotate them


ROTATION_VECTORS = 1 << 16  # vectors the rotation is trained on: what FAISS takes


def _train_rotation(opq: "faiss.OPQMatrix", vectors: np.ndarray) -> None:
    """Train the rotation that comes before the compression of the vectors, as ``opq.train`` does.

    Each round compresses the rotated vectors, then finds the rotation that brings them closest to what the
    compression kept. FAISS finds it with an old LAPACK routine, 16 times slower than NumPy's on 1024
    dimensions, and that was most of the time of the whole index.
    """
    import faiss

    centred, dims = vectors - vectors.mean(axis=0), vectors.shape[1]
    start = np.random.default_rng(0).normal(size=(dims, dims)).astype(np.float32)
    rotation = np.linalg.qr(start)[0]
    codec: Any = faiss.ProductQuantizer(dims, opq.M, 8)
    codec.cp.max_points_per_centroid = 1000
    codec.cp.niter = opq.niter_pq_0
    for _ in counted(range(opq.niter), "rounds of training of the rotation of the search index"):
        rotated = centred @ rotation.T
        codec.train(rotated)
        codec.train_type, codec.cp.niter = faiss.ProductQuantizer.Train_hot_start, opq.niter_pq
        left, _, right = np.linalg.svd(codec.decode(codec.compute_codes(rotated)).T @ centred)
        rotation = left @ right
    faiss.copy_array_to_vector(rotation.ravel(), opq.A)
    opq.is_trained = opq.is_orthonormal = True


def index(vectors: np.ndarray, ids: np.ndarray, factory: str = FACTORY) -> "faiss.Index":
    """A FAISS inner-product index of ``vectors`` under ``ids``, trained on up to ``TRAIN`` of them."""
    import faiss

    built = faiss.index_factory(vectors.shape[1], factory, faiss.METRIC_INNER_PRODUCT)
    picks = np.random.default_rng(0).permutation(len(vectors))[:TRAIN]
    if isinstance(built, faiss.IndexPreTransform) and isinstance(
        first := faiss.downcast_VectorTransform(built.chain.at(0)), faiss.OPQMatrix
    ):
        _train_rotation(first, vectors[np.sort(picks[:ROTATION_VECTORS])])
    with stage("training of the search index"):
        built.train(vectors[np.sort(picks)])
    for start in counted(range(0, len(vectors), ADDED), "parts of the search index"):
        part = slice(start, start + ADDED)
        built.add_with_ids(vectors[part], ids[part].astype(np.int64))
    return built


def read_index(path: Path) -> "faiss.Index":
    """Load a FAISS index from ``path``."""
    import faiss

    return faiss.read_index(str(path))


@stage("principal axes")
def principal_axes(vectors: np.ndarray, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The mean of ``vectors`` and their first ``REDUCED_DIMS`` principal axes, as columns.

    The axes past the vectors' own dimension are zero, so ``(v - mean) @ axes`` always has ``REDUCED_DIMS``
    values. The centred vectors are on disk, in ``path``.
    """
    centre = vectors.mean(axis=0)
    centred = np.subtract(vectors, centre, out=on_disk(path, *vectors.shape))
    _, axes = np.linalg.eigh(centred.T @ centred)  # ascending: the main axes are the last ones
    kept = axes[:, ::-1][:, :REDUCED_DIMS]
    return centre, np.pad(kept, ((0, 0), (0, REDUCED_DIMS - kept.shape[1]))).astype(np.float32)


def _square(rows: np.ndarray) -> np.ndarray:
    """A small matrix with the singular values and axes of ``rows``, or ``rows`` if there are few.

    ``svd`` starts with the same step on a tall matrix, so the axes are the same to the last bit. But it also
    makes a second matrix as large as ``rows``, which takes 2 GB for the smallest places.
    """
    if len(rows) <= 2 * rows.shape[1]:
        return rows
    return np.asarray(np.linalg.qr(rows.astype(np.float64), mode="r"))  # NumPy's types say a tuple


def _pca_places(cells: list[str], means: np.ndarray) -> tuple[pl.DataFrame, np.ndarray]:
    """The PCA of each place's mean vector.

    Gives its colour (``r``, ``g``, ``b``) and its ``PLACE_DIMS`` vector; none without two places.
    """
    if len(cells) < MIN_PLACES:
        empty = pl.DataFrame(schema={"cell": pl.String, **dict.fromkeys("rgb", pl.UInt8)})
        return empty, np.zeros((0, PLACE_DIMS), np.float16)
    centred = unit_rows(means)
    centred -= centred.mean(axis=0)
    _, spread, axes = np.linalg.svd(_square(centred), full_matrices=False)
    axes = axes.astype(centred.dtype)
    kept = min(PLACE_DIMS, int((spread > 1e-6 * spread[0]).sum()))  # no axis along which places do not differ
    scores = centred @ axes[:kept].T
    first = np.pad(scores[:, :3], ((0, 0), (0, max(0, 3 - scores.shape[1]))))
    rgb = np.round(stats.unit_scale(first) * 255).astype(np.uint8)
    colours = pl.DataFrame({"cell": cells, "r": rgb[:, 0], "g": rgb[:, 1], "b": rgb[:, 2]})
    unit = unit_rows(scores)
    return colours, unit.astype(np.float16)


def short_key(sha256: str) -> pl.Expr:
    """The first half of a column of SHA-256, as a number: 16 bytes a row in memory instead of 80."""
    return pl.col(sha256).str.slice(0, 32).str.to_integer(base=16, dtype=pl.UInt128)


def texts_of(rows: pl.LazyFrame) -> pl.DataFrame:
    """Each relevant text once per place, source and language it is written in.

    Columns ``key`` (``short_key``), ``lat``, ``lon``, ``source`` and ``language``. ``first`` marks where the
    text counts in the unfiltered means: the row of its smallest ``id``. So a text written at several places
    counts once there, and in every place, source and language for the filters.
    """
    keys = ["text_sha256", "lat", "lon", "source", "language"]
    first = pl.col("id") == pl.col("id").min().over("text_sha256")
    names = pl.col("source", "language").cast(pl.Categorical)
    return stats.in_parts(
        rows,
        "text_sha256",
        lambda part: (
            part.group_by(keys)
            .agg(pl.col("id").min())
            .select(short_key("text_sha256").alias("key"), "lat", "lon", names, first=first)
        ),
    )


@dataclass(frozen=True)
class PlaceMeans:
    """The mean text vector of each place, unfiltered and per source and language."""

    places: dict[int, tuple[list[str], np.ndarray]]  # {resolution: (cells, means)}, with PLACE_MIN texts
    groups: pl.DataFrame  # ``breakdown``'s rows with how many of their texts have a vector (``embedded``)
    reduced: np.ndarray  # each group's mean vector on the main axes (float16, row for row with ``groups``)


TEXTS_AT_A_TIME = 10_000  # vectors in memory as float32 at a time


@dataclass(frozen=True)
class _Level:
    """The sums of one resolution, and the row of each ``spot`` in them."""

    cells: pl.Series  # the cells of ``places``
    places: Sums
    place_of: np.ndarray  # negative in a cell with fewer than PLACE_MIN texts
    group_of: np.ndarray


def _level(spots: pl.DataFrame, groups: pl.DataFrame, resolution: int, dims: int) -> _Level:
    """The sums to fill at ``resolution``, for the ``spots`` (``_spots``) and the numbered ``groups``."""
    cells = with_cells(spots, resolution)
    totals = cells.group_by("cell").agg(pl.col("texts").sum()).filter(pl.col("texts") >= PLACE_MIN)
    kept = totals.select("cell").sort("cell").with_row_index("place")
    rows = cells.join(kept, on="cell", how="left", maintain_order="left").join(
        groups.filter(pl.col("resolution") == resolution),
        on=["cell", "source", "language"],
        how="left",
        maintain_order="left",
    )
    place, group = (rows[name].cast(pl.Int64).fill_null(-1).to_numpy() for name in ("place", "group"))
    return _Level(kept["cell"], Sums(kept.height, dims, np.float32), place, group)


def _spots(texts: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(each distinct place, source and language, with the ``texts`` that count there; each text's ``spot``).

    A text then takes 21 bytes, and its cells are looked up once for all the texts of its spot.
    """
    keys = ["lat", "lon", "source", "language"]
    spots = texts.group_by(keys).agg(texts=pl.col("first").sum()).with_row_index("spot")
    placed = texts.join(spots, on=keys).select("key", "first", "spot")
    return spots.with_columns(pl.col("source", "language").cast(pl.String)), placed


def place_means(
    texts: pl.DataFrame, embeddings: Path, projection: tuple[np.ndarray, np.ndarray], groups: pl.DataFrame
) -> PlaceMeans:
    """The mean embedding of the relevant texts in each cell, at each resolution, from every embedded text.

    ``texts`` is ``texts_of`` the relevant rows, and ``groups`` their ``breakdown``. ``embeddings`` holds the
    vectors, keyed by ``text_sha256``. The places' means are full vectors, each text counted once. The groups'
    (cell, source, language) means are on the main axes, ``(v - centre) @ axes`` for
    ``projection = (centre, axes)``: a filter's places pool them, weighted by ``embedded``.
    """
    shards = sorted(embeddings.glob("*.parquet"))
    dims = pq.read_schema(shards[0]).field("vector").type.list_size
    spots, placed = _spots(texts)
    numbered = groups.select("resolution", "cell", "source", "language").with_row_index("group")
    resolutions = groups["resolution"].unique(maintain_order=True)
    levels = {r: _level(spots, numbered, r, dims) for r in resolutions}
    reduced = Sums(groups.height, REDUCED_DIMS, np.float32)
    read = prefetched(themes.read_vectors, shards)
    for keys, held in counted(read, "vector files averaged per place", total=len(shards)):
        rows = keys.to_frame().select(short_key(keys.name).alias("key")).with_row_index("at")
        _add_shard(rows.join(placed, on="key"), held, projection, levels.values(), reduced)
    means = {}
    for resolution in resolutions:
        level = levels.pop(resolution)
        enough = level.places.counts >= PLACE_MIN
        means[resolution] = (level.cells.filter(enough).to_list(), level.places.means()[enough])
    embedded = groups.with_columns(embedded=pl.Series(reduced.counts))
    return PlaceMeans(means, embedded, reduced.means().astype(np.float16))


def _add_shard(
    found: pl.DataFrame,
    held: np.ndarray,
    projection: tuple[np.ndarray, np.ndarray],
    levels: Collection[_Level],
    reduced: Sums,
) -> None:
    """Add one embedding shard's texts to every resolution's places, and to the groups (``reduced``).

    ``held`` is the shard's vectors. In ``found``, ``at`` is the row of each text's, ``spot`` where it is
    written, and ``first`` whether it counts in the places.
    """
    centre, axes = projection

    def read(part: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
        vectors = held[part["at"].to_numpy()].astype(np.float32)
        return part, vectors, (vectors - centre) @ axes

    for part, vectors, projected in prefetched(read, found.iter_slices(TEXTS_AT_A_TIME)):
        spot, first = part["spot"].to_numpy(), part["first"].to_numpy()
        for level in levels:
            level.places.add(np.where(first, level.place_of[spot], -1), vectors)
            reduced.add(level.group_of[spot], projected)


@stage("colours of the places")
def full_places(
    places: dict[int, tuple[list[str], np.ndarray]],
) -> dict[int, tuple[pl.DataFrame, np.ndarray]]:
    """The PCA colours and vectors of every resolution's places, from their means (``PlaceMeans.places``).

    The means are taken out of ``places`` as they are used, to free their memory.
    """
    return {r: _pca_places(*places.pop(r)) for r in list(places)}


@stage("sentences per source and language")
def breakdown(rows: pl.LazyFrame) -> pl.DataFrame:
    """The relevant sentences per resolution, cell, source and language.

    The layers follow the filters with them, and the map can show any of ``RESOLUTIONS``.
    """
    spots = (
        rows.group_by("lat", "lon", "source", "language").agg(relevant=pl.len()).collect(engine="streaming")
    )
    return pl.concat(
        with_cells(spots, resolution)
        .group_by("cell", "source", "language")
        .agg(pl.col("relevant").sum())
        .with_columns(resolution=pl.lit(resolution, pl.Int64))
        for resolution in RESOLUTIONS
    )


def _save_array(path: Path, array: np.ndarray) -> None:
    with replacing(path) as part, part.open("wb") as file:
        np.save(file, array)


class Manifest(TypedDict):
    """``manifest.json``: what the explorer's data was built from, and the model its queries need."""

    revision: str
    resolution: int
    sentences: int
    vectors: int
    places: int
    resolutions: list[int]
    areas: dict[str, str]
    factory: str
    model: str
    prompt: str
    max_tokens: int


def build(
    release: Path, out: Path, revision: Revision, target: int = EXPLORER_SAMPLE, factory: str = FACTORY
) -> Manifest:
    """Every file of the explorer's data into ``out``, from the release downloaded in ``release``.

    What does not fit in memory is in a folder of ``release``, deleted at the end.
    """
    with tempfile.TemporaryDirectory(dir=release, prefix="explorer-") as scratch:
        return _build(release, Path(scratch), out, revision, target=target, factory=factory)


def _build(
    release: Path, scratch: Path, out: Path, revision: Revision, *, target: int, factory: str
) -> Manifest:
    """``build``, with its folder of temporary files."""
    import faiss

    out.mkdir(parents=True, exist_ok=True)
    rows = relevant(release, scratch)
    sentences = sample(rows, release / "embeddings", scratch, target)
    sentences = with_resolutions(sentences)
    parquet.save(out / "sentences.parquet", sentences)
    sampled = sentences.group_by("cell").agg(sampled=pl.len().cast(pl.Int64))
    cells = cell_counts(rows).join(sampled, on="cell", how="left").fill_null(0)
    parquet.save(out / "cells.parquet", cells)
    ids, matrix = vectors(sentences, release, scratch / "vectors.npy")
    faiss.write_index(index(matrix, ids, factory), str(out / "index.faiss"))
    texts = matrix[: np.count_nonzero(ids % 2 == TEXT)]  # they come first
    projection = principal_axes(texts, scratch / "centred.npy")
    means = place_means(texts_of(rows), release / "embeddings", projection, breakdown(rows))
    full = full_places(means.places)
    parts, alikes = [], []
    for resolution in RESOLUTIONS:
        colours, alike = full[resolution]  # every relevant text, not only the sample
        first = sum(part.height for part in parts)
        parts.append(
            colours.with_columns(
                resolution=pl.lit(resolution, pl.Int64),
                at=pl.Series(range(first, first + colours.height), dtype=pl.UInt32),
            )
        )
        alikes.append(alike)
    colours = pl.concat(parts)
    parquet.save(out / "breakdown.parquet", means.groups)
    _save_array(out / "breakdown.npy", means.reduced)
    parquet.save(out / "places.parquet", colours.select("resolution", "cell", "r", "g", "b", "at"))
    _save_array(out / "places.npy", np.concatenate(alikes))
    manifest: Manifest = {
        "revision": revision,
        "resolution": RESOLUTION,
        "sentences": sentences.height,
        "vectors": len(ids),
        "places": colours.height,
        "resolutions": list(RESOLUTIONS),
        "areas": {str(r): geo.cell_area_km2(r) for r in RESOLUTIONS},
        "factory": factory,
        "model": harrier.MODEL,
        "prompt": harrier.PROMPT,
        "max_tokens": harrier.MAX_TOKENS,
    }
    save_text(out / "manifest.json", json.dumps(manifest, indent=1))
    return manifest


SPACE = EXPLORER_SPACE
DATA_REPO = REPO
DATA_FOLDER = "explorer"  # the explorer's data is this folder of the corpus dataset
# What the Space runs, from ``space/``.
APP = ("README.md", "app.py", "requirements.txt", "corpus_explorer/**", "explorer_base/**")
DATA_CARD = """# Corpus Explorer data

What the [PAMPA Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/PAMPA-Corpus-Explorer) Space
reads, built from this dataset at revision `{revision}`:

* `cells.parquet`: each H3 cell of resolution {resolution} with relevant sentences, counted in total and per
  source.
* `sentences.parquet`: a sample of {sentences:,} relevant sentences, with their text and English translation.
* `index.faiss`: vectors of those sentences, for search.
* `breakdown.parquet` and `breakdown.npy`: relevant sentences per resolution, cell, source and language, and
  the mean of their vectors on the sample's first principal axes, for the map's filters and their PCA.
* `places.parquet` and `places.npy`: colours and vectors that show which places read alike.
* `manifest.json`: the corpus revision, and the model and instruction used for queries.

Licenses are those of the sentences' sources; see the corpus card.
"""


def publish_app(app: Path) -> str:
    """Upload the Space's code (``APP`` of ``app``) to ``SPACE`` as a pull request; returns its URL."""
    return hub.publish_space(app, SPACE, APP)


def publish_data(data: Path) -> str:
    """Upload the explorer's ``data`` (``explorer-build``) to ``DATA_FOLDER`` of ``DATA_REPO``, with a README.

    Data that breaks its contracts (``contracts.enforce``) raises before anything is sent. It goes as a
    pull request for the dataset's owner to merge, whose URL is returned.
    """
    manifest = cast("Manifest", json.loads((data / "manifest.json").read_text(encoding="utf-8")))
    card = DATA_CARD.format(
        revision=manifest["revision"][:7],
        resolution=manifest["resolution"],
        sentences=manifest["sentences"],
    )
    save_text(data / "README.md", card)
    message = f"{DATA_FOLDER}/: Space data from the corpus at {manifest['revision'][:7]}"
    # An older build's files that this one does not have go.
    return hub.publish_snapshot(
        data,
        DATA_REPO,
        message,
        replaces=["*.parquet", "*.npy", "*.faiss"],
        path_in_repo=DATA_FOLDER,
        per_file=True,
    )
