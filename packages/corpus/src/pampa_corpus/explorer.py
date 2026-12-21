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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h3
import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pampa_common.world import EXPLORER_RESOLUTION, EXPLORER_RESOLUTIONS

if TYPE_CHECKING:
    import faiss

from pampa_common.digest import sha256_text

from pampa_corpus import hub
from pampa_corpus.build.release import EXPLORER_SPACE, REPO
from pampa_corpus.hub import Revision
from pampa_corpus.label import attach
from pampa_corpus.label.text import KEY_COLUMN
from pampa_corpus.publish import geo, stats, themes

RESOLUTION = EXPLORER_RESOLUTION  # the map opens at cells of about 1,770 km²: coarser than the card maps
RESOLUTIONS = EXPLORER_RESOLUTIONS  # the cells the map can show: its own, and coarser and finer ones
MIN_PLACES = 2  # a PCA of the places needs at least two
SAMPLE = 1_500_000  # sentences in the sample
FACTORY = "OPQ128,IVF4096,PQ128"  # 128 bytes per vector, rotated for PQ; about 3M vectors in 4096 lists
TRAIN = 262_144  # vectors the index is trained on
MIN_CHARS = 40  # shorter texts are mostly names and fragments ("Rice paddies."): counted, not sampled
SOURCES = ("website", "osm_description", "wikipedia", "wikivoyage")
SENTENCE_COLUMNS = (
    "id", "text", "text_en", "translation", "language", "source", "url", "name", "osm_tag",
    "lat", "lon", "cell",
)  # fmt: skip
TEXT, ENGLISH = 0, 1  # the kinds of vector of a sentence
PLACE_MIN = 5  # sampled sentences a cell needs for a mean vector
PLACE_DIMS = 128  # principal components kept to compare places
REDUCED_DIMS = 64  # principal axes kept per place, source and language, for the PCA of any filter's places
SEP = "|"  # between a group's cell, source and language


def vector_id[T: (int, pl.Expr)](row: T, kind: int) -> T:
    """The index id of a sampled sentence's vector: its row in the sample and the vector's kind."""
    return 2 * row + kind


def relevant(release: Path) -> pl.LazyFrame:
    """The release's rows labelled relevant by the current round, with their ``text_sha256``."""
    labels = pl.scan_parquet(release / attach.folder(attach.CURRENT) / "decisions.parquet")
    yes = labels.filter(pl.col("decision") == "yes").select("id", "text_sha256")
    return pl.scan_parquet(release / "data" / "*" / "*" / "*.parquet").join(yes, on="id")


def _with_cells(rows: pl.DataFrame, resolution: int = RESOLUTION, column: str = "cell") -> pl.DataFrame:
    """``rows``, in order, with the H3 cell of their location at ``resolution`` in ``column``.

    The cell is a hex string; each distinct place is looked up once.
    """
    places = rows.select("lat", "lon").unique()
    cells = [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in places.iter_rows()]
    lookup = places.with_columns(pl.Series(column, cells, dtype=pl.String))
    return rows.join(lookup, on=["lat", "lon"], how="left", maintain_order="left")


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
            sentences = _with_cells(sentences, resolution, cell_column(resolution))
    return sentences


def cell_counts(rows: pl.LazyFrame) -> pl.DataFrame:
    """Per cell: the relevant sentences, in total (``relevant``) and per source; its top ``language``."""
    per_source = [(pl.col("source") == s).sum().cast(pl.Int64).alias(s) for s in SOURCES]
    spots = rows.group_by("lat", "lon", "language").agg(pl.len().alias("relevant"), *per_source)
    placed = _with_cells(spots.collect(engine="streaming")).drop("lat", "lon")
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


def sample(rows: pl.LazyFrame, embeddings: Path, target: int = SAMPLE) -> pl.DataFrame:
    """At most ``cap`` texts with a vector per (cell, source), the smallest ``id``s; sorted by ``id``.

    A text written more than once counts once, at the row with its smallest ``id``; texts shorter than
    ``MIN_CHARS`` are left out.
    """
    embedded = pl.scan_parquet(embeddings / "*.parquet").select(text_sha256=KEY_COLUMN["embeddings"])
    pool = (
        rows.filter(pl.col("text").str.len_chars() >= MIN_CHARS)
        .join(embedded, on="text_sha256", how="semi")
        .select("id", "text_sha256", "source", "lat", "lon")
        .collect(engine="streaming")
    )
    pool = _with_cells(pool.sort("id").unique("text_sha256", keep="first"))
    keep = cap(pool.group_by("cell", "source").len()["len"].to_numpy(), target)
    chosen = pool.filter(pl.col("id").rank("ordinal").over("cell", "source") <= keep).select("id", "cell")
    picked = rows.join(chosen.lazy(), on="id").select(SENTENCE_COLUMNS)
    return picked.collect(engine="streaming").sort("id")


def _fetch(folder: Path, keys: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The vectors of ``folder`` for ``keys`` (``vector``: index id, ``key``: text hash), as float32."""
    column = KEY_COLUMN[folder.name]
    wanted = pc.field(column).isin(keys["key"].unique().to_arrow())
    table = ds.dataset(folder, format="parquet").to_table(columns=[column, "vector"], filter=wanted)
    found = pl.DataFrame({"key": table[column].to_numpy(zero_copy_only=False)}).with_row_index("at")
    order = keys.join(found, on="key").sort("vector")
    column = table["vector"].combine_chunks()
    flat = column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), column.type.list_size)
    return order["vector"].to_numpy(), flat[order["at"].to_numpy()].astype(np.float32)


def _keys(sentences: pl.DataFrame, column: str, kind: int) -> pl.DataFrame:
    """Each row's index id for ``kind`` and the SHA-256 of its ``column`` (English: translated rows only)."""
    numbered = sentences.with_row_index("row")
    if kind == ENGLISH:
        numbered = numbered.filter(pl.col("translation") == "nllb")
    key = pl.col(column).map_elements(sha256_text, return_dtype=pl.String)
    return numbered.select(vector=vector_id(pl.col("row"), kind).cast(pl.Int64), key=key)


def vectors(sentences: pl.DataFrame, release: Path) -> tuple[np.ndarray, np.ndarray]:
    """Index ids and vectors of the sample: each row's text vector, and its translation's when translated."""
    parts = [
        _fetch(release / "embeddings", _keys(sentences, "text", TEXT)),
        _fetch(release / "embeddings_en", _keys(sentences, "text_en", ENGLISH)),
    ]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def index(vectors: np.ndarray, ids: np.ndarray, factory: str = FACTORY) -> "faiss.Index":
    """A FAISS inner-product index of ``vectors`` under ``ids``, trained on up to ``TRAIN`` of them."""
    import faiss

    built = faiss.index_factory(vectors.shape[1], factory, faiss.METRIC_INNER_PRODUCT)
    picks = np.random.default_rng(0).permutation(len(vectors))[:TRAIN]
    built.train(vectors[np.sort(picks)])
    built.add_with_ids(vectors, ids.astype(np.int64))
    return built


def read_index(path: Path) -> "faiss.Index":
    """Load a FAISS index from ``path``."""
    import faiss

    return faiss.read_index(str(path))


def principal_axes(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean of ``vectors`` and their first ``REDUCED_DIMS`` principal axes, as columns.

    The axes past the vectors' own dimension are zero, so ``(v - mean) @ axes`` always has ``REDUCED_DIMS``
    values.
    """
    centre = vectors.mean(axis=0)
    centred = vectors - centre
    _, axes = np.linalg.eigh(centred.T @ centred)  # ascending: the main axes are the last ones
    kept = axes[:, ::-1][:, :REDUCED_DIMS]
    return centre, np.pad(kept, ((0, 0), (0, REDUCED_DIMS - kept.shape[1]))).astype(np.float32)


def _pca_places(cells: list[str], means: np.ndarray) -> tuple[pl.DataFrame, np.ndarray]:
    """The PCA of each place's mean vector.

    Gives its colour (``r``, ``g``, ``b``) and its ``PLACE_DIMS`` vector; none without two places.
    """
    if len(cells) < MIN_PLACES:
        empty = pl.DataFrame(schema={"cell": pl.String, **dict.fromkeys("rgb", pl.UInt8)})
        return empty, np.zeros((0, PLACE_DIMS), np.float16)
    means = means / np.linalg.norm(means, axis=1, keepdims=True)
    centred = means - means.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    kept = min(PLACE_DIMS, int((spread > 1e-6 * spread[0]).sum()))  # no axis along which places do not differ
    scores = centred @ axes[:kept].T
    first = np.pad(scores[:, :3], ((0, 0), (0, max(0, 3 - scores.shape[1]))))
    rgb = np.round(stats.unit_scale(first) * 255).astype(np.uint8)
    colours = pl.DataFrame({"cell": cells, "r": rgb[:, 0], "g": rgb[:, 1], "b": rgb[:, 2]})
    unit = scores / np.maximum(np.linalg.norm(scores, axis=1, keepdims=True), 1e-12)
    return colours, unit.astype(np.float16)


def texts_of(rows: pl.LazyFrame) -> pl.DataFrame:
    """Each relevant text once per place, source and language it is written in.

    Columns ``text_sha256``, ``lat``, ``lon``, ``source`` and ``language``. ``first`` marks where the text
    counts in the unfiltered means: the row of its smallest ``id``. So a text written at several places counts
    once there, and in every place, source and language for the filters.
    """
    keys = ["text_sha256", "lat", "lon", "source", "language"]
    texts = rows.group_by(keys).agg(pl.col("id").min())
    first = pl.col("id") == pl.col("id").min().over("text_sha256")
    return texts.with_columns(first=first).drop("id").collect(engine="streaming")


@dataclass(frozen=True)
class PlaceMeans:
    """The mean text vector of each place, unfiltered and per source and language."""

    places: dict[int, tuple[list[str], np.ndarray]]  # {resolution: (cells, means)}, with PLACE_MIN texts
    groups: pl.DataFrame  # resolution, cell, source, language and its texts with a vector (``embedded``)
    reduced: np.ndarray  # each group's mean vector on the main axes (float16, row for row with ``groups``)


class _Running:
    """Running sums and counts of vectors per key (a cell, or a cell, source and language) and resolution."""

    def __init__(self, resolutions: Sequence[int]) -> None:
        self.sums: dict[int, dict[str, np.ndarray]] = {r: {} for r in resolutions}
        self.counts: dict[int, dict[str, int]] = {r: {} for r in resolutions}

    def add(self, resolution: int, keys: np.ndarray, vectors: np.ndarray) -> None:
        """Add the vectors of each key, in one shard."""
        sums, counts = self.sums[resolution], self.counts[resolution]
        names, slots, sizes = np.unique(keys, return_inverse=True, return_counts=True)
        block = np.zeros((len(names), vectors.shape[1]), vectors.dtype)
        for slot, vector in zip(slots.tolist(), vectors, strict=True):  # several times faster than reduceat
            block[slot] += vector
        for name, total, size in zip(names, block, sizes, strict=True):
            sums[name] = sums.get(name, 0) + total
            counts[name] = counts.get(name, 0) + int(size)

    def means(self, resolution: int) -> tuple[list[str], np.ndarray]:
        """The mean of each key with at least ``PLACE_MIN`` vectors."""
        sums, counts = self.sums[resolution], self.counts[resolution]
        kept = [key for key, n in counts.items() if n >= PLACE_MIN]
        if not kept:
            return kept, np.zeros((0, 0), np.float32)
        return kept, np.stack([sums[key] / counts[key] for key in kept]).astype(np.float32)

    def groups(self) -> tuple[pl.DataFrame, np.ndarray]:
        """Every key at every resolution, split into cell, source and language, with its count and mean."""
        items = [(r, key, n) for r, counts in self.counts.items() for key, n in counts.items()]
        schema = {"resolution": pl.Int64, "cell": pl.String, "source": pl.String, "language": pl.String}
        rows = [(r, *key.split(SEP), n) for r, key, n in items]
        groups = pl.DataFrame(rows, schema={**schema, "embedded": pl.Int64}, orient="row")
        means = np.array([self.sums[r][key] / n for r, key, n in items], np.float32)
        return groups, means.reshape(len(items), REDUCED_DIMS).astype(np.float16)


def place_means(
    texts: pl.DataFrame,
    embeddings: Path,
    projection: tuple[np.ndarray, np.ndarray],
    resolutions: Sequence[int] = RESOLUTIONS,
) -> PlaceMeans:
    """The mean embedding of the relevant texts in each cell, at each resolution, from every embedded text.

    ``texts`` is ``texts_of`` the relevant rows; ``embeddings`` holds the vectors, keyed by ``text_sha256``.
    The places' means are full vectors, each text counted once. The groups' (cell, source, language) means
    are on the main axes, ``(v - centre) @ axes`` for ``projection = (centre, axes)``: a filter's places pool
    them, weighted by ``embedded``.
    """
    places, groups = _Running(resolutions), _Running(resolutions)
    for shard in sorted(embeddings.glob("*.parquet")):
        found = pl.read_parquet(shard).join(texts, on="text_sha256", how="inner")
        if found.height:
            _add_shard(found, projection, places, groups)
    return PlaceMeans({r: places.means(r) for r in resolutions}, *groups.groups())


def _add_shard(
    found: pl.DataFrame, projection: tuple[np.ndarray, np.ndarray], places: _Running, groups: _Running
) -> None:
    """Add one embedding shard's texts, located by ``texts_of``, to every resolution's places and groups."""
    vectors = found["vector"].to_numpy().astype(np.float32)
    centre, axes = projection
    reduced = (vectors - centre) @ axes
    first = found["first"].to_numpy()
    group = found.select(pl.concat_str(pl.lit(SEP), "source", pl.lit(SEP), "language")).to_series()
    group = group.to_numpy().astype(str)
    unique, where = np.unique(found.select("lat", "lon").to_numpy(), axis=0, return_inverse=True)
    for r in places.sums:
        cells = np.array([h3.latlng_to_cell(lat, lon, r) for lat, lon in unique])[where.ravel()]
        places.add(r, cells[first], vectors[first])
        groups.add(r, np.char.add(cells, group), reduced)


def full_places(
    places: dict[int, tuple[list[str], np.ndarray]],
) -> dict[int, tuple[pl.DataFrame, np.ndarray]]:
    """The PCA colours and vectors of every resolution's places, from their means (``PlaceMeans.places``)."""
    return {r: _pca_places(cells, means) for r, (cells, means) in places.items()}


def breakdown(rows: pl.LazyFrame) -> pl.DataFrame:
    """The relevant sentences per resolution, cell, source and language.

    The layers follow the filters with them, and the map can show any of ``RESOLUTIONS``.
    """
    spots = (
        rows.group_by("lat", "lon", "source", "language").agg(relevant=pl.len()).collect(engine="streaming")
    )
    return pl.concat(
        _with_cells(spots, resolution)
        .group_by("cell", "source", "language")
        .agg(pl.col("relevant").sum())
        .with_columns(resolution=pl.lit(resolution, pl.Int64))
        for resolution in RESOLUTIONS
    )


def with_means(counts: pl.DataFrame, means: PlaceMeans) -> tuple[pl.DataFrame, np.ndarray]:
    """``breakdown``'s rows with the means of their texts.

    Adds how many of their texts have a vector (``embedded``); the means are on the main axes, row for row
    (zero where none has a vector).
    """
    keys = ["resolution", "cell", "source", "language"]
    groups = means.groups.with_row_index("at")
    joined = counts.join(groups, on=keys, how="left", maintain_order="left")
    at = joined["at"]
    reduced = np.zeros((counts.height, REDUCED_DIMS), np.float16)
    reduced[at.is_not_null().to_numpy()] = means.reduced[at.drop_nulls().to_numpy()]
    return joined.drop("at").with_columns(pl.col("embedded").fill_null(0)), reduced


def build(
    release: Path, out: Path, revision: Revision, target: int = SAMPLE, factory: str = FACTORY
) -> dict[str, Any]:
    """Every file of the explorer's data into ``out``, from the release downloaded in ``release``."""
    import faiss

    out.mkdir(parents=True, exist_ok=True)
    rows = relevant(release)
    sentences = sample(rows, release / "embeddings", target)
    sentences = with_resolutions(sentences)
    sentences.write_parquet(out / "sentences.parquet")
    sampled = sentences.group_by("cell").agg(sampled=pl.len().cast(pl.Int64))
    cells = cell_counts(rows).join(sampled, on="cell", how="left").fill_null(0)
    cells.write_parquet(out / "cells.parquet")
    ids, matrix = vectors(sentences, release)
    faiss.write_index(index(matrix, ids, factory), str(out / "index.faiss"))
    means = place_means(texts_of(rows), release / "embeddings", principal_axes(matrix[ids % 2 == TEXT]))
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
    counts, reduced = with_means(breakdown(rows), means)
    counts.write_parquet(out / "breakdown.parquet")
    np.save(out / "breakdown.npy", reduced)
    colours.select("resolution", "cell", "r", "g", "b", "at").write_parquet(out / "places.parquet")
    np.save(out / "places.npy", np.concatenate(alikes))
    manifest = {
        "revision": revision,
        "resolution": RESOLUTION,
        "sentences": sentences.height,
        "vectors": len(ids),
        "places": colours.height,
        "resolutions": list(RESOLUTIONS),
        "areas": {str(r): geo.cell_area_km2(r) for r in RESOLUTIONS},
        "factory": factory,
        "model": themes.MODEL,
        "prompt": themes.PROMPT,
        "max_tokens": themes.MAX_TOKENS,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


SPACE = EXPLORER_SPACE
DATA_REPO = REPO
DATA_FOLDER = "explorer"  # the explorer's data is this folder of the corpus dataset
# What the Space runs, from ``space/``.
APP = ("README.md", "app.py", "requirements.txt", "corpus_explorer/**")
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
    """Upload the Space's code (``APP`` of ``app``) to ``SPACE``; returns the commit's URL."""
    return hub.publish_space(app, SPACE, APP)


def publish_data(data: Path, *, pr: bool = False) -> str:
    """Upload the explorer's ``data`` (``explorer-build``) to ``DATA_FOLDER`` of ``DATA_REPO``, with a README.

    Data that breaks its contracts (``contracts.enforce``) raises before anything is sent. With ``pr``, it
    goes as a pull request for the dataset's owner to merge; the URL returned is the pull request's.
    """
    manifest = json.loads((data / "manifest.json").read_text())
    card = DATA_CARD.format(
        revision=manifest["revision"][:7],
        resolution=manifest["resolution"],
        sentences=manifest["sentences"],
    )
    (data / "README.md").write_text(card)
    message = f"{DATA_FOLDER}/: Space data from the corpus at {manifest['revision'][:7]}"
    # An older build's files that this one does not have go.
    return hub.publish_snapshot(
        data,
        DATA_REPO,
        message,
        replaces=["*.parquet", "*.npy", "*.faiss"],
        path_in_repo=DATA_FOLDER,
        per_file=True,
        pr=pr,
    )
