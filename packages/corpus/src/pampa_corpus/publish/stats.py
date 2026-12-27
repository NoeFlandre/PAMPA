"""Aggregates shown in the dataset card, computed from the published shards.

Everything runs on polars' streaming engine: the corpus is far larger than memory.
Each query scans the data once; two branches over one scan would make polars cache it.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from pampa_corpus.normalize.languages import UNDETERMINED

WORD = r"\S+"  # a word: a run of non-space characters (Unicode spaces, as Python's str.split)
_WORDS = pl.col("text").str.count_matches(WORD).sum().cast(pl.Int64).alias("words")


def _collect(frame: pl.LazyFrame) -> pl.DataFrame:
    return frame.collect(engine="streaming")


def _distinct(pairs: pl.LazyFrame, by: str, name: str) -> pl.DataFrame:
    """Distinct values per group from (group, value) pairs; streams, unlike ``n_unique``."""
    return _collect(pairs.unique().group_by(by).agg(pl.len().cast(pl.Int64).alias(name)))


def iso_language(code: pl.Expr) -> pl.Expr:
    """The ISO 639-3 language of a language-script ``code`` (``srp_Latn`` → ``srp``), null if undetermined."""
    return pl.when(code != UNDETERMINED).then(code.str.split("_").list.first())


def _polygons(data: pl.LazyFrame, by: str) -> pl.DataFrame:
    return _distinct(data.select(by, "polygon_ids").explode("polygon_ids"), by, "polygons")


COLUMNS = ["source", "sentences", "words", "polygons", "languages", "regions", "landuse"]


def _distincts(data: pl.LazyFrame, by: str) -> pl.DataFrame:
    """Distinct polygons, languages and regions per group."""
    out = _polygons(data, by)
    languages = data.select(by, iso_language(pl.col("language"))).drop_nulls()
    out = out.join(_distinct(languages, by, "languages"), on=by, how="left").with_columns(
        pl.col("languages").fill_null(0)
    )
    return out.join(_distinct(data.select(by, "region"), by, "regions"), on=by)


def _shares(data: pl.LazyFrame) -> dict[str, pl.Expr]:
    """The per-sentence flags ``by_source`` averages: ``landuse``, then LFM2.5's and Gemma's when present."""
    names = data.collect_schema().names()
    shares = {"landuse": pl.col("landuse")}
    if "lfm_failed" in names:
        shares |= {"lfm_failed": pl.col("lfm_failed").fill_null(False)}
    if "gemma" in names:
        gemma = pl.col("gemma")
        shares |= {
            "gemma": (gemma == "yes").fill_null(False),
            "gemma_failed": ~gemma.is_in(["yes", "no"]).fill_null(False),
        }
    return shares


def by_source(data: pl.LazyFrame) -> pl.DataFrame:
    """Per-source totals, largest first, plus a ``total`` row.

    Shares of the sentences: ``landuse``, ``lfm_failed`` when the rows have it, and with a ``gemma`` decision
    column, ``gemma`` (``yes``) and ``gemma_failed`` (no usable answer). Additive totals come from the
    per-source rows; grouping by a literal does not stream.
    """
    shares = _shares(data)
    columns = [*COLUMNS, *list(shares)[1:]]
    counts = _collect(
        data.group_by("source").agg(
            sentences=pl.len().cast(pl.Int64),
            words=_WORDS,
            **{name: share.mean() for name, share in shares.items()},
        )
    )
    per_source = counts.join(_distincts(data, "source"), on="source").select(columns)
    total = counts.select(
        source=pl.lit("total"),
        sentences=pl.col("sentences").sum(),
        words=pl.col("words").sum(),
        **{name: (pl.col(name) * pl.col("sentences")).sum() / pl.col("sentences").sum() for name in shares},
    ).join(_distincts(data.with_columns(source=pl.lit("total")), "source"), on="source")
    return pl.concat(
        [per_source.sort("sentences", "source", descending=[True, False]), total.select(columns)]
    )


def _ranked(rows: pl.LazyFrame, key: str) -> pl.DataFrame:
    """Rows per ``key`` in column ``sentences``, largest first, ties by ``key``."""
    counts = _collect(rows.group_by(key).agg(sentences=pl.len().cast(pl.Int64)))
    return counts.sort("sentences", key, descending=[True, False])


def top_languages(data: pl.LazyFrame, n: int) -> pl.DataFrame:
    """The ``n`` languages with the most sentences."""
    return _ranked(data, "language").head(n)


def by_continent(data: pl.LazyFrame) -> pl.DataFrame:
    """Sentences and polygons per continent, most sentences first, then those at sea (no continent)."""
    sentences = _collect(data.group_by("continent").agg(sentences=pl.len().cast(pl.Int64)))
    joined = sentences.join(_polygons(data, "continent"), on="continent", nulls_equal=True)
    at_sea = pl.col("continent").is_null()
    return joined.sort(at_sea, "sentences", "continent", descending=[False, True, False])


def points(data: pl.LazyFrame) -> pl.DataFrame:
    """Sentence count per primary-polygon location, the input of the map."""
    return _collect(data.group_by("lat", "lon").agg(n=pl.len().cast(pl.Int64)))


AREA_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def polygon_areas(polygons: pl.LazyFrame) -> pl.DataFrame:
    """Area quantiles of ``polygons``, in m² (no total: polygons overlap, e.g. a park in a city)."""
    area = pl.col("area_m2")
    quantiles = [area.quantile(q, "lower").alias(f"p{round(q * 100)}") for q in AREA_QUANTILES]
    return _collect(polygons.select(quantiles))


AREA_BINS_PER_DECADE = 4


def with_text(data: pl.LazyFrame, polygons: pl.LazyFrame) -> pl.LazyFrame:
    """The ``polygons`` some sentence links to: those with text (``shapes`` also keeps the others)."""
    linked = data.select(polygon_id=pl.col("polygon_ids")).explode("polygon_id").unique()
    return polygons.join(linked, on="polygon_id", how="semi")


def area_histogram(polygons: pl.LazyFrame, per_decade: int = AREA_BINS_PER_DECADE) -> pl.DataFrame:
    """Polygons per bin of area, ``per_decade`` bins per power of ten from 1 m² to the largest polygon.

    A bin holds ``lower_m2 <= area < upper_m2``; an area under 1 m² (a degenerate ring) counts in the first.
    """
    areas = _collect(polygons.select(pl.col("area_m2").clip(lower_bound=1.0)))["area_m2"].to_numpy()
    decades = len(str(int(areas.max()))) if areas.size else 1  # digits of the largest: 1000 m² needs 4
    edges = 10.0 ** (np.arange(decades * per_decade + 1) / per_decade)
    edges[::per_decade] = 10.0 ** np.arange(decades + 1)  # whole powers of ten exactly: 1000 opens a bin
    counts = np.bincount(np.searchsorted(edges, areas, side="right") - 1, minlength=decades * per_decade)
    return pl.DataFrame({"lower_m2": edges[:-1], "upper_m2": edges[1:], "polygons": counts.astype(np.int64)})


PARTS = 16  # distinct texts are found in this many parts: all of them at once do not fit in 16 GB


def in_parts(rows: pl.LazyFrame, key: str, query: Callable[[pl.LazyFrame], pl.LazyFrame]) -> pl.DataFrame:
    """``query`` of ``rows``, one part of the values of ``key`` at a time: right when it groups by ``key``."""
    part = pl.col(key).hash(seed=0) % PARTS
    return pl.concat(_collect(query(rows.filter(part == i))) for i in range(PARTS))


def smallest_ids(rows: pl.LazyFrame, key: str) -> pl.DataFrame:
    """One row per distinct ``key``, the one of its smallest ``id``, sorted by ``id``."""
    first = in_parts(rows, key, lambda part: part.sort("id").unique(key, keep="first"))
    return first.sort("id")


def group_sums(groups: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct ``groups`` (negative ones dropped), each one's sum of ``values`` rows, and its size."""
    keep = groups >= 0
    present, slots, sizes = np.unique(groups[keep], return_inverse=True, return_counts=True)
    sums = np.zeros((len(present), values.shape[1]))
    for slot, row in zip(slots.tolist(), values[keep], strict=True):  # several times faster than reduceat
        sums[slot] += row
    return present, sums, sizes


@dataclass(frozen=True)
class Pca:
    """A fitted principal component analysis."""

    mean: np.ndarray  # (dims,)
    components: np.ndarray  # (k, dims), unit rows
    explained: np.ndarray  # (k,) share of the total variance

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Project the rows of ``x`` on the components."""
        return (x - self.mean) @ self.components.T


def pca(x: np.ndarray, k: int) -> Pca:
    """Principal components of the rows of ``x``; each component's largest loading is positive."""
    mean = x.mean(axis=0)
    _, singular, vt = np.linalg.svd(x - mean, full_matrices=False)
    signs = np.sign(vt[np.arange(vt.shape[0]), np.abs(vt).argmax(axis=1)])
    variance = singular**2
    total = variance.sum()
    explained = np.divide(variance, total, out=np.zeros_like(variance), where=total > 0)
    return Pca(mean, (vt * signs[:, None])[:k], explained[:k])


CLIP = (2, 98)


def unit_scale(scores: np.ndarray, limits: np.ndarray | None = None) -> np.ndarray:
    """Each column scaled to [0, 1] between ``limits`` (default: its own), clipped outside."""
    lo, hi = np.percentile(scores, CLIP, axis=0) if limits is None else limits
    return np.clip((scores - lo) / np.where(hi > lo, hi - lo, 1), 0, 1)


def dominant_language(counts: pl.DataFrame) -> pl.DataFrame:
    """Most frequent ``language`` per ``hexagon`` from (hexagon, language, n) counts; ties by name."""
    ranked = counts.sort(["hexagon", "n", "language"], descending=[False, True, False])
    return ranked.group_by("hexagon", maintain_order=True).first().select("hexagon", "language")


def translation_kinds(rows: pl.LazyFrame) -> pl.DataFrame:
    """Rows per ``translation`` kind, largest first."""
    return _ranked(rows, "translation")


def translation_flags(rows: pl.LazyFrame) -> pl.DataFrame:
    """Translated rows per failed check, and their share of all translated rows."""
    translated = rows.filter(pl.col("translation") == "nllb")
    total = _collect(translated.select(pl.len().cast(pl.Int64))).item()
    flags = translated.select(flag=pl.col("translation_flags")).explode("flag").drop_nulls()
    counts = _collect(flags.group_by("flag").agg(sentences=pl.len().cast(pl.Int64)))
    shares = counts.with_columns(share=pl.col("sentences") / max(total, 1))
    return shares.sort("sentences", "flag", descending=[True, False])


def redetected_languages(rows: pl.LazyFrame) -> tuple[int, int]:
    """Source languages only in ``website`` rows translated from a language not their own, and those rows.

    GlotLID v3 reads each website sentence again (see the card's Source language); these languages come
    from that alone, never from a row's own ``language``.
    """
    translated = rows.filter(pl.col("translation_language").is_not_null()).select(
        source=iso_language(pl.col("translation_language")),
        own=(pl.col("source") != "website")
        | (iso_language(pl.col("translation_language")) == iso_language(pl.col("language"))),
    )
    by_language = translated.group_by("source").agg(pl.col("own").any(), rows=pl.len())
    found = _collect(by_language.filter(~pl.col("own")).select(pl.len(), pl.col("rows").sum()))
    languages, sentences = found.row(0)
    return int(languages), int(sentences or 0)


def translation_languages(rows: pl.LazyFrame) -> int:
    """How many distinct languages (not language-script codes) were translated to English."""
    languages = iso_language(pl.col("translation_language")).drop_nulls().n_unique()
    return int(_collect(rows.select(languages)).item())


def symmetric_limit(scores: np.ndarray) -> float:
    """Half-width of a two-sided scale centred on 0, covering ``CLIP`` percentiles."""
    return float(np.abs(np.percentile(scores, CLIP)).max())
