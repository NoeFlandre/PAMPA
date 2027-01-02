"""Render the dataset card (README.md) from computed stats."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from string import Template
from typing import Any, NotRequired, TypedDict

import polars as pl
from pampa_common import card, front_matter
from pampa_common.layout import glossary
from pampa_common.rows import rows as typed_rows
from pampa_common.skeleton import missing_legends
from pampa_common.tables import WITH_TYPE, card_table

from pampa_corpus import tables
from pampa_corpus.build.release import EXPLORER_SPACE
from pampa_corpus.label import attach
from pampa_corpus.label.agreement import Agreement
from pampa_corpus.normalize.languages import UNDETERMINED
from pampa_corpus.publish import geo

TEMPLATE = files("pampa_corpus.publish").joinpath("templates/card.md")


def fmt(n: int) -> str:
    """An integer with thousands separators."""
    return f"{n:,}"


def pct(x: float) -> str:
    """A share as a percentage with one decimal."""
    return f"{x:.1%}"


HECTARE, KM2 = 10_000, 1_000_000  # in m²


def area(m2: float) -> str:
    """Readable area: m² below a hectare, hectares below a km², then km²."""
    if m2 < HECTARE:
        return f"{m2:,.0f} m²"
    if m2 < KM2:
        return f"{m2 / HECTARE:,.1f} ha"
    return f"{m2 / KM2:,.1f} km²"


def area_text(areas: pl.DataFrame) -> str:
    """The polygon area quantiles (``stats.polygon_areas``) in two short sentences."""
    q = areas.row(0, named=True)
    return (
        f"the median polygon covers {area(q['p50'])}. "
        f"Half of them cover between {area(q['p25'])} and {area(q['p75'])}."
    )


Column = tuple[str, Callable[[Any], str]]


def table(df: pl.DataFrame, columns: dict[str, Column]) -> str:
    """Markdown table of ``columns`` (heading, formatter). A first column printed as is aligns left."""
    headings, formatters = zip(*columns.values(), strict=True)
    rows = ([f(row[c]) for c, (_, f) in columns.items()] for row in df.iter_rows(named=True))
    return card.table(headings, rows, left=int(formatters[0] is str))


class Split(TypedDict):
    """The files of one split of a config."""

    split: str
    path: str | list[str]


class Config(TypedDict):
    """One config of the card's header: a table that the Hub shows and ``load_dataset`` reads by its name."""

    config_name: str
    data_files: list[Split]
    default: NotRequired[bool]


def _config(name: str, path: str | list[str]) -> Config:
    return {"config_name": name, "data_files": [{"split": "train", "path": path}]}


# The Hub preview and a stream of ``sentences`` read the sources in this order: articles open the preview.
SOURCES = ("wikipedia", "wikivoyage", "website", "osm_description")


ROUNDS = (attach.CURRENT, attach.GEMMA)
# One config per kind of table. Languages and sources are columns of ``sentences``, and folders of ``data/``.
CONFIGS: list[Config] = [
    {**_config("sentences", [f"data/{source}/*/*.parquet" for source in SOURCES]), "default": True},
    *(_config(f"labels_{attach.ALIASES[r]}", f"{attach.folder(r)}/decisions.parquet") for r in ROUNDS),
    _config("shapes", "polygons/shapes/*.parquet"),
    _config("embeddings", "embeddings/*.parquet"),
    _config("eunis", "polygons/eunis/*.parquet"),
    _config("worldcover", "polygons/worldcover/*.parquet"),
    _config("embeddings_en", "embeddings_en/*.parquet"),
]


_SIZES = [
    (10**3, "n<1K"),
    (10**4, "1K<n<10K"),
    (10**5, "10K<n<100K"),
    (10**6, "100K<n<1M"),
    (10**7, "1M<n<10M"),
    (10**8, "10M<n<100M"),
    (10**9, "100M<n<1B"),
]


def size_category(n: int) -> str:
    """Hugging Face ``size_categories`` bucket of ``n`` rows."""
    return next((label for bound, label in _SIZES if n < bound), "1B<n<10B")


def hero_alt(languages: int) -> str:
    """The alt text of the hero image (drawn by common/tools/hero), with the corpus' ``languages`` count."""
    return (
        "How the corpus is made. OpenStreetMap polygons link to websites, description tags and Wikipedia or "
        f"Wikivoyage articles. Their text is split into sentences in {fmt(languages)} languages. LFM2.5 and "
        "Gemma label each sentence for land use. NLLB translates it to English. Harrier embeds the relevant "
        "sentences. The corpus is on the Hub, each sentence with its polygon."
    )


def _language_counts(languages: list[str]) -> dict[str, str]:
    """The card's ``languages`` (ISO codes, scripts ignored) and ``labels`` (language-script codes)."""
    labels = [lang for lang in languages if lang != UNDETERMINED]
    return {"languages": f"{fmt(len(iso_codes(labels)))} languages", "labels": fmt(len(labels))}


def iso_codes(languages: list[str]) -> list[str]:
    """The distinct ISO codes of ``languages``, without the undetermined one, sorted."""
    return sorted({lang.split("_")[0] for lang in languages if lang != UNDETERMINED})


@dataclass(frozen=True)
class Corpus:
    """The texts of one embeddings PCA, and what its outputs are called."""

    name: str
    what: str  # the texts, plural
    unit: str  # what a hexagon's texts are counted in
    min_texts: int  # per hexagon
    suffix: str = ""  # of its maps


@dataclass(frozen=True)
class Themes:
    """The PCA of one corpus' embeddings per display cell (``themes``)."""

    corpus: Corpus
    model: str
    prompt: str
    texts: int
    hexagons: int
    explained: list[float]


@dataclass(frozen=True)
class Translation:
    """The English translations: rows per ``translation`` kind and per failed check, and the model."""

    kinds: pl.DataFrame  # translation, sentences
    flags: pl.DataFrame  # flag, sentences, share (of the translated sentences)
    distinct: int  # texts sent to the model
    languages: int  # NLLB source languages
    redetected: (
        int  # of those, only in website sentences GlotLID v3 read as another language than their page's
    )
    redetected_sentences: int  # the sentences translated from those
    model: str
    revision: str
    threshold: float


@dataclass(frozen=True)
class Context:
    """Everything the dataset card template needs, computed from the release."""

    repo_id: str
    by_source: pl.DataFrame
    continents: pl.DataFrame
    partitions: list[tuple[str, str]]
    polygons: int
    areas: pl.DataFrame
    code_url: str
    labels: Agreement  # both labelling rounds' decisions compared
    landuse: Themes  # the map of the relevant sentences
    pool: Themes  # the map of those in English, original and translated
    translation: Translation
    eunis_labelled: int  # polygons with a EUNIS label
    worldcover_labelled: int  # polygons with a WorldCover label
    vectors: int  # of ``embeddings``
    english_vectors: int  # of ``embeddings_en``


def _bold_total(df: pl.DataFrame, column: str) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col(column) == "total").then(pl.lit("**total**")).otherwise(pl.col(column)).alias(column)
    )


class Total(TypedDict):
    """The counts of the whole release: the last row of ``stats.by_source``."""

    sentences: int
    polygons: int


def _total(ctx: Context) -> Total:
    (total,) = typed_rows(ctx.by_source.filter(pl.col("source") == "total"), Total)
    return total


TITLE = "PAMPA Corpus"
TOP_LANGUAGES = 20  # bars of the language chart
LICENSES = (  # of the Hub
    "odbl",
    "cc-by-sa-4.0",
    "other",
    "cc0-1.0",  # Wikidata
    "cc-by-2.0",  # Tatoeba
    "cc-by-4.0",  # the EUNIS habitat maps and ESA WorldCover
)
TAGS = ("openstreetmap", "land-use", "land-cover", "geospatial", "multilingual")


def source_table(by_source: pl.DataFrame) -> str:
    """The card's table of ``stats.by_source``."""
    columns: dict[str, Column] = {
        "source": ("Source", str),
        "sentences": ("Sentences", fmt),
        "words": ("Words", fmt),
        "polygons": ("Polygons", fmt),
        "languages": ("Languages", fmt),
        "regions": ("Regions", fmt),
        "landuse": ("Relevant (LFM2.5)", pct),
        "gemma": ("Relevant (Gemma)", pct),
        "lfm_failed": ("No answer (LFM2.5)", pct),
        "gemma_failed": ("No answer (Gemma)", pct),
    }
    return table(_bold_total(by_source, "source"), columns)


def continent_table(continents: pl.DataFrame) -> str:
    """The card's table of ``stats.by_continent``."""
    columns: dict[str, Column] = {
        "continent": ("Continent", lambda name: name or "empty (at sea)"),
        "sentences": ("Sentences", fmt),
        "polygons": ("Linked polygons", fmt),
    }
    return table(continents, columns)


def _config_names() -> str:
    """The configs as the Files section lists them, e.g. ```sentences` (default), `labels_lfm25```."""
    return ", ".join(f"`{c['config_name']}`" + (" (default)" if c.get("default") else "") for c in CONFIGS)


def version() -> str:
    """The release the card describes: its changelog's newest row, e.g. ``v4.0.2``."""
    return card.newest_version(TEMPLATE.read_text(encoding="utf-8"))


def _front_matter(ctx: Context) -> str:
    meta = {
        "license": list(LICENSES),
        "pretty_name": TITLE,
        "language": iso_codes([lang for _, lang in ctx.partitions]),
        "task_categories": ["text-classification"],
        "tags": list(TAGS),
        "size_categories": [size_category(_total(ctx)["sentences"])],
        "configs": CONFIGS,
    }
    return front_matter.dump(meta)


_COLOURS = ("red", "green", "blue")


def _code(text: str) -> str:
    return f"`{text}`"


def _kind(translation: Translation, kind: str) -> int:
    return int(translation.kinds.filter(pl.col("translation") == kind)["sentences"].sum())


def kinds_table(kinds: pl.DataFrame) -> str:
    """The card's table of ``stats.translation_kinds``."""
    return table(kinds, {"translation": ("`translation`", _code), "sentences": ("Sentences", fmt)})


def flags_table(flags: pl.DataFrame) -> str:
    """The card's table of ``stats.translation_flags``."""
    columns: dict[str, Column] = {
        "flag": ("Check", str),
        "sentences": ("Sentences", fmt),
        "share": ("Share of translated", pct),
    }
    return table(flags, columns)


def _translation_values(translation: Translation) -> dict[str, str]:
    return {
        "translated": fmt(_kind(translation, "nllb")),
        "originals": fmt(_kind(translation, "original")),
        "distinct_texts": fmt(translation.distinct),
        "source_languages": fmt(translation.languages),
        "redetected": fmt(translation.redetected),
        "redetected_sentences": fmt(translation.redetected_sentences),
        "threshold": f"{translation.threshold:g}",
        "nllb": translation.model,
        "nllb_revision": translation.revision,
        "nllb_short": translation.revision[:7],
        "translation_kinds": kinds_table(translation.kinds),
        "translation_flags": flags_table(translation.flags),
    }


def _variance(theme: Themes) -> str:
    """Each axis' share of variance, in one phrase."""
    shares = [pct(share) for share in theme.explained]
    return f"{', '.join(shares[:-1])} and {shares[-1]}"


def _pca_block(theme: Themes) -> str:
    """One corpus' colour map and each axis' own map, each with its legend."""
    suffix, what = theme.corpus.suffix, theme.corpus.what
    axes = [
        f"![Axis {i} ({_COLOURS[i - 1]})](assets/map_pc{i}{suffix}.png)"
        for i in range(1, len(theme.explained) + 1)
    ]
    return "\n".join(
        [
            f"![Colour map of the {what}: red, green, blue = axes 1, 2, 3](assets/map_pca{suffix}.png)",
            "",
            (
                "*Figure: red, green and blue are axes 1, 2 and 3. "
                f"They explain {_variance(theme)} of the variance.*"
            ),
            "",
            "<details>",
            "<summary>Each axis on its own</summary>",
            "",
            "The score of each cell on one axis:",
            "",
            *axes,
            "",
            f"*Figure: axes 1 to {len(axes)}, from top to bottom. Green is negative and purple is positive.*",
            "",
            "</details>",
        ]
    )


def _map_values(landuse: Themes, pool: Themes) -> dict[str, str]:
    """The numbers and figures of both PCA maps, and the model of their vectors."""
    return {
        "embedding_model": landuse.model,
        "embedding_prompt": landuse.prompt.replace("\n", "\\n"),
        "landuse_texts": fmt(landuse.texts),
        "pool_texts": fmt(pool.texts),
        "landuse_cells": fmt(landuse.hexagons),
        "pool_cells": fmt(pool.hexagons),
        "min_texts": fmt(landuse.corpus.min_texts),
        "landuse_block": _pca_block(landuse),
        "pool_block": _pca_block(pool),
    }


def render(ctx: Context) -> str:
    """The dataset card, rendered from its template; every table and figure must carry a legend."""
    text = _render(ctx)
    if missing := missing_legends(text):
        raise ValueError(f"tables or figures without an intro sentence and a caption: {missing}")
    return text


def label_counts(labels: Agreement) -> dict[str, str]:
    """The Labels step's numbers: each round's relevant and failed sentences, and how often they agree."""

    def counted(n: int) -> str:
        return f"{fmt(n)} ({pct(n / labels.rows)})"

    return {
        "labelled": fmt(labels.rows),
        "lfm_relevant": counted(labels.lfm_yes),
        "gemma_relevant": counted(labels.gemma_yes),
        "lfm_failed": counted(labels.lfm_failed),
        "gemma_failed": fmt(labels.gemma_failed),
        "both_decided": fmt(labels.both_decided),
        "agree_share": pct(labels.agree / labels.both_decided),
    }


SENTENCE_FIELDS = (
    *tables.SENTENCE_FIELDS,
    *tables.TRANSLATION_FIELDS,
    *tables.LABEL_FIELDS,
    *tables.ISSUE_FIELDS,
)


def _render(ctx: Context) -> str:
    """The dataset card, rendered from its template."""
    total = _total(ctx)
    template = Template(TEMPLATE.read_text(encoding="utf-8"))
    languages = sorted({lang for _, lang in ctx.partitions})
    return template.substitute(
        _translation_values(ctx.translation) | _map_values(ctx.landuse, ctx.pool) | label_counts(ctx.labels),
        front_matter=_front_matter(ctx),
        title=TITLE,
        hero_alt=hero_alt(len(iso_codes(languages))),
        repo_id=ctx.repo_id,
        models=glossary([attach.ALIASES[r] for r in ROUNDS]),
        config_names=_config_names(),
        sentence_fields=card_table(SENTENCE_FIELDS, WITH_TYPE),
        decision_fields=card_table(tables.DECISION_FIELDS, WITH_TYPE),
        sentences=fmt(total["sentences"]),
        polygons=fmt(ctx.polygons),
        polygons_with_text=fmt(total["polygons"]),
        **_language_counts(languages),
        cell_area=geo.cell_area_km2(),
        top_languages=TOP_LANGUAGES,
        example_language="fra_Latn" if "fra_Latn" in languages else languages[0],
        by_source=source_table(ctx.by_source),
        continents=continent_table(ctx.continents),
        areas=area_text(ctx.areas),
        code_url=ctx.code_url,
        explorer_space=EXPLORER_SPACE,
        eunis_labelled=fmt(ctx.eunis_labelled),
        worldcover_labelled=fmt(ctx.worldcover_labelled),
        vectors=fmt(ctx.vectors),
        english_vectors=fmt(ctx.english_vectors),
    )
