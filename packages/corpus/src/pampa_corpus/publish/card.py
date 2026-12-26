"""Render the dataset card (README.md) from computed stats."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import PurePosixPath
from string import Template
from typing import Any

import polars as pl
from pampa_common import card, front_matter
from pampa_common.layout import glossary
from pampa_common.skeleton import missing_legends
from pampa_common.tables import WITH_TYPE, card_table

from pampa_corpus import tables
from pampa_corpus.build.release import EXPLORER_SPACE
from pampa_corpus.label import attach
from pampa_corpus.label.agreement import Agreement
from pampa_corpus.normalize.languages import UNDETERMINED
from pampa_corpus.publish import geo

TEMPLATE = files("pampa_corpus.publish").joinpath("templates/card.md")
TRANSLATION_TEMPLATE = files("pampa_corpus.publish").joinpath("templates/translation.md")
TRANSLATION_PARTS = ("headline", "quickstart", "section", "method", "license")
PCA_TEMPLATE = files("pampa_corpus.publish").joinpath("templates/pca.md")
EXTRAS_TEMPLATE = files("pampa_corpus.publish").joinpath("templates/extras.md")
EXTRAS_PARTS = ("files", "section", "license")
WORLDCOVER_TEMPLATE = files("pampa_corpus.publish").joinpath("templates/worldcover.md")
WORLDCOVER_PARTS = ("files", "section", "license")
ENGLISH_TEMPLATE = files("pampa_corpus.publish").joinpath("templates/english.md")
ENGLISH_PARTS = ("files", "method")
THEMES_TEMPLATE = files("pampa_corpus.publish").joinpath("templates/themes.md")
THEME_PARTS = ("files", "method")
_PART = re.compile(r"^<!-- (\w+) -->\n", re.MULTILINE)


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


def _config(name: str, path: str | list[str]) -> dict[str, Any]:
    return {"config_name": name, "data_files": [{"split": "train", "path": path}]}


POLYGONS_DIR = "polygons/shapes"
# The Hub preview and a stream of ``sentences`` read the sources in this order: articles open the preview.
SOURCES = ("wikipedia", "wikivoyage", "website", "osm_description")


def configs(rounds: tuple[str, ...]) -> list[dict[str, Any]]:
    """One config per kind of table: ``sentences`` (default), one per round, ``shapes``.

    A round's config is ``labels_`` and its folder's alias (``lfm25-dspark-p2fb4856`` is ``labels_lfm25``).
    Languages and sources are columns of ``sentences``, and folders of ``data/``, not configs.
    """
    return [
        {**_config("sentences", [f"data/{source}/*/*.parquet" for source in SOURCES]), "default": True},
        *(_config(f"labels_{attach.ALIASES[r]}", f"{attach.folder(r)}/decisions.parquet") for r in rounds),
        _config("shapes", f"{POLYGONS_DIR}/*.parquet"),
    ]


def folder_configs(paths: tuple[str, ...]) -> list[dict[str, Any]]:
    """One config per folder, named by its last segment (``labels/<round>/embeddings`` is ``embeddings``)."""
    return [_config(PurePosixPath(path).name, f"{path}/*.parquet") for path in paths]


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
    """The texts of one embeddings PCA, where their vectors live, and what its outputs are called."""

    name: str
    source: str  # parquet glob of the texts in the dataset repo
    folder: str  # of the dataset repo holding the vectors
    what: str  # the texts, plural
    unit: str  # what a hexagon's texts are counted in
    selection: str  # which texts, for the methodology
    min_texts: int  # per hexagon
    placement: str  # where a text counts on the map, for the card
    only_language: str = ""  # keep only the texts in this language; empty: all
    # Column the vectors are keyed by: ``id``, or ``text_sha256`` (one vector per distinct text).
    key: str = "id"
    suffix: str = ""  # of its maps
    coverage: str = ""  # which texts the vectors folder holds, where it differs from the maps' selection


@dataclass(frozen=True)
class Themes:
    """The PCA of one corpus' embeddings per display cell (``themes``)."""

    corpus: Corpus
    model: str
    prompt: str
    texts: int
    hexagons: int
    explained: list[float]
    vectors: int = 0  # rows of its vectors folder in the release, which can hold more texts than the maps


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
class Extras:
    """The polygons' EUNIS labels (``polygons/eunis``) and the relevant sentences' vectors."""

    labelled: int  # polygons with a EUNIS label


@dataclass(frozen=True)
class WorldCover:
    """The polygons' ESA WorldCover labels (``polygons/worldcover``)."""

    labelled: int  # polygons with a WorldCover label


@dataclass(frozen=True)
class English:
    """The vectors of the English translations (``embeddings_en``)."""

    embedded: int  # distinct translations with a vector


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
    themes: tuple[Themes, ...] = ()
    translation: Translation | None = None
    extras: Extras | None = None
    english: English | None = None
    worldcover: WorldCover | None = None
    labels: Agreement | None = None  # both labelling rounds' decisions compared, when the release has them


def _bold_total(df: pl.DataFrame, column: str) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col(column) == "total").then(pl.lit("**total**")).otherwise(pl.col(column)).alias(column)
    )


def _total(ctx: Context) -> dict[str, Any]:
    return ctx.by_source.filter(pl.col("source") == "total").row(0, named=True)  # pragma: no mutate (one row)


TITLE = "PAMPA Corpus"
TOP_LANGUAGES = 20  # bars of the language chart
# The source table's label shares: relevant, then no answer; LFM2.5's, then Gemma's when the release has it.
LFM_SHARES: dict[str, Column] = {
    "landuse": ("Relevant (LFM2.5)", pct),
    "lfm_failed": ("No answer (LFM2.5)", pct),
}
GEMMA_SHARES: dict[str, Column] = {
    "gemma": ("Relevant (Gemma)", pct),
    "gemma_failed": ("No answer (Gemma)", pct),
}
_SHARE_ORDER = ("landuse", "gemma", "lfm_failed", "gemma_failed")
LICENSES = ("odbl", "cc-by-sa-4.0", "other", "cc0-1.0", "cc-by-2.0")  # cc0: Wikidata; cc-by-2.0: Tatoeba
TAGS = ("openstreetmap", "land-use", "land-cover", "geospatial", "multilingual")
EUNIS_DIR = "polygons/eunis"
WORLDCOVER_DIR = "polygons/worldcover"
CC_BY_4 = "cc-by-4.0"  # the EUNIS habitat maps and ESA WorldCover


def vectors_path(folder: str) -> str:
    """Where a folder of vectors sits in the repo: top-level, keyed by text."""
    return folder


def _folders(ctx: Context) -> tuple[str, ...]:
    """Folders beyond the corpus' own: PCA vectors, EUNIS labels and vectors, WorldCover labels, English."""
    pca = (vectors_path(themes.corpus.folder) for themes in ctx.themes)
    extras = (vectors_path("embeddings"), EUNIS_DIR) if ctx.extras else ()
    worldcover = (WORLDCOVER_DIR,) if ctx.worldcover else ()
    english = (vectors_path("embeddings_en"),) if ctx.english else ()
    return tuple(dict.fromkeys((*pca, *extras, *worldcover, *english)))


def _shares(by_source: pl.DataFrame) -> dict[str, Column]:
    """The share columns ``by_source`` has, in table order."""
    shares = LFM_SHARES | GEMMA_SHARES
    return {name: shares[name] for name in _SHARE_ORDER if name in by_source.columns}


def source_table(by_source: pl.DataFrame) -> str:
    """The card's table of ``stats.by_source``."""
    columns: dict[str, Column] = {
        "source": ("Source", str),
        "sentences": ("Sentences", fmt),
        "words": ("Words", fmt),
        "polygons": ("Polygons", fmt),
        "languages": ("Languages", fmt),
        "regions": ("Regions", fmt),
    }
    return table(_bold_total(by_source, "source"), columns | _shares(by_source))


def continent_table(continents: pl.DataFrame) -> str:
    """The card's table of ``stats.by_continent``."""
    columns: dict[str, Column] = {
        "continent": ("Continent", lambda name: name or "empty (at sea)"),
        "sentences": ("Sentences", fmt),
        "polygons": ("Linked polygons", fmt),
    }
    return table(continents, columns)


def _configs(ctx: Context) -> list[dict[str, Any]]:
    """The card's configs: the corpus' own tables, then the folders beyond them."""
    return configs(_rounds(ctx)) + folder_configs(_folders(ctx))


def _rounds(ctx: Context) -> tuple[str, ...]:
    """The labelling rounds the release holds, the current one first."""
    return (attach.CURRENT, attach.GEMMA) if "gemma" in ctx.by_source.columns else (attach.CURRENT,)


def _config_names(ctx: Context) -> str:
    """The configs as the Files section lists them, e.g. ```sentences` (default), `labels_lfm25```."""
    names = (f"`{c['config_name']}`" + (" (default)" if c.get("default") else "") for c in _configs(ctx))
    return ", ".join(names)


def licenses(ctx: Context) -> list[str]:
    """The Hub licence ids of the release: CC BY 4.0 too when it holds EUNIS or WorldCover labels."""
    return [*LICENSES, *((CC_BY_4,) if ctx.extras or ctx.worldcover else ())]


def version() -> str:
    """The release the card describes: its changelog's newest row, e.g. ``v4.0.2``."""
    return card.newest_version(TEMPLATE.read_text())


def _front_matter(ctx: Context) -> str:
    meta = {
        "license": licenses(ctx),
        "pretty_name": TITLE,
        "language": iso_codes([lang for _, lang in ctx.partitions]),
        "task_categories": ["text-classification"],
        "tags": list(TAGS),
        "size_categories": [size_category(_total(ctx)["sentences"])],
        "configs": _configs(ctx),
    }
    return front_matter.dump(meta)


def parts(text: str) -> dict[str, str]:
    """Named parts of a template split on ``<!-- name -->`` lines, without their final newline."""
    pieces = _PART.split(text)
    pairs = zip(pieces[1::2], pieces[2::2], strict=True)  # pragma: no mutate (split pairs are always even)
    return {name: body.removesuffix("\n") for name, body in pairs}


def _fill(template: Traversable, values: dict[str, str]) -> dict[str, str]:
    """Each named part of ``template``, its ``$name`` placeholders replaced by ``values``."""
    return {name: Template(body).substitute(values) for name, body in parts(template.read_text()).items()}


_COLOURS = ("red", "green", "blue")


# Method steps are list items, one per line; the other parts carry their own separators.
_THEME_JOINS = {"method": "\n"}
# Where descriptions start in the card's Files block.
_FILES_COLUMN = 43


def _files_cell(path: str) -> str:
    """A file line's path, padded to the column of its description (one space when the path is longer)."""
    return path.ljust(_FILES_COLUMN) if len(path) < _FILES_COLUMN else path + " "


def key_text(key: str) -> str:
    """How the card says a folder of vectors is keyed and joined."""
    if key == "text_sha256":
        return "one per distinct text. Join them on `text_sha256`, the SHA-256 of `text`"
    return f"one per sentence. Join them on `{key}`"


def _theme_values(themes: Themes, step: int) -> dict[str, str]:
    corpus = themes.corpus
    folder = vectors_path(corpus.folder)
    return {
        "themes_model": themes.model,
        "themes_prompt": themes.prompt.replace("\n", "\\n"),
        "themes_vectors": fmt(themes.vectors),
        "themes_min": fmt(corpus.min_texts),
        "themes_what": corpus.what,
        "themes_unit": corpus.unit,
        "themes_selection": corpus.selection,
        "themes_placement": corpus.placement,
        "themes_coverage": corpus.coverage,
        "themes_resolution": str(geo.CELL_RESOLUTION),
        "themes_folder": corpus.folder,
        "themes_key_text": key_text(corpus.key),
        "themes_files": _files_cell(f"{folder}/train-*.parquet"),
        "themes_step": str(step),
    }


def _rendered_themes(ctx: Context) -> list[tuple[Themes, dict[str, str], bool]]:
    """Each PCA, the themes template's parts filled in for it, and whether its vectors are new.

    A PCA on vectors an earlier one already uses (a subset of them) gets no file, config or method step.
    """
    first = _themes_first(ctx)
    folders: dict[str, int] = {}  # each vectors folder and its method step, in order
    rendered = []
    for themes in ctx.themes:
        new = themes.corpus.folder not in folders
        step = folders.setdefault(themes.corpus.folder, first + len(folders))
        values = _theme_values(themes, step)
        rendered.append((themes, _fill(THEMES_TEMPLATE, values), new))
    return rendered


def theme_parts(ctx: Context) -> dict[str, str]:
    """The PCAs' files and method steps (empty strings without any)."""
    return _shared_parts([filled for _, filled, new in _rendered_themes(ctx) if new])


def _shared_parts(rendered: list[dict[str, str]]) -> dict[str, str]:
    """Files and method steps of the PCAs with vectors of their own, joined."""
    return {
        name: _THEME_JOINS.get(name, "").join(filled[name] for filled in rendered) for name in THEME_PARTS
    }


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


def _translation_values(ctx: Context, translation: Translation) -> dict[str, str]:
    return {
        "repo_id": ctx.repo_id,
        "code_url": ctx.code_url,
        "translated": fmt(_kind(translation, "nllb")),
        "original": fmt(_kind(translation, "original")),
        "distinct": fmt(translation.distinct),
        "languages": fmt(translation.languages),
        "redetected": fmt(translation.redetected),
        "redetected_sentences": fmt(translation.redetected_sentences),
        "threshold": f"{translation.threshold:g}",
        "model_url": f"https://huggingface.co/{translation.model}",
        "model_tree": f"https://huggingface.co/{translation.model}/tree/{translation.revision}",
        "model_short": translation.revision[:7],
        "kinds": kinds_table(translation.kinds),
        "flags": flags_table(translation.flags),
    }


def translation_parts(ctx: Context) -> dict[str, str]:
    """The translation columns' text, or empty strings for a card without them."""
    if ctx.translation is None:
        return dict.fromkeys(TRANSLATION_PARTS, "")
    return _fill(TRANSLATION_TEMPLATE, _translation_values(ctx, ctx.translation))


def extras_parts(ctx: Context) -> dict[str, str]:
    """The EUNIS labels' text, or empty strings for a card without them."""
    if ctx.extras is None:
        return dict.fromkeys(EXTRAS_PARTS, "")
    values = {
        "labelled": fmt(ctx.extras.labelled),
        "polygons": fmt(ctx.polygons),
        "shares_path": EUNIS_DIR,
        "files_cell": _files_cell(f"{EUNIS_DIR}/train-*.parquet"),
    }
    return _fill(EXTRAS_TEMPLATE, values)


def worldcover_parts(ctx: Context) -> dict[str, str]:
    """The WorldCover labels' text, or empty strings for a card without them."""
    if ctx.worldcover is None:
        return dict.fromkeys(WORLDCOVER_PARTS, "")
    values = {
        "labelled": fmt(ctx.worldcover.labelled),
        "polygons": fmt(ctx.polygons),
        "path": WORLDCOVER_DIR,
        "files_cell": _files_cell(f"{WORLDCOVER_DIR}/train-*.parquet"),
    }
    return _fill(WORLDCOVER_TEMPLATE, values)


def _themes_first(ctx: Context) -> int:
    """The step of the first PCA's method: after the five common steps and the translations."""
    return 6 + bool(ctx.translation)


def english_step(ctx: Context) -> int:
    """The English vectors' method step: after the PCAs' (one per folder of vectors)."""
    return _themes_first(ctx) + len({themes.corpus.folder for themes in ctx.themes})


def english_parts(ctx: Context) -> dict[str, str]:
    """The English vectors' text, or empty strings for a card without them."""
    if ctx.english is None:
        return dict.fromkeys(ENGLISH_PARTS, "")
    values = {
        "embedded": fmt(ctx.english.embedded),
        "step": str(english_step(ctx)),
        "english_path": vectors_path("embeddings_en"),
    }
    return _fill(ENGLISH_TEMPLATE, values)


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


def pca_parts(ctx: Context) -> dict[str, str]:
    """The Principal components section, with both PCA maps; empty without them."""
    by_name = {theme.corpus.name: theme for theme in ctx.themes}
    if not {"landuse", "english_pool"} <= by_name.keys():
        return {"section": ""}
    landuse, pool = by_name["landuse"], by_name["english_pool"]
    values = {
        "model": landuse.model,
        "model_url": f"https://huggingface.co/{landuse.model}",
        "texts": fmt(landuse.texts),
        "selection": landuse.corpus.selection,
        "pool_texts": fmt(pool.texts),
        "hexagons": fmt(landuse.hexagons),
        "pool_hexagons": fmt(pool.hexagons),
        "min_texts": fmt(landuse.corpus.min_texts),
        "cell_area": geo.cell_area_km2(),
        "landuse_block": _pca_block(landuse),
        "pool_block": _pca_block(pool),
    }
    return {"section": Template(PCA_TEMPLATE.read_text()).substitute(values)}


_OPTIONAL = {
    "pca": pca_parts,
    "translation": translation_parts,
    "extras": extras_parts,
    "worldcover": worldcover_parts,
    "english": english_parts,
    "themes": theme_parts,
}


def _optional_parts(ctx: Context) -> dict[str, str]:
    """``<section>_<part>`` template values of each optional section (empty strings when absent)."""
    return {
        f"{section}_{name}": text for section, made in _OPTIONAL.items() for name, text in made(ctx).items()
    }


METHOD_PARTS = ("translation_method", "themes_method", "english_method")


def _method_steps(parts: dict[str, str]) -> str:
    """The method steps, one per line; a part with nothing in it (no translations) leaves none."""
    return "\n".join(parts.get(name, "") for name in METHOD_PARTS if parts.get(name, ""))


def render(ctx: Context) -> str:
    """The dataset card, rendered from its template; every table and figure must carry a legend."""
    text = _render(ctx)
    if missing := missing_legends(text):
        raise ValueError(f"tables or figures without an intro sentence and a caption: {missing}")
    return text


LABEL_COUNTS = (
    "labelled",
    "lfm_relevant",
    "gemma_relevant",
    "lfm_failed",
    "lfm_unlabelled",
    "gemma_failed",
    "both_decided",
    "agree",
    "agree_share",
)


def label_counts(labels: Agreement | None) -> dict[str, str]:
    """The Labels step's numbers: each round's relevant and failed sentences, and how often they agree.

    "n/a" throughout for a release without both rounds' decisions.
    """
    if labels is None:
        return dict.fromkeys(LABEL_COUNTS, "n/a")

    def counted(n: int) -> str:
        return f"{fmt(n)} ({pct(n / labels.rows)})"

    return {
        "labelled": fmt(labels.rows),
        "lfm_relevant": counted(labels.lfm_yes),
        "gemma_relevant": counted(labels.gemma_yes),
        "lfm_failed": counted(labels.lfm_failed),
        "lfm_unlabelled": fmt(labels.lfm_unlabelled),
        "gemma_failed": fmt(labels.gemma_failed),
        "both_decided": fmt(labels.both_decided),
        "agree": fmt(labels.agree),
        "agree_share": pct(labels.agree / labels.both_decided),
    }


def _sentence_fields(ctx: Context) -> str:
    """The table of the ``sentences`` columns, with the translation's when the release has one."""
    return card_table(
        (*tables.SENTENCE_FIELDS, *(tables.TRANSLATION_FIELDS if ctx.translation else ())), WITH_TYPE
    )


def _render(ctx: Context) -> str:
    """The dataset card, rendered from its template."""
    total = _total(ctx)
    template = Template(TEMPLATE.read_text())
    languages = sorted({lang for _, lang in ctx.partitions})
    optional = _optional_parts(ctx)
    return template.substitute(
        optional | {"method_steps": _method_steps(optional)},
        front_matter=_front_matter(ctx),
        title=TITLE,
        hero_alt=hero_alt(len(iso_codes(languages))),
        repo_id=ctx.repo_id,
        polygons_dir=POLYGONS_DIR,
        labels_dir=attach.folder(attach.CURRENT),
        models=glossary([attach.ALIASES[r] for r in _rounds(ctx)]),
        config_names=_config_names(ctx),
        sentence_fields=_sentence_fields(ctx),
        decision_fields=card_table(tables.DECISION_FIELDS, WITH_TYPE),
        polygons_files=_files_cell(f"{POLYGONS_DIR}/train-*.parquet"),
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
        **label_counts(ctx.labels),
    )
