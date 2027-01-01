"""Check that the tables of a release agree with each other, with the borders and with the card.

``CHECKS`` is what ``pampa-corpus crosscheck`` runs on a local copy of the dataset (see
``pampa_common.crosscheck``). The data contracts look at one table at a time, before an upload. These look
across them: does every sentence have its polygon and its labels, is each place where it says, does the
card give the numbers of the data. 100 million sentences fit in 16 GB because the large joins run on one
part of the ids at a time.
"""

import json
import tempfile
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl
import shapely
from pampa_common import countries, parquet
from pampa_common.crosscheck import Check, differences, unsaid
from pampa_common.text_keys import text_key

from pampa_corpus import contracts, facts, issues, known_errors, links, rebuild
from pampa_corpus.explorer import RESOLUTIONS, SENTENCE_COLUMNS
from pampa_corpus.label import agreement, attach
from pampa_corpus.publish import card, geo, report, stac, stats
from pampa_corpus.tables import LICENSES

PARTS = agreement.PARTS
TOLERANCE = 1e-6  # relative for areas, in degrees for coordinates
DATA = "data/*/*/*.parquet"
SHAPES = "polygons/shapes/*.parquet"
DECISIONS = tuple(f"{attach.folder(name)}/decisions.parquet" for name in (attach.CURRENT, attach.GEMMA))
PLACE = ["region", "country", "continent", "lat", "lon", "name", "osm_tag", "area_m2"]
HABITATS = {"eunis": card.EUNIS_DIR, "worldcover": card.WORLDCOVER_DIR}
WIKIS = ("wikipedia", "wikivoyage")
DOCUMENTS = tuple(f"texts/{wiki}/documents/*.parquet" for wiki in WIKIS)
SECTIONS = tuple(f"texts/{wiki}/sections/*.parquet" for wiki in WIKIS)
WIKI_LINKS = "texts/osm/wiki_links/*.parquet"
DESCRIPTIONS = "texts/osm/descriptions/*.parquet"
PAGES = "texts/website/pages/*.parquet"
PLACE_FACTS = f"{facts.FOLDER}/*.parquet"
WEBSITE_LINKS = "texts/osm/website_links/*.parquet"
EMBEDDINGS = "embeddings/*.parquet"
BENCHMARK = "benchmarks/relevance"
SINGLE_FILES = ("benchmarks", "explorer")  # each of their files is a table of its own


def _scan(root: Path, *patterns: str, columns: Sequence[str] = ()) -> pl.LazyFrame:
    """The rows of the files of ``patterns``: their ``columns``, or all if the tables have the same."""
    tables = (pl.scan_parquet(root / pattern) for pattern in patterns)
    return pl.concat([table.select(columns or pl.all()) for table in tables])


def _collect(rows: pl.LazyFrame) -> pl.DataFrame:
    return rows.collect(engine="streaming")


def contracts_broken(root: Path) -> pl.DataFrame:
    """Each problem the data contracts find in a table of the release."""
    found = [
        f"{folder.name}/{problem}"
        for folder in sorted(root.iterdir())
        if folder.is_dir()
        for problem in contracts.problems(folder, per_file=folder.name in SINGLE_FILES)
    ]
    return pl.DataFrame({"problem": found}, schema={"problem": pl.String})


def folders_broken(root: Path) -> pl.DataFrame:
    """The sentences that are not of their folder's source and language, or not under its licence."""
    columns = ["id", "source", "language", "license"]
    wrong = []
    for source, language in report.partitions(root):
        right = (
            pl.col("source").eq_missing(pl.lit(source))
            & pl.col("language").eq_missing(pl.lit(language))
            & pl.col("license").eq_missing(pl.lit(LICENSES.get(source)))
        )
        rows = _scan(root, f"data/{source}/{language}/*.parquet").select(columns).filter(~right)
        wrong.append(_collect(rows).with_columns(folder=pl.lit(f"{source}/{language}")))
    return pl.concat(wrong)


@contextmanager
def _hashed(root: Path) -> Generator[pl.LazyFrame]:
    """The ``id``, ``text_sha256`` and labels of every sentence, hashed once into a temporary file."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "texts.parquet"
        labels = attach.COLUMNS.values()
        parquet.save(file, _scan(root, DATA).select("id", *labels, text_sha256=text_key()))
        yield pl.scan_parquet(file)


def labels_broken(root: Path) -> pl.DataFrame:
    """The sentences without exactly one decision per round on their very text, and stray decisions.

    The labels beside the sentences must be these decisions.
    """
    with _hashed(root) as texts:
        return pl.concat(
            differences(
                texts.select("id", "text_sha256", decision=column),
                pl.scan_parquet(root / file).select("id", "text_sha256", "decision"),
                on="id",
            ).with_columns(file=pl.lit(file))
            for file, column in zip(DECISIONS, attach.COLUMNS.values(), strict=True)
        )


def issues_broken(root: Path) -> pl.DataFrame:
    """The web pages whose sentences do not say, all of them, what ``issues.PAGES`` lists."""
    listed = pl.scan_parquet(root / issues.PAGES).select("url", issues.COLUMN)
    rows = _scan(root, DATA).filter(source="website").select("url", issues.COLUMN).unique()
    marked = rows.filter(pl.col(issues.COLUMN).is_not_null())
    shown = pl.concat([marked, rows.join(listed, on="url", how="semi")]).unique()
    return differences(_collect(shown).lazy(), listed, on="url")


def decisions_broken(root: Path) -> pl.DataFrame:
    """The decisions with an unknown value, or a failure or an answer that does not go with them."""
    decided = pl.col("decision").is_in(agreement.DECIDED)
    right = (
        pl.when(decided)
        .then(pl.col("failure").is_null() & pl.col("answer").is_in(["reasoned", "direct"]))
        .otherwise((pl.col("decision") == "failed") & pl.col("answer").is_null())
        .fill_null(False)
    )
    return pl.concat(
        _collect(pl.scan_parquet(root / file).filter(~right)).with_columns(file=pl.lit(file))
        for file in DECISIONS
    )


def polygons_broken(root: Path) -> pl.DataFrame:
    """The polygons of the sentences that ``shapes`` lacks (null for a sentence with none)."""
    linked = _scan(root, DATA).select(polygon_id="polygon_ids").explode("polygon_id").unique()
    return _collect(linked.join(_scan(root, SHAPES), on="polygon_id", how="anti"))


def places_broken(root: Path) -> pl.DataFrame:
    """The places of the sentences that are not those of their first polygon."""
    first = pl.col("polygon_ids").list.first().alias("polygon_id")
    places = _collect(_scan(root, DATA).select(first, *PLACE).unique())
    return differences(places.lazy(), _scan(root, SHAPES), on="polygon_id", subset=True)


def borders_broken(root: Path) -> pl.DataFrame:
    """The polygons whose country or continent is not the one the borders give at their centre."""
    shapes = _scan(root, SHAPES).select("polygon_id", "lat", "lon", "country", "continent")
    return differences(shapes, countries.place(shapes.collect()).lazy(), on="polygon_id")


def geometry_broken(root: Path) -> pl.DataFrame:
    """The polygons whose id, centre or area is not the one of their OpenStreetMap object and geometry."""
    wrong = []
    for file in sorted(root.glob(SHAPES)):
        rows = pl.read_parquet(file)
        found = np.array([rebuild.place(shape) for shape in shapely.from_wkb(rows["geometry"].to_numpy())])
        again = rows.select(
            "polygon_id", "lat", "lon", "area_m2", id_again=pl.format("{}/{}", "osm_type", "osm_id")
        ).with_columns(
            pl.Series(f"{name}_again", found[:, column])
            for column, name in enumerate(("lat", "lon", "area_m2"))
        )
        wrong.append(
            again.filter(
                (pl.col("polygon_id") != pl.col("id_again"))
                | ((pl.col("lat") - pl.col("lat_again")).abs() > TOLERANCE)
                | ((pl.col("lon") - pl.col("lon_again")).abs() > TOLERANCE)
                | ((pl.col("area_m2") - pl.col("area_m2_again")).abs() > TOLERANCE * pl.col("area_m2"))
            )
        )
    return pl.concat(wrong)


def habitats_broken(root: Path) -> pl.DataFrame:
    """The polygons without exactly one row in each map's labels, or whose shares do not hold together."""
    ids = _scan(root, SHAPES).select("polygon_id")
    wrong = []
    for name, folder in HABITATS.items():
        labels = _scan(root, f"{folder}/*.parquet")
        codes, shares = pl.col(f"{name}_code"), pl.col(f"{name}_shares")
        labelled = (
            (codes.list.len() == shares.list.len())
            & ((shares.list.sum() - 1).abs() < TOLERANCE)
            & (codes.list.get(shares.list.arg_max(), null_on_oob=True) == pl.col(f"max_{name}_share_code"))
            & pl.col("unlabelled_reason").is_null()
        )
        without = pl.all_horizontal(
            codes.is_null(), shares.is_null(), pl.col("unlabelled_reason").is_not_null()
        )
        right = pl.when(pl.col(f"max_{name}_share_code").is_null()).then(without).otherwise(labelled)
        incoherent = labels.filter(~right.fill_null(False)).select("polygon_id", found=pl.lit("incoherent"))
        missing = differences(ids, labels.select("polygon_id"), on="polygon_id")
        wrong += [frame.with_columns(labels=pl.lit(name)) for frame in (incoherent.collect(), missing)]
    return pl.concat(wrong)


def translations_broken(root: Path) -> pl.DataFrame:
    """The sentences whose English text, source language or flags do not go with their ``translation``."""
    kind, english, flags = pl.col("translation"), pl.col("text_en"), pl.col("translation_flags")
    from_other, unflagged = pl.col("translation_language").is_not_null(), flags.list.len().fill_null(0) == 0
    right = (
        pl.when(kind == "original")
        .then(~from_other & unflagged & (english == pl.col("text")))
        .when(kind == "nllb")
        .then(from_other & english.is_not_null())
        .when(kind == "unsupported")
        .then(~from_other & unflagged & english.is_null())
        .otherwise(False)
        .fill_null(False)
    )
    columns = ["id", "text", "text_en", "translation", "translation_language", "translation_flags"]
    return _collect(_scan(root, DATA).select(columns).filter(~right))


def texts_broken(root: Path) -> pl.DataFrame:
    """The keys that point to no row: of a sentence's text, a section's article, or a link's two ends."""
    documents = _scan(root, *DOCUMENTS, columns=("document_id", "language", "project", "revision_id"))
    sentences = _scan(root, DATA).select("id", "source", "url")
    urls = sentences.filter(pl.col("source") != "osm_description").select("source", "url").unique().collect()
    articles = rebuild.permalinks(documents.collect())
    descriptions = rebuild.description_ids(_scan(root, DESCRIPTIONS).collect())
    wiki = _scan(root, WIKI_LINKS).select("document_id", polygon_id=links.article_place())
    web = pl.col("source") == "website"
    missing = {
        "page of a sentence": (urls.lazy().filter(web), _scan(root, PAGES), "url"),
        "article of a sentence": (urls.lazy().filter(~web), articles.lazy(), "url"),
        "description of a sentence": (
            sentences.filter(pl.col("source") == "osm_description"),
            descriptions.lazy(),
            "id",
        ),
        "article of a section": (_scan(root, *SECTIONS, columns=["document_id"]), documents, "document_id"),
        "article of a link": (wiki, documents, "document_id"),
        "polygon of a link": (wiki, _scan(root, SHAPES), "polygon_id"),
    }
    return pl.concat(
        _collect(here.select(key).join(there, on=key, how="anti").select(missing=pl.lit(what), key=key))
        for what, (here, there, key) in missing.items()
    )


def pages_broken(root: Path) -> pl.DataFrame:
    """The web pages without a place, and the places of pages and descriptions that ``shapes`` lacks."""
    pages, tagged = _scan(root, PAGES).select("url").unique(), _scan(root, WEBSITE_LINKS)
    named = pl.concat([tagged.select("polygon_id"), _scan(root, DESCRIPTIONS).select("polygon_id")]).unique()
    without = pages.join(tagged, on="url", how="anti").select(missing=pl.lit("place of a page"), key="url")
    unknown = named.join(_scan(root, SHAPES), on="polygon_id", how="anti")
    return pl.concat(
        [_collect(without), _collect(unknown.select(missing=pl.lit("polygon"), key="polygon_id"))]
    )


def facts_broken(root: Path) -> pl.DataFrame:
    """The facts whose polygon ``shapes`` lacks, or whose property has no name."""
    found = _scan(root, PLACE_FACTS)
    unknown = found.join(_scan(root, SHAPES).select("polygon_id"), on="polygon_id", how="anti")
    return pl.concat([_collect(unknown), _collect(found.filter(pl.col("property").is_null()))])


def explorer_rows_broken(root: Path) -> pl.DataFrame:
    """The sentences of the Explorer that are not those of ``data/``."""
    columns = [name for name in SENTENCE_COLUMNS if name != "cell"]
    sample = pl.read_parquet(root / "explorer/sentences.parquet", columns=columns)
    rows = _scan(root, DATA).select(columns).filter(pl.col("id").is_in(sample["id"].implode()))
    return differences(sample.lazy(), _collect(rows).lazy(), on="id")


def _said(root: Path) -> pl.DataFrame:
    """Sentences per source and language, and how many each model labelled ``yes`` or gave no answer for.

    The columns are those of ``stats.by_source``. Joined on one part of the ids at a time.
    """
    rows = _scan(root, DATA).select("id", "source", "language")
    lfm, gemma = (pl.scan_parquet(root / file).select("id", "decision") for file in DECISIONS)
    by = ["source", "language"]
    counts = []
    for part in range(PARTS):
        mine = pl.col("id").hash(seed=0) % PARTS == part
        joined = rows.filter(mine)
        for model, table in (("lfm", lfm), ("model", gemma)):
            joined = joined.join(table.filter(mine).select("id", **{model: "decision"}), on="id", how="left")
        counts.append(
            _collect(
                joined.group_by(by).agg(
                    sentences=pl.len(),
                    landuse=(pl.col("lfm") == "yes").sum(),
                    gemma=(pl.col("model") == "yes").sum(),
                    lfm_failed=(pl.col("lfm") == "failed").sum(),
                    gemma_failed=(pl.col("model") == "failed").sum(),
                )
            )
        )
    return pl.concat(counts).group_by(by).agg(pl.exclude(by).sum().cast(pl.Int64))


def explorer_counts_broken(root: Path) -> pl.DataFrame:
    """The Explorer's relevant sentences per resolution, source and language that the labels do not give."""
    by = ["resolution", "source", "language"]
    levels = pl.DataFrame({"resolution": RESOLUTIONS}, schema={"resolution": pl.Int64})
    said = _said(root).select("source", "language", relevant="landuse").filter(pl.col("relevant") > 0)
    shown = (
        _scan(root, "explorer/breakdown.parquet").group_by(by).agg(pl.col("relevant").sum().cast(pl.Int64))
    )
    return differences(shown, said.join(levels, how="cross").lazy(), on=by)


def embeddings_broken(root: Path) -> pl.DataFrame:
    """The relevant texts without exactly one vector, and the vectors of no relevant text.

    Relevant: at least one model, LFM2.5 or Gemma, said yes.
    """
    said_yes = [pl.scan_parquet(root / file).filter(decision="yes") for file in DECISIONS]
    relevant = pl.concat([rows.select("text_sha256") for rows in said_yes]).unique()
    vectors = _scan(root, EMBEDDINGS).select("text_sha256")
    return differences(_collect(relevant).lazy(), vectors, on="text_sha256")


def benchmark_broken(root: Path) -> pl.DataFrame:
    """The relevance benchmark's counts per run and language that its predictions do not give."""
    items = _scan(root, f"{BENCHMARK}/items.parquet").select("language", "item_id", "label")
    said, truth = pl.col("predicted"), pl.col("label")
    keys = ["run", "language"]
    given = (
        _scan(root, f"{BENCHMARK}/predictions.parquet")
        .join(items, on=["language", "item_id"], how="left")
        .group_by(keys)
        .agg(
            true_positive=((said == "yes") & (truth == "yes")).sum(),
            false_positive=((said == "yes") & (truth == "no")).sum(),
            true_negative=((said == "no") & (truth == "no")).sum(),
            false_negative=((said == "no") & (truth == "yes")).sum(),
            unparsed=said.is_null().sum(),
            n_items=pl.len(),
        )
        .with_columns(pl.exclude(keys).cast(pl.Int64))
    )
    return differences(_scan(root, f"{BENCHMARK}/scores.parquet"), given, on=keys)


def summaries_broken(root: Path) -> pl.DataFrame:
    """What ``labels/agreement.json`` and the STAC Collection say that the data does not."""
    given = agreement.read(root, *(attach.folder(name) for name in (attach.CURRENT, attach.GEMMA))).json()
    wrong = unsaid((root / agreement.PATH).read_text(encoding="utf-8"), given)
    box = stac.bbox(_scan(root, DATA).select("lat", "lon"))
    said = json.loads((root / stac.PATH).read_text(encoding="utf-8"))["extent"]["spatial"]["bbox"][0]
    if not np.allclose(said, box, rtol=0, atol=TOLERANCE):
        wrong = pl.concat([wrong, unsaid("", f"the box {box}")])
    return wrong


def _by_source(root: Path) -> pl.DataFrame:
    """``stats.by_source``, with the labels of ``_said``: joined whole, they do not fit in 16 GB."""
    said = _said(root).drop("language")
    total = said.select(pl.lit("total").alias("source"), pl.exclude("source"))
    shares = [name for name in said.columns if name not in ("source", "sentences")]
    sums = pl.concat([said, total]).group_by("source").sum()
    counts = stats.by_source(_scan(root, DATA).with_columns(landuse=pl.lit(value=False))).drop("landuse")
    return counts.join(
        sums.select("source", pl.col(shares) / pl.col("sentences")),
        on="source",
        how="left",
        maintain_order="left",
    )


def _card_lines(root: Path) -> Iterator[str]:
    """What the card says, phrase by phrase, computed from the release."""
    data, polygons = _scan(root, DATA), _scan(root, SHAPES)
    by_source, total = _by_source(root), polygons.select(pl.len()).collect().item()
    yield card.source_table(by_source)
    yield card.continent_table(stats.by_continent(data))
    yield card.area_text(stats.polygon_areas(stats.with_text(data, polygons)))
    yield f"{card.fmt(by_source['polygons'][-1])} of the {card.fmt(total)} polygons in `shapes` have text"
    yield f"The sentences are in {card.fmt(geo.hex_counts(stats.points(data)).height)} of these cells"
    yield card.kinds_table(stats.translation_kinds(data))
    yield card.flags_table(stats.translation_flags(data))
    redetected, sentences = stats.redetected_languages(data)
    languages = (
        f"{card.fmt(redetected)} of the {card.fmt(stats.translation_languages(data))} source languages"
    )
    yield f"{languages} come only from {card.fmt(sentences)} web sentences"
    labels = card.label_counts(
        agreement.read(root, *(attach.folder(r) for r in (attach.CURRENT, attach.GEMMA)))
    )
    yield f"| Relevant | {labels['lfm_relevant']} | {labels['gemma_relevant']} |"
    yield f"| No usable answer | {labels['lfm_failed']} | {labels['gemma_failed']} |"
    yield f"agree on {labels['agree_share']} of the {labels['both_decided']} sentences"
    for name, folder in HABITATS.items():
        labelled = _scan(root, f"{folder}/*.parquet").select(pl.col(f"max_{name}_share_code").count())
        yield f"{card.fmt(labelled.collect().item())} of the {card.fmt(total)} polygons have a label"


def card_broken(root: Path) -> pl.DataFrame:
    """The numbers of the card that the data does not give."""
    return unsaid((root / "README.md").read_text(encoding="utf-8"), "\n".join(_card_lines(root)))


CHECKS = (
    Check("every table keeps its data contract", (), contracts_broken),
    Check(
        "every sentence is in the folder of its source and language, under its licence",
        (DATA,),
        folders_broken,
    ),
    Check(
        "every sentence has one decision of each model, on its very text, and the same label beside it",
        (DATA, *DECISIONS),
        labels_broken,
    ),
    Check("every sentence of a suspect web page says so", (DATA, issues.PAGES), issues_broken),
    Check(
        "every known error of a text has its mark, by the rules of today",
        (DATA, issues.PAGES),
        known_errors.unmarked,
    ),
    Check(
        "no known error of the texts is more common than accepted", (DATA, issues.PAGES), known_errors.jumps
    ),
    Check("every decision has its answer or its failure", DECISIONS, decisions_broken),
    Check("every sentence has its polygons in shapes", (DATA, SHAPES), polygons_broken),
    Check("every sentence has the place of its first polygon", (DATA, SHAPES), places_broken),
    Check("every polygon is in the country and continent it claims", (SHAPES,), borders_broken),
    Check("every polygon has the id, centre and area of its geometry", (SHAPES,), geometry_broken),
    Check(
        "every polygon has its EUNIS and WorldCover labels, with coherent shares",
        (SHAPES, *(f"{folder}/*.parquet" for folder in HABITATS.values())),
        habitats_broken,
    ),
    Check("every sentence has the English text its translation says", (DATA,), translations_broken),
    Check(
        "every sentence, section and link has its text and its polygon",
        (DATA, SHAPES, *DOCUMENTS, *SECTIONS, WIKI_LINKS, DESCRIPTIONS, PAGES),
        texts_broken,
    ),
    Check(
        "every web page and description has its places, all in shapes",
        (SHAPES, DESCRIPTIONS, PAGES, WEBSITE_LINKS),
        pages_broken,
    ),
    Check("every fact of Wikidata has its polygon and its name", (SHAPES, PLACE_FACTS), facts_broken),
    Check(
        "the Explorer's sentences are those of the data",
        (DATA, "explorer/sentences.parquet"),
        explorer_rows_broken,
    ),
    Check(
        "the Explorer's counts are those of the labels",
        (DATA, *DECISIONS, "explorer/breakdown.parquet"),
        explorer_counts_broken,
    ),
    Check("every relevant text has one vector", (*DECISIONS, EMBEDDINGS), embeddings_broken),
    Check(
        "the relevance benchmark's counts are those of its predictions",
        (f"{BENCHMARK}/*.parquet",),
        benchmark_broken,
    ),
    Check(
        "agreement.json and the STAC Collection say what the data gives",
        (DATA, *DECISIONS, agreement.PATH, stac.PATH),
        summaries_broken,
    ),
    Check(
        "the card's numbers are those of the data",
        (DATA, SHAPES, *DECISIONS, *(f"{folder}/*.parquet" for folder in HABITATS.values()), "README.md"),
        card_broken,
    ),
)
