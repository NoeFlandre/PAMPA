"""The checks of a release, on a small one: all hold, and each one sees the mistake it is made for."""

import json
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest
import shapely
from pampa_common.digest import sha256_text
from typer.testing import CliRunner

from pampa_corpus import cli, crosscheck, rebuild
from pampa_corpus.build import assemble
from pampa_corpus.explorer import RESOLUTIONS, SENTENCE_COLUMNS
from pampa_corpus.label import agreement
from pampa_corpus.publish import stac
from pampa_corpus.tables import LICENSES

ONE = "train-00000-of-00001.parquet"
LFM, GEMMA = crosscheck.DECISIONS
VIEW = "https://www.openstreetmap.org/way/3"
WIKI = "https://{}.org/w/index.php?oldid={}"
DESCRIPTION = pl.DataFrame({"source": ["osm_description"], "doc_key": ["d"], "position": [0]})
# id, source, language, polygons, url, text, English text (null when unsupported), decisions of each model.
SENTENCES = [
    ("w0", "website", "eng_Latn", ["way/1"], "https://a.org", "A meadow.", "A meadow.", "yes", "yes"),
    ("w1", "website", "eng_Latn", ["way/1"], "https://a.org", "Call us.", "Call us.", "no", "yes"),
    ("p0", "wikipedia", "fra_Latn", ["way/2", "way/1"], WIKI.format("fr.wikipedia", 7), "Un pré.", "A field.",
     "failed", "yes"),
    ("v0", "wikivoyage", "xxx_Latn", ["way/2"], WIKI.format("fr.wikivoyage", 8), "Zzz.", None, "yes", "no"),
    (DESCRIPTION.select(assemble.row_id()).item(), "osm_description", "eng_Latn", ["way/3"], VIEW, "A lake.",
     "A lake.", "yes", "failed"),
]  # fmt: skip


def _write(root: Path, name: str, table: pl.DataFrame) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(root / name)


def _shapes() -> pl.DataFrame:
    """Three polygons of Testland, and one that no sentence links to."""
    boxes = [shapely.box(n, n, n + 0.01, n + 0.01) for n in range(1, 5)]
    places = [rebuild.place(box) for box in boxes]
    return pl.DataFrame(
        {
            "polygon_id": [f"way/{n}" for n in range(1, 5)],
            "osm_type": ["way"] * 4,
            "osm_id": [1, 2, 3, 4],
            "name": ["Meadow", "Field", None, None],
            "osm_tag": ["landuse=meadow", "landuse=farmland", "natural=water", None],
            "region": ["testland"] * 4,
            "country": ["Testland"] * 4,
            "continent": ["Europe"] * 4,
            "lat": [lat for lat, _, _ in places],
            "lon": [lon for _, lon, _ in places],
            "area_m2": [area for _, _, area in places],
            "geometry": shapely.to_wkb(boxes).tolist(),
        }
    )


def _data(shapes: pl.DataFrame) -> pl.DataFrame:
    """The sentences, with the place of their first polygon."""
    names = ["id", "source", "language", "polygon_ids", "url", "text", "text_en"]
    rows = pl.DataFrame([row[:7] for row in SENTENCES], schema=names, orient="row")
    kinds = pl.when(pl.col("text_en").is_null()).then(pl.lit("unsupported"))
    original = pl.col("text") == pl.col("text_en")
    kind = kinds.when(original).then(pl.lit("original")).otherwise(pl.lit("nllb"))
    rows = rows.with_columns(
        polygon_id=pl.col("polygon_ids").list.first(),
        license=pl.col("source").replace_strict(LICENSES),
        translation=kind,
        translation_language=pl.when(kind == "nllb").then("language"),
        translation_flags=pl.when(kind == "nllb").then(pl.lit(["length_ratio_outlier"])),
    )
    places = shapes.select("polygon_id", *crosscheck.PLACE)
    return rows.join(places, on="polygon_id", how="left", maintain_order="left").drop("polygon_id")


def _decisions(column: int) -> pl.DataFrame:
    said = [str(row[column]) for row in SENTENCES]
    return pl.DataFrame(
        {
            "id": [row[0] for row in SENTENCES],
            "text_sha256": [sha256_text(row[5]) for row in SENTENCES],
            "decision": said,
            "failure": ["truncated" if d == "failed" else None for d in said],
            "answer": [None if d == "failed" else "reasoned" for d in said],
        },
        schema_overrides={"failure": pl.String, "answer": pl.String},
    )


def _habitat(name: str) -> pl.DataFrame:
    """Two polygons with a class, and two without, for a reason."""
    return pl.DataFrame(
        {
            "polygon_id": [f"way/{n}" for n in range(1, 5)],
            f"{name}_code": [[10, 20], [30], None, None],
            f"{name}_shares": [[0.25, 0.75], [1.0], None, None],
            f"max_{name}_share_code": [20, 30, None, None],
            "unlabelled_reason": [None, None, "nodata", "nodata"],
        }
    )


def _texts(root: Path) -> None:
    """The pages, articles and descriptions of the sentences, and the links of the articles."""
    for n, wiki in enumerate(crosscheck.WIKIS):
        document = {"document_id": [wiki], "language": ["fr"], "project": [wiki], "revision_id": [7 + n]}
        _write(root, f"texts/{wiki}/documents/{ONE}", pl.DataFrame(document))
        _write(
            root, f"texts/{wiki}/sections/{ONE}", pl.DataFrame({"section_id": [wiki], "document_id": [wiki]})
        )
    # 4 is the libosmium area of way/2.
    links = pl.DataFrame({"polygon_id": ["way/4"], "document_id": ["wikipedia"], "osm_id": [4]})
    _write(root, f"texts/osm/wiki_links/{ONE}", links)
    descriptions = pl.DataFrame({"description_identity": ["d"], "sentences": [["A lake."]]})
    _write(root, f"texts/osm/descriptions/{ONE}", descriptions)
    _write(root, f"texts/website/pages/{ONE}", pl.DataFrame({"url": ["https://a.org"]}))


def _explorer(root: Path, data: pl.DataFrame) -> None:
    said = data.join(_decisions(7).select("id", "decision"), on="id").filter(pl.col("decision") == "yes")
    sample = said.with_columns(cell=pl.lit("x")).select(SENTENCE_COLUMNS)
    _write(root, "explorer/sentences.parquet", sample)
    levels = [
        said.group_by("source", "language").agg(relevant=pl.len()).with_columns(resolution=pl.lit(level))
        for level in RESOLUTIONS
    ]
    _write(root, "explorer/breakdown.parquet", pl.concat(levels))


def _benchmark(root: Path) -> None:
    """One run that answers each case once: right or wrong on a yes or a no, or nothing usable."""
    cases = [("yes", "yes"), ("no", "yes"), ("no", "no"), ("yes", "no"), ("yes", None)]
    keys = {"language": ["en"] * 5, "item_id": [str(n) for n in range(5)]}
    items = pl.DataFrame({**keys, "label": [label for label, _ in cases]})
    said = pl.DataFrame({"run": ["m"] * 5, **keys, "predicted": [said for _, said in cases]})
    counts = ("true_positive", "false_positive", "true_negative", "false_negative", "unparsed")
    scores = {"run": ["m"], "language": ["en"], **{name: [1] for name in counts}, "n_items": [5]}
    tables = {"items": items, "predictions": said, "scores": pl.DataFrame(scores)}
    for name, table in tables.items():
        _write(root, f"{crosscheck.BENCHMARK}/{name}.parquet", table)


@pytest.fixture
def release(tmp_path: Path) -> Path:
    """A release of five sentences on three polygons that keeps every promise."""
    root = tmp_path / "release"
    shapes = _shapes()
    data = _data(shapes)
    _write(root, f"polygons/shapes/{ONE}", shapes)
    for (source, language), rows in data.group_by("source", "language", maintain_order=True):
        _write(root, f"data/{source}/{language}/{ONE}", rows)
    for file, column in ((LFM, 7), (GEMMA, 8)):
        _write(root, file, _decisions(column))
    for name, folder in crosscheck.HABITATS.items():
        _write(root, f"{folder}/{ONE}", _habitat(name))
    _texts(root)
    _explorer(root, data)
    _benchmark(root)
    # Relevant: LFM2.5 said yes, or it has no answer and Gemma said yes.
    vectors = pl.DataFrame({"text_sha256": [sha256_text(SENTENCES[n][5]) for n in (0, 2, 3, 4)]})
    _write(root, f"embeddings/{ONE}", vectors)
    counts = agreement.read(root, str(Path(LFM).parent), str(Path(GEMMA).parent))
    (root / "labels/agreement.json").write_text(counts.json())
    stac.write(data.lazy().select("lat", "lon"), root, "x/y")
    (root / "README.md").write_text("\n".join(crosscheck._card_lines(root)))
    return root


def _found(root: Path, promise: str) -> pl.DataFrame:
    [check] = [check for check in crosscheck.CHECKS if check.promise.startswith(promise)]
    return check.broken(root)


def test_a_sound_release_keeps_every_promise(release):
    for check in crosscheck.CHECKS:
        assert all(any(release.glob(pattern)) for pattern in check.reads), check.promise
        assert check.broken(release).is_empty(), check.promise


def test_the_card_lines_count_the_release(release):
    lines = "\n".join(crosscheck._card_lines(release))
    assert "3 of the 4 polygons in `shapes` have text" in lines
    assert "The sentences are in 3 of these cells" in lines
    assert "0 of the 1 source languages come only from 0 web sentences" in lines
    assert "| Relevant | 3 (60.0%) | 3 (60.0%) |" in lines
    assert "| No usable answer | 1 (20.0%) | 1 |" in lines
    assert "agree on 33.3% of the 3 sentences" in lines
    assert lines.count("2 of the 4 polygons have a label") == 2


WEB, FRENCH = f"data/website/eng_Latn/{ONE}", f"data/wikipedia/fra_Latn/{ONE}"
VOYAGE = f"data/wikivoyage/xxx_Latn/{ONE}"
SHAPES = f"polygons/shapes/{ONE}"
EUNIS = f"{crosscheck.HABITATS['eunis']}/{ONE}"


def _first(column: str, value: object) -> Callable[[pl.DataFrame], pl.DataFrame]:
    """Put ``value`` in ``column`` of the first row."""

    def spoil(rows: pl.DataFrame) -> pl.DataFrame:
        first = pl.int_range(pl.len()) == 0
        spoilt = pl.when(first).then(pl.lit(value, dtype=rows.schema[column])).otherwise(pl.col(column))
        return rows.with_columns(spoilt.alias(column))

    return spoil


def _more(column: str, change: float) -> Callable[[pl.DataFrame], pl.DataFrame]:
    return lambda rows: rows.with_columns(pl.col(column) + change)


def _lose(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.slice(1)


BREAKS: list[tuple[str, str, Callable[[pl.DataFrame], pl.DataFrame]]] = [
    ("every table keeps", WEB, _first("lat", None)),
    ("every table keeps", "explorer/sentences.parquet", _first("lon", 200.0)),
    ("every sentence is in the folder", WEB, _first("source", "wikipedia")),
    ("every sentence is in the folder", WEB, _first("language", "deu_Latn")),
    ("every sentence is in the folder", WEB, _first("license", None)),
    ("every sentence has one decision", LFM, _lose),
    ("every sentence has one decision", GEMMA, _first("text_sha256", "0")),
    ("every sentence has one decision", WEB, _first("text", "Another meadow.")),
    ("every decision has", LFM, _first("decision", "maybe")),
    ("every decision has", LFM, _first("failure", "truncated")),
    ("every decision has", GEMMA, _first("answer", None)),
    ("every sentence has its polygons", FRENCH, _first("polygon_ids", ["way/2", "way/9"])),
    ("every sentence has its polygons", FRENCH, _first("polygon_ids", None)),
    ("every sentence has the place", FRENCH, _more("area_m2", 1.0)),
    ("every polygon is in the country", SHAPES, _first("country", "Elsewhere")),
    ("every polygon is in the country", SHAPES, _first("continent", "Asia")),
    ("every polygon has the id", SHAPES, _first("osm_id", 9)),
    ("every polygon has the id", SHAPES, _more("lat", 1e-5)),
    ("every polygon has the id", SHAPES, _more("lon", 1e-5)),
    ("every polygon has the id", SHAPES, _more("area_m2", 10.0)),
    ("every polygon has its EUNIS", EUNIS, _lose),
    ("every polygon has its EUNIS", EUNIS, _first("max_eunis_share_code", 10)),
    ("every polygon has its EUNIS", EUNIS, _first("max_eunis_share_code", None)),
    ("every polygon has its EUNIS", EUNIS, _first("eunis_shares", [0.25, 0.7])),
    ("every polygon has its EUNIS", EUNIS, _first("eunis_shares", [1.0])),
    ("every polygon has its EUNIS", EUNIS, _first("unlabelled_reason", "nodata")),
    ("every sentence has the English", WEB, _first("text_en", "A field.")),
    ("every sentence has the English", FRENCH, _first("text_en", None)),
    ("every sentence has the English", FRENCH, _first("translation_language", None)),
    ("every sentence has the English", VOYAGE, _first("translation_flags", ["repeats"])),
    ("every sentence has the English", VOYAGE, _first("translation", "guessed")),
    ("the Explorer's sentences", "explorer/sentences.parquet", _more("lat", 1e-5)),
    ("the Explorer's counts", "explorer/breakdown.parquet", _more("relevant", 1)),
    ("every relevant text", f"embeddings/{ONE}", _lose),
    ("the relevance benchmark's", f"{crosscheck.BENCHMARK}/predictions.parquet", _first("predicted", "no")),
    ("agreement.json and", GEMMA, _first("decision", "no")),
    ("agreement.json and", WEB, _more("lat", -1.0)),
    ("the card's numbers", SHAPES, _lose),
]


@pytest.mark.parametrize(("promise", "file", "spoil"), BREAKS)
def test_a_wrong_table_breaks_its_promise(release, promise, file, spoil):
    _write(release, file, spoil(pl.read_parquet(release / file)))
    assert _found(release, promise).height


@pytest.mark.parametrize(
    ("file", "column", "value", "missing"),
    [
        (f"texts/website/pages/{ONE}", "url", "https://b.org", "page of a sentence"),
        (f"texts/wikipedia/documents/{ONE}", "revision_id", 1, "article of a sentence"),
        (f"texts/osm/descriptions/{ONE}", "description_identity", "e", "description of a sentence"),
        (f"texts/wikipedia/sections/{ONE}", "document_id", "x", "article of a section"),
        (f"texts/osm/wiki_links/{ONE}", "document_id", "x", "article of a link"),
        (f"texts/osm/wiki_links/{ONE}", "osm_id", 5, "polygon of a link"),
    ],
)
def test_a_text_or_a_link_without_its_other_end_is_named(release, file, column, value, missing):
    _write(release, file, _first(column, value)(pl.read_parquet(release / file)))
    assert set(_found(release, "every sentence, section and link")["missing"]) == {missing}


def test_a_place_that_differs_by_a_rounding_is_the_same(release):
    rows = pl.read_parquet(release / SHAPES)
    _write(release, SHAPES, rows.with_columns(pl.col("lat", "lon") + 1e-9, pl.col("area_m2") * (1 + 1e-9)))
    assert _found(release, "every polygon has the id").is_empty()


def test_each_failed_summary_says_what_the_data_gives(release):
    _write(release, WEB, _more("lat", -1.0)(pl.read_parquet(release / WEB)))
    [line] = _found(release, "agreement.json and")["the data gives"].to_list()
    assert line.startswith("the box [")
    (release / "labels/agreement.json").write_text(json.dumps({"rows": 0}))
    assert _found(release, "agreement.json and").height > 1


def test_the_command_downloads_a_revision_and_fails_on_a_broken_promise(release, monkeypatch):
    asked = []
    monkeypatch.setattr(cli.hub, "revision_of", lambda repo, ref: f"{repo}@{ref}")
    monkeypatch.setattr(cli.hub, "snapshot", lambda *args: asked.append(args))
    command = ["crosscheck", "--folder", str(release), "--revision", "v5.3"]
    assert CliRunner().invoke(cli.app, command).exit_code == 0
    [(repo, revision, folder, patterns)] = asked
    assert (repo, revision, folder) == (cli.REPO, f"{cli.REPO}@v5.3", release)
    assert {"README.md", crosscheck.DATA} <= set(patterns)
    assert crosscheck.EMBEDDINGS not in patterns
    CliRunner().invoke(cli.app, [*command, "--embeddings"])
    assert crosscheck.EMBEDDINGS in asked[1][3]
    (release / "README.md").write_text("")
    assert CliRunner().invoke(cli.app, command).exit_code == 1
