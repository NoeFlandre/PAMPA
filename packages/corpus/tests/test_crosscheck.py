"""The checks of a release, on a small one: all hold, and each one sees the mistake it is made for."""

import json
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest
import shapely
from pampa_common.digest import sha256_text
from typer.testing import CliRunner

from pampa_corpus import cli, crosscheck, hub, issues, rebuild
from pampa_corpus.build.release import REPO
from pampa_corpus.explorer import RESOLUTIONS, SENTENCE_COLUMNS
from pampa_corpus.label import agreement
from pampa_corpus.publish import stac
from pampa_corpus.tables import LICENSES

ONE = "train-00000-of-00001.parquet"
LFM, GEMMA = crosscheck.DECISIONS
VIEW = "https://www.openstreetmap.org/way/3"
WIKI = "https://{}.org/w/index.php?oldid={}"
TAG = "820c03d0627289c3a06118f7378070e3"  # the row id of sentence 0 of the description "d"
# id, source, language, polygons, url, text, English text (null when unsupported), decisions of each model.
SENTENCES = [
    ("w0", "website", "eng_Latn", ["way/1"], "https://a.org", "A meadow.", "A meadow.", "yes", "yes"),
    ("w1", "website", "eng_Latn", ["way/1"], "https://a.org", "Call us.", "Call us.", "no", "yes"),
    ("p0", "wikipedia", "fra_Latn", ["way/2", "way/1"], WIKI.format("fr.wikipedia", 7), "Un pré.", "A field.",
     "failed", "yes"),
    ("v0", "wikivoyage", "xxx_Latn", ["way/2"], WIKI.format("fr.wikivoyage", 8), "Zzz.", None, "yes", "no"),
    (TAG, "osm_description", "eng_Latn", ["way/3"], VIEW, "A lake.", "A lake.", "yes", "failed"),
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
        label_lfm25=pl.Series([row[7] for row in SENTENCES]),
        label_gemma4=pl.Series([row[8] for row in SENTENCES]),
        text_issue=pl.when(source="website").then(pl.lit("gambling")),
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
        document = pl.DataFrame(
            {"document_id": [wiki], "language": ["fr"], "project": [wiki], "revision_id": [7 + n]}
        )
        if wiki == "wikipedia":  # the two tables of articles do not have the same columns
            document = document.with_columns(thumbnail_url=None, license=pl.lit("CC BY-SA 4.0"))
        _write(root, f"texts/{wiki}/documents/{ONE}", document)
        _write(
            root, f"texts/{wiki}/sections/{ONE}", pl.DataFrame({"section_id": [wiki], "document_id": [wiki]})
        )
    # 4 is the libosmium area of way/2.
    links = pl.DataFrame({"polygon_id": ["a-latest:way:4"], "document_id": ["wikipedia"], "osm_id": [4]})
    _write(root, f"texts/osm/wiki_links/{ONE}", links)
    descriptions = pl.DataFrame(
        {"polygon_id": ["way/1"], "description_identity": ["d"], "sentences": [["A lake."]]}
    )
    _write(root, f"texts/osm/descriptions/{ONE}", descriptions)
    _write(root, f"texts/website/pages/{ONE}", pl.DataFrame({"url": ["https://a.org"]}))
    tagged = pl.DataFrame({"polygon_id": ["way/1"], "url": ["https://a.org"]})
    _write(root, f"texts/osm/website_links/{ONE}", tagged)
    fact = {"polygon_id": "way/1", "wikidata": "Q1", "property_id": "P31", "property": "instance of"}
    _write(root, f"polygons/wikidata/{ONE}", pl.DataFrame(fact | {"value_id": "Q2", "value": "farm"}))
    _write(root, issues.PAGES, pl.DataFrame({"url": ["https://a.org"], "text_issue": ["gambling"]}))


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
    # At least one model says yes to each of the five sentences.
    vectors = pl.DataFrame({"text_sha256": [sha256_text(row[5]) for row in SENTENCES], "region": "testland"})
    _write(root, f"embeddings/{ONE}", vectors)
    counts = agreement.agreement(data.lazy())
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


def test_a_text_needs_a_vector_when_one_model_says_yes_and_none_when_both_say_no(release):
    [only_gemma] = [row for row in SENTENCES if row[7:] == ("no", "yes")]
    assert _found(release, "every relevant text").is_empty()
    decisions = pl.read_parquet(release / GEMMA)
    said_no = pl.when(pl.col("id") == only_gemma[0]).then(pl.lit("no")).otherwise("decision")
    _write(release, GEMMA, decisions.with_columns(decision=said_no))
    found = _found(release, "every relevant text")
    assert found["text_sha256"].to_list() == [sha256_text(only_gemma[5])]


def test_the_labels_are_counted_per_source_and_language(release):
    counted = crosscheck._said(release).sort("source")
    names = ["source", "language", "sentences", "landuse", "gemma", "lfm_failed", "gemma_failed"]
    assert counted.select(names).rows() == [
        ("osm_description", "eng_Latn", 1, 1, 0, 0, 1),
        ("website", "eng_Latn", 2, 1, 2, 0, 0),
        ("wikipedia", "fra_Latn", 1, 0, 1, 1, 0),
        ("wikivoyage", "xxx_Latn", 1, 1, 0, 0, 0),
    ]


def test_the_shares_of_a_source_are_of_its_own_sentences(release):
    counted = crosscheck._by_source(release)
    shares = {row["source"]: row for row in counted.iter_rows(named=True)}
    assert (shares["website"]["landuse"], shares["website"]["gemma"]) == (0.5, 1.0)
    assert (shares["total"]["sentences"], shares["total"]["landuse"]) == (5, 0.6)
    assert (shares["total"]["lfm_failed"], shares["total"]["gemma_failed"]) == (0.2, 0.2)


def test_the_benchmark_s_answers_are_counted_by_what_they_say_and_what_is_true(release):
    cases = {("yes", "yes"): 1, ("yes", "no"): 2, ("no", "no"): 3, ("no", "yes"): 4, (None, "yes"): 5}
    rows = [case for case, times in cases.items() for _ in range(times)]
    keys = {"language": ["en"] * len(rows), "item_id": [str(n) for n in range(len(rows))]}
    folder = crosscheck.BENCHMARK
    _write(release, f"{folder}/items.parquet", pl.DataFrame({**keys, "label": [truth for _, truth in rows]}))
    said = pl.DataFrame({"run": ["m"] * len(rows), **keys, "predicted": [answer for answer, _ in rows]})
    _write(release, f"{folder}/predictions.parquet", said)
    counts = {"true_positive": 1, "false_positive": 2, "true_negative": 3, "false_negative": 4, "unparsed": 5}
    scores = {"run": ["m"], "language": ["en"], **{name: [n] for name, n in counts.items()}, "n_items": [15]}
    _write(release, f"{folder}/scores.parquet", pl.DataFrame(scores))
    assert crosscheck.benchmark_broken(release).is_empty()


@pytest.mark.parametrize(
    "spoiled",
    [
        {"max_eunis_share_code": None},  # shares and codes, but no class
        {"eunis_shares": None, "max_eunis_share_code": None, "unlabelled_reason": "nodata"},
        {"eunis_code": None, "max_eunis_share_code": None, "unlabelled_reason": "nodata"},
        {"eunis_code": None, "eunis_shares": None, "max_eunis_share_code": None},  # no reason
        {"eunis_code": None},  # a class, but no codes
        {"eunis_code": [], "eunis_shares": []},
    ],
)
def test_a_polygon_whose_label_does_not_hold_together_is_named_with_its_map(release, spoiled):
    labels = pl.read_parquet(release / EUNIS)
    first = pl.col("polygon_id") == "way/1"
    changed = {
        name: pl.when(first).then(pl.lit(value, labels.schema[name])).otherwise(name)
        for name, value in spoiled.items()
    }
    _write(release, EUNIS, labels.with_columns(**changed))
    found = crosscheck.habitats_broken(release)
    assert found.select("polygon_id", "found", "labels").rows() == [("way/1", "incoherent", "eunis")]


def test_a_direct_answer_is_as_good_as_a_reasoned_one_and_a_wrong_one_is_named_with_its_file(release):
    said = pl.read_parquet(release / LFM)
    _write(release, LFM, said.with_columns(answer=pl.col("answer").replace("reasoned", "direct")))
    assert crosscheck.decisions_broken(release).is_empty()
    _write(release, LFM, said.with_columns(answer=pl.lit(None, pl.String)))
    found = crosscheck.decisions_broken(release)
    assert (len(found), found["file"].unique().to_list()) == (4, [LFM])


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
    ("every sentence has one decision", WEB, _first("label_lfm25", "failed")),
    ("every sentence has one decision", WEB, _first("label_gemma4", "no")),
    ("every sentence of a suspect", WEB, _first("text_issue", None)),
    ("every sentence of a suspect", WEB, _first("text_issue", "spam")),
    ("every sentence of a suspect", issues.PAGES, _lose),
    ("every sentence of a suspect", issues.PAGES, _first("url", "https://b.org")),
    ("every decision has", LFM, _first("decision", "maybe")),
    ("every decision has", LFM, _first("failure", "truncated")),
    ("every decision has", LFM, lambda rows: _first("answer", None)(_first("decision", "maybe")(rows))),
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
    ("every sentence has the English", WEB, _first("text_en", None)),
    ("every sentence has the English", FRENCH, _first("text_en", None)),
    ("every sentence has the English", FRENCH, _first("translation_language", None)),
    ("every sentence has the English", VOYAGE, _first("translation_flags", ["repeats"])),
    ("every sentence has the English", VOYAGE, _first("translation", "guessed")),
    ("the Explorer's sentences", "explorer/sentences.parquet", _more("lat", 1e-5)),
    ("the Explorer's counts", "explorer/breakdown.parquet", _more("relevant", 1)),
    ("every relevant text", f"embeddings/{ONE}", _lose),
    ("every vector has the region", f"embeddings/{ONE}", _first("region", "several")),
    ("every vector has the region", f"embeddings/{ONE}", _first("region", None)),
    ("the relevance benchmark's", f"{crosscheck.BENCHMARK}/predictions.parquet", _first("predicted", "no")),
    ("agreement.json and", WEB, _first("label_gemma4", "no")),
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


@pytest.mark.parametrize(
    ("table", "column", "value", "missing"),
    [
        ("website_links", "url", "https://b.org", "place of a page"),
        ("website_links", "polygon_id", "way/404", "polygon"),
        ("descriptions", "polygon_id", "way/404", "polygon"),
    ],
)
def test_a_page_or_a_description_without_its_place_is_named(release, table, column, value, missing):
    file = f"texts/osm/{table}/{ONE}"
    _write(release, file, _first(column, value)(pl.read_parquet(release / file)))
    assert _found(release, "every web page and description")["missing"].to_list() == [missing]


@pytest.mark.parametrize(("column", "value"), [("polygon_id", "way/404"), ("property", None)])
def test_a_fact_without_its_polygon_or_its_name_is_named(release, column, value):
    file = f"polygons/wikidata/{ONE}"
    _write(release, file, _first(column, value)(pl.read_parquet(release / file)))
    assert _found(release, "every fact of Wikidata")[column].to_list() == [value]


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
    monkeypatch.setattr(hub, "revision_of", lambda repo, ref: f"{repo}@{ref}")
    monkeypatch.setattr(hub, "snapshot", lambda *args: asked.append(args))
    command = ["crosscheck", "--folder", str(release), "--revision", "v5.3"]
    assert CliRunner().invoke(cli.app, command).exit_code == 0
    [(repo, revision, folder, patterns)] = asked
    assert (repo, revision, folder) == (REPO, f"{REPO}@v5.3", release)
    assert {"README.md", crosscheck.DATA} <= set(patterns)
    assert crosscheck.EMBEDDINGS not in patterns
    CliRunner().invoke(cli.app, [*command, "--embeddings"])
    assert crosscheck.EMBEDDINGS in asked[1][3]
    (release / "README.md").write_text("")
    assert CliRunner().invoke(cli.app, command).exit_code == 1


def test_a_wrong_sentence_is_named_with_its_folder_and_a_wrong_decision_with_its_file(release):
    _write(release, WEB, _first("license", None)(pl.read_parquet(release / WEB)))
    assert crosscheck.folders_broken(release).select("id", "folder").rows() == [("w0", "website/eng_Latn")]
    _write(release, GEMMA, _lose(pl.read_parquet(release / GEMMA)))
    assert crosscheck.labels_broken(release).select("id", "found", "file").rows() == [("w0", "here", GEMMA)]


@pytest.mark.parametrize(
    "count", ["true_positive", "false_positive", "true_negative", "false_negative", "unparsed", "n_items"]
)
def test_each_count_of_the_benchmark_is_checked(release, count):
    file = f"{crosscheck.BENCHMARK}/scores.parquet"
    _write(release, file, _more(count, 1)(pl.read_parquet(release / file)))
    assert crosscheck.benchmark_broken(release).height == 1


def test_a_box_a_little_too_small_is_wrong_and_one_that_differs_by_a_rounding_is_not(release):
    file = release / stac.PATH
    said = json.loads(file.read_text())
    [box] = said["extent"]["spatial"]["bbox"]
    for change, wrong in ((1e-8, 0), (5e-6, 1)):
        said["extent"]["spatial"]["bbox"] = [[box[0] + change, *box[1:]]]
        file.write_text(json.dumps(said))
        assert crosscheck.summaries_broken(release).height == wrong
