"""The checks of a release, on a small one: all hold, and each one sees the mistake it is made for."""

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict
from fnmatch import fnmatch
from pathlib import Path

import polars as pl
import pytest
from pampa_common.hub import Hub
from typer.testing import CliRunner

from pampa_assessment import cli, settings
from pampa_assessment.answer.pipeline import Generation, build_rows
from pampa_assessment.cli import hub_io
from pampa_assessment.layout import GEO_DIR, GEO_PLACES_DIR
from pampa_assessment.legend import Legend
from pampa_assessment.neighbours.knn import build_sets, parent_cell, run_knn
from pampa_assessment.neighbours.location import SphereNearest, compare_pools, run_located, sphere_vectors
from pampa_assessment.neighbours.places import run_places
from pampa_assessment.publish import crosscheck
from pampa_assessment.publish.captioners import CAPTIONERS, captioner_scores
from pampa_assessment.publish.comparison.headline import held_out_texts, sample_sizes, text_takeaways
from pampa_assessment.publish.results import results
from pampa_assessment.publish.root_card import hub_variant
from pampa_assessment.publish.sources import SOURCE_SCORES, TEXT_SOURCES, scores_per_source
from pampa_assessment.score.balanced import BALANCED, balanced_scores, write_balanced
from pampa_assessment.score.held_out import held_out_scores, write_held_out
from pampa_assessment.score.scoring import score_prefixes, summarize
from pampa_assessment.score.sources import SOURCES
from support import CONFIG, cell, make_order

POOLS = ("eunis/sentences/yes/lfm25", "eunis/sentences/no/lfm25")
YES, NO = POOLS
TEXTS = 1_000  # the first count of texts a pool is scored at
ANSWERS = ["FINAL: MA211", "FINAL: URBAN", "no final line"]


def _write_pool(folder: Path, legend: Legend, landuse: str) -> None:
    """One pool as the Hub holds it: the model's answers, the neighbours' and the location's, with scores."""
    places = [("paris", "oslo", "rome")[i % 3] for i in range(TEXTS)]
    order = make_order(TEXTS).with_columns(
        cell=pl.Series([cell(place) for place in places]),
        gold_codes=pl.Series([[[1101], [0]][i % 2] for i in range(TEXTS)], dtype=pl.List(pl.Int64)),
    )
    shift = landuse == "yes"
    answers = [Generation(ANSWERS[(i + shift) % 3], "stop") for i in range(TEXTS)]
    rows = build_rows(order, answers, legend, CONFIG, created_at="t")
    sets = build_sets(
        order,
        sphere_vectors(order),
        legend=legend,
        area=frozenset({parent_cell(cell("rome"))}),
        by_text=False,
    )
    texts = run_knn(sets, legend=legend, nearest=SphereNearest())
    by_place = run_places(sets, legend=legend, nearest=SphereNearest())
    for name in ("llm", "knn", "knn_places"):
        (folder / name).mkdir(parents=True)
    tables = {
        "llm/predictions": rows,
        "llm/metrics": score_prefixes(rows, legend),
        "knn/predictions": texts.predictions,
        "knn/neighbours": texts.neighbours,
        "knn/metrics": texts.metrics,
        "knn/regions": sets.regions,
        "knn_places/predictions": by_place.predictions,
        "knn_places/metrics": by_place.metrics,
    }
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
    run_located(sets, legend, folder, places=True)
    write_held_out(folder, held_out_scores(rows, texts.predictions, legend))
    record = {
        "landuse": landuse,
        "labelling_round": settings.DEFAULT_ROUND,
        "model": CONFIG.model,
        "model_revision": CONFIG.model_revision,
        "source_revision": CONFIG.source_revision,
        "pool": TEXTS,
        "summary": asdict(summarize(rows)),
    }
    (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture(scope="module")
def published_release(tmp_path_factory: pytest.TempPathFactory, legend: Legend) -> Path:
    """Two pools of the root card, their results table and a card with their numbers."""
    root = tmp_path_factory.mktemp("release")
    for name in POOLS:
        _write_pool(root / name, legend, name.split("/")[2])
    compare_pools(root, POOLS, {"eunis": legend})
    pair = [pl.read_parquet(root / name / "llm/predictions.parquet") for name in (NO, YES)]
    for name, scores in zip((NO, YES), balanced_scores(*pair, legend), strict=True):
        write_balanced(root / name, scores)
    table = root / crosscheck.RESULTS
    table.parent.mkdir(parents=True, exist_ok=True)
    results(root, POOLS).write_parquet(table)
    for captioner, name in zip(CAPTIONERS, POOLS, strict=True):
        for method in ("llm", "knn"):
            photos = root / "eunis/photos" / captioner / method
            photos.mkdir(parents=True)
            shutil.copy(root / name / method / "predictions.parquet", photos)
    captioner_scores(root, {"eunis": legend}).write_parquet(root / crosscheck.CAPTIONER_SCORES)
    sources = [SOURCES[i // 3 % len(SOURCES)] for i in range(TEXTS)]
    pl.DataFrame({"id": [f"s{i}" for i in range(TEXTS)], "source": sources}).write_parquet(
        root / TEXT_SOURCES
    )
    scores_per_source(root, [YES], {"eunis": legend}).write_parquet(root / SOURCE_SCORES)
    pools = [hub_variant(root / name) for name in POOLS]
    lines = [held_out_texts(pools), sample_sizes(pools), text_takeaways(pools)]
    (root / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return root


@pytest.fixture
def release(published_release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the release that a test may break."""
    monkeypatch.setattr(crosscheck, "ROOT_POOLS", POOLS)
    return Path(shutil.copytree(published_release, tmp_path / "release"))


def _found(root: Path, legend: Legend, promise: str) -> pl.DataFrame:
    """The rows of the release that break ``promise``."""
    [check] = [check for check in crosscheck.checks({"eunis": legend}) if check.promise == promise]
    return check.broken(root)


def test_a_sound_release_keeps_every_promise(release: Path, legend: Legend) -> None:
    for check in crosscheck.checks({"eunis": legend}):
        assert all(any(release.glob(pattern)) for pattern in check.reads), check.promise
        assert check.broken(release).is_empty(), check.promise


def _first(column: str, value: pl.Expr) -> pl.Expr:
    """``value`` in ``column`` of the first row, the other rows as they are."""
    return pl.when(pl.int_range(pl.len()) == 0).then(value).otherwise(pl.col(column)).alias(column)


def _rewrite(path: Path, change: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
    change(pl.read_parquet(path)).write_parquet(path)


def test_a_polygon_that_was_two_places_and_a_place_of_two_polygons_are_sound(
    release: Path, legend: Legend
) -> None:
    """Places 0 and 1, of two sets of true classes, are one polygon. Place 2 has none."""
    folder = release / YES
    places = sorted(pl.read_parquet(folder / "knn_places/predictions.parquet")["id"].unique())[:3]
    one = pl.col("polygon_id").replace({places[1]: places[0]})
    _rewrite(folder / "llm/predictions.parquet", lambda rows: rows.with_columns(one))
    for method in ("knn_places", GEO_PLACES_DIR):
        _rewrite(
            folder / method / "predictions.parquet",
            lambda rows: rows.with_columns(pl.when(pl.col("id") != places[2]).then(one)),
        )
    assert _found(release, legend, "every method is scored against the same true classes").is_empty()


LISTS = pl.lit(["MA22"], dtype=pl.List(pl.String))
BREAKS: dict[str, tuple[str, Callable[[pl.DataFrame], pl.DataFrame]]] = {
    "every table keeps its data contract": (
        "llm/predictions.parquet",
        lambda rows: pl.concat([rows, rows.head(1)]),
    ),
    "true and predicted classes follow from the map codes and the raw answer": (
        "llm/predictions.parquet",
        lambda rows: rows.with_columns(_first("predicted", LISTS)),
    ),
    "every method is scored against the same true classes": (
        f"{GEO_PLACES_DIR}/predictions.parquet",
        lambda rows: rows.with_columns(_first("gold_identifiers", LISTS)),
    ),
    "the texts of the test regions, and only them, are answered at every k": (
        "knn/predictions.parquet",
        lambda rows: rows.slice(1),
    ),
    "neighbours are texts of the sample outside the test regions": (
        "knn/neighbours.parquet",
        lambda rows: rows.with_columns(_first("neighbours", pl.concat_list("id"))),
    ),
    "every score is the one its answers give": (
        f"{GEO_DIR}/metrics.parquet",
        lambda rows: rows.with_columns(_first("macro_f1_low", pl.col("macro_f1_low") + 0.01)),
    ),
    "the scores of each pair on shared cells are those its answers give": (
        BALANCED,
        lambda rows: rows.with_columns(pl.col("micro_f1") + 0.01),
    ),
    "the results table holds the scores of the pools": (
        "llm/metrics.parquet",
        lambda rows: rows.with_columns(pl.col("labels") + 1),
    ),
}


@pytest.mark.parametrize("promise", BREAKS)
@pytest.mark.parametrize("pool", POOLS)
def test_a_wrong_table_breaks_its_promise(release: Path, legend: Legend, promise: str, pool: str) -> None:
    file, spoil = BREAKS[promise]
    spoil(pl.read_parquet(release / pool / file)).write_parquet(release / pool / file)
    assert _found(release, legend, promise).height


def test_the_report_says_which_rows_break_a_promise(release: Path, legend: Legend) -> None:
    said = {}
    for promise, (file, spoil) in BREAKS.items():
        whole = pl.read_parquet(release / YES / file)
        spoil(whole).write_parquet(release / YES / file)
        said[promise] = _found(release, legend, promise)
        whole.write_parquet(release / YES / file)
    contract, classes, truth, split, neighbours, _, balanced, table = said.values()
    assert contract.rows() == [(f"{YES}/llm/predictions.parquet", "id: 1 repeated")]
    assert classes.to_dicts() == [
        {"folder": YES, "id": "s0", "column": "predicted", "published": "['MA22']", "again": "['URBAN']"}
    ]
    assert truth.select("folder", "id", "gold_identifiers", "method").rows() == [
        (YES, "way/101", "MA22", GEO_PLACES_DIR)
    ]
    assert split.rows() == [(YES, "s2", 1, "there", "knn")]
    assert neighbours.rows() == [(YES, "s2", "s2")]
    assert balanced.select("level", "score", "table").rows() == [("1", "micro_f1", f"{YES}/{BALANCED}")]
    assert table["found"].sort().to_list() == ["pools"] * 3 + ["table"] * 3


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [
        (SOURCE_SCORES, "micro_f1", pl.lit(0.123)),
        (TEXT_SOURCES, "source", pl.col("source").replace({"website": "wikipedia", "wikipedia": "website"})),
    ],
)
def test_a_wrong_score_or_source_breaks_the_scores_per_source(
    release: Path, legend: Legend, table: str, column: str, value: pl.Expr
) -> None:
    changed = pl.read_parquet(release / table)
    changed.with_columns(value.alias(column)).write_parquet(release / table)
    found = _found(release, legend, "the scores per source are those the answers give")
    assert found["table"].unique().to_list() == [SOURCE_SCORES]


def test_a_sound_release_reports_no_row_in_the_same_columns(release: Path, legend: Legend) -> None:
    columns = {
        "every table keeps its data contract": ["file", "problem"],
        "true and predicted classes follow from the map codes and the raw answer": [
            "folder", "id", "column", "published", "again",
        ],
        "each summary.json counts the model's answers": ["folder", "count", "published", "again"],
    }  # fmt: skip
    for promise, names in columns.items():
        assert _found(release, legend, promise).schema == dict.fromkeys(names, pl.String)


@pytest.mark.parametrize(
    ("column", "value", "again"),
    [
        ("gold_identifiers", LISTS, "['MA211']"),
        ("invalid", LISTS, "[]"),
        ("parse_error", pl.lit("unsure"), ""),
    ],
)
def test_every_class_column_is_read_again(
    release: Path, legend: Legend, column: str, value: pl.Expr, again: str
) -> None:
    file = release / NO / "llm/predictions.parquet"
    pl.read_parquet(file).with_columns(_first(column, value)).write_parquet(file)
    [row] = _found(release, legend, list(BREAKS)[1]).to_dicts()
    assert (row["folder"], row["id"], row["column"], row["again"]) == (NO, "s0", column, again)


def test_a_score_that_differs_by_a_rounding_is_the_same(release: Path, legend: Legend) -> None:
    file = release / YES / "knn/metrics.parquet"
    pl.read_parquet(file).with_columns(pl.col("micro_f1") + 1e-9).write_parquet(file)
    assert _found(release, legend, "every score is the one its answers give").is_empty()


def test_the_failed_scores_say_their_folder_table_and_both_values(release: Path, legend: Legend) -> None:
    file = release / NO / "llm/metrics.parquet"
    rows = pl.read_parquet(file)
    rows.with_columns(_first("baseline", pl.lit("MA2"))).write_parquet(file)
    [row] = _found(release, legend, "every score is the one its answers give").to_dicts()
    assert (row["folder"], row["table"], row["score"]) == (NO, "llm/metrics.parquet", "baseline")
    assert (row["published"], row["again"]) == ("MA2", rows["baseline"][0])


def test_a_wrong_score_of_the_captioners_is_found(release: Path, legend: Legend) -> None:
    file = release / crosscheck.CAPTIONER_SCORES
    wrong = pl.col("gap") + pl.when(method="llm", level=1, metric="micro_f1").then(0.01).otherwise(0)
    pl.read_parquet(file).with_columns(wrong).write_parquet(file)
    [row] = _found(
        release, legend, "the scores of the two captioners are those their answers give"
    ).to_dicts()
    assert (row["task"], row["method"], row["k"], row["score"]) == ("eunis", "llm", None, "gap")


def test_a_wrong_count_of_a_summary_is_found(release: Path, legend: Legend) -> None:
    file = release / YES / "summary.json"
    record = json.loads(file.read_text())
    record["summary"]["sentences"] += 1
    file.write_text(json.dumps(record))
    assert _found(release, legend, "each summary.json counts the model's answers").rows() == [
        (YES, "sentences", str(TEXTS + 1), str(TEXTS))
    ]


@pytest.mark.parametrize("line", range(3))  # the held-out texts, the sample, the finding
def test_a_number_the_card_does_not_give_is_found(release: Path, legend: Legend, line: int) -> None:
    card = release / "README.md"
    lines = card.read_text().splitlines()
    card.write_text("\n".join([*lines[:line], *lines[line + 1 :]]))
    assert _found(release, legend, "the root card's numbers are those of the pools").height == 1


def test_the_command_downloads_a_revision_and_fails_on_a_broken_promise(
    release: Path, legend: Legend, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    monkeypatch.setattr(hub_io, "load_legends", lambda _: {"eunis": legend})
    monkeypatch.setattr(Hub, "snapshot", lambda _, *args, **options: asked.append((args, options)))
    command = ["crosscheck", "--folder", str(release), "--revision", "refs/pr/7"]
    assert CliRunner().invoke(cli.app, command).exit_code == 0
    [((repo, patterns), options)] = asked
    assert repo == settings.RESULTS_DATASET
    assert {"README.md", "**/llm/predictions.parquet"} <= set(patterns)
    read = [path.relative_to(release).as_posix() for path in release.rglob("*.parquet")]
    left = [path for path in read if not any(fnmatch(path, pattern) for pattern in patterns)]
    assert left == []  # a check that reads a table asks for it
    assert options == {"revision": "refs/pr/7", "dest": release}
    (release / "README.md").write_text("")
    assert CliRunner().invoke(cli.app, command).exit_code == 1


def test_an_answer_cut_short_is_read_again_as_one(release: Path, legend: Legend) -> None:
    file = release / NO / "llm/predictions.parquet"
    pl.read_parquet(file).with_columns(_first("finish_reason", pl.lit("length"))).write_parquet(file)
    found = _found(release, legend, list(BREAKS)[1])
    assert set(found["id"]) == {"s0"}
    assert found.filter(pl.col("column") == "parse_error")["again"].to_list() == ["truncated"]


@pytest.mark.parametrize("kept", ["published", "again"])
def test_a_row_of_scores_that_only_one_side_has_is_found(release: Path, legend: Legend, kept: str) -> None:
    file = release / YES / "knn/metrics.parquet"
    rows = pl.read_parquet(file)
    more = pl.concat([rows, rows.head(1).with_columns(k=pl.lit(99, dtype=rows.schema["k"]))])
    (more if kept == "published" else rows.slice(1)).write_parquet(file)
    found = _found(release, legend, "every score is the one its answers give")
    k = "99" if kept == "published" else str(rows["k"][0])
    assert found.height
    assert set(found["k"]) == {k}
    assert found.drop_nulls(kept).height
    assert found["again" if kept == "published" else "published"].null_count() == found.height
