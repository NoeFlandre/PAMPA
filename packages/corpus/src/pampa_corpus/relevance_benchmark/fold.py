"""Fold the benchmark folder of Corpus v5.2 into four Parquet tables, one per level (issue #524).

The v5.2 folder held three tables and 18 report files, with JSON text columns and many repeated values. The
fold writes one table per level, every column typed:

* ``items.parquet``: the gold set, unchanged.
* ``predictions.parquet``: one row per run and item. ``expected`` left (it is the item's ``label``), and the
  ``extra`` JSON became columns.
* ``runs.parquet``: one row per run. Its model and settings (the keys of the old ``metadata`` JSON that hold
  one value per run), the aggregates of ``reports/aggregates.csv``, the runtime totals of
  ``reports/results-and-methodology.md``, and for a scoring model its best thresholds
  (``reports/scoring_summary.csv``) and its whole threshold sweep (``reports/threshold_sweep.csv``) as a
  list column.
* ``scores.parquet``: one row per run and language. The old ``metrics`` struct as columns, the intervals,
  McNemar test and telemetry of ``reports/leaderboard.csv``, and the other keys of the old JSON columns.

A run is named as the reports name it (``LiquidAI/LFM2.5-2.6B+DSpark-throughput-b16``), not by its file name
(``LiquidAI__LFM2.5-2.6B+DSpark-throughput-b16``). Every value is copied as stored, never recomputed. Where
the leaderboard rounds a value that the JSON holds in full (durations, throughput), the full value is kept.

:func:`lost` then compares the old folder with the new one and names every value that no kept file holds.
Every number of the two Markdown reports must appear in a kept file (the README carries their text), which
is a looser check: a short number may be found elsewhere. The CSVs of the two run folders must be rows of
the main CSVs. Their manifests and audits stay at tag v5.2, and the README states what they found.
"""

import csv
import hashlib
import io
import json
import re
import shutil
from collections.abc import Iterable
from itertools import dropwhile, takewhile
from operator import methodcaller
from pathlib import Path

import polars as pl

REPORTS = "reports"
PLOT = ("pareto-frontier.png", "plots/pareto.png")
METHODS = "results-and-methodology.md"
STATUS = "SNAPSHOT_STATUS.md"
RUNTIME_SECTION = "## Runtime performance"
# The keys of the old metadata JSON that hold one value per run, in their order in runs.parquet.
SETTINGS = [
    "model_revision", "decoding", "decision_rule", "prompt_sha256", "max_new_tokens", "seed", "batch_size",
    "sequence_length", "quantization", "runtime", "generation_mode", "package_version", "speculative",
    "draft_model_id", "draft_model_revision",
]  # fmt: skip
# Old columns a kept column already holds, and that kept column.
SAME = {"metadata.language": "language", "metadata.model_id": "model_id", "speed.n_items": "n_items"}
DROPPED = ("path", "metadata.run_id", "metadata.inference")  # file name, run name, and what decoding says
EXTRA = pl.Struct(
    {
        "generated_tokens": pl.Int64,
        "latency_seconds": pl.Float64,
        "parse_mode": pl.String,
        "accepted_drafts": pl.Int64,
        "proposed_drafts": pl.Int64,
        "verify_steps": pl.Int64,
        "label_scores": pl.Struct({"no": pl.Float64, "yes": pl.Float64}),
    }
)
METRIC_ROUNDING = 5e-5 + 1e-9  # a leaderboard metric is the run's metric rounded to 4 decimals
TELEMETRY_ROUNDING = 5e-3 + 1e-9  # and its durations and throughputs, to 2
COMPRESSION = 9  # zstd level: predictions.parquet is 64 MB (78 MB at v5.2) and writes in about 3 seconds
NUMBER = re.compile(r"\d[\d.,]*\d|\d")


def names(runs: pl.DataFrame) -> pl.DataFrame:
    """Each old run id and its name in the reports: the id with ``/`` for its first ``__``, else its model."""
    name = (
        pl.when(pl.col("run").str.contains("__", literal=True))
        .then(pl.col("run").str.replace("__", "/", literal=True))
        .otherwise(pl.col("model_id"))
    )
    return runs.select("run", name=name).unique(maintain_order=True)


def _json_columns(texts: pl.Series, prefix: str) -> pl.DataFrame:
    rows = [json.loads(text) if text else {} for text in texts]
    return pl.from_dicts(rows, infer_schema_length=None).rename(lambda c: f"{prefix}.{c}")


def wide(runs: pl.DataFrame) -> pl.DataFrame:
    """The old runs table with each run's name, and its metrics, metadata and speed as columns."""
    metrics = runs.select(pl.col("metrics").struct.unnest()).unnest("confusion")
    named = runs.join(names(runs), on="run", maintain_order="left").select(
        "name", "run", "language", "model_id", "path"
    )
    parts = [
        named,
        metrics,
        _json_columns(runs["metadata"], "metadata"),
        _json_columns(runs["speed"], "speed"),
    ]
    return pl.concat(parts, how="horizontal")


def _leaderboard(leaderboard: pl.DataFrame, metrics: Iterable[str]) -> pl.DataFrame:
    """The leaderboard without its rounded metrics, its intervals as lists, a row keyed by run name."""
    added = [c for c in leaderboard.columns if c not in {"model_id", "language", *metrics}]
    rows = leaderboard.select(pl.col("model_id").alias("name"), "language", *added)
    return rows.with_columns(pl.col("^.*_ci95$").str.json_decode(pl.List(pl.Float64)))


def _full_first(column: str, columns: list[str]) -> pl.Expr:
    """A leaderboard column with the JSON's unrounded value where the JSON has one."""
    sources = [s for s in (f"metadata.{column}", f"speed.{column}") if s in columns]
    return pl.coalesce(*sources, column).alias(column)


def per_language(old_runs: pl.DataFrame, leaderboard: pl.DataFrame) -> pl.DataFrame:
    """One row per run and language, with every value of the old runs table and of the leaderboard."""
    table = wide(old_runs)
    rows = _leaderboard(leaderboard, old_runs["metrics"].struct.fields)
    orphans = rows.join(table, on=["name", "language"], how="anti")
    if orphans.height:
        raise ValueError(f"no run for {orphans.height} leaderboard rows")
    joined = table.join(rows, on=["name", "language"], how="left", maintain_order="left")
    joined = joined.with_columns(_full_first(c, joined.columns) for c in rows.columns[2:])
    return _unprefixed(joined.drop("path"))


def _unprefixed(table: pl.DataFrame) -> pl.DataFrame:
    """The JSON keys without their prefix, dropped where a column of that name already holds them."""
    keys = {c: c.split(".", 1)[1] for c in table.columns if c.startswith(("metadata.", "speed."))}
    renamed = {c: key for c, key in keys.items() if key not in table.columns}
    return table.drop(keys.keys() - renamed.keys()).rename(renamed)


def _table(lines: Iterable[str]) -> list[list[str]]:
    """The cells of the first Markdown table of ``lines``, without its separator row."""
    is_row = methodcaller("startswith", "|")
    table = takewhile(is_row, dropwhile(lambda line: not is_row(line), lines))
    rows = ([cell.strip() for cell in line.strip().strip("|").split("|")] for line in table)
    return [cells for cells in rows if not set("".join(cells)) <= set("-:")]


def runtime_table(markdown: str) -> pl.DataFrame:
    """The first table under the methods' runtime heading, typed as a CSV reader would type it."""
    rows = _table(markdown.split(RUNTIME_SECTION, 1)[1].splitlines())
    text = io.StringIO()
    csv.writer(text).writerows(rows)
    return pl.read_csv(io.StringIO(text.getvalue()), infer_schema_length=None)


def _settings(per_language: pl.DataFrame) -> pl.DataFrame:
    """Each run's model and settings, refused if one varies within a run."""
    settings = [c for c in SETTINGS if c in per_language.columns]
    varying = _varying(per_language, settings)
    if varying:
        raise ValueError(f"settings that vary within a run: {', '.join(varying)}")
    return per_language.group_by("name", maintain_order=True).agg(pl.col("model_id", *settings).first())


def _varying(per_language: pl.DataFrame, settings: list[str]) -> list[str]:
    counts = per_language.group_by("name").agg(pl.col(settings).n_unique()).drop("name")
    return [c for c in settings if counts[c].max() != 1]


def _sweeps(sweep: pl.DataFrame) -> pl.DataFrame:
    """Each scoring model's threshold sweep as one list of rows."""
    metrics = pl.struct(pl.exclude("model_id", "language_count", "n_items_total"))
    return sweep.group_by("model_id", maintain_order=True).agg(thresholds=metrics)


def runs(
    per_language: pl.DataFrame,
    aggregates: pl.DataFrame,
    runtime: pl.DataFrame,
    scoring: pl.DataFrame,
    sweep: pl.DataFrame,
) -> pl.DataFrame:
    """One row per run: model and settings, aggregates, runtime totals, then a scoring model's thresholds."""
    out = aggregates.rename({"model_id": "name"}).join(
        _settings(per_language), on="name", how="left", maintain_order="left"
    )
    unnamed = out.filter(pl.col("model_id").is_null())["name"].to_list()
    if unnamed:
        raise ValueError(f"no run named {', '.join(unnamed)}")
    first = ["name", "model_id", *(c for c in SETTINGS if c in out.columns)]
    out = out.select(*first, pl.exclude(first))
    for extra in (runtime, scoring, _sweeps(sweep)):
        out = _add(out, extra)
    return out.rename({"name": "run"})


def _add(out: pl.DataFrame, extra: pl.DataFrame) -> pl.DataFrame:
    """``out`` with the columns of ``extra`` it lacks, joined on the run name."""
    new = [c for c in extra.columns if c not in out.columns]
    return out.join(extra.select(*new, name="model_id"), on="name", how="left", maintain_order="left")


def scores(per_language: pl.DataFrame) -> pl.DataFrame:
    """One row per run and language: what is not a setting of its run nor a dropped column."""
    run_level = ["run", "model_id", *SETTINGS, *(c.split(".", 1)[1] for c in DROPPED if "." in c)]
    out = per_language.drop(*(c for c in run_level if c in per_language.columns)).rename({"name": "run"})
    return out.select("run", "language", pl.exclude("run", "language"))


def predictions(predictions: pl.DataFrame, names: pl.DataFrame) -> pl.DataFrame:
    """The predictions keyed by run name, without ``expected``, with ``extra`` as columns."""
    extra = predictions.select(pl.col("extra").replace("{}", None).str.json_decode(EXTRA)).unnest("extra")
    scores = extra.select(
        score_yes=pl.col("label_scores").struct.field("yes"),
        score_no=pl.col("label_scores").struct.field("no"),
    )
    named = predictions.join(names, on="run", how="left", maintain_order="left")
    base = named.select(
        pl.col("name").alias("run"), "language", "item_id", "predicted", "raw_output", "truncated"
    )
    return pl.concat([base, extra.drop("label_scores"), scores], how="horizontal")


def _csv(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=None)


def _copy(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def fold(old: Path, new: Path) -> list[Path]:
    """Write the four tables and the plot of the folded folder ``new``, and return their paths."""
    reports = old / REPORTS
    new.mkdir(parents=True, exist_ok=True)
    old_runs = pl.read_parquet(old / "runs.parquet")
    rows = per_language(old_runs, _csv(reports / "leaderboard.csv"))
    methods = runtime_table((reports / METHODS).read_text())
    by_run = runs(
        rows,
        _csv(reports / "aggregates.csv"),
        methods,
        _csv(reports / "scoring_summary.csv"),
        _csv(reports / "threshold_sweep.csv"),
    )
    tables = {
        "runs.parquet": by_run,
        "scores.parquet": scores(rows),
        "predictions.parquet": predictions(pl.read_parquet(old / "predictions.parquet"), names(old_runs)),
    }
    for name, table in tables.items():
        table.write_parquet(new / name, compression_level=COMPRESSION)
    return [
        _copy(old / "items.parquet", new / "items.parquet"),
        _copy(reports / PLOT[0], new / PLOT[1]),
        *(new / n for n in tables),
    ]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _differs(name: str, old: pl.DataFrame, new: pl.DataFrame, columns: Iterable[str]) -> list[str]:
    """The columns where ``old`` and ``new``, rows in the same order, hold different values."""
    return [f"{name}: {c} differs" for c in columns if not old[c].equals(new[c], null_equal=True)]


def _predictions_problems(old: Path, new: Path) -> list[str]:
    items = pl.read_parquet(old / "items.parquet", columns=["item_id", "language", "label"])
    before = pl.read_parquet(old / "predictions.parquet")
    labels = before.join(items, on=["item_id", "language"], how="left", maintain_order="left")["label"]
    expected = (
        [] if before["expected"].equals(labels) else ["predictions.parquet: expected is not the item label"]
    )
    names_ = names(pl.read_parquet(old / "runs.parquet"))
    rebuilt = predictions(before, names_)
    after = pl.read_parquet(new / "predictions.parquet")
    columns = after.columns if after.columns == rebuilt.columns else []
    shape = [] if columns else ["predictions.parquet: columns differ"]
    return expected + shape + _differs("predictions.parquet", rebuilt, after, columns)


def _joined(new: Path) -> pl.DataFrame:
    """The new scores with their run's settings, one row per run and language."""
    by_run = pl.read_parquet(new / "runs.parquet")
    return pl.read_parquet(new / "scores.parquet").join(by_run, on="run", how="left", suffix=".run")


def _old_column(column: str) -> str:
    return SAME.get(column, column.split(".", 1)[-1])


def _runs_problems(old: Path, kept: pl.DataFrame) -> list[str]:
    """Every value of the old runs table, but its file names, run ids and inference kinds, is kept.

    A value the old table left empty may be filled in the new one, from the leaderboard or another row.
    """
    before = wide(pl.read_parquet(old / "runs.parquet"))
    after = before.select("name", "language").join(
        kept, left_on=["name", "language"], right_on=["run", "language"], how="left", maintain_order="left"
    )
    columns = [c for c in before.columns if c not in {"name", "run", "language", *DROPPED}]
    return [f"runs.parquet: {p}" for p in filter(None, (_run_problem(c, before[c], after) for c in columns))]


def _run_problem(column: str, old: pl.Series, after: pl.DataFrame) -> str | None:
    """Whether the kept table lacks the old column, or holds other values."""
    kept = _old_column(column)
    if kept not in after.columns:
        return f"{column} not kept"
    return None if _held(old, after[kept]) else f"{column} differs"


def _held(old: pl.Series, kept: pl.Series) -> bool:
    """Whether ``kept`` holds every value of ``old``. A value ``old`` left empty may be filled."""
    return bool((old.is_null() | old.eq_missing(kept)).all())


def _same_as_kept(column: str, dtype: pl.DataType, metrics: set[str]) -> pl.Expr:
    """Whether a leaderboard column equals its kept copy, up to the leaderboard's rounding."""
    old, kept = pl.col(column), pl.col(f"{column}.kept")
    if column.endswith("_ci95"):
        return old.str.json_decode(pl.List(pl.Float64)).eq_missing(kept)
    if dtype.is_float():
        close = (old - kept).abs() <= (METRIC_ROUNDING if column in metrics else TELEMETRY_ROUNDING)
        return old.is_null() | close.fill_null(value=False)
    return old.eq_missing(kept)


def _leaderboard_problems(reports: Path, kept: pl.DataFrame, metrics: set[str]) -> list[str]:
    leaderboard = _csv(reports / "leaderboard.csv")
    pairs = leaderboard.join(
        kept.rename(lambda c: f"{c}.kept"),
        left_on=["model_id", "language"],
        right_on=["run.kept", "language.kept"],
        how="left",
    )
    checks = {c: _same_as_kept(c, leaderboard.schema[c], metrics).all() for c in leaderboard.columns[2:]}
    same = pairs.select(**checks).row(0, named=True)
    return [f"leaderboard.csv: {column} differs" for column, ok in same.items() if not ok]


def _columns_problems(name: str, source: pl.DataFrame, by_run: pl.DataFrame) -> list[str]:
    pairs = source.join(
        by_run.rename(lambda c: f"{c}.kept"),
        left_on="model_id",
        right_on="run.kept",
        how="left",
        maintain_order="left",
    )
    return [
        f"{name}: {c} differs"
        for c in source.columns[1:]
        if not pairs[c].equals(pairs[f"{c}.kept"], null_equal=True)
    ]


def _sweep_problems(reports: Path, by_run: pl.DataFrame) -> list[str]:
    sweep = _csv(reports / "threshold_sweep.csv")
    kept = (
        by_run.select("run", "language_count", "n_items_total", "thresholds")
        .explode("thresholds")
        .drop_nulls("thresholds")
        .unnest("thresholds")
    )
    kept = kept.rename({"run": "model_id"}).select(sweep.columns)
    order = ["model_id", "threshold"]
    return [] if kept.sort(order).equals(sweep.sort(order)) else ["threshold_sweep.csv differs"]


def _results_problems(reports: Path, new: Path) -> list[str]:
    by_run = pl.read_parquet(new / "runs.parquet")
    sources = {METHODS: runtime_table((reports / METHODS).read_text())}
    sources |= {name: _csv(reports / name) for name in ("aggregates.csv", "scoring_summary.csv")}
    problems = [p for name, source in sources.items() for p in _columns_problems(name, source, by_run)]
    return problems + _sweep_problems(reports, by_run)


def _missing_rows(path: Path, main: Path) -> int:
    """How many rows of the CSV ``path`` the CSV ``main`` lacks, compared as text.

    As text: a small file's empty column reads as text, the main file's as numbers.
    """
    rows, kept = (pl.read_csv(p, infer_schema_length=0) for p in (path, main))
    return rows.join(kept.select(rows.columns), on=rows.columns, how="anti", nulls_equal=True).height


def _copies(reports: Path) -> list[Path]:
    """The files of the run folders named like a main report."""
    return [p for p in sorted(reports.glob("*/*")) if (reports / p.name).exists()]


def _copied_csvs_problems(reports: Path) -> list[str]:
    """A run folder's file named like a main report must be rows of it."""
    missing = [(p.relative_to(reports), p.name, _missing_rows(p, reports / p.name)) for p in _copies(reports)]
    return [f"{path}: {n} rows not in {name}" for path, name, n in missing if n]


def _kept_text(new: Path) -> str:
    tables = [str(pl.read_parquet(new / name).to_dicts()) for name in ("runs.parquet", "scores.parquet")]
    return "\n".join([(new / "README.md").read_text(), *tables])


def _markdown_problems(reports: Path, text: str) -> list[str]:
    return [f"{name}: {number} not kept" for name, number in _numbers(reports) if number not in text]


def _numbers(reports: Path) -> list[tuple[str, str]]:
    """Each number of the two Markdown reports, once, with the report it is in."""
    found = {
        (name, n): None for name in (METHODS, STATUS) for n in NUMBER.findall((reports / name).read_text())
    }
    return list(found)


def lost(old: Path, new: Path) -> list[str]:
    """Every value of the old folder that the new one does not hold: empty when the fold lost nothing."""
    reports = old / REPORTS
    kept = _joined(new)
    metrics = set(pl.read_parquet(old / "runs.parquet")["metrics"].struct.fields)
    copies = [
        ("items.parquet", old / "items.parquet", new / "items.parquet"),
        (PLOT[0], reports / PLOT[0], new / PLOT[1]),
    ]
    return [
        *(f"{name} changed" for name, a, b in copies if _sha(a) != _sha(b)),
        *_predictions_problems(old, new),
        *_runs_problems(old, kept),
        *_leaderboard_problems(reports, kept, metrics),
        *_results_problems(reports, new),
        *_copied_csvs_problems(reports),
        *_markdown_problems(reports, _kept_text(new)),
    ]
