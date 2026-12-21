"""Fold the benchmark folder's old ``reports/`` into the files beside them (issue #524).

The folder held three tables (``items``, ``runs``, ``predictions``) and 18 report files. The fold keeps the
tables and moves every report value into a kept file:

* ``leaderboard.csv`` into ``runs.parquet``: its intervals, McNemar test and telemetry become columns. Its
  metrics are the ``metrics`` of each run, rounded to 4 decimals, so they are not copied.
* ``aggregates.csv``, the runtime table of ``results-and-methodology.md`` and ``scoring_summary.csv`` into
  ``results.csv``, one row per run.
* ``threshold_sweep.csv`` becomes ``thresholds.csv``, and the two figures move to ``plots/``.
* The manifest and audit of the two runs published apart become one JSON each in ``audits/``.

:func:`lost` then compares the old folder with the new one and names every value no kept file holds. The
CSVs of a run folder must be rows of the main CSVs, and a dropped file must have its SHA-256 recorded in a
kept one. Every number of the two Markdown reports must appear in a kept file (the README carries their
text), which is a looser check: a short number may be found elsewhere.
"""

import csv
import hashlib
import io
import json
import re
import shutil
from collections.abc import Iterable, Mapping
from itertools import dropwhile, takewhile
from operator import methodcaller
from pathlib import Path
from typing import cast

import polars as pl

REPORTS = "reports"
TABLES = ("items.parquet", "predictions.parquet")
PLOTS = {"pareto-frontier.png": "plots/pareto.png", "v3-world-distribution.png": "plots/items-map.png"}
RESULTS_SOURCES = ("aggregates.csv", "scoring_summary.csv")
METHODS = "results-and-methodology.md"
STATUS = "SNAPSHOT_STATUS.md"
RUNTIME_SECTION = "## Runtime performance"
# Each audit file: its parts, and the old file (under reports/) each part is read from.
Audits = Mapping[str, Mapping[str, str]]
AUDITS: Audits = {
    "gliclass-ultra.json": {
        "run_manifest": "gliclass-ultra-20261013-v1/run-manifest.json",
        "token_length_audit": "gliclass-ultra-20261013-v1/token-length-audit.json",
    },
    "d1-3b.json": {
        "run_manifest": "liquidai-d1-3b-20261013T1022Z/run-manifest.json",
        "tie_audit": "liquidai-d1-3b-20261013T1022Z/tie-audit.json",
    },
}
ROUNDING = 5e-5 + 1e-9  # a leaderboard metric is its run's metric rounded to 4 decimals
NUMBER = re.compile(r"\d[\d.,]*\d|\d")


def names(runs: pl.DataFrame) -> pl.DataFrame:
    """Each run and its name in the reports: the run with ``/`` for its first ``__``, else its model."""
    name = (
        pl.when(pl.col("run").str.contains("__", literal=True))
        .then(pl.col("run").str.replace("__", "/", literal=True))
        .otherwise(pl.col("model_id"))
    )
    return runs.select("run", name=name).unique(maintain_order=True)


def _keyed(runs: pl.DataFrame) -> pl.DataFrame:
    return runs.join(names(runs), on="run", maintain_order="left")


def runs(runs: pl.DataFrame, leaderboard: pl.DataFrame) -> pl.DataFrame:
    """``runs`` with the leaderboard's columns other than its rounded metrics, its intervals as lists."""
    added = [
        c for c in leaderboard.columns if c not in {"model_id", "language", *runs["metrics"].struct.fields}
    ]
    rows = leaderboard.select("model_id", "language", *added).with_columns(
        pl.col("^.*_ci95$").str.json_decode(pl.List(pl.Float64))
    )
    orphans = rows.join(
        _keyed(runs), left_on=["model_id", "language"], right_on=["name", "language"], how="anti"
    )
    if orphans.height:
        raise ValueError(f"no run for {orphans.height} leaderboard rows")
    joined = _keyed(runs).join(
        rows.rename({"model_id": "name"}), on=["name", "language"], how="left", maintain_order="left"
    )
    return joined.select(*runs.columns, *added)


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


def results(
    aggregates: pl.DataFrame, runtime: pl.DataFrame, scoring: pl.DataFrame, names: pl.DataFrame
) -> pl.DataFrame:
    """One row per run: its aggregates, then its runtime and best thresholds where it has them."""
    named = aggregates.join(names, left_on="model_id", right_on="name", how="left", maintain_order="left")
    unnamed = named.filter(pl.col("run").is_null())["model_id"].to_list()
    if unnamed:
        raise ValueError(f"no run named {', '.join(unnamed)}")
    out = named.select("run", *aggregates.columns)
    for extra in (runtime, scoring):
        new = [c for c in extra.columns if c not in out.columns]
        out = out.join(extra.select("model_id", *new), on="model_id", how="left", maintain_order="left")
    return out


def _json(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text()))  # every file read here is an object


def _copy(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def fold(old: Path, new: Path, audits: Audits = AUDITS) -> list[Path]:
    """Write the folded folder ``new`` from the old one, all but its README, and return the files written."""
    reports = old / REPORTS
    new.mkdir(parents=True, exist_ok=True)
    written = [_copy(old / name, new / name) for name in TABLES]
    written += [_copy(reports / name, new / target) for name, target in PLOTS.items()]
    written.append(_copy(reports / "threshold_sweep.csv", new / "thresholds.csv"))
    old_runs = pl.read_parquet(old / "runs.parquet")
    runs(old_runs, _csv(reports / "leaderboard.csv")).write_parquet(new / "runs.parquet")
    rows = results(
        _csv(reports / "aggregates.csv"),
        runtime_table((reports / METHODS).read_text()),
        _csv(reports / "scoring_summary.csv"),
        names(old_runs),
    )
    rows.write_csv(new / "results.csv")
    written += [new / "runs.parquet", new / "results.csv"]
    (new / "audits").mkdir(exist_ok=True)
    for name, parts in audits.items():
        merged = {part: _json(reports / source) for part, source in parts.items()}
        path = new / "audits" / name
        path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n")
        written.append(path)
    return written


def _csv(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=None)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _same(column: str, dtype: pl.DataType, metrics: set[str]) -> pl.Expr:
    """Whether a leaderboard column equals its folded copy: a metric up to rounding, an interval as a list."""
    old, kept = pl.col(column), pl.col(f"{column}_new")
    if column.endswith("_ci95"):
        return old.str.json_decode(pl.List(pl.Float64)).eq_missing(kept)
    if column in metrics and dtype.is_float():
        return (old - kept).abs() <= ROUNDING
    return old.eq_missing(kept)


def _leaderboard_problems(leaderboard: pl.DataFrame, new_runs: pl.DataFrame) -> list[str]:
    metrics = set(new_runs["metrics"].struct.fields)
    folded = _keyed(new_runs).unnest("metrics").rename(lambda c: f"{c}_new")
    pairs = leaderboard.join(
        folded, left_on=["model_id", "language"], right_on=["name_new", "language_new"], how="left"
    )
    checks = {c: _same(c, leaderboard.schema[c], metrics).all() for c in leaderboard.columns[2:]}
    same = pairs.select(**checks).row(0, named=True)
    return [f"leaderboard.csv: {column} differs" for column, ok in same.items() if not ok]


def _columns_problems(name: str, source: pl.DataFrame, kept: pl.DataFrame) -> list[str]:
    pairs = source.join(kept, on="model_id", how="left", suffix="_kept")
    differ = [c for c in source.columns[1:] if not pairs[c].equals(pairs[f"{c}_kept"])]
    return [f"{name}: {c} differs" for c in differ]


def _missing_rows(path: Path, main: Path) -> int:
    """How many rows of the CSV ``path`` the CSV ``main`` lacks, compared as text.

    As text: a small file's empty column reads as text, the main file's as numbers.
    """
    rows, kept = (pl.read_csv(p, infer_schema_length=0) for p in (path, main))
    return rows.join(kept.select(rows.columns), on=rows.columns, how="anti", nulls_equal=True).height


def _kept_text(new: Path) -> str:
    texts = [p.read_text() for p in sorted(new.rglob("*")) if p.suffix in {".md", ".csv", ".json"}]
    return "\n".join([*texts, str(pl.read_parquet(new / "runs.parquet").to_dicts())])


def _copies_problems(old: Path, new: Path) -> list[str]:
    reports = old / REPORTS
    pairs = [(old / name, new / name) for name in TABLES]
    pairs += [(reports / name, new / target) for name, target in PLOTS.items()]
    return [f"{source.name} changed" for source, target in pairs if _sha(source) != _sha(target)]


def _results_problems(reports: Path, new: Path) -> list[str]:
    kept = _csv(new / "results.csv")
    sources = {METHODS: runtime_table((reports / METHODS).read_text())}
    sources |= {name: _csv(reports / name) for name in RESULTS_SOURCES}
    problems = [p for name, source in sources.items() for p in _columns_problems(name, source, kept)]
    same = _csv(reports / "threshold_sweep.csv").equals(_csv(new / "thresholds.csv"))
    return problems + ([] if same else ["threshold_sweep.csv differs"])


def _audits_problems(reports: Path, new: Path, audits: Audits) -> list[str]:
    merged = {(name, part): source for name, parts in audits.items() for part, source in parts.items()}
    return [
        f"{source} differs"
        for (name, part), source in merged.items()
        if _json(new / "audits" / name)[part] != _json(reports / source)
    ]


def _dropped(reports: Path, audits: Audits) -> list[Path]:
    """The files of the run folders that no audit file carries."""
    audited = {source for parts in audits.values() for source in parts.values()}
    return [p for p in sorted(reports.glob("*/*")) if p.relative_to(reports).as_posix() not in audited]


def _copied_csvs_problems(reports: Path, dropped: list[Path]) -> list[str]:
    """A run folder's file named like a main report must be rows of it."""
    missing = {p: _missing_rows(p, reports / p.name) for p in dropped if (reports / p.name).exists()}
    return [f"{p.relative_to(reports)}: {n} rows not in {p.name}" for p, n in missing.items() if n]


def _unhashed_problems(reports: Path, dropped: list[Path], text: str) -> list[str]:
    """Any other dropped file must have its SHA-256 in a kept file."""
    others = [p for p in dropped if not (reports / p.name).exists()]
    return [
        f"{p.relative_to(reports)}: its SHA-256 is in no kept file" for p in others if _sha(p) not in text
    ]


def _markdown_problems(reports: Path, text: str) -> list[str]:
    numbers = {
        (name, n): None for name in (METHODS, STATUS) for n in NUMBER.findall((reports / name).read_text())
    }
    return [f"{name}: {number} not kept" for name, number in numbers if number not in text]


def lost(old: Path, new: Path, audits: Audits = AUDITS) -> list[str]:
    """Every value of the old folder that the new one does not hold; empty when the fold lost nothing."""
    reports = old / REPORTS
    text, dropped = _kept_text(new), _dropped(reports, audits)
    return [
        *_copies_problems(old, new),
        *_leaderboard_problems(_csv(reports / "leaderboard.csv"), pl.read_parquet(new / "runs.parquet")),
        *_results_problems(reports, new),
        *_audits_problems(reports, new, audits),
        *_copied_csvs_problems(reports, dropped),
        *_unhashed_problems(reports, dropped, text),
        *_markdown_problems(reports, text),
    ]
