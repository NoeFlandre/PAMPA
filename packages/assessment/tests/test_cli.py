"""Characterisation of the command line: jobs on Grid'5000 call these commands.

The golden files list every command with its options, defaults and handler, and
what ``finalize`` writes and the root card reads back. A change to either fails
here; an intended change regenerates them with
``GOLDEN_UPDATE=1 pytest tests/test_cli.py``.
"""

import json
from pathlib import Path
from types import FunctionType
from typing import Any

import polars as pl
import pytest
import typer
from typer.core import TyperCommand, TyperGroup, TyperOption
from typer.testing import CliRunner

from pampa_assessment import cli, settings
from pampa_assessment.cli import runs
from pampa_assessment.cli.hub_io import hub_token, uploads_of
from pampa_assessment.cli.runs import variant_of
from pampa_assessment.layout import KNN_DIR, LLM_LANGUAGES, LLM_METRICS, PLACES_DIR
from pampa_assessment.legend import load_legend
from pampa_assessment.pipeline import Generation, build_rows
from pampa_assessment.record import RunRecord
from pampa_assessment.scoring import Summary
from pampa_assessment.workqueue import result_name
from support import CONFIG, knn_results, make_order, place_results
from test_golden import check_golden


def _describe(command: object) -> dict[str, Any]:
    """Return each option of a command, and each subcommand's, as plain data."""
    if isinstance(command, TyperGroup):
        return {
            "commands": {name: {"help": sub.help, **_describe(sub)} for name, sub in command.commands.items()}
        }
    assert isinstance(command, TyperCommand)
    assert isinstance(command.callback, FunctionType)
    context = typer.Context(command)
    options = [param for param in command.params if isinstance(param, TyperOption)]
    described: dict[str, Any] = {
        option.name: {
            "flags": [*option.opts, *option.secondary_opts],
            "required": option.required,
            "default": str(option.default),
            "type": option.display_type(context),
            "metavar": option.metavar,
            "repeated": option.multiple,
            "help": option.help,
        }
        for option in options
        if option.name != "help"
    }
    assert len(options) == len(command.params)
    return {**described, "handler": command.callback.__name__}


def test_command_line_is_unchanged() -> None:
    text = json.dumps(_describe(typer.main.get_command(cli.app)), indent=1, sort_keys=True)
    check_golden("cli.json", text + "\n")


@pytest.mark.parametrize(
    "args",
    [
        ["no-such-command"],
        ["fetch"],  # --root is missing
        ["prepare", "--root", "r", "--round", "r", "--landuse", "maybe"],
        ["photo-root", "--prepared", "p", "--root", "r", "--captioner", "lfm3_vl"],  # no --legend
    ],
)
def test_usage_errors_exit_2(args: list[str]) -> None:
    assert CliRunner().invoke(cli.app, args).exit_code == 2


def test_every_command_is_listed_in_help() -> None:
    group = typer.main.get_command(cli.app)
    assert isinstance(group, TyperGroup)
    listed = CliRunner().invoke(cli.app, ["--help"]).output
    assert all(name in listed for name in group.commands)


def _root(tmp_path: Path, legend_table: pl.DataFrame, record: dict[str, Any]) -> Path:
    """Return a run root whose answers are collected and ready to finalize."""
    root = tmp_path / "root"
    (root / "results").mkdir(parents=True)
    # The card scores the first 1,000 answers: a hit, a truncated answer, a miss.
    answers = [
        Generation("FINAL: MA211", "stop"),
        Generation("x", "length"),
        Generation("nothing", "stop"),
    ]
    rows = build_rows(
        make_order(1000),
        answers * 333 + answers[:1],
        load_legend(legend_table),
        CONFIG,
        "t",
    )
    rows.write_parquet(root / "results" / result_name(0))
    rows.select("id", "text").write_parquet(root / "pool.parquet")
    make_order(1000).write_parquet(root / "order.parquet")
    legend_table.write_parquet(root / "legend.parquet")
    (root / "variant.json").write_text(json.dumps(record), encoding="utf-8")
    return root


@pytest.mark.parametrize(
    ("name", "record"),
    [
        ("landuse", {"landuse": "no", "round": "gemma4-e4b-p2fb4856"}),
        (
            "photo",
            {
                "landuse": "photos",
                "unit": "photo",
                "captioner": "lfm3_vl",
                "task": "worldcover",
                "folder": "worldcover/photos/lfm3_vl",
                "source_revision": "abcdef0123",
            },
        ),
    ],
)
def test_finalize_writes_the_card_the_root_card_reads(
    tmp_path: Path, legend_table: pl.DataFrame, name: str, record: dict[str, Any]
) -> None:
    root = _root(tmp_path, legend_table, record)
    result = CliRunner().invoke(cli.app, ["finalize", "--root", str(root)])
    assert result.exit_code == 0, result.output
    final = root / "final"
    check_golden(f"finalize_{name}.md", (final / "README.md").read_text())
    check_golden(f"finalize_{name}.json", (final / "summary.json").read_text())
    variant = variant_of(root)
    described = {key: value for key, value in vars(variant).items() if key not in {"metrics", "summary"}}
    check_golden(f"variant_{name}.txt", f"{described}\n{variant.prefix}\n")


def test_a_root_with_an_older_summary_reads_back_with_its_neighbours(
    tmp_path: Path, legend_table: pl.DataFrame
) -> None:
    root = _root(tmp_path, legend_table, {"landuse": "no", "round": "gemma4-e4b-p2fb4856"})
    assert CliRunner().invoke(cli.app, ["finalize", "--root", str(root)]).exit_code == 0
    written = root / "final" / "summary.json"
    record = json.loads(written.read_text())
    written.write_text(json.dumps({key: record[key] for key in ("landuse", "pool", "summary")}))
    knn, places = knn_results(), place_results()
    for folder, results in ((KNN_DIR, knn), (PLACES_DIR, places)):
        (root / folder).mkdir()
        results.metrics.write_parquet(root / folder / "metrics.parquet")
        (root / folder / "summary.json").write_text(json.dumps(results.summary))
    knn.regions.write_parquet(root / KNN_DIR / "regions.parquet")

    variant = variant_of(root)

    assert variant.metrics.equals(pl.read_parquet(root / "final" / LLM_METRICS))
    assert variant.summary == Summary(**record["summary"])
    assert variant.labelling_round == settings.DEFAULT_ROUND
    assert (variant.task, variant.unit, variant.captioner) == ("eunis", "sentence", "")
    assert variant.sentences == "original"
    assert variant.knn is not None
    assert variant.knn.metrics.equals(knn.metrics)
    assert variant.knn.regions.equals(knn.regions)
    assert variant.knn.summary == knn.summary
    assert variant.places is not None
    assert variant.places.metrics.equals(places.metrics)
    assert variant.places.summary == places.summary

    written.write_text(json.dumps({**record, "sentences": "matched"}))
    assert variant_of(root).sentences == "matched"


@pytest.mark.parametrize(("publish", "marker"), [(True, "PUBLISHED"), (False, "COLLECTED")])
def test_finish_scores_the_run_publishes_it_unless_held_and_marks_the_root(
    tmp_path: Path,
    legend_table: pl.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    publish: bool,
    marker: str,
) -> None:
    root = _root(tmp_path, legend_table, {"landuse": "no", "round": "gemma4-e4b-p2fb4856"})
    (root / KNN_DIR).mkdir()
    pl.DataFrame({"id": ["a"]}).write_parquet(root / KNN_DIR / "regions.parquet")
    commits: list[tuple[list[str], str]] = []

    def commit(ops: list[Any], message: str, *, pr: str | None) -> str:
        assert pr is None  # the run opens its own pull request
        commits.append(([op.path_in_repo for op in ops], message))
        return "https://hf.co/pr/1"

    monkeypatch.setattr(runs, "commit_to_hub", commit)

    runs.finish(root, publish=publish)

    # The metrics are the command's result: printed as they are, with no timestamp.
    metrics = f"{pl.read_parquet(root / 'final' / LLM_METRICS)}\n"
    printed = capsys.readouterr().out
    assert printed.startswith(metrics)
    assert ("https://hf.co/pr/1" in printed) is publish
    assert [path.name for path in root.iterdir() if path.name.isupper()] == [marker]
    if publish:
        ((paths, message),) = commits
        prefix = RunRecord.read(root).prefix
        assert message == RunRecord.read(root).commit_message
        assert all(path.startswith(prefix) for path in paths)
        assert f"{prefix}{KNN_DIR}/regions.parquet" in paths
    else:
        assert commits == []


def test_experiment_folders_are_the_ones_the_run_made(tmp_path: Path) -> None:
    (tmp_path / PLACES_DIR).mkdir()

    assert runs.experiment_folders(tmp_path) == [tmp_path / PLACES_DIR]


def test_an_experiment_is_read_only_when_it_has_metrics(tmp_path: Path) -> None:
    assert runs._read(tmp_path, lambda metrics, summary: (metrics, summary)) is None

    pl.DataFrame({"k": [1]}).write_parquet(tmp_path / "metrics.parquet")
    (tmp_path / "summary.json").write_text('{"test_cells": 3}', encoding="utf-8")

    read = runs._read(tmp_path, lambda metrics, summary: (metrics.height, summary))
    assert read == (1, {"test_cells": 3})


def test_languages_are_kept_by_hub_folder_for_the_roots_that_scored_them(tmp_path: Path) -> None:
    scored, unscored = tmp_path / "a", tmp_path / "b"
    for root, folder in (
        (scored, "eunis/sentences/translated/lfm25"),
        (unscored, "eunis/sentences/yes/lfm25"),
    ):
        (root / "final" / "llm").mkdir(parents=True)
        (root / "variant.json").write_text(json.dumps({"landuse": "yes", "folder": folder}), encoding="utf-8")
    pl.DataFrame({"language": ["fr"]}).write_parquet(scored / "final" / LLM_LANGUAGES)

    found = runs._languages_of([scored, unscored])

    assert list(found) == ["eunis/sentences/translated/lfm25"]
    assert found["eunis/sentences/translated/lfm25"]["language"].to_list() == ["fr"]


def test_uploads_are_placed_at_their_path_in_the_dataset(tmp_path: Path) -> None:
    path = tmp_path / "eunis" / "photos" / "gemma4" / "knn" / "metrics.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"table")

    (upload,) = uploads_of([path], tmp_path)

    assert upload.path_in_repo == "eunis/photos/gemma4/knn/metrics.parquet"


def test_the_entry_point_runs_the_app(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["pampa-assessment", "--help"])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0
    assert "Usage: pampa-assessment" in capsys.readouterr().out


def test_the_token_comes_from_the_environment_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_TOKEN", "from-env")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "missing"))
    assert hub_token() == "from-env"


def test_the_token_file_is_hf_token_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "token").write_text("from-file\n")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "token"))
    assert hub_token() == "from-file"


def test_the_token_file_defaults_to_the_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".hf_token").write_text("from-home\n")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert hub_token() == "from-home"
