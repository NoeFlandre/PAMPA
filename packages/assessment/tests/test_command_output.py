"""What the commands write to standard output: timestamped progress, plain results.

A job's progress goes through ``pampa_common.log.say``, so OAR's ``.out`` shows when each step
ended; a command's result (a commit URL, a metrics table, the site JSON) stays plain, byte for byte.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pytest

from pampa_assessment import embedding, engine, settings, siteops, status
from pampa_assessment.cli import answering, neighbours, prepare, published

TIME = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"


def _progress(out: str, *lines: str) -> None:
    """Assert that ``out`` is exactly these lines, each led by a UTC timestamp."""
    assert re.fullmatch("".join(f"{TIME} {re.escape(line)}\n" for line in lines), out), out


def _stub(monkeypatch: pytest.MonkeyPatch, module: object, value: object, *names: str) -> None:
    for name in names:
        monkeypatch.setattr(module, name, lambda *_args, value=value, **_kwargs: value)


class _Frame:
    """A stand-in table of ``height`` rows: every method and column returns it, writes make empty files."""

    def __init__(self, height: int = 5) -> None:
        self.height = height

    def __getattr__(self, _name: str) -> Any:
        return lambda *_args, **_kwargs: self

    def __getitem__(self, _key: str) -> Any:
        return self

    def write_parquet(self, path: Path) -> None:
        path.touch()


def _polars(frame: _Frame) -> SimpleNamespace:
    return SimpleNamespace(concat=lambda *_args, **_kwargs: frame)


def _returns(value: object) -> Any:
    return lambda *_args, **_kwargs: value


# --- prepare: progress ------------------------------------------------------------------------------


def test_prepare_worldcover_reports_its_sizes_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = _Frame()
    monkeypatch.setattr(prepare, "pl", _polars(frame))
    _stub(
        monkeypatch,
        prepare,
        frame,
        "read_source",
        "landuse_ids",
        "source_files",
        "select_part",
        "select_sentences",
        "add_cells",
        "round_robin",
        "_worldcover_order",
        "worldcover_legend",
        "write_record",
    )

    prepare._prepare_worldcover(tmp_path, settings.DEFAULT_ROUND, parts=1, workers=1, oversample=1)

    _progress(capsys.readouterr().out, "pool 5, order 5")


def test_prepare_reports_its_sizes_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = _Frame(1_234)
    monkeypatch.setattr(prepare, "pl", _polars(frame))
    _stub(
        monkeypatch,
        prepare,
        frame,
        "read_source",
        "landuse_ids",
        "source_files",
        "select_part",
        "build_pool",
        "round_robin",
        "eunis_legend",
        "write_record",
    )

    prepare._prepare(tmp_path, parts=1)

    _progress(capsys.readouterr().out, "pool 1,234 sentences, order 1,234 rows")


def test_a_translated_run_reports_its_order_and_pool_as_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = prepare.Translation(tmp_path, settings.DEFAULT_ROUND, "eunis", tmp_path / "t", tmp_path / "m", 1, 1)
    pool = pl.DataFrame({column: ["x"] for column in prepare.POOL_COLUMNS})

    prepare._write_run(
        run.translated, pl.DataFrame({"id": ["s0"]}), pl.DataFrame({"code": [0]}), run, "translated"
    )
    prepare._write_pool(run.translated, pool, keep=False)

    _progress(capsys.readouterr().out, "translated: order 1", "translated: pool 1")


def test_labelling_a_file_labelled_already_says_so_as_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "part-0.parquet").touch()

    prepare._label_corpus_worldcover("polygons/shapes/part-0.parquet", "abc", tmp_path)

    _progress(capsys.readouterr().out, "part-0.parquet done already")


def test_labelling_a_file_reports_its_polygons_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub(monkeypatch, prepare, None, "read_source", "_write_worldcover_vrt")
    _stub(monkeypatch, prepare, pl.DataFrame({"max_worldcover_share_code": [10, None]}), "label_corpus")

    prepare._label_corpus_worldcover("polygons/shapes/part-0.parquet", "abc", tmp_path)

    _progress(capsys.readouterr().out, "part-0.parquet: 2 polygons, 1 labelled")
    assert (tmp_path / "part-0.parquet").is_file()


def test_eunis_labelling_a_file_labelled_already_says_so_as_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "part-0.parquet").touch()

    prepare._label_corpus_eunis("polygons/shapes/part-0.parquet", "abc", tmp_path)

    _progress(capsys.readouterr().out, "part-0.parquet done already")


def test_eunis_labelling_a_file_reports_its_polygons_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub(monkeypatch, prepare, None, "read_source", "_eunis_map", "eunis_legend")
    _stub(monkeypatch, prepare.eunis, {}, "names")
    _stub(
        monkeypatch, prepare.eunis, pl.DataFrame({"max_eunis_share_code": [8602, None, 9101]}), "label_corpus"
    )

    prepare._label_corpus_eunis("polygons/shapes/part-0.parquet", "abc", tmp_path)

    _progress(capsys.readouterr().out, "part-0.parquet: 3 polygons, 2 labelled")
    assert (tmp_path / "part-0.parquet").is_file()


def test_prepare_photos_worldcover_reports_its_sizes_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = _Frame()
    _stub(
        monkeypatch,
        prepare,
        frame,
        "stored_index",
        "captions_of",
        "paired_photos",
        "keyed_photos",
        "round_robin",
        "_write_worldcover_vrt",
        "labelled_head",
        "texts_of",
    )
    _stub(monkeypatch, prepare, [1, 2], "label_points")

    prepare._prepare_photos_worldcover(tmp_path, tmp_path, tmp_path, workers=1, oversample=1)

    _progress(capsys.readouterr().out, "paired 5, labelled 5, order 5")


def test_prepare_photos_reports_its_sizes_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = _Frame()
    _stub(
        monkeypatch,
        prepare,
        frame,
        "stored_index",
        "captions_of",
        "paired_photos",
        "gold_codes_of",
        "eligible_pool",
        "sampled_order",
        "texts_of",
    )

    prepare._prepare_photos(tmp_path, tmp_path, tmp_path, tmp_path / "out")

    _progress(capsys.readouterr().out, "eligible 5 photos, order 5")


# --- the GPU jobs: progress -------------------------------------------------------------------------


def test_a_worker_reports_its_finished_items_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(answering, "pl", MagicMock())
    monkeypatch.setattr(answering, "RunRecord", MagicMock())
    monkeypatch.setattr(engine, "VllmEngine", MagicMock(), raising=False)
    _stub(
        monkeypatch,
        answering,
        None,
        "load_legend",
        "WorkerJob",
        "RunConfig",
        "Limits",
        "claim_count",
        "max_num_seqs",
    )
    _stub(monkeypatch, answering, 3, "work")

    answering._work(tmp_path, "7", tmp_path, walltime_minutes=60, memory_mib=1, gpu="a100")

    _progress(capsys.readouterr().out, "finished items: 3")


def test_embedding_reports_its_record_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    record = {"embedded": 2}
    monkeypatch.setattr(embedding, "VllmEncoder", MagicMock(), raising=False)
    _stub(monkeypatch, embedding, (pl.DataFrame({"id": ["a"]}), record), "embed_missing")
    pl.DataFrame({"id": ["a"], "text": ["x"]}).write_parquet(tmp_path / "order.parquet")

    neighbours._knn_embed(tmp_path, tmp_path)

    _progress(capsys.readouterr().out, str(record))
    assert (tmp_path / "vectors.parquet").is_file()


def test_redrawing_the_maps_reports_their_count_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(published, "hub", MagicMock())
    _stub(monkeypatch, published, "https://hf.co/pr/1", "commit_to_hub")
    _stub(monkeypatch, published, ["map-a", "map-b"], "redraw_operations")

    published._redraw_maps(tmp_path)

    _progress(capsys.readouterr().out, "maps 2", "https://hf.co/pr/1")


# --- results: plain, unchanged ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pr", "target", "url"),
    [
        (None, {"revision": None, "create_pr": True}, "https://hf.co/pr/9"),
        (31, {"revision": "refs/pr/31", "create_pr": False}, "https://hf.co/commit/1"),
    ],
)
def test_publishing_the_corpus_labels_goes_to_a_pull_request_and_prints_its_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    pr: int | None,
    target: dict[str, Any],
    url: str,
) -> None:
    create_commit = MagicMock(
        return_value=SimpleNamespace(
            commit_url="https://hf.co/commit/1", pr_url="https://hf.co/pr/9" if pr is None else None
        )
    )
    api = SimpleNamespace(
        dataset_info=_returns(SimpleNamespace(sha="head")),
        list_repo_tree=_returns([]),
        create_commit=create_commit,
    )
    monkeypatch.setattr("huggingface_hub.HfApi", lambda **_kwargs: api)
    _stub(monkeypatch, prepare, None, "hub_token")

    prepare._publish_corpus_labels(tmp_path, "abc", "worldcover", pr)

    assert capsys.readouterr().out == f"{url}\n"
    sent = create_commit.call_args.kwargs
    assert {key: sent[key] for key in target} == target


def test_refreshing_the_card_prints_its_result(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(published, "hub", MagicMock())
    _stub(monkeypatch, published, MagicMock(), "HfApi")
    _stub(monkeypatch, published, None, "hub_token", "refresh_operations")
    _stub(monkeypatch, published, "https://hf.co/pr/2", "commit_to_hub")

    published._refresh_card()

    assert capsys.readouterr().out == "https://hf.co/pr/2\n"


def test_a_knn_run_prints_its_summary_and_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary: dict[str, Any] = {"k": 5}
    metrics = pl.DataFrame({"metric": ["macro_f1"], "value": [0.5]})

    neighbours._write(tmp_path, {"metrics": metrics}, summary)

    assert capsys.readouterr().out == f"{summary}\n{metrics}\n"


def test_siteops_prints_one_json_line_that_sites_sh_parses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(siteops, "_oarstat", lambda: json.dumps({"7": {"state": "Running"}}))

    assert siteops.main([str(tmp_path), "enqueue", "1,2"]) == 0
    assert siteops.main([str(tmp_path), "snapshot"]) == 0

    assert capsys.readouterr().out == (
        '{"enqueued": [1, 2]}\n'
        '{"queue": [1, 2], "claimed": {}, "outbox": [], "jobs": {"7": {"state": "Running"}}}\n'
    )


def test_status_prints_the_dashboard_or_says_there_is_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "status.json"
    assert status.main([str(path)]) == 0
    assert capsys.readouterr().out == f"no status yet at {path}\n"

    state = {
        "updated": "2026-01-01T00:00:00",
        "done": 1,
        "total": 2,
        "rate_per_hour": 10,
        "eta_hours": None,
        "sites": {},
        "clusters": {},
        "blocked": [],
        "unreachable": [],
        "finished": False,
    }
    path.write_text(json.dumps(state))
    assert status.main([str(path)]) == 0
    assert capsys.readouterr().out == status.render(state) + "\n"
