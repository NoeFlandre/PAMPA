"""What the commands write to standard output: timestamped progress, plain results.

A job's progress goes through ``pampa_common.log.say``, so OAR's ``.out`` shows when each step
ended; a command's result (a commit URL, a metrics table, the site JSON) stays plain, byte for byte.
"""

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pytest
import typer

from fake_hub import serve
from pampa_assessment import embedding, engine, settings, siteops, status
from pampa_assessment.cli import answering, neighbours, prepare, published

TIME = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"


def _progress(out: str, *lines: str) -> None:
    """Assert that ``out`` is exactly these lines, each led by a UTC timestamp."""
    assert re.fullmatch("".join(f"{TIME} {re.escape(line)}\n" for line in lines), out), out


def _stub(monkeypatch: pytest.MonkeyPatch, module: object, value: object, *names: str) -> None:
    for name in names:
        monkeypatch.setattr(module, name, lambda *_args, value=value, **_kwargs: value)


# --- prepare: progress ------------------------------------------------------------------------------


def test_a_translated_run_reports_its_order_and_pool_as_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = prepare.Translation(tmp_path, settings.DEFAULT_ROUND, "eunis", tmp_path / "t", tmp_path / "m", 1, 1)
    pool = pl.LazyFrame({column: ["x"] for column in prepare.POOL_COLUMNS})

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
    monkeypatch.setattr(published, "Hub", MagicMock())
    _stub(monkeypatch, published, "https://hf.co/pr/1", "commit_to_hub")
    _stub(monkeypatch, published, ["map-a", "map-b"], "redraw_operations")

    published._redraw_maps(tmp_path)

    _progress(capsys.readouterr().out, "maps 2", "https://hf.co/pr/1")


# --- results: plain, unchanged ----------------------------------------------------------------------


def test_publishing_the_corpus_labels_goes_to_a_pull_request_and_prints_its_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder, shape = prepare.CORPUS_FOLDER, "train-00000-of-00001.parquet"
    published_files = {
        f"polygons/shapes/{shape}": b"shapes",
        f"{folder}/train-00000-of-00002.parquet": b"old",
    }
    (tmp_path / shape).write_bytes(b"labels")
    with serve(monkeypatch) as fake:
        revision = fake.publish(settings.SOURCE_DATASET, published_files)
        prepare._publish_corpus_labels(tmp_path, revision, "worldcover")
        (tmp_path / shape).write_bytes(b"labels again")
        prepare._publish_corpus_labels(tmp_path, revision, "worldcover", 1)
        labels = {f"polygons/shapes/{shape}": b"shapes", f"{folder}/{shape}": b"labels again"}
        assert fake.files(settings.SOURCE_DATASET, "refs/pr/1") == labels
        assert fake.files(settings.SOURCE_DATASET) == published_files

        fake.publish(settings.SOURCE_DATASET, {**published_files, f"polygons/shapes/{shape}": b"moved"})
        with pytest.raises(typer.BadParameter, match="label the head again"):
            prepare._publish_corpus_labels(tmp_path, revision, "worldcover")

    page = f"https://huggingface.co/datasets/{settings.SOURCE_DATASET}"
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("https")]
    assert printed[0] == f"{page}/discussions/1"
    assert printed[1].startswith(f"{page}/commit/")


def test_refreshing_the_card_prints_its_result(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(published, "Hub", MagicMock())
    _stub(monkeypatch, published, None, "refresh_operations")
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
