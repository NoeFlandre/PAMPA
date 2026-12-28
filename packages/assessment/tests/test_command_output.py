"""What the commands write to standard output: timestamped progress, plain results.

A job's progress goes through ``pampa_common.log.say``, so OAR's ``.out`` shows when each step
ended. A command's result (a commit URL, a metrics table, the site JSON) stays plain, byte for byte.
What the other commands write is checked where they run from start to finish (``tests/rehearsal``).
"""

import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pytest

from pampa_assessment import legend
from pampa_assessment.answer import engine, pipeline, worker
from pampa_assessment.cli import answering, neighbours
from pampa_assessment.neighbours import embedding
from pampa_assessment.publish import record

TIME = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"


def _progress(out: str, *lines: str) -> None:
    """Assert that ``out`` is exactly these lines, each led by a UTC timestamp."""
    assert re.fullmatch("".join(f"{TIME} {re.escape(line)}\n" for line in lines), out), out


def _stub(monkeypatch: pytest.MonkeyPatch, module: object, value: object, *names: str) -> None:
    for name in names:
        monkeypatch.setattr(module, name, lambda *_args, value=value, **_kwargs: value)


# --- the GPU jobs: progress -------------------------------------------------------------------------


def test_a_worker_reports_its_finished_items_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pl, "read_parquet", MagicMock())
    monkeypatch.setattr(record, "RunRecord", MagicMock())
    monkeypatch.setattr(engine, "VllmEngine", MagicMock(), raising=False)
    _stub(monkeypatch, engine, None, "max_num_seqs")
    _stub(monkeypatch, legend, None, "load_legend")
    _stub(monkeypatch, pipeline, None, "RunConfig")
    _stub(monkeypatch, worker, None, "WorkerJob", "Limits", "claim_count")
    _stub(monkeypatch, worker, 3, "work")

    answering._work(tmp_path, "7", tmp_path, walltime_minutes=60, gpu_memory_mib=1, gpu="a100")

    _progress(capsys.readouterr().out, "finished items: 3")


def test_embedding_reports_its_record_as_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    embedded = {"embedded": 2}
    monkeypatch.setattr(embedding, "VllmEncoder", MagicMock(), raising=False)
    _stub(monkeypatch, embedding, (pl.DataFrame({"id": ["a"]}), embedded), "embed_missing")
    pl.DataFrame({"id": ["a"], "text": ["x"]}).write_parquet(tmp_path / "order.parquet")

    neighbours._knn_embed(tmp_path, tmp_path)

    _progress(capsys.readouterr().out, str(embedded))
    assert (tmp_path / "vectors.parquet").is_file()


# --- results: plain, unchanged ----------------------------------------------------------------------


def test_a_knn_run_prints_its_summary_and_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary: dict[str, Any] = {"k": 5}
    metrics = pl.DataFrame({"metric": ["macro_f1"], "value": [0.5]})

    neighbours._write(tmp_path, {"metrics": metrics}, summary)

    assert capsys.readouterr().out == f"{summary}\n{metrics}\n"
