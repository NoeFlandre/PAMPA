"""What the commands write to standard output: timestamped progress, plain results.

A job's progress goes through ``pampa_common.log.say``, so OAR's ``.out`` shows when each step
ended. A command's result (a commit URL, a metrics table, the site JSON) stays plain, byte for byte.
What the other commands write is checked where they run from start to finish (``tests/rehearsal``).
"""

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pytest

from pampa_assessment import embedding, engine, siteops, status
from pampa_assessment.cli import answering, neighbours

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


# --- results: plain, unchanged ----------------------------------------------------------------------


def test_a_knn_run_prints_its_summary_and_metrics(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary: dict[str, Any] = {"k": 5}
    metrics = pl.DataFrame({"metric": ["macro_f1"], "value": [0.5]})

    neighbours._write(tmp_path, {"metrics": metrics}, summary)

    assert capsys.readouterr().out == f"{summary}\n{metrics}\n"


def test_siteops_prints_one_json_line_that_sites_sh_parses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    oarstat = tmp_path / "bin" / "oarstat"
    oarstat.parent.mkdir()
    oarstat.write_text("""#!/bin/sh\ntest "$*" = "-u -J" && echo '{"7": {"state": "Running"}}'\n""")
    oarstat.chmod(0o755)
    monkeypatch.setenv("PATH", str(oarstat.parent), prepend=":")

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
