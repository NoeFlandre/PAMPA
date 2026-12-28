import polars as pl
from typer.testing import CliRunner

from pampa_corpus import cli
from pampa_corpus.label import attach, jobs

runner = CliRunner()
EMPTY_REPORT = {"rows": 0, "matches": 0, "failed": 0, "mismatches": []}


def test_label_commands_call_their_jobs(monkeypatch):
    calls = []
    monkeypatch.setattr(jobs, "plan_corpus", lambda *args: calls.append(("plan", *args)))
    monkeypatch.setattr(jobs, "work_on_gpu", lambda *args: calls.append(("work", *args)))
    monkeypatch.setattr(jobs, "report", lambda *args: EMPTY_REPORT)
    monkeypatch.setattr(jobs, "remove", lambda *args: calls.append(("remove", *args)))
    options = ["--bucket", "me/b"]
    assert runner.invoke(cli.app, ["label-plan", *options, "--sample", "8"]).exit_code == 0
    assert runner.invoke(cli.app, ["label-work", *options]).exit_code == 0
    assert runner.invoke(cli.app, ["label-report", *options]).exit_code == 0
    assert runner.invoke(cli.app, ["label-remove", *options]).exit_code == 0
    assert [call[0] for call in calls] == ["plan", "work", "remove"]
    _, bucket, _, sample, seed = calls[0]
    assert (bucket.id, sample, seed) == ("me/b", 8, 0)
    assert calls[1][1].id == "me/b"
    assert calls[2][1].id == "me/b"


def test_label_report_prints_the_summary(monkeypatch):
    monkeypatch.setattr(jobs, "report", lambda *args: EMPTY_REPORT)
    result = runner.invoke(cli.app, ["label-report", "--bucket", "me/b"])
    assert '"rows": 0' in result.output


def test_label_columns_writes_the_labels_and_leaves_no_scratch_folder(tmp_path):
    rows = pl.DataFrame({"id": ["a"], "decision": ["yes"]})
    data = tmp_path / "data" / "website" / "eng_Latn" / "train-00000-of-00001.parquet"
    folders = [tmp_path / attach.folder(name) for name in attach.COLUMNS]
    for path in (data, *(folder / "decisions.parquet" for folder in folders)):
        path.parent.mkdir(parents=True)
        rows.write_parquet(path)
    result = runner.invoke(cli.app, ["label-columns", "--folder", str(tmp_path)])
    assert (result.exit_code, result.stdout.splitlines()[-1]) == (0, "1 files written")
    assert pl.read_parquet(data).columns == ["id", "decision", "label_lfm25", "label_gemma4"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data", "labels"]
