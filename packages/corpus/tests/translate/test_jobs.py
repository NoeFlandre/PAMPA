import json
from types import SimpleNamespace
from typing import Any, ClassVar

import polars as pl
import pytest

from pampa_corpus.hub import Revision
from pampa_corpus.translate import jobs, plan


def _shard(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(rows, schema=["id", "text", "language", "source"], orient="row")
    frame.write_parquet(path)


def _identify(texts):
    return ["fra_Latn"] * len(texts), [0.1] * len(texts)


def test_plan_unit_uploads_the_summary_last_and_cleans_up(bucket, tmp_path, monkeypatch):
    def snapshot(repo, rev, dest, patterns):
        assert (repo, rev, patterns) == (jobs.REPO, "sha", ["data/*/fra_Latn/*.parquet"])
        _shard(dest / "data/wikipedia/fra_Latn/train-0.parquet", [("1", "Salut", "fra_Latn", "wikipedia")])
        _shard(dest / "data/website/fra_Latn/train-0.parquet", [("2", "Oui", "fra_Latn", "website")])

    monkeypatch.setattr(jobs.hub, "snapshot", snapshot)
    jobs.plan_unit("fra_Latn", Revision("sha"), bucket, tmp_path, _identify)
    assert bucket.calls == [
        ("put", ["work/fra_Latn/00000.parquet", "routes/fra_Latn.parquet"]),
        ("put", ["plan/fra_Latn.json"]),
    ]
    assert json.loads(bucket.data["plan/fra_Latn.json"])["distinct"] == 2
    assert list(tmp_path.iterdir()) == []
    jobs.plan_unit("fra_Latn", Revision("sha"), bucket, tmp_path, _identify)
    assert len(bucket.calls) == 2


def test_pending_counts_the_work_shards(bucket):
    bucket.data.update({"work/a/0.parquet": b"", "work/a/1.parquet": b"", "results/a/2.parquet": b""})
    assert json.loads(jobs.pending(bucket)) == [
        {
            "key": "nllb",
            "memory_gb": jobs.MEMORY_GB,
            "remaining": 2,
            "claimed": 0,
            "given_up": [],
            "fp16_ok": True,
            "done": 1,
        }
    ]


def test_fetch_and_upload_model(bucket, tmp_path, steps):
    source = tmp_path / "converted"
    (source / "sub").mkdir(parents=True)
    (source / "model.bin").write_bytes(b"w")
    (source / "config.json").write_bytes(b"c")
    jobs.upload_model(source, bucket)
    assert bucket.calls[0] == ("create",)
    assert sorted(bucket.data) == ["model/config.json", "model/model.bin"]
    folder = jobs.fetch_model(bucket, tmp_path / "scratch")
    assert folder == tmp_path / "scratch" / "model"
    assert (folder / "model.bin").read_bytes() == b"w"
    assert {"upload of the model: started"} <= steps()


def test_planned_units(bucket):
    bucket.data.update({"plan/fra_Latn.json": b"", "plan/unlabelled.json": b""})
    assert jobs.planned(bucket) == {"fra_Latn", "unlabelled"}


def test_plan_unit_paths_and_report(bucket, tmp_path, monkeypatch):
    seen = {"dest": [], "rows": [], "write": []}

    def snapshot(repo, rev, dest, patterns):
        seen["dest"].append(dest)
        _shard(dest / "data/wikipedia/fra_Latn/train-0.parquet", [("1", "Salut", "fra_Latn", "wikipedia")])

    rows, write = plan.rows, plan.write
    monkeypatch.setattr(jobs.hub, "snapshot", snapshot)
    monkeypatch.setattr(plan, "rows", lambda path: seen["rows"].append(path) or rows(path))
    monkeypatch.setattr(plan, "write", lambda u, p, s: seen["write"].append(s) or write(u, p, s))
    printed = []
    monkeypatch.setattr(jobs, "say", lambda *a: printed.append(a))
    jobs.plan_unit("fra_Latn", Revision("sha"), bucket, tmp_path, _identify)
    folder = tmp_path / "fra_Latn"
    assert seen == {
        "dest": [folder / "in"],
        "rows": [folder / "in/data/wikipedia/fra_Latn/train-0.parquet"],
        "write": [folder / "out"],
    }
    assert printed == [("planned fra_Latn",)]


class _Identify:
    def predict(self, texts):
        return _identify(texts)


def test_init_identify_loads_glotlid_once_per_process(monkeypatch):
    lid = _Identify()
    monkeypatch.setattr(jobs, "_IDENTIFY", None)
    monkeypatch.setattr(jobs.models, "GlotLid", lambda: lid)
    jobs._init_identify()
    assert lid.predict == jobs._IDENTIFY


def test_plan_in_process_needs_glotlid_and_plans_with_the_real_bucket(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(jobs, "Bucket", lambda: "bucket")
    monkeypatch.setattr(jobs, "plan_unit", lambda *args: calls.append(args))
    monkeypatch.setattr(jobs, "_IDENTIFY", None)
    with pytest.raises(RuntimeError, match="_init_identify"):
        jobs._plan_in_process("fra_Latn", Revision("sha"), tmp_path)
    monkeypatch.setattr(jobs, "_IDENTIFY", _identify)
    jobs._plan_in_process("fra_Latn", Revision("sha"), tmp_path)
    assert calls == [("fra_Latn", "sha", "bucket", tmp_path, _identify)]


class _Pool:
    """Runs ``map`` in this process; records how it was made."""

    made: ClassVar[list[Any]] = []

    def __init__(self, workers, mp_context, initializer):
        _Pool.made.append((workers, mp_context.get_start_method(), initializer))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, *iterables):
        return map(fn, *iterables)


def test_plan_all_plans_the_units_not_planned_yet(bucket, tmp_path, monkeypatch, steps):
    bucket.data["plan/deu_Latn.json"] = b"{}"
    done = []
    _Pool.made = []
    monkeypatch.setattr(jobs, "Bucket", lambda: bucket)
    monkeypatch.setattr(jobs, "ProcessPoolExecutor", _Pool)
    listed = []
    files = ["data/w/deu_Latn/a.parquet", "data/w/fra_Latn/a.parquet"]
    monkeypatch.setattr(jobs.hub, "list_files", lambda repo, rev: listed.append((repo, rev)) or files)
    monkeypatch.setattr(
        jobs, "_plan_in_process", lambda unit, rev, scratch: done.append((unit, rev, scratch))
    )
    jobs.plan_all(tmp_path, 3, None, Revision("sha"))
    assert bucket.calls == [("create",)]
    assert _Pool.made == [(3, "spawn", jobs._init_identify)]
    assert listed == [(jobs.REPO, "sha")]
    assert done == [("fra_Latn", "sha", tmp_path), ("unlabelled", "sha", tmp_path)]
    done.clear()
    jobs.plan_all(tmp_path, 1, ["deu_Latn", "ita_Latn"], Revision("sha"))
    assert done == [("ita_Latn", "sha", tmp_path)]
    assert {"units planned: started, 1 to do"} <= steps()


def test_translate_runs_a_worker_with_the_downloaded_model(tmp_path, monkeypatch):
    made = []

    class Worker:
        def __init__(self, *args):
            made.append(args)

        def run(self):
            return 7

    lid = SimpleNamespace(labels="labels")
    monkeypatch.setattr(jobs, "Bucket", lambda: "bucket")
    monkeypatch.setattr(jobs, "fetch_model", lambda bucket, scratch: (bucket, scratch, "model"))
    monkeypatch.setattr(jobs.models, "Nllb", lambda folder: ("nllb", folder))
    monkeypatch.setattr(jobs.models, "GlotLid", lambda: lid)
    monkeypatch.setattr(jobs.workqueue, "Worker", Worker)
    assert jobs.translate(tmp_path, 2, 60.0) == 7
    ((bucket, transform, *rest),) = made
    assert (bucket, rest) == ("bucket", [tmp_path, 2, 60.0])
    assert transform.func is jobs.worker.translate_shard
    assert transform.args == (("nllb", ("bucket", tmp_path, "model")), "labels")
