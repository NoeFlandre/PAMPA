import io
import json
from typing import override

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pampa_corpus import workqueue
from tests.conftest import FakeBucket


def _work(rows):
    return pl.DataFrame(
        rows, schema={"key": pl.Binary, "translation_language": pl.String, "text": pl.String}, orient="row"
    )


def _upper(work):
    """A transform: the shard's keys with their text upper-cased."""
    return work.select("key", pl.col("text").str.to_uppercase())


def test_claims_keep_recent_ones():
    paths = ["claims/fra_Latn/00001.1000", "claims/fra_Latn/00002.100", "claims/a.b/00003.999"]
    assert workqueue.claims(paths, now=1000 + workqueue.CLAIM_S - 1) == {"fra_Latn/00001"}
    assert workqueue.claims(paths, now=1000.0) == {"fra_Latn/00001", "fra_Latn/00002", "a.b/00003"}


def test_choose_skips_taken_shards_and_spreads_by_offset():
    work = ["work/a/00000.parquet", "work/a/00001.parquet", "work/b/00000.parquet"]
    assert workqueue.choose(work, {"a/00001"}, 0) == "a/00000"
    assert workqueue.choose(work, {"a/00001"}, 3) == "b/00000"
    assert workqueue.choose(work, {"a/00000", "a/00001", "b/00000"}, 0) is None


class Clock:
    def __init__(self, step):
        self.now, self.step = 1000.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def test_drain_processes_items_until_none_is_left():
    items, seen = [1, 2], []
    done = workqueue.drain(
        lambda: items.pop(0) if items else None, lambda i, began: seen.append((i, began)), 1e6, Clock(1.0)
    )
    assert done == 2
    assert seen == [(1, 1003.0), (2, 1006.0)]


def test_drain_starts_an_item_only_if_one_as_long_as_the_longest_still_fits():
    # The clock moves 10 s per reading: an item takes 10 s, and the loop's checks read it too.
    seen = []
    assert workqueue.drain(lambda: "x", lambda i, began: seen.append(began), 31, Clock(10.0)) == 1
    assert workqueue.drain(lambda: "x", lambda i, began: None, 10, Clock(10.0)) == 0


def _bucket_with(bucket, shards):
    for name, rows in shards.items():
        path = f"work/{name}.parquet"
        frame = _work(rows)

        buffer = io.BytesIO()
        frame.write_parquet(buffer)
        bucket.data[path] = buffer.getvalue()


def test_worker_translates_free_shards_then_frees_their_storage(bucket, tmp_path, capsys):
    _bucket_with(
        bucket, {"fra/00000": [(b"k", "fra_Latn", "salut")], "fra/00001": [(b"j", "fra_Latn", "oui")]}
    )
    bucket.data["claims/fra/00001.1000"] = b""
    run = workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=1e6, clock=Clock(1.0))
    assert run.run() == 1
    assert sorted(bucket.data) == [
        "claims/fra/00001.1000",
        "results/fra/00000.parquet",
        "work/fra/00001.parquet",
    ]
    assert pl.read_parquet(io.BytesIO(bucket.data["results/fra/00000.parquet"])).rows() == [(b"k", "SALUT")]
    claim = next(c for c in bucket.calls if c[0] == "put")[1][0]
    assert claim.startswith("claims/fra/00000.")
    assert ("delete", ["work/fra/00000.parquet", claim]) in bucket.calls
    assert "fra/00000: 1 texts in" in capsys.readouterr().out


def test_worker_skips_shards_with_results_and_stops_when_time_is_short(bucket, tmp_path):
    _bucket_with(
        bucket,
        {
            "a/00000": [(b"k", "fra_Latn", "x")],
            "a/00001": [(b"j", "fra_Latn", "y")],
            "a/00002": [(b"i", "fra_Latn", "z")],
        },
    )
    bucket.data["results/a/00000.parquet"] = b""
    run = workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=25, clock=Clock(5.0))
    assert run.run() == 1
    assert "results/a/00001.parquet" in bucket.data
    assert "work/a/00002.parquet" in bucket.data


def test_shard_name():
    assert workqueue.shard_name("work/fra_Latn/00003.parquet") == "fra_Latn/00003"


@pytest.mark.parametrize("budget", [0.0, -1.0])
def test_worker_with_no_time_does_nothing(bucket, tmp_path, budget):
    _bucket_with(bucket, {"a/00000": [(b"k", "fra_Latn", "x")]})
    assert workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=budget, clock=Clock(0.0)).run() == 0


class RecordingBucket(FakeBucket):
    """Shares the files of a fake bucket and keeps the bytes of every upload."""

    def __init__(self, bucket):
        super().__init__()
        self.data, self.calls, self.uploads = bucket.data, bucket.calls, []

    @override
    def put(self, files):
        self.uploads += [(remote, local if isinstance(local, bytes) else None) for local, remote in files]
        super().put(files)


def test_process_claims_with_an_empty_file_keeps_two_scratch_files_and_reports(bucket, tmp_path, monkeypatch):

    _bucket_with(bucket, {"fra/00000": [(b"k", "fra_Latn", "salut"), (b"j", "fra_Latn", "oui")]})
    printed = []
    monkeypatch.setattr(workqueue, "say", lambda *a: printed.append(a))
    recording = RecordingBucket(bucket)
    run = workqueue.Worker(recording, _upper, tmp_path, 0, budget_s=1e6, clock=Clock(1.0))
    run.process("fra/00000", 1000)
    assert recording.uploads == [("claims/fra/00000.1000", b""), ("results/fra/00000.parquet", None)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.parquet", "work.parquet"]
    meta = pq.ParquetFile(tmp_path / "result.parquet").metadata
    assert meta.row_group(0).column(0).compression == "ZSTD"
    assert printed == [("fra/00000: started",), ("fra/00000: 2 texts in 1 s",)]


def test_results_paths_map_back_to_their_work_shard_only_once(bucket, tmp_path):
    bucket.data.update({"work/x/results/0.parquet": b"", "results/x/results/0.parquet": b""})
    run = workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=1e6, clock=Clock(0.0))
    assert run.next_shard() is None


def test_run_reserves_no_time_before_the_first_shard(bucket, tmp_path):
    _bucket_with(bucket, {"a/00000": [(b"k", "fra_Latn", "x")], "a/00001": [(b"j", "fra_Latn", "y")]})
    run = workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=1.5, clock=Clock(1.0))
    assert run.run() == 1


def test_run_measures_each_shard_by_its_own_duration(bucket, tmp_path):
    _bucket_with(bucket, {"a/00000": [(b"k", "fra_Latn", "x")], "a/00001": [(b"j", "fra_Latn", "y")]})
    run = workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=100, clock=Clock(1.0))
    assert run.run() == 2


def test_pending_reports_the_dispatch_item_of_the_bucket(bucket):
    files = [f"work/{n:05d}.parquet" for n in range(1, 5)] + ["results/00000.parquet"]
    files += ["claims/00001.990", "claims/00002.990", "claims/00000.990"]
    files += [f"crashes/{shard}.{started}" for shard in ("00002", "00003") for started in range(3)]
    files += ["crashes/00004.1", "crashes/00004.2", *(f"crashes/00000.{started}" for started in range(3))]
    bucket.data.update(dict.fromkeys(files, b""))
    assert json.loads(workqueue.pending(bucket, key="nllb", memory_gb=16, now=1000)) == [
        {
            "key": "nllb",
            "memory_gb": 16,
            "remaining": 2,
            "claimed": 1,
            "given_up": ["00002", "00003"],
            "fp16_ok": True,
            "done": 1,
        }
    ]


def test_a_shard_that_crashes_three_jobs_is_left_out_until_it_is_tried_again(bucket, tmp_path):
    _bucket_with(bucket, {"a/00000": [(b"k", "fra_Latn", "bad")], "a/00001": [(b"j", "fra_Latn", "y")]})

    def crash(work):
        if "bad" in work["text"].to_list():
            raise RuntimeError("the engine died")
        return _upper(work)

    clock = Clock(1.0)
    for crashes in (1, 2, 3):
        with pytest.raises(RuntimeError, match="the engine died"):
            workqueue.Worker(bucket, crash, tmp_path, 0, budget_s=1e6, clock=clock).run()
        assert len(bucket.files("crashes/a/00000.")) == crashes
        assert bucket.files("claims/") == []
    assert workqueue.Worker(bucket, crash, tmp_path, 0, budget_s=1e6, clock=clock).run() == 1
    assert bucket.files("work/") == ["work/a/00000.parquet"]
    workqueue.try_again(bucket)
    assert workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=1e6, clock=clock).run() == 1
    assert bucket.files("work/") == []


def test_worker_writes_arrow_tables_as_they_are(bucket, tmp_path):

    _bucket_with(bucket, {"a/00000": [(b"k", "fra_Latn", "x")]})
    run = workqueue.Worker(
        bucket, lambda work: pa.table({"n": [work.height]}), tmp_path, 0, budget_s=1e6, clock=Clock(1.0)
    )
    assert run.run() == 1
    assert pl.read_parquet(io.BytesIO(bucket.data["results/a/00000.parquet"])).rows() == [(1,)]


def test_worker_with_a_folder_takes_only_the_shards_under_it(bucket, tmp_path):
    _bucket_with(bucket, {"m1/t.fra": [(b"k", "fra_Latn", "x")], "m2/t.fra": [(b"j", "fra_Latn", "y")]})
    run = workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=1e6, clock=Clock(1.0), folder="m2/")
    assert run.run() == 1
    assert sorted(bucket.data) == ["results/m2/t.fra.parquet", "work/m1/t.fra.parquet"]


def test_worker_deletes_what_a_job_killed_after_its_upload_left(bucket, tmp_path):
    old = int(1000 - workqueue.CLAIM_S)
    left = {
        "work/a/00000.parquet": b"",  # its result is there: the job died before deleting it
        "results/a/00000.parquet": b"",
        f"claims/a/00000.{old}": b"",
        "work/a/00001.parquet": b"",  # its result is there too, but its job is still at work
        "results/a/00001.parquet": b"",
        "claims/a/00001.999": b"",
        f"claims/a/00002.{old}": b"",  # its job died, and another one did the shard
        "results/a/00002.parquet": b"",
    }
    bucket.data.update(left)
    run = workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=1e6, clock=Clock(0.0))
    assert run.run() == 0
    gone = {"work/a/00000.parquet", f"claims/a/00000.{old}", f"claims/a/00002.{old}"}
    assert set(bucket.data) == left.keys() - gone


def test_worker_with_nothing_left_behind_deletes_nothing(bucket, tmp_path):
    assert workqueue.Worker(bucket, _upper, tmp_path, 0, budget_s=1e6, clock=Clock(0.0)).run() == 0
    assert bucket.data == {}
