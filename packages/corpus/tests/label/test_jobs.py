import polars as pl
from pampa_common.digest import sha256_text

from pampa_corpus.label import jobs
from pampa_corpus.label.records import Generation

from .fakes import FakeEngine, completion


def encode(prompts):
    """Stand-in tokenizer: the i-th prompt becomes the single token id i."""
    return [[i] for i in range(len(prompts))]


def sample(landuse=(True, True, False, False)):
    return pl.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "text": ["Forest.", "Forest.", "Born in 1900.", "123"],
            "landuse": list(landuse),
        }
    )


def test_plan_work_report_agree_with_the_labels(tmp_path, bucket, steps):
    jobs.plan(sample(), bucket, tmp_path / "plan", encode)
    engine = FakeEngine({(0,): completion("</think>yes"), (1,): completion("</think>no")})
    jobs.work(bucket, tmp_path / "work", engine)
    assert jobs.report(bucket, tmp_path / "report") == {
        "rows": 4,
        "matches": 4,
        "failed": 0,
        "mismatches": [],
    }
    # Each distinct text is planned once, and the letterless one never reaches the model.
    assert engine.calls == [(0,), (1,)]
    assert {"prompts cut into tokens: started", "texts labelled: started, 3 to do"} <= steps()


def test_report_lists_the_rows_whose_label_differs(tmp_path, bucket):
    jobs.plan(sample(landuse=(True, True, True, False)), bucket, tmp_path / "plan", encode)
    engine = FakeEngine({(0,): completion("</think>yes"), (1,): completion("</think>no")})
    jobs.work(bucket, tmp_path / "work", engine)
    assert jobs.report(bucket, tmp_path / "report") == {
        "rows": 4,
        "matches": 3,
        "failed": 0,
        "mismatches": [{"id": "3", "decision": "no", "landuse": True}],
    }


def test_unparsed_answers_are_counted_as_failed(tmp_path, bucket):
    jobs.plan(sample(), bucket, tmp_path / "plan", encode)
    engine = FakeEngine({(0,): completion("</think>yes"), (1,): completion("</think>maybe")})
    jobs.work(bucket, tmp_path / "work", engine)
    summary = jobs.report(bucket, tmp_path / "report")
    assert summary["failed"] == 1
    assert summary["mismatches"] == [{"id": "3", "decision": "failed", "landuse": False}]


def test_a_sampled_row_without_a_result_does_not_match(tmp_path, bucket):
    jobs.plan(sample(), bucket, tmp_path / "plan", encode)
    engine = FakeEngine({(0,): completion("</think>yes"), (1,): completion("</think>no")})
    jobs.work(bucket, tmp_path / "work", engine)
    path = tmp_path / "results.parquet"
    results = pl.read_parquet(bucket.data[jobs.RESULTS])
    results.filter(pl.col("text_sha256") != sha256_text("Forest.")).write_parquet(path)
    bucket.put([(path, jobs.RESULTS)])
    summary = jobs.report(bucket, tmp_path / "report")
    assert (summary["rows"], summary["matches"], summary["failed"]) == (4, 2, 0)
    assert [row["id"] for row in summary["mismatches"]] == ["1", "2"]


def test_remove_deletes_the_whole_bucket(bucket):
    jobs.remove(bucket)
    assert bucket.calls == [("remove",)]


def test_the_sample_reads_four_files_spread_over_the_repo():
    files = [f"data/s/train-{i:02d}.parquet" for i in range(10)]
    assert jobs.spread(files, 4) == [files[0], files[2], files[4], files[6]]
    assert jobs.spread(files[:3], 4) == files[:3]


def test_the_sample_is_half_relevant_half_not_and_fixed_by_its_seed():
    frame = pl.DataFrame(
        {"id": [str(i) for i in range(20)], "text": ["t"] * 20, "landuse": [i % 4 == 0 for i in range(20)]}
    )
    sample = jobs.balanced(frame, 5, seed=1)
    assert sample["landuse"].to_list() == [True, True, False, False, False]
    assert sample.equals(jobs.balanced(frame, 5, seed=1))
    assert sample["id"].n_unique() == 5


def _generation(raw_output, *, truncated=False, speculative=None):
    return Generation(
        text_sha256="k",
        raw_output=raw_output,
        prompt_tokens=10,
        generated_tokens=5,
        finish_reason="length" if truncated else "stop",
        truncated=truncated,
        verify_steps=speculative,
        accepted_drafts=speculative,
        proposed_drafts=speculative,
        latency_s=None if speculative is None else 0.5,
    )


def test_results_name_each_failure_and_keep_typed_columns_when_every_value_is_missing():
    # Without speculative decoding every count is None: the columns still get their types, so the
    # shards of a job concatenate with those of a job that had them.
    frame = jobs._results([_generation("</think>yes", truncated=True), _generation("</think>no")])
    assert frame.select("decision", "failure").rows() == [("failed", "truncated"), ("no", None)]
    assert {name: frame.schema[name] for name in ("verify_steps", "accepted_drafts", "proposed_drafts")} == {
        "verify_steps": pl.Int64,
        "accepted_drafts": pl.Int64,
        "proposed_drafts": pl.Int64,
    }
    answered = jobs._results([_generation("</think>no")])
    assert (answered.schema["latency_s"], answered.schema["failure"]) == (pl.Float64, pl.String)
