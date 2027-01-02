import hashlib
import time

import polars as pl
import pyarrow.parquet as pq
import pytest
from pampa_common.failures import CannotRunError
from pampa_common.layout import read_provenance

from pampa_corpus import workqueue
from pampa_corpus.label import config, new, repair

COLUMNS = ("id", "text_sha256", "decision", "failure", "answer")


def _decisions(*ids):
    rows = [(i, f"sha {i}", "yes", None, "reasoned") for i in ids]
    return pl.DataFrame(rows, schema=dict.fromkeys(COLUMNS, pl.String), orient="row")


def test_the_published_decisions_keep_their_rows_groups_and_footer(tmp_path):
    table = _decisions("a", "b", "c").to_arrow().replace_schema_metadata({b"round": b"r"})
    pq.write_table(table, tmp_path / "old.parquet", row_group_size=2)
    out = new.with_decisions(tmp_path / "old.parquet", _decisions("d"), tmp_path / "new.parquet")
    file = pq.ParquetFile(out)
    assert [file.metadata.row_group(i).num_rows for i in range(3)] == [2, 1, 1]
    assert file.schema_arrow.metadata[b"round"] == b"r"
    assert file.metadata.row_group(0).column(0).compression == "ZSTD"
    assert pl.read_parquet(out).equals(_decisions("a", "b", "c", "d"))


def test_a_sentence_is_not_decided_twice(tmp_path):
    _decisions("a", "b").write_parquet(tmp_path / "old.parquet")
    with pytest.raises(ValueError, match="already have a decision"):
        new.with_decisions(tmp_path / "old.parquet", _decisions("b"), tmp_path / "new.parquet")


def test_a_published_decision_that_changes_is_refused(tmp_path, monkeypatch):
    _decisions("a").write_parquet(tmp_path / "old.parquet")
    other = pq.ParquetFile(tmp_path / "old.parquet")
    _decisions("z").write_parquet(tmp_path / "wrong.parquet")
    wrong = pq.ParquetFile(tmp_path / "wrong.parquet")
    files = iter([other, wrong])
    monkeypatch.setattr(new.pq, "ParquetFile", lambda _path: next(files))
    with pytest.raises(ValueError, match="the published decisions changed"):
        new.with_decisions(tmp_path / "old.parquet", _decisions("b"), tmp_path / "new.parquet")


def test_the_models_answer_as_their_rounds_did():
    assert new.ROUNDS["lfm25"].sampling == config.SAMPLING
    assert new.ROUNDS["gemma4"].sampling == config.GEMMA_SAMPLING


def test_a_shard_is_named_by_its_texts(tmp_path, monkeypatch):
    monkeypatch.setattr(new, "TEXTS_PER_SHARD", 2)
    todo = pl.DataFrame({"text_sha256": ["c", "a", "b"], "text": ["C", "A", "B"]})
    shards = new._shards(todo, "lfm25", tmp_path)
    assert [pl.read_parquet(file)["text"].to_list() for file in shards.values()] == [["A", "B"], ["C"]]
    fewer = new._shards(todo.filter(pl.col("text") != "C"), "lfm25", tmp_path)
    assert list(fewer) == list(shards)[:1]
    # Another name would queue again what is already labelled.
    assert list(fewer) == [f"lfm25/{hashlib.sha256(b'ab').hexdigest()[:16]}.parquet"]


def test_a_message_says_which_command_comes_next(bucket):
    bucket.data["work/lfm25/a.parquet"] = b""
    with pytest.raises(CannotRunError) as stop:
        new._refuse_unfinished(bucket)
    assert stop.value.args == (
        "Work shards are left: labelling is not finished.",
        "Run label-new-work until none is left.",
    )
    none = pl.DataFrame(schema=dict.fromkeys(COLUMNS[1:], pl.String))
    with pytest.raises(CannotRunError) as stop:
        new._decided(pl.DataFrame({"id": ["a"], "text_sha256": ["A"]}), "lfm25", none, none)
    assert stop.value.args == (
        "lfm25: 1 new sentences have no answer.",
        "Run label-new-plan, then label-new-work.",
    )


def test_a_shard_that_a_job_works_on_is_not_free(bucket, monkeypatch):
    asked = []
    monkeypatch.setattr(workqueue, "pending", lambda *given, **more: asked.append((given, more)) or "[]")
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    assert new.pending(bucket) == "[]"
    assert asked == [((bucket, "label", 24, 1000.0), {"fp16_ok": False})]


def _result(text, **changes):
    plain = dict.fromkeys(repair.RESULT.names()) | {
        "text_sha256": text,
        "decision": "yes",
        "finish_reason": "stop",
    }
    return pl.DataFrame([plain | changes], schema=repair.RESULT)


def test_the_first_answer_of_each_text_of_the_model_counts(bucket, tmp_path):
    for name, rows in {
        "results/lfm25/a.parquet": [_result("t2"), _result("t1", decision="no")],
        "results/lfm25/b.parquet": [_result("t1"), _result("t0")],
        "results/gemma4/a.parquet": [_result("t9")],
    }.items():
        pl.concat(rows).write_parquet(tmp_path / "one.parquet")
        bucket.data[name] = (tmp_path / "one.parquet").read_bytes()
    found = new._answers(bucket, "lfm25", tmp_path / "scratch")
    assert found.select("text_sha256", "decision").rows() == [("t2", "yes"), ("t1", "no"), ("t0", "yes")]


def test_an_output_that_ran_out_of_tokens_says_so_and_its_file_names_the_round(tmp_path):
    answers = pl.concat([_result("a", finish_reason="length"), _result("b")])
    file = new._raw(answers, "gemma4", tmp_path / "raw.parquet")
    assert pl.read_parquet(file)["truncated"].to_list() == [True, False]
    assert read_provenance(pq.read_schema(file).metadata)["round"] == new.ROUNDS["gemma4"].name


def test_many_sentences_keep_their_order_when_they_get_their_label(tmp_path):
    count = 5000
    ids = [f"{i * 7919 % count:04d}" for i in range(count)]
    sentences = pl.DataFrame({"id": ids, "text_sha256": ids})
    made = pl.DataFrame(
        {"text_sha256": sorted(ids), "decision": sorted(ids), "failure": None, "answer": None}
    )
    decided = new._decided(sentences, "lfm25", made, made.clear())
    assert decided["id"].to_list() == decided["decision"].to_list() == ids
    sentences.with_columns(label_lfm25=pl.lit(None, pl.String)).write_parquet(tmp_path / "data.parquet")
    assert new._beside(tmp_path / "data.parquet", {"lfm25": decided.sort("id")})
    assert pl.read_parquet(tmp_path / "data.parquet")["label_lfm25"].to_list() == ids
