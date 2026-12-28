import polars as pl
import pyarrow.parquet as pq
import pytest

from pampa_corpus.label import config, new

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
