import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pampa_corpus.translate import recheck

FLAGS = pa.large_list(pa.large_string())


def _table():
    table = pa.table(
        {
            "id": ["1", "2", "3", "4"],
            "text_en": pa.array(["Hello", "Hallo", "Bonjour", "Hi"], pa.large_string()),
            "translation": pa.array(["nllb", "nllb", "nllb", "original"], pa.large_string()),
            "translation_flags": pa.array([["wrong_language"], [], ["truncated"], []], FLAGS),
        }
    )
    return table.replace_schema_metadata({b"k": b"v"})


LANGUAGES = {"Hello": "eng_Latn", "Hallo": "deu_Latn", "Bonjour": "fra_Latn", "Hi": "fra_Latn"}


def _identify(texts):
    return [LANGUAGES[text] for text in texts]


def test_recheck_file_rewrites_wrong_language_of_the_nllb_rows_only(tmp_path):
    path = tmp_path / "train-00000-of-00001.parquet"
    pq.write_table(_table(), path, row_group_size=3)
    counts = recheck.recheck_file(path, _identify)
    assert counts == {"nllb": 3, "wrong_before": 1, "wrong_after": 2, "changed": 3, "files": 1}
    new = pq.read_table(path)
    assert new.schema == _table().schema
    assert new.schema.metadata == {b"k": b"v"}
    assert new.column("translation_flags").to_pylist() == [
        [],
        ["wrong_language"],
        ["wrong_language", "truncated"],
        [],
    ]
    meta = pq.ParquetFile(path).metadata
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [3, 1]


def test_recheck_file_leaves_a_file_that_does_not_change(tmp_path):
    path = tmp_path / "train-00000-of-00001.parquet"
    pq.write_table(_table(), path)
    before = path.stat().st_mtime_ns
    same = {"Hello": "deu_Latn", "Hallo": "eng_Latn", "Bonjour": "eng_Latn", "Hi": "eng_Latn"}
    counts = recheck.recheck_file(path, lambda texts: [same[t] for t in texts])
    assert counts == {"nllb": 3, "wrong_before": 1, "wrong_after": 1, "changed": 0, "files": 0}
    assert path.stat().st_mtime_ns == before


def test_totals_add_up_the_files():
    one = {"nllb": 3, "wrong_before": 1, "wrong_after": 2, "changed": 3, "files": 1}
    two = {"nllb": 1, "wrong_before": 0, "wrong_after": 0, "changed": 0, "files": 0}
    assert recheck.totals([one, two]) == {
        "nllb": 4,
        "wrong_before": 1,
        "wrong_after": 2,
        "changed": 3,
        "files": 1,
    }
    assert recheck.totals([]) == dict.fromkeys(recheck.COUNTS, 0)


def test_a_missing_translation_is_read_as_empty_and_one_changed_row_rewrites_the_file(tmp_path):
    path = tmp_path / "train-00000-of-00001.parquet"
    table = _table()
    column = pa.array([None, "Hallo", "Bonjour", "Hi"], pa.large_string())
    pq.write_table(table.set_column(1, "text_en", column), path)
    asked = []
    counts = recheck.recheck_file(
        path, lambda texts: asked.extend(texts) or ["deu_Latn", "eng_Latn", "eng_Latn"]
    )
    assert asked == ["", "Hallo", "Bonjour"]
    assert (counts["changed"], counts["files"]) == (1, 1)


def test_a_worker_process_needs_the_language_identifier(tmp_path, monkeypatch):
    monkeypatch.setattr(recheck, "_LID", None)
    with pytest.raises(RuntimeError, match="_load"):
        recheck._recheck_in_process(tmp_path)
