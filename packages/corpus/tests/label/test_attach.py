from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest

from pampa_corpus.build import write
from pampa_corpus.label import attach


def _round_folder(out: Path) -> Path:
    folder = out / attach.folder(attach.CURRENT)
    folder.mkdir(parents=True)
    pl.DataFrame(
        {"id": ["a", "b"], "text_sha256": ["x", "y"], "decision": ["yes", "no"], "failure": [None, None]}
    ).write_parquet(folder / "decisions.parquet")
    return out


def _data(out: Path, frame: pl.DataFrame) -> Path:
    path = out / "data" / "website" / "fra_Latn" / "train-00000-of-00001.parquet"
    path.parent.mkdir(parents=True)
    frame.write_parquet(path)
    return out


def test_corpus_keeps_the_release_landuse_column_when_it_has_one(tmp_path):
    out = _data(tmp_path, pl.DataFrame({"id": ["a"], "landuse": [False]}))
    assert attach.corpus(out, tmp_path / "scratch").collect()["landuse"].to_list() == [False]


def test_corpus_takes_landuse_from_the_round_decision_when_the_release_has_no_column(tmp_path):
    out = _data(_round_folder(tmp_path), pl.DataFrame({"id": ["a", "b"], "text": ["t1", "t2"]}))
    joined = attach.corpus(out, tmp_path / "scratch").sort("id").collect()
    assert joined["landuse"].to_list() == [True, False]
    assert joined["text"].to_list() == ["t1", "t2"]


def test_rounds_are_named_from_their_model_slug_and_the_prompt_hash():
    assert attach.CURRENT == "lfm25-dspark-p2fb4856"
    assert attach.GEMMA == "gemma4-e4b-p2fb4856"


def test_corpus_adds_the_gemma_decision_when_the_release_has_that_round(tmp_path):
    out = _data(_round_folder(tmp_path), pl.DataFrame({"id": ["a", "b"]}))
    gemma = out / attach.folder(attach.GEMMA)
    gemma.mkdir()
    pl.DataFrame({"id": ["a", "b"], "decision": ["failed", "yes"]}).write_parquet(gemma / "decisions.parquet")
    joined = attach.corpus(out, tmp_path / "scratch").sort("id").collect()
    assert joined["gemma"].to_list() == ["failed", "yes"]
    assert joined["landuse"].to_list() == [True, False]


def test_corpus_has_no_gemma_column_without_that_round(tmp_path):
    out = _data(_round_folder(tmp_path), pl.DataFrame({"id": ["a"]}))
    assert "gemma" not in attach.corpus(out, tmp_path / "scratch").collect_schema().names()


def test_corpus_keeps_the_rows_a_round_has_no_decision_for_and_says_which_it_failed(tmp_path):
    out = _data(tmp_path, pl.DataFrame({"id": ["a", "b", "c", "d"]}))
    for name, rows in (
        (attach.CURRENT, {"id": ["a", "b", "c"], "decision": ["yes", "no", "failed"]}),
        (attach.GEMMA, {"id": ["a"], "decision": ["no"]}),
    ):
        (out / attach.folder(name)).mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(out / attach.folder(name) / "decisions.parquet")
    rows = attach.corpus(out, tmp_path / "scratch").sort("id").collect()
    assert rows["lfm_failed"].to_list() == [False, False, True, None]
    assert rows["landuse"].to_list() == [True, False, False, None]
    assert rows["gemma"].to_list() == ["no", None, None, None]


def test_labels_are_found_a_few_files_at_a_time_and_stay_on_their_rows(tmp_path, monkeypatch, steps):
    monkeypatch.setattr(attach, "GROUP_ROWS", 3)
    ids = [f"{i:02d}" for i in range(10)]
    files = []
    for name, start, end in [("a", 0, 2), ("b", 2, 3), ("c", 3, 8), ("d", 8, 8), ("e", 8, 10)]:
        files.append(tmp_path / f"{name}.parquet")
        pl.DataFrame({"id": ids[start:end]}, schema={"id": pl.String}).write_parquet(files[-1])
    assert attach._groups(files) == [files[:2], files[2:3], files[3:]]
    even = pl.LazyFrame({"id": ids[::-2], "even": [int(i) for i in ids[::-2]]})
    third = pl.LazyFrame({"id": [*ids[::3], "of no row"], "third": [*ids[::3], "x"]})
    rows = attach.beside(files, [even, third], tmp_path / "beside").collect()
    assert rows["id"].to_list() == ids
    assert rows["even"].to_list() == [None if i % 2 == 0 else i for i in range(10)]
    assert rows["third"].to_list() == [i if int(i) % 3 == 0 else None for i in ids]
    assert {"groups of files matched with their labels: started, 3 to do"} <= steps()


def test_an_id_labelled_twice_is_an_error(tmp_path):
    pl.DataFrame({"id": ["a"]}).write_parquet(tmp_path / "a.parquet")
    twice = pl.LazyFrame({"id": ["a", "a"], "x": [1, 2]})
    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):
        attach.beside([tmp_path / "a.parquet"], [twice], tmp_path / "beside")


def _decide(out: Path, round_name: str, decisions: dict[str, str]) -> None:
    folder = out / attach.folder(round_name)
    folder.mkdir(parents=True)
    rows = pl.DataFrame({"id": list(decisions), "decision": list(decisions.values())})
    rows.write_parquet(folder / "decisions.parquet")


def test_label_columns_puts_each_decision_beside_its_sentence_and_changes_nothing_else(tmp_path):
    path = tmp_path / "data" / "website" / "fra_Latn" / "train-00000-of-00001.parquet"
    before = pl.DataFrame({"id": ["b", "a", "c"], "text": ["t2", "t1", "t3"]})
    write.write_table(before.to_arrow().replace_schema_metadata({b"model": b"m"}), path, row_group_size=2)
    _decide(tmp_path, attach.CURRENT, {"a": "yes", "b": "no", "c": "failed", "of no row": "yes"})
    _decide(tmp_path, attach.GEMMA, {"c": "yes", "b": "no", "a": "no"})
    assert attach.label_columns(tmp_path, tmp_path / "scratch") == [path]
    after = pl.read_parquet(path)
    assert after.columns == ["id", "text", "label_lfm25", "label_gemma4"]
    assert after.select("id", "text").equals(before)
    assert after["label_lfm25"].to_list() == ["no", "yes", "failed"]
    assert after["label_gemma4"].to_list() == ["no", "no", "yes"]
    file = pq.ParquetFile(path)
    assert file.metadata.num_row_groups == 2
    assert file.schema_arrow.metadata[b"model"] == b"m"
    assert file.metadata.row_group(0).column(0).has_offset_index


def test_label_columns_replaces_the_labels_of_an_earlier_round(tmp_path):
    old = pl.DataFrame({"id": ["a"], "label_gemma4": ["no"], "label_lfm25": ["no"], "text": ["t"]})
    _data(tmp_path, old)
    _decide(tmp_path, attach.CURRENT, {"a": "yes"})
    _decide(tmp_path, attach.GEMMA, {"a": "failed"})
    (path,) = attach.label_columns(tmp_path, tmp_path / "scratch")
    after = pl.DataFrame({"id": ["a"], "text": ["t"], "label_lfm25": ["yes"], "label_gemma4": ["failed"]})
    assert pl.read_parquet(path).equals(after)


def test_a_sentence_without_a_decision_stops_label_columns_and_its_file_stays(tmp_path):
    _data(tmp_path, pl.DataFrame({"id": ["a", "b"]}))
    _decide(tmp_path, attach.CURRENT, {"a": "yes", "b": "no"})
    _decide(tmp_path, attach.GEMMA, {"a": "yes"})
    with pytest.raises(
        ValueError, match=r"sentences without a decision: {'label_lfm25': 0, 'label_gemma4': 1}$"
    ):
        attach.label_columns(tmp_path, tmp_path / "scratch")
    assert pl.read_parquet(attach.data_files(tmp_path)[0]).columns == ["id"]
