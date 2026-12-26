from pathlib import Path

import polars as pl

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
    assert attach.corpus(out).collect()["landuse"].to_list() == [False]


def test_corpus_takes_landuse_from_the_round_decision_when_the_release_has_no_column(tmp_path):
    out = _data(_round_folder(tmp_path), pl.DataFrame({"id": ["a", "b"], "text": ["t1", "t2"]}))
    joined = attach.corpus(out).sort("id").collect()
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
    joined = attach.corpus(out).sort("id").collect()
    assert joined["gemma"].to_list() == ["failed", "yes"]
    assert joined["landuse"].to_list() == [True, False]


def test_corpus_has_no_gemma_column_without_that_round(tmp_path):
    out = _data(_round_folder(tmp_path), pl.DataFrame({"id": ["a"]}))
    assert "gemma" not in attach.corpus(out).collect_schema().names()


def test_corpus_keeps_the_rows_a_round_has_no_decision_for_and_says_which_it_failed(tmp_path):
    out = _data(tmp_path, pl.DataFrame({"id": ["a", "b", "c", "d"]}))
    for name, rows in (
        (attach.CURRENT, {"id": ["a", "b", "c"], "decision": ["yes", "no", "failed"]}),
        (attach.GEMMA, {"id": ["a"], "decision": ["no"]}),
    ):
        (out / attach.folder(name)).mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(out / attach.folder(name) / "decisions.parquet")
    rows = attach.corpus(out).sort("id").collect()
    assert rows["lfm_failed"].to_list() == [False, False, True, None]
    assert rows["landuse"].to_list() == [True, False, False, None]
    assert rows["gemma"].to_list() == ["no", None, None, None]
