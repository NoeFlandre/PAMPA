"""The texts that were read for the new places, as tables of the dataset."""

import polars as pl
import pyarrow.parquet as pq
import pytest
from pampa_common.failures import CannotRunError

from pampa_corpus.grow import fetched, wiki
from pampa_corpus.grow.web import Page

PAGE = dict.fromkeys(Page._fields, pl.String)
SPAM = "Situs judi: slot gacor, togel"


@pytest.fixture
def folder(tmp_path):
    """Three pages in two files, and one article that is not there. Another page was not read yet."""
    for name in ("pages", "articles"):
        (tmp_path / "read" / name).mkdir(parents=True)
    first = [("b", "success", "Un bois.", None), ("a", "fetch_error", None, "http_404")]
    for number, rows in enumerate((first, [("c", "success", SPAM, None)])):
        pages = pl.DataFrame(rows, schema=PAGE, orient="row")
        pages.write_parquet(tmp_path / f"read/pages/{number}.parquet")
    article = pl.DataFrame(
        [("x", "fetch_error", "http_404", None, None, None)], schema=wiki.ARTICLE, orient="row"
    )
    article.write_parquet(tmp_path / "read/articles/0.parquet")
    for name, urls in {"pages": ["a", "b", "c", "d"], "articles": ["x"]}.items():
        places = [[f"way/{url}"] for url in urls]
        pl.DataFrame({"url": urls, "polygon_ids": places}).write_parquet(tmp_path / f"{name}.parquet")
    known = pl.DataFrame({"doc_key": ["k"], "polygon_ids": [["way/k"]]})
    known.write_parquet(tmp_path / "known.parquet")
    return tmp_path


def test_each_page_keeps_its_places_and_a_page_of_someone_else_loses_its_text(folder, steps):
    assert fetched.write(folder, folder / "out") == {
        "pages with a text": 1,
        "pages without one": 2,
        "pages still to read": 1,
        "articles with a text": 0,
        "articles without one": 1,
        "articles still to read": 0,
        "links to known texts": 1,
    }
    out = folder / "out/texts/added"
    (pages,) = (out / "pages").iterdir()
    assert pl.read_parquet(pages).select("url", "text_status", "text", "reason", "polygon_ids").rows() == [
        ("a", "fetch_error", None, "http_404", ["way/a"]),
        ("b", "success", "Un bois.", None, ["way/b"]),
        ("c", "fetch_error", None, "squatted", ["way/c"]),
    ]
    assert pl.read_parquet(out / "known/train-00000-of-00001.parquet").rows() == [("k", ["way/k"])]
    assert steps() == {f"tables of {name} written: started, 1 to do" for name in ("pages", "articles")}


def test_pages_without_any_text_keep_their_types():
    pages = pl.DataFrame([("a", "fetch_error", None, "http_404")], schema=PAGE, orient="row")
    assert fetched._owned(pages).equals(pages)


def test_a_table_is_cut_in_files_and_groups_that_are_quick_to_read(folder, monkeypatch):
    monkeypatch.setattr(fetched, "FILES_PER_SHARD", 1)
    monkeypatch.setattr(fetched, "_ROWS", 1)
    fetched.write(folder, folder / "out")
    files = sorted((folder / "out/texts/added/pages").iterdir())
    assert [file.name for file in files] == ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]
    assert [pq.read_metadata(file).num_row_groups for file in files] == [2, 1]


def test_an_address_that_is_listed_twice_is_refused(folder):
    listed = pl.read_parquet(folder / "pages.parquet")
    pl.concat([listed, listed]).write_parquet(folder / "pages.parquet")
    with pytest.raises(pl.exceptions.ComputeError, match="1:1"):
        fetched.write(folder, folder / "out")


def test_nothing_is_written_before_something_was_read(tmp_path):
    with pytest.raises(CannotRunError) as stop:
        fetched.write(tmp_path, tmp_path / "out")
    assert stop.value.args == (f"No pages were read in {tmp_path}.", "Run gained-read first.")
