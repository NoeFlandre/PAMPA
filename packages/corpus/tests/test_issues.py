"""The column that says which texts are not about their place."""

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from pampa_corpus import cli, issues
from pampa_corpus.build import write

ROWS = pl.DataFrame(
    {
        "id": ["a", "b", "c"],
        "source": ["website"] * 3,
        "url": ["https://x.org", "https://y.org", "https://x.org"],
        "text": ["Play now.", "A meadow.", "Free spins."],
    }
)


def _release(root: Path, *listed: tuple[str, str]) -> Path:
    website = root / "data/website/eng_Latn/train-00000-of-00001.parquet"
    write.write_table(ROWS.to_arrow().replace_schema_metadata({b"model": b"m"}), website, row_group_size=2)
    article = ROWS.with_columns(source=pl.lit("wikipedia"))
    write.write_table(article.to_arrow(), root / "data/wikipedia/eng_Latn/train-00000-of-00001.parquet")
    pages = pl.DataFrame(listed, schema={"url": pl.String, "text_issue": pl.String}, orient="row")
    write.write_table(pages.to_arrow(), root / issues.PAGES)
    return website


def test_each_sentence_of_a_listed_page_gets_its_issue_and_nothing_else_changes(tmp_path):
    website = _release(tmp_path, ("https://x.org", "gambling"), ("https://gone.org", "spam"))
    assert website in issues.issue_column(tmp_path)
    after = pl.read_parquet(website)
    assert after.columns == [*ROWS.columns, "text_issue"]
    assert after.select(ROWS.columns).equals(ROWS)
    assert after["text_issue"].to_list() == ["gambling", None, "gambling"]
    file = pq.ParquetFile(website)
    assert file.metadata.num_row_groups == 2
    assert file.schema_arrow.metadata[b"model"] == b"m"


def test_only_a_web_page_gets_the_issue_and_every_file_gets_the_column(tmp_path):
    _release(tmp_path, ("https://x.org", "gambling"))
    issues.issue_column(tmp_path)
    article = pl.read_parquet(tmp_path / "data/wikipedia")
    assert article.schema["text_issue"] == pl.String
    assert article["text_issue"].null_count() == article.height


def test_a_second_run_follows_the_new_list(tmp_path):
    website = _release(tmp_path, ("https://x.org", "gambling"))
    issues.issue_column(tmp_path)
    pl.DataFrame({"url": ["https://y.org"], "text_issue": ["spam"]}).write_parquet(tmp_path / issues.PAGES)
    result = CliRunner().invoke(cli.app, ["text-issues", "--folder", str(tmp_path)])
    assert result.output.endswith("2 files written\n")
    assert pl.read_parquet(website)["text_issue"].to_list() == [None, "spam", None]


def test_a_page_listed_twice_stops_before_a_file_changes(tmp_path):
    website = _release(tmp_path, ("https://x.org", "gambling"), ("https://x.org", "spam"))
    with pytest.raises(ValueError, match="lists a page twice"):
        issues.issue_column(tmp_path)
    assert pl.read_parquet(website).columns == ROWS.columns


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("modifier - modifier le code - modifier Wikidata ", "edit_footer"),
        ("\u200e modifier - modifier le code - voir Wikidata (aide)", "edit_footer"),
        ("Editar - editar código-fonte - editar Wikidata", "edit_footer"),
        (". muokkaa - muokkaa wikitekstiä - muokkaa", "edit_footer"),
        ("Carte : Autun modifier - modifier le code - modifier Wikidata", None),
        ("modifier le code postal", None),
        ("Editar - Verlag", None),
    ],
)
@pytest.mark.parametrize("source", ["wikipedia", "wikivoyage", "osm_description"])
def test_a_wiki_text_made_only_of_edit_links_is_an_edit_footer(tmp_path, source, text, issue):
    _release(tmp_path)
    file = tmp_path / f"data/{source}/fra_Latn/train-00000-of-00001.parquet"
    write.write_table(ROWS.with_columns(text=pl.lit(text)).to_arrow(), file)
    issues.issue_column(tmp_path)
    expected = None if source == "osm_description" else issue
    assert pl.read_parquet(file)["text_issue"].to_list() == [expected] * 3
