import polars as pl
import pytest
import release

from pampa_corpus.build.assemble import META_COLUMNS
from pampa_corpus.grow import add, split

FOLDER = "data/website/eng_Latn"
FILES = [f"{FOLDER}/train-{i:05d}-of-00002.parquet" for i in range(2)]


def rows(*regions, start=0, source="website", language="eng_Latn"):
    """One published row per region, whose id and url hold its number."""
    made = [release.sentence(source, language, f"Row {i}.", 0) for i in range(start, start + len(regions))]
    return release.rows(made).with_columns(
        region=pl.Series(regions),
        id=pl.Series([f"{source}{r['text']}" for r in made]),
        url=pl.col("text"),
        doc_key=pl.col("text"),
    )


def published_rows(*regions, **kind):
    return rows(*regions, **kind).drop("doc_key")


def new(*regions, start=100, **kind):
    return rows(*regions, start=start, **kind).select(*split.COLUMNS, *META_COLUMNS, "license")


@pytest.fixture
def published(tmp_path):
    """Regions b, b, d and then d, f."""
    tables = published_rows("b", "b", "d"), published_rows("d", "f", start=10)
    for name, table in zip(FILES, tables, strict=True):
        (tmp_path / "in" / name).parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(tmp_path / "in" / name)
    return tables


@pytest.mark.parametrize(("region", "file"), [("a", 0), ("b", 0), ("c", 0), ("d", 1), ("e", 1), ("g", 1)])
def test_a_region_goes_to_the_file_that_holds_it_or_to_the_one_before(region, file):
    assert add.file_of(region, ["b", "d"]) == file


def test_new_rows_join_their_region_and_the_old_ones_do_not_move(published, tmp_path):
    written = add.add(new("a", "b", "c"), tmp_path / "in", tmp_path / "out")
    assert written == [tmp_path / "out" / FILES[0]]
    found = pl.read_parquet(written[0])
    assert found["region"].to_list() == ["a", "b", "b", "b", "c", "d"]
    assert found["text"].to_list() == ["Row 100.", "Row 0.", "Row 1.", "Row 101.", "Row 102.", "Row 2."]
    assert found.filter(pl.col("id").is_in(published[0]["id"].implode())).equals(published[0])
    assert found.schema == published[0].schema
    assert found.filter(text="Row 100.").select("translation", "label_lfm25").row(0) == (None, None)


def test_the_files_of_two_regions_and_of_a_new_language_are_written(published, tmp_path):
    more = pl.concat([new("a", "f"), new("z", start=200, language="fra_Latn")])
    written = add.add(more, tmp_path / "in", tmp_path / "out")
    french = "data/website/fra_Latn/train-00000-of-00001.parquet"
    assert written == [tmp_path / "out" / name for name in (*FILES, french)]
    assert [pl.read_parquet(path).height for path in written] == [4, 3, 1]
    assert pl.read_parquet(written[2]).schema == published[0].schema


def test_a_row_that_is_already_published_is_refused(published, tmp_path):
    with pytest.raises(ValueError, match="have the id of a published one"):
        add.add(new("b", start=0), tmp_path / "in", tmp_path / "out")


def test_a_file_whose_rows_are_not_in_order_of_region_is_refused(published, tmp_path):
    published_rows("d", "b").write_parquet(tmp_path / "in" / FILES[0])
    with pytest.raises(ValueError, match="the published rows changed"):
        add.add(new("b"), tmp_path / "in", tmp_path / "out")


def test_sentences_take_the_places_of_their_document_and_the_licence_of_their_source():
    places = rows("b").select("doc_key", *META_COLUMNS)
    sentences = pl.concat([rows("x"), rows("x", source="wikipedia")]).select(split.COLUMNS)
    found = add.placed(sentences, places)
    assert found["license"].to_list() == ["other", "CC-BY-SA-4.0"]
    assert found["region"].to_list() == ["b", "b"]
    with pytest.raises(ValueError, match=r"^2 documents have no polygon, such as Row 0\.$"):
        add.placed(rows("x", "x").select(split.COLUMNS), places.clear())


def test_the_rows_of_a_region_keep_their_order_in_a_large_file(tmp_path):
    (tmp_path / "in" / FILES[0]).parent.mkdir(parents=True)
    old = published_rows(*["b"] * 3000)
    old.write_parquet(tmp_path / "in" / FILES[0])
    (file,) = add.add(new(*["a", "b", "c"] * 1000, start=3000), tmp_path / "in", tmp_path / "out")
    found = pl.read_parquet(file)
    assert found["region"].is_sorted()
    assert found.filter(region="b")["text"].to_list() == [
        *(f"Row {i}." for i in range(3000)),
        *(f"Row {i}." for i in range(3001, 6000, 3)),
    ]
