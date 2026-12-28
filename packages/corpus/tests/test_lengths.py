import json

import polars as pl
import pytest

from pampa_corpus import hub, lengths


def _write(root, table: str, frame: pl.DataFrame) -> None:
    folder = root / table
    folder.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(folder / "train-00000-of-00001.parquet")


def test_measure_counts_characters_and_words_of_each_text():
    found = lengths.measure(pl.LazyFrame({"text": ["two words", "é\u00a0b c", ""]}), "text")
    assert found["chars"].to_list() == [9, 5, 0]
    assert found["words"].to_list() == [2, 3, 0]  # a no-break space separates words too


def test_summary_gives_the_percentiles_of_characters_and_words():
    found = lengths.summary(pl.DataFrame({"chars": [10, 20, 30, 40, 200], "words": [1, 2, 3, 4, 50]}))
    assert found["n"] == 5
    assert found["chars_median"] == 30
    assert found["chars_mean"] == pytest.approx(60.0)
    assert found["chars_p10"] == pytest.approx(14.0)
    assert found["words_p90"] == pytest.approx(31.6)
    assert found["share_chars_le_50"] == pytest.approx(0.8)
    assert found["share_words_le_10"] == pytest.approx(0.8)
    limit = lengths.summary(pl.DataFrame({"chars": [50, 51], "words": [10, 11]}))
    assert (limit["share_chars_le_50"], limit["share_words_le_10"]) == (0.5, 0.5)


def test_units_keep_one_row_per_key_and_only_usable_texts(tmp_path, steps):
    _write(
        tmp_path,
        "osm/descriptions",
        pl.DataFrame(
            {
                "description_identity": ["a", "a", "b"],
                "original_text": ["Short", "A second, longer text", "P"],
            }
        ),
    )
    _write(
        tmp_path,
        "website/pages",
        pl.DataFrame(
            {
                "url": ["u", "u", "v"],
                "field": ["website", "contact_website", "website"],
                "text": ["one page", "the same page", "404 not found"],
                "text_status": ["success", "success", "failed"],
            }
        ),
    )
    _write(
        tmp_path,
        "wikipedia/documents",
        pl.DataFrame(
            {"document_id": ["d", "e"], "full_text": ["An article", "   "], "fetch_status": ["ok", "ok"]}
        ),
    )
    _write(tmp_path, "wikipedia/sections", pl.DataFrame({"section_id": ["s"], "text": ["A section"]}))
    found = {(row["source"], row["unit"]): row for row in lengths.table(tmp_path)}
    assert found["OSM descriptions", "tag value"]["n"] == 2  # a one-letter text counts
    assert found["OSM descriptions", "tag value"]["chars_mean"] == 3  # "Short" and "P": a key keeps its first
    assert found["Websites", "page"]["n"] == 2  # one per URL and field
    assert found["Wikipedia", "article"]["n"] == 1  # a blank article is no text
    assert found["Wikipedia", "section"]["n"] == 1
    assert ("Wikivoyage", "article") not in found  # a table that is not there is skipped
    assert {"units of text measured: started, 4 to do"} <= steps()


def test_write_saves_the_table_as_json(tmp_path):
    _write(tmp_path, "wikipedia/sections", pl.DataFrame({"section_id": ["s"], "text": ["A section"]}))
    out = lengths.write(tmp_path, tmp_path / "out" / "nested" / "lengths.json", revision="abc")
    text = out.read_text(encoding="utf-8")
    assert text.startswith('{\n  "revision": "abc",\n  "units": [\n    {')  # indented by two, for diffs
    assert text.endswith("}\n")
    assert lengths.write(tmp_path, out, revision="abc") == out  # writing again replaces the file
    data = json.loads(text)
    assert data["revision"] == "abc"
    assert data["units"][0]["source"] == "Wikipedia"


def test_main_downloads_the_tables_of_the_version_it_is_given(tmp_path, monkeypatch):
    asked = []

    def snapshot(repo, revision, folder, patterns):
        asked.append((repo, revision, folder, patterns))
        texts = pl.DataFrame({"section_id": ["s"], "text": ["A section"]})
        _write(folder / "texts", "wikipedia/sections", texts)
        return folder

    monkeypatch.setattr(hub, "snapshot", snapshot)
    out = lengths.main("v5", tmp_path / "lengths.json", tmp_path / "work")
    patterns = [f"texts/{unit.table}/*" for unit in lengths.UNITS]
    assert asked == [(lengths.REPO, hub.Revision("v5"), tmp_path / "work", patterns)]
    said = json.loads(out.read_text(encoding="utf-8"))
    assert (said["revision"], [unit["unit"] for unit in said["units"]]) == ("v5", ["section"])
