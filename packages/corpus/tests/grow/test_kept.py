import polars as pl

from pampa_corpus.grow import kept

SCHEMA = {"url": pl.String, "text_status": pl.String}


def test_a_run_that_starts_again_reads_only_what_it_lacks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(kept, "SAVED_EVERY", 2)
    file, asked = tmp_path / "pages.parquet", []

    def read(url: str) -> tuple[str, str]:
        if url == "d" and "d" not in asked:
            asked.append(url)
            raise KeyboardInterrupt
        asked.append(url)
        return url, "empty" if url == "a" else "success"

    try:
        kept.kept(file, ["c", "a", "b", "a", "d", "e"], SCHEMA, read)
    except KeyboardInterrupt:
        assert pl.read_parquet(file)["url"].to_list() == ["a", "b"]
    del asked[:2]
    rows = kept.kept(file, ["e", "d", "c", "a"], SCHEMA, read)
    assert rows.rows() == [("a", "empty"), ("c", "success"), ("d", "success"), ("e", "success")]
    assert asked.count("a") == asked.count("b") == 0
    assert "pages: 3 success" in capsys.readouterr().out
    assert kept.kept(tmp_path / "none.parquet", [], SCHEMA, read).columns == ["url", "text_status"]
