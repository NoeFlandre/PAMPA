from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pyarrow.parquet as pq

from pampa_corpus.build import write
from pampa_corpus.tables import TRANSLATION_FIELDS
from pampa_corpus.translate import invented, recheck
from pampa_corpus.translate.invented import Habits

NO_HABITS = Habits(frozenset(), pl.DataFrame(schema={"opening": pl.String, "share": pl.Float64}))
SCHEMA = {
    "id": pl.String,
    "text": pl.String,
    "text_en": pl.String,
    "translation": pl.String,
    "translation_language": pl.String,
    "translation_flags": pl.List(pl.String),
}
ROWS = pl.DataFrame(
    [
        ("a", "12 ha", "12 acres", "nllb", "deu_Latn", ["truncated"]),
        ("b", "12 ha", "12 ha", "original", None, []),
        ("c", "52° 28′ N 12", "The table shows the 13", "nllb", "deu_Latn", []),
        ("d", "Guten Tag", "Good day", "nllb", "deu_Latn", ["invented", "wrong_language"]),
        ("e", "Quid", None, "unsupported", None, None),
    ],
    schema=SCHEMA,
    orient="row",
)
FLAGS = [["truncated", "unit_changed"], [], ["invented"], ["wrong_language"], None]


def test_the_flags_of_the_jobs_stay_and_those_of_the_checks_are_made_again():
    assert recheck.checked(ROWS, NO_HABITS).to_list() == FLAGS


def test_the_table_lists_every_name_of_the_checks():
    (values,) = (c.values for f in TRANSLATION_FIELDS for c in f.columns if c.name == "translation_flags")
    assert set(recheck.ADDED) < set(values)


def test_check_changes_the_flags_of_a_release_and_nothing_else(tmp_path, monkeypatch, steps):
    for module in (invented, recheck):
        monkeypatch.setattr(module, "ProcessPoolExecutor", lambda workers, **_: ThreadPoolExecutor(workers))
    path = tmp_path / "data" / "website" / "deu_Latn" / "train-0.parquet"
    write.write_table(ROWS.to_arrow().replace_schema_metadata({b"k": b"v"}), path, row_group_size=2)
    right = path.with_name("train-1.parquet")
    write.write_table(ROWS[1:2].to_arrow(), right, row_group_size=2)
    before = right.stat().st_mtime_ns
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert recheck.check([path, right], scratch, 2) == 1
    after = pl.read_parquet(path)
    assert after["translation_flags"].to_list() == FLAGS
    assert after.drop("translation_flags").equals(ROWS.drop("translation_flags"))
    file = pq.ParquetFile(path)
    assert file.schema_arrow.metadata[b"k"] == b"v"
    assert file.metadata.num_row_groups == 3
    assert right.stat().st_mtime_ns == before
    assert recheck.check([path, right], scratch, 2) == 0
    assert "files checked: started, 2 to do" in steps()
