import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pampa_common.failures import CannotRunError

from pampa_corpus.hub import Revision
from pampa_corpus.translate import assemble, fill, route

FLAGS = pa.large_list(pa.large_string())


def _table(translation):
    table = pa.table(
        {
            "id": ["1", "2", "3"],
            "text": ["Bonjour", "Salut", "Hello"],
            "language": ["fra_Latn", "fra_Latn", "eng_Latn"],
            "source": ["wikipedia"] * 3,
            "text_en": pa.array(["Hello", None, None], pa.large_string()),
            "translation": pa.array(translation, pa.large_string()),
            "translation_language": pa.array(["fra_Latn", None, None], pa.large_string()),
            "translation_flags": pa.array([["truncated"], None, None], FLAGS),
        }
    )
    return table.replace_schema_metadata({b"k": b"v"})


NONE = pl.DataFrame(schema={"id": pl.String, "detected": pl.String})
TRANSLATIONS = pl.DataFrame(
    {"key": [route.key("fra_Latn", "Salut")], "text_en": ["Hi"], "translation_flags": [[]]},
    schema=assemble.TRANSLATIONS_SCHEMA,
)


def test_fill_file_translates_only_the_rows_without_a_translation(tmp_path):
    path = tmp_path / "train-00000-of-00001.parquet"
    pq.write_table(_table(["nllb", None, None]), path, row_group_size=2)
    assert fill.fill_file(path, NONE, TRANSLATIONS)
    new = pq.read_table(path)
    assert new.schema == _table(["nllb", None, None]).schema
    assert new.schema.metadata[b"k"] == b"v"
    assert new.select(
        ["text_en", "translation", "translation_language", "translation_flags"]
    ).to_pylist() == [
        {
            "text_en": "Hello",
            "translation": "nllb",
            "translation_language": "fra_Latn",
            "translation_flags": ["truncated"],
        },
        {"text_en": "Hi", "translation": "nllb", "translation_language": "fra_Latn", "translation_flags": []},
        {
            "text_en": "Hello",
            "translation": "original",
            "translation_language": None,
            "translation_flags": [],
        },
    ]
    meta = pq.ParquetFile(path).metadata
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [2, 1]


def test_fill_file_leaves_a_fully_translated_file_alone(tmp_path):
    path = tmp_path / "a.parquet"
    pq.write_table(_table(["nllb", "nllb", "original"]), path)
    before = path.stat().st_mtime_ns
    assert not fill.fill_file(path, NONE, TRANSLATIONS)
    assert path.stat().st_mtime_ns == before


def test_fill_file_stops_on_a_row_routed_to_nllb_without_its_translation(tmp_path):
    path = tmp_path / "a.parquet"
    pq.write_table(_table(["nllb", None, None]), path)
    with pytest.raises(assemble.MissingTranslationError):
        fill.fill_file(path, NONE, TRANSLATIONS.head(0))


def test_fill_unit_fills_the_units_files_from_its_results(bucket, tmp_path):
    out = tmp_path / "out"
    folder = out / "data" / "wikipedia" / "fra_Latn"
    folder.mkdir(parents=True)
    pq.write_table(_table(["nllb", None, None]), folder / "train-0.parquet")
    pq.write_table(_table(["nllb", "nllb", "original"]), folder / "train-1.parquet")
    TRANSLATIONS.write_parquet(tmp_path / "r.parquet")
    NONE.write_parquet(tmp_path / "o.parquet")
    bucket.data["results/fra_Latn/00000.parquet"] = (tmp_path / "r.parquet").read_bytes()
    bucket.data["routes/fra_Latn.parquet"] = (tmp_path / "o.parquet").read_bytes()
    assert fill.fill_unit("fra_Latn", out, bucket, tmp_path / "scratch") == [folder / "train-0.parquet"]
    assert list((tmp_path / "scratch").iterdir()) == []


def test_fill_all_needs_every_shard_translated(bucket, tmp_path, monkeypatch):
    bucket.data["work/a/0.parquet"] = b""
    monkeypatch.setattr(fill.hub, "snapshot", lambda *a: pytest.fail("downloaded"))
    with pytest.raises(CannotRunError, match=r"^Work shards are left: translation is not finished\.$") as e:
        fill.fill_all(7, bucket, tmp_path / "out", tmp_path / "scratch")
    assert e.value.do == "Run translate-work until none is left."


def test_fill_all_commits_the_filled_files_of_every_unit_to_the_pull_request(
    bucket, tmp_path, monkeypatch, steps
):
    out, scratch, calls = tmp_path / "out", tmp_path / "scratch", []
    monkeypatch.setattr(
        fill.hub, "pull_request_revision", lambda repo, pr: calls.append(("rev", repo, pr)) or Revision("s")
    )
    monkeypatch.setattr(
        fill.hub,
        "list_files",
        lambda repo, rev: calls.append(("ls", repo, rev)) or ["data/w/fra_Latn/a.parquet"],
    )
    monkeypatch.setattr(
        fill.hub,
        "snapshot",
        lambda repo, rev, dest, patterns: calls.append(("get", repo, rev, dest, patterns)),
    )

    def fill_unit(unit, o, b, s):
        calls.append(("fill", unit, b is bucket, s))
        return [o / "data/w/fra_Latn/a.parquet"] if unit == "fra_Latn" else []

    monkeypatch.setattr(fill, "fill_unit", fill_unit)
    monkeypatch.setattr(
        fill.hub, "add_to_pr", lambda repo, pr, files, message: calls.append(("pr", repo, pr, files, message))
    )
    monkeypatch.setattr(fill, "say", lambda line: calls.append(("say", line)))
    assert fill.fill_all(7, bucket, out, scratch) == 1
    assert calls == [
        ("rev", fill.REPO, 7),
        ("ls", fill.REPO, "s"),
        ("get", fill.REPO, "s", out, ["data/*/fra_Latn/*.parquet"]),
        ("fill", "fra_Latn", True, scratch),
        ("say", "fra_Latn: 1 files filled"),
        ("get", fill.REPO, "s", out, ["unlabelled/*.parquet"]),
        ("fill", "unlabelled", True, scratch),
        ("say", "unlabelled: 0 files filled"),
        ("pr", fill.REPO, 7, {"data/w/fra_Latn/a.parquet": out / "data/w/fra_Latn/a.parquet"}, fill.MESSAGE),
    ]
    assert {"units filled: started, 2 to do"} <= steps()
