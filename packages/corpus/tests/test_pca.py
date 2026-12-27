from pathlib import Path
from typing import override

import polars as pl
from pampa_common.digest import sha256_text
from pampa_common.digest import sha256_text as hash_text

from pampa_corpus import bucket as store
from pampa_corpus import pca
from pampa_corpus.publish import report, themes


def _shards(folder: Path, names: list[str]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"")
    return sorted(folder / name for name in names)


def test_pools_pair_each_sentence_shard_with_its_vectors_and_language(tmp_path):
    landuse = [Path("s/a.parquet"), Path("s/b.parquet")]
    translated = [Path("t/0.parquet")]
    vectors = tmp_path / "v"
    _shards(vectors / "embeddings", ["train-a.parquet", "train-b.parquet"])
    _shards(vectors / "embeddings_en", ["train-0.parquet"])
    (landuse_pool, translated_pool) = pca.pools(landuse, translated, vectors)
    assert landuse_pool[:2] == ("landuse", landuse)
    assert landuse_pool[3] == ["", ""]
    name, sentences, vector_files, languages = translated_pool
    assert name == "english_pool"
    assert sentences == [*landuse, *translated]
    assert [p.name for p in vector_files] == ["train-a.parquet", "train-b.parquet", "train-0.parquet"]
    assert languages == ["eng_Latn", "eng_Latn", ""]


def _data():
    """a, b: one French text; c: English; d: not relevant. Translations: b passes, a and e are flagged."""
    return pl.LazyFrame(
        {
            "id": ["b", "a", "c", "d", "e"],
            "text": ["x", "x", "y", "z", "w"],
            "language": ["fra_Latn", "fra_Latn", "eng_Latn", "fra_Latn", "deu_Latn"],
            "lat": [2.0, 1.0, 3.0, 4.0, 5.0],
            "lon": [0.0, 0.0, 0.0, 0.0, 0.0],
            "landuse": [True, True, True, False, True],
            "translation": ["nllb", "nllb", "original", "nllb", "nllb"],
            "text_en": ["x en", "x en", "c", "d en", "y en"],
            "translation_flags": [[], ["wrong_language"], None, [], ["length_ratio_outlier", "truncated"]],
        }
    )


def test_originals_place_each_relevant_text_once_by_its_smallest_id(tmp_path):
    assert pca.originals(_data(), tmp_path).rows() == [
        (sha256_text("x"), "fra_Latn", 1.0, 0.0),
        (sha256_text("y"), "eng_Latn", 3.0, 0.0),
        (sha256_text("w"), "deu_Latn", 5.0, 0.0),
    ]


def test_translations_keep_the_passing_ones_keyed_by_the_hash_of_text_en(tmp_path):
    # "x en" is flagged on a, not on b: it keeps b's place; "y en" fails a check on its only row.
    assert pca.translations(_data(), tmp_path).rows() == [(sha256_text("x en"), "eng_Latn", 2.0, 0.0)]


def test_aligned_lines_the_places_up_with_each_vectors_file(tmp_path):
    folder = tmp_path / "embeddings"
    folder.mkdir()
    keys = [sha256_text("y"), sha256_text("q"), sha256_text("x")]
    pl.DataFrame({"text_sha256": keys, "vector": [[0.0]] * 3}).write_parquet(folder / "train-0.parquet")
    places = pca.originals(_data(), tmp_path)
    (shard,) = pca.aligned(places, [folder / "train-0.parquet"], tmp_path / "out")
    assert pl.read_parquet(shard)["id"].to_list() == [sha256_text("y"), sha256_text("x")]


def test_sentence_shards_line_up_both_folders(tmp_path):
    for folder, key, keys in (
        ("embeddings", "text_sha256", [sha256_text("x")]),
        ("embeddings_en", "text_en_sha256", [sha256_text("x en")]),
    ):
        (tmp_path / "v" / folder).mkdir(parents=True)
        pl.DataFrame({key: keys, "vector": [[0.0]]}).write_parquet(
            tmp_path / "v" / folder / "train-00000.parquet"
        )
    landuse, translated = pca.sentence_shards(_data(), tmp_path / "v", tmp_path / "s")
    assert pl.read_parquet(landuse[0])["lat"].to_list() == [1.0]
    assert pl.read_parquet(translated[0])["lat"].to_list() == [2.0]


def test_fetch_themes_brings_each_corpus_outputs_back(tmp_path, monkeypatch):
    calls = []

    class Bucket(store.Bucket):
        @override
        def files(self, prefix):
            return [f"{prefix}summary.json"]

        @override
        def get(self, files):
            calls.append(files)

    pca.fetch_themes(tmp_path, Bucket())
    assert calls == [
        [(f"themes/{corpus.name}/summary.json", tmp_path / "themes" / corpus.name / "summary.json")]
        for corpus in pca.CORPORA
    ]


def test_corpora_are_the_landuse_and_the_english_pool():
    assert pca.CORPORA == (themes.LANDUSE, themes.ENGLISH_POOL)
    assert themes.ENGLISH_POOL.only_language == ""


def test_originals_key_each_relevant_text_by_the_hash_of_its_text(tmp_path):

    rows = pl.LazyFrame(
        {
            "id": ["b", "a", "c"],
            "text": ["x", "x", "y"],
            "language": ["fra_Latn", "fra_Latn", "eng_Latn"],
            "lat": [2.0, 1.0, 3.0],
            "lon": [0.0, 0.0, 0.0],
            "landuse": [True, True, True],
        }
    )
    places = pca.originals(rows, tmp_path)
    assert places["id"].to_list() == [hash_text("x"), hash_text("y")]
    assert places["lat"].to_list() == [1.0, 3.0]


def test_translations_without_flags_pass_and_come_once_in_the_order_of_their_ids(tmp_path):
    ids = [f"{i:03d}" for i in range(200, 0, -1)]
    rows = pl.LazyFrame(
        {
            "id": ids,
            "lat": [float(i) for i in ids],
            "text_en": [f"text {int(i) % 100}" for i in ids],  # each text on two rows
            "lon": 0.0,
            "landuse": True,
            "translation": "nllb",
            "translation_flags": None,
        },
        schema_overrides={"translation_flags": pl.List(pl.String)},
    )
    places = pca.translations(rows, tmp_path)
    assert places["lat"].to_list() == [float(i) for i in range(1, 101)]  # at its smallest id
    assert places["id"].to_list() == [sha256_text(f"text {i % 100}") for i in range(1, 101)]


def test_the_card_s_files_come_with_the_vectors_counted_not_downloaded(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        pca.next_release, "fetch_release", lambda out, work, release: calls.append((out, work, release))
    )
    monkeypatch.setattr(pca.hub, "revision_of", lambda repo, ref: f"commit of {ref}")
    monkeypatch.setattr(
        pca.hub, "snapshot", lambda repo, rev, out, patterns: calls.append((rev, out, patterns))
    )
    monkeypatch.setattr(
        pca.hub, "count_rows", lambda repo, rev, folder: {"embeddings": 3, "embeddings_en": 2}[folder]
    )
    pca._fetch_counted("v1", tmp_path / "out", tmp_path)
    decisions = ["labels/lfm25/decisions.parquet", "labels/gemma4/decisions.parquet"]
    assert calls == [
        (tmp_path / "out", tmp_path, "v1"),
        ("commit of v1", tmp_path / "out", decisions),
    ]
    assert report.vector_counts(tmp_path) == {"embeddings": 3, "embeddings_en": 2}


def test_a_text_is_keyed_by_its_sha256():
    assert pca._hashed(pl.Series(["été", "b"])).to_list() == [sha256_text("été"), sha256_text("b")]
