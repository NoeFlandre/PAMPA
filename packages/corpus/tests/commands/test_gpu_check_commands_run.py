"""The check of the translation and embedding jobs against the published Corpus."""

from __future__ import annotations

import polars as pl
import pytest

from pampa_corpus import embedding, gpu_check
from pampa_corpus.bucket import BUCKET, Bucket

BUCKETS = (BUCKET, embedding.BUCKET)


def buckets() -> tuple[Bucket, Bucket]:
    """The buckets of both jobs."""
    return Bucket(), Bucket(embedding.BUCKET)


@pytest.fixture
def ready(published, run, tmp_path):
    """The converted model in the bucket."""
    model = tmp_path / "nllb"
    model.mkdir()
    (model / "model.bin").write_bytes(b"NLLB")
    run("translate-upload-model", model)
    return published


def test_published_sentences_are_done_again_and_compared(ready, run, tmp_path):
    run("gpu-check-plan", "--release", "v5.3", "--sentences", 20, "--scratch", tmp_path / "plan")
    assert [len(ready.bucket_files(bucket, "work/check/")) for bucket in BUCKETS] == [gpu_check.SHARDS] * 2
    run("translate-work", "--scratch", tmp_path / "translate")
    run("embed-work", "--scratch", tmp_path / "embed")
    told = run("gpu-check-report", "--scratch", tmp_path / "report")
    assert told.count("PASS") == 6
    assert "FAIL" not in told
    run("gpu-check-clear")
    assert ready.bucket_files(BUCKET, "") == ["model/model.bin"]
    assert ready.bucket_files(embedding.BUCKET, "") == []


def test_the_check_does_not_mix_with_the_work_of_a_release(ready, run, tmp_path):
    options = ("--release", "v5.3", "--scratch", tmp_path)
    run("gpu-check-plan", *options, "--broken")
    assert gpu_check.BROKEN in ready.bucket_files(BUCKET, "work/")
    with pytest.raises(SystemExit, match="holds work already"):
        gpu_check.plan(buckets(), "v5.3", tmp_path, 20, 0, broken=False)


def test_work_that_nobody_did_fails(ready, run, tmp_path):
    run("gpu-check-plan", "--release", "v5.3", "--scratch", tmp_path / "plan")
    found = gpu_check.report(buckets(), tmp_path / "report")
    assert [mark.what for mark in found if not mark.passes] == [
        "sentences translated",
        "translations the same as published",
        "translation flags the same as published",
        "texts embedded",
        "lowest cosine with the published vector",
        "mean cosine with the published vector",
    ]


def test_a_changed_answer_is_counted():
    known = pl.DataFrame(
        {
            "key": [b"a", b"b"],
            "text_en": ["A", "B"],
            "translation_flags": pl.Series([[], []], dtype=pl.List(pl.String)),
        }
    )
    made = known.with_columns(
        text_en=pl.Series(["A", "C"]),
        translation_flags=pl.Series([[], ["truncated"]], dtype=pl.List(pl.String)),
    )
    assert [mark.value for mark in gpu_check.compare_translations(known, made)] == [1.0, 0.5, 0.5]
    known = pl.DataFrame({"key": ["a", "b"]}).with_columns(
        vector=pl.Series([[1.0, 0.0], [0.0, 2.0]], dtype=pl.Array(pl.Float32, 2))
    )
    made = known.with_columns(vector=pl.Series([[1.0, 0.0], [2.0, 0.0]], dtype=pl.Array(pl.Float32, 2)))
    assert [mark.value for mark in gpu_check.compare_vectors(known, made)] == [1.0, 0.0, 0.5]


def test_the_largest_languages_but_english_are_read():
    names = [
        "data/website/eng_Latn/train-00000-of-00020.parquet",
        "data/website/fra_Latn/train-00000-of-00003.parquet",
        "data/website/fra_Latn/train-00001-of-00003.parquet",
        *(f"data/wikipedia/{code}/train-00000-of-0000{n}.parquet" for n, code in enumerate("abcd", 1)),
        "embeddings/train-00000-of-00198.parquet",
    ]
    assert [name.split("/")[2] for name in gpu_check.data_files(names)] == ["d", "fra_Latn", "c", "b"]


def test_only_a_text_translated_from_its_own_language_is_taken():
    rows = pl.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "text": ["un", "deux", "un", "three"],
            "language": ["fra_Latn", "srp_Latn", "fra_Latn", "eng_Latn"],
            "translation": ["nllb", "nllb", "nllb", "original"],
            "translation_language": ["fra_Latn", "srp_Cyrl", "fra_Latn", None],
            "text_en": ["one", "two", "one", "three"],
            "translation_flags": pl.Series([[]] * 4, dtype=pl.List(pl.String)),
        }
    )
    assert gpu_check.translations(rows, 10, 0)["key"].to_list() == [b"1"]
