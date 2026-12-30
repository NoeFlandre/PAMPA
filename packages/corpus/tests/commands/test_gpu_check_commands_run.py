"""The check of the translation and embedding jobs against the published Corpus."""

from __future__ import annotations

import polars as pl
import pytest
from pampa_common.text_keys import text_key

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
    run("gpu-check-plan", "--revision", "v5.3", "--sample", 20, "--work", tmp_path / "plan")
    assert [len(ready.bucket_files(bucket, "work/check/")) for bucket in BUCKETS] == [gpu_check.SHARDS] * 2
    run("translate-work", "--work", tmp_path / "translate")
    run("embed-work", "--work", tmp_path / "embed")
    told = run("gpu-check-report", "--work", tmp_path / "report")
    assert told.count("PASS") == 6
    assert "FAIL" not in told
    run("gpu-check-clear")
    assert ready.bucket_files(BUCKET, "") == ["model/model.bin"]
    assert ready.bucket_files(embedding.BUCKET, "") == []


def test_the_check_does_not_mix_with_the_work_of_a_release(ready, run, tmp_path):
    options = ("--revision", "v5.3", "--work", tmp_path)
    run("gpu-check-plan", *options, "--broken")
    assert gpu_check.BROKEN in ready.bucket_files(BUCKET, "work/")
    with pytest.raises(SystemExit, match="holds work already"):
        gpu_check.plan(buckets(), "v5.3", tmp_path, 20, 0, broken=False)


@pytest.mark.parametrize("folder", ["work", "claims"])
def test_a_shard_to_do_or_being_done_refuses_the_check(ready, folder):
    embed = buckets()[1]
    embed.create()
    embed.put([(b"", f"{folder}/embeddings/0.parquet")])
    with pytest.raises(SystemExit, match=f"^{embed.id} holds work already"):
        gpu_check._refuse_if_busy(buckets())


def test_only_the_files_of_the_check_are_deleted_wherever_they_are(ready):
    folders = ("", "work/", "claims/", "results/", "crashes/")
    bucket = buckets()[0]
    bucket.put([(b"", f"{folder}{name}/0") for folder in folders for name in ("check", "release")])
    gpu_check.clear((bucket, bucket))
    left = {f"{folder}release/0" for folder in folders}
    assert set(ready.bucket_files(BUCKET, "")) == {*left, "model/model.bin"}


def test_work_that_nobody_did_fails(ready, run, tmp_path):
    run("gpu-check-plan", "--revision", "v5.3", "--work", tmp_path / "plan")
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
            "translation_flags": pl.Series([["invented"], []], dtype=pl.List(pl.String)),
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


def _french(count: int) -> pl.DataFrame:
    """Sentences translated from French."""
    ids = [f"{n:03d}" for n in range(count)]
    return pl.DataFrame({"id": ids, "text": [f"phrase {i}" for i in ids]}).with_columns(
        language=pl.lit("fra_Latn"),
        translation=pl.lit("nllb"),
        translation_language=pl.lit("fra_Latn"),
        text_en=pl.format("sentence {}", "id"),
        translation_flags=pl.lit([], pl.List(pl.String)),
    )


def test_a_seed_always_draws_the_same_sentences():
    rows = _french(100)
    vectors = rows.select(text_key().alias("text_sha256"), vector=pl.concat_list(pl.lit(1.0)))
    draws = (
        lambda seed: gpu_check.translations(rows, 10, seed),
        lambda seed: gpu_check.embedded(rows, vectors, 10, seed),
    )
    for draw in draws:
        assert draw(1).height == 10
        assert draw(1).equals(draw(1))
        assert set(draw(1)["text"]) != set(draw(2)["text"])
    assert gpu_check.embedded(rows, vectors, 10, 1)["folder"].unique().to_list() == ["embeddings"]


def test_a_sentence_that_was_not_translated_is_not_taken():
    rows = _french(2).with_columns(translation=pl.Series(["nllb", "unsupported"]))
    assert gpu_check.translations(rows, 10, 0)["key"].to_list() == [b"000"]


def test_the_shards_hold_every_text_once_without_its_answer(ready, tmp_path):
    bucket = buckets()[0]
    work = pl.DataFrame({"key": [str(n) for n in range(20)], "answer": "x"})
    gpu_check.queue(bucket, work, ["answer"], tmp_path)
    names = bucket.files("work/check/")
    bucket.get([(name, tmp_path / "got" / name) for name in names])
    shards = [pl.read_parquet(tmp_path / "got" / name) for name in names]
    assert [shard.columns for shard in shards] == [["key"]] * gpu_check.SHARDS
    assert sorted(pl.concat(shards)["key"]) == sorted(work["key"])
    assert max(shard.height for shard in shards) == 3
