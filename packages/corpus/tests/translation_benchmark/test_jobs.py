import polars as pl
import pyarrow.parquet as pq
import pytest

from pampa_corpus.translation_benchmark import config, generate, jobs
from tests.conftest import FakeBucket


def _published(*rows):
    names = ("model", "benchmark", "corpus_lang", "segment_id", "prompt_template", "dtype", "backend")
    return pl.LazyFrame([dict(zip(names, row, strict=True)) for row in rows])


def test_kept_drops_rows_made_otherwise_than_the_model_runs_now_and_repeats():
    published = _published(
        ("qwen3.8-27b", "t", "fra_Latn", "1", "generic_chat", "bfloat16", "vllm"),  # thinking on (#465)
        ("qwen3.8-27b", "t", "fra_Latn", "2", "qwen_nothink", "bfloat16", "vllm"),
        ("qwen3.8-27b", "t", "fra_Latn", "2", "qwen_nothink", "bfloat16", "vllm"),  # stored twice (#466)
        ("tiny-aya-global", "t", "fra_Latn", "1", "generic_chat", "float16", "vllm"),  # not its dtype
        (config.NLLB, "t", "fra_Latn", "1", "nllb_tag", "float16", "transformers"),  # not the corpus's NLLB
        (config.NLLB, "t", "fra_Latn", "2", "nllb_tag", "float16", "ctranslate2"),
    )
    kept = jobs.kept(published, config.read_models()).collect()
    assert kept.select("model", "segment_id").rows() == [("qwen3.8-27b", "2"), (config.NLLB, "2")]


def test_todo_is_what_a_model_has_no_kept_row_for():
    segments = pl.DataFrame(
        {"benchmark": ["t", "t"], "corpus_lang": ["fra_Latn"] * 2, "segment_id": ["1", "2"]}
    )
    keys = pl.DataFrame(
        {
            "model": ["a", "b"],
            "benchmark": ["t", "t"],
            "corpus_lang": ["fra_Latn"] * 2,
            "segment_id": ["1", "1"],
        }
    )
    assert jobs.todo(segments, keys, "a")["segment_id"].to_list() == ["2"]
    assert jobs.todo(segments, keys, "c")["segment_id"].to_list() == ["1", "2"]


def test_mismatches_are_published_segments_the_test_sets_do_not_hold_as_they_are():
    segments = pl.DataFrame(
        {
            "benchmark": ["t"] * 2,
            "corpus_lang": ["fra_Latn"] * 2,
            "segment_id": ["1", "2"],
            "source": ["a", "b"],
            "reference": ["A", "B"],
        }
    )
    published = pl.LazyFrame(
        {
            "benchmark": ["t"] * 3,
            "corpus_lang": ["fra_Latn"] * 3,
            "segment_id": ["1", "1", "2"],
            "source": ["a", "a", "b"],
            "reference": ["A", "A", "X"],
        }
    )
    assert jobs.mismatches(segments, published)["segment_id"].to_list() == ["2"]


def test_write_scores_writes_one_sorted_file_per_model_and_test_set(tmp_path):
    rows = pl.DataFrame(
        {
            "model": ["b", "a", "a", "a", "a"],
            "benchmark": ["t", "u", "t", "t", "t"],
            "corpus_lang": ["fra_Latn", "fra_Latn", "fra_Latn", "deu_Latn", "fra_Latn"],
            "segment_id": ["1", "1", "10", "50", "9"],
        }
    )
    paths = jobs.write_scores(rows, tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in paths] == [
        "scores/b/t.parquet",
        "scores/a/u.parquet",
        "scores/a/t.parquet",
    ]
    written = pl.read_parquet(paths[2])
    assert written.rows() == [("t", "deu_Latn", "50"), ("t", "fra_Latn", "9"), ("t", "fra_Latn", "10")]
    assert pq.ParquetFile(paths[2]).metadata.row_group(0).column(0).compression == "ZSTD"
    assert jobs.write_scores(rows, tmp_path) == paths  # a second run writes over the first


def test_fetch_gives_the_results_not_yet_scored(tmp_path):
    names = [
        "results/a/t.fra.parquet",
        "results/a/t.deu.parquet",
        "scored/a/t.fra.parquet",
        "results/b/t.fra.parquet",
    ]
    paths = jobs.fetch("results", ["a"], tmp_path, FakeBucket(dict.fromkeys(names, b"x")))
    assert paths == [tmp_path / "results/a/t.deu.parquet"]
    assert paths[0].read_bytes() == b"x"


def test_fetch_gives_every_model_when_none_is_named(tmp_path):
    names = ["scored/a/t.fra.parquet", "scored/b/t.fra.parquet"]
    paths = jobs.fetch("scored", [], tmp_path, FakeBucket(dict.fromkeys(names, b"x")))
    assert paths == [tmp_path / n for n in names]


def test_put_keeps_the_relative_paths(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "t.fra.parquet").write_bytes(b"")
    bucket = FakeBucket()
    jobs.put(tmp_path, "scored", bucket)
    assert bucket.calls == [("put", ["scored/a/t.fra.parquet"])]


@pytest.mark.parametrize("model", ["qwen3.8-27b", config.NLLB])
def test_a_row_made_now_is_never_stale(model, monkeypatch):
    monkeypatch.setenv("CODE_COMMIT", "a" * 40)
    run = generate.provenance(config.model(model), "GPU", [])
    row = pl.LazyFrame(
        [{"model": model, "benchmark": "t", "corpus_lang": "fra_Latn", "segment_id": "1"} | run]
    )
    assert len(jobs.kept(row, config.read_models()).collect()) == 1


def test_new_rows_check_each_scored_shard_and_name_its_model(tmp_path, monkeypatch):
    class Lid:
        def labels(self, texts):
            return ["eng_Latn"] * len(texts)

    monkeypatch.setattr(jobs.corpus_models, "GlotLid", Lid)
    shard = tmp_path / "scored" / "m" / "t.fra_Latn.parquet"
    shard.parent.mkdir(parents=True)
    rows = {"source": ["Salut"], "reference": ["Hi"], "hypothesis": ["Hi"], "finish_reason": ["stop"]}
    pl.DataFrame(rows).write_parquet(shard)
    out = jobs.new_rows([shard])
    assert out.select("model", "chrf_pp", "wrong_language").row(0) == ("m", 100.0, False)


def test_neural_scores_go_to_the_languages_comet_and_metricx_know():
    neural = jobs._neural()
    assert neural["fra_Latn"]
    assert not neural["yor_Latn"]


def test_shards_writes_one_file_per_test_set_and_language_unless_already_to_do_or_done(tmp_path):
    segments = pl.DataFrame(
        {
            "benchmark": ["flores", "flores", "flores", "tatoeba"],
            "corpus_lang": ["fra_Latn", "fra_Latn", "deu_Latn", "fra_Latn"],
            "segment_id": ["1", "2", "1", "9"],
        }
    )
    existing = {"work/m/flores.deu_Latn.parquet", "results/m/tatoeba.fra_Latn.parquet"}
    pairs = jobs.shards(segments, "work/m", existing, tmp_path)
    assert pairs == [(tmp_path / "work/m/flores.fra_Latn.parquet", "work/m/flores.fra_Latn.parquet")]
    assert pl.read_parquet(pairs[0][0])["segment_id"].to_list() == ["1", "2"]


def test_kept_gives_each_segment_once_in_the_published_order_even_when_its_rows_differ():
    settings = ("qwen_nothink", "bfloat16", "vllm")
    rows = [("qwen3.8-27b", "t", "fra_Latn", str(i), *settings) for i in range(100, 0, -1)]
    published = _published(*rows, *rows).with_columns(hypothesis=pl.int_range(pl.len()))
    kept = jobs.kept(published, config.read_models()).collect()
    assert kept["segment_id"].to_list() == [str(i) for i in range(100, 0, -1)]
    assert kept["hypothesis"].to_list() == list(range(100))  # the first of its two rows


def test_shards_go_on_past_one_already_done_and_keep_the_order(tmp_path):
    languages = [f"l{i:02d}_Latn" for i in range(40, 0, -1)]
    segments = pl.DataFrame({"benchmark": "flores", "corpus_lang": languages, "segment_id": "1"})
    done = {f"work/m/flores.{languages[0]}.parquet"}
    paths = [path for _, path in jobs.shards(segments, "work/m", done, tmp_path)]
    assert paths == [f"work/m/flores.{language}.parquet" for language in languages[1:]]


def test_the_shards_come_from_and_go_to_the_benchmark_s_bucket(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(jobs, "Bucket", lambda name: opened.append(name) or FakeBucket())
    jobs.put(tmp_path, "scored")
    jobs.fetch("scored", [], tmp_path)
    assert opened == [jobs.BUCKET] * 2


def test_new_rows_join_shards_whose_columns_differ(tmp_path, monkeypatch, steps):
    lid = type("Lid", (), {"labels": lambda self, texts: ["eng_Latn"] * len(texts)})
    monkeypatch.setattr(jobs.corpus_models, "GlotLid", lid)
    rows = {"source": ["Salut"], "reference": ["Hi"], "hypothesis": ["Hi"], "finish_reason": ["stop"]}
    paths = [tmp_path / "m" / "t.fra_Latn.parquet", tmp_path / "m" / "t.yor_Latn.parquet"]
    paths[0].parent.mkdir()
    pl.DataFrame({**rows, "comet22": [0.5]}).write_parquet(paths[0])
    pl.DataFrame(rows).write_parquet(paths[1])  # COMET-22 does not know Yoruba
    assert jobs.new_rows(paths)["comet22"].to_list() == [0.5, None]
    assert {"scored files checked: started, 2 to do"} <= steps()
