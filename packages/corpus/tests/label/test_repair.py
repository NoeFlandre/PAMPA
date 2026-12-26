import asyncio

import polars as pl
import pytest
from pampa_common.digest import sha256_text

from pampa_corpus.label import attach, config, prompt, repair
from pampa_corpus.label.engine import ContextLengthExceededError
from pampa_corpus.label.parse import GEMMA

from .fakes import FakeEngine, completion


class Encoder:
    """Stand-in tokenizer: each distinct rendered prompt becomes one token id."""

    def __init__(self):
        self.ids = {}

    def __call__(self, prompts):
        return [[self.ids.setdefault(p, len(self.ids))] for p in prompts]

    def key(self, text):
        return tuple(self([prompt.render(prompt.text(), text)])[0])


def truncated(text):
    return {"text": text, "meta_info": {"finish_reason": {"type": "length"}, "completion_tokens": 4096}}


def row(text):
    return {"text_sha256": sha256_text(text), "text": text}


def resolve(engine, rows, rnd, encode):
    return asyncio.run(repair.resolve(engine, rows, rnd, encode)).to_dicts()


def test_stored_outputs_are_read_again_with_the_round_s_markers():
    raw = pl.DataFrame(
        {
            "text_sha256": ["a", "b", "c", "d"],
            "raw_output": ["no", "<|channel>thought\nfields<channel|>yes", "<|channel>thought\nhm", "no"],
            "truncated": [False, False, False, True],
        }
    )
    assert repair.reread(raw, GEMMA).rows() == [
        ("a", "no", None, "direct"),
        ("b", "yes", None, "reasoned"),
        ("c", "failed", "unclosed_think", None),
        ("d", "failed", "truncated", None),
    ]
    assert repair.reread(raw.clear(), GEMMA).schema == repair.REREAD


def test_failed_texts_are_the_distinct_texts_lfm_could_not_label():
    unlabelled = pl.LazyFrame(
        {
            "text": ["Forest.", "Forest.", "Page.", "Lake."],
            "status": ["failed", "failed", "unsplit", "failed"],
            "failure_reason": ["truncated", "no_label", None, "no_label"],
        }
    )
    texts = repair.failed_texts(unlabelled).collect().sort("text")
    assert texts["text"].to_list() == ["Forest.", "Lake."]  # once, even when it failed in two ways
    assert texts["text_sha256"].to_list() == [sha256_text("Forest."), sha256_text("Lake.")]
    assert texts["failure_reason"][1] == "no_label"


def test_todo_is_each_text_and_its_hash():
    texts = pl.LazyFrame({"text": ["A."], "failure_reason": ["truncated"], "text_sha256": ["a"]})
    assert repair.todo(texts).collect().rows() == [("a", "A.")]
    assert repair.todo(texts).collect().schema == repair.TODO


def test_shares_split_the_texts_by_hash_without_overlap():
    frame = pl.LazyFrame({"text_sha256": [sha256_text(str(i)) for i in range(50)]})
    parts = [set(repair.share(frame, k, 3).collect()["text_sha256"]) for k in range(3)]
    assert set.union(*parts) == set(frame.collect()["text_sha256"])
    assert sum(len(p) for p in parts) == 50
    assert all(parts)
    # Every job must cut the texts the same way: by the number their first eight hex digits write.
    assert parts[1] == {key for key in frame.collect()["text_sha256"] if int(key[:8], 16) % 3 == 1}


def test_gemma_answers_directly_and_its_output_is_kept_whole():
    encode = Encoder()
    engine = FakeEngine({encode.key("Forest."): completion("no", tokens=1)})
    (result,) = resolve(engine, [row("Forest.")], repair.ROUNDS["gemma4"], encode)
    assert result == {
        "text_sha256": sha256_text("Forest."),
        "raw_output": "no",
        "finish_reason": "stop",
        "generated_tokens": 1,
        "decision": "no",
        "failure": None,
        "answer": "direct",
    }
    assert engine.samplings == [None]  # the round's own sampling, set on its engine


def test_an_output_that_runs_out_of_tokens_stays_failed_and_is_not_forced():
    encode = Encoder()
    engine = FakeEngine({encode.key("Lake."): truncated("<|channel>thought\nlong")})
    (lake,) = resolve(engine, [row("Lake.")], repair.ROUNDS["gemma4"], encode)
    assert (lake["decision"], lake["failure"], lake["answer"]) == ("failed", "truncated", None)
    assert len(engine.calls) == 1


def test_a_prompt_too_long_fails_as_too_long():
    encode = Encoder()
    engine = FakeEngine({encode.key("Forest."): ContextLengthExceededError(9, 8)})
    (result,) = resolve(engine, [row("Forest.")], repair.ROUNDS["lfm25"], encode)
    assert (result["decision"], result["failure"]) == ("failed", "input_too_long")


def test_the_rounds_repair_in_their_benchmarked_modes():
    gemma, lfm = repair.ROUNDS["gemma4"], repair.ROUNDS["lfm25"]
    assert (gemma.template, gemma.sampling) == (config.GEMMA_TEMPLATE, config.GEMMA_SAMPLING)
    assert lfm.sampling == config.LFM_RETRY_SAMPLING


def test_at_most_the_engine_s_running_requests_are_in_flight():
    encode = Encoder()
    texts = [f"Forest {i}." for i in range(6)]
    engine = FakeEngine({encode.key(t): completion("x</think>yes") for t in texts})
    engine.delays = dict.fromkeys(engine.replies, 0.01)
    rnd = repair.variant(repair.ROUNDS["lfm25"], running=2)
    resolve(engine, [row(t) for t in texts], rnd, encode)
    assert engine.peak == 2


def test_with_the_engine_s_own_running_requests_every_request_is_sent_at_once():
    assert repair.window({}, 300) == 300
    assert repair.window({}, 0) == 1
    assert repair.window({"max_running_requests": 64}, 300) == 64


def test_a_variant_changes_only_the_running_requests_and_the_draft():
    gemma = repair.ROUNDS["gemma4"]
    faster = repair.variant(gemma, running=128, draft=True)
    assert faster.engine == {**gemma.engine, "max_running_requests": 128, **config.GEMMA_DRAFT}
    assert (faster.template, faster.sampling, faster.markers) == (
        gemma.template,
        gemma.sampling,
        gemma.markers,
    )
    assert "max_running_requests" not in repair.variant(gemma, running=None).engine
    assert repair.variant(gemma, running=64) == gemma


def test_only_gemma_takes_the_multi_token_prediction_draft():
    with pytest.raises(KeyError, match=r"LFM2\.5"):
        repair.variant(repair.ROUNDS["lfm25"], running=64, draft=True)


def test_speed_is_texts_and_generated_tokens_per_second():
    results = pl.DataFrame({"generated_tokens": [100, 300, None]})
    assert repair.speed(results, 2.0) == {
        "seconds": 2.0,
        "texts_per_s": 1.5,
        "generated_tokens_per_s": 200.0,
    }


def test_rounds_are_the_published_folders():
    assert (repair.ROUNDS["lfm25"].name, repair.ROUNDS["gemma4"].name) == (attach.CURRENT, attach.GEMMA)


def test_work_writes_the_results_and_counts_what_is_still_failed(tmp_path):
    encode = Encoder()
    answers = {"Forest.": "yes", "Lake.": "?", "Field.": "no"}
    pl.DataFrame([row(text) for text in answers], schema=repair.TODO).write_parquet(tmp_path / "todo.parquet")
    engine = FakeEngine({encode.key(text): completion(f"x</think>{said}") for text, said in answers.items()})
    failed = repair.work(
        tmp_path / "todo.parquet", tmp_path / "out" / "r.parquet", engine, repair.ROUNDS["lfm25"], encode
    )
    assert failed == 1
    assert pl.read_parquet(tmp_path / "out" / "r.parquet")["decision"].to_list() == ["yes", "failed", "no"]


def test_each_shard_stages_one_file_per_kind_and_takes_every_count_th_file():
    assert repair.staged_name("lfm25", 3, 64) == "repair/lfm25/shard-00003-of-00064.parquet"
    assert repair.mine(list("abcdefg"), 1, 3) == ["b", "e"]


def failed():
    return pl.LazyFrame(
        {
            "text": ["Forest.", "Lake.", "Field."],
            "failure_reason": ["truncated", "truncated", "no_label"],
            "text_sha256": ["a", "b", "c"],
        }
    )


def test_the_benchmark_is_every_item_with_its_label_and_whether_lfm_ran_out():
    items = pl.DataFrame({"item_id": ["i", "j"], "sentence": ["A", "B"], "label": ["yes", "no"]})
    predictions = pl.DataFrame(
        {
            "run": [repair.BENCHMARK_RUN, repair.BENCHMARK_RUN, "other-model"],
            "item_id": ["i", "j", "j"],
            "truncated": [True, False, True],  # another model's cut items don't count
        }
    )
    rows = repair.benchmark_rows(items, predictions)
    assert rows.rows() == [("i", "A", "yes", True), ("j", "B", "no", False)]
    assert rows.select(repair.TODO.names()).schema == repair.TODO


def test_a_mode_is_scored_on_every_item_and_on_the_cut_ones_an_unanswered_item_counting_wrong():
    rows = pl.DataFrame(
        {
            "text_sha256": ["i", "j", "k", "l"],
            "expected": ["yes", "no", "no", "yes"],
            "cut": [True, True, False, False],
        }
    )
    results = pl.DataFrame(
        {
            "text_sha256": ["i", "j", "k", "l"],
            "decision": ["yes", "failed", "no", "yes"],
            "failure": [None, "truncated", None, None],
        }
    )
    report = repair.benchmark_report(rows, results)
    assert report["all"] == {
        "items": 4,
        "no_answer_rate": 0.25,
        "truncated_rate": 0.25,
        "accuracy": 0.75,
        "balanced_accuracy": 0.75,
        "by_label": {"no": 0.5, "yes": 1.0},
    }
    assert (report["cut"]["items"], report["cut"]["balanced_accuracy"]) == (2, 0.5)


def test_gemma_can_also_be_scored_without_thinking():
    direct = repair.MODES["gemma4-direct"]
    assert (direct.template, direct.sampling) == (config.GEMMA_DIRECT_TEMPLATE, config.GEMMA_DIRECT_SAMPLING)
    assert set(repair.MODES) == {"lfm25", "gemma4", "gemma4-direct"}


def test_best_prefers_a_decided_verdict_then_the_latest_failure():
    results = pl.LazyFrame(
        {
            "text_sha256": ["a", "a", "b", "b", "c", "c"],
            "decision": ["failed", "yes", "failed", "failed", "no", "failed"],
            "failure": ["truncated", None, "truncated", "no_label", None, "truncated"],
            "answer": [None, "reasoned", None, None, "direct", None],
        }
    )
    assert repair.best(results).collect().sort("text_sha256").rows() == [
        ("a", "yes", None, "reasoned"),
        ("b", "failed", "no_label", None),
        ("c", "no", None, "direct"),
    ]


def test_undecided_texts_are_those_no_verdict_decides(tmp_path):
    texts = pl.LazyFrame({"text_sha256": ["a", "b", "c", "c"], "text": ["A", "B", "C", "C again"]})
    verdicts = pl.LazyFrame({"text_sha256": ["a", "b"], "decision": ["yes", "failed"]})
    left = repair.undecided(texts, verdicts).collect().sort("text_sha256")
    assert left["text_sha256"].to_list() == ["b", "c"]  # each hash once


def test_staged_verdicts_are_read_kind_by_kind_and_reduced_to_the_best(tmp_path):
    for kind, decision in (("gemma4-reread", "failed"), ("gemma4", "yes")):
        folder = tmp_path / "repair" / kind
        folder.mkdir(parents=True)
        frame = {
            "text_sha256": ["a"],
            "decision": [decision],
            "failure": [None],
            "answer": ["direct"],
            "x": [1],
        }
        pl.DataFrame(frame).write_parquet(folder / "shard-00000-of-00001.parquet")
    assert repair.staged(tmp_path, repair.KINDS["gemma4"]).collect().rows() == [("a", "yes", None, "direct")]


def test_staged_verdicts_of_a_round_with_nothing_staged_are_none(tmp_path):
    assert repair.staged(tmp_path, repair.KINDS["lfm25"]).collect().height == 0
