import re
from types import SimpleNamespace

import polars as pl
import pytest
from pampa_common.failures import CannotRunError

from pampa_corpus.translate.worker import Output
from pampa_corpus.translation_benchmark import config, generate
from pampa_corpus.translation_benchmark import prompts as made_by

from .test_prompts import Tokenizer


def _segments(*rows):
    names = ("benchmark", "corpus_lang", "bench_lang", "segment_id", "source", "reference")
    return pl.DataFrame([dict(zip(names, row, strict=True)) for row in rows])


class Llm:
    def __init__(self):
        self.calls = []

    def get_tokenizer(self):
        return Tokenizer()

    def generate(self, prompts, params, *, use_tqdm):
        assert use_tqdm is False  # a job's log holds no progress bars
        self.calls.append((prompts, params))
        done = SimpleNamespace(text="<think>hmm</think> Hello", token_ids=[1, 2, 3], finish_reason="stop")
        cut = SimpleNamespace(text="Hello wo", token_ids=[1] * 32, finish_reason=None)
        return [SimpleNamespace(outputs=[done if i == 0 else cut]) for i in range(len(prompts))]


def test_with_vllm_translates_each_segment_greedily_within_its_budget():
    llm = Llm()
    segments = _segments(
        ("flores", "deu_Latn", "deu_Latn", "0", "Hallo", "Hello"),
        ("flores", "ckb_Arab", "ckb", "1", "Silav", "Hi"),
    )
    model = config.model("translategemma-4b-it")
    out = generate.with_vllm(llm, model, segments, {"deu_Latn": "de"}, sampling=lambda b, s: (b, s))
    assert out["hypothesis"].to_list() == ["Hello", "Hello wo"]
    assert out["raw_hypothesis"][0] == "<think>hmm</think> Hello"
    assert out["finish_reason"].to_list() == ["stop", ""]
    assert out["output_tokens"].to_list() == [3, 32]
    assert out["max_new_tokens"].to_list() == [32, 32]
    asked = [
        made_by.prompt(model.prompt, Tokenizer(), "Hallo", "de"),
        made_by.prompt(model.prompt, Tokenizer(), "Silav", None),
    ]
    assert out["prompt_sha256"].to_list() == [p.sha256 for p in asked]
    prompts, params = llm.calls[0]
    assert [p["prompt_token_ids"] for p in prompts] == [
        Tokenizer().encode(p.text, add_special_tokens=p.special_tokens) for p in asked
    ]
    assert params == [(32, ()), (32, ())]
    assert prompts[1]["prompt_token_ids"][0] == len(
        "<bos><start_of_turn>user"
    )  # ckb has no code: the plain turn


class Nllb:
    def __init__(self):
        self.languages = []

    def count(self, texts, language):
        return [len(t.split()) for t in texts]

    def translate(self, texts, language, budgets):
        self.languages.append(language)
        return [Output(f"{language}:{t}", 32 if t == "long" else 5) for t in texts]


def test_with_nllb_uses_the_corpus_codes_and_leaves_out_unknown_languages():
    nllb = Nllb()
    segments = _segments(
        ("f", "fas_Arab", "pes", "0", "salam", "hi"),
        ("f", "srp_Latn", "srp", "1", "ljubav", "love"),
        ("f", "fry_Latn", "fry", "2", "hoi", "hi"),
        ("f", "cmn_Hani", "zho", "3", "这个", "this"),
        ("f", "fas_Arab", "pes", "4", "long", "x"),
    )
    out = generate.with_nllb(nllb, segments)
    assert nllb.languages == ["pes_Arab", "srp_Cyrl", "zho_Hans"]
    assert out["segment_id"].to_list() == ["0", "4", "1", "3"]
    assert out["hypothesis"].to_list() == [
        "pes_Arab:salam",
        "pes_Arab:long",
        "srp_Cyrl:љубав",
        "zho_Hans:这个",
    ]
    assert out["finish_reason"].to_list() == ["stop", "length", "stop", "stop"]
    assert out["max_new_tokens"].to_list() == [32, 32, 32, 32]  # "long" stops right at its budget
    assert out["output_tokens"].to_list() == [5, 32, 5, 5]
    assert out["raw_hypothesis"].to_list() == out["hypothesis"].to_list()
    sent = [said.replace(":", "\n", 1) for said in out["hypothesis"]]  # the fake echoes code and text
    assert out["prompt_sha256"].to_list() == [made_by.Prompt(text).sha256 for text in sent]
    assert out.columns == [*segments.columns, *generate.GENERATED]


def test_with_nllb_of_only_unknown_languages_is_empty_with_the_columns():
    out = generate.with_nllb(Nllb(), _segments(("f", "fry_Latn", "fry", "0", "hoi", "hi")))
    assert out.is_empty()
    assert set(generate.GENERATED) <= set(out.columns)


def test_provenance_records_the_run(monkeypatch):
    monkeypatch.setenv("CODE_COMMIT", "a" * 40)
    monkeypatch.setenv("OAR_JOB_ID", "42")
    monkeypatch.setattr(generate.platform, "node", lambda: "chuc-3")
    monkeypatch.setattr(generate, "version", lambda name: {"polars": "2.2", "vllm": "0.9"}[name])
    nllb = generate.provenance(config.model(config.NLLB), "GPU", ["polars", "vllm"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", nllb.pop("generated_at"))
    assert nllb == {
        "cached": False,
        "model_repo": "facebook/nllb-200-3.3B",
        "model_revision": config.model(config.NLLB).revision,
        "prompt_template": "nllb_tag",
        "prompt_version": "6",
        "decoding": "greedy",
        "seed": 0,
        "budget_ratio": 3.0,
        "budget_floor": 32,
        "budget_ceiling": 1020,
        "thinking": "not_applicable",
        "dtype": "float16",
        "backend": "ctranslate2",
        "software": "polars=2.2; vllm=0.9",
        "gpu": "GPU",
        "node": "chuc-3",
        "job_id": "42",
        "code_commit": "a" * 40,
    }
    monkeypatch.delenv("OAR_JOB_ID")
    qwen = generate.provenance(config.model("qwen3.8-27b"), "GPU", [])
    assert (qwen["backend"], qwen["dtype"], qwen["prompt_template"], qwen["prompt_version"]) == (
        "vllm",
        "bfloat16",
        "qwen_nothink",
        "5",
    )
    assert (qwen["budget_ceiling"], qwen["job_id"]) == (2048, "")  # not run by a job


def test_an_unknown_model_is_refused():
    with pytest.raises(CannotRunError, match=r"^No model 'gpt' in the benchmark\.$") as error:
        config.model("gpt")
    assert error.value.do == f"Pick one of: {', '.join(config.read_models()['model'])}."
