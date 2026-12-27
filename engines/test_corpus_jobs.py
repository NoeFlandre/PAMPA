"""The Corpus jobs without vLLM or SGLang: vectors, translation, sentences, prompts (`corpus-jobs`)."""

import ctranslate2
import numpy as np
import polars as pl
import pytest
import transformers
from pampa_corpus import embedding, hub, leftovers
from pampa_corpus.label import tokenizer
from pampa_corpus.publish import themes
from pampa_corpus.translate import models as translation
from pampa_corpus.translate import worker

import tiny_models


@pytest.fixture(scope="module")
def nllb(models):
    folder = tiny_models.nllb(models / "nllb")
    # A processor computes in float32 where a GPU uses float16.
    return translation.Nllb(folder, ctranslate2.Translator(str(folder), device="cpu", compute_type="float32"))


@pytest.fixture
def glotlid(models, monkeypatch):
    path = tiny_models.glotlid(models / "glotlid.bin")
    monkeypatch.setattr(hub, "download", lambda *_, **__: path)
    return translation.GlotLid()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_sentences_get_the_vectors_of_harrier(models, dtype):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules

    plain = tiny_models.harrier(models / "harrier")
    folder = str(models / f"harrier-{dtype}")
    pooling = modules.Pooling(tiny_models.SMALL["hidden_size"], pooling_mode="lasttoken")
    SentenceTransformer(modules=[modules.Transformer(str(plain)), pooling, modules.Normalize()]).save(folder)
    texts = ["forest", "a lake by the road", "a text over the token limit " * 40]
    vectors = embedding.encoder(dtype, folder, None, device="cpu")(texts)
    prompted = [themes.PROMPT + text for text in texts]
    expected = tiny_models.harrier_vectors(plain, prompted, themes.MAX_TOKENS).numpy()
    assert (np.sum(vectors * expected, axis=1) > 0.99).all()


def test_a_shard_is_translated_and_its_language_checked(nllb, glotlid):
    work = pl.DataFrame(
        {
            "key": [b"1", b"2", b"3"],
            "text": ["bonjour le monde", "un lac", "ein see"],
            "translation_language": ["fra_Latn", "fra_Latn", "deu_Latn"],
        }
    )
    done = worker.translate_shard(nllb, glotlid.labels, work)
    assert done["key"].to_list() == [b"1", b"2", b"3"]
    assert done["text_en"].null_count() == 0


def test_a_translation_stops_at_its_own_budget(nllb):
    outputs = nllb.translate(["bonjour", "un lac"], "fra_Latn", [3, 9])
    assert outputs[0].tokens <= 3
    assert outputs[1].tokens <= 9


def test_source_tokens_leave_out_the_language_and_the_end(nllb):
    assert nllb.count(["un lac"], "fra_Latn") == [len("_un_lac")]


def test_glotlid_names_the_language(glotlid):
    labels, probabilities = glotlid.predict(["hello the\nworld", "", "bonjour le monde"])
    assert labels == ["eng_Latn", "", "fra_Latn"]
    assert probabilities[1] == 0


def test_the_splitter_keeps_every_letter(models, monkeypatch):
    folder = tiny_models.sat(models / "sat")
    load = transformers.AutoTokenizer.from_pretrained
    monkeypatch.setattr(leftovers, "SAT", str(folder))
    # SaT reads its tokenizer from another repository, which it names itself.
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_, **__: load(folder))
    pages = ["A lake. A forest by the road.", "One sentence"]
    assert ["".join(sentences) for sentences in leftovers._sat()(pages)] == pages


def test_prompts_are_tokenized_as_the_chat_template_writes_them(models):
    folder = tiny_models.chat_tokenizer(models / "chat")
    prompts = ["Is it a forest?", "Is it a lake?"]
    reference = transformers.AutoTokenizer.from_pretrained(folder)
    for template in ({"enable_thinking": True}, tokenizer.CHAT_TEMPLATE_KWARGS):
        texts = [
            reference.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **template
            )
            for prompt in prompts
        ]
        expected = [reference.encode(text, add_special_tokens=False) for text in texts]
        assert tokenizer.chat_encoder(str(folder), None, template)(prompts) == expected
