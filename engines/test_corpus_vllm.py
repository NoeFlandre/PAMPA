"""The translation benchmark's models on vLLM (`corpus-vllm`), with Gemma 4 for all of them."""

import dataclasses

import polars as pl
from pampa_corpus.translation_benchmark import config, generate

import tiny_models


def test_segments_are_translated_with_the_benchmark_s_settings(models, vllm_on_processor):
    folder = tiny_models.gemma(models / "gemma")
    model = dataclasses.replace(config.model("gemma-4-e4b-it"), hub_id=str(folder), revision=None)
    segments = pl.DataFrame({"corpus_lang": ["fra_Latn", "deu_Latn"], "source": ["un lac", "ein See"]})
    done = generate.with_vllm(generate.engine(model), model, segments, codes={})
    assert done["source"].to_list() == segments["source"].to_list()
    assert done.select(*generate.GENERATED).null_count().row(0) == (0,) * len(generate.GENERATED)
    assert (done["output_tokens"] <= done["max_new_tokens"]).all()
