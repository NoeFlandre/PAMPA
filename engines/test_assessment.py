"""The evaluation's engines: Qwen3.5 and Harrier on vLLM, and the nearest-neighbour search (`assessment`)."""

import numpy as np
import pytest
from pampa_assessment import settings
from pampa_assessment.answer.engine import VllmEngine
from pampa_assessment.neighbours import embedding, search
from pampa_common import harrier

import tiny_models


@pytest.fixture
def vllm_in_bfloat16(vllm_on_processor):
    """Qwen3.5's linear attention does not run in float32 on a processor."""
    vllm_on_processor(dtype="bfloat16")


def test_qwen_answers_every_question_in_order(models, vllm_in_bfloat16, monkeypatch):
    monkeypatch.setattr(settings, "MAX_NEW_TOKENS", 8)
    engine = VllmEngine(tiny_models.qwen(models / "qwen"), memory_mib=16_000)
    questions = [[{"role": "user", "content": text}] for text in ("forest", "a lake by the road", "forest")]
    answers = engine.generate(questions)
    assert len(answers) == 3
    assert answers[0] == answers[2]
    assert {answer.finish_reason for answer in answers} <= {"stop", "length"}


def test_harrier_on_vllm_gives_the_vectors_of_transformers(models, vllm_in_bfloat16):
    folder = tiny_models.harrier(models / "harrier")
    texts = ["forest", "a lake by the road", "a text over the token limit " * 40]
    vectors = embedding.VllmEncoder(folder)(texts)
    prompted = [harrier.PROMPT + text for text in texts]
    expected = tiny_models.harrier_vectors(folder, prompted, harrier.MAX_TOKENS).numpy()
    assert embedding.canary_passes(embedding.cosines(expected, vectors))


@pytest.mark.parametrize("k", [1, 5])
def test_search_finds_the_exact_neighbours_across_slices(k, monkeypatch):
    monkeypatch.setattr(search, "QUERY_CHUNK", 3)
    monkeypatch.setattr(search, "KEY_CHUNK", 7)
    drawn = np.random.default_rng(0).normal(size=(40, 16)).astype(np.float32)
    unit = drawn / np.linalg.norm(drawn, axis=1, keepdims=True)
    queries, keys = unit[:8], unit[8:]
    indices, values = search.GpuNearest("cpu")(queries, keys, k)
    exact = queries @ keys.T
    np.testing.assert_array_equal(indices, np.argsort(-exact, axis=1)[:, :k])
    np.testing.assert_allclose(values, -np.sort(-exact, axis=1)[:, :k], atol=2e-3)
