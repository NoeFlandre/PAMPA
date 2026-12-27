"""The photo and caption embedders, and the landscape prompts (`photos-embed` and `photos-lfm`)."""

import numpy as np
import pytest
from pampa_common.vectors import unit_rows
from pampa_photos.caption import caption_embed
from pampa_photos.embed import images, landscape_score
from PIL import Image

import tiny_models


@pytest.fixture(scope="module")
def siglip(models):
    return str(tiny_models.siglip(models / "siglip", images.DIM))


def test_siglip_gives_one_vector_per_photo(siglip):
    photos = [Image.new("RGB", (300, 40), "red"), Image.new("RGB", (50, 40))]
    vectors = images.SiglipEncoder(siglip, None)(photos)
    assert vectors.shape == (2, images.DIM)
    assert np.isfinite(vectors).all()
    assert not np.allclose(vectors[0], vectors[1])


def test_landscape_prompts_become_unit_vectors(siglip, monkeypatch):
    monkeypatch.setattr(images, "MODEL", siglip)
    monkeypatch.setattr(images, "REVISION", None)
    prompts = landscape_score.load_prompts()
    assert prompts.vectors.shape == (len(landscape_score.PROMPTS), images.DIM)
    np.testing.assert_allclose(np.linalg.norm(prompts.vectors, axis=1), 1)
    assert np.isfinite([prompts.scale, prompts.bias]).all()


def test_harrier_reads_each_caption_at_its_last_token(models):
    folder = tiny_models.harrier(models / "harrier")
    texts = ["short", "a longer caption, so the first is padded"]
    vectors = unit_rows(caption_embed.HarrierEncoder(str(folder), None)(texts))
    expected = tiny_models.harrier_vectors(folder, texts, caption_embed.MAX_TOKENS)
    np.testing.assert_allclose(vectors, expected, atol=1e-4)
