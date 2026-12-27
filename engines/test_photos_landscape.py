"""The landscape prompts, in the package's own environment (`photos-embed`)."""

import numpy as np
from pampa_photos import embed, landscape_score

import tiny_models


def test_landscape_prompts_become_unit_vectors(models, monkeypatch):
    siglip = tiny_models.siglip(models / "siglip-landscape", embed.DIM)
    monkeypatch.setattr(embed, "MODEL", str(siglip))
    monkeypatch.setattr(embed, "REVISION", None)
    prompts = landscape_score.load_prompts()
    assert prompts.vectors.shape == (len(landscape_score.PROMPTS), embed.DIM)
    np.testing.assert_allclose(np.linalg.norm(prompts.vectors, axis=1), 1)
    assert np.isfinite([prompts.scale, prompts.bias]).all()
