"""Tests for maps.py: the README of this folder has the command."""

import maps
import numpy as np
import pytest


def test_quantile_labels_are_distinct_ranges():
    values = np.concatenate([np.full(50, 0.3201), np.full(50, 0.3249), np.linspace(0.1, 0.4, 900)])
    bounds = maps.quantile_bounds(values, 10)
    labels = maps.range_labels(bounds)
    assert len(labels) == len(bounds) - 1
    assert len(set(labels)) == len(labels)


def test_unit_range_clips_each_column():
    values = np.column_stack([np.arange(100.0), np.zeros(100)])
    scaled = maps.unit_range(values)
    assert scaled.min() == 0
    assert scaled[:, 0].max() == 1
    assert (scaled[:, 1] == 0).all()


@pytest.mark.parametrize("name", ["map.png", "diversity.png", "look.png"])
def test_every_map_says_resolution_5_only(name):
    text = maps.LEGENDS[name]
    assert "resolution 5" in text
    assert "resolution 4" not in text
    assert "all " in text  # says it covers all photos, not a threshold subset


def test_config_names_match_the_hub():
    assert [maps.config(t) for t in maps.THRESHOLDS] == [
        "landscape_min_0_04",
        "landscape_min_0_06",
        "landscape_min_0_08",
    ]


def test_score_histogram_counts_every_score_in_range():
    scores = np.array([-0.3, -0.1, 0.0, 0.05, 0.3])
    counts = maps.score_histogram([scores[:2], scores[2:]])
    assert len(counts) == len(maps.SCORE_BINS) - 1
    assert counts.sum() == 3  # the two scores outside the bins are left out


def test_draw_writes_the_three_maps_and_the_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(maps.worldmap, "_land_rings", lambda resolution: [])
    cells = np.array([599686042433355775, 599686042433355775, 599718752904282111], np.uint64)
    rng = np.random.default_rng(0)
    diversity = {"h3_cell": np.unique(cells), "diversity": np.array([0.2, 0.4])}
    diversity |= {f"pc{i}": rng.normal(size=2) for i in (1, 2, 3)}
    scores = maps.score_histogram([rng.normal(-0.07, 0.04, 1000)])
    kept = {0.04: 300, 0.06: 200, 0.08: 100}
    maps.draw(tmp_path, cells, diversity, scores, kept)
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == ["diversity.png", "look.png", "map.png", "scores.png"]
