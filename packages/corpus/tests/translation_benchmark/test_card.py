import os
import re
from pathlib import Path

import polars as pl

from pampa_corpus.publish import figures
from pampa_corpus.translation_benchmark import card, config, results
from pampa_corpus.translation_benchmark.score import FLAGS


def _scores():
    rows = []
    models = config.read_models()
    for i, model in enumerate(models["model"]):
        for lang in ("fra_Latn", "deu_Latn"):
            for benchmark in config.TESTSETS:
                chrf = 40 + i + (10 if model == config.NLLB and lang == "fra_Latn" else 0)
                rows.append(
                    {"model": model, "benchmark": benchmark, "corpus_lang": lang, "segment_id": "0"}
                    | {"chrf_pp": float(chrf), "comet22": 0.8 + i / 100, "metricx24": 5.0 - i / 10}
                    | dict.fromkeys(FLAGS, False)
                )
    return pl.LazyFrame(rows), models


SNAPSHOT = Path(__file__).parents[1] / "data" / "translation_card_snapshot.md"


def test_the_card_fills_every_placeholder_as_the_snapshot(tmp_path, monkeypatch):
    """Every table and number of the card. Regenerate with ``UPDATE_SNAPSHOTS=1`` after reviewing a change."""
    monkeypatch.setattr(figures, "translation_pareto", lambda points, frontiers, higher, path: path)
    scores, models = _scores()
    text = card.write(scores, models, tmp_path).read_text()
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_text(text)
    assert text == SNAPSHOT.read_text()
    assert not re.search(r"\{[a-z_]+\}", text)
    assert "; " not in text.split("## Citation")[0].replace("&#59;", "")
    assert "—" not in text


def test_numbers_quote_nllbs_place_and_gap():
    scores, models = _scores()
    rows = results.common(scores)
    numbers = card.numbers(scores, rows, results.points(rows, models))
    assert numbers["models"] == "17"
    assert numbers["nllb_best_languages"] == "1"  # its French is the best
    assert numbers["neural"] == "78"


def test_the_card_draws_its_figure_with_nllb_ringed(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(figures, "translation_pareto", lambda *given: drawn.append(given) or given[-1])
    scores, models = _scores()
    assert card.write(scores, models, tmp_path) == tmp_path / "README.md"
    ((points, frontiers, metrics, path),) = drawn
    assert points.filter("chosen")["model"].to_list() == [config.NLLB]
    assert {name: line["model"].to_list() for name, line in frontiers.items()} == {
        name: results.frontier(points, name)["model"].to_list() for name in results.METRICS
    }
    assert (metrics, path) == (results.METRICS, tmp_path / card.FIGURE)


def test_models_with_the_same_score_are_in_order_of_their_names():
    scores, models = _scores()
    rows = scores.with_columns(chrf_pp=pl.lit(50.0))
    points = results.points(results.common(rows), models).sort("model", descending=True)
    first, *_, last = sorted(models["model"])
    label = dict(models.select("model", "label").iter_rows())
    by_testset = results.by_testset(results.common(rows))
    for table in (card.models_table(points), card.testsets_table(by_testset, points)):
        lines = table.splitlines()
        assert label[first] in lines[2]
        assert label[last] in lines[-1]
    assert card.numbers(rows, results.common(rows), points)["best_label"] == label[first]
