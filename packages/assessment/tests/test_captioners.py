"""The two captioners compared on the same held-out photos."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from pampa_assessment.neighbours.knn import CARD_K
from pampa_assessment.publish.captioners import captioner_scores

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_assessment.legend import Legend

GOLD = [["URBAN"], ["MA211"]] * 10
URBAN = [["URBAN"]] * 20


def write(folder: Path, model: list[list[str]], neighbours: list[list[str]]) -> None:
    """Write a captioner's answers to 20 held-out photos, and to one photo outside the test regions."""
    ids = [f"flickr/{i}" for i in range(20)]
    texts = {"id": [*ids, "flickr/train"], "gold_identifiers": [*GOLD, ["URBAN"]]}
    at_k = {"id": ids, "gold_identifiers": GOLD}
    tables = {
        "llm": pl.DataFrame({**texts, "predicted": [*model, ["MA211"]]}),
        "knn": pl.concat(
            [
                pl.DataFrame({**at_k, "k": [1] * 20, "predicted": URBAN}),
                pl.DataFrame({**at_k, "k": [CARD_K] * 20, "predicted": neighbours}),
            ]
        ),
    }
    for method, table in tables.items():
        (folder / method).mkdir(parents=True)
        table.write_parquet(folder / method / "predictions.parquet")


def test_each_method_compares_both_captioners_on_the_held_out_photos(tmp_path: Path, legend: Legend) -> None:
    write(tmp_path / "eunis/photos/gemma4", model=GOLD, neighbours=URBAN)
    write(tmp_path / "eunis/photos/lfm3_vl", model=URBAN, neighbours=URBAN)

    table = captioner_scores(tmp_path, {"eunis": legend})

    assert table.columns == [
        "task", "method", "k", "level", "metric", "texts", "gemma4", "lfm3_vl", "gap", "gap_low", "gap_high",
    ]  # fmt: skip
    assert table.height == 2 * 3 * 2  # methods, levels, metrics
    assert set(table["texts"]) == {20}
    top = table.filter(pl.col("level") == 1, pl.col("metric") == "micro_f1").rows_by_key(
        "method", unique=True
    )
    assert top["knn"][:5] == ("eunis", CARD_K, 1, "micro_f1", 20)
    assert top["knn"][5:] == pytest.approx((0.5, 0.5, 0, 0, 0))
    assert top["llm"][:5] == ("eunis", None, 1, "micro_f1", 20)
    assert top["llm"][5:8] == pytest.approx((1, 0.5, 0.5))
    assert 0 < top["llm"][8] < 0.5 < top["llm"][9] < 1
