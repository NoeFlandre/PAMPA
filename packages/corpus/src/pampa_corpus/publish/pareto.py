"""The Pareto frontier of the relevance benchmark: balanced accuracy against model size.

The benchmark (``benchmarks/relevance/`` on the Hub) scores 52 runs, each on all 300 items in all 85
languages. A point is one checkpoint. A runtime variant (``@sglang``, ``+DSpark``) runs a checkpoint already
plotted, so it has no size in ``assets/relevance_models.csv`` and no point. A size is every parameter the
checkpoint stores, as the Hub counts them (``safetensors.total``, or ``gguf.total`` for a GGUF file): vision
and audio towers included.
"""

from importlib.resources import files
from pathlib import Path

import polars as pl

FOLDER = "benchmarks/relevance"
RUNS = f"{FOLDER}/runs.parquet"  # one row per run with its macro metrics, read from the Hub
FIGURE = f"{FOLDER}/plots/pareto.png"
MODELS = files("pampa_corpus").joinpath("publish/assets/relevance_models.csv")
LANGUAGES = 85  # every run covers all of them, or it is not in the benchmark


def read_models() -> pl.DataFrame:
    """The size and kind of each benchmarked checkpoint: ``model_id``, ``parameters``, ``generative``."""
    return pl.read_csv(MODELS.read_bytes())


def read_points(runs: Path) -> pl.DataFrame:
    """The plotted points of the benchmark's ``runs.parquet``, where a run is named by ``run``."""
    return points(
        pl.read_parquet(runs).rename({"model_id": "base_model_id", "run": "model_id"}), read_models()
    )


def points(aggregates: pl.DataFrame, models: pl.DataFrame) -> pl.DataFrame:
    """One row per sized checkpoint, smallest first. A run that missed a language is refused."""
    partial = aggregates.filter(pl.col("language_count") != LANGUAGES)["model_id"].to_list()
    if partial:
        raise ValueError(f"runs missing languages: {', '.join(partial)}")
    return (
        aggregates.join(models, on="model_id")
        .select("model_id", "parameters", "generative", balanced_accuracy="balanced_accuracy_macro")
        .sort("parameters", pl.col("balanced_accuracy"), "model_id", descending=[False, True, False])
    )


def frontier(points: pl.DataFrame) -> pl.DataFrame:
    """The points no smaller or equal model matches on balanced accuracy, smallest first."""
    best = pl.col("balanced_accuracy").cum_max().shift(1, fill_value=float("-inf"))
    return points.filter(pl.col("balanced_accuracy") > best)
