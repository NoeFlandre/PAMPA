import os

import polars as pl
import pytest
from huggingface_hub import constants
from pampa_common import worldmap

from pampa_assessment.legend import Legend, load_legend

LEGEND_ROWS = [
    {
        "Code": 0,
        "EUNIS1": "URBAN",
        "EUNIS2": None,
        "EUNIS3": None,
        "EUNIS1_name": "Urban",
        "EUNIS2_name": None,
        "EUNIS3_name": None,
    },
    {
        "Code": 1000,
        "EUNIS1": "MA2",
        "EUNIS2": None,
        "EUNIS3": None,
        "EUNIS1_name": "Littoral",
        "EUNIS2_name": None,
        "EUNIS3_name": None,
    },
    {
        "Code": 1100,
        "EUNIS1": "MA2",
        "EUNIS2": "MA21",
        "EUNIS3": None,
        "EUNIS1_name": "Littoral",
        "EUNIS2_name": "Arctic",
        "EUNIS3_name": None,
    },
    {
        "Code": 1101,
        "EUNIS1": "MA2",
        "EUNIS2": "MA21",
        "EUNIS3": "MA211",
        "EUNIS1_name": "Littoral",
        "EUNIS2_name": "Arctic",
        "EUNIS3_name": "Saltmarsh",
    },
    {
        "Code": 1200,
        "EUNIS1": "MA2",
        "EUNIS2": "MA22",
        "EUNIS3": None,
        "EUNIS1_name": "Littoral",
        "EUNIS2_name": "Atlantic",
        "EUNIS3_name": "  ",
    },
]


@pytest.fixture(scope="session")
def legend_table() -> pl.DataFrame:
    return pl.DataFrame(
        LEGEND_ROWS,
        schema_overrides={
            "EUNIS2": pl.String,
            "EUNIS3": pl.String,
            "EUNIS2_name": pl.String,
            "EUNIS3_name": pl.String,
        },
    )


@pytest.fixture(scope="session")
def legend(legend_table: pl.DataFrame) -> Legend:
    return load_legend(legend_table)


def pytest_configure() -> None:
    """The tests never reach the Hub: no token, and huggingface_hub offline.

    A test whose fake misses a call then fails instead of writing to the real repos with the runner's token.
    """
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(name, None)
    os.environ["HF_TOKEN_PATH"] = os.devnull  # for pampa_common.hub
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CODE_COMMIT"] = "0123abc"  # the commit a job exports (shared/image.sh), named in the footers
    constants.HF_HUB_OFFLINE = True
    constants.HF_TOKEN_PATH = os.devnull


@pytest.fixture(autouse=True)
def _little_land(monkeypatch: pytest.MonkeyPatch) -> None:
    """Maps draw no land, and few pixels: both take seconds a map, and the land much memory."""
    monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: [])
    monkeypatch.setattr(worldmap, "DPI", 50)
