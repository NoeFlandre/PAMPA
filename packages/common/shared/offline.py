"""What keeps the tests of a package off the network, and its maps quick. Its ``conftest.py`` imports it."""

import os
import re
from collections.abc import Callable

import pytest
from huggingface_hub import constants

from pampa_common import countries, worldmap

# One square country, Testland, on [0, 10] x [0, 10]: tests place their rows without downloading borders.
TESTLAND = countries.borders_from(
    [
        {
            "properties": {"ADMIN": "Testland", "CONTINENT": "Europe"},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
        }
    ]
)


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
def little_land(monkeypatch: pytest.MonkeyPatch) -> None:
    """Maps draw no land: the world's 526,663 land cells take 20 s a test to draw."""
    monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: [])


@pytest.fixture(autouse=True)
def offline_borders(monkeypatch: pytest.MonkeyPatch) -> None:
    """``countries.natural_earth`` gives TESTLAND instead of downloading the pinned borders."""
    monkeypatch.setattr(countries, "natural_earth", lambda: TESTLAND)


@pytest.fixture
def steps(capsys: pytest.CaptureFixture[str]) -> Callable[[], set[str]]:
    """What the code said it starts (``pampa_common.log``), each with how many items it has to do."""

    def _steps() -> set[str]:
        said = "".join(capsys.readouterr())
        return set(re.findall(r"^\S+Z (.+: started.*)$", said, re.MULTILINE))

    return _steps
