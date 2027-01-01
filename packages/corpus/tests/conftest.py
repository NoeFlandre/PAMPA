import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, override

import polars as pl
import pytest
import shapely
from huggingface_hub import constants
from pampa_common import countries, worldmap

from pampa_corpus.bucket import Bucket
from pampa_corpus.build.pipeline import Layout
from pampa_corpus.label.agreement import Agreement

# The published v4.0 counts, so that the rendered card matches the snapshots.
LABELS = Agreement(
    rows=99_887_086,
    lfm_yes=31_777_817,
    gemma_yes=36_187_145,
    lfm_failed=3_619_673,
    gemma_failed=181,
    both_decided=96_267_323,
    agree=81_173_363,
)


def pytest_configure() -> None:
    """The tests never reach the Hub: no token, and huggingface_hub offline.

    A test whose fake misses a call then fails instead of writing to the real repos with the runner's token.
    """
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(name, None)
    os.environ["HF_TOKEN_PATH"] = os.devnull  # for pampa_common.hub
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CODE_COMMIT"] = "0123abc"  # the commit a job exports (shared/image.sh), named in footers
    constants.HF_HUB_OFFLINE = True
    constants.HF_TOKEN_PATH = os.devnull


@pytest.fixture(autouse=True)
def _little_land(monkeypatch: pytest.MonkeyPatch) -> None:
    """Maps draw no land: the world's 526,663 land cells take 20 s a test to draw."""
    monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: [])


# One square country, Testland, on [0, 10] x [0, 10]: tests place their rows without downloading borders.
TESTLAND = countries.borders_from(
    [
        {
            "properties": {"ADMIN": "Testland", "CONTINENT": "Europe"},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
        }
    ]
)


@pytest.fixture(autouse=True)
def _offline_borders(monkeypatch: pytest.MonkeyPatch) -> None:
    """``countries.natural_earth`` gives TESTLAND instead of downloading the pinned borders."""
    monkeypatch.setattr(countries, "natural_earth", lambda: TESTLAND)


SQUARE = '{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]}'


@pytest.fixture
def steps(capsys: pytest.CaptureFixture[str]) -> Callable[[], set[str]]:
    """What the code said it starts (``pampa_common.log``), each with how many items it has to do."""

    def _steps() -> set[str]:
        said = "".join(capsys.readouterr())
        return set(re.findall(r"^\S+Z (.+: started.*)$", said, re.MULTILINE))

    return _steps


@pytest.fixture
def write(tmp_path: Path):
    """Write a dict of columns to ``tmp_path/name.parquet`` and return the path."""

    def _write(name: str, columns: dict[str, Any], schema: dict[str, Any] | None = None) -> Path:
        path = tmp_path / f"{name}.parquet"
        pl.DataFrame(columns, schema=schema).write_parquet(path)
        return path

    return _write


def _rows(source: str, language: str, texts: list[tuple[str, str]], polygon: str, place: str) -> pl.DataFrame:
    """Sentence rows as a release stores them, one per (id, text), all on one polygon."""
    region = place.removesuffix("-latest")
    licence = "other" if source == "website" else "CC-BY-SA-4.0"
    n = len(texts)
    return pl.DataFrame(
        {
            "id": [key for key, _ in texts],
            "text": [text for _, text in texts],
            "language": [language] * n,
            "source": [source] * n,
            "polygon_ids": [[polygon]] * n,
            "region": [region] * n,
            "country": ["Testland"] * n,
            "continent": ["Europe"] * n,
            "lat": [1.0] * n,
            "lon": [2.0] * n,
            "name": [place] * n,
            "osm_tag": ["landuse=forest"] * n,
            "area_m2": [3.0] * n,
            "label_lfm25": ["yes", "no"][:n],
            "label_gemma4": ["yes"] * n,
            "url": ["u"] * n,
            "license": [licence] * n,
        }
    )


@pytest.fixture
def layout(tmp_path):
    """A small release on disk: two sentence partitions, the unlabelled rows and three polygons."""
    layout = Layout(tmp_path / "work", tmp_path / "out")
    one = "train-00000-of-00001.parquet"
    website = _rows(
        "website",
        "eng_Latn",
        [
            ("f9681eabbf109a105de69215652295c3", "http://x sentence 0"),
            ("df85fa13b3f66be96d452f546ca06491", "http://x sentence 1"),
        ],
        "way/2",
        "italy-latest",
    ).insert_column(2, pl.Series("landuse", [False, True]))
    wiki = _rows(
        "wikipedia",
        "fra_Latn",
        [
            ("9b6a4c1eeb49325caf051445709acd99", "Q1 sentence 0"),
            ("0313133959b8ae1ac3c96be7488ef3c2", "Q1 sentence 1"),
        ],
        "way/1",
        "centro-latest",
    ).insert_column(2, pl.Series("landuse", [True, False]))
    unlabelled = (
        _rows(
            "wikipedia",
            "fra_Latn",
            [("27845c4f9d08291d54a6eab1b8de3475", "Q1 sentence 2")],
            "way/1",
            "centro-latest",
        )
        .insert_column(2, pl.Series("status", ["failed"]))
        .insert_column(3, pl.Series("failure_reason", [None]))
    )
    for folder, rows in [
        ("data/website/eng_Latn", website),
        ("data/wikipedia/fra_Latn", wiki),
        ("unlabelled", unlabelled),
    ]:
        (layout.out / folder).mkdir(parents=True)
        rows.write_parquet(layout.out / folder / one)
    shape = shapely.to_wkb(shapely.multipolygons([shapely.box(0, 0, 1, 1)]))
    places = [("way/1", "centro-latest"), ("way/2", "italy-latest"), ("way/3", "italy-latest")]
    (layout.out / "polygons" / "shapes").mkdir(parents=True)
    pl.DataFrame(
        {
            "polygon_id": [key for key, _ in places],
            "osm_type": ["way"] * 3,
            "osm_id": [1, 2, 3],
            "name": [place for _, place in places],
            "osm_tag": ["landuse=forest"] * 3,
            "region": [place.removesuffix("-latest") for _, place in places],
            "country": ["Testland"] * 3,
            "continent": ["Europe"] * 3,
            "lat": [1.0] * 3,
            "lon": [2.0] * 3,
            "area_m2": [3.0] * 3,
            "geometry": [shape] * 3,
        }
    ).write_parquet(layout.out / "polygons" / "shapes" / one)
    return layout


class FakeBucket(Bucket):
    """An in-memory bucket: path -> bytes; records every call."""

    def __init__(self, files=None):
        self.data: dict[str, bytes] = dict(files or {})
        self.calls: list[tuple[Any, ...]] = []

    @override
    def create(self):
        self.calls.append(("create",))

    @override
    def files(self, prefix):
        return sorted(p for p in self.data if p.startswith(prefix))

    @override
    def put(self, files):
        self.calls.append(("put", [remote for _, remote in files]))
        for local, remote in files:
            self.data[remote] = local if isinstance(local, bytes) else Path(local).read_bytes()

    @override
    def delete(self, paths):
        self.calls.append(("delete", list(paths)))
        for path in paths:
            del self.data[path]

    @override
    def get(self, files):
        for remote, local in files:
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            Path(local).write_bytes(self.data[remote])

    @override
    def remove(self):
        self.calls.append(("remove",))
        self.data.clear()


@pytest.fixture
def bucket():
    return FakeBucket()
