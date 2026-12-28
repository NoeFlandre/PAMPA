"""End to end: every step of the explorer build, on a tiny dataset, through to the publish.

The dataset is a fake Hub repo with two platforms in three places: Paris and Sydney hold enough open photos
for the map to show them, Nairobi does not, and one Paris photo is not openly licensed. The steps run in the
order `explorer all` runs them, each reading what the one before wrote. Then the Space loads the sample it
would download, and every cell its map shows, at every Detail size and for every platform there, lists a photo
when it is clicked.
"""

import io

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from fake_hub import serve
from pampa_common import pinned
from pampa_common.hub import Hub
from photos_explorer.corpus import Corpus
from PIL import Image

from pampa_photos.hub import REPO, Revision
from pampa_photos.publish import explorer

PLACES = {"paris": (48.85, 2.35), "sydney": (-33.86, 151.2), "nairobi": (-1.29, 36.82)}
# (platform, photo id, place, license): Paris and Sydney have 5 open photos each, Nairobi 1.
PHOTOS = [
    *(("flickr", f"p{i}", "paris", "CC BY 2.0") for i in range(3)),
    *(("mapillary", f"p{i}", "paris", "CC BY-SA 4.0") for i in range(2)),
    ("flickr", "closed", "paris", "All Rights Reserved"),
    *(("flickr", f"s{i}", "sydney", "CC0") for i in range(5)),
    ("mapillary", "n0", "nairobi", "CC BY-SA 4.0"),
]


def _jpeg() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 140, 60)).save(out, "JPEG")
    return out.getvalue()


@pytest.fixture
def dataset(hub_root, write_table, tmp_path, monkeypatch):
    """The fake Hub with the dataset, and the commit of it to read. A newer one has a broken index."""
    for platform in ("flickr", "mapillary"):
        mine = [(p, i) for p, i, *_ in PHOTOS if p == platform]
        keys = {"platform": [p for p, _ in mine], "photo_id": [i for _, i in mine]}
        shard = f"{platform}/shard-00000.parquet"
        write_table(
            hub_root / "data" / shard, keys | {"image": [{"bytes": _jpeg(), "path": None}] * len(mine)}
        )
        for model in explorer.MODELS:
            write_table(
                hub_root / "captions" / model / shard, keys | {"caption": [f"{model} view"] * len(mine)}
            )
            vectors = np.random.default_rng(len(model)).normal(size=(len(mine), explorer.CAPTION_DIMS))
            column = pa.array(vectors.tolist(), pa.list_(pa.float32(), explorer.CAPTION_DIMS))
            write_table(hub_root / "caption_embeddings" / model / shard, keys | {"vector": column})
        write_table(
            hub_root / "scores" / platform / "part-00000.parquet",
            keys | {"score_landscape": [0.5] * len(mine)},
        )
    write_table(
        hub_root / "index" / "part-00000.parquet",
        {
            "platform": [p for p, *_ in PHOTOS],
            "photo_id": [i for _, i, *_ in PHOTOS],
            "lat": [PLACES[place][0] for *_, place, _ in PHOTOS],
            "lon": [PLACES[place][1] for *_, place, _ in PHOTOS],
            "license": [lic for *_, lic in PHOTOS],
            "status": ["ok"] * len(PHOTOS),
            "shard": [f"{p}/shard-00000.parquet" for p, *_ in PHOTOS],
        },
    )
    attribution = tmp_path / "train_attribution.csv"
    attribution.write_text("id,url,author\n")
    code = tmp_path / "code"
    code.mkdir()
    (code / "app.py").write_text("")
    monkeypatch.setattr(explorer, "LANDMARKS_ATTRIBUTION", attribution.as_uri())
    monkeypatch.setattr(explorer, "LANDMARKS_ATTRIBUTION_SHA256", pinned.checksum(attribution))
    monkeypatch.setattr(explorer, "SPACE_CODE", code)
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    files = {p.relative_to(hub_root).as_posix(): p.read_bytes() for p in hub_root.rglob("*.parquet")}
    with serve(monkeypatch) as fake:
        revision = Revision(fake.publish(REPO, files))
        fake.publish(REPO, {"index/part-00000.parquet": b"newer"})
        yield fake, revision


def _build(revision: Revision, out) -> explorer.Options:
    options = explorer.Options(revision=revision, out=out, workers=1)
    for step in (*explorer.FIRST, "thumbs", "captions", *explorer.LAST):  # the order of `all`
        explorer.STEPS[step](Hub(), Hub(), options, (0, 1))
    return options


def test_the_explorer_build_publishes_a_sample_where_every_shown_cell_lists_a_photo(dataset, tmp_path):
    fake, revision = dataset
    _build(revision, tmp_path / "explorer")

    assert fake.files(explorer.SPACE, "refs/pr/1", kind="spaces") == {"app.py": b""}
    folder = tmp_path / "downloaded"
    folder.mkdir()
    for path, content in fake.files(REPO, "refs/pr/1").items():
        if path.startswith("explorer/"):
            (folder / path.removeprefix("explorer/")).write_bytes(content)
    published = {path.name for path in folder.iterdir()}
    assert published >= {"photos.parquet", "thumbs.parquet", "counts.parquet", "means.parquet", "meta.json"}

    corpus = Corpus(folder)
    rng = np.random.default_rng(0)
    for resolution in corpus.resolutions:
        shown = {cell for cell, *_ in corpus.layers(resolution=resolution)}
        assert len(shown) == 2  # Paris and Sydney; Nairobi has too few photos
        counts = corpus.counts[resolution].filter(pl.col("cell").is_in(shown))
        for cell, platform in counts.select("cell", "platform").iter_rows():
            assert corpus.sample_in_cell(cell, rng, [platform], resolution=resolution).height >= 1
    assert "closed" not in corpus.sentences["photo_id"].to_list()


def test_a_rerun_of_the_parts_reads_no_photo_again(dataset, tmp_path, monkeypatch):
    _, revision = dataset
    options = _build(revision, tmp_path / "explorer")
    monkeypatch.setattr(explorer.hub, "fetch_bytes", lambda *_, **__: pytest.fail("read again"))
    for step in ("thumbs", "captions"):
        explorer.STEPS[step](Hub(), Hub(), options, (0, 1))
