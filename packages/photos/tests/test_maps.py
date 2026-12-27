from pathlib import Path
from typing import Any

import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from pampa_common import worldmap

from pampa_photos.embed.images import DIM, SCHEMA
from pampa_photos.embed.landscape_embeddings import OUT_PREFIX
from pampa_photos.layout import EXTRA_SOURCES, LANDSCAPE, SOURCES
from pampa_photos.publish import maps

PARIS = h3_int.latlng_to_cell(48.85, 2.35, maps.CELL_RESOLUTION)
LYON = h3_int.latlng_to_cell(45.76, 4.83, maps.CELL_RESOLUTION)
TOKYO = h3_int.latlng_to_cell(35.68, 139.69, maps.CELL_RESOLUTION)
PNG = b"\x89PNG\r\n\x1a\n"
LABEL = "the test photos"


def _embedding_file(path: Path, platform: str, ids: list[str], values: list[float]) -> Path:
    """A Parquet file of embeddings, one row per photo id; each vector is filled with the photo's value."""
    vectors = np.array([np.full(DIM, v) for v in values], dtype=np.float32)
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float32()), DIM)
    columns = {"platform": [platform] * len(ids), "photo_id": ids, "vector": embedding}
    table = pa.table(columns, schema=SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def test_photos_are_placed_in_cells_of_the_map_resolution_from_their_coordinates():
    photos = pl.DataFrame({"photo_id": ["1"], "lat": [48.85], "lon": [2.35]})
    placed = maps.with_h3_cells(photos)
    cell = placed["h3_cell"].to_list()[0]
    assert cell == PARIS
    assert h3_int.get_resolution(cell) == maps.CELL_RESOLUTION
    assert placed["photo_id"].to_list() == ["1"]


def test_principal_axes_are_orthonormal_and_follow_the_largest_variance():
    matrix = np.random.default_rng(0).normal(size=(2000, 6)) * np.array([10, 5, 1, 1, 1, 1])
    mean, axes = maps.principal_axes(matrix, components=3)
    assert axes.shape == (6, 3)
    assert np.allclose(axes.T @ axes, np.eye(3), atol=1e-8)
    assert abs(axes[0, 0]) > 0.95
    assert np.allclose(mean, matrix.mean(axis=0))


def test_rgb_from_scores_scales_each_column_to_the_unit_interval():
    scores = np.column_stack([np.linspace(-5, 5, 101), np.full(101, 2.0)])
    rgb = maps.rgb_from_scores(scores)
    assert rgb.min() >= 0
    assert rgb.max() <= 1
    assert rgb[0, 0] == 0
    assert rgb[-1, 0] == 1
    assert np.all(rgb[:, 1] == 0)


def test_counts_map_writes_a_png(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    path = maps.counts_map(cells, np.array([1, 50, 1000]), tmp_path / "counts.png", LABEL)
    assert path.read_bytes()[:8] == PNG


def test_counts_map_with_equal_counts_still_draws(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    path = maps.counts_map(cells, np.array([7.0, 7.0, 7.0]), tmp_path / "counts.png", LABEL)
    assert path.read_bytes()[:8] == PNG


def test_pca_map_writes_a_png(tmp_path):
    cells = np.array([PARIS, LYON, TOKYO], dtype=np.uint64)
    means = np.random.default_rng(1).normal(size=(3, DIM))
    path = maps.pca_map(cells, means, tmp_path / "pca.png", LABEL)
    assert path.read_bytes()[:8] == PNG


def test_principal_axes_weight_the_mean_by_the_weights():
    matrix = np.array([[0.0, 0.0], [2.0, 0.0]])
    mean, _ = maps.principal_axes(matrix, 1, np.array([1.0, 3.0]))
    assert np.allclose(mean, [1.5, 0.0])


def test_cell_means_averages_the_embeddings_of_each_cell(tmp_path, hub_root, steps):
    files = {
        f"{OUT_PREFIX}part-00000.parquet": _embedding_file(
            tmp_path / "a.parquet", LANDSCAPE, ["1", "2", "3"], [1.0, 3.0, 5.0]
        ),
        f"{OUT_PREFIX}part-00001.parquet": _embedding_file(tmp_path / "b.parquet", LANDSCAPE, ["9"], [9.0]),
    }
    api = FakeHub(hub_root, files)
    ranked = pl.DataFrame({"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO]})
    cells, means = maps.cell_means(api, api, ranked, OUT_PREFIX)
    by_cell = dict(zip(cells.tolist(), means, strict=True))
    assert np.allclose(by_cell[PARIS], 2.0)
    assert np.allclose(by_cell[TOKYO], 5.0)
    assert "batches of embedding files averaged: started, 1 to do" in steps()


def test_platform_photos_gives_each_stored_photo_its_cell_and_its_rank_in_the_cell(hub_root, write_table):
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet",
        {
            "photo_id": ["a", "refused", "b", "c", "d"],
            "lat": [48.85, 48.85, 48.85, 35.68, None],
            "lon": [2.35, 2.35, 2.35, 139.69, 1.0],
            "status": ["ok", "http_404", "ok", "ok", "ok"],
        },
    )
    api = FakeHub(hub_root, {"data/flickr/shard-00001.parquet": shard})
    photos = maps.platform_photos(api, api, "flickr").sort("photo_id")
    assert photos.select("photo_id", "h3_cell", "cell_rank").rows() == [
        ("a", PARIS, 0),
        ("b", PARIS, 1),
        ("c", TOKYO, 0),
    ]


def test_platform_photos_of_a_source_without_shards_is_empty(hub_root):
    api = FakeHub(hub_root)
    photos = maps.platform_photos(api, api, "kartaview")
    assert photos.height == 0
    assert {"photo_id", "h3_cell", "cell_rank"} <= set(photos.columns)


def test_subset_maps_writes_the_counts_and_the_pca_map_of_one_subset(hub_root, tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "ASSETS", tmp_path / "assets")
    files = {
        "embeddings/flickr/shard-00001.parquet": _embedding_file(
            tmp_path / "e.parquet", "flickr", ["1", "2", "3"], [1.0, 3.0, 5.0]
        )
    }
    api = FakeHub(hub_root, files)
    photos = pl.DataFrame(
        {"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO], "cell_rank": [0, 1, 0]}
    )
    uploads = maps.subset_maps(api, api, "flickr", photos=photos, prefix="embeddings/flickr/", label=LABEL)
    assert [name for _, name in uploads] == [
        "assets/maps/photo_counts/flickr.png",
        "assets/maps/photo_pca/flickr.png",
    ]
    assert all(path.read_bytes()[:8] == PNG for path, _ in uploads)


def test_subset_uploads_maps_the_landscape_subset_then_each_platform(
    hub_root, tmp_path, monkeypatch, write_table
):
    monkeypatch.setattr(maps, "ASSETS", tmp_path / "assets")
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet",
        {"photo_id": ["1"], "lat": [48.85], "lon": [2.35], "status": ["ok"]},
    )
    files = {
        f"{OUT_PREFIX}part-00000.parquet": _embedding_file(tmp_path / "l.parquet", LANDSCAPE, ["1"], [1.0]),
        "data/flickr/shard-00001.parquet": shard,
        "embeddings/flickr/shard-00001.parquet": _embedding_file(
            tmp_path / "f.parquet", "flickr", ["1"], [2.0]
        ),
    }
    api = FakeHub(hub_root, files)
    subset = pl.DataFrame(
        {
            "photo_id": ["1"],
            "latitude": [48.85],
            "longitude": [2.35],
            "observed_on": ["2024-01-01"],
            "license": ["cc-by"],
            "url_medium": ["https://example.org/1.jpg"],
            "h3_cell": [PARIS],
            "cell_rank": [0],
        }
    )
    uploads = maps.subset_uploads(api, api, subset, platforms=("flickr",))
    assert [name for _, name in uploads] == [
        "assets/maps/photo_counts/inaturalist.png",
        "assets/maps/photo_pca/inaturalist.png",
        "assets/maps/photo_counts/flickr.png",
        "assets/maps/photo_pca/flickr.png",
    ]
    assert all(path.read_bytes()[:8] == PNG for path, _ in uploads)


def test_platform_photos_gives_the_cell_an_unsigned_integer_type(hub_root, write_table, steps):
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet",
        {"photo_id": ["a"], "lat": [48.85], "lon": [2.35], "status": ["ok"]},
    )
    api = FakeHub(hub_root, {"data/flickr/shard-00001.parquet": shard})
    assert maps.platform_photos(api, api, "flickr").schema["h3_cell"] == pl.UInt64
    assert "flickr shards read: started, 1 to do" in steps()


def test_subset_maps_names_its_subset_in_both_captions(hub_root, tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "ASSETS", tmp_path / "assets")
    captions: list[str] = []
    monkeypatch.setattr(
        worldmap, "counts_map", lambda cells, values, path, text: captions.append(text) or path
    )
    monkeypatch.setattr(worldmap, "rgb_map", lambda cells, colours, path, text: captions.append(text) or path)
    files = {
        "embeddings/flickr/shard-00001.parquet": _embedding_file(
            tmp_path / "e.parquet", "flickr", ["1", "2", "3"], [1.0, 3.0, 5.0]
        )
    }
    api = FakeHub(hub_root, files)
    photos = pl.DataFrame(
        {"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO], "cell_rank": [0, 1, 0]}
    ).with_columns(pl.col("h3_cell").cast(pl.UInt64))
    maps.subset_maps(api, api, "flickr", photos=photos, prefix="embeddings/flickr/", label=LABEL)
    assert len(captions) == 2
    assert all(LABEL in text for text in captions)


def test_subset_uploads_passes_each_subset_its_label_and_typed_photos(hub_root, write_table, monkeypatch):
    shard = write_table(
        hub_root / "data/flickr/shard-00001.parquet",
        {"photo_id": ["1"], "lat": [48.85], "lon": [2.35], "status": ["ok"]},
    )
    api = FakeHub(hub_root, {"data/flickr/shard-00001.parquet": shard})
    seen: list[tuple[Any, ...]] = []

    def record(_api, _fs, name, photos, prefix, label):
        ids = photos["photo_id"].to_list()
        seen.append((name, label, photos.schema["photo_id"], photos.schema["h3_cell"], ids))
        return []

    monkeypatch.setattr(maps, "subset_maps", record)
    subset = pl.DataFrame(
        {
            "photo_id": [1],
            "latitude": [48.85],
            "longitude": [2.35],
            "observed_on": ["2024-01-01"],
            "license": ["cc-by"],
            "url_medium": ["https://example.org/1.jpg"],
            "h3_cell": [PARIS],
            "cell_rank": [0],
        }
    )
    maps.subset_uploads(api, api, subset, platforms=("flickr",))
    assert seen == [
        (LANDSCAPE, maps.LANDSCAPE_LABEL, pl.String, pl.UInt64, ["1"]),
        ("flickr", "the flickr photos", pl.String, pl.UInt64, ["1"]),
    ]


def test_every_platform_of_the_dataset_gets_its_two_maps():

    assert set(maps.PLATFORMS) == {source for source in (*SOURCES, *EXTRA_SOURCES) if source != LANDSCAPE}
    assert {"wikimedia", "wildobs", "wildlife_insights"} <= set(maps.PLATFORMS)


def test_counts_caption_says_per_h3_cell_once_for_the_landscape_subset():
    assert maps.counts_caption(maps.LANDSCAPE_LABEL).count("per H3 cell") == 1


def test_photo_pca_caption_describes_the_resolution_5_average_of_all_photos():
    text = maps.photo_pca_caption("the flickr photos")
    assert "resolution 5" in text
    assert "resolution 4" not in text
    assert "first 50" not in text


def test_principal_axes_are_those_of_the_weighted_covariance_most_spread_first():
    rng = np.random.default_rng(0)
    matrix, weights = rng.normal(size=(40, 4)) * [1, 5, 2, 9] + 3, rng.uniform(1, 9, size=40)
    _, axes = maps.principal_axes(matrix, 3, weights)
    values, vectors = np.linalg.eigh(np.cov(matrix.T, aweights=weights))
    assert np.all(np.diff(values) > 0)
    assert np.abs(axes.T @ vectors[:, ::-1][:, :3]) == pytest.approx(np.eye(3), abs=1e-6)


def test_the_pca_map_of_a_subset_weighs_its_cells_by_their_photos(monkeypatch):
    photos = pl.DataFrame({"photo_id": ["1", "2", "3"], "h3_cell": [PARIS, PARIS, TOKYO]})
    drawn = []
    hub: Any = None
    monkeypatch.setattr(maps, "counts_map", lambda *args: drawn.append(args))
    monkeypatch.setattr(maps, "pca_map", lambda *args: drawn.append(args))
    monkeypatch.setattr(maps, "cell_means", lambda *_: ("cells", "means"))
    maps.subset_maps(hub, hub, "flickr", photos=photos, prefix="embeddings/flickr/", label=LABEL)
    photos_of = dict(zip(sorted([PARIS, TOKYO]), [2, 1] if PARIS < TOKYO else [1, 2], strict=True))
    (cells, counts, _, _), (*_, weights) = drawn
    assert dict(zip(cells.tolist(), counts.tolist(), strict=True)) == photos_of
    assert weights.tolist() == counts.tolist()


@pytest.mark.parametrize(
    ("source", "made", "message"),
    [
        (LANDSCAPE, "landscape", f"Add the maps of {LANDSCAPE}"),
        ("flickr", "flickr", "Add the maps of flickr"),
        (None, "every subset", "Add the maps of each subset"),
    ],
)
def test_the_command_commits_the_maps_of_the_source_asked_for(tmp_path, monkeypatch, source, made, message):
    asked: list[Any] = []

    def download(*args):
        asked.append(args)
        columns = {name: ["1"] for name in (*maps.SUBSET_COLUMNS, "another")}
        pl.DataFrame(columns).write_parquet(tmp_path / "subset.parquet")
        return tmp_path / "subset.parquet"

    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    monkeypatch.setattr(maps.hub, "connect", lambda: ("api", "fs"))
    monkeypatch.setattr(maps.hub, "download_file", download)
    monkeypatch.setattr(maps.hub, "commit", lambda *args: asked.append(args))
    monkeypatch.setattr(maps, "platform_uploads", lambda _api, _fs, name: name)
    for name, uploads in (("landscape_uploads", "landscape"), ("subset_uploads", "every subset")):
        monkeypatch.setattr(maps, name, lambda _api, _fs, subset, uploads=uploads: (uploads, subset.columns))
    maps.main(source=source)
    downloaded, (api, uploads, deletes, said) = asked
    assert downloaded == (maps.SUBSET_REPO, maps.SUBSET_FILE, tmp_path / "work" / "landscape")
    assert (api, deletes, said) == ("api", [], message)
    assert uploads == (made if source == "flickr" else (made, list(maps.SUBSET_COLUMNS)))
