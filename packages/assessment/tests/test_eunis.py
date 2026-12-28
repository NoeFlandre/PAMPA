from pathlib import Path

import numpy as np
import polars as pl
import pytest
import rasterio
import typer
from huggingface_hub import CommitOperationAdd, CommitOperationDelete
from rasterio.transform import from_origin
from rasterio.warp import transform
from shapely.geometry import box

from pampa_assessment.cli.prepare import label_operations
from pampa_assessment.prepare import eunis
from pampa_assessment.prepare.labelling import NODATA

LEGEND = {8602: "U62 - Volcanic field", 9101: "V11 - Arable land"}


def _write_map(path: Path) -> tuple[float, float]:
    """A 20 x 20 map of 100 m pixels (EPSG:3035) at Lyon: west half 8602, east half 9101, top row nodata."""
    (x,), (y,) = transform("EPSG:4326", "EPSG:3035", [4.85], [45.75])
    west, north = float(round(x) - 1_000), float(round(y) + 1_000)
    pixels = np.full((20, 20), 8602, dtype=np.uint16)
    pixels[:, 10:] = 9101
    pixels[0, :] = NODATA
    profile = {
        "driver": "GTiff",
        "height": 20,
        "width": 20,
        "count": 1,
        "dtype": "uint16",
        "crs": "EPSG:3035",
    }
    with rasterio.open(
        path, "w", **profile, transform=from_origin(west, north, 100, 100), nodata=NODATA
    ) as dst:
        dst.write(pixels, 1)
    return west, north


def _wgs84(west: float, south: float, east: float, north: float) -> bytes:
    (lon0, lon1), (lat0, lat1) = transform("EPSG:3035", "EPSG:4326", [west, east], [south, north])
    return bytes(box(lon0, lat0, lon1, lat1).wkb)


def test_names_read_each_code_label_of_the_legend():
    legend = pl.DataFrame({"Code": [0, 8602], "Label": ["URBAN", "U62 - Volcanic field"]})
    assert eunis.names(legend) == {0: "URBAN", 8602: "U62 - Volcanic field"}


@pytest.mark.parametrize("workers", [1, 2])
def test_label_corpus_projects_each_polygon_and_keeps_the_shapes_order(tmp_path, workers):
    west, north = _write_map(tmp_path / "map.tif")
    shapes = pl.DataFrame(
        {
            "polygon_id": ["way/west", "way/across", "way/far"],
            "geometry": [
                _wgs84(west + 120, north - 1_880, west + 880, north - 1_120),
                _wgs84(west + 520, north - 1_880, west + 1_480, north - 1_120),
                box(100, 10, 101, 11).wkb,
            ],
        }
    )
    table = eunis.label_corpus(shapes, tmp_path / "map.tif", LEGEND, workers)
    assert table["polygon_id"].to_list() == ["way/west", "way/across", "way/far"]
    assert table["max_eunis_share_label"][0] == "U62 - Volcanic field"
    assert table["eunis_code"].to_list()[:2] == [[8602], [8602, 9101]]
    assert table["eunis_shares"].to_list()[1] == pytest.approx([0.5, 0.5], abs=0.15)
    assert table["unlabelled_reason"].to_list() == [None, None, "bounding_box_no_overlap"]
    assert table.schema["max_eunis_share_code"] == pl.UInt16


def test_label_operations_replace_the_folder_and_delete_its_other_files(tmp_path):
    parts = [tmp_path / "train-00000-of-00002.parquet", tmp_path / "train-00001-of-00002.parquet"]
    shapes = ["polygons/shapes/train-00001-of-00002.parquet", "polygons/shapes/train-00000-of-00002.parquet"]
    published = ["polygons/eunis/train-00000-of-00003.parquet", "polygons/eunis/train-00000-of-00002.parquet"]
    for path in parts:
        path.write_bytes(b"x")
    ops = label_operations("polygons/eunis", parts, shapes, published)
    assert [(type(op), op.path_in_repo) for op in ops] == [
        (CommitOperationAdd, "polygons/eunis/train-00000-of-00002.parquet"),
        (CommitOperationAdd, "polygons/eunis/train-00001-of-00002.parquet"),
        (CommitOperationDelete, "polygons/eunis/train-00000-of-00003.parquet"),
    ]


def test_label_operations_refuse_parts_that_are_not_the_shapes_files(tmp_path):
    with pytest.raises(typer.BadParameter, match="one labelled file per file"):
        label_operations("polygons/eunis", [tmp_path / "train-00000-of-00001.parquet"], [], [])
