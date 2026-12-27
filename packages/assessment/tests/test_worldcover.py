"""WorldCover: one-level legend, tile names, the VRT over tiles, the gold rule."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from pampa_assessment.answer.prompt import build_messages
from pampa_assessment.legend import load_legend
from pampa_assessment.prepare import worldcover
from pampa_assessment.prepare.labelling import Label, read_shape
from pampa_assessment.prepare.worldcover import (
    gold_codes,
    label_polygons,
    legend_table,
    tile_corner,
    tile_url,
    vrt,
)

PIXELS = 30


def write_tile(path: Path, lat: int, lon: int) -> Path:
    """A 3-degree tile of 30 by 30 pixels: tree cover west, grassland east."""
    data = np.full((PIXELS, PIXELS), 30, dtype=np.uint8)
    data[:, : PIXELS // 2] = 10
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=PIXELS,
        width=PIXELS,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(lon, lat + 3, 3 / PIXELS, 3 / PIXELS),
        nodata=0,
    ) as dst:
        dst.write(data, 1)
    return path


def test_legend_table_loads_as_a_one_level_legend() -> None:
    legend = load_legend(legend_table())
    identifiers = {item.identifier for item in legend.finest_classes()}
    assert len(identifiers) == 11
    assert {"TREE_COVER", "BUILT_UP", "MANGROVES"} <= identifiers


def test_worldcover_prompt_lists_the_land_cover_classes() -> None:
    _, user = build_messages("A village by a lake.", load_legend(legend_table()), "worldcover")
    assert user["content"].startswith("Land-cover classes:\n- TREE_COVER: Tree cover")


def test_tile_corner_reads_north_south_east_west() -> None:
    assert tile_corner("v200/2021/map/ESA_WorldCover_10m_2021_v200_N48E003_Map.tif") == (48, 3)
    assert tile_corner("v200/2021/map/ESA_WorldCover_10m_2021_v200_S12W078_Map.tif") == (-12, -78)


def test_tile_url_reads_over_http() -> None:
    assert tile_url("v200/x.tif").startswith("/vsicurl/https://esa-worldcover")


def test_polygons_are_labelled_through_the_vrt(tmp_path: Path) -> None:
    west = write_tile(tmp_path / "a.tif", 45, 3)
    east = write_tile(tmp_path / "b.tif", 45, 6)
    path = tmp_path / "map.vrt"
    path.write_text(vrt([(45, 3, str(west)), (45, 6, str(east))], tile_pixels=PIXELS))
    labels = label_polygons(
        [box(3.2, 45.5, 4.3, 47.5), box(3.2, 45.5, 5.8, 47.5), box(-50, -50, -49, -49)],
        path,
    )
    assert labels[0].codes == (10,)
    assert labels[1].codes == (10, 30)
    assert labels[2].reason == "all_nodata"


def test_gold_keeps_classes_at_a_tenth_or_more() -> None:
    label = Label(codes=(10, 30, 50), shares=(0.6, 0.35, 0.05), method="polygon")
    assert gold_codes(label) == [10, 30]


def test_read_shape_scales_large_windows_down() -> None:
    assert read_shape(1000, 1000, 10_000) == (100, 100)
    assert read_shape(10, 20, 10_000) == (10, 20)
    assert read_shape(0, 5, None) == (1, 5)


def test_with_gold_keeps_labelled_rows_and_renumbers_positions() -> None:
    import polars as pl

    from pampa_assessment.prepare.worldcover import with_gold

    order = pl.DataFrame({"id": ["a", "b", "c"], "position": [0, 1, 2]})
    labels = [
        Label(codes=(10,), shares=(1.0,), method="polygon"),
        Label(reason="all_nodata"),
        Label(codes=(30,), shares=(1.0,), method="polygon"),
    ]
    kept = with_gold(order, labels, limit=5)
    assert kept["id"].to_list() == ["a", "c"]
    assert kept["position"].to_list() == [0, 1]
    assert kept["gold_codes"].to_list() == [[10], [30]]


def test_label_wkb_gives_the_same_labels_in_one_or_two_processes(
    tmp_path: Path,
) -> None:
    from pampa_assessment.prepare.worldcover import label_wkb

    tile = write_tile(tmp_path / "a.tif", 45, 3)
    path = tmp_path / "map.vrt"
    path.write_text(vrt([(45, 3, str(tile))], tile_pixels=PIXELS))
    wkbs = [box(3.2, 45.5, 4.3, 47.5).wkb, box(4.6, 45.5, 5.8, 47.5).wkb]
    one = label_wkb(wkbs, path, workers=1)
    two = label_wkb(wkbs, path, workers=2)
    assert [label.codes for label in one] == [(10,), (30,)]
    assert [label.codes for label in two] == [(10,), (30,)]


def test_label_points_reads_the_class_under_each_point(tmp_path: Path) -> None:
    from pampa_assessment.prepare.worldcover import label_points

    tile = write_tile(tmp_path / "a.tif", 45, 3)
    path = tmp_path / "map.vrt"
    path.write_text(vrt([(45, 3, str(tile))], tile_pixels=PIXELS))
    lons, lats = [3.5, 5.5, -40.0], [46.0, 46.0, 46.0]
    assert label_points(lons, lats, path, workers=1) == [10, 30, None]
    assert label_points(lons, lats, path, workers=2) == [10, 30, None]


def test_worldcover_folder_names_the_no_pool_apart() -> None:
    from pampa_assessment.publish.pools import worldcover_folder

    assert worldcover_folder("yes", "gemma4-e4b-p2fb4856") == "worldcover/sentences/yes/gemma4"
    assert worldcover_folder("no", "lfm25-dspark-p2fb4856") == "worldcover/sentences/no/lfm25"


def test_label_corpus_keeps_the_shapes_order_and_names_each_class(tmp_path: Path) -> None:
    import polars as pl

    from pampa_assessment.prepare.worldcover import label_corpus

    west, east = write_tile(tmp_path / "a.tif", 45, 3), write_tile(tmp_path / "b.tif", 45, 6)
    path = tmp_path / "map.vrt"
    path.write_text(vrt([(45, 3, str(west)), (45, 6, str(east))], tile_pixels=PIXELS))
    polygons = [box(7.6, 45.5, 8.8, 47.5), box(3.2, 45.5, 4.3, 47.5), box(-50, 10, -49, 11)]
    shapes = pl.DataFrame(
        {
            "polygon_id": ["way/east", "way/west", "way/sea"],
            "lat": [46.5, 46.5, 10.5],
            "lon": [8.2, 3.7, -49.5],
            "geometry": [p.wkb for p in polygons],
        }
    )
    table = label_corpus(shapes, path, workers=2)
    assert table["polygon_id"].to_list() == ["way/east", "way/west", "way/sea"]
    assert table["max_worldcover_share_label"].to_list() == ["Grassland", "Tree cover", None]
    assert table["unlabelled_reason"].to_list() == [None, None, "all_nodata"]


def test_tile_key_groups_points_by_three_degree_tile() -> None:
    import polars as pl

    from pampa_assessment.prepare.worldcover import tile_key

    frame = pl.DataFrame({"lat": [47.9, 45.0, 44.99, -0.5], "lon": [3.0, 5.9, 3.1, -0.5]})
    keys = frame.select(tile_key()).to_series().to_list()
    assert keys[0] == keys[1]
    assert len(set(keys)) == 3


def test_the_legend_table_has_the_columns_and_types_of_the_eunis_one() -> None:
    import polars as pl

    table = legend_table()
    levels = [f"EUNIS{level}{suffix}" for suffix in ("", "_name") for level in (1, 2, 3)]
    assert table.columns == ["Code", *levels]
    assert table.schema["EUNIS2"] == table.schema["EUNIS3"] == pl.String
    assert table.row(4) == (50, "BUILT_UP", None, None, "Built-up", None, None)


def test_tile_corner_reads_three_digits_of_longitude() -> None:
    assert tile_corner("ESA_WorldCover_10m_2021_v200_N00W120_Map.tif") == (0, -120)
    corner = tile_corner("ESA_WorldCover_10m_2021_v200_N48E003_Map.tif")
    assert [type(value) for value in corner] == [int, int]


def test_vrt_puts_each_tile_at_whole_pixels_of_the_world_map() -> None:
    text = vrt([(81, -180, "a.tif"), (45, 3, "b.tif")], tile_pixels=PIXELS)
    assert '<DstRect xOff="0" yOff="0" xSize="30" ySize="30"/>' in text
    assert '<DstRect xOff="1830" yOff="360" xSize="30" ySize="30"/>' in text
    assert "</SimpleSource><SimpleSource>" in text


def test_gold_keeps_a_class_at_exactly_a_tenth() -> None:
    assert gold_codes(Label(codes=(10, 30), shares=(0.9, 0.1), method="polygon")) == [10, 30]


def test_read_shape_keeps_one_row_and_one_column() -> None:
    assert read_shape(5, 0, None) == (5, 1)
    assert read_shape(100, 100, 10_000) == (100, 100)
    assert read_shape(1, 10_000, 100) == (1, 1000)
    assert read_shape(10_000, 1, 100) == (1000, 1)


def test_with_gold_numbers_positions_as_the_order_does() -> None:
    import polars as pl

    from pampa_assessment.prepare.worldcover import with_gold

    order = pl.DataFrame({"id": ["a"], "position": [7]})
    kept = with_gold(order, [Label(codes=(10,), shares=(1.0,), method="polygon")], limit=1)
    assert kept.schema["position"] == pl.Int64


def test_tile_key_is_the_row_then_the_column_of_the_tile() -> None:
    import polars as pl

    from pampa_assessment.prepare.worldcover import tile_key

    frame = pl.DataFrame({"lat": [0.0, 2.9, 3.0, -0.5], "lon": [-180.0, -177.1, -177.0, 179.9]})
    keys = frame.select(tile_key())
    assert keys.columns == ["tile"]
    assert keys["tile"].to_list() == [0, 0, 1_001, -1_000 + 119]


def test_label_corpus_reads_the_polygons_tile_by_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    import polars as pl

    from pampa_assessment.prepare import worldcover

    asked: list[tuple[list[bytes], int]] = []

    def label(wkbs: list[bytes], _path: str, workers: int) -> list[Label]:
        asked.append((wkbs, workers))
        return [Label(reason="all_nodata") for _ in wkbs]

    monkeypatch.setattr(worldcover, "label_wkb", label)
    shapes = pl.DataFrame(
        {
            "polygon_id": ["d", "c", "b", "a"],
            "lat": [1.0, 0.5, 2.0, 2.0],
            "lon": [4.0, 1.0, 2.0, 1.0],
            "geometry": [b"d", b"c", b"b", b"a"],
        }
    )
    table = worldcover.label_corpus(shapes, "map.vrt", workers=3)
    assert asked == [([b"c", b"a", b"b", b"d"], 3)]
    assert table["polygon_id"].to_list() == ["d", "c", "b", "a"]


def test_a_very_large_polygon_is_read_at_a_coarser_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    monkeypatch.setattr(worldcover, "label_polygon", lambda _polygon, _map, *limits: asked.append(limits))

    label_polygons([box(3.2, 45.5, 4.3, 47.5)], write_tile(tmp_path / "a.tif", 45, 3))

    assert asked == [(worldcover.NODATA, worldcover.MAX_PIXELS)]
