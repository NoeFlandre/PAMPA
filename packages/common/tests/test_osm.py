"""OpenStreetMap ids."""

import polars as pl

from pampa_common.osm import area_polygon_id


def test_an_area_id_gives_the_way_or_the_relation_it_was_made_from() -> None:
    areas = pl.DataFrame({"area": [10, 11, None]})
    assert areas.select(polygon=area_polygon_id(pl.col("area")))["polygon"].to_list() == [
        "way/5",
        "relation/5",
        None,
    ]
