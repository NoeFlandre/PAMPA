"""Photos as eval units: pairing, gold, pool layout, sample order, compacted files."""

from pathlib import Path

import polars as pl

from pampa_assessment.photos import (
    captions_of,
    eligible_pool,
    for_captioner,
    keyed_photos,
    labelled_head,
    paired_photos,
    sampled_order,
    stored_index,
    texts_of,
    with_gold,
)
from pampa_assessment.sampling import round_robin
from support import photo_order, write_raster


def index_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "flickr", "mapillary", "flickr"],
            "photo_id": ["1", "2", "3", "4", "1"],
            "lat": [46.0, 46.1, None, 47.0, 46.0],
            "lon": [7.0, 7.1, 7.2, 8.0, 7.0],
            "status": ["ok", "ok", "ok", "http_404", "ok"],
        }
    )


def captions_frame(texts: dict[str, str], cut: str | None = None) -> pl.DataFrame:
    rows = [
        {
            "platform": "flickr",
            "photo_id": photo,
            "caption": text,
            "finish_reason": "stop",
        }
        for photo, text in texts.items()
    ]
    if cut:
        rows[0]["finish_reason"] = cut
    return pl.DataFrame(rows)


def test_paired_photos_keep_stored_photos_with_both_captions_within_budget() -> None:
    gemma = captions_frame({"1": "a forest", "2": "a field", "3": "a lake"}, cut="length")
    lfm = captions_frame({"1": "a forest", "2": "a field", "3": "a lake"})
    paired = paired_photos(index_frame(), gemma, lfm)
    assert paired["photo_id"].to_list() == ["2"]
    assert paired.columns == ["platform", "photo_id", "lat", "lon", "gemma4", "lfm3_vl"]


def test_paired_photos_drop_missing_or_empty_captions() -> None:
    gemma = captions_frame({"1": "", "2": "a field"})
    lfm = captions_frame({"1": "a forest", "2": "a field"})
    assert paired_photos(index_frame(), gemma, lfm)["photo_id"].to_list() == ["2"]


def test_with_gold_keeps_classified_photos_and_their_code() -> None:
    photos = paired_photos(
        index_frame(),
        captions_frame({"1": "a", "2": "b"}),
        captions_frame({"1": "c", "2": "d"}),
    )
    kept = with_gold(photos, [None, 4001])
    assert kept["photo_id"].to_list() == ["2"]
    assert kept["code"].to_list() == [4001]


def test_eligible_pool_has_corpus_columns_and_one_code_per_photo() -> None:
    photos = with_gold(
        paired_photos(
            index_frame(),
            captions_frame({"1": "a", "2": "b"}),
            captions_frame({"1": "c", "2": "d"}),
        ),
        [4001, None],
    )
    pool = eligible_pool(photos)
    assert pool.columns[:4] == ["id", "cell", "polygon_id", "gold_codes"]
    assert pool["region"].to_list() == ["flickr"]
    assert pool["id"].to_list() == ["flickr/1"]
    assert pool["gold_codes"].to_list() == [[4001]]
    assert pool["cell"].str.len_chars().to_list() == [15]


def test_sampled_order_follows_round_robin_and_keeps_both_captions() -> None:
    photos = with_gold(
        paired_photos(
            index_frame().filter(pl.col("status") == "ok").filter(pl.col("lat").is_not_null()),
            captions_frame({"1": "a", "2": "b"}),
            captions_frame({"1": "c", "2": "d"}),
        ),
        [4001, 4002],
    )
    pool = eligible_pool(photos)
    order = sampled_order(pool, texts_of(photos), seed=42, limit=1)
    assert order.height == 1
    assert {"gemma4", "lfm3_vl", "round", "position"} <= set(order.columns)
    assert order["id"].to_list()[0] in {"flickr/1", "flickr/2"}


def test_for_captioner_picks_one_text_in_the_worker_layout() -> None:
    order = photo_order()
    layout = for_captioner(order, "lfm3_vl")
    assert layout.columns[:3] == ["id", "text", "region"]
    assert layout["text"].to_list() == ["lfm words"]


def test_texts_of_joins_platform_and_photo_id() -> None:
    photos = pl.DataFrame({"platform": ["flickr"], "photo_id": ["9"], "gemma4": ["g"], "lfm3_vl": ["l"]})
    assert texts_of(photos).to_dict(as_series=False) == {
        "id": ["flickr/9"],
        "gemma4": ["g"],
        "lfm3_vl": ["l"],
    }


def test_compacted_files_are_read_by_model_and_prefix(tmp_path: Path) -> None:
    pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "lat": [46.0],
            "lon": [7.0],
            "status": ["ok"],
        }
    ).write_parquet(tmp_path / "index__shard-00000.parquet")
    pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "caption": ["x"],
            "finish_reason": ["stop"],
        }
    ).write_parquet(tmp_path / "captions__gemma-4-E4B-it__flickr__shard-00007.parquet")
    pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["1"],
            "caption": ["y"],
            "finish_reason": ["stop"],
        }
    ).write_parquet(tmp_path / "captions__LFM3-VL-2B__flickr__shard-00007.parquet")
    assert stored_index(tmp_path)["photo_id"].to_list() == ["1"]
    assert captions_of(tmp_path, "gemma4")["caption"].to_list() == ["x"]
    assert captions_of(tmp_path, "lfm3_vl")["caption"].to_list() == ["y"]


def test_gold_codes_of_reads_the_raster_under_each_photo(tmp_path: Path) -> None:
    import numpy as np
    from pyproj import Transformer

    from pampa_assessment.labelling import WGS84
    from pampa_assessment.photos import gold_codes_of
    from support import RASTER_CRS

    data = np.full((10, 10), 4002, dtype=np.uint16)
    data[:, :5] = 4001
    path = write_raster(tmp_path / "eunis.tif", data)
    back = Transformer.from_crs(RASTER_CRS, WGS84, always_xy=True).transform
    left = back(2.5, 5.5)
    right = back(7.5, 5.5)
    photos = pl.DataFrame(
        {
            "platform": ["flickr", "flickr"],
            "photo_id": ["1", "2"],
            "lat": [left[1], right[1]],
            "lon": [left[0], right[0]],
        }
    )
    kept = gold_codes_of(photos, path)
    assert kept["photo_id"].to_list() == ["1", "2"]
    assert kept["code"].to_list() == [4001, 4002]


def test_captions_of_keeps_one_row_per_photo(tmp_path: Path) -> None:
    rows = {
        "platform": ["flickr"],
        "photo_id": ["1"],
        "caption": ["x"],
        "finish_reason": ["stop"],
    }
    for shard in ("00007", "00012"):
        pl.DataFrame(rows).write_parquet(
            tmp_path / f"captions__gemma-4-E4B-it__flickr__shard-{shard}.parquet"
        )
    assert captions_of(tmp_path, "gemma4")["photo_id"].to_list() == ["1"]


def test_keyed_photos_without_gold_has_no_gold_column() -> None:
    photos = pl.DataFrame({"platform": ["flickr"], "photo_id": ["1"], "lat": [46.0], "lon": [7.0]})
    keyed = keyed_photos(photos)
    assert keyed.columns == ["id", "cell", "polygon_id", "region", "lat", "lon"]
    assert keyed["id"].to_list() == ["flickr/1"]


def test_labelled_head_keeps_coded_photos_and_renumbers_positions() -> None:
    head = pl.DataFrame({"id": ["a", "b", "c", "d"], "position": [0, 1, 2, 3]})
    kept = labelled_head(head, [10, None, 30, 40], limit=2)
    assert kept["id"].to_list() == ["a", "c"]
    assert kept["position"].to_list() == [0, 1]
    assert kept["gold_codes"].to_list() == [[10], [30]]


def test_caption_folder_is_the_name_of_the_captioner_model() -> None:
    from pampa_assessment.photos import CAPTIONERS, caption_folder

    assert {key: caption_folder(key) for key in CAPTIONERS} == {
        "gemma4": "gemma-4-E4B-it",
        "lfm3_vl": "LFM3-VL-2B",
    }


def test_for_captioner_keeps_every_column_the_workers_read() -> None:
    order = photo_order()
    assert for_captioner(order, "gemma4").to_dicts() == [
        {
            "id": "flickr/1",
            "text": "gemma words",
            "region": "flickr",
            "polygon_id": "flickr/1",
            "cell": "8a",
            "lat": 46.0,
            "lon": 7.0,
            "gold_codes": [4001],
            "round": 0,
            "position": 0,
        }
    ]


def test_labelled_head_drops_the_code_and_keeps_the_position_type() -> None:
    head = pl.DataFrame({"id": ["a"], "position": [5]})
    kept = labelled_head(head, [10], limit=1)
    assert kept.columns == ["position", "id", "gold_codes"]
    assert kept.schema["position"] == pl.Int64


def test_a_photo_indexed_or_captioned_twice_keeps_its_first_row(tmp_path: Path) -> None:
    keys = {"platform": ["mapillary", "flickr", "flickr"], "photo_id": ["1", "1", "1"]}
    pl.DataFrame(
        {**keys, "lat": [1.0, 2.0, 2.0], "lon": [3.0, 4.0, 4.0], "status": ["ok"] * 3}
    ).write_parquet(tmp_path / "index__shard-00000.parquet")
    pl.DataFrame({**keys, "caption": ["x", "y", "z"], "finish_reason": ["stop"] * 3}).write_parquet(
        tmp_path / "captions__gemma-4-E4B-it__flickr__shard-00000.parquet"
    )
    index = stored_index(tmp_path).sort("lat")
    assert index.columns == ["platform", "photo_id", "lat", "lon", "status"]
    assert index.rows() == [("mapillary", "1", 1.0, 3.0, "ok"), ("flickr", "1", 2.0, 4.0, "ok")]
    captions = captions_of(tmp_path, "gemma4")
    assert captions.columns == ["platform", "photo_id", "caption", "finish_reason"]
    assert captions["caption"].to_list() == ["x", "y"]


def test_eligible_pool_keeps_where_each_photo_is() -> None:
    photos = pl.DataFrame(
        {"platform": ["flickr"], "photo_id": ["1"], "lat": [46.0], "lon": [7.0], "code": [4001]}
    )
    assert eligible_pool(photos).select("lat", "lon").row(0) == (46.0, 7.0)


def test_sampled_order_follows_the_seed() -> None:
    pool = pl.DataFrame({"id": [f"flickr/{i}" for i in range(9)], "cell": ["8a"] * 9})
    for seed in (1, 2):
        order = sampled_order(pool, pool.select("id", text="id"), seed=seed, limit=4)
        assert order["id"].to_list() == round_robin(pool, seed)["id"].to_list()[:4]
