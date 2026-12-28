import h3.api.basic_int as h3_int
import polars as pl

from pampa_photos import layout
from pampa_photos.publish import caption_counts, maps

PARIS = (48.85, 2.35)
TOKYO = (35.68, 139.69)


def _captions(root, model: str, platform: str, rows: list[tuple[str, str | None]]) -> None:
    folder = root / "captions" / model / platform
    folder.mkdir(parents=True, exist_ok=True)
    ids, texts = zip(*rows, strict=True)
    pl.DataFrame({"platform": platform, "photo_id": list(ids), "caption": list(texts)}).write_parquet(
        folder / "shards-00000-00001.parquet"
    )


def _points(rows: list[tuple[str, str, tuple[float, float] | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "platform": [platform for platform, _, _ in rows],
            "photo_id": [photo for _, photo, _ in rows],
            "lat": [point[0] if point else None for _, _, point in rows],
            "lon": [point[1] if point else None for _, _, point in rows],
        },
        schema={"platform": pl.String, "photo_id": pl.String, "lat": pl.Float64, "lon": pl.Float64},
    )


def test_a_photo_captioned_by_either_model_counts_once(tmp_path):
    _captions(tmp_path, layout.GEMMA, "flickr", [("a", "a lake"), ("b", "a road")])
    _captions(tmp_path, layout.LFM, "flickr", [("a", "a lake"), ("c", "a field")])
    _captions(tmp_path, layout.LFM, "wikimedia", [("a", "a church"), ("d", None)])
    found = caption_counts.captioned(tmp_path / "captions").sort("platform", "photo_id")
    assert found.rows() == [("flickr", "a"), ("flickr", "b"), ("flickr", "c"), ("wikimedia", "a")]


def test_captioned_photos_are_counted_per_cell_of_the_map_resolution_and_unplaced_ones_go():
    keys = pl.DataFrame(
        {"platform": ["flickr", "flickr", "mapillary", "flickr"], "photo_id": ["a", "b", "a", "z"]}
    )
    points = _points(
        [
            ("flickr", "a", PARIS),
            ("flickr", "b", PARIS),
            ("mapillary", "a", TOKYO),
            ("flickr", "z", None),
            ("flickr", "not-captioned", TOKYO),
        ]
    )
    found = caption_counts.cell_counts(keys, points)
    paris = h3_int.latlng_to_cell(*PARIS, maps.CELL_RESOLUTION)
    tokyo = h3_int.latlng_to_cell(*TOKYO, maps.CELL_RESOLUTION)
    assert dict(found.iter_rows()) == {paris: 2, tokyo: 1}


def test_the_map_is_written(tmp_path):
    keys = pl.DataFrame({"platform": ["flickr"], "photo_id": ["a"]})
    path = caption_counts.counts_map(
        caption_counts.cell_counts(keys, _points([("flickr", "a", PARIS)])), tmp_path / "map.png"
    )
    assert path.read_bytes().startswith(b"\x89PNG")


def test_the_map_takes_another_label_under_its_key(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(caption_counts.worldmap, "save", lambda fig, path: drawn.append(fig) or path)
    keys = pl.DataFrame({"platform": ["flickr"], "photo_id": ["a"]})
    cells = caption_counts.cell_counts(keys, _points([("flickr", "a", PARIS)]))
    caption_counts.counts_map(cells, tmp_path / "map.pdf", label="")
    assert drawn[0].axes[1].get_xlabel() == ""


def test_the_card_shows_the_map_under_the_summary():
    template = (maps.ASSETS.parent / "TEMPLATE.md").read_text(encoding="utf-8")
    assert f"]({layout.CAPTION_COUNTS})" in template
    assert template.index(layout.CAPTION_COUNTS) < template.index("## Quick start")
