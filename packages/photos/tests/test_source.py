"""The list of photos the pipeline starts from: the private table, or the published index."""

import polars as pl
import pytest

from pampa_photos import hub
from pampa_photos.fetch import index, links, manifest, mapillary_fetch, source
from pampa_photos.layout import PUBLISHED

LICENSE = "CC BY 2.0"
ROWS = [
    ("flickr", "1", "https://live.example/1.jpg", LICENSE, "ok", "flickr/shard-00000.parquet"),
    ("flickr", "2", "https://live.example/2.jpg", "All Rights Reserved", "ok", "flickr/shard-00000.parquet"),
    ("inaturalist", "3", "https://inat.example/3.jpg", LICENSE, "not_attempted", None),
    ("mapillary", "4", f"{links.MAPILLARY_PAGE}4", LICENSE, "ok", "mapillary/shard-00000.parquet"),
    ("mapillary", "6", f"{links.MAPILLARY_PAGE}6", LICENSE, "no_public_link_mapillary_key", None),
    ("wikimedia", "5", "https://upload.wikimedia.org/5.jpg", LICENSE, "ok", "wikimedia/shard-00000.parquet"),
    ("wildobs", "7", None, LICENSE, "ok", "wildobs/shard-00000.parquet"),
]
INDEX = pl.DataFrame(
    ROWS, schema=["platform", "photo_id", "url", "license", "status", "shard"], orient="row"
).select(
    "platform",
    "photo_id",
    "url",
    lat=pl.lit(1.5),
    lon=pl.lit(2.5),
    captured_at=pl.lit("2020-01-01"),
    license="license",
    country=pl.lit("Testland"),
    continent=pl.lit("europe"),
    status="status",
    bytes=pl.when(pl.col("status") == "ok").then(9).otherwise(0).cast(pl.Int64),
    shard="shard",
    embedded=pl.col("status") == "ok",
)


@pytest.fixture
def published(tmp_path, monkeypatch):
    """The published index, in two files, and no private table. Returns what was asked of the Hub."""
    folder = tmp_path / "published"
    (folder / "index").mkdir(parents=True)
    INDEX.head(3).write_parquet(folder / "index" / "part-00000.parquet")
    INDEX.tail(-3).write_parquet(folder / "index" / "part-00001.parquet")
    asked = []
    monkeypatch.setattr(hub, "download_files", lambda *given: asked.append(given) or folder)
    monkeypatch.delenv("PHOTOS_INPUTS", raising=False)
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    return asked


def test_the_private_table_is_read_when_its_folder_is_given(tmp_path, write_table, monkeypatch, steps):
    monkeypatch.setenv("PHOTOS_INPUTS", str(tmp_path))
    write_table(tmp_path / "raw" / "geo_space_cleaned.parquet", {"Platform": ["flickr"], "Extra": [1]})
    assert source.table(["Platform"]).to_dicts() == [{"Platform": "flickr"}]
    assert "private table read: started" in steps()


def test_without_it_the_index_of_the_published_dataset_is_read(tmp_path, published, steps):
    table = source.table(source.RAW_COLUMNS)
    assert published == [(["index/*.parquet"], tmp_path / "work" / "published", hub.MAIN, PUBLISHED)]
    assert table.columns == source.RAW_COLUMNS
    assert table.row(0) == ("flickr", "1", "https://live.example/1.jpg", 1.5, 2.5, "2020-01-01", LICENSE)
    assert "published index read: started" in steps()


@pytest.mark.usefixtures("published")
def test_a_mapillary_page_is_read_as_the_id_that_the_graph_api_takes():
    table = source.table(mapillary_fetch.SOURCE_COLUMNS)
    assert mapillary_fetch.candidates(table)["photo_id"].to_list() == ["4", "6"]
    assert table.filter(pl.col("Platform") != "mapillary")["Image_URL"].to_list() == [
        url for platform, _, url, *_ in ROWS if platform != "mapillary"
    ]


@pytest.mark.usefixtures("published")
def test_the_manifest_holds_the_public_links_whose_photo_may_be_shared(tmp_path, capsys):
    manifest.main()
    written = pl.read_parquet(tmp_path / "work" / "manifest.parquet")
    assert written.columns == manifest.MANIFEST_COLUMNS
    assert written["photo_id"].to_list() == ["1", "3", "5"]
    assert "left out, their license does not allow sharing them: 1" in capsys.readouterr().out


@pytest.mark.usefixtures("published")
def test_the_index_made_from_the_published_one_is_the_same():
    raw = manifest.normalize_raw(source.table(source.RAW_COLUMNS))
    stored = INDEX.filter(status="ok")
    made = index.build_index(
        raw,
        raw.clear(),
        stored.select(*index.ATTEMPT_COLUMNS, "shard"),
        stored.select("platform", "photo_id", "embedded"),
    )
    made = links.public(made, links.wikimedia_links())
    columns = [name for name in index.INDEX_COLUMNS if name not in {"country", "continent"}]
    made = made.select(columns).with_columns(pl.selectors.categorical().cast(pl.String))
    assert made.equals(INDEX.select(columns).sort("platform", "photo_id"))
