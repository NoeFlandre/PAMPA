import polars as pl
from pampa_common import countries

from pampa_photos.fetch import landscape
from pampa_photos.fetch.manifest import PHOTO_COLUMNS
from pampa_photos.layout import PUBLISHED

SUBSET = pl.DataFrame(
    {
        "photo_id": [7, 8, 7],
        "latitude": [45.0, -3.5, 45.0],
        "longitude": [6.0, 20.25, 6.1],
        "observed_on": ["2024-05-01", "2023-01-02", "2024-05-01"],
        "license": ["CC0", "CC-BY-NC", "CC0"],
        "url_medium": ["https://x/7/medium.jpg", "https://x/8/medium.jpg", "https://x/7/medium.jpg"],
        "h3_cell": [1, 2, 1],
        "cell_rank": [0, 1, 2],
    }
)


def test_unique_photos_keeps_the_first_row_of_each_photo():
    out = landscape.unique_photos(SUBSET)
    assert out["photo_id"].to_list() == [7, 8]
    assert out["longitude"].to_list() == [6.0, 20.25]


def test_landscape_rows_are_manifest_rows_of_the_landscape_source():
    rows = landscape.landscape_rows(SUBSET)
    assert rows.columns == PHOTO_COLUMNS
    assert rows["platform"].unique().to_list() == ["inaturalist"]
    assert rows["photo_id"].to_list() == ["7", "8"]
    assert rows["url"].to_list() == ["https://x/7/medium.jpg", "https://x/8/medium.jpg"]
    assert rows["captured_at"].to_list() == ["2024-05-01", "2023-01-02"]
    assert rows["license"].to_list() == ["CC0", "CC-BY-NC"]


def test_replace_landscape_rows_keeps_the_other_rows_and_is_idempotent():
    rows = landscape.landscape_rows(SUBSET)
    other = rows.with_columns(platform=pl.lit("flickr"))
    manifest = pl.concat([rows, other])
    once = landscape.replace_landscape_rows(manifest, landscape.landscape_rows(SUBSET.head(1)))
    assert once.filter(pl.col("platform") == "inaturalist").height == 1
    assert once.filter(pl.col("platform") == "flickr").height == 2
    again = landscape.replace_landscape_rows(once, landscape.landscape_rows(SUBSET.head(1)))
    assert again.equals(once)


def test_the_subset_is_read_from_the_copy_in_the_published_dataset():
    assert landscape.SUBSET_REPO == PUBLISHED
    assert landscape.SUBSET_FILE == "sources/inaturalist/data/contrast_ge_0_04/part-00000.parquet"


def test_the_upstream_is_pinned_to_the_revision_the_copy_was_made_from():
    assert landscape.UPSTREAM == "NoeFlandre/inat-landscape-filtering"
    assert len(landscape.UPSTREAM_REVISION) == 40
    assert landscape.upstream_file("embeddings/x.parquet") == (
        f"datasets/NoeFlandre/inat-landscape-filtering@{landscape.UPSTREAM_REVISION}/embeddings/x.parquet"
    )


def test_the_command_puts_the_subset_in_place_of_the_landscape_rows_of_the_manifest(
    tmp_path, monkeypatch, capsys
):
    asked = []

    def download(*args):
        asked.append(args)
        SUBSET.with_columns(another=pl.lit("x")).write_parquet(tmp_path / "subset.parquet")
        return tmp_path / "subset.parquet"

    monkeypatch.setattr(landscape.hub, "download_file", download)
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    old = countries.place(landscape.landscape_rows(SUBSET).with_columns(photo_id=pl.lit("old")))
    other = old.with_columns(platform=pl.lit("flickr")).head(1)
    pl.concat([old, other]).write_parquet(tmp_path / "manifest.parquet")
    landscape.main()
    assert asked == [(landscape.SUBSET_REPO, landscape.SUBSET_FILE, tmp_path / "landscape")]
    written = pl.read_parquet(tmp_path / "manifest.parquet")
    assert written.select("platform", "photo_id").rows() == [
        ("flickr", "old"),
        ("inaturalist", "7"),
        ("inaturalist", "8"),
    ]
    said = capsys.readouterr().out
    assert "photos placed in their countries: started" in said
    assert "2 photos in the landscape subset" in said
