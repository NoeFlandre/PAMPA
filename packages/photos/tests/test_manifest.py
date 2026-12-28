import polars as pl
import pytest

from pampa_photos.fetch import manifest

JS = (
    'var CLUSTER_DATA = [{"id": 7, "samples": ['
    '{"id": "111", "platform": "mapillary", "url": "https://cdn.example/a.jpg?oe=6AFA944C", "lat": 1.5, '
    '"lon": 2.5, "captured_at": "2020-01-01T00:00:00Z", "license": "CC BY-SA 4.0", "country": "France", '
    '"continent": "europe"},'
    '{"id": "222", "platform": "wikimedia", "url": "/home/ananth/x.jpg", "lat": 0, "lon": 0, '
    '"captured_at": "", "license": "", "country": "", "continent": ""}]},'
    '{"id": 8, "samples": [{"id": "333", "platform": "kartaview", "url": "https://storage.example/b.jpg", '
    '"lat": 3.0, "lon": 4.0, "captured_at": "2021-02-02T00:00:00Z", "license": "CC BY 2.0", '
    '"country": "Spain", "continent": "europe"}]}];\nvar TARGET_H3_RES = 8;'
)

RAW = pl.DataFrame(
    {
        "Platform": ["flickr", "flickr", "mapillary", "wikimedia"],
        "Photo_ID": ["1", "2", "9", "5"],
        "Image_URL": [
            "https://live.example/1.jpg",
            "/home/ananth/2.jpg",
            "mapillary://9",
            "/home/ananth/5.jpg",
        ],
        "Latitude": [10.0, 11.0, 12.0, 13.0],
        "Longitude": [20.0, 21.0, 22.0, 23.0],
        "Captured_At": ["2010-01-01T00:00:00Z", "2011-01-01", "2012-01-01T00:00:00Z", "2013-01-01"],
        "License": ["CC BY-NC 4.0", "CC BY-NC 4.0", "CC BY-SA 4.0", "CC BY-SA 3.0"],
        "country": ["Italy", "Italy", "Peru", "Chile"],
        "continent": ["europe", "europe", "south-america", "south-america"],
    }
)


def test_normalize_raw_renames_and_keeps_the_photo_columns():
    out = manifest.normalize_raw(RAW)
    assert out.columns == manifest.PHOTO_COLUMNS
    assert out["url"][0] == "https://live.example/1.jpg"


def test_parse_cluster_samples_keeps_only_https_samples():
    samples = manifest.parse_cluster_samples(JS)
    assert samples["platform"].to_list() == ["mapillary", "kartaview"]
    assert samples["photo_id"].to_list() == ["111", "333"]
    assert "cluster_id" not in samples.columns
    assert samples.row(0, named=True) == {
        "platform": "mapillary",
        "photo_id": "111",
        "url": "https://cdn.example/a.jpg?oe=6AFA944C",
        "lat": 1.5,
        "lon": 2.5,
        "captured_at": "2020-01-01T00:00:00Z",
        "license": "CC BY-SA 4.0",
    }


def test_parse_cluster_samples_without_a_usable_sample_keeps_the_column_types():
    samples = manifest.parse_cluster_samples('var CLUSTER_DATA =[{"samples": [{"id": 1}]}]')
    assert samples.is_empty()
    assert samples.columns == manifest.PHOTO_COLUMNS
    assert samples.schema["lat"] == pl.Float64


def test_build_manifest_keeps_https_raw_rows_and_prefers_them_over_samples():
    raw = manifest.normalize_raw(RAW)
    samples = manifest.parse_cluster_samples(
        JS.replace('"id": "111"', '"id": "1"').replace('"platform": "mapillary"', '"platform": "flickr"')
    )
    out = manifest.build_manifest(raw, samples)
    flickr_1 = out.filter((pl.col("platform") == "flickr") & (pl.col("photo_id") == "1")).row(0, named=True)
    assert flickr_1["url"] == "https://live.example/1.jpg"
    assert out.filter(pl.col("platform") == "mapillary").height == 0
    assert out.columns == manifest.PHOTO_COLUMNS
    assert out.select("platform", "photo_id").rows() == [("flickr", "1"), ("kartaview", "333")]


def test_build_manifest_takes_a_source_table_with_other_number_types():
    raw = manifest.normalize_raw(RAW).with_columns(pl.col("lat", "lon").cast(pl.Float32))
    assert manifest.build_manifest(raw, manifest.parse_cluster_samples(JS)).height == 3


@pytest.fixture
def audit_tree(tmp_path, write_table):
    write_table(tmp_path / "raw" / "geo_space_cleaned.parquet", RAW)
    (tmp_path / "ananthu").mkdir()
    (tmp_path / "ananthu" / "cluster_samples_k_40000_data.js").write_text(JS, encoding="utf-8")
    return tmp_path


def test_main_writes_the_manifest(audit_tree, tmp_path, monkeypatch, capsys):
    work = tmp_path / "new" / "work"
    monkeypatch.setenv("PHOTOS_INPUTS", str(audit_tree))
    monkeypatch.setenv("PHOTOS_WORK", str(work))
    manifest.main()
    manifest.main()  # again, into the same folder
    said = capsys.readouterr().out
    assert "total candidates: 3" in said
    assert "photos placed in their countries: started" in said
    written = pl.read_parquet(work / "manifest.parquet")
    assert written.columns == manifest.MANIFEST_COLUMNS
    assert sorted(written["platform"].unique().to_list()) == ["flickr", "kartaview", "mapillary"]
    assert written.filter(pl.col("platform") == "flickr").height == 1


@pytest.mark.parametrize("name", ["raw", "ananthu"])
def test_main_needs_its_inputs(tmp_path, monkeypatch, name):
    monkeypatch.setenv("PHOTOS_INPUTS", str(tmp_path))
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    with pytest.raises(FileNotFoundError):
        manifest.main()
