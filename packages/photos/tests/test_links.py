import polars as pl

from pampa_photos.fetch import links


def test_read_wikimedia_gives_https_links_by_photo(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text(
        "id,url,landmark_id\n"
        "00a1,http://upload.wikimedia.org/wikipedia/commons/a/a1/A.jpg,1\n"
        "00b2,https://upload.wikimedia.org/wikipedia/commons/b/b2/B.jpg,2\n",
        encoding="utf-8",
    )
    out = links.read_wikimedia(path)
    assert out.rows() == [
        ("00a1", "https://upload.wikimedia.org/wikipedia/commons/a/a1/A.jpg"),
        ("00b2", "https://upload.wikimedia.org/wikipedia/commons/b/b2/B.jpg"),
    ]


def test_public_links_replace_local_paths_and_mapillary_keys_and_keep_the_rest():
    frame = pl.DataFrame(
        {
            "platform": ["wikimedia", "wikimedia", "iwildcam", "flickr", "mapillary"],
            "photo_id": ["00a1", "zz", "c1", "f1", "m1"],
            "url": [
                "/home/x/00a1.jpg",
                "/home/x/zz.jpg",
                "/home/x/c1.jpg",
                "https://f/1.jpg",
                "mapillary://m1",
            ],
            "lat": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    wikimedia = pl.DataFrame({"photo_id": ["00a1"], "url": ["https://upload.wikimedia.org/a.jpg"]})
    out = links.public(frame, wikimedia)
    assert out.columns == frame.columns
    assert out["url"].to_list() == [
        "https://upload.wikimedia.org/a.jpg",
        None,
        None,
        "https://f/1.jpg",
        "https://www.mapillary.com/app/?pKey=m1",
    ]
    assert out["photo_id"].to_list() == frame["photo_id"].to_list()
