import json
from datetime import UTC, datetime

import polars as pl
import pystac.validation
import yaml

from pampa_photos.publish import card, stac

NOW = datetime(2026, 12, 9, tzinfo=UTC)
INDEX = pl.LazyFrame(
    {
        "status": ["ok", "ok", "ok", "http_404", "ok", "ok", "ok"],
        "lat": [48.8, -33.9, 10.0, 80.0, 1.0, 1.0, 1.0],
        "lon": [2.3, 18.4, -70.5, 170.0, 1.0, 1.0, 1.0],
        "captured_at": [
            "2012-03-04T10:00:00+00:00",
            "2019-11-30",  # a bare date, as iNaturalist gives
            "1970-01-01T00:00:00",  # a camera default date
            "1999-01-01",  # not stored
            None,
            "0000-01-01 00:00:00",  # year 0, which Python cannot hold
            "1808-06-01",  # before the first photograph
        ],
    }
)


def test_extent_covers_the_stored_photos_only():
    bbox, _ = stac.extent(INDEX, NOW)
    assert bbox == [-70.5, -33.9, 18.4, 48.8]


def test_extent_spans_the_good_dates_from_the_first_to_the_end_of_the_last_day():
    _, interval = stac.extent(INDEX, NOW)
    assert interval == [datetime(2012, 3, 4, tzinfo=UTC), datetime(2019, 11, 30, 23, 59, 59, tzinfo=UTC)]


def test_collection_is_valid_stac_and_describes_the_dataset():
    interval = [datetime(2012, 3, 4, tzinfo=UTC), datetime(2019, 11, 30, tzinfo=UTC)]
    document = stac.collection("me/photos", [0.0, 0.0, 1.0, 1.0], interval)
    assert pystac.validation.validate_dict(document)  # the core schemas ship with pystac: no network
    assert document["id"] == "me-photos"
    assert document["extent"] == {
        "spatial": {"bbox": [[0.0, 0.0, 1.0, 1.0]]},
        "temporal": {"interval": [["2012-03-04T00:00:00Z", "2019-11-30T00:00:00Z"]]},
    }
    assert document["license"] == "other"  # each photo keeps its own license
    links = {link["rel"]: link["href"] for link in json.loads(json.dumps(document["links"]))}
    assert links["self"] == "https://huggingface.co/datasets/me/photos/resolve/main/stac/collection.json"
    assert links["describedby"] == "https://huggingface.co/datasets/me/photos"
    assert links["license"] == "https://huggingface.co/datasets/me/photos#license"


def test_write_puts_the_collection_at_its_path(tmp_path):
    path = stac.write(INDEX, tmp_path, "me/photos", NOW)
    assert path == tmp_path / stac.PATH
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["extent"]["spatial"]["bbox"] == [[-70.5, -33.9, 18.4, 48.8]]
    assert pystac.validation.validate_dict(written)


def test_title_and_keywords_are_the_cards():
    front_matter = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8").split("---")[1]
    meta = yaml.safe_load(front_matter)
    assert (meta["pretty_name"], meta["tags"]) == (stac.TITLE, stac.KEYWORDS)
