import json

import polars as pl
import pystac.validation

from pampa_corpus.publish import card, stac


def _points(lats, lons):
    return pl.LazyFrame({"lat": lats, "lon": lons})


def test_bbox_is_west_south_east_north():
    assert stac.bbox(_points([48.8, -33.9, 10.0], [2.3, 18.4, -70.5])) == [-70.5, -33.9, 18.4, 48.8]


def test_collection_extent_is_the_bbox_up_to_the_snapshot():
    document = stac.collection("me/data", [-70.5, -33.9, 18.4, 48.8])
    assert document["extent"] == {
        "spatial": {"bbox": [[-70.5, -33.9, 18.4, 48.8]]},
        "temporal": {"interval": [[None, "2026-07-25T21:38:32Z"]]},
    }


def test_collection_describes_the_dataset():
    document = stac.collection("me/data", [0.0, 0.0, 1.0, 1.0])
    assert (document["id"], document["title"]) == ("me-data", card.TITLE)
    assert document["keywords"] == list(card.TAGS)
    assert document["license"] == "other"  # several licences, each linked
    every = json.loads(json.dumps(document["links"]))  # typed: a list of links
    links = {link["rel"]: link["href"] for link in every if link["rel"] != "license"}
    assert links["self"] == "https://huggingface.co/datasets/me/data/resolve/main/stac/collection.json"
    assert links["describedby"] == "https://huggingface.co/datasets/me/data"
    described = [(link["type"], link["title"]) for link in every if link["rel"] == "describedby"]
    assert described == [("text/html", "Dataset card")]
    licences = [(link["href"], link["type"], link["title"]) for link in every if link["rel"] == "license"]
    assert licences == [
        ("https://opendatacommons.org/licenses/odbl/1-0/", "text/html", "ODbL-1.0"),
        ("https://creativecommons.org/licenses/by-sa/4.0/", "text/html", "CC-BY-SA-4.0"),
    ]


def test_write_puts_the_collection_at_its_path(tmp_path):
    path = stac.write(_points([1.0, 2.0], [3.0, 4.0]), tmp_path, "me/data")
    assert path == tmp_path / stac.PATH
    written = json.loads(path.read_text())
    assert written["extent"]["spatial"]["bbox"] == [[3.0, 1.0, 4.0, 2.0]]
    assert pystac.validation.validate_dict(written)  # the core schemas ship with pystac: no network
