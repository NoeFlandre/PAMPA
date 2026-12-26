"""``pampa_common.stac``: the STAC Collection every PAMPA dataset has at ``stac/collection.json``."""

import json
from datetime import UTC, datetime

from pampa_common import stac

LICENSES = {"ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/"}


def make(licenses: dict[str, str] = LICENSES) -> dict[str, object]:
    return stac.collection(
        repo_id="owner/PAMPA-Corpus",
        title="PAMPA Corpus",
        description="Sentences.",
        bbox=[-180.0, -80.0, 179.5, 83.0],
        interval=[None, datetime(2026, 7, 25, 21, 38, 32, tzinfo=UTC)],
        keywords=["openstreetmap"],
        licenses=licenses,
    )


def test_collection_is_a_stac_1_1_collection_of_the_dataset():
    page = "https://huggingface.co/datasets/owner/PAMPA-Corpus"
    own = f"{page}/resolve/main/stac/collection.json"
    assert make() == {
        "type": "Collection",
        "id": "owner-PAMPA-Corpus",
        "stac_version": "1.1.0",
        "description": "Sentences.",
        "links": [
            {"rel": "root", "href": own, "type": "application/json", "title": "PAMPA Corpus"},
            {"rel": "self", "href": own, "type": "application/json"},
            {"rel": "describedby", "href": page, "type": "text/html", "title": "Dataset card"},
            {"rel": "license", "href": LICENSES["ODbL-1.0"], "type": "text/html", "title": "ODbL-1.0"},
        ],
        "title": "PAMPA Corpus",
        "extent": {
            "spatial": {"bbox": [[-180.0, -80.0, 179.5, 83.0]]},
            "temporal": {"interval": [[None, "2026-07-25T21:38:32Z"]]},
        },
        "license": "ODbL-1.0",
        "keywords": ["openstreetmap"],
    }


def test_one_licence_is_named_and_several_are_other():
    assert make()["license"] == "ODbL-1.0"
    several = LICENSES | {"CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/"}
    assert make(licenses=several)["license"] == "other"


def test_write_puts_it_at_stac_collection_json(tmp_path):
    path = stac.write(tmp_path, make())
    assert path == tmp_path / "stac" / "collection.json"
    assert json.loads(path.read_text(encoding="utf-8")) == make()


def test_write_makes_missing_folders_and_replaces_the_last_file(tmp_path):
    folder = tmp_path / "new" / "dataset"
    stac.write(folder, {"title": "old"})
    path = stac.write(folder, {"title": "new"})
    assert path.read_text(encoding="utf-8") == '{\n  "title": "new"\n}\n'
