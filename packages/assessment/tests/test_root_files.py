"""``root_files``: the CITATION.cff and STAC Collection at the dataset's root."""

import json

import polars as pl

from pampa_assessment import settings
from pampa_assessment.publish import root_files


def test_citation_cites_the_dataset_at_its_tag():
    text = root_files.citation_text("v2.0")
    assert "\ntype: dataset\n" in text
    assert '\nversion: "v2.0"\n' in text
    assert f'\nurl: "https://huggingface.co/datasets/{settings.RESULTS_DATASET}"\n' in text
    assert '  - "ODbL-1.0"\n' in text


def test_collection_covers_the_evaluated_places():
    points = pl.LazyFrame({"lat": [-10.0, 40.0], "lon": [120.0, -3.5]})
    document = root_files.collection(points)
    assert document["extent"] == {
        "spatial": {"bbox": [[-3.5, -10.0, 120.0, 40.0]]},
        "temporal": {"interval": [[None, None]]},
    }
    assert document["license"] == "other"


def test_write_puts_both_at_the_root(tmp_path):
    points = pl.LazyFrame({"lat": [0.0], "lon": [0.0]})
    paths = root_files.write(tmp_path, points, "v2.0")
    assert [path.relative_to(tmp_path).as_posix() for path in paths] == [
        "CITATION.cff",
        "stac/collection.json",
    ]
    assert (
        json.loads((tmp_path / "stac" / "collection.json").read_text(encoding="utf-8"))["type"]
        == "Collection"
    )


def test_both_files_carry_the_title_and_the_abstract(tmp_path):
    points = pl.LazyFrame({"lat": [0.0], "lon": [0.0]})
    cff, stac = (path.read_text(encoding="utf-8") for path in root_files.write(tmp_path, points, "v2.0"))

    assert f'\ntitle: "{root_files.TITLE}"\n' in cff
    assert root_files.ABSTRACT in cff
    assert '\nversion: "v2.0"\n' in cff
    document = json.loads(stac)
    assert (document["title"], document["description"]) == (root_files.TITLE, root_files.ABSTRACT)
