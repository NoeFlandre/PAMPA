"""Each polygon has the facts of its Wikidata items, in words."""

import json
from collections.abc import Mapping

import polars as pl
import pytest

from pampa_corpus import extract, facts

PLACES = pl.DataFrame({"polygon_id": ["way/1", "way/2", "relation/3"], "wikidata": ["Q1", "Q1", "Q2"]})
KIND = {"property_id": "P31", "property_label_en": "instance of", "value_type": "wikibase-item"}


def _facts(*rows: Mapping[str, object]) -> pl.DataFrame:
    plain = {
        "wikidata": "Q1",
        "value_entity_id": "",
        "value_label_en": "",
        "value_text": "",
        "numeric_value": None,
        "unit_entity_id": "",
        "rank": "normal",
    }
    schema = dict.fromkeys(facts.READ, pl.String) | {"numeric_value": pl.Float64}
    return pl.DataFrame([{**KIND, **plain, **row} for row in rows], schema=schema)


def _extracted(*tags: str) -> pl.DataFrame:
    values = [json.dumps({"wikidata": tag, "name": "x"}) for tag in tags]
    return pl.DataFrame({"osm_type": "way", "osm_id": range(1, len(tags) + 1), "tags": values})


TAGS = ("Q1", "Q2; Q3", "Q4;x", "", "q5", "Q06")


def test_a_polygon_has_every_item_of_its_tag_once():
    found = facts.items([_extracted(*TAGS), _extracted("Q1")])
    assert found.rows() == [("way/1", "Q1"), ("way/2", "Q2"), ("way/2", "Q3")]


def test_the_items_are_those_of_the_published_rule():
    for tag in TAGS:
        found = facts.items([_extracted(tag)])["wikidata"].to_list()
        assert found == extract.wikidata_ids({"wikidata": tag}), tag


def test_a_polygon_without_the_tag_has_no_item():
    bare = pl.DataFrame({"osm_type": ["way"], "osm_id": [1], "tags": ['{"name":"x"}']})
    assert facts.items([bare]).is_empty()


def test_each_polygon_of_an_item_has_its_facts():
    farm = {"value_entity_id": "Q489357", "value_label_en": "farmhouse"}
    found = facts.table(PLACES, _facts(farm))
    assert found.columns == facts.PLAIN
    assert found.rows() == [
        ("way/1", "Q1", "P31", "instance of", "Q489357", "farmhouse"),
        ("way/2", "Q1", "P31", "instance of", "Q489357", "farmhouse"),
    ]


def test_a_code_gets_the_name_that_the_other_facts_give_it():
    farm = {"value_entity_id": "Q489357", "value_label_en": "farmhouse"}
    bare = {"wikidata": "Q2", "property_label_en": "P31"}
    found = facts.table(
        PLACES,
        _facts(
            farm,
            {"wikidata": "Q9"} | farm,
            {"wikidata": "Q9", "property_label_en": "an instance"},  # fewer facts say so
            bare | {"value_entity_id": "Q489357", "value_label_en": "Q489357"},
            bare | {"value_entity_id": "Q7", "value_label_en": "Q7"},
        ),
    ).filter(wikidata="Q2")
    assert found.select("property", "value_id", "value").rows() == [
        ("instance of", "Q489357", "farmhouse"),
        ("instance of", "Q7", None),
    ]


@pytest.mark.parametrize(
    ("text", "date"),
    [
        ("+1400-00-00T00:00:00Z", "1400"),
        ("+1972-07-00T00:00:00Z", "1972-07"),
        ("+1932-10-12T00:00:00Z", "1932-10-12"),
        ("-0500-00-00T00:00:00Z", "-0500"),
    ],
)
def test_a_date_says_what_is_known(text, date):
    found = facts.table(PLACES, _facts({"value_type": "time", "value_text": text}))
    assert found.select("value_id", "value").unique().rows() == [(None, date)]


@pytest.mark.parametrize(
    ("number", "unit", "metres"),
    [(951.8, "Q11573", "951.8"), (100.0, "Q3710", "30.48"), (5.0, "Q1", None)],
)
def test_a_height_is_in_metres(number, unit, metres):
    height = {"value_type": "quantity", "numeric_value": number, "unit_entity_id": unit}
    assert facts.table(PLACES, _facts(height))["value"].unique().to_list() == [metres]


def test_a_fact_that_wikidata_calls_wrong_is_left_out():
    farm = {"value_entity_id": "Q489357", "value_label_en": "farmhouse"}
    assert facts.table(PLACES, _facts(farm | {"rank": "deprecated"})).is_empty()


def test_the_most_frequent_name_wins_then_the_first_in_the_alphabet():
    names = ["b", "b", "c", "c", "a", "Q5", ""]
    rows = [{"value_entity_id": "Q5", "value_label_en": name} for name in names]
    many = [{"value_entity_id": f"Q{100 + i}", "value_label_en": f"n{i}"} for i in range(200)]
    found = facts._names(_facts(*rows, *many), "value_entity_id", "value_label_en")
    assert found.filter(value_entity_id="Q5").row(0)[1] == "b"


def test_a_height_is_rounded_to_the_centimetre_and_one_without_a_unit_is_left_out():
    height = {"value_type": "quantity", "numeric_value": 1.0, "unit_entity_id": "Q3710"}
    assert facts.table(PLACES, _facts(height))["value"].unique().to_list() == ["0.3"]
    height["numeric_value"] = 7.0  # 2.1336 m
    assert facts.table(PLACES, _facts(height))["value"].unique().to_list() == ["2.13"]


def test_the_items_come_in_the_order_of_the_places():
    found = facts.items([_extracted("Q9", "Q8", "Q7", "Q6")])
    assert found["polygon_id"].to_list() == ["way/1", "way/2", "way/3", "way/4"]
