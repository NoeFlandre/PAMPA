"""The polygon ids of the published answers, taken back to OpenStreetMap's."""

import polars as pl
import pytest

from pampa_assessment.publish.polygon_ids import current_ids, name_places

CORPUS = pl.DataFrame(
    {
        "id": ["wiki", "relation", "website"],
        "polygon_ids": [["way/5"], ["relation/5"], ["way/10"]],
    }
)


def _current(rows: dict[str, str], shapes: tuple[str, ...] = ()) -> dict[str, str]:
    """The id found for the polygon of each sentence of `rows`."""
    answers = pl.DataFrame({"id": list(rows), "polygon_id": list(rows.values())})
    return dict(
        current_ids(answers, CORPUS, pl.Series(shapes, dtype=pl.String)).select("id", "current").rows()
    )


def test_an_area_id_becomes_the_way_or_relation_it_was_made_from() -> None:
    assert _current({"wiki": "way/10", "relation": "relation/11"}) == {
        "wiki": "way/5",
        "relation": "relation/5",
    }


def test_the_same_number_stays_when_the_corpus_gives_it_to_the_sentence() -> None:
    assert _current({"wiki": "way/10", "website": "way/10"}) == {"wiki": "way/5", "website": "way/10"}


def test_a_relation_that_was_a_way_takes_the_kind_that_its_number_says() -> None:
    assert _current({"wiki": "relation/10"}) == {"wiki": "way/5"}


def test_a_sentence_that_left_the_corpus_takes_the_only_id_with_a_shape() -> None:
    assert _current({"gone": "way/14"}, ("way/7",)) == {"gone": "way/7"}
    assert _current({"gone": "way/14"}, ("way/14",)) == {"gone": "way/14"}


@pytest.mark.parametrize("shapes", [(), ("way/7", "way/14")])
def test_a_polygon_that_nothing_settles_is_refused(shapes: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="1 sentences have a polygon that the Corpus does not settle"):
        _current({"wiki": "way/10", "gone": "way/14"}, shapes)


def test_a_sentence_that_moved_to_another_polygon_is_refused() -> None:
    with pytest.raises(ValueError, match="1 sentences have a polygon"):
        _current({"website": "way/12"}, ("way/6",))


def test_each_place_names_its_polygon_and_keeps_its_id_and_its_order() -> None:
    found = pl.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "polygon_id": ["way/10", "way/10", "way/5", "way/8"],
            "current": ["way/5", "way/5", "way/5", "way/8"],
        }
    )
    places = pl.DataFrame({"id": ["way/8", "way/10", "way/5"], "k": [1, 1, 1]})
    assert name_places(places, found).to_dict(as_series=False) == {
        "id": ["way/8", "way/10", "way/5"],
        "k": [1, 1, 1],
        "polygon_id": ["way/8", "way/5", "way/5"],
    }


def test_naming_the_places_again_changes_nothing() -> None:
    places = pl.DataFrame({"id": ["way/10", "way/12"], "polygon_id": ["way/5", None]})
    found = pl.DataFrame({"id": ["a"], "polygon_id": ["way/5"], "current": ["way/5"]})
    assert name_places(places, found).equals(places)


def test_a_place_made_of_two_polygons_names_none() -> None:
    found = pl.DataFrame({"id": ["a", "b"], "polygon_id": ["way/10"] * 2, "current": ["way/5", "way/10"]})
    assert name_places(pl.DataFrame({"id": ["way/10"]}), found)["polygon_id"].to_list() == [None]
