"""``pampa_common.cli``: what the packages' command lines share."""

import pytest

from pampa_common import cli


def test_one_of_passes_a_listed_value_through() -> None:
    assert cli.one_of(("eunis", "worldcover"))("worldcover") == "worldcover"


def test_one_of_names_the_choices_when_the_value_is_not_one() -> None:
    with pytest.raises(ValueError, match=r"^'maybe' is not one of yes, no$"):
        cli.one_of(("yes", "no"))("maybe")


@pytest.mark.parametrize("text", ["31", "refs/pr/31"])
def test_a_pull_request_is_given_by_its_number_or_its_name(text: str) -> None:
    assert cli.pull_request(text) == "refs/pr/31"
    assert cli.pull_request_number(text) == 31


@pytest.mark.parametrize("text", ["", "0", "main", "refs/pr/", "pr/31", "31 "])
def test_another_name_is_not_a_pull_request(text: str) -> None:
    with pytest.raises(ValueError, match=r"^expected a number or refs/pr/N, got "):
        cli.pull_request(text)


def test_a_part_is_a_number_out_of_a_count() -> None:
    part = cli.parse_part("0/3")
    assert (part.index, part.count) == (0, 3)
    assert cli.parse_part(part) is part  # an option's default


@pytest.mark.parametrize("text", ["", "1", "3/3", "0/0", "-1/3", "1/x", "x/3"])
def test_a_part_past_the_count_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match=r"^expected K/N with 0 <= K < N, got "):
        cli.parse_part(text)
