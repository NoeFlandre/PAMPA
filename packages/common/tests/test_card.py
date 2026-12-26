"""``pampa_common.card``: what the three dataset cards share."""

import pytest

from pampa_common import card

LINK = "[`packages/photos`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos)"


def test_the_code_reference_is_the_link_alone_outside_a_container(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(card.IMAGE_ENV, raising=False)
    assert card.code_reference(LINK) == LINK


def test_the_code_reference_names_the_container_image_the_job_ran_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(card.IMAGE_ENV, "cr.hf.co/noeflandre/pampa-photos:abc")
    assert (
        card.code_reference(LINK)
        == f"{LINK}, run from the container image `cr.hf.co/noeflandre/pampa-photos:abc`"
    )


def test_the_image_comes_from_pampa_image() -> None:
    assert card.IMAGE_ENV == "PAMPA_IMAGE"


def test_a_table_aligns_its_first_column_left_and_the_numbers_right() -> None:
    rows = [["wikipedia", "1,234", "5.0%"], ["website", "56", "0.1%"]]
    assert card.table(["Source", "Sentences", "Share"], rows) == (
        "| Source | Sentences | Share |\n"
        "|---|---:|---:|\n"
        "| wikipedia | 1,234 | 5.0% |\n"
        "| website | 56 | 0.1% |"
    )


@pytest.mark.parametrize(("left", "rule"), [(0, "|---:|---:|"), (1, "|---|---:|"), (2, "|---|---|")])
def test_left_says_how_many_columns_hold_text(left: int, rule: str) -> None:
    assert card.table(["a", "b"], [], left=left) == f"| a | b |\n{rule}"


def test_the_newest_version_is_the_changelogs_first_row() -> None:
    changelog = (
        "| v9 |\n\n| Hub tag | Date |\n|---|---|\n| v4.0.2 | 2026-12-20 | b |\n| v4 | 2026-12-01 | a |\n"
    )
    assert card.newest_version(changelog) == "v4.0.2"
