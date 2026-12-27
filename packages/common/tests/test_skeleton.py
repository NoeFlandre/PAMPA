from pathlib import Path

import pytest

from pampa_common import skeleton as module
from pampa_common.skeleton import CardStructureError, changes, missing_legends, require, skeleton

CARD = """---
license: cc-by-4.0
configs:
- config_name: all
---

# A dataset of 1,234 rows

Some prose that may change with the data: 1,234 rows from 12 sources.

## Fields

| Field | Type | Description |
|---|---|---|
| `id` | string | the row |

```python
# a comment, not a heading
| not | a table |
```

### Rows per source

| Source | Rows (2026) |
|--:|--:|
| wikipedia | 3 |

<details><summary>More</summary>

## Changelog

</details>
"""


def test_the_skeleton_is_the_headings_and_table_columns_in_order():
    assert skeleton(CARD) == (
        "# A dataset of N rows\n"
        "## Fields\n"
        "| Field | Type | Description |\n"
        "### Rows per source\n"
        "| Source | Rows (N) |\n"
        "## Changelog\n"
    )


def test_numbers_prose_and_table_rows_leave_the_skeleton_unchanged():
    changed = CARD.replace("1,234", "98,765").replace("12 sources", "3 sources").replace("| 3 |", "| 40 |")
    assert skeleton(changed) == skeleton(CARD)


@pytest.mark.parametrize(
    "edit",
    [
        ("## Fields", "## Columns"),  # a renamed heading
        ("### Rows per source", "## Rows per source"),  # a heading moved up a level
        ("| Field | Type | Description |", "| Field | Description |"),  # a column dropped
    ],
)
def test_a_structural_edit_changes_the_skeleton(edit):
    assert skeleton(CARD.replace(*edit)) != skeleton(CARD)


def test_a_card_matching_its_snapshot_has_no_changes():
    assert changes(CARD, skeleton(CARD)) == []


def test_changes_are_a_diff_from_the_snapshot_to_the_card():
    found = changes(CARD.replace("## Fields", "## Columns"), skeleton(CARD))
    assert "-## Fields" in found
    assert "+## Columns" in found


def test_write_then_check_a_snapshot(tmp_path: Path, capsys):
    card, snapshot = tmp_path / "README.md", tmp_path / "card.skeleton"
    card.write_text(CARD, encoding="utf-8")

    assert module.main(["write", str(card), str(snapshot)]) == 0
    assert snapshot.read_text(encoding="utf-8") == skeleton(CARD)
    assert module.main(["check", str(card), str(snapshot)]) == 0

    card.write_text(CARD.replace("## Fields", "## Columns"), encoding="utf-8")
    assert module.main(["check", str(card), str(snapshot)]) == 1
    assert "+## Columns" in capsys.readouterr().out


LEGENDS = """---
front: matter
---

## Section

![No intro](a.png)

*Figure: a caption.*

An intro sentence:

| a |
|---|
| 1 |

*Table: a caption, in rows.*

No caption after this table:

| b |
|---|
| 2 |

Fine:

![Fine](b.png)
![Fine too](c.png)

   *Figure: one caption for both.*

```text
| not | a table |
```
"""


def test_missing_legends_names_each_table_and_figure_without_an_intro_and_a_caption():
    assert missing_legends(LEGENDS) == ["![No intro](a.png)", "| b |"]


def test_a_figure_right_under_the_title_needs_only_its_caption():
    card = (
        "# Title\n\n![Hero](h.png)\n\n*Figure: the pipeline.*\n\n## Part\n\n![Bare](b.png)\n\n*Figure: b.*\n"
    )
    assert missing_legends(card) == ["![Bare](b.png)"]
    assert missing_legends("# Title\n\n![Hero](h.png)\n") == ["![Hero](h.png)"]
    assert missing_legends("# Title\n\n| a |\n|---|\n\n*Table: a.*\n") == ["| a |"]


def test_a_table_first_in_the_card_has_no_intro():
    assert missing_legends("| a |\n|---|\n\n*Table: a caption.*\n") == ["| a |"]


def test_legends_lists_what_lacks_one(tmp_path: Path, capsys):
    card = tmp_path / "README.md"
    card.write_text(LEGENDS, encoding="utf-8")
    assert module.main(["legends", str(card)]) == 1
    assert "| b |" in capsys.readouterr().out

    card.write_text(
        CARD.replace("| Field", "The fields:\n\n| Field")
        .replace("| the row |\n", "| the row |\n\n*Table: the fields.*\n")
        .replace("| Source", "Rows per source:\n\n| Source")
        .replace("| 3 |\n", "| 3 |\n\n*Table: rows.*\n"),
        encoding="utf-8",
    )
    assert module.main(["legends", str(card)]) == 0
    assert "every table and figure" in capsys.readouterr().out


@pytest.mark.parametrize("card", ["", "---\nlicense: mit\n---\n", "Prose only, no heading."])
def test_a_card_without_headings_or_tables_has_an_empty_skeleton_and_needs_no_legend(card):
    assert skeleton(card) == ""
    assert missing_legends(card) == []


def test_changes_name_the_snapshot_and_the_card():
    assert changes("# New\n", "# Old\n") == ["--- snapshot", "+++ card", "@@ -1 +1 @@", "-# Old", "+# New"]


def test_a_table_header_is_trimmed_to_one_form():
    assert skeleton("|a|  b |\n|---|---|\n") == "| a | b |\n"


def test_the_edges_of_a_table_header_are_pipes_only():
    """A cell that starts or ends with an X keeps it."""
    assert skeleton("| X | EPSG X |\n|---|---|\n") == "| X | EPSG X |\n"


def test_check_says_that_a_card_keeps_its_structure(tmp_path: Path, capsys):
    card, snapshot = tmp_path / "README.md", tmp_path / "card.skeleton"
    card.write_text(CARD, encoding="utf-8")
    snapshot.write_text(skeleton(CARD), encoding="utf-8")

    assert module.main(["check", str(card), str(snapshot)]) == 0
    assert capsys.readouterr().out == f"{card} keeps the structure of {snapshot}\n"


LEGENDED = "## Rows\n\nPer source:\n\n| Source |\n|---|\n\n*Table: rows.*\n"


def test_a_card_that_keeps_its_structure_and_legends_is_accepted():
    require(LEGENDED, skeleton(LEGENDED))


def test_a_card_is_refused_with_every_change_and_missing_legend():
    card = LEGENDED.replace("## Rows", "## Lines").replace("*Table: rows.*", "")
    with pytest.raises(CardStructureError) as refused:
        require(card, skeleton(LEGENDED))
    assert str(refused.value).endswith("-## Rows\n+## Lines\n | Source |\nno legend: | Source |")


def test_the_edges_of_a_table_header_without_a_space_are_pipes_only():
    assert skeleton("|X|b X|\n|---|---|\n") == "| X | b X |\n"
