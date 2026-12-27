import io
import sys
from types import ModuleType

import polars as pl
import pytest
from fake_hub import CUT, serve

from pampa_common import card_check as module
from pampa_common.card_check import Config, column_tables, patterns, snippets, table_files, types, unmatched
from pampa_common.skeleton import skeleton
from pampa_common.tables import Column, Dataset, Field, Table

CARD = """---
configs:
- config_name: all
  data_files:
  - split: train
    path: data/*/*.parquet
---

# A dataset

### Fields

| Field | Type | Description |
|---|---|---|
| `id` | string | the row |
| `lat`, `lon` | float | where (`way/1`) |

| Source | Rows |
|---|---:|
| `wikipedia` | 3 |

| column | meaning |
|---|---|
| `decision` | `yes` or `no` |

```python
from datasets import load_dataset

rows = load_dataset("me/data", "all", split="train")
rows = load_dataset("me/data", split="train")
labels = load_dataset("me/data", data_files="labels/*.parquet", split="train")
```

```sql
SELECT * FROM 'hf://datasets/me/data/data/*/*.parquet'
JOIN 'hf://datasets/other/repo/gone.parquet' USING (id);
```
"""

REPO = "me/data"
FILES = [
    "README.md",
    "data/a/train-00000-of-00002.parquet",
    "data/a/train-00001-of-00002.parquet",
    "labels/d.parquet",
]
COLUMNS = {
    "data/a/train-00000-of-00002.parquet": {"id": "string", "lat": "float64", "lon": "float64"},
    "labels/d.parquet": {"id": "string", "decision": "string"},
}
ROW = Field("the row", Column("id", "string"))
PLACE = Field("where (`way/1`)", Column("lat", "float64"), Column("lon", "float64"))
DECISION = Field("`yes` or `no`", Column("decision", "string", values=("yes", "no")))
DATASET = Dataset(
    REPO,
    (
        Table("all", ("data/*/*.parquet",), "One row per sentence", (ROW, PLACE)),
        Table("labels", ("labels/*.parquet",), "One row per label", (ROW, DECISION)),
    ),
    (
        (
            "| Field | Type | Description |\n|---|---|---|\n"
            "| `id` | string | the row |\n| `lat`, `lon` | float | where (`way/1`) |"
        ),
        "| column | meaning |\n|---|---|\n| `decision` | `yes` or `no` |",
    ),
)


def problems(card: str, files=FILES, columns=COLUMNS) -> list[str]:
    return module.problems(card, files, columns.__getitem__, DATASET)


@pytest.fixture
def hub(monkeypatch):
    """Publish a card on a fake Hub, beside the files and the module that describes them."""
    described = ModuleType("described")
    vars(described)["DATASET"] = DATASET
    monkeypatch.setitem(sys.modules, "described", described)
    kinds = {"string": pl.String(), "float64": pl.Float64()}

    def file(name: str) -> bytes:
        rows = io.BytesIO()
        schema = {column: kinds[kind] for column, kind in COLUMNS.get(name, {}).items()}
        pl.DataFrame(schema=schema).write_parquet(rows)
        return rows.getvalue()

    with serve(monkeypatch) as fake:
        fake.fail("file", 503, CUT)
        yield lambda card: fake.publish(
            REPO, {name: file(name) for name in FILES} | {"README.md": card.encode()}
        )


def test_patterns_read_every_form_of_data_files() -> None:
    assert patterns("a/*.parquet") == ["a/*.parquet"]
    assert patterns(["a/*", "b/*"]) == ["a/*", "b/*"]
    assert patterns([{"split": "train", "path": "a/*"}, {"split": "test", "path": ["b/*", "c/*"]}]) == [
        "a/*",
        "b/*",
        "c/*",
    ]
    assert patterns({"train": "a/*", "test": ["b/*"]}) == ["a/*", "b/*"]


def test_a_star_stays_within_one_folder() -> None:
    configs: list[Config] = [
        {"config_name": "one", "data_files": "data/*.parquet"},
        {"config_name": "deep", "data_files": "data/**/*.parquet"},
        {"config_name": "two", "data_files": "data/*/*.parquet"},
    ]

    assert unmatched(configs, FILES) == ["config one: no file matches data/*.parquet"]


def test_a_double_star_matches_any_depth_and_question_marks_one_character() -> None:
    files = ["top.csv", "x/y/z.parquet", "v1/a.json"]
    configs: list[Config] = [
        {"config_name": "deep", "data_files": "**/*.parquet"},
        {"config_name": "root", "data_files": "**/top.csv"},
        {"config_name": "anything", "data_files": "x/**"},
        {"config_name": "version", "data_files": "v?/a.json"},
        {"config_name": "dot", "data_files": "v1.a.json"},
    ]

    assert unmatched(configs, files) == ["config dot: no file matches v1.a.json"]


def test_column_tables_are_those_whose_first_header_is_field_or_column() -> None:
    assert column_tables(CARD) == list(DATASET.card_tables)


def test_table_files_reads_one_file_per_table() -> None:
    """Numbered shards of one name are one table; other files of a folder are tables of their own."""
    files = [
        *FILES,
        "eval/a/predictions.parquet",
        "eval/a/metrics.parquet",
        "p/shard-00001.parquet",
        "p/shard-00002.parquet",
    ]

    assert table_files(files) == [
        "data/a/train-00000-of-00002.parquet",
        "eval/a/metrics.parquet",
        "eval/a/predictions.parquet",
        "labels/d.parquet",
        "p/shard-00001.parquet",
    ]


def test_a_card_that_matches_its_files_has_no_problem() -> None:
    assert problems(CARD) == []


def test_a_line_of_the_card_that_the_description_does_not_make_is_a_problem() -> None:
    assert problems(CARD.replace("| `decision` |", "| `landuse` |")) == [
        "the card's column tables differ from tables.py: -| `decision` | `yes` or `no` |",
        "the card's column tables differ from tables.py: +| `landuse` | `yes` or `no` |",
    ]


def test_a_column_that_the_card_leaves_out_is_a_problem() -> None:
    assert problems(CARD.replace("| `id` | string | the row |\n", "")) == [
        "the card's column tables differ from tables.py: -| `id` | string | the row |"
    ]


def test_a_file_that_differs_from_its_description_is_a_problem() -> None:
    labels = {"id": "int64", "new": "bool"}

    assert problems(CARD, columns=COLUMNS | {"labels/d.parquet": labels}) == [
        "table labels: `id` is int64, described as string (in labels/d.parquet)",
        "table labels: `decision` (string) is missing (in labels/d.parquet)",
        "table labels: `new` (bool) is not described (in labels/d.parquet)",
    ]


def test_a_difference_that_many_folders_share_is_reported_once() -> None:
    first, second = "data/a/train-00000-of-00002.parquet", "data/b/train-00000-of-00001.parquet"
    columns = COLUMNS | {file: {"id": "string", "lat": "float64"} for file in (first, second)}

    assert problems(CARD, [*FILES, second], columns) == [
        f"table all: `lon` (float64) is missing (in {first})"
    ]


def test_a_config_whose_files_no_table_describes_is_a_problem() -> None:
    card = CARD.replace("path: data/*/*.parquet", "path: '**/*.parquet'")

    assert problems(card) == ["config all: tables.py describes no table with its files"]


def test_a_config_may_load_a_part_of_a_table() -> None:
    assert problems(CARD.replace("path: data/*/*.parquet", "path: data/a/*.parquet")) == []


def test_a_described_table_without_files_is_a_problem() -> None:
    card = CARD.replace('data_files="labels/*.parquet"', "data_files=FILES")

    assert problems(card, [file for file in FILES if not file.startswith("labels/")]) == [
        "table labels: no file matches the files tables.py gives"
    ]


def test_types_are_written_as_a_description_writes_them() -> None:
    schema = {
        "a": pl.String(),
        "b": pl.Boolean(),
        "c": pl.List(pl.UInt16()),
        "d": pl.Array(pl.Float32(), 4),
        "e": pl.Struct({"bytes": pl.Binary(), "path": pl.String()}),
    }

    assert types(schema.items()) == {
        "a": "string",
        "b": "bool",
        "c": "list[uint16]",
        "d": "list[float32, 4]",
        "e": "struct[bytes: binary, path: string]",
    }


def test_a_config_without_files_is_a_problem() -> None:
    card = CARD.replace("path: data/*/*.parquet", "path: gone/*.parquet")

    assert problems(card) == ["config all: no file matches gone/*.parquet"]


def test_main_reports_each_problem_and_fails(hub, capsys) -> None:
    hub(CARD + "\n| Column |\n|---|\n")

    assert module.main(["described"]) == 1
    assert capsys.readouterr().out == (
        "me/data: the card's column tables differ from tables.py: +| Column |\n"
        "me/data: the card's column tables differ from tables.py: +|---|\n"
    )


def test_main_passes_a_matching_card(hub, capsys) -> None:
    hub(CARD)

    assert module.main(["described"]) == 0
    assert capsys.readouterr().out == "me/data: the card matches its files\n"


def test_main_compares_the_card_with_its_skeleton_snapshot(hub, capsys, tmp_path) -> None:
    hub(CARD.replace("### Fields", "### Columns"))
    snapshot = tmp_path / "card.skeleton"
    snapshot.write_text(skeleton(CARD), encoding="utf-8")

    assert module.main(["described", "--skeleton", str(snapshot)]) == 1
    out = capsys.readouterr().out
    assert "me/data: the card's structure changed: -### Fields" in out
    assert "me/data: the card's structure changed: +### Columns" in out


def test_the_card_snippets_name_its_configs_and_files() -> None:
    assert snippets(CARD, REPO, FILES) == []


def test_a_snippet_that_loads_an_undeclared_config_is_a_problem() -> None:
    card = CARD.replace('"me/data", "all"', '"me/data", "fra_Latn"').replace(
        'load_dataset("me/data", split', 'load_dataset("me/data", name="eng_Latn", split'
    )

    assert snippets(card, REPO, FILES) == [
        "a snippet loads config fra_Latn, which the card does not declare",
        "a snippet loads config eng_Latn, which the card does not declare",
    ]


def test_a_snippet_that_loads_the_default_config_needs_one() -> None:
    """A lone config is the default; of several, the one marked ``default: true`` is."""
    two = CARD.replace(
        "- config_name: all\n", "- config_name: one\n  data_files: labels/*.parquet\n- config_name: all\n"
    )
    marked = two.replace("- config_name: all\n", "- config_name: all\n  default: true\n")

    assert snippets(two, REPO, FILES) == [
        "a snippet loads the default config, which the card does not declare"
    ]
    assert snippets(marked, REPO, FILES) == []


def test_a_snippet_that_reads_missing_files_is_a_problem() -> None:
    card = CARD.replace('data_files="labels/*.parquet"', 'data_files=["labels/*.parquet", "gone/*.parquet"]')
    card = card.replace("hf://datasets/me/data/data/*/*.parquet", "hf://datasets/me/data/data/*.parquet")

    assert snippets(card, REPO, FILES) == [
        "a snippet reads gone/*.parquet, which no file matches",
        "a snippet reads data/*.parquet, which no file matches",
    ]


def test_a_python_snippet_that_does_not_parse_is_a_problem() -> None:
    card = CARD.replace('split="train")\nlabels', 'split="train"\nlabels')

    assert snippets(card, REPO, FILES) == ["a Python snippet does not parse: '(' was never closed (line 4)"]


def test_snippet_problems_are_card_problems() -> None:
    card = CARD.replace('"me/data", "all"', '"me/data", "fra_Latn"')

    assert problems(card) == ["a snippet loads config fra_Latn, which the card does not declare"]


def test_an_argument_the_snippet_computes_is_not_checked() -> None:
    card = CARD.replace('"me/data", "all"', '"me/data", CONFIG').replace(
        'data_files="labels/*.parquet"', "data_files=FILES"
    )

    assert snippets(card, REPO, FILES) == []


def test_only_calls_that_load_the_repository_are_checked() -> None:
    snippet = """
```python
import datasets

datasets.load_dataset("me/data", "gone")
load_dataset("other/repo", "gone")
print("me/data", "gone")
load_dataset(**options)
```
"""

    assert snippets(CARD + snippet, REPO, FILES) == [
        "a snippet loads config gone, which the card does not declare"
    ]


def test_the_problems_of_every_snippet_are_kept() -> None:
    snippet = """
```python
load_dataset("me/data", "gone")
```
"""

    assert snippets(snippet + snippet, REPO, FILES) == [
        "a snippet loads config gone, which the card does not declare",
        "a snippet loads config gone, which the card does not declare",
    ]


def test_a_card_without_configs_or_snippets_has_no_problem() -> None:
    dataset = Dataset(REPO, DATASET.tables)

    assert module.problems("# A dataset\n", FILES, COLUMNS.__getitem__, dataset) == []


def test_the_help_says_which_module_to_name(capsys) -> None:
    with pytest.raises(SystemExit):
        module.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert text.startswith("usage: card_check ")
    assert " the module that describes the dataset, e.g. pampa_corpus.tables " in text


def test_main_reports_file_and_structure_problems_together(hub, capsys, tmp_path) -> None:
    hub(CARD.replace("path: data/*/*.parquet", "path: gone/*.parquet").replace("# A dataset", "# A corpus"))
    snapshot = tmp_path / "card.skeleton"
    snapshot.write_text(skeleton(CARD), encoding="utf-8")

    assert module.main(["described", "--skeleton", str(snapshot)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "me/data: config all: no file matches gone/*.parquet",
        "me/data: the card's structure changed: -# A dataset",
        "me/data: the card's structure changed: +# A corpus",
    ]


def test_the_first_line_of_a_difference_is_kept_and_only_changed_lines_are_shown() -> None:
    first, *rest = "\n".join(DATASET.card_tables).splitlines()
    card = CARD.replace(first, f"{first} X |", 1)
    lines = [line.partition("tables.py: ")[2] for line in module.redescribed(card, DATASET)]
    assert lines[:2] == [f"-{first}", f"+{first} X |"]
    assert len(rest) > 1
    changed = module.restructured("# New\n## Same\n", "# Old\n## Same\n")
    assert [line.partition("changed: ")[2] for line in changed] == ["-# Old", "+# New"]


def test_a_letter_n_and_a_number_do_not_make_one_table() -> None:
    files = ["a/shard-1.parquet", "a/shard-n.parquet", "a/shard-XNX.parquet"]
    assert table_files(files) == sorted(files)
