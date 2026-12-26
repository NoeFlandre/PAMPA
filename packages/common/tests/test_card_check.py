from pampa_common import card_check as module
from pampa_common.card_check import named_columns, patterns, problems, snippets, table_files, unmatched
from pampa_common.skeleton import skeleton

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
    "data/a/train-00000-of-00002.parquet": ["id", "lat", "lon"],
    "labels/d.parquet": ["id", "decision"],
}


def test_patterns_read_every_form_of_data_files() -> None:
    assert patterns({"data_files": "a/*.parquet"}) == ["a/*.parquet"]
    assert patterns({"data_files": ["a/*", "b/*"]}) == ["a/*", "b/*"]
    assert patterns(
        {"data_files": [{"split": "train", "path": "a/*"}, {"split": "test", "path": ["b/*", "c/*"]}]}
    ) == [
        "a/*",
        "b/*",
        "c/*",
    ]
    assert patterns({"data_files": {"train": "a/*", "test": ["b/*"]}}) == ["a/*", "b/*"]


def test_a_star_stays_within_one_folder() -> None:
    configs = [
        {"config_name": "one", "data_files": "data/*.parquet"},
        {"config_name": "deep", "data_files": "data/**/*.parquet"},
        {"config_name": "two", "data_files": "data/*/*.parquet"},
    ]

    assert unmatched(configs, FILES) == ["config one: no file matches data/*.parquet"]


def test_a_double_star_matches_any_depth_and_question_marks_one_character() -> None:
    files = ["top.csv", "x/y/z.parquet", "v1/a.json"]
    configs = [
        {"config_name": "deep", "data_files": "**/*.parquet"},
        {"config_name": "root", "data_files": "**/top.csv"},
        {"config_name": "anything", "data_files": "x/**"},
        {"config_name": "version", "data_files": "v?/a.json"},
        {"config_name": "dot", "data_files": "v1.a.json"},
    ]

    assert unmatched(configs, files) == ["config dot: no file matches v1.a.json"]


def test_named_columns_come_from_field_and_column_tables_only() -> None:
    assert named_columns(CARD) == ["id", "lat", "lon", "decision"]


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
    assert problems(CARD, FILES, COLUMNS.__getitem__, repo=REPO) == []


def test_a_documented_column_no_file_holds_is_a_problem() -> None:
    card = CARD.replace("| `decision` |", "| `landuse` |")

    assert problems(card, FILES, COLUMNS.__getitem__, repo=REPO) == [
        "the card documents `landuse`, which no Parquet file holds"
    ]


def test_footers_stop_once_every_documented_column_is_found() -> None:
    # A repository can hold thousands of tables: footers are read only until every documented column is seen.
    card = CARD.replace("| `decision` |", "| `lat` |")
    read: list[str] = []

    def columns_of(file: str) -> list[str]:
        read.append(file)
        return COLUMNS[file]

    assert problems(card, FILES, columns_of, repo=REPO) == []
    assert read == ["data/a/train-00000-of-00002.parquet"]


def test_a_config_without_files_is_a_problem() -> None:
    card = CARD.replace("path: data/*/*.parquet", "path: gone/*.parquet")

    assert problems(card, FILES, COLUMNS.__getitem__, repo=REPO) == [
        "config all: no file matches gone/*.parquet"
    ]


def test_main_reports_each_problem_and_fails(monkeypatch, capsys) -> None:
    card = CARD.replace("| `decision` |", "| `landuse` |")
    monkeypatch.setattr(module, "read_card", lambda repo: card)
    monkeypatch.setattr(module, "list_files", lambda repo: FILES)
    monkeypatch.setattr(module, "parquet_columns", lambda repo: COLUMNS.__getitem__)

    assert module.main([REPO]) == 1
    assert capsys.readouterr().out == "me/data: the card documents `landuse`, which no Parquet file holds\n"


def test_main_passes_a_matching_card(monkeypatch, capsys) -> None:
    monkeypatch.setattr(module, "read_card", lambda repo: CARD)
    monkeypatch.setattr(module, "list_files", lambda repo: FILES)
    monkeypatch.setattr(module, "parquet_columns", lambda repo: COLUMNS.__getitem__)

    assert module.main([REPO]) == 0
    assert capsys.readouterr().out == "me/data: the card matches its files\n"


def test_main_compares_the_card_with_its_skeleton_snapshot(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.setattr(module, "read_card", lambda repo: CARD.replace("### Fields", "### Columns"))
    monkeypatch.setattr(module, "list_files", lambda repo: FILES)
    monkeypatch.setattr(module, "parquet_columns", lambda repo: COLUMNS.__getitem__)
    snapshot = tmp_path / "card.skeleton"
    snapshot.write_text(skeleton(CARD), encoding="utf-8")

    assert module.main([REPO, "--skeleton", str(snapshot)]) == 1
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

    assert problems(card, FILES, COLUMNS.__getitem__, repo=REPO) == [
        "a snippet loads config fra_Latn, which the card does not declare"
    ]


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
    assert problems("# A dataset\n", FILES, COLUMNS.__getitem__, repo=REPO) == []


def test_main_reads_the_repository_it_is_given(monkeypatch) -> None:
    asked: list[tuple[str, str]] = []

    def answer(name: str, value: object):
        return lambda repo: asked.append((name, repo)) or value

    monkeypatch.setattr(module, "read_card", answer("card", CARD))
    monkeypatch.setattr(module, "list_files", answer("files", FILES))
    monkeypatch.setattr(module, "parquet_columns", answer("columns", COLUMNS.__getitem__))

    assert module.main([REPO]) == 0
    assert asked == [("card", REPO), ("files", REPO), ("columns", REPO)]


def test_main_reports_file_and_structure_problems_together(monkeypatch, capsys, tmp_path) -> None:
    card = CARD.replace("| `decision` |", "| `landuse` |")
    monkeypatch.setattr(module, "read_card", lambda repo: card.replace("# A dataset", "# A corpus"))
    monkeypatch.setattr(module, "list_files", lambda repo: FILES)
    monkeypatch.setattr(module, "parquet_columns", lambda repo: COLUMNS.__getitem__)
    snapshot = tmp_path / "card.skeleton"
    snapshot.write_text(skeleton(CARD), encoding="utf-8")

    assert module.main([REPO, "--skeleton", str(snapshot)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "me/data: the card documents `landuse`, which no Parquet file holds",
        "me/data: the card's structure changed: -# A dataset",
        "me/data: the card's structure changed: +# A corpus",
    ]
