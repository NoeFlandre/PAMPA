import sys

import pytest

from pampa_common.columns import check, main

TABLES = """from pampa_common.tables import Column, Dataset, Field, Table

FIELDS = (Field("The id", Column("id", "string")),)
DATASET = Dataset("me/{name}", (Table("data", ("*.parquet",), "One", FIELDS),))
"""


def wrong(*files: str, others: tuple[str, ...] = ()) -> list[str]:
    """The names that do not exist in ``files``, whose dataset has the columns ``id`` and ``text``."""
    problems = check({f"{number}.py": code for number, code in enumerate(files)}, ["id", "text"], others)
    return [problem.split("`")[1] for problem in problems]


def test_a_described_column_exists():
    assert wrong('pl.col("id")') == []


def test_a_wrong_name_is_shown_once_with_its_file_and_line():
    assert check({"src/a.py": '\npl.col("ids", "ids")\npl.col("ids")\n'}, ["id"], []) == [
        "src/a.py:2: `ids` does not exist",
        "src/a.py:3: `ids` does not exist",
    ]


@pytest.mark.parametrize(
    "code",
    [
        'pl.col("ids")',
        'col("ids")',
        'pl.col(["id", "ids"])',
        'pl.col(("id", "ids"))',
        'pl.col({"ids"})',
        'pl.col(*["ids"])',
        'pl.col(["id"] + ["ids"])',
        'pl.col("id" if short else "ids")',
        'pl.col("ids" if short else "id")',
        'frame.select("id", "ids")',
        'frame.sort("ids")',
        'frame.group_by("ids")',
        'pl.when(x).then("ids").otherwise("id")',
        'pl.when(x).then("id").otherwise("ids")',
        'frame.join(other, on="ids")',
        'frame.join(other, left_on="id", right_on="ids")',
        'frame.unique(subset=["ids"])',
        'pl.read_parquet(path, columns=["ids"])',
        'frame.pivot("id", index="ids")',
        'frame.pivot("id", values="ids")',
        'frame.unpivot(index="ids")',
        'frame.rename({"ids": "key"})',
        'frame.cast({"ids": pl.String})',
        'pc.field("ids")',
        'frame["ids"]',
        'frame[["id", "ids"]]',
        'COLUMNS = ("id", "ids")\nframe.select(COLUMNS)',
        'KEYS: list[str] = ["ids"]\nframe.select(*KEYS, "id")',
        'NAMES = {"ids": "key"}\nframe.rename(NAMES)',
        'for name in ("id", "ids"):\n    pl.col(name)',
        '[pl.col(name) for name in ("id", "ids")]',
    ],
)
def test_each_way_to_read_a_column_is_checked(code):
    assert wrong(code) == ["ids"]


@pytest.mark.parametrize(
    "code",
    [
        'pl.lit(1).alias("n")',
        "frame.with_columns(n=1)",
        "frame.group_by(n=x)",
        "frame.group_by(x).agg(n=pl.len())",
        "dict(n=1)",
        'frame.select(n=1, name="key")\npl.col("key")',
        'pl.Series("n", [1])',
        'pl.Series(name="n", values=[1])',
        'frame.with_row_index("n")',
        'frame.unpivot(variable_name="n")',
        'pl.DataFrame(rows, schema=["n"])',
        'frame.rename({"id": "n"})',
        'NAMES = {"id": "n"}\nframe.rename(NAMES)',
        'pa.field("n", pa.int64())',
        'row = {"n": 1, **more}',
        'row["n"] = 1',
        "class Row:\n    n: int",
    ],
)
def test_a_name_that_the_same_file_makes_exists(code):
    assert wrong(f'{code}\npl.col("n")') == []
    assert wrong(code, 'pl.col("n")') == ["n"]


def test_a_name_that_is_only_read_is_not_made():
    assert wrong('frame.rename({"ids": "key"})\nframe["ids"]') == ["ids", "ids"]


def test_a_key_of_a_typed_dictionary_exists_in_every_file():
    assert wrong("class Row(TypedDict):\n    n: int", 'row["n"]') == []
    assert wrong("class Row(typing.TypedDict):\n    n: int\n    def f(): ...", 'row["n"]') == []


def test_a_key_added_to_a_typed_dictionary_exists_in_every_file():
    base, more = "class Row(TypedDict):\n    m: int", "class More(rows.Row):\n    n: int"
    assert wrong(base, more, 'row["n"]') == []
    assert wrong(more, 'row["n"]') == ["n"]
    assert wrong("class More(rows.More):\n    n: int", 'row["n"]') == ["n"]


def test_a_join_and_an_f_string_make_names_from_others():
    join = 'a.join(b, on="id", suffix="_again")\n'
    assert wrong(f'{join}pl.col("text_again")') == []
    assert wrong(f'{join}pl.col("texts_again")') == ["texts_again"]
    old = 'pl.col(name).alias(f"old_{name}")\n'
    assert wrong(f'{old}pl.col("old_text")') == []
    assert wrong(f'{old}pl.col("text_old")') == ["text_old"]
    assert wrong(f'{old}pl.col("old_texts")') == ["old_texts"]
    assert wrong('row = {f"{name}_km": 1}\npl.col("text_km")') == []
    both = 'row = {f"max_{name}_km": 1}\n'
    assert wrong(f'{both}pl.col("max_text_km")') == []
    assert wrong(f'{both}pl.col("max_text")\npl.col("text_km")') == ["max_text", "text_km"]
    assert wrong('row = {f"{one}_{other}": 1}\npl.col("id_text")') == ["id_text"]


def test_the_names_of_polars_exist():
    assert wrong('pl.col("len")\npl.col("value")') == []


@pytest.mark.parametrize(
    "code",
    [
        'name = "ids"\nframe[name]',
        'print("one")',
        "frame[0]",
        'Kind = Literal["yes", "no"]',
        'pl.col(name)\nname = f"{x}"',
        'pl.field("one", "two")',
        'frame.with_columns(pl.col("id") + "_suffix")',
        'text.replace("one", "two")',
        "pl.col(COLUMNS)\nCOLUMNS = [*COLUMNS]",
    ],
)
def test_what_is_not_a_name_in_the_code_is_not_checked(code):
    assert wrong(code) == []


def test_a_constant_is_known_in_the_other_files_but_not_a_variable():
    assert wrong('COLUMNS = ["ids"]', "frame.select(schema.COLUMNS)") == ["ids"]
    assert wrong('columns = ["ids"]', "frame.select(columns)") == []


def test_a_file_reads_its_own_constant_before_that_of_another():
    assert wrong('COLUMNS = ["ids"]', 'COLUMNS = ["id"]\nframe.select(COLUMNS)') == []


def test_a_listed_name_exists_until_it_is_no_longer_needed():
    assert wrong('pl.col("lat")', others=("lat",)) == []
    assert check({"a.py": 'pl.col("id")'}, ["id"], ["lon", "id"]) == [
        "pyproject.toml: `id` needs no listing, remove it",
        "pyproject.toml: `lon` needs no listing, remove it",
    ]


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Write a package with one file of ``code`` beside its ``tables.py``; return its folder."""
    monkeypatch.setattr(sys, "path", list(sys.path))

    def write(name, code):
        source = tmp_path / name / "src" / name
        source.mkdir(parents=True)
        (source / "tables.py").write_text(TABLES.format(name=name), encoding="utf-8")
        (source / "code.py").write_text(f"# café\n{code}\n", encoding="utf-8")
        settings = f'[tool.columns]\ndatasets = ["{name}.tables"]\n[tool.columns.others]\n"é" = ["lat"]\n'
        (tmp_path / name / "pyproject.toml").write_text(settings, encoding="utf-8")
        return str(tmp_path / name)

    return write


def test_the_command_reads_the_settings_of_each_package(package, capsys):
    assert main([package("columns_one", 'pl.col("id", "lat")'), package("columns_two", 'pl.col("lat")')]) == 0
    assert capsys.readouterr().out == "2 packages: every column and key they read exists\n"


def test_the_command_fails_on_a_wrong_name(package, capsys):
    good, bad = (
        package("columns_good", 'pl.col("lat")'),
        package("columns_bad", 'pl.col("lat", "ids", "key")'),
    )
    assert main([good, bad]) == 1
    assert capsys.readouterr().out == (
        "columns_bad/src/columns_bad/code.py:2: `ids` does not exist\n"
        "columns_bad/src/columns_bad/code.py:2: `key` does not exist\n"
    )
