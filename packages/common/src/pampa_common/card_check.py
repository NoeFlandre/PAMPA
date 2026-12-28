"""Check that a dataset card on the Hub matches the dataset's files.

Five rules, each a promise the card makes to its readers. The package's ``tables.py`` describes the dataset's
tables (``pampa_common.tables``), and the card and the files are both compared with it:

- every config's ``data_files`` pattern matches at least one file of the repository, and every file it loads
  belongs to one described table;
- the files of a described table hold its columns, with their types, and no other column;
- the column tables of the card (first header ``Field`` or ``Column``) are those the description makes;
- the card's code snippets run against the repository as it is: each Python snippet parses, each
  ``load_dataset`` call of the repository names a config the card declares (or a default one) and
  ``data_files`` that match, and each ``hf://datasets/<repo>/`` path matches a file. The snippets are read,
  never run, so the check downloads no data;
- with ``--skeleton SNAPSHOT``, the card keeps the headings and table columns of the snapshot that the
  code repository commits (``pampa_common.skeleton``).

Columns are read from the schema of the first Parquet file of each folder: one footer, never the rows, and
never a glob on the Hub. Usage, which exits 1 on any problem:
``python -m pampa_common.card_check pampa_corpus.tables [--skeleton dataset/card.skeleton]``.
"""

import argparse
import ast
import difflib
import posixpath
import re
import sys
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import NotRequired, TypedDict, cast

import polars as pl
from polars.datatypes import DataTypeClass

from pampa_common import retry, tables
from pampa_common.hub import DatasetCard, Hub
from pampa_common.skeleton import changes
from pampa_common.tables import Dataset

_FIELD_HEADER = re.compile(r"\|\s*(field|column)\s*\|", re.IGNORECASE)
_TABLE = re.compile(r"(?:^\|.*(?:\n|$))+", re.MULTILINE)  # a run of lines that start with |
_DIGITS = re.compile(r"\d+")
_CODE = re.compile(
    r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL
)  # a fenced block: its language, its code


class Split(TypedDict):
    """The files of one split of a config."""

    split: NotRequired[str]
    path: str | list[str]


# A pattern, a list of patterns or of splits, or the patterns of each split by its name.
DataFiles = str | list[str | Split] | dict[str, str | list[str]]


class Config(TypedDict):
    """One config of a dataset card's header."""

    config_name: str
    data_files: DataFiles
    default: NotRequired[bool]


def _listed(value: str | list[str]) -> list[str]:
    """``value`` as a list: a lone string is a list of one."""
    return [value] if isinstance(value, str) else value


def _paths(entry: str | list[str] | Split) -> list[str]:
    """The patterns of one ``data_files`` entry: a pattern, a list of them, or a split with its ``path``."""
    return _listed(entry if isinstance(entry, str | list) else entry["path"])


def patterns(files: DataFiles) -> list[str]:
    """The file patterns of a config's ``data_files``, whichever form it takes."""
    if isinstance(files, str):
        return [files]
    entries = list(files.values()) if isinstance(files, dict) else files
    return [path for entry in entries for path in _paths(entry)]


def unmatched(configs: list[Config], files: list[str]) -> list[str]:
    """The patterns of ``configs`` that no file of ``files`` matches (``*`` stays within a folder)."""
    pairs = [(c["config_name"], pattern) for c in configs for pattern in patterns(c["data_files"])]
    return [
        f"config {name}: no file matches {pattern}" for name, pattern in pairs if not _matched(pattern, files)
    ]


# A glob's wildcards as regular expressions: ``**`` spans folders (``**/`` also none), ``*`` and ``?`` do not.
_WILDCARDS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
_WILDCARD = re.compile(r"(\*\*/|\*\*|\*|\?)")


@cache
def _glob(pattern: str) -> re.Pattern[str]:
    """The glob ``pattern`` as a regular expression."""
    return re.compile("".join(_WILDCARDS.get(part, re.escape(part)) for part in _WILDCARD.split(pattern)))


def _matches(wanted: Iterable[str], files: list[str]) -> set[str]:
    """The files that match, as a whole, one of the globs of ``wanted``."""
    compiled = [_glob(pattern) for pattern in wanted]
    return {file for file in files if any(glob.fullmatch(file) for glob in compiled)}


def _matched(pattern: str, paths: list[str]) -> bool:
    """Whether a path matches the glob ``pattern`` as a whole."""
    return any(_glob(pattern).fullmatch(path) for path in paths)


def column_tables(card: str) -> list[str]:
    """The column tables of the card: those whose first header is ``Field`` or ``Column``."""
    return [block.strip() for block in _TABLE.findall(card) if _FIELD_HEADER.match(block)]


def redescribed(card: str, dataset: Dataset) -> list[str]:
    """The lines that the column tables of ``card`` add (``+``) or lack (``-``) beside the description's."""
    shown, described = "\n".join(column_tables(card)), "\n".join(dataset.card_tables)
    diff = list(difflib.unified_diff(described.splitlines(), shown.splitlines()))[2:]
    return [f"the card's column tables differ from tables.py: {line}" for line in diff if line[:1] in "+-"]


def table_files(files: list[str]) -> list[str]:
    """The first Parquet file of each table, in name order.

    A table is the files of one folder whose names differ only in their numbers (``train-00001-of-00004``,
    ``shard-00012``); any other Parquet file is a table of its own.
    """
    tables: dict[tuple[str, str], str] = {}
    for file in sorted(f for f in files if f.endswith(".parquet")):
        tables.setdefault((posixpath.dirname(file), _DIGITS.sub("N", posixpath.basename(file))), file)
    return list(tables.values())


def snippets(card: str, repo: str, files: list[str]) -> list[str]:
    """The problems of the card's code snippets: unparsable Python, unknown configs, unmatched files."""
    configs = _configs(card)
    found: list[str] = []
    for language, code in _CODE.findall(card):
        if language == "python":
            found += _python(code, repo, configs, files)
        found += _unread(re.findall(rf"hf://datasets/{re.escape(repo)}/([^'\"\s]+)", code), files)
    return found


def _python(code: str, repo: str, configs: list[Config], files: list[str]) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f"a Python snippet does not parse: {error.msg} (line {error.lineno})"]
    found: list[str] = []
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and _loads(call, repo):
            found += _loaded(call, configs, files)
    return found


def _loads(call: ast.Call, repo: str) -> bool:
    """Whether ``call`` is ``load_dataset(repo, ...)``."""
    called = ast.unparse(call.func) in {"load_dataset", "datasets.load_dataset"}
    return called and bool(call.args) and _literal(call.args[0]) == repo


def _loaded(call: ast.Call, configs: list[Config], files: list[str]) -> list[str]:
    """The problems of one ``load_dataset`` call; an argument the snippet computes is not checked."""
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    if "data_files" in keywords:
        return _read(_literal(keywords["data_files"]), files)
    named = call.args[1] if len(call.args) > 1 else keywords.get("name")
    return _default(configs) if named is None else _declared(_literal(named), configs)


def _read(data_files: object, files: list[str]) -> list[str]:
    if data_files is None:
        return []
    named = cast("DataFiles", data_files)  # pragma: no mutate (types only)
    return _unread(patterns(named), files)


def _default(configs: list[Config]) -> list[str]:
    """A lone config is the default; of several, the one marked ``default: true`` is."""
    defaults = [config for config in configs if config.get("default")] if len(configs) > 1 else configs
    return [] if defaults else ["a snippet loads the default config, which the card does not declare"]


def _declared(name: object, configs: list[Config]) -> list[str]:
    declared = {config["config_name"] for config in configs}
    return (
        []
        if name is None or name in declared
        else [f"a snippet loads config {name}, which the card does not declare"]
    )


def _literal(node: ast.expr) -> object:
    """The value of a literal argument, or None for anything computed."""
    try:
        return ast.literal_eval(node)
    except ValueError:
        return None


def _unread(read: list[str], files: list[str]) -> list[str]:
    return [
        f"a snippet reads {pattern}, which no file matches"
        for pattern in read
        if not _matched(pattern, files)
    ]


def _configs(card: str) -> list[Config]:
    found = DatasetCard(card).data.to_dict().get("configs", [])
    return cast("list[Config]", found)  # pragma: no mutate (types only)


def undescribed(configs: list[Config], files: list[str], dataset: Dataset) -> list[str]:
    """The configs whose files do not all belong to one described table."""
    owned = [_matches(table.files, files) for table in dataset.tables]
    return [
        f"config {config['config_name']}: tables.py describes no table with its files"
        for config in configs
        if not _within(_matches(patterns(config["data_files"]), files), owned)
    ]


def _within(found: set[str], groups: Iterable[set[str]]) -> bool:
    """Whether one of ``groups`` holds every file of ``found``."""
    return any(found <= group for group in groups)


def unfiled(files: list[str], dataset: Dataset) -> list[str]:
    """The described tables without a file."""
    return [
        f"table {table.config}: no file matches the files tables.py gives"
        for table in dataset.tables
        if not _matches(table.files, files)
    ]


def mistyped(files: list[str], types_of: Callable[[str], dict[str, str]], dataset: Dataset) -> list[str]:
    """How the columns of the files differ from the description, once per table and difference.

    ``types_of`` reads the columns of a file and their types. One file of each folder is read.
    """
    found: dict[str, str] = {}  # each difference and the first file that has it
    for table in dataset.tables:
        read = table_files(sorted(_matches(table.files, files)))
        with ThreadPoolExecutor(8) as pool:
            held = list(pool.map(types_of, read))
        for file, columns in zip(read, held, strict=True):
            for difference in table.differences(columns):
                found.setdefault(f"table {table.config}: {difference}", file)
    return [f"{difference} (in {file})" for difference, file in found.items()]


def problems(
    card: str, files: list[str], types_of: Callable[[str], dict[str, str]], dataset: Dataset
) -> list[str]:
    """Every broken promise of ``card`` about the ``files`` of ``dataset`` (see ``mistyped``)."""
    configs = _configs(card)
    return [
        *unmatched(configs, files),
        *undescribed(configs, files, dataset),
        *unfiled(files, dataset),
        *mistyped(files, types_of, dataset),
        *redescribed(card, dataset),
        *snippets(card, dataset.repo, files),
    ]


def restructured(card: str, snapshot: str) -> list[str]:
    """The headings and table columns that ``card`` added (``+``) or dropped (``-``) since ``snapshot``."""
    diff = changes(card, snapshot)[2:]  # past the two file names
    return [f"the card's structure changed: {line}" for line in diff if line[:1] in "+-"]


def type_name(dtype: pl.DataType | DataTypeClass) -> str:
    """A polars type as ``tables.py`` writes it, for example ``list[string]`` or ``list[float16, 1024]``."""
    if isinstance(dtype, pl.Array):
        return f"list[{type_name(dtype.inner)}, {dtype.size}]"
    if isinstance(dtype, pl.List):
        return f"list[{type_name(dtype.inner)}]"
    if isinstance(dtype, pl.Struct):
        return f"struct[{', '.join(f'{field.name}: {type_name(field.dtype)}' for field in dtype.fields)}]"
    return {"Boolean": "bool"}.get(str(dtype), str(dtype).lower())


def types(schema: Iterable[tuple[str, pl.DataType]]) -> dict[str, str]:
    """Each column of a polars schema's items, with its type as ``tables.py`` writes it."""
    return {name: type_name(dtype) for name, dtype in schema}


def parquet_types(repo: str) -> Callable[[str], dict[str, str]]:
    """A reader of the columns of one Parquet file of ``repo``, from its footer only, with a few retries."""

    def read(file: str) -> dict[str, str]:
        return retry.retry(lambda: _types(f"datasets/{repo}/{file}"))

    return read


def _types(path: str) -> dict[str, str]:
    with Hub().open(path) as file:
        return types(pl.read_parquet_schema(file).items())


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.card_check <module of tables> [--skeleton SNAPSHOT]``.

    With ``--skeleton``, the card's structure must also match the snapshot (``pampa_common.skeleton``).
    """
    parser = argparse.ArgumentParser(prog="card_check")
    parser.add_argument("tables", help="the module that describes the dataset, e.g. pampa_corpus.tables")
    parser.add_argument("--skeleton", type=Path)
    options = parser.parse_args(argv)
    dataset = tables.load(options.tables)
    card = Hub().read(dataset.repo, "README.md").decode("utf-8")
    found = problems(card, Hub().list_repo_files(dataset.repo), parquet_types(dataset.repo), dataset)
    if options.skeleton:
        found += restructured(card, options.skeleton.read_text(encoding="utf-8"))
    for line in found or ["the card matches its files"]:
        print(f"{dataset.repo}: {line}")  # noqa: T201
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
