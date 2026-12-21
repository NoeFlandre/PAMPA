"""Check that a dataset card on the Hub matches the dataset's files.

Four rules, each a promise the card makes to its readers:

- every config's ``data_files`` pattern matches at least one file of the repository;
- every column that a field table of the card names (a table whose first header is ``Field`` or ``Column``)
  is held by at least one Parquet file of the repository;
- the card's code snippets run against the repository as it is: each Python snippet parses, each
  ``load_dataset`` call of the repository names a config the card declares (or a default one) and
  ``data_files`` that match, and each ``hf://datasets/<repo>/`` path matches a file. The snippets are read,
  never run, so the check downloads no data;
- with ``--skeleton SNAPSHOT``, the card keeps the headings and table columns of the snapshot that the
  code repository commits (``pampa_common.skeleton``).

Columns are read from the schema of the first Parquet file of each table: one footer per table, never the
rows, and never a glob on the Hub; reading stops once every documented column is found. Usage, which exits 1
on any problem:
``python -m pampa_common.card_check NoeFlandre/PAMPA-Corpus [--skeleton dataset/card.skeleton]``.
"""

import ast
import posixpath
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
from huggingface_hub import DatasetCard, HfApi
from huggingface_hub.hf_api import RepoFile

from pampa_common import retry
from pampa_common.skeleton import changes

_FIELD_HEADER = re.compile(r"\|\s*(field|column)\s*\|", re.IGNORECASE)
_TABLE = re.compile(r"(?:^\|.*(?:\n|$))+", re.MULTILINE)  # a run of lines that start with |
_NAME = re.compile(r"`([^`]+)`")
_DIGITS = re.compile(r"\d+")
_CODE = re.compile(
    r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL
)  # a fenced block: its language, its code


def _listed(value: str | list[str]) -> list[str]:
    """``value`` as a list: a lone string is a list of one."""
    return [value] if isinstance(value, str) else value


def _paths(entry: str | list[str] | dict[str, Any]) -> list[str]:
    """The patterns of one ``data_files`` entry: a pattern, a list of them, or a split with its ``path``."""
    return _listed(entry["path"] if isinstance(entry, dict) else entry)


def patterns(config: dict[str, Any]) -> list[str]:
    """The file patterns of one config, whichever form its ``data_files`` takes."""
    files = config["data_files"]
    entries = list(files.values()) if isinstance(files, dict) else _listed(files)
    return [path for entry in entries for path in _paths(entry)]


def unmatched(configs: list[dict[str, Any]], files: list[str]) -> list[str]:
    """The patterns of ``configs`` that no file of ``files`` matches (``*`` stays within a folder)."""
    pairs = [(config["config_name"], pattern) for config in configs for pattern in patterns(config)]
    return [
        f"config {name}: no file matches {pattern}" for name, pattern in pairs if not _matched(pattern, files)
    ]


# A glob's wildcards as regular expressions: ``**`` spans folders (``**/`` also none), ``*`` and ``?`` do not.
_WILDCARDS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
_WILDCARD = re.compile(r"(\*\*/|\*\*|\*|\?)")


def _matched(pattern: str, paths: list[str]) -> bool:
    """Whether a path matches the glob ``pattern`` as a whole."""
    glob = re.compile("".join(_WILDCARDS.get(part, re.escape(part)) for part in _WILDCARD.split(pattern)))
    return any(glob.fullmatch(path) for path in paths)


def named_columns(card: str) -> list[str]:
    """The columns named in the first cell of each row of the card's field tables, in order."""
    return [name for row in _field_rows(card) for name in _NAME.findall(row.split("|")[1])]


def _field_rows(card: str) -> list[str]:
    """The body rows of the card's field tables (a table whose first header is ``Field`` or ``Column``)."""
    tables = [block.splitlines() for block in _TABLE.findall(card)]
    return [row for header, _, *body in tables if _FIELD_HEADER.match(header) for row in body]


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


def _python(code: str, repo: str, configs: list[dict[str, Any]], files: list[str]) -> list[str]:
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


def _loaded(call: ast.Call, configs: list[dict[str, Any]], files: list[str]) -> list[str]:
    """The problems of one ``load_dataset`` call; an argument the snippet computes is not checked."""
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    if "data_files" in keywords:
        return _read(_literal(keywords["data_files"]), files)
    named = call.args[1] if len(call.args) > 1 else keywords.get("name")
    return _default(configs) if named is None else _declared(_literal(named), configs)


def _read(data_files: object, files: list[str]) -> list[str]:
    return [] if data_files is None else _unread(patterns({"data_files": data_files}), files)


def _default(configs: list[dict[str, Any]]) -> list[str]:
    """A lone config is the default; of several, the one marked ``default: true`` is."""
    defaults = [config for config in configs if config.get("default")] if len(configs) > 1 else configs
    return [] if defaults else ["a snippet loads the default config, which the card does not declare"]


def _declared(name: object, configs: list[dict[str, Any]]) -> list[str]:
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


def _configs(card: str) -> list[dict[str, Any]]:
    return DatasetCard(card).data.to_dict().get("configs", [])


def _held(named: list[str], tables: list[str], columns_of: Callable[[str], list[str]]) -> set[str]:
    """The columns of ``tables``, read in order only until every ``named`` one is held."""
    held: set[str] = set()
    for file in tables:
        if held.issuperset(named):
            break
        held.update(columns_of(file))
    return held


def problems(card: str, files: list[str], columns_of: Callable[[str], list[str]], *, repo: str) -> list[str]:
    """Every broken promise of ``card`` about the ``files`` of ``repo``; ``columns_of`` reads columns."""
    named = list(dict.fromkeys(named_columns(card)))
    held = _held(named, table_files(files), columns_of)
    missing = [name for name in named if name not in held]
    documented = [f"the card documents `{name}`, which no Parquet file holds" for name in missing]
    return unmatched(_configs(card), files) + documented + snippets(card, repo, files)


def restructured(card: str, snapshot: str) -> list[str]:
    """The headings and table columns that ``card`` added (``+``) or dropped (``-``) since ``snapshot``."""
    diff = changes(card, snapshot)[2:]  # past the two file names
    return [f"the card's structure changed: {line}" for line in diff if line[:1] in "+-"]


def read_card(repo: str) -> str:  # pragma: no cover (reads the Hub)
    """The README of a dataset repository."""
    return str(DatasetCard.load(repo, repo_type="dataset").content)


def list_files(repo: str) -> list[str]:  # pragma: no cover (reads the Hub)
    """Every file of a dataset repository, in one paginated listing."""
    tree = HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
    return [item.path for item in tree if isinstance(item, RepoFile)]


def parquet_columns(repo: str) -> Callable[[str], list[str]]:  # pragma: no cover (reads the Hub)
    """A reader of the columns of one Parquet file of ``repo``, from its footer only, with a few retries."""

    def columns(file: str) -> list[str]:
        return retry.retry(
            lambda: pl.scan_parquet(f"hf://datasets/{repo}/{file}").collect_schema().names(),
            attempts=4,
            first_s=15,  # then 30 and 60 s: the Hub throttles bursts
            again=lambda error: isinstance(error, pl.exceptions.ComputeError),
        )

    return columns


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.card_check <dataset repo> [--skeleton SNAPSHOT]``.

    With ``--skeleton``, the card's structure must also match the snapshot (``pampa_common.skeleton``).
    """
    repo, *options = argv
    card = read_card(repo)
    found = problems(card, list_files(repo), parquet_columns(repo), repo=repo)
    if options:
        found += restructured(card, Path(options[1]).read_text(encoding="utf-8"))
    for line in found or ["the card matches its files"]:
        print(f"{repo}: {line}")  # noqa: T201
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
