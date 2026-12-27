"""Check that the code reads only columns and keys that exist, before anything runs.

A column's name is plain text (``pl.col("polygon_id")``), so Python finds a wrong one only when the line runs.
This check reads the code of a package instead. Each name that the code reads must be:

- a column of a published table, as a ``tables.py`` describes it (``pampa_common.tables``);
- a key of a ``TypedDict`` of the package;
- a name that the same file makes: a column it adds or renames, a key of a dictionary, a field of a class. A
  join's ``suffix="_again"``, or an f-string such as ``f"old_{name}"``, makes each of these names once more;
- a name of a table that another file makes, or that comes from outside, listed in ``pyproject.toml``.

So a column renamed in its description, or where it is made, fails in each file that still reads the old name.

The settings say which descriptions the package reads and, table by table, the other names::

    [tool.columns]
    datasets = ["pampa_corpus.tables"]

    [tool.columns.others]
    "the header that osmium prints" = ["boxes", "option"]

A listed name that the code no longer reads, or that is known without the list, fails too. Two things are not
checked: a name that the code reads through an f-string or a function's argument, and which table it reads.

Usage: ``python -m pampa_common.columns <package folder>...``.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from pampa_common.tables import load

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
    from typing import TypeGuard

# The calls of polars and pyarrow whose texts are all names of columns they read.
READERS = frozenset(
    {
        *("agg", "all_horizontal", "any_horizontal", "bottom_k", "coalesce", "col", "column", "concat_str"),
        *("drop", "drop_nulls", "exclude", "explode", "get_column", "group_by", "max_horizontal"),
        *(
            "min_horizontal",
            "n_unique",
            "otherwise",
            "over",
            "partition_by",
            "select",
            "sort",
            "sort_by",
            "struct",
        ),
        *("sum_horizontal", "then", "to_struct", "top_k", "unique", "unnest", "unpivot", "with_columns"),
    }
)
# The options that name columns: of any call, then of one call.
READING = frozenset({"by", "columns", "left_on", "on", "order_by", "partition_by", "right_on", "subset"})
READING_OF = {"pivot": frozenset({"index", "values"}), "unpivot": frozenset({"index"})}
# The calls whose dictionary goes from the name of a column to its new name or type.
CHANGERS = frozenset({"cast", "rename"})
# The calls that make names: from their options, then from their texts. Last, the options of any call that do.
MAKERS = frozenset({"agg", "dict", "group_by", "select", "struct", "with_columns"})
NAMERS = frozenset({"Series", "alias", "append_column", "rename_fields", "to_frame", "with_row_index"})
NAMING = frozenset({"name", "schema", "value_name", "variable_name"})
POLARS_NAMES = frozenset({"len", "value"})  # what `pl.len()` and the values of `unpivot` are called


@dataclass(frozen=True)
class Module:
    """One file of the code, and the values that it gives to each name."""

    path: str
    tree: ast.Module
    values: Mapping[str, Sequence[ast.expr]]

    def texts(self, node: ast.expr, seen: frozenset[str] = frozenset()) -> list[str]:
        """The texts that ``node`` stands for: itself, those in a list, those behind a name."""
        if isinstance(node, ast.Constant):
            return _text(node)
        name = _name(node)
        parts = _parts(node) if name in seen else [*_parts(node), *self.values.get(name, ())]
        return [text for part in parts for text in self.texts(part, seen | {name})]

    def all_texts(self, nodes: Iterable[ast.expr]) -> Iterator[str]:
        """The texts that each of ``nodes`` stands for."""
        return chain.from_iterable(map(self.texts, nodes))

    def changes(self, call: ast.Call) -> list[ast.Dict]:
        """The dictionaries that ``call`` changes columns with, by their old names."""
        if _name(call.func) not in CHANGERS:
            return []
        behind = chain.from_iterable(self.values.get(_name(node), ()) for node in call.args)
        return [value for value in chain(call.args, behind) if isinstance(value, ast.Dict)]

    def calls(self) -> Iterator[ast.Call]:
        """Every call of the file."""
        return (node for node in ast.walk(self.tree) if isinstance(node, ast.Call))


@dataclass(frozen=True)
class Names:
    """The names that exist, and what the code adds before and after them to make others."""

    made: frozenset[str]
    around: frozenset[tuple[str, str]]

    def __or__(self, others: Collection[str]) -> Names:
        """These names and ``others``."""
        return Names(self.made.union(others), self.around)

    def __contains__(self, name: str) -> bool:
        """Whether ``name`` exists, or is made from one that does."""
        return name in self.made or any(
            name.removeprefix(before).removesuffix(after) in self.made
            for before, after in self.around
            if name.startswith(before) and name.endswith(after)
        )


def _text(node: ast.Constant) -> list[str]:
    return [node.value] if isinstance(node.value, str) else []


def _name(node: ast.expr) -> str:
    """The name that ``node`` is (``COLUMNS``, ``schema.COLUMNS``), or nothing."""
    if isinstance(node, ast.Name):
        return node.id
    return node.attr if isinstance(node, ast.Attribute) else ""


def _parts(node: ast.expr) -> list[ast.expr]:
    """The parts of ``node`` that hold its texts: of a list, a sum, a choice or an unpacked list."""
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return node.elts
    if isinstance(node, ast.IfExp):
        return [node.body, node.orelse]
    if isinstance(node, ast.BinOp):  # two lists: a text added to a column is not a name
        return list(filter(_is_not_a_text, (node.left, node.right)))
    return [node.value] if isinstance(node, ast.Starred) else []


def _is_not_a_text(node: ast.expr) -> bool:
    return not isinstance(node, ast.Constant)


def _given(node: ast.AST) -> tuple[ast.expr, ast.expr] | None:
    """What ``node`` gives a value to, with the value. A loop gives its name each text of its list."""
    match node:
        case ast.Assign(targets=[target], value=value):
            return target, value
        case ast.AnnAssign(target=target, value=ast.expr() as value):
            return target, value
        case ast.For(target=target, iter=value) | ast.comprehension(target=target, iter=value):
            return target, value
        case _:
            return None


def _values(*trees: ast.Module) -> dict[str, list[ast.expr]]:
    """Each name of ``trees`` with the values it is given."""
    values = defaultdict(list)
    for given in filter(None, map(_given, chain.from_iterable(map(ast.walk, trees)))):
        if isinstance(given[0], ast.Name):
            values[given[0].id].append(given[1])
    return dict(values)


def modules(code: Mapping[str, str]) -> list[Module]:
    """The files of a package, path to text. A file also knows the constants (in capitals) of the others."""
    trees = {path: ast.parse(text) for path, text in code.items()}
    constants = {name: values for name, values in _values(*trees.values()).items() if name.isupper()}
    return [Module(path, tree, constants | _values(tree)) for path, tree in trees.items()]


def _options(call: ast.Call) -> dict[str, ast.expr]:
    return {option.arg: option.value for option in call.keywords if option.arg}


def names(module: Module) -> Names:
    """The names that ``module`` makes."""
    new = _new(module)
    ends = filter(None, (_options(call).get("suffix") for call in module.calls()))
    around = chain(filter(None, map(_around, new)), (("", end) for end in module.all_texts(ends)))
    return Names(frozenset(module.all_texts(new)), frozenset(around))


def _new(module: Module) -> list[ast.expr]:
    """Everything in ``module`` that makes a name. The keys of a change are old names, its values new ones."""
    changes = list(chain.from_iterable(map(module.changes, module.calls())))
    skipped = set(map(id, changes))
    made = (_made(node) for node in ast.walk(module.tree) if id(node) not in skipped)
    return [*chain.from_iterable(made), *chain.from_iterable(change.values for change in changes)]


def _around(node: ast.expr) -> tuple[str, str] | None:
    """What an f-string adds before and after the one value it holds."""
    if not isinstance(node, ast.JoinedStr):
        return None
    before, *after = "".join(map(_piece, node.values)).split("\0")
    return (before, after[0]) if len(after) == 1 else None


def _piece(part: ast.expr) -> str:
    """A part of an f-string: its text, or a mark for a value."""
    return "".join(_text(part)) if isinstance(part, ast.Constant) else "\0"


def _made(node: ast.AST) -> list[ast.expr]:
    """What ``node`` makes: the keys of a dictionary, a field of a class, new columns."""
    if isinstance(node, ast.Dict):
        return list(filter(None, node.keys))
    if isinstance(node, ast.AnnAssign):
        return [ast.Constant(_name(node.target))]
    return _made_by_call(node) if isinstance(node, ast.Call) else _stored(node)


def _stored(node: ast.AST) -> list[ast.expr]:
    """The key of ``row[key] = value``."""
    return [node.slice] if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) else []


def _made_by_call(call: ast.Call) -> list[ast.expr]:
    function, options = _name(call.func), _options(call)
    made = [options[name] for name in NAMING & options.keys()]
    if function in MAKERS:
        made += map(ast.Constant, options)
    # `pa.field("id", pa.string())` makes a field, `pc.field("id")` reads one.
    if function in NAMERS or _is_field(call, arguments=2):
        made += call.args
    return made


def _is_field(call: ast.Call, *, arguments: int) -> bool:
    return _name(call.func) == "field" and len(call.args) == arguments


def reads(module: Module) -> Iterator[tuple[int, str]]:
    """Each name of a column or a key that ``module`` reads, with its line."""
    for call in module.calls():
        yield from ((call.lineno, text) for text in module.all_texts(_read_by_call(module, call)))
    for node in filter(_reads_a_key, ast.walk(module.tree)):
        line = node.lineno
        yield from ((line, text) for text in module.texts(node.slice))


def _reads_a_key(node: ast.AST) -> TypeGuard[ast.Subscript]:
    """Whether ``node`` names a key as text. ``row[name]`` may hold anything, ``Literal["yes"]`` is a type."""
    if not isinstance(node, ast.Subscript) or _name(node.slice):
        return False
    return isinstance(node.ctx, ast.Load) and _name(node.value) != "Literal"


def _read_by_call(module: Module, call: ast.Call) -> Iterator[ast.expr]:
    function, options = _name(call.func), _options(call)
    yield from (options[name] for name in (READING | READING_OF.get(function, set())) & options.keys())
    if function in READERS or _is_field(call, arguments=1):
        yield from call.args
    yield from filter(None, chain.from_iterable(change.keys for change in module.changes(call)))


def _typed_keys(package: Iterable[Module]) -> set[str]:
    """The keys of the ``TypedDict`` classes, which other files may read: the type check says where."""
    bodies = chain.from_iterable(node.body for node in _typed(list(_classes(package))))
    return {_name(field.target) for field in bodies if isinstance(field, ast.AnnAssign)}


def _classes(package: Iterable[Module]) -> Iterator[ast.ClassDef]:
    for module in package:
        yield from (node for node in ast.walk(module.tree) if isinstance(node, ast.ClassDef))


def _typed(classes: list[ast.ClassDef]) -> list[ast.ClassDef]:
    """Those of ``classes`` that are a ``TypedDict``, or that add keys to one."""
    typed: list[ast.ClassDef] = []
    size = -1
    while size < len(typed):
        size, known = len(typed), {"TypedDict", *(node.name for node in typed)}
        typed = [node for node in classes if known.intersection(map(_name, node.bases))]
    return typed


def check(code: Mapping[str, str], described: Iterable[str], others: Iterable[str]) -> list[str]:
    """What is wrong in a package: a name it reads that does not exist, a name listed for nothing.

    Args:
        code: the files of the package, path to text.
        described: the columns of the published tables it reads.
        others: the names it lists, from other tables and files.
    """
    unknown = _unknown(modules(code), POLARS_NAMES.union(described))
    listed = set(others)
    wrong = [f"{path}:{line}: `{name}` does not exist" for path, line, name in unknown if name not in listed]
    unused = sorted(listed.difference(name for *_, name in unknown))
    return [*wrong, *(f"pyproject.toml: `{name}` needs no listing, remove it" for name in unused)]


def _unknown(package: list[Module], known: frozenset[str]) -> list[tuple[str, int, str]]:
    """The path, the line and the name of each read whose name is not ``known`` nor made, in order."""
    everywhere = known.union(_typed_keys(package))
    found = set[tuple[str, int, str]]()
    for module in package:
        here = names(module) | everywhere
        found.update((module.path, line, name) for line, name in reads(module) if name not in here)
    return sorted(found)


def check_package(folder: Path) -> list[str]:
    """What is wrong in the package at ``folder``, with the paths from the folder it is in."""
    settings = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["columns"]
    files = (folder / "src").rglob("*.py")
    code = {path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8") for path in files}
    others = chain.from_iterable(settings["others"].values())
    return [f"{folder.name}/{problem}" for problem in check(code, _described(settings["datasets"]), others)]


def _described(datasets: Iterable[str]) -> set[str]:
    """The columns of every table of ``datasets``, each named by its module."""
    tables = chain.from_iterable(load(module).tables for module in datasets)
    return {column.name for table in tables for column in table.columns}


def main(argv: list[str]) -> int:
    """Check the packages at the folders ``argv``; the exit status."""
    folders = [Path(name).resolve() for name in argv]
    sys.path[:0] = [str(folder / "src") for folder in folders]  # where each package's tables.py is
    problems = list(chain.from_iterable(map(check_package, folders)))
    print("\n".join(problems) or f"{len(folders)} packages: every column and key they read exists")  # noqa: T201
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
