"""How each file of the datasets is made: the list ``steps.toml``, at the root of the repository.

A dataset is a list of steps in the order they run. A ``Step`` says which files it makes, from which files,
and with which commands (the header of ``steps.toml`` describes each field). ``pampa_common.next_steps``
compares two versions of a dataset with it.

A pattern names files: ``*`` is any name, ``**`` any path, and ``{source}`` a name (``{pool}``: a path) that
is the same in what a step makes and in what it uses. So the captions of Flickr come from the photos of
Flickr alone.

Usage, at the root of the repository, which exits 1 on any problem: ``git ls-files | python -m
pampa_common.steps``. It checks that the list and the repository agree (``problems``). Standard library only.
"""

from __future__ import annotations

import re
import sys
import tomllib
from dataclasses import dataclass
from functools import cache
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from pampa_common import doc_names

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

LIST = "steps.toml"
_PART = re.compile(r"\{(\w+)\}|\*\*/?|\*")
_PATHS = {"pool"}  # the parts that are a path of several folders, as eunis/sentences/yes/lfm25
_FILES = re.compile(r"^.*\bFiles: (.*)\.$", re.MULTILINE)  # the files of a table in docs/tables.md


@dataclass(frozen=True)
class Step:
    """One step of ``steps.toml``."""

    name: str
    makes: tuple[str, ...]
    uses: tuple[str, ...] = ()
    skips: tuple[str, ...] = ()
    needs: str = ""
    reads: tuple[str, ...] = ()
    run: tuple[str, ...] = ()
    on: str = ""
    command: str = ""
    says: str = ""
    note: str = ""


@dataclass(frozen=True)
class Plan:
    """The steps of one dataset, the page that lists its tables, and the last checks (``finally_``)."""

    repo: str
    tables: str
    finally_: tuple[str, ...]
    steps: tuple[Step, ...]


def _step(row: Mapping[str, str | list[str]]) -> Step:
    values = {key: tuple(value) if isinstance(value, list) else value for key, value in row.items()}
    return Step(**values)  # ty: ignore[invalid-argument-type] (the file has the types of the class)


def read(root: Path) -> dict[str, Plan]:
    """The plan of each dataset, by its short name, from the repository ``root``."""
    rows = tomllib.loads((root / LIST).read_text(encoding="utf-8"))
    return {
        name: Plan(row["repo"], row["tables"], tuple(row["finally"]), tuple(map(_step, row["steps"])))
        for name, row in rows.items()
    }


def _any(part: re.Match[str]) -> str:
    """The regular expression of one ``*``, ``**`` or ``{part}``."""
    if part[1]:
        return f"(?P<{part[1]}>{'.+' if part[1] in _PATHS else '[^/]+'})"
    return {"*": "[^/]*", "**": ".*", "**/": "(?:.*/)?"}[part[0]]


@cache
def _expression(pattern: str) -> re.Pattern[str]:
    ends = [0, *chain.from_iterable(part.span() for part in _PART.finditer(pattern)), len(pattern)]
    texts = [re.escape(pattern[start:end]) for start, end in zip(ends[::2], ends[1::2], strict=True)]
    parts = [*map(_any, _PART.finditer(pattern)), ""]
    return re.compile("".join(chain.from_iterable(zip(texts, parts, strict=True))))


def parts(pattern: str, path: str) -> dict[str, str] | None:
    """What each ``{part}`` of ``pattern`` is in ``path``, None when ``path`` is not one of its files."""
    found = _expression(pattern).fullmatch(path)
    return None if found is None else {name: str(value) for name, value in found.groupdict().items()}


def fill(pattern: str, values: Mapping[str, str]) -> str:
    """``pattern`` with the parts that ``values`` knows. The others stay."""
    return _PART.sub(lambda part: values.get(part[1] or "", part[0]), pattern)


def example(pattern: str) -> str:
    """A made-up file that ``pattern`` names."""
    return _PART.sub(lambda part: "x/" if part[0] == "**/" else "x", pattern)


def _meet(one: str, other: str) -> bool:
    """Whether two patterns can name the same file."""
    return parts(one, example(other)) is not None or parts(other, example(one)) is not None


def _makers(plan: Plan, pattern: str) -> list[int]:
    """The place in the list of each step that makes files of ``pattern``."""
    return [n for n, step in enumerate(plan.steps) if any(_meet(pattern, made) for made in step.makes)]


def _late(plan: Plan, number: int, used: str) -> list[str]:
    """The steps after the one at ``number`` that make ``used``, without those that only add to it."""
    after = [plan.steps[maker] for maker in _makers(plan, used) if maker > number]
    return [step.name for step in after if used not in step.uses]


def _order(plan: Plan) -> Iterator[str]:
    """The files that a step uses and that no step makes, or a later one that does more than add to them."""
    for number, step in enumerate(plan.steps):
        for used in step.uses:
            if not _makers(plan, used):
                yield f"{step.name}: no step makes {used}"
            elif late := _late(plan, number, used):
                yield f"{step.name}: {used} is made by a later step, {late[-1]}"


def _tables(plan: Plan, page: str) -> Iterator[str]:
    """The tables of the page ``page`` that no step makes."""
    for path in re.findall(r"`([^`]+)`", " ".join(_FILES.findall(page))):
        if not _makers(plan, path):
            yield f"no step makes {path}, a table of {plan.tables}"


def _names(plan: Plan, known: doc_names.Known) -> Iterator[str]:
    """The commands, options and scripts of the steps that the repository does not have."""
    for run in dict.fromkeys(chain(plan.finally_, *(step.run for step in plan.steps))):
        yield from (f"{run}: {name} does not exist" for _, name in doc_names.unknown(f"`{run}`", known))


def _pins(plan: Plan, known: doc_names.Known) -> Iterator[str]:
    """The pinned versions of the steps that no code reads."""
    for read_ in dict.fromkeys(chain.from_iterable(step.reads for step in plan.steps)):
        version = read_.partition("@")[2]
        if not any(f'"{version}"' in code for code in known.modules.values()):
            yield f"{read_}: no code reads this version"


def problems(plans: Mapping[str, Plan], known: doc_names.Known, pages: Mapping[str, str]) -> list[str]:
    """Where the list and the repository do not agree. ``pages`` has the text of each page of tables."""
    return [
        f"{LIST}: {name}: {problem}"
        for name, plan in plans.items()
        for problem in chain(
            _order(plan), _tables(plan, pages[plan.tables]), _names(plan, known), _pins(plan, known)
        )
    ]


def main(listed: Iterable[str]) -> int:
    """Check the list against the files ``listed``, from the root. Returns the exit status."""
    plans = read(Path())
    pages = {plan.tables: Path(plan.tables).read_text(encoding="utf-8") for plan in plans.values()}
    found = problems(plans, doc_names.known_in(map(Path, listed)), pages)
    steps = sum(len(plan.steps) for plan in plans.values())
    print("\n".join(found) or f"{LIST} and the repository agree on {steps} steps")  # noqa: T201
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main(sys.stdin.read().splitlines()))
