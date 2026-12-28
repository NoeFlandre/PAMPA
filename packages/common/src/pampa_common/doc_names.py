"""Check that the documentation names only commands, options and files that exist.

Every Markdown page of the repository is read, except the card templates and the copies the tests compare
with. In its code (inline or in a block), each of these names must exist:

- a command of a PAMPA command line and its options (``pampa-corpus rebuild --pr``), also when it runs
  through ``python -m`` or a job script, or stands alone (``repair-open``). They are read from each package's
  generated ``docs/commands.md``;
- a script, module or setting file, or a folder of the code, by the end of its path (``g5k/start.sh``);
- a module of a PAMPA package, and what it defines (``pampa_common.retry``);
- a ``make`` target.

A page that needs a name that does not exist, such as a command removed since, lists it in a comment, as the
check reports it. The check fails once the page no longer needs it::

    <!-- allowed names: pampa-corpus run, repair-assemble -->

Usage, at the root of the repository: ``git ls-files | python -m pampa_common.doc_names``.
Standard library only.
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

COMMANDS_PAGE = "docs/commands.md"
NOT_READ = re.compile(rf"(^|/)(tests|src|dataset)/|{COMMANDS_PAGE}$")
# The job scripts that pass their arguments on to a command line.
RUNNERS = {"cpu_job.sh": "pampa-photos", "run.sh": "pampa-assessment"}
SUFFIXES = "py|sh|toml|mjs|js|yml|yaml|skeleton|mk"
FOLDERS = "packages|src|scripts|tests|space|shared|configs|figures|tools"

_ALLOWED = re.compile(r"^<!-- allowed names: (.*?) -->", re.MULTILINE | re.DOTALL)
_BLOCK = re.compile(r"^ *```[^\n]*\n(.*?)^ *```", re.MULTILINE | re.DOTALL)
_INLINE = re.compile(r"(?<!`)`([^`]+?)`(?!`)")
# Where a clone sits on Grid'5000: what follows is a path of the repository.
_CLONE = re.compile(r"<\w+>/(?:code/)?|~/pampa-(?:repo|src)/|~/gr-eval/code/|(?<![\w./-])pampa/")
_PLACEHOLDER = re.compile(r"<[^<>\n]*>")

_HEADING = re.compile(r"^###? `(pampa-[\w-]+) ([\w -]+)`$", re.MULTILINE)
_OPTION = re.compile(r"(?<![\w-])--[a-z][\w-]*")
_ARGUMENTS = r"((?:[ \t]+[^\s|&;>\"')#]+)*)"
_RUN = re.compile(
    rf"(?:(pampa-(?:assessment|corpus|photos))|python3? -m (pampa_\w+)|({'|'.join(map(re.escape, RUNNERS))}))"
    rf"[ \t]+([a-z][a-z-]*){_ARGUMENTS}"
)
_ALONE = re.compile(rf"(?<![\w./*-])([a-z]+(?:-[a-z0-9]+)+)(?![\w./*:=-]){_ARGUMENTS}")
_FILE = re.compile(rf"(?<![\w./*$}}-])(?:\.\.?/)*((?:[\w.-]+/)*\w[\w.-]*\.(?:{SUFFIXES}))(?![\w/*{{(-])")
_FOLDER = re.compile(rf"(?<![\w./*$}}~-])(?:\.\.?/)*((?:{FOLDERS})/(?:[\w.-]+/)*)(?![\w.*{{$])")
_MODULE = re.compile(r"(?<![\w./-])(pampa_[a-z]+(?:\.\w+)+)")
_MAKE = re.compile(r"(?:^|&& )[ \t]*make(?: -C \S+)? ([a-z][\w-]*)", re.MULTILINE)
_TARGETS = re.compile(r"^([\w -]+):(?!=)", re.MULTILINE)


@dataclass(frozen=True)
class Known:
    """Every name the documentation may use."""

    commands: Mapping[str, frozenset[str]]  # "pampa-corpus rebuild", or "rebuild" alone, to its options
    paths: frozenset[str]  # every end of the path of a file, and of a folder (with its last slash)
    modules: Mapping[str, str]  # "pampa_common.retry" to its code
    targets: frozenset[str]

    @classmethod
    def read(cls, files: Mapping[str, str]) -> Known:
        """Read them from the repository's files: path to text (empty where the text does not matter)."""
        pages = [text for name, text in files.items() if name.endswith(COMMANDS_PAGE)]
        modules = {_module(name): text for name, text in files.items() if _is_module(name)}
        return cls(_commands(pages), _paths(files), modules, _targets(files))

    def families(self) -> set[str]:
        """The first words of the hyphenated commands: ``repair`` for ``repair-open``."""
        return {name.split("-")[0] for name in self.commands if "-" in name and " " not in name}


def _commands(pages: Sequence[str]) -> dict[str, frozenset[str]]:
    found = defaultdict(set)
    for page in pages:
        _, *parts = _HEADING.split(page)
        for cli, command, text in zip(parts[::3], parts[1::3], parts[2::3], strict=True):
            for name in (f"{cli} {command}", command):
                found[name].update(_OPTION.findall(text))
    return {name: frozenset(options) for name, options in found.items()}


def _paths(files: Iterable[str]) -> frozenset[str]:
    return frozenset(end for name in files for path in _with_folders(name) for end in _ends(path))


def _with_folders(name: str) -> list[str]:
    return [name, *(f"{folder}/" for folder in list(PurePosixPath(name).parents)[:-1])]


def _ends(path: str) -> Iterator[str]:
    parts = path.split("/")
    return ("/".join(parts[start:]) for start in range(len(parts)) if any(parts[start:]))


def _targets(files: Mapping[str, str]) -> frozenset[str]:
    makefiles = "\n".join(text for name, text in files.items() if _is_makefile(name))
    return frozenset(target for line in _TARGETS.findall(makefiles) for target in line.split())


def _is_module(name: str) -> bool:
    return name.endswith(".py") and "/src/" in name


def _module(name: str) -> str:
    return name.split("/src/")[1].removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def _is_makefile(name: str) -> bool:
    return PurePosixPath(name).name == "Makefile" or name.endswith(".mk")


def unknown(page: str, known: Known) -> Iterator[tuple[int, str]]:
    """Each name in the code of ``page`` that does not exist, with the line its code starts at."""
    blocks = list(_BLOCK.finditer(page))
    prose = _BLOCK.sub(lambda block: re.sub(r"[^\n]", " ", block[0]), page)
    for code in sorted([*blocks, *_inline(prose)], key=re.Match.start):
        for name in dict.fromkeys(_missing(_readable(code[1]), known)):
            yield page.count("\n", 0, code.start()) + 1, name


def _inline(prose: str) -> Iterator[re.Match[str]]:
    return (code for code in _INLINE.finditer(prose) if "\n\n" not in code[1])


def _readable(code: str) -> str:
    """``code`` on whole lines, with paths from the repository's root and ``*`` for each placeholder."""
    return _PLACEHOLDER.sub("*", _CLONE.sub("", code.replace("\\\n", " ")))


def _missing(code: str, known: Known) -> Iterator[str]:
    yield from _missing_runs(code, known)
    yield from _missing_alone(_RUN.sub("", code), known)
    yield from _missing_paths(code, known)
    yield from (name for name in map(str, _MODULE.findall(code)) if not _defined(name, known.modules))
    yield from (f"make {name}" for name in _MAKE.findall(code) if name not in known.targets)


def _missing_runs(code: str, known: Known) -> Iterator[str]:
    for run in _RUN.finditer(code):
        cli = run[1] or RUNNERS.get(run[3]) or run[2].replace("_", "-")
        yield from _wrong(f"{cli} {run[4]}", run[5], known)


def _missing_alone(code: str, known: Known) -> Iterator[str]:
    """A hyphenated word alone is a command when it starts as one does (``repair-open``, ``repair-shard``)."""
    families = known.families()
    for alone in _ALONE.finditer(code):
        if alone[1].split("-")[0] in families:
            yield from _wrong(alone[1], alone[2], known)


def _missing_paths(code: str, known: Known) -> Iterator[str]:
    paths = map(str, [*_FILE.findall(code), *_FOLDER.findall(code)])
    return (path for path in paths if path not in known.paths | known.modules.keys())


def _wrong(command: str, arguments: str, known: Known) -> Iterator[str]:
    """``command`` when it does not exist, else each of its options that does not."""
    if command not in known.commands:
        yield command
        return
    step = " ".join([command, *arguments.split()[:1]])  # a command of commands, as landscape-mosaic publish
    options = known.commands[command] | known.commands.get(step, frozenset())
    yield from (f"{command} {option}" for option in _OPTION.findall(arguments) if option not in options)


def _defined(name: str, modules: Mapping[str, str]) -> bool:
    """Whether ``name`` is a module, or something its module defines."""
    parts = name.split(".")
    module = next((m for n in range(len(parts), 0, -1) if (m := ".".join(parts[:n])) in modules), "")
    first, *_ = name.removeprefix(module).strip(".").split(".")
    definition = rf"^(?:(?:async )?def |class )?{first}\b"
    return module == name or bool(re.search(definition, modules.get(module, ""), re.MULTILINE))


def check(name: str, page: str, known: Known) -> list[str]:
    """What is wrong with the page ``name``: names that do not exist, exceptions it does not need."""
    allowed = _exceptions(page)
    found = list(unknown(page, known))
    wrong = [f"{name}:{line}: {what} does not exist" for line, what in found if what not in allowed]
    unused = sorted(allowed - {what for _, what in found})
    return wrong + [f"{name}: {what} needs no exception, remove it" for what in unused]


def _exceptions(page: str) -> set[str]:
    return {name for names in _ALLOWED.findall(page) for name in re.split(r",\s*", names)}


def known_in(listed: Iterable[Path]) -> Known:
    """The names that exist in a repository, from the paths of its files."""
    return Known.read({str(path): _text(path) for path in listed})


def main() -> int:
    """Check every page of the files listed on standard input; the exit status."""
    listed = list(map(Path, sys.stdin.read().splitlines()))
    known = known_in(listed)
    pages = list(filter(is_page, listed))
    problems = [
        problem for path in pages for problem in check(str(path), path.read_text(encoding="utf-8"), known)
    ]
    print("\n".join(problems) or f"{len(pages)} pages: every name in their code exists")  # noqa: T201
    return int(bool(problems))


def is_page(path: Path) -> bool:
    """Whether ``path`` is a page of the documentation written by hand."""
    return path.suffix == ".md" and not NOT_READ.search(str(path)) and not path.is_symlink()


def _text(path: Path) -> str:
    name = str(path)
    read = name.endswith(COMMANDS_PAGE) or _is_module(name) or _is_makefile(name)
    return path.read_text(encoding="utf-8") if read else ""


if __name__ == "__main__":
    raise SystemExit(main())
