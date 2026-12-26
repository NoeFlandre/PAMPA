"""Everything PAMPA reads from outside: check that it is locked in the code, still online and unchanged.

``inputs.csv``, at the root of the repository, has one row per input:

- ``kind``: a ``model`` or a ``dataset`` of the Hugging Face Hub, a ``file``, a ``folder`` of a public S3
  bucket, a ``script`` that a web page loads, or a ``service`` that has no versions.
- ``name``: its Hub repository or its address.
- ``pin``: what locks it. The commit of a Hub repository, the checksum of a file, the checksum of a folder's
  list of files (``pampa_common.pinned``), the integrity hash of a script.
- ``files``: the files we read from a Hub repository, when it is not all of them.
- ``size_bytes`` and ``licence``.
- ``copy``: where we hold a copy, empty when we have none.
- ``used_by``: the code that reads it.

Two checks, which exit 1 on any problem:

- ``python -m pampa_common.inputs ROOT`` reads only the repository. The list and the code must name the same
  versions, and no model may be loaded without one.
- With ``--online``, it asks each host whether the input is still there and unchanged. It downloads the files
  up to ``LARGE`` and compares their checksum. For a larger file it compares the size. The report is Markdown,
  for the summary of the Inputs workflow.
"""

import ast
import base64
import csv
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

from pampa_common import pinned, retry
from pampa_common.hub import Hub

LIST = "inputs.csv"
LARGE = 100_000_000  # bytes
_TESTS = {"tests", "engines"}  # folders whose code reads nothing from outside: engines/ makes its tiny models
_COMMIT = re.compile(r"\b[0-9a-f]{40}\b")
_FILE = re.compile(r"https?://[^\s\"'<>]+\.(?:css|csv|geojson|js|json|parquet|tif|zip)\b")
_LOADERS = {"from_pretrained", "SentenceTransformer"}
_LOCKED = {"revision", "local_files_only"}  # a fixed version, or a folder on this machine


class Input(NamedTuple):
    """One row of ``inputs.csv``."""

    kind: str
    name: str
    pin: str
    files: str
    size_bytes: str
    licence: str
    copy: str
    used_by: str


def read(root: Path) -> list[Input]:
    """The inputs listed in the repository ``root``."""
    with (root / LIST).open(encoding="utf-8", newline="") as file:
        return [Input(**row) for row in csv.DictReader(file)]


def _is_ours(root: Path, path: str) -> bool:
    """Whether to look for inputs in ``path``: not the list itself, nor a test, nor a link to another file."""
    return path != LIST and _TESTS.isdisjoint(Path(path).parts) and not (root / path).is_symlink()


def _code(root: Path) -> dict[str, str]:
    """The text of each file of code that git tracks, by its path, without tests and links."""
    kinds = ["*.py", "*.sh", "*.js", "*.csv", "*.txt"]
    listed = subprocess.run(
        ["git", "ls-files", *kinds], cwd=root, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return {path: (root / path).read_text(encoding="utf-8") for path in listed if _is_ours(root, path)}


def _unlisted(path: str, text: str, inputs: list[Input]) -> list[str]:
    """The commits and the addresses of files that ``path`` names and its rows of the list do not."""
    known = {held for row in inputs if path in row.used_by.split() for held in (row.pin, row.name)}
    named = {*_COMMIT.findall(text), *_FILE.findall(text)}
    return [f"{path}: {name} is not in {LIST} for this file" for name in sorted(named - known)]


def _loads_any_version(node: ast.AST) -> bool:
    """Whether ``node`` is a call that loads a model at whichever version is online."""
    if not isinstance(node, ast.Call):
        return False
    name = getattr(node.func, "attr", getattr(node.func, "id", ""))
    return name in _LOADERS and _LOCKED.isdisjoint(keyword.arg for keyword in node.keywords)


def _unlocked(path: str, text: str) -> list[str]:
    """The calls of ``path`` that load a model at whichever version is online."""
    calls = filter(_loads_any_version, ast.walk(ast.parse(text)))
    return [f"{path}:{getattr(call, 'lineno', 0)}: a model is loaded without a revision" for call in calls]


def _unused(row: Input, code: dict[str, str]) -> list[str]:
    """The files that should read ``row`` and do not hold its pin, or its address when it has no pin."""
    held = row.pin or row.name
    return [
        f"{row.name}: {path} does not hold {held}"
        for path in row.used_by.split()
        if held not in code.get(path, "")
    ]


def disagreements(root: Path) -> list[str]:
    """Where the code of the repository ``root`` and its list of inputs do not say the same."""
    inputs, code = read(root), _code(root)
    problems = [problem for row in inputs for problem in _unused(row, code)]
    for path, text in code.items():
        problems += _unlisted(path, text, inputs)
        if path.endswith(".py"):
            problems += _unlocked(path, text)
    return problems


def _size(url: str) -> int:  # pragma: no cover (reads the network)
    """The size of the file at ``url``, as its host gives it."""
    with urlopen(Request(url, method="HEAD"), timeout=pinned.TIMEOUT_S) as answer:  # noqa: S310 (our own list)
        return int(answer.headers["Content-Length"])


def _same_size(found: int, row: Input) -> None:
    if found != int(row.size_bytes):
        raise ValueError(f"{found:,} bytes, expected {int(row.size_bytes):,}")


def _sizes(row: Input) -> dict[str, int]:
    """The size of each file of a Hub repository, at the commit we read."""
    entries = Hub().list_repo_tree(row.name, recursive=True, repo_type=row.kind, revision=row.pin)
    return {entry.path: entry.size for entry in entries if hasattr(entry, "size")}  # a folder has none


def _repository(row: Input) -> None:
    """Raise when the Hub no longer has the commit, or when the files we read are not all there."""
    sizes = _sizes(row)
    _same_size(sum(sizes.get(name, 0) for name in row.files.split() or sizes), row)


def _file(row: Input) -> None:
    """Raise when a file is gone or has changed."""
    if int(row.size_bytes) > LARGE:
        _same_size(_size(row.name), row)
        return
    with tempfile.TemporaryDirectory() as folder:
        pinned.fetch(row.name, row.pin, Path(folder))


def _script(row: Input) -> None:
    """Raise when a script is gone or has changed: its pin is in base 64, as a web page writes it."""
    algorithm, _, value = row.pin.partition("-")
    _file(row._replace(pin=f"{algorithm}:{base64.b64decode(value).hex()}"))


def _folder(row: Input) -> None:
    """Raise when a file of a public S3 folder is gone or has changed."""
    bucket, _, prefix = row.name.removeprefix("https://").partition("/")
    pinned.objects(f"https://{bucket}", prefix, row.pin)


def _service(row: Input) -> None:
    """Raise when a service does not answer."""
    pinned.read(row.name)


CHECKS: dict[str, Callable[[Input], None]] = {
    "model": _repository, "dataset": _repository, "file": _file,
    "folder": _folder, "script": _script, "service": _service,
}  # fmt: skip


def _problem(row: Input) -> str:
    """Why ``row`` can no longer be read as it was, or nothing."""
    try:
        retry.retry(lambda: CHECKS[row.kind](row), attempts=4, first_s=20)
    except Exception as error:  # noqa: BLE001 (any failure is a line of the report, and the others still run)
        held = f"Our copy: {row.copy}." if row.copy else "We have no copy."
        version = f"{row.pin or 'no version'}, licence {row.licence}"
        return f"- {row.name} ({version}), read by {row.used_by}: {error}. {held}"
    return ""


def changes(inputs: list[Input]) -> list[str]:
    """The inputs that are gone or have changed, as lines of the report."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        return [problem for problem in pool.map(_problem, inputs) if problem]


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.inputs ROOT [--online]``."""
    root = Path(argv[0])
    if "--online" in argv:
        inputs = read(root)
        problems = changes(inputs)
        print("\n".join([f"## Inputs: {len(problems)} gone or changed of {len(inputs)}", "", *problems]))  # noqa: T201
    else:
        problems = disagreements(root)
        print("\n".join(problems or [f"{LIST} and the code agree"]))  # noqa: T201
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
