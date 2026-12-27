"""Files from outside the Hub that a step reads, each pinned by its address and its checksum.

`fetch` downloads a file once into a folder and checks it: a file that changed upstream is refused, so a rerun
reads exactly the bytes the published tables were made from. `objects` does the same for a whole folder of a
public S3 bucket, too large to download: it checks the list of its files, each with its size and the checksum
the bucket gives it.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from pampa_common import made_by, retry

if TYPE_CHECKING:
    from collections.abc import Iterator

TIMEOUT_S = 120
CHUNK = 1 << 20
# One server's own listing, in one fixed form, and the check of the checksums fails if it changes.
# ast-grep-ignore: no-markup-by-regex
_OBJECT = re.compile(r"<Key>([^<]+)</Key>.*?<ETag>&quot;([^&]+)&quot;</ETag>.*?<Size>(\d+)</Size>", re.DOTALL)
# The same listing.
# ast-grep-ignore: no-markup-by-regex
_NEXT_PAGE = re.compile(r"<NextContinuationToken>([^<]+)<")


def _get(url: str, path: Path) -> None:
    """Download `url` to `path`."""
    # `fetch` gives a file of its own, and renames it once its checksum is right.
    # ast-grep-ignore: whole-files
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response, path.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out, CHUNK)


def read(url: str) -> str:
    """The text at `url`."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:  # noqa: S310
        return str(response.read().decode())


def checksum(path: Path, algorithm: str = "sha256") -> str:
    """The checksum of the file at `path`, in hexadecimal."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as file:
        for block in iter(lambda: file.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, url: str, expected: str) -> None:
    """Delete the file of `url` at `path` and raise ValueError when its checksum is not `expected`."""
    algorithm, _, value = expected.rpartition(":")
    found = checksum(path, algorithm or "sha256")
    if found != value:
        path.unlink()
        msg = f"{url}: checksum {found}, expected {expected}"
        raise ValueError(msg)


def fetch(url: str, expected: str, folder: Path) -> Path:
    """The file of `url` in `folder`, downloaded once; raise ValueError if its checksum is not `expected`.

    `expected` is a SHA-256, or `md5:` and the MD5 that the file's host publishes. Each download has a folder
    of its own until it is checked, so two jobs of one machine can fetch the same file at the same moment.
    """
    path = folder / url.rsplit("/", 1)[1]
    made_by.note(url, expected, sep="#")
    if path.exists():
        _check(path, url, expected)
        return path
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as own:
        partial = Path(own) / path.name
        retry.retry(lambda: _get(url, partial))
        _check(partial, url, expected)
        partial.replace(path)
    return path


def _pages(bucket: str, prefix: str) -> Iterator[str]:
    """The answers that list the files under `prefix` of `bucket`, 1,000 files in each."""
    query = {"list-type": "2", "prefix": prefix}
    while True:
        url = f"{bucket}/?{urllib.parse.urlencode(query)}"
        page = retry.retry(lambda url=url: read(url))
        yield page
        following = _NEXT_PAGE.search(page)
        if not following:
            return
        query["continuation-token"] = following[1]


def objects(bucket: str, prefix: str, sha256: str) -> list[str]:
    """The name of every file under `prefix` of the public S3 `bucket`; raise ValueError if one changed.

    `sha256` is the SHA-256 of the list itself: one line per file, with its name, checksum (ETag) and size.
    """
    listing = [file for page in _pages(bucket, prefix) for file in _OBJECT.findall(page)]
    lines = "\n".join(map(" ".join, listing)) + "\n"
    found = hashlib.sha256(lines.encode()).hexdigest()
    if found != sha256:
        msg = f"{bucket}/{prefix}: SHA-256 {found} of its list of files, expected {sha256}"
        raise ValueError(msg)
    made_by.note(f"{bucket}/{prefix}", sha256, sep="#")
    return [name for name, _, _ in listing]
