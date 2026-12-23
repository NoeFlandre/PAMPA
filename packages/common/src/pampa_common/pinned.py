"""Files from outside the Hub that a step reads, each pinned by its URL and SHA-256.

`fetch` downloads a file once into a folder and checks its SHA-256: a file that changed upstream is refused,
so a rerun reads exactly the bytes the published tables were made from.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from typing import TYPE_CHECKING

from pampa_common import retry
from pampa_common.files import replacing

if TYPE_CHECKING:
    from pathlib import Path

TIMEOUT_S = 120
CHUNK = 1 << 20


def _get(url: str, path: Path) -> None:  # pragma: no cover
    """Download `url` to `path`."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response, path.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out, CHUNK)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, sha256: str, folder: Path) -> Path:
    """The file of `url` in `folder`, downloaded once; raise ValueError if its SHA-256 is not `sha256`."""
    path = folder / url.rsplit("/", 1)[1]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with replacing(path) as partial:
            retry.retry(lambda: _get(url, partial))
    found = _sha256(path)
    if found != sha256:
        path.unlink()
        msg = f"{url}: SHA-256 {found}, expected {sha256}"
        raise ValueError(msg)
    return path
