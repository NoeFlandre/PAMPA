"""An in-memory dataset repo that behaves like the Hub for the calls this package makes. No network."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pampa_common import countries
from pampa_common.hub import CommitOperationAdd, CommitOperationDelete

from pampa_photos.hub import REPO

# One square country, Testland, on [0, 10] x [0, 10]: tests place their photos without downloading borders.
TESTLAND = countries.borders_from(
    [
        {
            "properties": {"ADMIN": "Testland", "CONTINENT": "Europe"},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
        }
    ]
)


class FakeHub:
    """Files of `repo` live under `root`, so reads, writes, deletes and listings behave like the real repo.

    The same object stands in for both values of `hub.connect` (`HubApi` and `HubFs`).
    """

    def __init__(self, root: Path, files: dict[str, Path] | None = None, repo: str = REPO) -> None:
        self.root = root
        self.repo = repo
        self.uploads: list[tuple[str, str | None]] = []
        self.deletes: list[str] = []
        self.revisions: list[str | None] = []
        for repo_path, local in (files or {}).items():
            self._store(repo_path, local.read_bytes())

    def _store(self, repo_path: str, data: bytes) -> None:
        target = self.root / repo_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def _local(self, path: str) -> Path:
        """The local file of a repo path. The fake keeps one revision: a path at another (repo@rev) reads
        the same file, and the revision is recorded."""
        revision = re.match(rf"datasets/{re.escape(self.repo)}@([^/]+)/", path)
        if revision:
            self.revisions.append(revision.group(1))
            path = path.replace(f"@{revision.group(1)}/", "/", 1)
        prefix = f"datasets/{self.repo}/"
        assert path.startswith(prefix), path
        return self.root / path.removeprefix(prefix)

    def list_repo_tree(
        self,
        repo_id: str,
        *,
        path_in_repo: str | None = None,
        recursive: bool = False,
        repo_type: str | None = None,
        revision: str | None = None,
    ) -> list[SimpleNamespace]:
        """The files under `path_in_repo` (or all of them), as the Hub's tree entries with a path and a size.

        Every revision is the one tree of this fake."""
        under = f"{path_in_repo}/" if path_in_repo else ""
        return [
            SimpleNamespace(
                path=p,
                blob_id=hashlib.sha256((self.root / p).read_bytes()).hexdigest(),
                size=(self.root / p).stat().st_size,
            )
            for p in self.list_repo_files(repo_id, repo_type=repo_type)
            if p.startswith(under)
        ]

    def list_repo_files(self, repo_id: str, *, repo_type: str | None = None) -> list[str]:
        assert (repo_id, repo_type) == (self.repo, "dataset")
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())

    def create_commit(
        self,
        repo_id: str,
        operations: list[Any],
        *,
        commit_message: str,
        repo_type: str | None = None,
    ) -> None:
        """Apply the operations as one commit: every add and delete, or none if one fails."""
        assert (repo_id, repo_type) == (self.repo, "dataset")
        for op in operations:
            if isinstance(op, CommitOperationDelete) and not (self.root / op.path_in_repo).is_file():
                raise FileNotFoundError(op.path_in_repo)
        for op in operations:
            self._apply(op, commit_message)

    def _apply(self, op: Any, commit_message: str) -> None:
        """One operation of a commit: an add or a delete."""
        if isinstance(op, CommitOperationAdd):
            self._store(op.path_in_repo, Path(op.path_or_fileobj).read_bytes())
            self.uploads.append((op.path_in_repo, commit_message))
        else:
            (self.root / op.path_in_repo).unlink()
            self.deletes.append(op.path_in_repo)

    def open(self, path: str, mode: str = "rb") -> Any:
        return self._local(path).open(mode)

    def info(self, path: str) -> dict[str, Any]:
        return {"size": self._local(path).stat().st_size}
