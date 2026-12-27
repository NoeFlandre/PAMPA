"""The fake Hugging Face Hub: repositories, pull requests and buckets as files under one folder.

`install` puts it behind the real `huggingface_hub`: the calls the jobs make keep their real signature and
their real client-side checks, and only what would go over the network is answered here. It keeps the
project's rule on writes: a commit goes to a pull request, and one to main is refused. Every write is counted
for its job, so that a test can kill the job after any of them (`Cluster.run`).
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import shutil
import signal
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, BinaryIO

import polars as pl
from cluster import TOKEN, Cluster

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
    from datetime import tzinfo

Files = dict[str, str]  # path in the repository -> SHA-256 of its content
MAIN = "main"
TYPES = {None: "models", "model": "models", "dataset": "datasets", "space": "spaces"}


class RefusedError(RuntimeError):
    """The Hub refuses the call. It is not a transient failure: a job must not try again."""


class FakeHub:
    """The Hub kept under `root`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._tables: dict[str, str] = {}  # what `_rows` has found

    @classmethod
    def of(cls, cluster: Cluster) -> FakeHub:
        """The Hub that goes with a cluster."""
        return cls(cluster.root / "hub")

    @contextmanager
    def _locked(self) -> Generator[None]:
        with (self.root / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    # --- Repositories ------------------------------------------------------------------------------------

    def _repo(self, repo: str, kind: str | None) -> Path:
        return self.root / TYPES[kind] / repo

    def _refs(self, repo: str, kind: str | None) -> dict[str, str]:
        path = self._repo(repo, kind) / "refs.json"
        if not path.exists():
            raise RefusedError(f"404: no {kind or 'model'} repository {repo}")
        return json.loads(path.read_text())

    def _set_ref(self, repo: str, kind: str | None, ref: str, sha: str) -> None:
        folder = self._repo(repo, kind)
        folder.mkdir(parents=True, exist_ok=True)
        refs = self._refs(repo, kind) if (folder / "refs.json").exists() else {}
        (folder / "refs.json").write_text(json.dumps(refs | {ref: sha}))

    def _store(self, content: bytes) -> str:
        sha = hashlib.sha256(content).hexdigest()
        blob = self.root / "blobs" / sha
        blob.parent.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            blob.write_bytes(content)
        return sha

    def _write_commit(self, repo: str, kind: str | None, parent: str, files: Files, message: str) -> str:
        text = json.dumps({"parent": parent, "message": message, "files": files}, sort_keys=True)
        sha = hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()
        path = self._repo(repo, kind) / "commits" / f"{sha}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return sha

    def publish(
        self,
        repo: str,
        files: Mapping[str, bytes | Path],
        kind: str | None = "dataset",
        tags: Sequence[str] = (),
    ) -> str:
        """What the test starts from: a repository with `files` on main, and `tags` on that commit."""
        stored = {name: self._store(_content(file)) for name, file in files.items()}
        sha = self._write_commit(repo, kind, "", stored, "Published")
        for ref in (MAIN, *tags):
            self._set_ref(repo, kind, ref, sha)
        return sha

    def set_main(self, repo: str, sha: str, kind: str | None = "dataset") -> None:
        """Put main back on a commit, after `publish` made an older release."""
        self._set_ref(repo, kind, MAIN, sha)

    def sha(self, repo: str, kind: str | None = "dataset", revision: str | None = None) -> str:
        """The commit a branch, a tag, a pull request or a commit names."""
        revision = revision or MAIN
        if (self._repo(repo, kind) / "commits" / f"{revision}.json").exists():
            return revision
        refs = self._refs(repo, kind)
        if revision not in refs:
            raise RefusedError(f"404: no revision {revision} in {repo}")
        return refs[revision]

    def _commit(self, repo: str, kind: str | None, revision: str | None) -> dict[str, Any]:
        path = self._repo(repo, kind) / "commits" / f"{self.sha(repo, kind, revision)}.json"
        return json.loads(path.read_text())

    def files(self, repo: str, revision: str | None = None, kind: str | None = "dataset") -> Files:
        """The files of a repository at a revision: path -> SHA-256."""
        return self._commit(repo, kind, revision)["files"]

    def read(self, repo: str, path: str, revision: str | None = None, kind: str | None = "dataset") -> bytes:
        """The content of one file of a repository."""
        files = self.files(repo, revision, kind)
        if path not in files:
            raise RefusedError(f"404: no {path} in {repo} at {revision or MAIN}")
        return (self.root / "blobs" / files[path]).read_bytes()

    def messages(self, repo: str, revision: str, kind: str | None = "dataset") -> list[str]:
        """The commit messages of a pull request, the oldest first, without what main held before."""
        found, sha = [], self.sha(repo, kind, revision)
        while commit := self._commit(repo, kind, sha):
            if not commit["parent"]:
                break
            found.append(commit["message"])
            sha = commit["parent"]
        return found[::-1]

    def pull_requests(self, repo: str, kind: str | None = "dataset") -> list[str]:
        """The pull requests of a repository, `refs/pr/1` first."""
        refs = [ref for ref in self._refs(repo, kind) if ref.startswith("refs/pr/")]
        return sorted(refs, key=lambda ref: int(ref.rpartition("/")[2]))

    def open_pull_request(self, repo: str, kind: str | None = "dataset") -> int:
        """Open a pull request at main's commit, and return its number."""
        number = len(self.pull_requests(repo, kind)) + 1
        self._set_ref(repo, kind, f"refs/pr/{number}", self.sha(repo, kind))
        return number

    def merge(self, repo: str, number: int, kind: str | None = "dataset") -> None:
        """What only the owner does: make pull request `number` the new main."""
        self._set_ref(repo, kind, MAIN, self.sha(repo, kind, f"refs/pr/{number}"))

    def commit(
        self, repo: str, kind: str | None, revision: str | None, operations: Iterable[Any], message: str
    ) -> str:
        """Add, copy and delete files in one commit of a pull request, and return its SHA."""
        revision = revision or MAIN
        if not revision.startswith("refs/pr/"):
            raise RefusedError(f"a job may not commit to {revision} of {repo}: only to a pull request")
        files = self.files(repo, revision, kind)
        new = self._after(files, operations)
        parent = self.sha(repo, kind, revision)
        if new == files:  # the real client sends no empty commit
            return parent
        sha = self._write_commit(repo, kind, parent, new, message)
        self._set_ref(repo, kind, revision, sha)
        return sha

    def _after(self, files: dict[str, str], operations: Iterable[Any]) -> dict[str, str]:
        """The files of a repository once a commit's operations are done."""
        new = dict(files)
        for operation in operations:
            match type(operation).__name__:
                case "CommitOperationAdd":
                    new[operation.path_in_repo] = self._store(_content(operation.path_or_fileobj))
                case "CommitOperationCopy":
                    new[operation.path_in_repo] = _known(files, operation.src_path_in_repo)
                case _:
                    _known(files, operation.path_in_repo)
                    new.pop(operation.path_in_repo, None)
        return new

    def _contents(self, repo: str, ref: str, kind: str | None) -> Files:
        """The files of a repository: path -> SHA-256, of the rows alone for a table."""
        files = self.files(repo, ref, kind)
        return {path: self._rows(sha) if path.endswith(".parquet") else sha for path, sha in files.items()}

    def _rows(self, sha: str) -> str:
        """The SHA-256 of the rows of a stored table, whatever its footer says."""
        if sha not in self._tables:
            pl.read_parquet(self.root / "blobs" / sha).write_ipc(rows := io.BytesIO())
            self._tables[sha] = hashlib.sha256(rows.getvalue()).hexdigest()
        return self._tables[sha]

    def _changes(self, repo: str, ref: str, kind: str | None) -> list[str]:
        """The messages of the commits of a pull request that change more than the footer of tables."""
        found, sha = [], self.sha(repo, kind, ref)
        while parent := (commit := self._commit(repo, kind, sha))["parent"]:
            if self._contents(repo, sha, kind) != self._contents(repo, parent, kind):
                found.append(commit["message"])
            sha = parent
        return found[::-1]

    def state(self) -> dict[str, dict[str, Any]]:
        """All it holds, to compare two runs: pull requests (files, commits) and buckets (files).

        A result that names the job's own time or node differs from one run to the next, so the files of the
        buckets count by their paths. A table counts by its rows: its footer names the commit of the pull
        request that the job has read, which an interrupted run has moved. So a job that starts again once
        all is sent may send the same rows with a newer footer: that commit does not count.
        """
        pulls: dict[str, Any] = {}
        for refs in self.root.glob("*/*/*/refs.json"):
            kind, repo = refs.relative_to(self.root).parts[0], "/".join(refs.parent.parts[-2:])
            key = next(name for name, folder in TYPES.items() if folder == kind)
            for ref in self.pull_requests(repo, key):
                pulls[f"{repo} {ref}"] = (self._contents(repo, ref, key), self._changes(repo, ref, key))
        folders = [path for path in self.root.glob("buckets/*/*") if path.is_dir()]
        names = ["/".join(path.parts[-2:]) for path in folders]
        return {"pull requests": pulls, "buckets": {name: self.bucket_files(name) for name in names}}

    # --- Buckets -----------------------------------------------------------------------------------------

    def bucket(self, name: str) -> Path:
        """The folder that holds the files of a bucket."""
        return self.root / "buckets" / name

    def bucket_files(self, name: str, prefix: str = "") -> list[str]:
        """The paths of a bucket that start with `prefix`."""
        folder = self.bucket(name)
        if not folder.is_dir():
            raise RefusedError(f"404: no bucket {name}")
        paths = (path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
        return sorted(path for path in paths if path.startswith(prefix))


def _known(files: Files, path: str) -> str:
    if path not in files:
        raise RefusedError(f"404: the commit names {path}, which the repository does not hold")
    return files[path]


def _content(file: Any) -> bytes:
    if isinstance(file, bytes):
        return file
    if hasattr(file, "read"):
        return file.read()
    return Path(file).read_bytes()


# --- Behind the real client ---------------------------------------------------------------------------------


def _count_write() -> None:
    """Count a write that has landed, and die if the test kills the job here."""
    number = os.environ.get("OAR_JOB_ID", "none")
    counter = Cluster.current().root / f"writes-{number}"
    with counter.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(".")
        stream.flush()
        done = stream.tell()
    if done == int(os.environ.get("REHEARSAL_KILL_AFTER", "-1")):
        os.killpg(os.getpgrp(), signal.SIGKILL)


def _allowed(token: object) -> None:
    if (token or os.environ.get("HF_TOKEN")) != TOKEN:
        raise RefusedError("401: a write or a private read without the Hub token")


def _info(oid: str, repo: str, kind: str | None, pull: str | None) -> Any:
    from huggingface_hub.hf_api import CommitInfo

    page = f"https://huggingface.co/{'' if kind in (None, 'model') else TYPES[kind] + '/'}{repo}"
    number = pull.rpartition("/")[2] if pull else None
    return CommitInfo(
        commit_url=f"{page}/commit/{oid}",
        commit_message="",
        commit_description="",
        oid=oid,
        pr_url=f"{page}/discussions/{number}" if number else None,
    )


class _Api:
    """The methods of `huggingface_hub.HfApi` the jobs call, answered by the fake Hub of the cluster."""

    token: Any

    def create_repo(
        self, repo_id: str, *, repo_type: str | None = None, exist_ok: bool = False, **_: Any
    ) -> Any:
        from huggingface_hub import RepoUrl

        hub = _hub()
        _allowed(self.token)
        if (hub._repo(repo_id, repo_type) / "refs.json").exists():  # noqa: SLF001 (this module's own class)
            if not exist_ok:
                raise RefusedError(f"409: {repo_id} exists")
        else:
            hub.publish(repo_id, {}, repo_type)
            _count_write()
        folder = "" if repo_type in (None, "model") else f"{TYPES[repo_type]}/"
        return RepoUrl(f"https://huggingface.co/{folder}{repo_id}")

    def create_commit(
        self,
        repo_id: str,
        operations: Iterable[Any],
        *,
        commit_message: str,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        parent_commit: str | None = None,
        **_: Any,
    ) -> Any:
        from huggingface_hub.errors import HfHubHTTPError

        hub = _hub()
        _allowed(self.token)
        opened = None
        with hub._locked():  # noqa: SLF001
            if parent_commit and parent_commit != hub.sha(repo_id, repo_type, revision):
                raise _refusal(HfHubHTTPError, 412, f"{repo_id} moved since {parent_commit}")
            if create_pr:
                revision = opened = f"refs/pr/{hub.open_pull_request(repo_id, repo_type)}"
            oid = hub.commit(repo_id, repo_type, revision, operations, commit_message)
        _count_write()
        return _info(oid, repo_id, repo_type, opened)

    def create_pull_request(self, repo_id: str, title: str, *, repo_type: str | None = None, **_: Any) -> Any:
        hub = _hub()
        _allowed(self.token)
        with hub._locked():  # noqa: SLF001
            number = hub.open_pull_request(repo_id, repo_type)
        _count_write()
        url = f"https://huggingface.co/{TYPES[repo_type]}/{repo_id}/discussions/{number}"
        return SimpleNamespace(num=number, git_reference=f"refs/pr/{number}", url=url, title=title)

    def get_repo_discussions(self, repo_id: str, *, repo_type: str | None = None, **_: Any) -> list[Any]:
        """The pull requests, the newest first."""
        numbers = range(len(_hub().pull_requests(repo_id, repo_type)), 0, -1)
        return [SimpleNamespace(num=number, title="") for number in numbers]

    def get_discussion_details(
        self, repo_id: str, discussion_num: int, *, repo_type: str | None = None, **_: Any
    ) -> Any:
        """A pull request, always a draft: the fake Hub does not keep whether it was made ready."""
        _hub().sha(repo_id, repo_type, f"refs/pr/{discussion_num}")
        return SimpleNamespace(num=discussion_num, status="draft")

    def change_discussion_status(
        self, repo_id: str, discussion_num: int, new_status: str, *, repo_type: str | None = None, **_: Any
    ) -> None:
        _allowed(self.token)
        _hub().sha(repo_id, repo_type, f"refs/pr/{discussion_num}")
        if new_status != "open":
            raise RefusedError(f"a job may only make a pull request ready, not {new_status}")
        _count_write()

    def get_paths_info(
        self,
        repo_id: str,
        paths: list[str],
        *,
        revision: str | None = None,
        repo_type: str | None = None,
        **_: Any,
    ) -> list[Any]:
        held = _hub().files(repo_id, revision, repo_type)
        return [
            SimpleNamespace(path=path, lfs=SimpleNamespace(sha256=held[path]))
            for path in paths
            if path in held
        ]

    def upload_file(self, *, path_or_fileobj: Any, path_in_repo: str, repo_id: str, **options: Any) -> Any:
        from huggingface_hub import CommitOperationAdd

        options["commit_message"] = options.get("commit_message") or f"Upload {path_in_repo}"
        options.pop("commit_description", None)
        return self.create_commit(repo_id, [CommitOperationAdd(path_in_repo, path_or_fileobj)], **options)

    def upload_folder(
        self,
        *,
        repo_id: str,
        folder_path: str | Path,
        path_in_repo: str | None = None,
        commit_message: str | None = None,
        repo_type: str | None = None,
        revision: str | None = None,
        create_pr: bool | None = None,
        allow_patterns: list[str] | str | None = None,
        ignore_patterns: list[str] | str | None = None,
        delete_patterns: list[str] | str | None = None,
        **_: Any,
    ) -> Any:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        from huggingface_hub.utils import filter_repo_objects

        folder, prefix = Path(folder_path), f"{path_in_repo}/" if path_in_repo else ""
        names = [path.relative_to(folder).as_posix() for path in sorted(folder.rglob("*")) if path.is_file()]
        names = list(
            filter_repo_objects(names, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns)
        )
        operations: list[Any] = [CommitOperationAdd(prefix + name, folder / name) for name in names]
        if delete_patterns is not None:
            held = _hub().files(repo_id, None if create_pr else revision, repo_type)
            inside = [path.removeprefix(prefix) for path in held if path.startswith(prefix)]
            gone = [
                name
                for name in filter_repo_objects(inside, allow_patterns=delete_patterns)
                if name not in names
            ]
            operations += [CommitOperationDelete(prefix + name) for name in gone]
        return self.create_commit(
            repo_id,
            operations,
            commit_message=commit_message or "Upload folder",
            repo_type=repo_type,
            revision=revision,
            create_pr=create_pr,
        )

    def repo_info(
        self, repo_id: str, *, revision: str | None = None, repo_type: str | None = None, **_: Any
    ) -> Any:
        return SimpleNamespace(id=repo_id, sha=_hub().sha(repo_id, repo_type, revision))

    def dataset_info(self, repo_id: str, *, revision: str | None = None, **_: Any) -> Any:
        return SimpleNamespace(id=repo_id, sha=_hub().sha(repo_id, "dataset", revision))

    def list_repo_files(
        self, repo_id: str, *, revision: str | None = None, repo_type: str | None = None, **_: Any
    ) -> list[str]:
        return sorted(_hub().files(repo_id, revision, repo_type))

    def list_repo_tree(
        self,
        repo_id: str,
        path_in_repo: str | None = None,
        *,
        recursive: bool = False,
        revision: str | None = None,
        repo_type: str | None = None,
        **_: Any,
    ) -> list[Any]:
        from huggingface_hub.errors import RemoteEntryNotFoundError

        prefix = f"{path_in_repo.rstrip('/')}/" if path_in_repo else ""
        held = _hub().files(repo_id, revision, repo_type)
        paths = [path for path in sorted(held) if path.startswith(prefix)]
        if prefix and not paths:
            raise _refusal(RemoteEntryNotFoundError, 404, f"no {path_in_repo}")
        blobs = _hub().root / "blobs"
        return [
            SimpleNamespace(
                path=path,
                size=(blobs / held[path]).stat().st_size,
                type="file",
                lfs=SimpleNamespace(sha256=held[path]),
            )
            for path in paths
            if recursive or "/" not in path.removeprefix(prefix)
        ]

    def create_bucket(self, bucket_id: str, *, exist_ok: bool = False, **_: Any) -> None:
        _allowed(self.token)
        _hub().bucket(bucket_id).mkdir(parents=True, exist_ok=exist_ok)

    def delete_bucket(self, bucket_id: str, *, missing_ok: bool = False, **_: Any) -> None:
        _allowed(self.token)
        shutil.rmtree(_hub().bucket(bucket_id), ignore_errors=missing_ok)
        _count_write()

    def list_bucket_tree(self, bucket_id: str, prefix: str | None = None, **_: Any) -> list[Any]:
        _allowed(self.token)
        paths = _hub().bucket_files(bucket_id, prefix or "")
        return [SimpleNamespace(path=path, type="file") for path in paths]

    def batch_bucket_files(
        self, bucket_id: str, *, add: Sequence[Any] = (), delete: Sequence[str] = (), **_: Any
    ) -> None:
        _allowed(self.token)
        hub = _hub()
        hub.bucket_files(bucket_id)
        for source, path in add:
            target = hub.bucket(bucket_id) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            part = hub.root / f"part-{os.getpid()}"
            part.write_bytes(_content(source))
            part.replace(target)
        for path in delete:
            (hub.bucket(bucket_id) / path).unlink()
        _count_write()

    def download_bucket_files(self, bucket_id: str, files: Sequence[tuple[str, Any]], **_: Any) -> None:
        _allowed(self.token)
        for path, local in files:
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_hub().bucket(bucket_id) / path, local)


def _hub() -> FakeHub:
    return FakeHub.of(Cluster.current())


def _refusal(kind: Callable[..., Exception], status: int, message: str) -> Exception:
    """The client's own error for a refused call, which the code catches by its class or its status."""
    response = SimpleNamespace(status_code=status, headers={}, request=None)
    return kind(f"{status}: {message}", response=response)


def _download(
    repo_id: str,
    filename: str,
    *,
    repo_type: str | None = None,
    revision: str | None = None,
    local_dir: str | Path | None = None,
    **_: Any,
) -> str:
    """What `hf_hub_download` does: the file under `local_dir`, else in the cache of $HF_HOME."""
    hub = _hub()
    content = hub.read(repo_id, filename, revision, repo_type)
    cache = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    base = Path(local_dir) if local_dir else cache / repo_id / hub.sha(repo_id, repo_type, revision)
    target = base / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return str(target)


def _snapshot(
    repo_id: str,
    *,
    repo_type: str | None = None,
    revision: str | None = None,
    local_dir: str | Path | None = None,
    allow_patterns: list[str] | str | None = None,
    ignore_patterns: list[str] | str | None = None,
    **_: Any,
) -> str:
    """What `snapshot_download` does: the files that match, under one folder."""
    from huggingface_hub.utils import filter_repo_objects

    cache = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    folder = Path(local_dir) if local_dir else cache / repo_id
    folder.mkdir(parents=True, exist_ok=True)
    held = sorted(_hub().files(repo_id, revision, repo_type))
    for name in filter_repo_objects(held, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns):
        _download(repo_id, name, repo_type=repo_type, revision=revision, local_dir=folder)
    return str(folder)


class _FileSystem:
    """The two calls of `HfFileSystem` the jobs make: `datasets/<repo>[@<revision>]/<path>`, or a bucket's."""

    def __init__(self, **_: Any) -> None:
        self._hub = _hub()

    def _read(self, path: str) -> bytes:
        kind, owner, name, *rest = path.split("/")
        if kind == "buckets":
            return self._hub.bucket(f"{owner}/{name}").joinpath(*rest).read_bytes()
        name, _, revision = name.partition("@")
        if revision == "refs":  # refs/pr/<n>
            revision, rest = "/".join([revision, *rest[:2]]), rest[2:]
        try:
            return self._hub.read(f"{owner}/{name}", "/".join(rest), revision or None, kind.removesuffix("s"))
        except RefusedError as error:
            raise FileNotFoundError(path) from error

    def open(self, path: str, _mode: str = "rb", **_: Any) -> BinaryIO:
        """Open a file for reading."""
        return io.BytesIO(self._read(path))

    def info(self, path: str) -> dict[str, Any]:
        """The size of a file."""
        return {"size": len(self._read(path))}


def _no_downloads(module: Any) -> None:
    """One square country in Europe instead of the borders downloaded from Natural Earth."""
    square = [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]
    testland = {"ADMIN": "Testland", "CONTINENT": "Europe"}
    borders = module.borders_from(
        [{"properties": testland, "geometry": {"type": "Polygon", "coordinates": square}}]
    )
    module.natural_earth = lambda: borders


def _no_land(module: Any) -> None:
    """Maps draw no land: the world's land cells take 20 seconds a map."""
    module._land_rings = lambda _resolution: []  # noqa: SLF001


def _web(module: Any) -> None:
    """Downloads come from the test's own files (`Cluster.serve`)."""

    def get(url: str, path: Path) -> None:
        shutil.copyfile(Cluster.current().serve(url.rpartition("/")[2]), path)

    module._get = get  # noqa: SLF001


def _local_tiles(module: Any) -> None:
    """The land-cover map is made of the tiles the test wrote (`Cluster.serve`)."""
    web = Cluster.current().serve("")
    module.tile_keys = lambda: sorted(path.name for path in web.glob("*_Map.tif"))
    module.tile_url = lambda key: str(web / key)


def _fake_dates(module: Any) -> None:
    """The dates it reads move with the fake clock, as `time.time` does."""

    class Date(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Date:
            return cls.fromtimestamp(time.time(), tz)

    module.datetime = Date


def _from_noon(module: Any) -> None:
    """The dispatcher's clock starts at noon: in the hour before 09:00 or 19:00 it submits no one-hour job."""
    noon = datetime.now(module.PARIS).replace(hour=12, minute=0)
    module.paris_now = lambda: noon + timedelta(seconds=Cluster.current().ahead())


def _patch_api(api: type) -> None:
    for name, method in vars(_Api).items():
        if not name.startswith("_") and callable(method):
            setattr(api, name, method)


PATCHES: dict[str, Callable[[Any], None]] = {
    "huggingface_hub.hf_api": lambda module: _patch_api(module.HfApi),
    "huggingface_hub.file_download": lambda module: setattr(module, "hf_hub_download", _download),
    "huggingface_hub._snapshot_download": lambda module: setattr(module, "snapshot_download", _snapshot),
    "huggingface_hub.hf_file_system": lambda module: setattr(module, "HfFileSystem", _FileSystem),
    "pampa_common.countries": _no_downloads,
    "pampa_common.dispatch.policy": _from_noon,
    "pampa_common.pinned": _web,
    "pampa_common.worldmap": _no_land,
    "pampa_assessment.worldcover": _local_tiles,
    "pampa_photos.g5k.dispatch": _fake_dates,
}
