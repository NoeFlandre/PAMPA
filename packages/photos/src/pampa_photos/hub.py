"""Reads and writes on the dataset repo, through the one door to the Hub (`pampa_common.hub`).

Every commit goes to a pull request, for the dataset's owner to merge, and never to main.
Reads ask only for the columns they need. Writes are batched: the Hub allows 128 commits per hour, so every
write goes through `commit`, and `CommitBuffer` groups many files into one commit.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol, cast

import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common import retry
from pampa_common.files import replacing
from pampa_common.hub import CommitOperationAdd, CommitOperationDelete, EntryNotFoundError, Hub, Revision
from pampa_common.log import unattended

from pampa_photos import contracts
from pampa_photos.config import pull_request
from pampa_photos.download import FINAL_STATUSES
from pampa_photos.schema import shard_name, shard_number

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from pathlib import Path

REPO = "NoeFlandre/PAMPA-Photos"
PRIVATE_REPO = "NoeFlandre/PAMPA-Photos-private"  # the images that may not be shared
MAIN = Revision("main")
COMMIT_BYTES = 1_000_000_000
READ_WORKERS = 8
READ_ATTEMPTS = 12
READ_ATTEMPTS_ATTENDED = 3  # at a terminal: a person is told after a minute and a half of waits
READ_FIRST_WAIT_S = 30
READ_BATCH = 8


class HubApi(Protocol):  # pragma: no mutate block (signatures only)
    """The part of `pampa_common.hub.Hub` that lists and commits. Tests pass a fake with the same methods."""

    def list_repo_files(self, repo_id: str, *, repo_type: str = "dataset") -> list[str]:
        """The paths of every file in a repository."""

    def list_repo_tree(
        self,
        repo_id: str,
        *,
        path_in_repo: str | None = None,
        recursive: bool = False,
        repo_type: str = "dataset",
        revision: str | None = None,
    ) -> Iterable[Any]:
        """The files and folders under a path of a repository."""

    def create_commit(
        self,
        repo_id: str,
        operations: list[Any],
        *,
        commit_message: str,
        repo_type: str = "dataset",
    ) -> object:
        """Commit operations to a pull request of a repository."""


class HubFs(Protocol):  # pragma: no mutate block (signatures only)
    """The part of `pampa_common.hub.Hub` that reads inside files."""

    def open(self, path: str, mode: str = "rb") -> BinaryIO:
        """Open a file of the Hub."""

    def info(self, path: str) -> dict[str, Any]:
        """The size and other details of a file of the Hub."""


def download_folders(folders: Sequence[str], local_dir: Path, revision: Revision) -> Path:
    """Download every file under `folders` of the dataset, once (see `download_files`)."""
    return download_files([f"{folder}/*" for folder in folders], local_dir, revision)


def download_files(patterns: Sequence[str], local_dir: Path, revision: Revision) -> Path:
    """Download the files of the dataset at `revision` that match `patterns` into `local_dir`; return it.

    Read the files from `local_dir` afterwards: a step that reads a whole folder makes one request per file
    once, instead of a GET per read that a slow answer of the Hub can kill.
    """
    return Hub().snapshot(REPO, patterns, revision=revision, dest=local_dir)


def download_file(repo: str, filename: str, local_dir: Path, *, revision: str | None = None) -> Path:
    """Download one file of the dataset repo `repo` (on main or at `revision`) into `local_dir`, once.

    Returns its local path.
    """
    return Hub().download(repo, filename, revision=revision, dest=local_dir)


def connect() -> tuple[Hub, Hub]:
    """What a step lists and commits with, and what it reads files with: the same `Hub`, given twice.

    Its commits go to the pull request of the environment (PHOTOS_PR), else to one of its own.
    """
    pull = pull_request()
    hub = Hub({REPO: pull} if pull else None)
    return hub, hub


def head() -> Revision:
    """What a step reads: the pull request of the environment (PHOTOS_PR), else main."""
    return Revision(pull_request() or MAIN)


def open_pull_request(title: str) -> str:
    """Open an empty pull request on the dataset, for jobs that share it; returns its ``refs/pr/N``."""
    return Hub().open_pull_request(REPO, title)


def _operations(adds: list[tuple[Path, str]], deletes: list[str]) -> list[Any]:
    """The commit operations for local files to add and repo files to delete."""
    operations: list[Any] = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(f)) for f, p in adds]
    return operations + [CommitOperationDelete(path_in_repo=p) for p in deletes]


def commit(
    api: HubApi,
    adds: list[tuple[Path, str]],
    deletes: list[str],
    message: str,
    *,
    repo: str = REPO,
) -> None:
    """Add local files and delete files of `repo` in one atomic commit; nothing is sent when both are empty.

    Every Parquet file added must keep its data contract (``contracts.enforce``), or nothing is sent. Only the
    private repo may hold the images of photos whose license does not allow sharing them.
    """
    contracts.enforce((local for local, _ in adds), shared=repo != PRIVATE_REPO)
    if operations := _operations(adds, deletes):
        api.create_commit(repo, operations, commit_message=message, repo_type="dataset")


class CommitBuffer:
    """Stage local files and send them in batches of about `limit` bytes.

    With `keep_local` the files stay on disk after their commit (the card reads the index parts from disk).
    """

    def __init__(
        self,
        api: HubApi,
        message: str,
        *,
        limit: int = COMMIT_BYTES,
        keep_local: bool = False,
        repo: str = REPO,
    ) -> None:
        self._api = api
        self._repo = repo
        self._message = message
        self._limit = limit
        self._keep_local = keep_local
        self._staged: list[tuple[Path, str]] = []
        self._size = 0

    def add(self, local: Path, repo_path: str) -> None:
        """Stage a file, and commit once the staged files reach the size limit."""
        self._staged.append((local, repo_path))
        self._size += local.stat().st_size
        if self._size >= self._limit:
            self.flush()

    def flush(self) -> None:
        """Commit the staged files, if any."""
        if not self._staged:
            return
        commit(self._api, self._staged, [], self._message, repo=self._repo)
        if not self._keep_local:
            for local, _ in self._staged:
                local.unlink()
        self._staged, self._size = [], 0


def _entries(api: HubApi, prefix: str, repo: str) -> list[Any]:
    """The entries under the folder of `prefix` whose path starts with it (none if the folder is missing).

    Only that folder is listed: a listing of the whole repo costs one Hub API request per page of entries,
    every time, and many jobs list at once.
    """
    folder = prefix.rsplit("/", 1)[0] if "/" in prefix else None
    try:
        entries = api.list_repo_tree(repo, path_in_repo=folder, recursive=True, repo_type="dataset")
        return [e for e in entries if e.path.startswith(prefix)]
    except EntryNotFoundError:
        return []


def list_files(api: HubApi, prefix: str, repo: str = REPO) -> list[str]:
    """Parquet files of the dataset repo (or of `repo`) under `prefix`."""
    return sorted(e.path for e in _entries(api, prefix, repo) if e.path.endswith(".parquet"))


def list_shards(api: HubApi, source: str | None = None) -> list[str]:
    """Repo paths of the shards of one source, or of every source when source is None."""
    return list_files(api, "data/" if source is None else f"data/{source}/")


def repo_path(source: str, number: int) -> str:
    """Repo path of the shard `number` of a source."""
    return f"data/{source}/{shard_name(number)}"


def next_shard_number(paths: list[str]) -> int:
    """First shard number not used yet, so a new file never overwrites a shard."""
    return max((shard_number(p) for p in paths), default=-1) + 1


def write_parquet(table: pa.Table, path: Path) -> Path:
    """Write `table` as a zstd Parquet file at `path`, creating its folder first. Returns `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with replacing(path) as part:
        pq.write_table(table, part, compression="zstd")
    return path


def stage(table: pa.Table, work: Path, folder: str, name: str) -> Path:
    """Write `table` as a zstd Parquet file under work/folder, ready to commit. Returns the file."""
    return write_parquet(table, work / folder / name)


def read_columns(
    fs: HubFs, path: str, columns: list[str] | None, revision: Revision | None = None, repo: str = REPO
) -> pa.Table:
    """Read some columns (None: all) of a Parquet file of `repo`, at `revision` (a commit, a tag) if given."""
    with open_file(fs, path, repo, revision) as handle:
        return pq.read_table(handle, columns=columns)


def read_each(
    fs: HubFs,
    paths: list[str],
    columns: list[str] | None = None,
    workers: int = READ_WORKERS,
    revision: Revision | None = None,
) -> list[pa.Table]:
    """Read many files at once, in the order of `paths`: only `columns` of each, or whole files when None.

    Use it for small reads. For whole files, pass a few paths at a time: each table is held in memory.
    Every read is at `revision` (a commit, a tag) if given.
    """

    def read(path: str) -> pa.Table:
        return read_columns(fs, path, columns, revision)

    return each(paths, read, workers)


def each[T](paths: list[str], one: Callable[[str], T], workers: int = READ_WORKERS) -> list[T]:
    """`one` of every path at once, in the order of `paths`, each with the retries of a read.

    `one` may read several files of the Hub for its path: a rate limit, a server error, a dropped connection
    or a timeout (`retry.transient`) on any of them runs it again.
    """

    def read(path: str) -> T:
        attempts = READ_ATTEMPTS if unattended() else READ_ATTEMPTS_ATTENDED
        return retry.retry(lambda: one(path), attempts=attempts, first_s=READ_FIRST_WAIT_S)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(read, paths))


def open_file(fs: HubFs, path: str, repo: str = REPO, revision: Revision | None = None) -> BinaryIO:
    """Open a file of the dataset repo (or of `repo`), at `revision` (a commit, a tag) if given."""
    at = f"{repo}@{revision}" if revision else repo
    return fs.open(f"datasets/{at}/{path}", "rb")


def read_table(fs: HubFs, path: str, repo: str = REPO) -> pa.Table:
    """Read a whole Parquet file of the dataset repo (or of `repo`), metadata included."""
    return read_columns(fs, path, None, repo=repo)


def fetch_bytes(path: str, *, revision: Revision = MAIN) -> bytes:
    """A whole file of the dataset in one request, where the file system makes one more for its size."""
    return Hub().read(REPO, path, revision=revision)


def file_size(fs: HubFs, path: str) -> int:
    """Size in bytes of a file on the Hub."""
    return int(fs.info(f"datasets/{REPO}/{path}")["size"])


def keyed_statuses(table: pa.Table) -> Iterator[tuple[tuple[str, str], str]]:
    """Each row's `(platform, photo_id)` key with its `status`."""
    columns = (table[name].to_pylist() for name in ("platform", "photo_id", "status"))
    for platform, photo_id, status in zip(*columns, strict=True):
        keyed = ((platform, photo_id), status)
        yield cast("tuple[tuple[str, str], str]", keyed)  # pragma: no mutate (types only)


def stored_photos(api: HubApi, fs: HubFs, source: str) -> tuple[set[tuple[str, str]], list[str]]:
    """Photos not to fetch again for one source: stored with status ok, or refused for good (403, 404, 410).

    Also returns the shard paths found.
    """
    paths = list_shards(api, source)
    done: set[tuple[str, str]] = set()
    for table in read_each(fs, paths, ["platform", "photo_id", "status"]):
        done.update(
            key for key, status in keyed_statuses(table) if status == "ok" or status in FINAL_STATUSES
        )
    return done, paths
