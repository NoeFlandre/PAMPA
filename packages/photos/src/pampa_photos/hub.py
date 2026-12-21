"""Reads and writes on the dataset repo.

Reads ask only for the columns they need. Writes are batched: the Hub allows 128 commits per hour, so every
write goes through `commit`, and `CommitBuffer` groups many files into one commit.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NewType, Protocol, cast

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    HfFileSystem,
    constants,
    hf_hub_download,
    hf_hub_url,
    snapshot_download,
)
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.utils import build_hf_headers, get_session, hf_raise_for_status
from pampa_common import retry

from pampa_photos import contracts
from pampa_photos.config import hf_token
from pampa_photos.download import FINAL_STATUSES
from pampa_photos.schema import shard_name, shard_number

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

REPO = "NoeFlandre/PAMPA-Photos"
PRIVATE_REPO = "NoeFlandre/PAMPA-Photos-private"  # the images that may not be shared
# A commit or a tag of the dataset repo: a step that reads a pinned revision says so in its types.
Revision = NewType("Revision", str)
MAIN = Revision("main")
COMMIT_BYTES = 1_000_000_000
COMMIT_ATTEMPTS = 24
COMMIT_FIRST_WAIT_S = 60
READ_WORKERS = 8
READ_ATTEMPTS = 12
READ_FIRST_WAIT_S = 30
# The Hub limits the resolver to 12,000 requests per 5 minutes for the whole account, shared by every job.
# One process stays under half of that, so the other jobs keep room.
READ_PER_SECOND = 20.0
READ_BATCH = 8
DOWNLOAD_ATTEMPTS = 10
DOWNLOAD_FIRST_WAIT_S = 2


class HubApi(Protocol):  # pragma: no mutate block (signatures only)
    """The part of huggingface_hub.HfApi this package uses. Tests pass a fake with the same methods."""

    def list_repo_files(self, repo_id: str, *, repo_type: str | None = None) -> list[str]:
        """The paths of every file in a repository."""

    def list_repo_tree(
        self,
        repo_id: str,
        *,
        path_in_repo: str | None = None,
        recursive: bool = False,
        repo_type: str | None = None,
        revision: str | None = None,
    ) -> Iterable[Any]:
        """The files and folders under a path of a repository."""

    def create_commit(
        self,
        repo_id: str,
        operations: list[Any],
        *,
        commit_message: str,
        repo_type: str | None = None,
        revision: str | None = None,
    ) -> object:
        """Commit operations to a repository."""


class HubFs(Protocol):  # pragma: no mutate block (signatures only)
    """The part of huggingface_hub.HfFileSystem this package uses."""

    def open(self, path: str, mode: str = "rb") -> BinaryIO:
        """Open a file of the Hub."""

    def info(self, path: str) -> dict[str, Any]:
        """The size and other details of a file of the Hub."""


def _rate_limited(error: BaseException) -> bool:
    """True for the Hub's 429 Too Many Requests (too many commits in the hour)."""
    return retry.status(error) == HTTPStatus.TOO_MANY_REQUESTS


def download_folders(
    folders: Sequence[str],
    local_dir: Path,
    revision: Revision,
    *,
    attempts: int = DOWNLOAD_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download every file under `folders` of the dataset at `revision` into `local_dir`, once; return it.

    Read the files from `local_dir` afterwards: a step that reads a whole folder makes one request per file
    once, instead of a GET per read that a slow answer of the Hub can kill. A failed download backs off and
    runs again (see `pampa_common.retry`), which skips the files already there.
    """

    def download() -> Path:
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=revision,
            local_dir=local_dir,
            allow_patterns=[f"{folder}/*" for folder in folders],
            max_workers=READ_WORKERS,
            token=hf_token(),
        )
        return local_dir

    return retry.retry(download, attempts=attempts, first_s=DOWNLOAD_FIRST_WAIT_S, sleep=sleep)


def download_file(
    repo: str,
    filename: str,
    local_dir: Path,
    *,
    revision: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download one file of the dataset repo `repo` (on main or at `revision`) into `local_dir`, once.

    Returns its local path.
    """

    def download() -> Path:
        return Path(
            hf_hub_download(
                repo, filename, repo_type="dataset", revision=revision, local_dir=local_dir, token=hf_token()
            )
        )

    return retry.retry(download, attempts=DOWNLOAD_ATTEMPTS, first_s=DOWNLOAD_FIRST_WAIT_S, sleep=sleep)


def connect() -> tuple[HfApi, HfFileSystem]:
    """The Hub API and file system, both with the write token of the environment."""
    token = hf_token()
    return HfApi(token=token), HfFileSystem(token=token)


def _operations(adds: list[tuple[Path, str]], deletes: list[str]) -> list[Any]:
    """The commit operations for local files to add and repo files to delete."""
    operations: list[Any] = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=str(f)) for f, p in adds]
    return operations + [CommitOperationDelete(path_in_repo=p) for p in deletes]


def send(
    api: HubApi,
    operations: list[Any],
    message: str,
    *,
    repo: str = REPO,
    revision: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Send the operations (adds, copies, deletes) to `repo` as one atomic commit; none are sent when empty.

    The commit goes to main, or to `revision` (a pull request's ``refs/pr/N``).

    A rate-limited commit (429) is retried, waiting from COMMIT_FIRST_WAIT_S seconds up, so a run waits for
    the hourly limit to reset instead of failing. Any other error is raised at once: a commit that failed on
    the server's side may have landed.
    """
    if not operations:
        return

    def attempt() -> None:
        api.create_commit(repo, operations, commit_message=message, repo_type="dataset", revision=revision)

    retry.retry(
        attempt, attempts=COMMIT_ATTEMPTS, first_s=COMMIT_FIRST_WAIT_S, sleep=sleep, again=_rate_limited
    )


def commit(
    api: HubApi,
    adds: list[tuple[Path, str]],
    deletes: list[str],
    message: str,
    *,
    repo: str = REPO,
    revision: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Add local files and delete files of `repo` in one atomic commit; nothing is sent when both are empty.

    Every Parquet file added must keep its data contract (``contracts.enforce``), or nothing is sent. Only the
    private repo may hold the images of photos whose license does not allow sharing them.
    """
    contracts.enforce((local for local, _ in adds), shared=repo != PRIVATE_REPO)
    send(api, _operations(adds, deletes), message, repo=repo, revision=revision, sleep=sleep)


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
        revision: str | None = None,
    ) -> None:
        self._api = api
        self._repo = repo
        self._revision = revision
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
        commit(self._api, self._staged, [], self._message, repo=self._repo, revision=self._revision)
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
    """Parquet files of the dataset repo (or of `repo`) under `prefix`, on main."""
    return sorted(e.path for e in _entries(api, prefix, repo) if e.path.endswith(".parquet"))


def list_shards(api: HubApi, source: str | None = None) -> list[str]:
    """Repo paths of the shards of one source, or of every source when source is None."""
    return list_files(api, "data/" if source is None else f"data/{source}/")


def repo_path(source: str, number: int) -> str:
    """Repo path of the shard `number` of a source."""
    return f"data/{source}/{shard_name(number)}"


def next_shard_number(paths: list[str]) -> int:
    """First shard number not used yet, so a new file never overwrites a shard."""
    return max((shard_number(Path(p).name) for p in paths), default=-1) + 1


def write_parquet(table: pa.Table, path: Path) -> Path:
    """Write `table` as a zstd Parquet file at `path`, creating its folder first. Returns `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return path


def stage(table: pa.Table, work: Path, folder: str, name: str) -> Path:
    """Write `table` as a zstd Parquet file under work/folder, ready to commit. Returns the file."""
    return write_parquet(table, work / folder / name)


def _paced_open(fs: HubFs, path: str) -> BinaryIO:
    """Open a file of the Hub through the file system, paced.

    The file system makes two requests (a HEAD for its size, then the GET), and both count against the
    Hub's limit.
    """
    PACER.wait()
    PACER.wait()
    return fs.open(path, "rb")


def read_columns(
    fs: HubFs, path: str, columns: list[str], revision: Revision | None = None, repo: str = REPO
) -> pa.Table:
    """Read some columns of one Parquet file of `repo`, at `revision` (a commit, a tag) or on main."""
    at = f"{repo}@{revision}" if revision else repo
    with _paced_open(fs, f"datasets/{at}/{path}") as handle:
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
    Column reads are at `revision` (a commit, a tag) or on main.
    """

    def read(path: str) -> pa.Table:
        return read_table(fs, path) if columns is None else read_columns(fs, path, columns, revision)

    return each(paths, read, workers)


def each[T](paths: list[str], one: Callable[[str], T], workers: int = READ_WORKERS) -> list[T]:
    """`one` of every path at once, in the order of `paths`, each with the retries of a read.

    `one` may read several files of the Hub for its path: a rate limit, a server error, a dropped connection
    or a timeout (`retry.transient`) on any of them runs it again.
    """

    def read(path: str) -> T:
        return retry.retry(lambda: one(path), attempts=READ_ATTEMPTS, first_s=READ_FIRST_WAIT_S)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(read, paths))


def open_file(fs: HubFs, path: str, repo: str = REPO, revision: Revision | None = None) -> BinaryIO:
    """Open a file of the dataset repo (or of `repo`), on main or at `revision` (a commit, a tag), paced."""
    at = f"{repo}@{revision}" if revision else repo
    return _paced_open(fs, f"datasets/{at}/{path}")


def read_table(fs: HubFs, path: str, repo: str = REPO) -> pa.Table:
    """Read a whole Parquet file of the dataset repo (or of `repo`), metadata included."""
    with open_file(fs, path, repo) as handle:
        return pq.read_table(handle)


class Pacer:
    """Spaces the requests of one process so that it makes at most `per_second` of them, on average."""

    def __init__(
        self,
        per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._gap = 1.0 / per_second
        self._clock, self._sleep = clock, sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next request may start."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self._gap
        if start > now:
            self._sleep(start - now)


PACER = Pacer(READ_PER_SECOND)


def fetch_bytes(path: str, token: str | None = None, *, revision: Revision = MAIN) -> bytes:
    """A whole file of the Hub in one GET request, paced by PACER, and retried when `retry.transient`.

    The file system makes a HEAD request before each read too, so this makes half the requests. The retries
    are not left to huggingface_hub: each one would be a request the Hub counts against the limit.
    """

    def attempt() -> bytes:
        PACER.wait()
        response = get_session().request(
            "GET",
            hf_hub_url(REPO, path, repo_type="dataset", revision=revision),
            headers=build_hf_headers(token=token),
            timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT,
        )
        hf_raise_for_status(response)
        return response.content

    return retry.retry(attempt, attempts=READ_ATTEMPTS, first_s=READ_FIRST_WAIT_S)


def file_size(fs: HubFs, path: str) -> int:
    """Size in bytes of a file on the Hub."""
    return int(fs.info(f"datasets/{REPO}/{path}")["size"])


def keyed_statuses(table: pa.Table) -> Iterator[tuple[tuple[str, str], str]]:
    """Each row's `(platform, photo_id)` key with its `status`."""
    columns = (table[name].to_pylist() for name in ("platform", "photo_id", "status"))
    for platform, photo_id, status in zip(*columns, strict=True):
        keyed = ((platform, photo_id), status)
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
