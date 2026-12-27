"""The one door to the Hugging Face Hub: every read and every write of the PAMPA packages goes through it.

No other module imports ``huggingface_hub`` (``.github/scripts/one-door.sh`` checks it), so the rules of the
project hold in one place:

- **Writes go to a pull request**, for the repository's owner to merge. A commit to any other branch is
  refused before anything is sent, and nothing here merges, tags or deletes a repository.
- **A commit lands once.** The Hub can take a commit and lose the answer. Sending it again would add it twice,
  or fail on a file it already deleted. So before a commit is sent again, the files of the pull request are
  compared with it.
- **A folder is one commit**, so a pull request never holds half of it.
- **Failures are waited out** (``pampa_common.retry``), and the file requests of a process are spaced by
  ``PACER``, whichever call makes them.
- **A step notes what it reads**, with its commit (``pampa_common.made_by``), so the files it writes can say
  what they were made from.
- **A published table says which code made it.** A commit with a Parquet file that does not is refused before
  anything is sent.

It needs the ``[hub]`` extra.
"""

from __future__ import annotations

import hashlib
import os
import re
from http import HTTPStatus
from itertools import takewhile
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NewType, TypeVar, cast

from huggingface_hub import (
    CommitInfo,
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    DatasetCard,
    HfApi,
    HfFileSystem,
    SpaceHardware,
    constants,
    hf_hub_download,
    hf_hub_url,
    set_client_factory,
    snapshot_download,
)
from huggingface_hub.errors import EntryNotFoundError, RevisionNotFoundError
from huggingface_hub.utils import (
    DEFAULT_IGNORE_PATTERNS,
    build_hf_headers,
    filter_repo_objects,
    get_session,
    hf_raise_for_status,
    tqdm,
)
from huggingface_hub.utils._http import default_client_factory

from pampa_common import made_by, retry
from pampa_common.failures import CannotRunError
from pampa_common.log import Count, say, stage, unattended

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

__all__ = [
    "PACER",
    "Bucket",
    "CommitInfo",
    "CommitOperation",
    "CommitOperationAdd",
    "CommitOperationCopy",
    "CommitOperationDelete",
    "DatasetCard",
    "EntryNotFoundError",
    "Hub",
    "MovedError",
    "Revision",
    "RevisionNotFoundError",
    "token",
]

CommitOperation = CommitOperationAdd | CommitOperationCopy | CommitOperationDelete
# A commit of a Hub repository (40 hex digits), or a tag: a step that reads a pinned revision says so in its
# types.
Revision = NewType("Revision", str)
T = TypeVar("T")

# The Hub allows 12,000 file requests per 5 minutes for the whole account, shared by every job. One process
# stays under half of that, so the other jobs keep room.
REQUESTS_PER_SECOND = 20.0
PACER = retry.Pacer(REQUESTS_PER_SECOND)
# A job waits out a cut of 23 minutes. A person at a terminal is told after one minute of waits.
READ_ATTEMPTS, READ_ATTEMPTS_ATTENDED, READ_FIRST_WAIT_S = 12, 6, 2.0
# The Hub allows 128 commits an hour per repository: these waits add up to almost two hours.
COMMIT_ATTEMPTS, COMMIT_FIRST_WAIT_S = 24, 60.0
# huggingface_hub waits for an answer for ever, so a connection that stalls would hold a job until its end.
TIMEOUT_S = 600.0
PATHS_PER_REQUEST = 500

_PULL_REQUEST = re.compile(r"refs/pr/\d+")
_RACED = {HTTPStatus.CONFLICT, HTTPStatus.PRECONDITION_FAILED}  # another commit landed first
_BYTECODE = ["**/__pycache__/**", "*.pyc"]  # left by a Space's tests, never uploaded
# The commit in the path of a file of the Hub cache: .../snapshots/<commit>/...
_CACHED = re.compile(r"/snapshots/([0-9a-f]{40})(?:/|$)")
_HASH = re.compile(r"[0-9a-f]{40}")
_OPENED = re.compile(r"datasets/([^/@]+/[^/@]+)(?:@(refs/pr/\d+|[^/]+))?/")
_PAGES = {"dataset": "datasets/", "space": "spaces/", "model": ""}


class MovedError(RuntimeError):
    """The commit names a parent that is no longer the head: read the repository again, then commit."""


def token() -> str | None:
    """The Hub token: ``HF_TOKEN``, else the file ``HF_TOKEN_PATH`` (default ``~/.hf_token``), else None.

    With None, ``huggingface_hub`` uses the login of the machine, if any.
    """
    file = Path(os.environ.get("HF_TOKEN_PATH") or Path.home() / ".hf_token")
    return os.environ.get("HF_TOKEN") or (
        file.read_text(encoding="utf-8").strip() if file.is_file() else None
    )


def pace(request: Any) -> None:  # noqa: ANN401 (an httpx request, of the version huggingface_hub brings)
    """Wait for ``PACER`` before a request for a file, the ones the Hub's strictest limit counts."""
    if "/resolve/" in request.url.path:
        PACER.wait()


def _client() -> Any:  # noqa: ANN401 (an httpx client, of the version huggingface_hub brings)
    client = default_client_factory()
    client.timeout = TIMEOUT_S
    client.event_hooks["request"].append(pace)
    return client


set_client_factory(_client)


def _read(call: Callable[[], T]) -> T:
    """The result of a call that changes nothing on the Hub, or that can be made twice."""
    attempts = READ_ATTEMPTS if unattended() else READ_ATTEMPTS_ATTENDED
    return retry.retry(call, attempts=attempts, first_s=READ_FIRST_WAIT_S)


class _Files(tqdm):
    """The progress bar of a snapshot as lines of the job's log: how many files are there, once a minute.

    ``huggingface_hub`` draws no bar outside a terminal, so a download of hours would say nothing. It opens
    one bar for the files, and others for the bytes, which stay silent.
    """

    of = ""  # the repository

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401 (what tqdm takes)
        super().__init__(*args, **{**kwargs, "disable": True})  # never drawn
        files = kwargs.get("unit") != "B"
        self.count = Count(f"files of {self.of}", kwargs.get("total")) if files else None

    def update(self, n: float | None = 1) -> None:
        """Count ``n`` more files."""
        if self.count:
            self.count.add(int(n or 0))

    def close(self) -> None:
        """Say how many files there are."""
        if self.count:
            self.count.finish()
            self.count = None


def _raced(error: BaseException) -> bool:
    """True when the Hub refused a commit because another one landed first."""
    return retry.status(error) in _RACED


def _content_id(entry: Any) -> str:  # noqa: ANN401 (a RepoFile, a RepoFolder or None)
    """What identifies the content of an entry: the SHA-256 of a large file, else its Git id."""
    large = getattr(entry, "lfs", None)
    return str(large.sha256 if large else getattr(entry, "blob_id", ""))


def _holds(entry: Any, add: CommitOperationAdd) -> bool:  # noqa: ANN401 (a RepoFile or a RepoFolder)
    """Whether ``entry`` has the content that ``add`` uploads."""
    if getattr(entry, "lfs", None):
        return _content_id(entry) == add.upload_info.sha256.hex()
    with add.as_file() as file:
        content = file.read()
    # Git's id of a file. SHA-1 names it here, it protects nothing.
    git_id = hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()
    return _content_id(entry) == git_id


def _refuse_branch(repo: str, revision: str | None) -> None:
    """ValueError if a commit would go to anything but a pull request (None: a new one)."""
    if revision is not None and not _PULL_REQUEST.fullmatch(revision):
        raise ValueError(f"{repo}: a commit goes to a pull request (refs/pr/N), never to {revision}")


def _footer(table: CommitOperationAdd) -> dict[str, str]:
    """What the footer of the Parquet file that ``table`` uploads says."""
    from pampa_common import parquet  # noqa: PLC0415 (most steps that use the Hub need no Polars)

    file = table.path_or_fileobj
    return parquet.footer(file if isinstance(file, bytes) else Path(str(file)))


def _sent_files(folder: Path, patterns: Sequence[str] | None) -> list[str]:
    """The files of ``folder`` that match ``patterns`` (None: all), without bytecode and cache files."""
    found = sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
    allowed = None if patterns is None else list(patterns)
    ignored = [*DEFAULT_IGNORE_PATTERNS, *_BYTECODE]
    return list(filter_repo_objects(found, allow_patterns=allowed, ignore_patterns=ignored))


def _matching(paths: Sequence[str], inside: str, patterns: Sequence[str]) -> set[str]:
    """The ``paths`` of the folder ``inside`` whose name in it matches ``patterns``."""
    names = [path.removeprefix(inside) for path in paths if path.startswith(inside)]
    return {inside + name for name in filter_repo_objects(names, allow_patterns=list(patterns))}


class Hub:
    """The Hub as one step sees it: its reads, and the pull request of each repository it writes to.

    The first commit to a repository opens its pull request and the later ones join it, so a long job gives
    one pull request to review. ``pull_requests`` (repository -> ``refs/pr/N``) names open ones to join from
    the start. A listing or an open file that names no revision is the pull request's as soon as there is one:
    a step sees what it, or an earlier step on the same pull request, has written.
    """

    def __init__(self, pull_requests: Mapping[str, str] | None = None) -> None:
        self.pull_requests = dict(pull_requests or {})
        self._commits: dict[tuple[str, str, str], str] = {}  # of a branch or a tag, when first read

    @property
    def _api(self) -> HfApi:
        return HfApi(token=token())

    # --- Reads ---------------------------------------------------------------------------------------------

    def revision(self, repo: str, ref: str | None = None, *, repo_type: str = "dataset") -> Revision:
        """The commit that ``ref`` (a tag, a branch, a pull request; default: main) points to now."""
        found = _read(lambda: self._api.repo_info(repo, revision=ref, repo_type=repo_type, timeout=TIMEOUT_S))
        return Revision(str(found.sha))

    def _note(self, repo: str, ref: str | None, repo_type: str = "dataset", path: str = "") -> None:
        """Note that this step reads ``repo`` at ``ref``, by its commit: ``path``, else the Hub, tells it."""
        name = repo if repo_type == "dataset" else f"{repo_type}s/{repo}"
        cached = _CACHED.search(path)
        made_by.note(name, cached[1] if cached else self._commit(repo, ref or "main", repo_type))

    def _commit(self, repo: str, ref: str, repo_type: str) -> str:
        """The commit of ``ref``, asked once. Without a network, ``ref`` itself is all that is known."""
        if constants.HF_HUB_OFFLINE or _HASH.fullmatch(ref):
            return ref
        key = (repo_type, repo, ref)
        if key not in self._commits:
            self._commits[key] = self.revision(repo, ref, repo_type=repo_type)
        return self._commits[key]

    def releases(self, repo: str) -> list[str]:
        """The releases of a dataset, by the name of their tag."""
        return [tag.name for tag in _read(lambda: self._api.list_repo_refs(repo, repo_type="dataset")).tags]

    def list_repo_tree(
        self,
        repo_id: str,
        *,
        path_in_repo: str | None = None,
        recursive: bool = False,
        repo_type: str = "dataset",
        revision: str | None = None,
    ) -> list[Any]:
        """The files and folders under a path of a repository; EntryNotFoundError if there is no such path."""
        at = revision or self.pull_requests.get(repo_id)
        return _read(
            lambda: list(
                self._api.list_repo_tree(
                    repo_id, path_in_repo, recursive=recursive, revision=at, repo_type=repo_type
                )
            )
        )

    def list_repo_files(
        self, repo_id: str, *, repo_type: str = "dataset", revision: str | None = None
    ) -> list[str]:
        """The path of every file of a repository."""
        at = revision or self.pull_requests.get(repo_id)
        return _read(lambda: self._api.list_repo_files(repo_id, revision=at, repo_type=repo_type))

    def contents(self, repo: str, revision: str) -> dict[str, str]:
        """What identifies the content of each file of a dataset, by path: equal files have the same value.

        One request, whatever the number of files. RevisionNotFoundError if there is no such revision.
        """
        info = _read(
            lambda: self._api.dataset_info(repo, revision=revision, files_metadata=True, timeout=TIMEOUT_S)
        )
        return {entry.rfilename: _content_id(entry) for entry in info.siblings or []}

    def download(
        self,
        repo: str,
        path: str,
        *,
        revision: str | None = None,
        dest: Path | None = None,
        repo_type: str = "dataset",
    ) -> Path:
        """Download one file and return its local path.

        The file goes to ``dest``, or to the Hub cache, where a second call finds it without downloading.
        """
        local = _read(
            lambda: hf_hub_download(
                repo, path, repo_type=repo_type, revision=revision, local_dir=dest, token=token()
            )
        )
        self._note(repo, revision, repo_type, local)
        return Path(local)

    def snapshot(
        self,
        repo: str,
        patterns: Sequence[str],
        *,
        revision: str | None = None,
        dest: Path | None = None,
        workers: int = 8,
        repo_type: str = "dataset",
    ) -> Path:
        """Download the files of a repository that match ``patterns``, each once; return their folder.

        A failed download runs again and skips the files already there. Read the files from the folder
        afterwards: a step then makes one request per file, not one per read.
        """
        folder = _read(
            lambda: snapshot_download(
                repo,
                repo_type=repo_type,
                revision=revision,
                allow_patterns=list(patterns),
                local_dir=dest,
                max_workers=workers,
                token=token(),
                tqdm_class=type("Files", (_Files,), {"of": repo}),
            )
        )
        self._note(repo, revision, repo_type, folder)
        return Path(folder)

    def read(self, repo: str, path: str, *, revision: str = "main") -> bytes:
        """A whole file of a dataset, in one request: the file system below makes one more for its size."""

        def attempt() -> bytes:
            response = get_session().request(
                "GET",
                hf_hub_url(repo, path, repo_type="dataset", revision=revision),
                headers=build_hf_headers(token=token()),
                timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT,
            )
            hf_raise_for_status(response)
            return response.content

        content = _read(attempt)
        self._note(repo, revision)
        return content

    def _at(self, path: str) -> str:
        """The path at the pull request of its repository; a path that names a revision is kept."""
        for repo, pull in self.pull_requests.items():
            path = path.replace(f"datasets/{repo}/", f"datasets/{repo}@{pull}/", 1)
        return path

    def open(self, path: str, mode: str = "rb") -> BinaryIO:
        """Open ``datasets/<repo>[@<revision>]/<path>`` for reading, to fetch only the ranges that are read.

        The reads come after the call, so it is the caller that tries again (``retry.retry``).
        """
        at = self._at(path)
        if named := _OPENED.match(at):  # a bucket has no commit to note
            self._note(named[1], named[2])
        handle = HfFileSystem(token=token()).open(at, mode)
        return cast("BinaryIO", handle)  # pragma: no mutate (types only)

    def info(self, path: str) -> dict[str, Any]:
        """The size and other details of the file ``datasets/<repo>[@<revision>]/<path>``."""
        return _read(lambda: HfFileSystem(token=token()).info(self._at(path)))

    # --- Writes, to pull requests only ---------------------------------------------------------------------

    def create_commit(
        self,
        repo_id: str,
        operations: Sequence[CommitOperation],
        *,
        commit_message: str,
        repo_type: str = "dataset",
        revision: str | None = None,
        create_pr: bool = False,
        parent_commit: str | None = None,
    ) -> CommitInfo:
        """Send ``operations`` as one commit to a pull request, and wait out what stops it.

        It joins the pull request ``revision`` (``refs/pr/N``), else the one this step has on the repository,
        else (or with ``create_pr``) it opens one named after the message. With ``parent_commit`` the commit
        lands only on that head: ``MovedError`` if there is a newer one. ValueError if ``revision`` is not a
        pull request. CannotRunError if a table of a dataset does not say which code made it.
        """
        pull = revision or (None if create_pr else self.pull_requests.get(repo_id))
        _refuse_branch(repo_id, pull)
        repo = _Repo(self._api, repo_id, repo_type)
        _refuse_unnamed_code(repo, operations, pull)
        sending = _Sending(repo, list(operations), commit_message, pull, parent_commit)
        with stage(f"commit of {len(operations):,} changes to {repo_id}"):
            info = retry.retry(
                sending,
                attempts=COMMIT_ATTEMPTS,
                first_s=COMMIT_FIRST_WAIT_S,
                again=lambda error: retry.transient(error) or _raced(error),
            )
        if info.pr_revision:
            self.pull_requests.setdefault(repo_id, info.pr_revision)
            say(f"opened {info.pr_url} ({info.pr_revision})")
        return info

    def upload_folder(
        self,
        folder: Path,
        repo_id: str,
        *,
        commit_message: str,
        repo_type: str = "dataset",
        path_in_repo: str = "",
        allow_patterns: Sequence[str] | None = None,
        delete_patterns: Sequence[str] = (),
        revision: str | None = None,
    ) -> CommitInfo:
        """Send the files of ``folder`` as one commit, to the pull request ``revision`` or to a new one.

        They go to the folder ``path_in_repo`` of the repository. ``allow_patterns`` (default: all) picks
        them. A file already there that matches ``delete_patterns`` and is not in ``folder`` is deleted. Both
        are matched on the path inside the folder. Bytecode and the Hub's own cache files are never sent.
        """
        inside = f"{path_in_repo.strip('/')}/".lstrip("/")  # "" at the root
        adds = {inside + name: folder / name for name in _sent_files(folder, allow_patterns)}
        stale: set[str] = set()
        if delete_patterns:
            held = self.list_repo_files(repo_id, repo_type=repo_type, revision=revision or "main")
            stale = _matching(held, inside, delete_patterns) - adds.keys() - {".gitattributes"}
        return self.create_commit(
            repo_id,
            [
                *map(CommitOperationDelete, sorted(stale)),
                *(CommitOperationAdd(name, path) for name, path in adds.items()),
            ],
            commit_message=commit_message,
            repo_type=repo_type,
            revision=revision,
            create_pr=revision is None,
        )

    def publish_space(self, app: Path, space: str, files: Sequence[str], message: str) -> str:
        """Open a pull request with the ``files`` (glob patterns) of ``app`` on a Space; returns its URL.

        A file of the Space that matches ``files`` and is no longer in ``app`` is deleted. The Space is made,
        with Gradio on ZeroGPU, if it is missing.
        """
        _read(
            lambda: self._api.create_repo(
                space,
                repo_type="space",
                space_sdk="gradio",
                space_hardware=SpaceHardware.ZERO_A10G,
                exist_ok=True,
            )
        )
        info = self.upload_folder(
            app, space, commit_message=message, repo_type="space", allow_patterns=files, delete_patterns=files
        )
        return info.pr_url or info.commit_url

    def create_dataset(self, repo: str) -> None:
        """Make the dataset repository unless it exists."""
        _read(lambda: self._api.create_repo(repo, repo_type="dataset", exist_ok=True))

    def open_pull_request(self, repo: str, title: str) -> str:
        """Open an empty pull request, a draft, on a dataset; returns its ``refs/pr/N``.

        A draft cannot be merged: call ``ready`` once it holds everything.
        """
        where = _Repo(self._api, repo, "dataset")
        newest = _read(where.newest)
        return _read(lambda: where.opened_since(newest, title) or where.open(title))

    def ready(self, repo: str, pull: str) -> str:
        """Mark a draft pull request of a dataset as ready for its owner to merge; returns its URL."""
        where = _Repo(self._api, repo, "dataset")
        _read(lambda: where.publish_draft(pull))
        return where.page(pull)


class _Repo:
    """One repository, and the questions a write asks about its pull requests."""

    def __init__(self, api: HfApi, name: str, kind: str) -> None:
        self.api, self.name, self.kind = api, name, kind
        self.url = f"{constants.ENDPOINT}/{_PAGES[kind]}{name}"

    def page(self, pull: str) -> str:
        """The URL of the pull request ``pull``."""
        return f"{self.url}/discussions/{_number(pull)}"

    def _pull_requests(self) -> Iterable[Any]:
        """The pull requests, the newest first."""
        return self.api.get_repo_discussions(self.name, discussion_type="pull_request", repo_type=self.kind)

    def newest(self) -> int:
        """The number of the newest pull request, 0 if there is none."""
        return next((found.num for found in self._pull_requests()), 0)

    def opened_since(self, newest: int, title: str) -> str | None:
        """The pull request named ``title`` that is newer than number ``newest``, if any."""
        recent = takewhile(lambda found: found.num > newest, self._pull_requests())
        return next((f"refs/pr/{found.num}" for found in recent if found.title == title.strip()), None)

    def open(self, title: str) -> str:
        """Open an empty pull request; returns its ``refs/pr/N``."""
        return str(self.api.create_pull_request(self.name, title, repo_type=self.kind).git_reference)

    def publish_draft(self, pull: str) -> None:
        """Make a draft pull request an open one; one that is already open stays as it is."""
        if self.api.get_discussion_details(self.name, _number(pull), repo_type=self.kind).status == "draft":
            self.api.change_discussion_status(self.name, _number(pull), "open", repo_type=self.kind)

    def entries(self, paths: Sequence[str], revision: str | None) -> dict[str, Any]:
        """The files and folders of the repository among ``paths``, by path."""
        found = {}
        for start in range(0, len(paths), PATHS_PER_REQUEST):
            some = list(paths[start : start + PATHS_PER_REQUEST])
            for entry in self.api.get_paths_info(self.name, some, revision=revision, repo_type=self.kind):
                found[entry.path] = entry
        return found


def _tables(operations: Iterable[CommitOperation]) -> dict[str, CommitOperationAdd]:
    """The uploads of Parquet files among ``operations``, by their path in the repository."""
    adds = (operation for operation in operations if isinstance(operation, CommitOperationAdd))
    return {add.path_in_repo: add for add in adds if add.path_in_repo.endswith(".parquet")}


def _refuse_unnamed_code(repo: _Repo, operations: Iterable[CommitOperation], pull: str | None) -> None:
    """CannotRunError if ``operations`` upload to a dataset a table that does not say which code made it.

    A table that the repository holds already, byte for byte, may be older than this rule: it passes.
    """
    tables = _tables(operations) if repo.kind == "dataset" else {}
    found = made_by.problems({path: _footer(add) for path, add in tables.items()})
    if new := _not_held(repo, found, tables, pull):
        why = "\n".join([f"{repo.name}: nothing was sent, {len(new)} tables are refused", *new])
        raise CannotRunError(why, "Fix what each line says, then run the command again.")


def _not_held(
    repo: _Repo, found: Mapping[str, str], tables: Mapping[str, CommitOperationAdd], pull: str | None
) -> list[str]:
    """The problems ``found``, by path, of the tables that the repository does not hold already."""
    held = _read(lambda: repo.entries(list(found), pull)) if found else {}
    return [text for path, text in found.items() if path not in held or not _holds(held[path], tables[path])]


def _number(pull: str) -> int:
    """The number N of a pull request ``refs/pr/N``."""
    return int(pull.rsplit("/", 1)[1])


class _Sending:
    """One commit on its way: each call tries to send it, unless a try whose answer was lost has landed."""

    def __init__(
        self,
        repo: _Repo,
        operations: list[CommitOperation],
        message: str,
        pull: str | None,
        parent: str | None,
    ) -> None:
        self.repo, self.operations, self.message = repo, operations, message
        self.pull, self.parent = pull, parent
        self.sent = False
        self.newest = 0  # the newest pull request before the first try
        self.copied: dict[str, str] = {}  # each path copied to -> the content it must have

    def __call__(self) -> CommitInfo:
        """Send the commit and return what the Hub says of it."""
        if not self.sent:
            self._prepare()
            self.sent = True
            return self._send()
        try:
            return self._landed() or self._send()
        except Exception:
            # The try before may have landed only now, and be the reason why this one was refused.
            if landed := self._landed():
                return landed
            raise

    def _prepare(self) -> None:
        """Note what only the Hub of before the commit can tell."""
        if self.pull is None:
            self.newest = self.repo.newest()
        copies = {
            op.path_in_repo: op.src_path_in_repo
            for op in self.operations
            if isinstance(op, CommitOperationCopy)
        }
        sources = self.repo.entries(list(copies.values()), self.pull)
        self.copied = {path: _content_id(sources.get(source)) for path, source in copies.items()}

    def _send(self) -> CommitInfo:
        try:
            return self.repo.api.create_commit(
                self.repo.name,
                self.operations,
                commit_message=self.message,
                repo_type=self.repo.kind,
                revision=self.pull,
                create_pr=self.pull is None,
                parent_commit=self.parent,
            )
        except Exception as error:
            if self.parent and _raced(error):
                raise MovedError(
                    f"{self.repo.name} moved since {self.parent}: nothing was committed"
                ) from error
            raise

    def _landed(self) -> CommitInfo | None:
        """The commit, if the pull request already holds all of it."""
        pull = self.pull or self.repo.opened_since(self.newest, self.message)
        if pull is None or not self._held(pull):
            return None
        head = self.repo.api.repo_info(self.repo.name, revision=pull, repo_type=self.repo.kind).sha
        say(f"{self.message!r} had landed on {self.repo.page(pull)}: only its answer was lost")
        return CommitInfo(
            commit_url=f"{self.repo.url}/commit/{head}",
            commit_message=self.message,
            commit_description="",
            oid=str(head),
            pr_url=self.repo.page(pull) if self.pull is None else None,
        )

    def _held(self, pull: str) -> bool:
        """Whether the files of ``pull`` are as this commit leaves them: it lands whole or not at all."""
        paths = [op.path_in_repo.rstrip("/") for op in self.operations]
        entries = self.repo.entries(paths, pull)
        written = {op.path_in_repo for op in self.operations if not isinstance(op, CommitOperationDelete)}
        return all(self._done(op, entries, written) for op in self.operations)

    def _done(self, operation: CommitOperation, entries: Mapping[str, Any], written: set[str]) -> bool:
        path = operation.path_in_repo.rstrip("/")
        if isinstance(operation, CommitOperationDelete):
            return path not in entries or path in written
        if path not in entries:
            return False
        if isinstance(operation, CommitOperationAdd):
            return _holds(entries[path], operation)
        return _content_id(entries[path]) == self.copied[path]


class Bucket:
    """A private storage bucket of the Hub, for the working files that many jobs share.

    A bucket, not a repository: its files are changed and deleted without history, and its writes are not Git
    commits, so many jobs can write without hitting the commit limit. Every call can be made twice, so each is
    waited out like a read.
    """

    def __init__(self, bucket_id: str) -> None:
        self.id = bucket_id

    @property
    def _api(self) -> HfApi:
        return HfApi(token=token())

    def create(self) -> None:
        """Create the bucket, private, unless it exists."""
        _read(lambda: self._api.create_bucket(self.id, private=True, exist_ok=True))

    def files(self, prefix: str) -> list[str]:
        """Paths of the files under ``prefix`` (recursive)."""
        entries = _read(lambda: list(self._api.list_bucket_tree(self.id, prefix=prefix, recursive=True)))
        return sorted(entry.path for entry in entries if entry.type == "file")

    def put(self, files: Sequence[tuple[Path | bytes, str]]) -> None:
        """Upload ``(local file or bytes, path in the bucket)`` pairs (none: no call)."""
        pairs: list[Any] = list(files)
        if pairs:
            _read(lambda: self._api.batch_bucket_files(self.id, add=pairs))

    def delete(self, paths: list[str]) -> None:
        """Delete ``paths`` from the bucket (none: no call)."""
        left = list(paths)

        def attempt() -> None:
            try:
                self._api.batch_bucket_files(self.id, delete=left)
            except Exception:
                # A lost answer may hide deletions that were made: the next try leaves those files out.
                left[:] = [found.path for found in self._api.get_bucket_paths_info(self.id, left)]
                if left:
                    raise

        if paths:
            _read(attempt)

    def get(self, files: Sequence[tuple[str, Path]]) -> None:
        """Download ``(path in the bucket, local file)`` pairs, and take over the inputs of the tables."""
        pairs: list[Any] = list(files)
        _read(lambda: self._api.download_bucket_files(self.id, pairs, raise_on_missing_files=True))
        if tables := [local for _, local in files if local.suffix == ".parquet"]:
            from pampa_common import parquet  # noqa: PLC0415 (most steps that use the Hub need no Polars)

            parquet.reads(tables)

    def remove(self) -> None:
        """Delete the whole bucket and everything left in it."""
        _read(lambda: self._api.delete_bucket(self.id, missing_ok=True))
