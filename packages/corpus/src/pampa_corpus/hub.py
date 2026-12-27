"""The Hugging Face Hub I/O layer: every read and write of the code goes through it.

Every write goes to a pull request, for the repo's owner to merge, and never to main.
Reads pin a revision and download each file once; reads and writes are retried while the Hub's failure
is transient (``pampa_common.retry``).
"""

import shutil
from collections.abc import Iterable, Mapping, Sequence
from http import HTTPStatus
from pathlib import Path
from typing import NewType

import pyarrow.parquet as pq
from huggingface_hub import (
    CommitOperation,
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    HfApi,
    HfFileSystem,
    SpaceHardware,
    hf_hub_download,
    snapshot_download,
)
from pampa_common import retry
from pampa_common.log import say
from pampa_common.retry import Pacer

from pampa_corpus import contracts

# The Hub allows 12,000 resolver requests per 5 minutes for the whole account, shared by every job. A download
# makes two requests (a HEAD and a GET), so 2.5 downloads a second keeps a process at 5 requests a second.
DOWNLOADS_PER_SECOND = 2.5
FOOTER_BYTES = 1 << 20  # read at a time from the end of a remote Parquet file: a vectors file's whole footer
# A commit of a Hub repo (40 hex digits), pinned for a whole run: never a branch or a tag, which move.
Revision = NewType("Revision", str)


def revision(repo: str) -> Revision:
    """Current commit of a dataset repo, pinned for the whole run."""
    return Revision(str(HfApi().dataset_info(repo).sha))


def revision_of(repo: str, ref: str) -> Revision:
    """The commit a tag or branch of a dataset repo points to."""
    return Revision(str(HfApi().dataset_info(repo, revision=ref).sha))


def pull_request_revision(repo: str, pr: int) -> Revision:
    """The head commit of pull request ``pr`` of the dataset ``repo``."""
    return revision_of(repo, f"refs/pr/{pr}")


def list_files(repo: str, rev: Revision) -> frozenset[str]:
    """Every file path of the dataset ``repo`` at ``rev``."""
    return frozenset(HfApi().list_repo_files(repo, repo_type="dataset", revision=rev))


def download(
    repo: str, path: str, rev: str | None = None, dest: Path | None = None, repo_type: str = "dataset"
) -> Path:
    """Download one file of ``repo`` at ``rev`` (default: main) and return its local path.

    The file goes to ``dest``, or to the Hub cache, where a second call finds it without downloading.
    """
    return Path(hf_hub_download(repo, path, repo_type=repo_type, revision=rev, local_dir=dest))


def snapshot(
    repo: str, rev: Revision, dest: Path | None, patterns: list[str], repo_type: str = "dataset"
) -> Path:
    """Download the files of ``repo`` at ``rev`` matching ``patterns`` into ``dest``, or to the Hub cache."""
    return Path(
        snapshot_download(repo, repo_type=repo_type, revision=rev, local_dir=dest, allow_patterns=patterns)
    )


def count_rows(repo: str, rev: Revision, folder: str) -> int:
    """The rows of the Parquet files of ``folder`` in the dataset ``repo`` at ``rev``.

    Only each file's footer is read, not its data.
    """
    names = [name for name in sorted(list_files(repo, rev)) if name.startswith(f"{folder}/")]
    return sum(_rows_of(f"datasets/{repo}@{rev}/{name}") for name in names if name.endswith(".parquet"))


def _rows_of(path: str) -> int:
    """The rows of one remote Parquet file, from its footer."""

    def read() -> int:
        PACER.wait()
        with HfFileSystem().open(path, block_size=FOOTER_BYTES) as file:
            return int(pq.read_metadata(file).num_rows)

    return retry.retry(read)


EXTRA_UNITS = (
    "labels", "polygons", "embeddings", "embeddings_en", "assets", "stac",
)  # fmt: skip


ROOT_FILES = ("README.md", "CITATION.cff")  # the card and its citation, committed together after the data


def upload_units(folder: Path) -> list[str]:
    """Commit units: each data source, labels, polygons, vectors, assets, STAC; then the card and citation."""
    dirs = [*sorted(folder.glob("data/*")), *(folder / unit for unit in EXTRA_UNITS)]
    return [str(d.relative_to(folder)) for d in dirs if d.is_dir()]


def _upload(api: HfApi, folder: Path, repo_id: str, revision: str) -> None:
    """One commit per unit of ``folder``, then the card and its citation, on the pull request ``revision``.

    A unit replaces what the Hub holds under its name, except ``labels``: each labelling round is kept, so
    publishing a release never removes a round that is already there.
    """
    units = upload_units(folder)
    for done, unit in enumerate(units, start=1):
        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=folder / unit,
            path_in_repo=unit,
            delete_patterns=None if unit == "labels" else "*",
            commit_message=f"Upload {unit}",
            revision=revision,
        )
        say(f"committed {unit} to {repo_id} ({done}/{len(units)})")
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=[CommitOperationAdd(name, folder / name) for name in ROOT_FILES],
        commit_message="Update dataset card and citation",
        revision=revision,
    )
    say(f"committed the card and its citation to {repo_id}")


BYTECODE = ["**/__pycache__/**", "*.pyc"]  # left by a Space's tests, never uploaded


def publish_space(app: Path, space: str, files: Sequence[str]) -> str:
    """Open a pull request with the ``files`` (glob patterns) of ``app`` on the Gradio Space ``space``.

    A file of an earlier upload that matches ``files`` and is no longer in ``app`` is deleted, and bytecode is
    never sent. The Space is made, on ZeroGPU, if it is missing. Returns the pull request's URL.
    """
    api = HfApi()
    api.create_repo(
        space, repo_type="space", space_sdk="gradio", space_hardware=SpaceHardware.ZERO_A10G, exist_ok=True
    )
    info = api.upload_folder(
        folder_path=app,
        repo_id=space,
        repo_type="space",
        allow_patterns=list(files),
        delete_patterns=list(files),
        ignore_patterns=BYTECODE,
        commit_message="App",
        create_pr=True,
    )
    return str(info.pr_url)


def publish_snapshot(
    folder: Path,
    repo_id: str,
    message: str,
    *,
    replaces: Sequence[str],
    path_in_repo: str = "",
    per_file: bool = False,
) -> str:
    """Upload ``folder`` to the dataset ``repo_id``, created if missing, as a pull request; returns its URL.

    One commit costs a few requests, not one per file. ``path_in_repo`` puts the files in that folder of the
    repo. Files of that folder that match ``replaces`` and are not in ``folder`` are deleted. A folder that
    breaks its data contracts (each file a table of its own with ``per_file``) raises
    ``contracts.ContractError`` before anything is sent.
    """
    contracts.enforce(folder, per_file=per_file)
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    info = api.upload_folder(
        folder_path=folder,
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
        delete_patterns=list(replaces),
        create_pr=True,
    )
    return str(info.pr_url)


def propose(folder: Path, repo_id: str, title: str, drop: Iterable[str] = ()) -> str:
    """Upload ``folder`` to a new pull request of the dataset repo, for review; returns its URL.

    ``drop``: names in ``folder`` deleted first, so the pull request leaves them out (the release's own). What
    is left must keep its data contracts (``contracts.enforce``), or no pull request is opened.
    """
    for name in drop:
        _delete(folder / name)
    contracts.enforce(folder)
    api = HfApi()
    pr = api.create_pull_request(repo_id, title=title, repo_type="dataset")
    _upload(api, folder, repo_id, str(pr.git_reference))
    return str(pr.url)


def _delete(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def release(repo_id: str, number: int, tag_name: str) -> None:
    """Merge pull request ``number`` and tag the merged commit ``tag_name``, a release.

    Tags are never moved, so a name already taken stops the release before anything is merged. The Hub opens
    pull requests as drafts, which cannot be merged: a draft is opened first; an open one is merged as it is.
    """
    api = HfApi()
    if tag_name in {tag.name for tag in api.list_repo_refs(repo_id, repo_type="dataset").tags}:
        raise ValueError(f"{repo_id} already has the tag {tag_name}; nothing was merged")
    if api.get_discussion_details(repo_id, number, repo_type="dataset").status == "draft":
        api.change_discussion_status(repo_id, number, "open", repo_type="dataset")
    api.merge_pull_request(repo_id, number, repo_type="dataset")
    api.create_tag(repo_id, tag=tag_name, repo_type="dataset")


PACER = Pacer(DOWNLOADS_PER_SECOND)


def commit_to_pr(repo: str, pr: int, operations: Sequence[CommitOperation], message: str) -> None:
    """One commit of ``operations`` to pull request ``pr`` of the dataset ``repo``.

    Retried, a minute apart and more, on a transient failure or when the Hub refuses a commit that races
    another (409 or 412).
    """
    api = HfApi()
    retry.retry(
        lambda: api.create_commit(
            repo, operations=operations, repo_type="dataset", revision=f"refs/pr/{pr}", commit_message=message
        ),
        first_s=60,
        again=_commit_again,
    )
    say(f"committed {message!r} to {repo} pull request {pr}")


def open_pull_request(repo: str, title: str) -> int:
    """Open an empty pull request on the dataset ``repo``; returns its number."""
    return int(HfApi().create_pull_request(repo, title=title, repo_type="dataset").num)


def operations(
    adds: Mapping[str, Path], deletes: Iterable[str], copies: Mapping[str, str] | None = None
) -> list[CommitOperation]:
    """One commit's operations: add (or replace) each file, copy, then delete the others.

    ``copies`` maps a new path to a file already in the repo: the Hub copies it, nothing is uploaded.
    """
    return [
        *(CommitOperationAdd(name, path) for name, path in adds.items()),
        *(CommitOperationCopy(src_path_in_repo=old, path_in_repo=new) for new, old in (copies or {}).items()),
        *(CommitOperationDelete(name) for name in deletes),
    ]


def add_to_pr(repo: str, pr: int, files: Mapping[str, Path], message: str) -> None:
    """One commit of ``files`` (path in the repo -> local file) to pull request ``pr`` of the dataset."""
    commit_to_pr(repo, pr, [CommitOperationAdd(name, path) for name, path in files.items()], message)


def _commit_again(error: BaseException) -> bool:
    """True for a transient failure, or a commit refused because another one raced it."""
    return retry.transient(error) or retry.status(error) in {
        HTTPStatus.CONFLICT,
        HTTPStatus.PRECONDITION_FAILED,
    }
