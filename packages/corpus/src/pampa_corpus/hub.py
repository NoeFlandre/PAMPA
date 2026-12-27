"""What the Corpus reads from the Hugging Face Hub and proposes to it, through ``pampa_common.hub``.

Every write goes to a pull request, for the repo's owner to merge, and what a release holds is checked against
its data contracts before anything is sent. Reads pin a revision and download each file once.
"""

import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pampa_common import retry
from pampa_common.hub import (
    CommitOperation,
    CommitOperationAdd,
    CommitOperationCopy,
    CommitOperationDelete,
    Hub,
    Revision,
)
from pampa_common.log import counted, say

from pampa_corpus import contracts


def revision(repo: str) -> Revision:
    """Current commit of a dataset repo, pinned for the whole run."""
    return Hub().revision(repo)


def revision_of(repo: str, ref: str) -> Revision:
    """The commit a tag or branch of a dataset repo points to."""
    return Hub().revision(repo, ref)


def pull_request_revision(repo: str, pr: int) -> Revision:
    """The head commit of pull request ``pr`` of the dataset ``repo``."""
    return revision_of(repo, _ref(pr))


def _ref(pr: int) -> str:
    return f"refs/pr/{pr}"


def list_files(repo: str, rev: Revision) -> frozenset[str]:
    """Every file path of the dataset ``repo`` at ``rev``."""
    return frozenset(Hub().list_repo_files(repo, revision=rev))


def download(
    repo: str, path: str, rev: str | None = None, dest: Path | None = None, repo_type: str = "dataset"
) -> Path:
    """Download one file of ``repo`` at ``rev`` (default: main) and return its local path.

    The file goes to ``dest``, or to the Hub cache, where a second call finds it without downloading.
    """
    return Hub().download(repo, path, revision=rev, dest=dest, repo_type=repo_type)


def snapshot(
    repo: str, rev: Revision, dest: Path | None, patterns: list[str], repo_type: str = "dataset"
) -> Path:
    """Download the files of ``repo`` at ``rev`` matching ``patterns`` into ``dest``, or to the Hub cache."""
    return Hub().snapshot(repo, patterns, revision=rev, dest=dest, repo_type=repo_type)


def count_rows(repo: str, rev: Revision, folder: str) -> int:
    """The rows of the Parquet files of ``folder`` in the dataset ``repo`` at ``rev``.

    Only each file's footer is read, not its data.
    """
    files = sorted(list_files(repo, rev))
    names = [name for name in files if name.startswith(f"{folder}/") and name.endswith(".parquet")]
    return sum(_rows_of(f"datasets/{repo}@{rev}/{name}") for name in counted(names, f"files of {folder}"))


def _rows_of(path: str) -> int:
    """The rows of one remote Parquet file, from its footer."""

    def read() -> int:
        with Hub().open(path) as file:
            return int(pq.read_metadata(file).num_rows)

    return retry.retry(read)


# Columns that lie close together in a row group are read in one request, with what is between them: the Hub
# limits the requests, not the bytes.
_IN_ONE_REQUEST = ds.ParquetFileFormat(  # ty: ignore[possibly-missing-attribute]
    default_fragment_scan_options=ds.ParquetFragmentScanOptions(  # ty: ignore[possibly-missing-attribute]
        pre_buffer=True, cache_options=pa.CacheOptions(hole_size_limit=2**20, range_size_limit=2**25)
    )
)


def read_table(
    repo: str,
    rev: Revision,
    path: str,
    *,
    columns: list[str] | None = None,
    where: ds.Expression | None = None,
) -> pa.Table:
    """The rows ``where`` of one Parquet file of the dataset ``repo`` at ``rev``, with these ``columns``.

    Only what they need is downloaded. The columns of ``where`` are read first, then the rest of the row
    groups that hold such a row.
    """

    def read() -> pa.Table:
        with Hub().open(f"datasets/{repo}@{rev}/{path}") as file:
            table = _IN_ONE_REQUEST.make_fragment(file)
            if where is None:
                return table.to_table(columns=columns)
            groups = [group for group in table.split_by_row_group(where) if group.count_rows(filter=where)]
            empty = table.physical_schema.empty_table()
            return pa.concat_tables(
                [empty.select(columns or empty.column_names)]
                + [group.to_table(columns=columns, filter=where) for group in groups]
            )

    return retry.retry(read)


EXTRA_UNITS = (
    "labels", "polygons", "embeddings", "embeddings_en", "assets", "stac",
)  # fmt: skip


ROOT_FILES = ("README.md", "CITATION.cff")  # the card and its citation, committed together after the data


def upload_units(folder: Path) -> list[str]:
    """Commit units: each data source, labels, polygons, vectors, assets, STAC; then the card and citation."""
    dirs = [*sorted(folder.glob("data/*")), *(folder / unit for unit in EXTRA_UNITS)]
    return [str(d.relative_to(folder)) for d in dirs if d.is_dir()]


def publish_space(app: Path, space: str, files: Sequence[str]) -> str:
    """Open a pull request with the ``files`` (glob patterns) of ``app`` on ``space``; returns its URL."""
    return Hub().publish_space(app, space, files, "App")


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

    ``path_in_repo`` puts the files in that folder of the repo. Files of that folder that match ``replaces``
    and are not in ``folder`` are deleted. A folder that breaks its data contracts (each file a table of its
    own with ``per_file``) raises ``pampa_common.contracts.ContractError`` before anything is sent.
    """
    contracts.enforce(folder, per_file=per_file)
    hub = Hub()
    hub.create_dataset(repo_id)
    info = hub.upload_folder(
        folder, repo_id, commit_message=message, path_in_repo=path_in_repo, delete_patterns=replaces
    )
    return info.pr_url or info.commit_url


def propose(folder: Path, repo_id: str, title: str, drop: Iterable[str] = ()) -> str:
    """Upload ``folder`` to a new pull request of the dataset repo, for review; returns its URL.

    One commit per unit, then one for the card and its citation. The pull request is a draft, which cannot be
    merged, until the last one. A unit replaces what the Hub holds under its name, except ``labels``: each
    labelling round is kept, so publishing a release never removes a round that is already there.

    ``drop``: names in ``folder`` deleted first, so the pull request leaves them out (the release's own). What
    is left must keep its data contracts (``contracts.enforce``), or no pull request is opened.
    """
    for name in drop:
        _delete(folder / name)
    contracts.enforce(folder)
    hub = Hub()
    pull = hub.open_pull_request(repo_id, title)
    units = upload_units(folder)
    for done, unit in enumerate(units, start=1):
        hub.upload_folder(
            folder / unit,
            repo_id,
            commit_message=f"Upload {unit}",
            path_in_repo=unit,
            delete_patterns=[] if unit == "labels" else ["*"],
            revision=pull,
        )
        say(f"committed {unit} to {repo_id} ({done}/{len(units)})")
    card = [CommitOperationAdd(name, folder / name) for name in ROOT_FILES]
    hub.create_commit(repo_id, card, commit_message="Update dataset card and citation", revision=pull)
    say(f"committed the card and its citation to {repo_id}")
    return hub.ready(repo_id, pull)


def _delete(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def open_pull_request(repo: str, title: str) -> int:
    """Open an empty pull request, a draft, on the dataset ``repo``; returns its number."""
    return int(Hub().open_pull_request(repo, title).rpartition("/")[2])


def commit_to_pr(repo: str, pr: int, operations: Sequence[CommitOperation], message: str) -> None:
    """One commit of ``operations`` to pull request ``pr`` of the dataset ``repo``."""
    Hub().create_commit(repo, operations, commit_message=message, revision=_ref(pr))
    say(f"committed {message!r} to {repo} pull request {pr}")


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
    commit_to_pr(repo, pr, operations(files, []), message)


def publish_files(repo: str, files: Mapping[str, Path], message: str) -> str:
    """Open a pull request that puts ``files`` (path -> local file) in ``repo``; returns its URL."""
    adds = [CommitOperationAdd(path, file) for path, file in files.items()]
    info = Hub().create_commit(repo, adds, commit_message=message)
    return info.pr_url or info.commit_url
