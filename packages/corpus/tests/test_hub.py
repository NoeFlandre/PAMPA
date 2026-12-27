from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from huggingface_hub import CommitOperationCopy, CommitOperationDelete

from pampa_corpus import contracts, hub


class _FakeApi:
    """Records every call with all its arguments."""

    def __init__(self, tags=(), status="draft"):
        self.calls = []
        self.tags = tags
        self.status = status

    def create_repo(self, *args, **kwargs):
        self.calls.append(("create_repo", args, kwargs))
        return f"https://hf.co/datasets/{args[0]}"

    def upload_folder(self, *args, **kwargs):
        self.calls.append(("upload_folder", args, kwargs))
        return SimpleNamespace(pr_url="https://hf.co/pr/1" if kwargs.get("create_pr") else None)

    def create_commit(self, *args, **kwargs):
        ops = [(type(op).__name__, op.path_in_repo, op.path_or_fileobj) for op in kwargs.pop("operations")]
        self.calls.append(("create_commit", args, {**kwargs, "operations": ops}))

    def create_pull_request(self, *args, **kwargs):
        self.calls.append(("create_pull_request", args, kwargs))
        return SimpleNamespace(git_reference="refs/pr/3", url="https://hf.co/datasets/me/d/discussions/3")

    def change_discussion_status(self, *args, **kwargs):
        self.calls.append(("change_discussion_status", args, kwargs))

    def get_discussion_details(self, *args, **kwargs):
        self.calls.append(("get_discussion_details", args, kwargs))
        return SimpleNamespace(status=self.status)

    def merge_pull_request(self, *args, **kwargs):
        self.calls.append(("merge_pull_request", args, kwargs))

    def create_tag(self, *args, **kwargs):
        self.calls.append(("create_tag", args, kwargs))

    def list_repo_refs(self, *args, **kwargs):
        self.calls.append(("list_repo_refs", args, kwargs))
        return SimpleNamespace(tags=[SimpleNamespace(name=name) for name in self.tags])


def _out(tmp_path):
    for d in ["data/wikipedia/fra_Latn", "data/website/eng_Latn", "polygons", "assets"]:
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "README.md").write_text("card")
    (tmp_path / "CITATION.cff").write_text("cff-version: 1.2.0")
    return tmp_path


def test_upload_units_order(tmp_path):
    assert hub.upload_units(_out(tmp_path)) == [
        "data/website",
        "data/wikipedia",
        "polygons",
        "assets",
    ]


def test_upload_units_add_the_vector_folders_before_assets(tmp_path):
    out = _out(tmp_path)
    for d in ["embeddings_en", "embeddings"]:
        (out / d).mkdir()
    assert hub.upload_units(out)[-4:] == ["polygons", "embeddings", "embeddings_en", "assets"]


def test_upload_units_publish_the_stac_collection_with_the_assets(tmp_path):
    out = _out(tmp_path)
    (out / "stac").mkdir()
    assert hub.upload_units(out)[-2:] == ["assets", "stac"]


def test_upload_units_skip_missing_folders(tmp_path):
    (tmp_path / "data" / "website").mkdir(parents=True)
    assert hub.upload_units(tmp_path) == ["data/website"]


def test_upload_units_publish_the_labels_after_the_data(tmp_path):
    out = _out(tmp_path)
    (out / "labels" / "lfm25-dspark-p2fb4856").mkdir(parents=True)
    assert hub.upload_units(out)[:3] == ["data/website", "data/wikipedia", "labels"]


def test_snapshot(tmp_path, monkeypatch):
    seen = {}

    def fake(repo, **kwargs):
        seen.update(kwargs, repo=repo)
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", fake)
    assert hub.snapshot("me/d", hub.Revision("v1"), tmp_path, ["data/*"]) == tmp_path
    assert seen == {
        "repo": "me/d",
        "repo_type": "dataset",
        "revision": "v1",
        "local_dir": tmp_path,
        "allow_patterns": ["data/*"],
    }
    hub.snapshot("me/m", hub.Revision("v1"), None, ["config.json"], repo_type="model")
    assert (seen["repo_type"], seen["local_dir"]) == ("model", None)


def test_revision_and_list_files(monkeypatch):
    seen = []

    class Info:
        sha = "abc"

    class Api:
        def dataset_info(self, repo):
            seen.append(("info", repo))
            return Info()

        def list_repo_files(self, repo, repo_type, revision):
            seen.append(("files", repo, repo_type, revision))
            return ["a", "b"]

    monkeypatch.setattr(hub, "HfApi", Api)
    assert hub.revision("me/d") == "abc"
    assert hub.list_files("me/d", hub.Revision("abc")) == frozenset({"a", "b"})
    assert seen == [("info", "me/d"), ("files", "me/d", "dataset", "abc")]


def test_download(tmp_path, monkeypatch):
    seen = {}

    def fake(repo, path, **kwargs):
        seen.update(kwargs, repo=repo, path=path)
        return str(tmp_path / path)

    monkeypatch.setattr(hub, "hf_hub_download", fake)
    assert hub.download("me/d", "x.parquet", "abc", tmp_path) == Path(tmp_path / "x.parquet")
    assert seen == {
        "repo": "me/d",
        "path": "x.parquet",
        "repo_type": "dataset",
        "revision": "abc",
        "local_dir": tmp_path,
    }


def test_revision_of(monkeypatch):
    seen = []

    class Info:
        sha = "def"

    class Api:
        def dataset_info(self, repo, revision):
            seen.append(("info", repo, revision))
            return Info()

    monkeypatch.setattr(hub, "HfApi", Api)
    assert hub.revision_of("me/d", "v1.0") == "def"
    assert seen == [("info", "me/d", "v1.0")]


def test_propose_uploads_to_a_new_pull_request(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    assert hub.propose(out, "me/d", "Add translations") == "https://hf.co/datasets/me/d/discussions/3"
    assert api.calls[0] == (
        "create_pull_request",
        ("me/d",),
        {"title": "Add translations", "repo_type": "dataset"},
    )
    folders = [
        (
            "upload_folder",
            (),
            {
                "repo_id": "me/d",
                "repo_type": "dataset",
                "folder_path": out / unit,
                "path_in_repo": unit,
                "delete_patterns": "*",
                "commit_message": f"Upload {unit}",
                "revision": "refs/pr/3",
            },
        )
        for unit in hub.upload_units(out)
    ]
    card = {
        "repo_id": "me/d",
        "repo_type": "dataset",
        "operations": [
            ("CommitOperationAdd", "README.md", str(out / "README.md")),
            ("CommitOperationAdd", "CITATION.cff", str(out / "CITATION.cff")),
        ],
        "commit_message": "Update dataset card and citation",
        "revision": "refs/pr/3",
    }
    assert api.calls[1:] == [*folders, ("create_commit", (), card)]


def test_release_opens_a_draft_merges_then_tags(monkeypatch):
    api = _FakeApi(tags=["v1.0", "v1.1"], status="draft")
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    hub.release("me/d", 3, "v1.2")
    assert api.calls == [
        ("list_repo_refs", ("me/d",), {"repo_type": "dataset"}),
        ("get_discussion_details", ("me/d", 3), {"repo_type": "dataset"}),
        ("change_discussion_status", ("me/d", 3, "open"), {"repo_type": "dataset"}),
        ("merge_pull_request", ("me/d", 3), {"repo_type": "dataset"}),
        ("create_tag", ("me/d",), {"tag": "v1.2", "repo_type": "dataset"}),
    ]


def test_release_merges_an_open_pull_request_without_reopening_it(monkeypatch):
    api = _FakeApi(tags=["v1.0"], status="open")
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    hub.release("me/d", 14, "v2.1")
    assert ("change_discussion_status", ("me/d", 14, "open"), {"repo_type": "dataset"}) not in api.calls
    assert ("merge_pull_request", ("me/d", 14), {"repo_type": "dataset"}) in api.calls


def test_release_refuses_a_tag_that_exists_before_merging_anything(monkeypatch):
    api = _FakeApi(tags=["v1.0", "v1.4"])
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    with pytest.raises(ValueError, match=r"already has the tag v1\.4"):
        hub.release("me/d", 9, "v1.4")
    assert api.calls == [("list_repo_refs", ("me/d",), {"repo_type": "dataset"})]


def test_propose_drops_the_given_folders_and_files_before_uploading(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    (out / "notes.txt").write_text("x")
    hub.propose(out, "me/d", "Add translations", drop=("polygons", "notes.txt", "missing"))
    assert not (out / "polygons").exists()
    assert not (out / "notes.txt").exists()
    assert (out / "assets").is_dir()
    assert (out / "README.md").is_file()
    uploaded = [kwargs["path_in_repo"] for name, _, kwargs in api.calls if name == "upload_folder"]
    assert "polygons" not in uploaded
    assert "assets" in uploaded


def test_labels_upload_keeps_the_rounds_already_on_the_hub(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    (out / "labels" / "lfm25-dspark-p2fb4856").mkdir(parents=True)
    hub.propose(out, "me/d", "Add")
    uploads = [c for c in api.calls if c[0] == "upload_folder" and c[2]["path_in_repo"] == "labels"]
    assert uploads[0][2]["delete_patterns"] is None


def test_an_upload_says_how_far_it_is(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(hub, "HfApi", _FakeApi)
    monkeypatch.setattr(hub, "say", said.append)
    out = _out(tmp_path)
    units = hub.upload_units(out)
    hub.propose(out, "me/d", "Add")
    assert said[: len(units) + 1] == [
        *(f"committed {unit} to me/d ({i}/{len(units)})" for i, unit in enumerate(units, start=1)),
        "committed the card and its citation to me/d",
    ]


class _RefusedError(Exception):
    """A Hub error: the server's answer, with its status, is ``response``."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.response = type("Answer", (), {"status_code": status, "headers": {}})()


def _api_failing(*errors: Exception) -> tuple[type, list[Any]]:
    """An ``HfApi`` whose commits raise ``errors`` in turn, then succeed; and the commits it made."""
    left, seen = list(errors), []

    class Api:
        def create_commit(self, repo, operations, repo_type, revision, commit_message):
            if left:
                raise left.pop(0)
            seen.append((repo, operations, repo_type, revision, commit_message))

    return Api, seen


OP = CommitOperationDelete("old.parquet")


def test_commit_to_pr_waits_out_a_rate_limit_and_a_racing_commit(monkeypatch):
    slept = []
    monkeypatch.setattr(hub.retry.time, "sleep", slept.append)
    api, seen = _api_failing(_RefusedError(429), _RefusedError(412), _RefusedError(409))
    monkeypatch.setattr(hub, "HfApi", api)
    said = []
    monkeypatch.setattr(hub, "say", lambda *parts: said.append(parts))
    hub.commit_to_pr("me/d", 7, [OP], "message")
    assert seen == [("me/d", [OP], "dataset", "refs/pr/7", "message")]
    assert slept == [60, 120, 240]
    assert said == [("committed 'message' to me/d pull request 7",)]


def test_commit_to_pr_raises_a_refusal_at_once(monkeypatch):
    monkeypatch.setattr(hub.retry.time, "sleep", lambda _: pytest.fail("waited"))
    api, seen = _api_failing(_RefusedError(403))
    monkeypatch.setattr(hub, "HfApi", api)
    with pytest.raises(_RefusedError, match="403"):
        hub.commit_to_pr("me/d", 7, [OP], "message")
    assert seen == []


def _broken(out):
    rows = out / "data" / "website" / "eng_Latn"
    pl.DataFrame({"id": ["a", "a"], "lat": [1.0, None]}).write_parquet(rows / "train-00000-of-00001.parquet")
    return out


def test_a_release_that_breaks_its_contracts_is_never_pushed(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    with pytest.raises(contracts.ContractError, match="data/website/eng_Latn: lat: 1 null"):
        hub.propose(_broken(_out(tmp_path)), "me/d", "Add")
    assert api.calls == []


def test_open_pull_request_returns_its_number(monkeypatch):
    class Api:
        def create_pull_request(self, repo, title, repo_type):
            assert (repo, title, repo_type) == ("me/d", "staging", "dataset")
            return SimpleNamespace(num=12)

    monkeypatch.setattr(hub, "HfApi", Api)
    assert hub.open_pull_request("me/d", "staging") == 12


def test_add_to_pr_commits_each_file_at_its_path(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(hub, "commit_to_pr", lambda *a: seen.append(a))
    (tmp_path / "x.parquet").write_bytes(b"x")
    hub.add_to_pr("me/d", 7, {"repair/x.parquet": tmp_path / "x.parquet"}, "message")
    ((repo, pr, (op,), message),) = seen
    assert (repo, pr, op.path_in_repo, op.path_or_fileobj, message) == (
        "me/d",
        7,
        "repair/x.parquet",
        str(tmp_path / "x.parquet"),
        "message",
    )


def test_operations_add_then_delete(tmp_path):
    (tmp_path / "new.parquet").write_bytes(b"x")
    ops = hub.operations({"a/new.parquet": tmp_path / "new.parquet"}, ["a/gone"])
    assert [(type(op).__name__, op.path_in_repo) for op in ops] == [
        ("CommitOperationAdd", "a/new.parquet"),
        ("CommitOperationDelete", "a/gone"),
    ]


def test_operations_copy_files_already_on_the_hub_before_deleting(tmp_path):
    (tmp_path / "new.parquet").write_bytes(b"x")
    ops = hub.operations({"a/new.parquet": tmp_path / "new.parquet"}, ["a/old"], copies={"a/moved": "a/old"})
    assert [(type(op).__name__, op.path_in_repo) for op in ops] == [
        ("CommitOperationAdd", "a/new.parquet"),
        ("CommitOperationCopy", "a/moved"),
        ("CommitOperationDelete", "a/old"),
    ]
    copy = ops[1]
    assert isinstance(copy, CommitOperationCopy)
    assert copy.src_path_in_repo == "a/old"


def test_pull_request_revision_is_its_head_commit(monkeypatch):
    monkeypatch.setattr(hub, "revision_of", lambda repo, ref: hub.Revision(f"{repo}@{ref}"))
    assert hub.pull_request_revision("me/d", 3) == "me/d@refs/pr/3"


def test_publish_space_opens_a_pull_request_on_a_zerogpu_gradio_space(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    assert hub.publish_space(tmp_path, "me/s", ("app.py", "*.js")) == "https://hf.co/pr/1"
    assert api.calls == [
        (
            "create_repo",
            ("me/s",),
            {
                "repo_type": "space",
                "space_sdk": "gradio",
                "space_hardware": hub.SpaceHardware.ZERO_A10G,
                "exist_ok": True,
            },
        ),
        (
            "upload_folder",
            (),
            {
                "folder_path": tmp_path,
                "repo_id": "me/s",
                "repo_type": "space",
                "allow_patterns": ["app.py", "*.js"],
                "delete_patterns": ["app.py", "*.js"],
                "ignore_patterns": hub.BYTECODE,
                "commit_message": "App",
                "create_pr": True,
            },
        ),
    ]


def test_publish_snapshot_opens_a_pull_request_replacing_what_it_names(tmp_path, monkeypatch):
    api = _FakeApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    out = _out(tmp_path)
    assert hub.publish_snapshot(out, "me/d", "Explorer data", replaces=["*.parquet"]) == "https://hf.co/pr/1"
    assert api.calls == [
        ("create_repo", ("me/d",), {"repo_type": "dataset", "exist_ok": True}),
        (
            "upload_folder",
            (),
            {
                "folder_path": out,
                "path_in_repo": "",
                "repo_id": "me/d",
                "repo_type": "dataset",
                "commit_message": "Explorer data",
                "delete_patterns": ["*.parquet"],
                "create_pr": True,
            },
        ),
    ]


def test_count_rows_adds_the_footers_of_a_folder_s_parquet_files(tmp_path, monkeypatch):
    folder = tmp_path / "datasets" / "me" / "d@abc" / "embeddings"
    folder.mkdir(parents=True)
    pl.DataFrame({"x": [1, 2, 3]}).write_parquet(folder / "0.parquet")
    pl.DataFrame({"x": [4]}).write_parquet(folder / "1.parquet")
    files = {
        "embeddings/0.parquet",
        "embeddings/1.parquet",
        "embeddings/README.md",
        "embeddings_en/0.parquet",
    }
    monkeypatch.setattr(hub, "list_files", lambda repo, rev: {("me/d", "abc"): frozenset(files)}[(repo, rev)])
    waits = []
    monkeypatch.setattr(hub.PACER, "wait", lambda: waits.append(1))

    class Remote:
        def open(self, path, block_size):
            assert block_size == hub.FOOTER_BYTES
            return (tmp_path / path).open("rb")

    monkeypatch.setattr(hub, "HfFileSystem", Remote)
    assert hub.count_rows("me/d", hub.Revision("abc"), "embeddings") == 4
    assert len(waits) == 2
