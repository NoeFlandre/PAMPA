"""``pampa_common.hub`` against a Hub that fails, slows down and cuts off (``fake_hub``)."""

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from fake_hub import CUT, LOST, httpx2, serve
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError
from huggingface_hub.utils import _http, get_session

from pampa_common import hub, made_by, parquet, retry
from pampa_common.failures import CannotRunError

DATA = "me/data"
CARD = b"# Card\n"


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """The waits of the retries, which take no time here."""
    slept: list[float] = []
    monkeypatch.setattr(retry.time, "sleep", slept.append)
    return slept


@pytest.fixture
def fake(monkeypatch):
    """A fake Hub with one dataset, behind the real client."""
    with serve(monkeypatch) as found:
        found.publish(
            DATA, {"README.md": CARD, "data/a.parquet": b"a", "data/b.parquet": b"b", "notes.txt": b"n"}
        )
        yield found


def _table() -> bytes:
    """A Parquet file that says which code made it."""
    pl.DataFrame({"x": [1]}).write_parquet(file := io.BytesIO(), metadata={"code_commit": "0123abc"})
    return file.getvalue()


TABLE = _table()


@pytest.fixture(autouse=True)
def _in_a_job(monkeypatch):
    """The commit that a job exports, and nothing read by the test before."""
    monkeypatch.setenv("CODE_COMMIT", "0123abc")
    made_by.forget()


def _add(path: str, content: bytes | None = None) -> CommitOperationAdd:
    """An upload: a table that says what made it, or any other file."""
    return CommitOperationAdd(path, content or (TABLE if path.endswith(".parquet") else b"new"))


# --- Commits go to a pull request --------------------------------------------------------------------------


def test_the_first_commit_opens_a_pull_request_and_the_next_ones_join_it(fake, capsys):
    door = hub.Hub()
    first = door.create_commit(DATA, [_add("x.txt")], commit_message="One")
    second = door.create_commit(DATA, [_add("y.txt")], commit_message="Two")
    assert fake.pulls(DATA) == [(1, "One", "open")]
    assert {"x.txt", "y.txt"} <= fake.files(DATA, "refs/pr/1").keys()
    assert "x.txt" not in fake.files(DATA)
    assert first.pr_url == "https://huggingface.co/datasets/me/data/discussions/1"
    assert second.pr_url is None
    assert capsys.readouterr().out.count("opened https://huggingface.co/datasets/me/data/discussions/1") == 1


def test_a_commit_joins_the_pull_request_it_names(fake):
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    hub.Hub({DATA: pull}).create_commit(DATA, [_add("x.txt")], commit_message="One")
    hub.Hub().create_commit(DATA, [_add("y.txt")], commit_message="Two", revision=pull)
    assert fake.pulls(DATA) == [(1, "Shared", "draft")]
    assert {"x.txt", "y.txt"} <= fake.files(DATA, pull).keys()


def test_a_commit_that_asks_for_a_pull_request_of_its_own_gets_it(fake):
    door = hub.Hub({DATA: hub.Hub().open_pull_request(DATA, "Shared")})
    door.create_commit(DATA, [_add("x.txt")], commit_message="Alone", create_pr=True)
    assert "x.txt" in fake.files(DATA, "refs/pr/2")
    assert door.pull_requests == {DATA: "refs/pr/1"}


@pytest.mark.parametrize("branch", ["main", "refs/heads/main", "v1.0", "refs/pr/1/x", "a/refs/pr/1"])
def test_a_commit_to_anything_but_a_pull_request_is_refused_before_it_is_sent(fake, branch):
    with pytest.raises(ValueError, match=f"{DATA}: a commit goes to a pull request"):
        hub.Hub().create_commit(DATA, [_add("x.txt")], commit_message="One", revision=branch)
    assert fake.requests == []


def test_nothing_merges_tags_or_deletes_a_repository():
    names = {name for name in dir(hub.Hub) if not name.startswith("_")}
    assert not {name for name in names if "merge" in name or "tag" in name or "delete" in name}


# --- A commit lands once -----------------------------------------------------------------------------------


@pytest.mark.parametrize("failure", [429, 500, 503, 409, 412, CUT])
def test_a_commit_that_did_not_land_is_sent_again(fake, waits, failure):
    fake.fail("commit", failure, failure)
    hub.Hub().create_commit(DATA, [_add("x.txt")], commit_message="One")
    assert fake.messages(DATA) == ["One"]
    assert fake.pulls(DATA) == [(1, "One", "open")]
    assert waits == [60, 120]


def test_a_large_file_that_the_hub_does_not_take_is_sent_again(fake):
    """Longer than huggingface_hub does by itself."""
    fake.fail("upload", *[503] * 8)
    hub.Hub().create_commit(DATA, [_add("data/c.parquet")], commit_message="One")
    assert fake.files(DATA, "refs/pr/1")["data/c.parquet"] == TABLE


def test_a_commit_whose_answer_is_lost_is_not_sent_twice(fake, capsys):
    fake.fail("commit", LOST)
    operations = [
        _add("README.md", b"# New\n"),
        _add("data/c.parquet"),
        CommitOperationDelete("data/a.parquet"),
    ]
    info = hub.Hub().create_commit(DATA, operations, commit_message="One")
    assert fake.count("commit") == 1
    assert fake.pulls(DATA) == [(1, "One", "open")]
    assert (info.pr_revision, info.oid) == ("refs/pr/1", fake.repos["datasets/me/data"].refs["refs/pr/1"])
    assert info.commit_url == f"https://huggingface.co/datasets/me/data/commit/{info.oid}"
    assert (info.commit_message, info.commit_description) == ("One", "")
    assert "only its answer was lost" in capsys.readouterr().out


def test_a_lost_answer_on_a_shared_pull_request_names_no_new_one(fake):
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    fake.fail("commit", LOST)
    info = hub.Hub({DATA: pull}).create_commit(
        DATA, [CommitOperationDelete("notes.txt")], commit_message="One"
    )
    assert info.pr_url is None
    assert fake.messages(DATA) == ["One"]


def test_a_commit_that_lands_late_is_found_when_its_second_try_is_refused(fake, monkeypatch):
    """The Hub answers 500, still works on the commit, and has it only once the next try is on its way."""
    looked = []
    real = hub._Sending._landed

    def late(sending):
        looked.append(sending)
        return None if len(looked) == 1 else real(sending)

    monkeypatch.setattr(hub._Sending, "_landed", late)
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    fake.fail("commit", LOST)
    hub.Hub({DATA: pull}).create_commit(DATA, [CommitOperationDelete("notes.txt")], commit_message="One")
    assert fake.count("commit") == 2  # the second try is refused: the file is already deleted
    assert fake.messages(DATA) == ["One"]


def test_the_same_message_from_another_job_is_not_taken_for_this_commit(fake):
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    hub.Hub({DATA: pull}).create_commit(DATA, [_add("other.txt")], commit_message="Embeddings")
    fake.fail("commit", CUT)
    hub.Hub({DATA: pull}).create_commit(DATA, [_add("mine.txt")], commit_message="Embeddings")
    assert {"other.txt", "mine.txt"} <= fake.files(DATA, pull).keys()


def test_an_older_pull_request_of_the_same_name_is_not_taken_for_this_one(fake):
    hub.Hub().create_commit(DATA, [_add("x.txt")], commit_message="Weekly")
    fake.fail("commit", CUT)
    info = hub.Hub().create_commit(DATA, [_add("x.txt")], commit_message="Weekly")
    assert info.pr_revision == "refs/pr/2"


@pytest.mark.parametrize("already", [b"old", b"a"])
def test_a_copy_has_landed_only_when_its_new_path_has_the_content(fake, already):
    fake.publish(DATA, {"data/a.parquet": b"a", "data/z.parquet": already})
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    fake.fail("commit", LOST)
    copy = CommitOperationCopy("data/a.parquet", "data/z.parquet")
    hub.Hub({DATA: pull}).create_commit(
        DATA, [copy, CommitOperationDelete("data/a.parquet")], commit_message="Move"
    )
    assert fake.files(DATA, pull) == {"data/z.parquet": b"a"}
    assert fake.messages(DATA) == ["Move"]


def test_a_copy_over_an_older_file_is_sent_again_when_it_did_not_land(fake):
    fake.publish(DATA, {"data/a.parquet": b"a", "data/z.parquet": b"old"})
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    fake.fail("commit", CUT)
    copy = CommitOperationCopy("data/a.parquet", "data/z.parquet")
    hub.Hub({DATA: pull}).create_commit(DATA, [copy], commit_message="Copy")
    assert fake.files(DATA, pull)["data/z.parquet"] == b"a"


def test_a_copy_of_a_file_that_only_the_pull_request_has_is_found_after_a_lost_answer(fake, capsys):
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    door = hub.Hub({DATA: pull})
    door.create_commit(DATA, [_add("new.txt")], commit_message="Add")
    fake.fail("commit", LOST)
    door.create_commit(DATA, [CommitOperationCopy("new.txt", "again.txt")], commit_message="Copy")
    assert fake.messages(DATA) == ["Add", "Copy"]
    assert "'Copy' had landed" in capsys.readouterr().out


@pytest.mark.parametrize("path", ["data/", "notes.txt"])
def test_a_deletion_that_did_not_land_is_sent_again(fake, path):
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    fake.fail("commit", CUT)
    hub.Hub({DATA: pull}).create_commit(DATA, [CommitOperationDelete(path)], commit_message="Drop")
    assert not [name for name in fake.files(DATA, pull) if name.startswith(path)]


def test_a_file_deleted_and_written_in_one_commit_is_found_after_a_lost_answer(fake, capsys):
    fake.fail("commit", LOST)
    operations = [CommitOperationDelete("notes.txt"), _add("notes.txt")]
    hub.Hub().create_commit(DATA, operations, commit_message="Replace")
    assert fake.files(DATA, "refs/pr/1")["notes.txt"] == b"new"
    assert "'Replace' had landed" in capsys.readouterr().out


def test_a_copy_of_a_missing_file_fails(fake):
    copy = CommitOperationCopy("gone.parquet", "data/z.parquet")
    with pytest.raises(EntryNotFoundError):
        hub.Hub().create_commit(DATA, [copy], commit_message="Copy")


def test_a_refused_commit_is_raised_at_once(fake, waits):
    fake.fail("commit", 403)
    with pytest.raises(HfHubHTTPError, match="403"):
        hub.Hub().create_commit(DATA, [_add("x.txt")], commit_message="One")
    assert (fake.count("commit"), waits) == (1, [])


def test_a_commit_gives_up_after_its_attempts(fake, waits):
    fake.fail("commit", *[503] * 100)
    with pytest.raises(HfHubHTTPError, match="503"):
        hub.Hub().create_commit(DATA, [_add("x.txt")], commit_message="One")
    assert fake.count("commit") == hub.COMMIT_ATTEMPTS
    assert sum(waits) > 3600  # longer than the Hub's hourly commit limit
    assert fake.messages(DATA) == []


def test_a_commit_on_a_parent_lands_only_on_that_head(fake, waits):
    old = fake.publish(DATA, {"README.md": b"old"})
    fake.publish(DATA, {"README.md": b"newer"})
    with pytest.raises(hub.MovedError, match=f"moved since {old}"):
        hub.Hub().create_commit(DATA, [_add("README.md")], commit_message="Card", parent_commit=old)
    assert (fake.pulls(DATA), waits) == ([], [])


def test_a_commit_on_a_parent_whose_answer_is_lost_has_not_moved(fake):
    head = hub.Hub().revision(DATA)
    fake.fail("commit", LOST)
    info = hub.Hub().create_commit(DATA, [_add("README.md")], commit_message="Card", parent_commit=head)
    assert info.pr_revision == "refs/pr/1"


def test_many_paths_are_asked_for_in_several_requests(fake, monkeypatch):
    monkeypatch.setattr(hub, "PATHS_PER_REQUEST", 2)
    fake.fail("commit", LOST)
    hub.Hub().create_commit(DATA, [_add(f"{n}.txt") for n in range(5)], commit_message="Five")
    assert fake.count("paths") == 3


# --- Pull requests ----------------------------------------------------------------------------------------


def test_a_pull_request_is_a_draft_until_it_is_ready(fake):
    door = hub.Hub()
    pull = door.open_pull_request(DATA, "Large upload")
    assert fake.pulls(DATA) == [(1, "Large upload", "draft")]
    assert door.ready(DATA, pull) == "https://huggingface.co/datasets/me/data/discussions/1"
    door.ready(DATA, pull)
    assert fake.pulls(DATA) == [(1, "Large upload", "open")]
    assert fake.count("status") == 1


def test_a_pull_request_whose_answer_is_lost_is_not_opened_twice(fake, monkeypatch):
    hub.Hub().open_pull_request(DATA, "Staging")
    monkeypatch.setattr(hub.HfApi, "create_pull_request", _lost_once(hub.HfApi.create_pull_request))
    assert hub.Hub().open_pull_request(DATA, " Staging ") == "refs/pr/2"
    assert len(fake.pulls(DATA)) == 2
    listings = [r for r in fake.sent if r.method == "GET" and r.url.path.endswith("/discussions")]
    assert {listing.url.params.get("type") for listing in listings} == {"pull_request"}


def _lost_once(real):
    """``real``, whose first answer never arrives."""
    lost = []

    def call(*args, **options):
        answer = real(*args, **options)
        if not lost:
            lost.append(answer)
            raise ConnectionError("the answer was lost")
        return answer

    return call


# --- Folders ----------------------------------------------------------------------------------------------


def _folder(root: Path, *names: str) -> Path:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(TABLE if name.endswith(".parquet") else name.encode())
    return root


def test_a_folder_is_one_commit_that_replaces_what_it_names(fake, tmp_path):
    fake.publish(
        DATA, {"data/a.parquet": b"a", "data/keep.txt": b"k", "other/a.parquet": b"o", ".gitattributes": b""}
    )
    folder = _folder(tmp_path, "new.parquet", "x/__pycache__/y.pyc", ".cache/huggingface/z", "x/deep.txt")
    info = hub.Hub().upload_folder(
        folder, DATA, commit_message="Data", path_in_repo="data", delete_patterns=["*.parquet"]
    )
    assert info.pr_revision == "refs/pr/1"
    assert fake.files(DATA, "refs/pr/1").keys() == {
        "data/new.parquet", "data/x/deep.txt", "data/keep.txt", "other/a.parquet", ".gitattributes",
    }  # fmt: skip
    assert fake.messages(DATA) == ["Data"]


def test_a_folder_at_the_root_keeps_the_git_attributes_and_sends_only_what_is_allowed(fake, tmp_path):
    fake.publish(DATA, {"old.py": b"", ".gitattributes": b""})
    hub.Hub().upload_folder(
        _folder(tmp_path, "app.py", "secret.env"),
        DATA,
        commit_message="App",
        allow_patterns=["*.py"],
        delete_patterns=["*"],
    )
    assert fake.files(DATA, "refs/pr/1").keys() == {"app.py", ".gitattributes"}


def test_a_folder_joins_the_pull_request_it_names_and_reads_what_it_holds(fake, tmp_path):
    pull = hub.Hub().open_pull_request(DATA, "Release")
    hub.Hub().create_commit(DATA, [_add("data/c.parquet")], commit_message="C", revision=pull)
    fake.fail("commit", LOST)
    info = hub.Hub().upload_folder(
        _folder(tmp_path, "d.parquet"),
        DATA,
        commit_message="D",
        path_in_repo="data/",
        delete_patterns=["*"],
        revision=pull,
    )
    assert info.pr_url is None
    assert {name for name in fake.files(DATA, pull) if name.startswith("data/")} == {"data/d.parquet"}


def test_a_folder_is_sent_to_a_place_whose_name_starts_and_ends_with_a_capital_x(fake, tmp_path):
    hub.Hub().upload_folder(_folder(tmp_path, "d.txt"), DATA, commit_message="D", path_in_repo="XX/X")
    assert "XX/X/d.txt" in fake.files(DATA, "refs/pr/1")


def test_a_folder_that_names_no_pull_request_gets_one_of_its_own(fake, tmp_path):
    door = hub.Hub({DATA: hub.Hub().open_pull_request(DATA, "Shared")})
    info = door.upload_folder(_folder(tmp_path, "x.txt"), DATA, commit_message="Alone")
    assert info.pr_revision == "refs/pr/2"


def test_a_folder_without_patterns_deletes_nothing(fake, tmp_path):
    hub.Hub().upload_folder(_folder(tmp_path, "x.txt"), DATA, commit_message="X")
    assert fake.files(DATA, "refs/pr/1").keys() == {*fake.files(DATA), "x.txt"}
    assert fake.count("tree") == 0


def test_a_space_is_made_then_gets_its_files_in_a_pull_request(fake, tmp_path):
    app = _folder(tmp_path, "app.py", "tests/test_app.py", "assets/old.js")
    url = hub.Hub().publish_space(app, "me/space", ["app.py", "assets/*.js"], "App")
    assert url == "https://huggingface.co/spaces/me/space/discussions/1"
    assert fake.files("me/space", "refs/pr/1", "spaces").keys() == {"app.py", "assets/old.js"}
    assert fake.files("me/space", kind="spaces") == {}
    # Nothing changed on main: the same files again say where they are.
    fake.publish("me/space", fake.files("me/space", "refs/pr/1", "spaces"), "spaces")
    assert "/commit/" in hub.Hub().publish_space(app, "me/space", ["app.py", "assets/*.js"], "App")


def test_a_file_that_the_app_no_longer_has_is_deleted_from_its_space(fake, tmp_path):
    fake.publish("me/space", {"assets/gone.js": b"", "README.md": CARD}, "spaces")
    hub.Hub().publish_space(_folder(tmp_path, "app.py"), "me/space", ["app.py", "assets/*.js"], "App")
    assert fake.files("me/space", "refs/pr/1", "spaces").keys() == {"app.py", "README.md"}


def test_a_space_that_is_missing_is_a_gradio_one_on_zerogpu(monkeypatch, fake, tmp_path):
    made = []
    monkeypatch.setattr(hub.HfApi, "create_repo", lambda _, *args, **options: made.append((args, options)))
    fake.publish("me/space", {}, "spaces")
    hub.Hub().publish_space(_folder(tmp_path, "app.py"), "me/space", ["*"], "App")
    options = {"repo_type": "space", "space_sdk": "gradio", "space_hardware": "zero-a10g", "exist_ok": True}
    assert made == [(("me/space",), options)]


def test_a_dataset_is_made_unless_it_exists(fake):
    fake.fail("create", LOST)
    hub.Hub().create_dataset("me/new")
    hub.Hub().create_dataset(DATA)
    assert fake.files("me/new") == {}
    assert "README.md" in fake.files(DATA)


# --- Reads ------------------------------------------------------------------------------------------------


def test_a_revision_is_the_commit_a_reference_points_to(fake):
    main = fake.repos["datasets/me/data"].refs["main"]
    fake.fail("info", 503, CUT)
    assert hub.Hub().revision(DATA) == main
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    hub.Hub().create_commit(DATA, [_add("x.txt")], commit_message="X", revision=pull)
    assert hub.Hub().revision(DATA, pull) == fake.repos["datasets/me/data"].refs[pull] != main


def test_a_hub_that_stays_down_is_asked_for_minutes_then_the_read_fails(fake, waits, monkeypatch):
    monkeypatch.setenv("CI", "1")  # nobody watches: it asks more often
    fake.fail("info", *[503] * 100)
    with pytest.raises(HfHubHTTPError, match="503"):
        hub.Hub().revision(DATA)
    assert fake.count("info") == hub.READ_ATTEMPTS
    assert waits[:3] == [2, 4, 8]


def test_a_read_does_not_wait_for_ever_and_carries_the_token_of_the_job(fake, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "token"))
    (tmp_path / "token").write_text("hf_job")
    door = hub.Hub()
    door.revision(DATA)
    assert fake.sent[-1].extensions["timeout"]["read"] == hub.TIMEOUT_S
    door.read(DATA, "notes.txt", revision=door.revision(DATA))
    assert fake.sent[-1].extensions["timeout"]["read"] == hub.constants.HF_HUB_DOWNLOAD_TIMEOUT
    door.download(DATA, "notes.txt", dest=tmp_path)
    door.snapshot(DATA, ["data/*"], dest=tmp_path, workers=1)
    assert {request.headers.get("authorization") for request in fake.sent} == {"Bearer hf_job"}


def test_a_file_is_the_one_of_the_revision_asked_for(fake, tmp_path):
    old = hub.Hub().revision(DATA)
    fake.publish(DATA, {"notes.txt": b"changed"})
    assert hub.Hub().read(DATA, "notes.txt", revision=old) == b"n"
    assert hub.Hub().download(DATA, "notes.txt", revision=old, dest=tmp_path).read_bytes() == b"n"


def test_a_snapshot_downloads_as_many_files_at_once_as_asked(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(hub, "snapshot_download", lambda _, **options: asked.append(options) or str(tmp_path))
    hub.Hub().snapshot(DATA, ["*"], revision="0" * 40)
    hub.Hub().snapshot(DATA, ["*"], revision="0" * 40, workers=3)
    assert [options["max_workers"] for options in asked] == [8, 3]


def test_a_listing_stays_in_its_folder_unless_it_is_recursive(fake):
    fake.publish(DATA, {"a.txt": b"", "data/b.txt": b""})
    door = hub.Hub()
    assert [entry.path for entry in door.list_repo_tree(DATA)] == ["a.txt", "data"]
    assert [entry.path for entry in door.list_repo_tree(DATA, recursive=True)] == ["a.txt", "data/b.txt"]


def test_the_releases_of_a_dataset_are_its_tags(fake):
    refs = fake.repos["datasets/me/data"].refs
    refs["v1.0"] = refs["v1.1"] = refs["main"]
    fake.fail("refs", 503)
    assert hub.Hub().releases(DATA) == ["v1.0", "v1.1"]


def test_the_contents_of_a_version_tell_which_files_changed(fake):
    door = hub.Hub()
    before = door.contents(DATA, "main")
    door.create_commit(DATA, [_add("notes.txt")], commit_message="X")
    fake.fail("info", 503)
    after = door.contents(DATA, door.pull_requests[DATA])
    assert set(before) == set(door.list_repo_files(DATA, revision="main"))
    assert [path for path in after if after[path] != before[path]] == ["notes.txt"]
    with pytest.raises(hub.RevisionNotFoundError):
        door.contents(DATA, "gone")


def test_the_content_of_a_large_file_is_known_by_its_checksum(fake):
    path = "data/a.parquet"
    content = fake.files(DATA)[path]
    assert hub.Hub().contents(DATA, "main")[path] == hashlib.sha256(content).hexdigest()


def test_a_listing_is_the_pull_request_of_the_step_unless_it_names_a_revision(fake):
    door = hub.Hub()
    main = door.list_repo_files(DATA)
    door.create_commit(DATA, [_add("x.txt")], commit_message="X")
    assert set(door.list_repo_files(DATA)) - set(main) == {"x.txt"}
    assert door.list_repo_files(DATA, revision="main") == main
    assert "x.txt" in {entry.path for entry in door.list_repo_tree(DATA, recursive=True)}
    assert [e.path for e in door.list_repo_tree(DATA, path_in_repo="data", revision="main")] == [
        "data/a.parquet",
        "data/b.parquet",
    ]
    with pytest.raises(EntryNotFoundError):
        door.list_repo_tree(DATA, path_in_repo="nowhere")


def test_a_download_waits_out_a_hub_that_does_not_answer(fake, tmp_path):
    """Longer than huggingface_hub does by itself: it then calls the file missing from the cache."""
    fake.fail("file", *[503] * 20)
    path = hub.Hub().download(DATA, "notes.txt", revision="main", dest=tmp_path)
    assert (path, path.read_bytes()) == (tmp_path / "notes.txt", b"n")


def test_a_missing_file_is_raised_at_once(fake, waits, tmp_path):
    with pytest.raises(EntryNotFoundError):
        hub.Hub().download(DATA, "gone.txt", dest=tmp_path)
    assert waits == []


def test_a_model_file_is_downloaded_from_its_own_kind_of_repository(fake, tmp_path):
    fake.publish("me/model", {"w.bin": b"w"}, "models")
    assert hub.Hub().download("me/model", "w.bin", dest=tmp_path, repo_type="model").read_bytes() == b"w"


def test_a_snapshot_holds_the_files_that_match_at_the_revision(fake, tmp_path):
    old = hub.Hub().revision(DATA)
    fake.publish(DATA, {"data/a.parquet": b"changed"})
    fake.fail("info", CUT)
    folder = hub.Hub().snapshot(DATA, ["data/*"], revision=old, dest=tmp_path, workers=1)
    assert folder == tmp_path
    assert {p.name: p.read_bytes() for p in (tmp_path / "data").iterdir()} == {
        "a.parquet": b"a",
        "b.parquet": b"b",
    }
    assert not (tmp_path / "README.md").exists()


def _said(capsys) -> list[str]:
    """The lines of the log, without their time."""
    return [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]


def test_a_snapshot_says_how_many_files_it_has(fake, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("pampa_common.log.time.monotonic", iter(range(0, 6000, 60)).__next__)
    hub.Hub().snapshot(DATA, ["data/*"], dest=tmp_path, workers=1)
    assert _said(capsys) == [
        "files of me/data: started, 2 to do",
        "files of me/data: 1 of 2 in 1 min",
        "files of me/data: 2 of 2 in 2 min",
        "files of me/data: 2 done in 3 min",
    ]


def test_a_commit_says_when_it_starts_and_ends(fake, capsys):
    hub.Hub().create_commit(DATA, [_add("x.txt"), _add("y.txt")], commit_message="One")
    assert _said(capsys)[:2] == [
        "commit of 2 changes to me/data: started",
        "commit of 2 changes to me/data: done in 0 s",
    ]


def test_a_file_is_read_whole_in_one_request(fake):
    fake.fail("file", 429)
    assert hub.Hub().read(DATA, "notes.txt") == b"n"
    assert fake.count("file") == 2
    with pytest.raises(EntryNotFoundError):
        hub.Hub().read(DATA, "gone.txt")


def test_an_open_file_is_the_pull_request_of_the_step_unless_it_names_a_revision(monkeypatch):
    asked = []

    class Files:
        def __init__(self, token):
            asked.append(token)

        def open(self, path, mode):
            asked.append((path, mode))

        def info(self, path):
            asked.append(path)
            return {"size": 3}

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(hub, "HfFileSystem", Files)
    door = hub.Hub({DATA: "refs/pr/7"})
    monkeypatch.setattr(hub.Hub, "revision", lambda _, repo, ref, repo_type: f"{repo_type} {repo} at {ref}")
    door.open("datasets/me/data/a.parquet")
    door.open("datasets/me/data@v1/a.parquet")
    door.open("datasets/me/other/a.parquet")
    door.open("buckets/me/store/a.parquet")
    assert door.info("datasets/me/data/a.parquet") == {"size": 3}
    assert asked == [
        "hf_test", ("datasets/me/data@refs/pr/7/a.parquet", "rb"),
        "hf_test", ("datasets/me/data@v1/a.parquet", "rb"),
        "hf_test", ("datasets/me/other/a.parquet", "rb"),
        "hf_test", ("buckets/me/store/a.parquet", "rb"),
        "hf_test", "datasets/me/data@refs/pr/7/a.parquet",
    ]  # fmt: skip
    assert made_by.inputs() == [
        "me/data@dataset me/data at refs/pr/7",
        "me/data@dataset me/data at v1",
        "me/other@dataset me/other at main",
    ]


# --- What a step reads, and what a table must say -----------------------------------------------------------


def test_every_way_to_read_notes_the_commit(fake, tmp_path):
    old = fake.repos[f"datasets/{DATA}"].refs["main"]
    new = fake.publish(DATA, {"notes.txt": b"n"})
    model = fake.publish("me/model", {"w.bin": b"w"}, kind="models")
    door = hub.Hub()
    door.download(DATA, "notes.txt", revision=old)
    assert made_by.inputs() == [f"me/data@{old}"]
    for read in (
        lambda: door.download(DATA, "notes.txt"),
        lambda: door.download(DATA, "notes.txt", dest=tmp_path / "file"),
        lambda: door.snapshot(DATA, ["*"]),
        lambda: door.snapshot(DATA, ["*"], dest=tmp_path / "folder"),
        lambda: door.read(DATA, "notes.txt"),
        lambda: door.open(f"datasets/{DATA}@{new}/notes.txt"),
    ):
        made_by.forget()
        read()
        assert made_by.inputs() == [f"me/data@{new}"]
    door.download("me/model", "w.bin", repo_type="model")
    door.snapshot("me/model", ["*"], repo_type="model")
    assert made_by.inputs() == [f"me/data@{new}", f"models/me/model@{model}"]


def test_the_commit_of_a_branch_is_asked_once(fake, tmp_path):
    door = hub.Hub()
    for number in range(3):
        door.read(DATA, "notes.txt")
        door.download(DATA, "notes.txt", dest=tmp_path / str(number), revision=None)
    asked = [path for _, path in fake.requests if path.endswith(("/revision/main", DATA))]
    assert len(asked) <= 1


def test_without_a_network_a_branch_is_noted_by_its_name(monkeypatch):
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    hub.Hub()._note(DATA, "v5.3")
    assert made_by.inputs() == ["me/data@v5.3"]


def test_a_table_that_does_not_say_which_code_made_it_is_refused_before_it_is_sent(fake, tmp_path):
    local = tmp_path / "local.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(local)
    changed = CommitOperationAdd("data/changed.parquet", str(local))
    adds = [_add("x.txt"), _add("data/good.parquet"), CommitOperationAdd("data/new.parquet", local), changed]
    with pytest.raises(CannotRunError, match="nothing was sent, 2 tables are refused") as refused:
        hub.Hub().create_commit(DATA, adds, commit_message="One")
    assert str(refused.value).splitlines() == [
        "me/data: nothing was sent, 2 tables are refused",
        "data/new.parquet: it does not say which code made it. Write it with pampa_common.parquet",
        "data/changed.parquet: it does not say which code made it. Write it with pampa_common.parquet",
    ]
    assert refused.value.do == "Fix what each line says, then run the command again."
    assert fake.messages(DATA) == []
    hub.Hub().create_commit("me/data", adds[:2], commit_message="Two")
    assert fake.messages(DATA) == ["Two"]


def test_an_older_table_sent_again_as_it_is_passes_and_a_space_is_free(fake, tmp_path):
    local = tmp_path / "old.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(local)
    fake.publish(DATA, {"data/old.parquet": local.read_bytes(), "data/other.parquet": TABLE})

    def old(path: str = "data/old.parquet") -> CommitOperationAdd:
        return CommitOperationAdd(path, local)

    hub.Hub().create_commit(DATA, [old(), _add("x.txt")], commit_message="Same")
    assert fake.messages(DATA) == ["Same"]
    with pytest.raises(CannotRunError, match="1 tables are refused"):
        hub.Hub().create_commit(DATA, [old(), old("data/other.parquet")], commit_message="Not the same")
    fake.publish("me/space", {"app.py": b""}, kind="spaces")
    with pytest.warns(UserWarning, match="data file"):
        hub.Hub().create_commit("me/space", [old()], commit_message="Demo", repo_type="space")
    assert fake.messages("me/space", kind="spaces") == ["Demo"]


def test_an_older_table_that_only_the_pull_request_holds_passes_there(fake, monkeypatch, tmp_path):
    local = tmp_path / "old.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(local)
    pull = hub.Hub().open_pull_request(DATA, "Shared")
    with monkeypatch.context() as before_the_rule:
        before_the_rule.setattr(made_by, "problems", lambda _: {})
        hub.Hub().create_commit(
            DATA, [CommitOperationAdd("data/old.parquet", local)], commit_message="One", revision=pull
        )

    again = [CommitOperationAdd("data/old.parquet", local), _add("x.txt")]
    hub.Hub().create_commit(DATA, again, commit_message="Two", revision=pull)

    assert fake.messages(DATA) == ["One", "Two"]


# --- The limits, the time and the token -------------------------------------------------------------------


def test_every_file_request_is_paced_whichever_call_makes_it(fake, monkeypatch, tmp_path):
    paced = []
    monkeypatch.setattr(hub, "PACER", SimpleNamespace(wait=lambda: paced.append(1)))
    hub.Hub().snapshot(DATA, ["data/*"], revision=hub.Hub().revision(DATA), dest=tmp_path, workers=1)
    hub.Hub().read(DATA, "notes.txt")
    assert len(paced) == fake.count("file") > 2


def test_the_real_client_is_paced_and_does_not_wait_for_ever():
    _http.close_session()
    client = get_session()
    assert hub.pace in client.event_hooks["request"]
    assert client.timeout.read == hub.TIMEOUT_S


def test_the_pace_leaves_room_for_other_jobs():
    assert hub.REQUESTS_PER_SECOND * 300 <= 12_000 / 2


def test_the_token_is_the_environment_then_the_file_then_none(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    assert hub.token() is None
    (tmp_path / ".hf_token").write_text("from-home\n")
    assert hub.token() == "from-home"
    (tmp_path / "other").write_text("from-file\n")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "other"))
    assert hub.token() == "from-file"
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert hub.token() == "from-env"


# --- Buckets ----------------------------------------------------------------------------------------------


class _BucketApi:
    """The bucket calls of the Hub's client: files in memory, and ``fails`` makes the next batches fail."""

    def __init__(self):
        self.held, self.fails, self.calls = {}, [], []
        self.buckets: set[str] = set()  # the ones that were read

    def create_bucket(self, *args, **options):
        self.calls.append(("create", args, options))

    def delete_bucket(self, *args, **options):
        self.calls.append(("remove", args, options))

    def list_bucket_tree(self, bucket, prefix, *, recursive):
        self.buckets.add(bucket)
        assert recursive
        found = [SimpleNamespace(path=path, type="file") for path in self.held if path.startswith(prefix)]
        return iter([*found, SimpleNamespace(path=f"{prefix}x", type="directory")])

    def get_bucket_paths_info(self, bucket, paths):
        self.buckets.add(bucket)
        return iter([SimpleNamespace(path=path) for path in paths if path in self.held])

    def batch_bucket_files(self, bucket, add=(), delete=()):
        self.calls.append(("batch", bucket, [path for _, path in add], list(delete)))
        failure = self.fails.pop(0) if self.fails else None
        if failure == CUT:
            raise ConnectionError(failure)
        self.held |= {path: data for data, path in add}
        for path in delete:
            del self.held[path]
        if failure == LOST:
            raise ConnectionError(failure)

    def download_bucket_files(self, bucket, files, *, raise_on_missing_files):
        self.buckets.add(bucket)
        assert raise_on_missing_files
        for path, local in files:
            local.write_bytes(self.held[path])


@pytest.fixture
def bucket(monkeypatch, waits):
    api = _BucketApi()
    monkeypatch.setattr(hub, "HfApi", lambda token: api)
    return hub.Bucket("me/b"), api


def test_a_bucket_holds_the_files_it_is_given(bucket, tmp_path):
    store, api = bucket
    store.create()
    store.put([])
    store.delete([])
    api.fails = [CUT, LOST]
    store.put([(b"b", "work/b"), (b"a", "work/a")])
    assert store.files("work/") == ["work/a", "work/b"]
    store.get([("work/a", tmp_path / "a")])
    assert (tmp_path / "a").read_bytes() == b"a"
    assert api.buckets == {"me/b"}
    store.remove()
    batch = ("batch", "me/b", ["work/b", "work/a"], [])
    assert api.calls == [
        ("create", ("me/b",), {"private": True, "exist_ok": True}),
        batch, batch, batch,
        ("remove", ("me/b",), {"missing_ok": True}),
    ]  # fmt: skip


def test_a_job_takes_over_the_inputs_of_the_tables_of_its_bucket(bucket, tmp_path):
    store, _ = bucket
    made_by.note(DATA, "f" * 40)
    store.put([(parquet.to_bytes(pl.DataFrame({"x": [1]})), "work/a.parquet"), (b"{}", "plan.json")])
    made_by.forget()
    store.get([("plan.json", tmp_path / "plan.json"), ("work/a.parquet", tmp_path / "a.parquet")])
    assert made_by.inputs() == [f"{DATA}@{'f' * 40}"]


@pytest.mark.parametrize(("failure", "batches"), [(LOST, 1), (CUT, 2)])
def test_a_deletion_is_made_once(bucket, failure, batches):
    store, api = bucket
    api.held, api.fails = {"a": b"", "b": b""}, [failure]
    store.delete(["a", "b"])
    assert api.held == {}
    assert [(call[0], call[1]) for call in api.calls] == [("batch", "me/b")] * batches
    assert api.buckets == {"me/b"}


def test_only_the_repository_of_a_path_takes_the_pull_request():
    inside = f"datasets/{DATA}/copies/datasets/{DATA}/a.parquet"
    at = hub.Hub({DATA: "refs/pr/1"})._at(inside)
    assert at == f"datasets/{DATA}@refs/pr/1/copies/datasets/{DATA}/a.parquet"


@pytest.mark.parametrize(("job", "waited"), [(None, 62), ("OAR_JOB_ID", 1410), ("CI", 1410)])
def test_a_person_waits_a_minute_for_a_lost_hub_and_a_job_waits_longer(fake, waits, monkeypatch, job, waited):
    for name in ("OAR_JOB_ID", "CI"):
        monkeypatch.delenv(name, raising=False)
    if job:
        monkeypatch.setenv(job, "1")
    fake.fail("info", *[CUT] * hub.READ_ATTEMPTS)
    with pytest.raises(httpx2.ConnectError):
        hub.Hub().revision(DATA)
    assert sum(waits) == waited
