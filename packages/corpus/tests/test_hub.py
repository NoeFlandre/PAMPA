"""``pampa_corpus.hub`` against a fake Hub (``fake_hub``)."""

import io

import polars as pl
import pytest
from fake_hub import CUT, LOST, serve
from huggingface_hub import CommitOperationCopy
from pampa_common import parquet
from pampa_common.contracts import ContractError

from pampa_corpus import hub

REPO = "me/d"


@pytest.fixture
def fake(monkeypatch):
    """A fake Hub with one dataset, which holds an older release."""
    with serve(monkeypatch) as found:
        old = ["README.md", "data/website/old.parquet", "labels/round-1/a.parquet", "polygons/old.parquet"]
        found.publish(REPO, dict.fromkeys(old, b"old"))
        yield found


def _out(tmp_path):
    for d in ["data/wikipedia/fra_Latn", "data/website/eng_Latn", "polygons", "assets"]:
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "README.md").write_text("card")
    (tmp_path / "CITATION.cff").write_text("cff-version: 1.2.0")
    return tmp_path


@pytest.mark.parametrize(
    ("more", "units"),
    [
        ([], ["polygons", "assets"]),
        (["embeddings_en", "embeddings"], ["polygons", "embeddings", "embeddings_en", "assets"]),
        (["stac"], ["polygons", "assets", "stac"]),
        (["labels/lfm25-dspark-p2fb4856"], ["labels", "polygons", "assets"]),
    ],
)
def test_upload_units_order(tmp_path, more, units):
    out = _out(tmp_path)
    for folder in more:
        (out / folder).mkdir(parents=True)
    assert hub.upload_units(out) == ["data/website", "data/wikipedia", *units]


def test_upload_units_skip_missing_folders(tmp_path):
    (tmp_path / "data" / "website").mkdir(parents=True)
    assert hub.upload_units(tmp_path) == ["data/website"]


def test_a_revision_is_pinned_and_gives_its_own_files(fake, tmp_path):
    rev = hub.revision(REPO)
    fake.publish(REPO, {"README.md": b"new"})
    assert hub.revision(REPO) != rev
    assert hub.list_files(REPO, rev) == {
        "README.md", "data/website/old.parquet", "labels/round-1/a.parquet", "polygons/old.parquet",
    }  # fmt: skip
    assert hub.download(REPO, "README.md", rev, tmp_path / "one").read_bytes() == b"old"
    assert hub.download(REPO, "README.md", dest=tmp_path / "two").read_bytes() == b"new"
    assert hub.snapshot(REPO, rev, tmp_path / "all", ["data/*"]) == tmp_path / "all"
    assert (tmp_path / "all" / "data" / "website" / "old.parquet").read_bytes() == b"old"
    assert not (tmp_path / "all" / "README.md").exists()


def test_a_model_file_is_downloaded_from_a_model_repository(fake, tmp_path):
    fake.publish("me/model", {"model.bin": b"weights"}, "models")
    path = hub.download("me/model", "model.bin", "main", tmp_path, repo_type="model")
    assert path.read_bytes() == b"weights"
    folder = hub.snapshot("me/model", hub.Revision("main"), None, ["*.bin"], repo_type="model")
    assert (folder / "model.bin").read_bytes() == b"weights"


def test_files_are_added_to_a_pull_request_by_its_number(fake, tmp_path, capsys):
    parquet.save(tmp_path / "x.parquet", pl.DataFrame({"x": [1]}))
    pr = hub.open_pull_request(REPO, "staging")
    assert fake.pulls(REPO) == [(pr, "staging", "draft")]
    fake.fail("commit", 429, LOST)
    hub.add_to_pr(REPO, pr, {"data/x.parquet": tmp_path / "x.parquet"}, "message")
    assert "committed 'message' to me/d pull request 1" in capsys.readouterr().out
    assert fake.messages(REPO) == ["message"]
    staged = hub.pull_request_revision(REPO, pr)
    assert hub.list_files(REPO, staged) - hub.list_files(REPO, hub.revision(REPO)) == {"data/x.parquet"}


def test_propose_opens_a_pull_request_that_replaces_the_release(fake, tmp_path, capsys):
    out = _out(tmp_path)
    (out / "data" / "website" / "eng_Latn" / "new.txt").write_text("new")
    (out / "labels" / "round-2").mkdir(parents=True)
    (out / "labels" / "round-2" / "b.txt").write_text("b")
    (out / "polygons" / "new.txt").write_text("new")
    url = hub.propose(out, REPO, "Add translations")
    assert url == "https://huggingface.co/datasets/me/d/discussions/1"
    assert fake.pulls(REPO) == [(1, "Add translations", "open")]
    assert fake.files(REPO, "refs/pr/1") == {
        "README.md": b"card",
        "CITATION.cff": b"cff-version: 1.2.0",
        "data/website/eng_Latn/new.txt": b"new",
        "labels/round-1/a.parquet": b"old",  # each labelling round is kept
        "labels/round-2/b.txt": b"b",
        "polygons/new.txt": b"new",
    }
    messages = ["Upload data/website", "Upload labels", "Upload polygons", "Update dataset card and citation"]
    assert [message for message in fake.messages(REPO) if message in messages] == messages
    units = hub.upload_units(out)
    said = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines() if " committed " in line]
    assert said == [
        *(f"committed {unit} to me/d ({i}/{len(units)})" for i, unit in enumerate(units, start=1)),
        "committed the card and its citation to me/d",
    ]


def test_a_proposal_cut_short_stays_a_draft(fake, tmp_path):
    out = _out(tmp_path)
    (out / "polygons" / "new.txt").write_text("new")
    fake.fail("commit", 403)
    with pytest.raises(Exception, match="403"):
        hub.propose(out, REPO, "Add translations")
    assert fake.pulls(REPO) == [(1, "Add translations", "draft")]


def test_propose_leaves_out_the_given_folders_and_files(fake, tmp_path):
    out = _out(tmp_path)
    (out / "polygons" / "new.txt").write_text("new")
    (out / "notes.txt").write_text("x")
    hub.propose(out, REPO, "Add translations", drop=("polygons", "notes.txt", "missing"))
    assert not (out / "polygons").exists()
    assert not (out / "notes.txt").exists()
    assert "polygons/old.parquet" in fake.files(REPO, "refs/pr/1")


def _broken(out):
    rows = out / "data" / "website" / "eng_Latn"
    pl.DataFrame({"id": ["a", "a"], "lat": [1.0, None]}).write_parquet(rows / "train-00000-of-00001.parquet")
    return out


def test_a_release_that_breaks_its_contracts_is_never_pushed(fake, tmp_path):
    with pytest.raises(ContractError, match="data/website/eng_Latn: lat: 1 null"):
        hub.propose(_broken(_out(tmp_path)), REPO, "Add")
    assert fake.requests == []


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


def test_a_space_gets_its_app_in_a_pull_request(fake, tmp_path):
    (tmp_path / "app.py").write_text("app")
    (tmp_path / "notes.md").write_text("not sent")
    url = hub.publish_space(tmp_path, "me/s", ("app.py", "*.js"))
    assert url == "https://huggingface.co/spaces/me/s/discussions/1"
    assert fake.pulls("me/s", "spaces") == [(1, "App", "open")]
    assert fake.files("me/s", "refs/pr/1", "spaces") == {"app.py": b"app"}


def test_a_snapshot_replaces_what_it_names_in_its_folder(fake, tmp_path):
    fake.publish(REPO, {"README.md": b"", "explorer/old.parquet": b"", "explorer/kept.txt": b""})
    (tmp_path / "new.txt").write_text("new")
    url = hub.publish_snapshot(
        tmp_path, REPO, "Explorer data", replaces=["*.parquet"], path_in_repo="explorer"
    )
    assert url == "https://huggingface.co/datasets/me/d/discussions/1"
    assert fake.files(REPO, "refs/pr/1").keys() == {"README.md", "explorer/kept.txt", "explorer/new.txt"}


def test_count_rows_adds_the_footers_of_a_folder_s_parquet_files(fake, steps):
    def table(*values: int) -> bytes:
        file = io.BytesIO()
        pl.DataFrame({"x": values}).write_parquet(file)
        return file.getvalue()

    files = {
        "embeddings/0.parquet": table(1, 2, 3),
        "embeddings/1.parquet": table(4),
        "embeddings/README.md": b"not a table",
        "embeddings_en/0.parquet": table(5),
    }
    rev = hub.Revision(fake.publish(REPO, files))
    fake.publish(REPO, dict.fromkeys(files, b"newer"))
    fake.fail("file", 503, CUT)
    assert hub.count_rows(REPO, rev, "embeddings") == 4
    assert {"files of embeddings: started, 2 to do"} <= steps()


def test_read_columns_gives_those_the_file_has(fake):
    file = io.BytesIO()
    pl.DataFrame({"key": ["a", "b"], "vector": [1, 2]}).write_parquet(file)
    rev = hub.Revision(fake.publish(REPO, {"embeddings/0.parquet": file.getvalue()}))
    fake.fail("file", 503, CUT)
    found = hub.read_columns(REPO, rev, "embeddings/0.parquet", ["key", "region"])
    assert found.to_pydict() == {"key": ["a", "b"]}


def test_a_snapshot_makes_the_dataset_if_it_is_missing(fake, tmp_path):
    (tmp_path / "new.txt").write_text("new")
    hub.publish_snapshot(tmp_path, "me/new", "First", replaces=[])
    assert fake.files("me/new", "refs/pr/1") == {"new.txt": b"new"}


def test_some_files_go_to_a_pull_request_of_their_own(fake, tmp_path):
    (tmp_path / "map.png").write_bytes(b"map")
    url = hub.publish_files(REPO, {"assets/map.png": tmp_path / "map.png"}, "Map")
    assert url == "https://huggingface.co/datasets/me/d/discussions/1"
    assert fake.files(REPO, "refs/pr/1")["assets/map.png"] == b"map"
