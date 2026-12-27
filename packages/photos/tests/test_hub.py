import time
from types import SimpleNamespace
from typing import override

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fake_hub import serve
from fakes import FakeHub
from pampa_common.hub import EntryNotFoundError

from pampa_photos import hub
from pampa_photos.contracts import ContractError
from pampa_photos.hub import REPO


class _StatusError(Exception):
    """An answer of the Hub that is an error, with its HTTP status."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.response = SimpleNamespace(status_code=status)


def _seed(hub_root, names):
    fake = FakeHub(hub_root)
    for name in names:
        fake._store(name, b"x")
    return fake


def test_list_shards_keeps_only_parquet_of_one_source(hub_root):
    fake = _seed(
        hub_root,
        [
            "data/mapillary/shard-00001.parquet",
            "data/flickr/shard-00000.parquet",
            "index/a.parquet",
            "data/mapillary/notes.txt",
            "data/mapillary/shard-00000.parquet",
        ],
    )
    assert hub.list_shards(fake, "mapillary") == [
        "data/mapillary/shard-00000.parquet",
        "data/mapillary/shard-00001.parquet",
    ]


def test_list_shards_without_source_lists_every_data_shard(hub_root):
    fake = _seed(hub_root, ["data/flickr/shard-00000.parquet", "index/part-00000.parquet", "README.md"])
    assert hub.list_shards(fake) == ["data/flickr/shard-00000.parquet"]


def test_list_files_matches_a_prefix(hub_root):
    fake = _seed(hub_root, ["index/part-00000.parquet", "index/part-00001.parquet", "data/x/shard-0.parquet"])
    assert hub.list_files(fake, "index/part-") == ["index/part-00000.parquet", "index/part-00001.parquet"]


def test_read_columns_reads_at_a_revision(hub_root, write_table):
    write_table(hub_root / "data/x/s.parquet", {"a": [1]})
    fake = FakeHub(hub_root)
    assert hub.read_each(fake, ["data/x/s.parquet"], ["a"], revision=hub.Revision("v1.0"))[0][
        "a"
    ].to_pylist() == [1]
    assert fake.revisions == ["v1.0"]


def test_whole_files_are_read_at_a_revision_too(hub_root, write_table):
    write_table(hub_root / "data/x/s.parquet", {"a": [1]})
    fake = FakeHub(hub_root)
    assert hub.read_each(fake, ["data/x/s.parquet"], revision=hub.Revision("v1.0"))[0]["a"].to_pylist() == [1]
    assert fake.revisions == ["v1.0"]


def test_read_columns_reads_only_the_asked_columns(hub_root, write_table):
    local = write_table(hub_root.parent / "s.parquet", {"a": [1], "b": ["x"], "c": [2.0]})
    fake = FakeHub(hub_root, {"data/x/s.parquet": local})
    table = hub.read_columns(fake, "data/x/s.parquet", ["b"])
    assert table.column_names == ["b"]
    assert table["b"].to_pylist() == ["x"]


def test_read_table_and_file_size(hub_root, write_table):
    local = write_table(hub_root.parent / "s.parquet", {"a": [1, 2, 3]})
    fake = FakeHub(hub_root, {"data/x/s.parquet": local})
    assert hub.read_table(fake, "data/x/s.parquet")["a"].to_pylist() == [1, 2, 3]
    assert hub.file_size(fake, "data/x/s.parquet") == local.stat().st_size


def test_read_table_keeps_the_schema_metadata(hub_root, write_table):
    local = write_table(
        hub_root.parent / "m.parquet", pa.table({"a": [1]}).replace_schema_metadata({b"k": b"v"})
    )
    fake = FakeHub(hub_root, {"data/x/m.parquet": local})
    assert hub.read_table(fake, "data/x/m.parquet").schema.metadata[b"k"] == b"v"


def test_commit_adds_and_deletes_in_one_call(tmp_path, hub_root):
    fake = _seed(hub_root, ["data/a/old.parquet"])
    local = tmp_path / "new.bin"
    local.write_bytes(b"new")
    hub.commit(fake, [(local, "data/a/new.parquet")], ["data/a/old.parquet"], "swap")
    assert fake.uploads == [("data/a/new.parquet", "swap")]
    assert fake.deletes == ["data/a/old.parquet"]


def test_commit_with_nothing_to_do_sends_nothing(hub_root):
    fake = FakeHub(hub_root)
    hub.commit(fake, [], [], "nothing")
    assert fake.uploads == []
    assert fake.deletes == []


def test_commit_buffer_waits_for_the_limit_then_commits(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    buffer = hub.CommitBuffer(fake, "batch", limit=10)
    first = tmp_path / "a.bin"
    first.write_bytes(b"x" * 4)
    second = tmp_path / "b.bin"
    second.write_bytes(b"x" * 6)
    buffer.add(first, "data/a/a.parquet")
    assert fake.uploads == []
    buffer.add(second, "data/a/b.parquet")
    assert [p for p, _ in fake.uploads] == ["data/a/a.parquet", "data/a/b.parquet"]
    assert not first.exists()
    assert not second.exists()


def test_commit_buffer_flush_sends_the_rest_and_can_keep_local_files(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    buffer = hub.CommitBuffer(fake, "batch", keep_local=True)
    local = tmp_path / "a.bin"
    local.write_bytes(b"x")
    buffer.add(local, "index/part-00000.parquet")
    buffer.flush()
    buffer.flush()
    assert fake.uploads == [("index/part-00000.parquet", "batch")]
    assert local.exists()


def test_repo_path_builds_the_shard_path():
    assert hub.repo_path("flickr", 12) == "data/flickr/shard-00012.parquet"
    assert REPO == "NoeFlandre/PAMPA-Photos"


def test_next_shard_number_never_reuses_a_number():
    assert hub.next_shard_number([]) == 0
    assert hub.next_shard_number(["data/a/shard-00002.parquet", "data/a/shard-00000.parquet"]) == 3


def test_stored_photos_returns_ok_photos_and_the_paths(hub_root, write_table):
    shard = write_table(
        hub_root.parent / "shard.parquet",
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3"],
            "status": ["ok", "http_500", "ok"],
        },
    )
    path = "data/flickr/shard-00000.parquet"
    fake = FakeHub(hub_root, {path: shard})
    done, paths = hub.stored_photos(fake, fake, "flickr")
    assert done == {("flickr", "1"), ("flickr", "3")}
    assert paths == [path]


def test_stored_photos_skips_photos_refused_for_good_but_retries_other_failures(hub_root, write_table):
    shard = write_table(
        hub_root.parent / "shard.parquet",
        {
            "platform": ["flickr"] * 6,
            "photo_id": ["1", "2", "3", "4", "5", "6"],
            "status": ["ok", "http_403", "http_404", "http_410", "http_500", "curl_28"],
        },
    )
    path = "data/flickr/shard-00000.parquet"
    fake = FakeHub(hub_root, {path: shard})
    done, _ = hub.stored_photos(fake, fake, "flickr")
    assert done == {("flickr", "1"), ("flickr", "2"), ("flickr", "3"), ("flickr", "4")}


def test_stored_photos_without_shards_is_empty(hub_root):
    fake = FakeHub(hub_root)
    assert hub.stored_photos(fake, fake, "flickr") == (set(), [])


@pytest.mark.parametrize("names", [["data/a/shard-00000.parquet"]])
def test_fake_lists_what_it_stores(hub_root, names):
    fake = _seed(hub_root, names)
    assert fake.list_repo_files(REPO, repo_type="dataset") == names


def test_commit_buffer_starts_counting_again_after_a_flush(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    buffer = hub.CommitBuffer(fake, "batch", limit=10)
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 10)
    buffer.add(big, "data/a/big.parquet")
    small = tmp_path / "small.bin"
    small.write_bytes(b"x" * 9)
    buffer.add(small, "data/a/small.parquet")
    assert [p for p, _ in fake.uploads] == ["data/a/big.parquet"]


def test_stored_photos_only_counts_the_asked_source(hub_root, write_table, tmp_path):
    flickr = write_table(
        tmp_path / "f.parquet", {"platform": ["flickr"], "photo_id": ["1"], "status": ["ok"]}
    )
    kartaview = write_table(
        tmp_path / "k.parquet", {"platform": ["kartaview"], "photo_id": ["9"], "status": ["ok"]}
    )
    fake = FakeHub(
        hub_root, {"data/flickr/shard-00000.parquet": flickr, "data/kartaview/shard-00000.parquet": kartaview}
    )
    done, paths = hub.stored_photos(fake, fake, "flickr")
    assert done == {("flickr", "1")}
    assert paths == ["data/flickr/shard-00000.parquet"]


def test_commit_message_is_passed_through(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    local = tmp_path / "x.bin"
    local.write_bytes(b"x")
    hub.commit(fake, [(local, "data/a/x.parquet")], [], "exact message")
    assert fake.uploads == [("data/a/x.parquet", "exact message")]


def test_read_each_returns_every_file_in_order_with_only_the_columns_asked(tmp_path, hub_root):
    files = {}
    for number in range(20):
        local = tmp_path / f"f{number}.parquet"
        pq.write_table(pa.table({"a": [number], "b": [number * 10]}), local)
        files[f"data/x/shard-{number:05d}.parquet"] = local
    api = FakeHub(hub_root, files)
    paths = sorted(files)
    small = hub.read_each(api, paths, ["b"])
    assert [t.column_names for t in small] == [["b"]] * 20
    assert [t["b"][0].as_py() for t in small] == [number * 10 for number in range(20)]
    whole = hub.read_each(api, paths[:2])
    assert [t.column_names for t in whole] == [["a", "b"], ["a", "b"]]


def test_read_each_waits_and_retries_a_rate_limited_read(monkeypatch, tmp_path, hub_root):
    local = tmp_path / "f.parquet"
    pq.write_table(pa.table({"a": [1]}), local)
    api = FakeHub(hub_root, {"data/x/shard-00000.parquet": local})
    calls, waits = [], []
    real = hub.read_columns

    def flaky(fs, path, columns, revision=None):
        calls.append(path)
        if len(calls) == 1:
            raise _StatusError(429)
        return real(fs, path, columns, revision)

    monkeypatch.setattr(hub, "read_columns", flaky)
    monkeypatch.setattr(time, "sleep", waits.append)
    assert hub.read_each(api, ["data/x/shard-00000.parquet"], ["a"])[0]["a"][0].as_py() == 1
    assert len(calls) == 2
    assert waits == [hub.READ_FIRST_WAIT_S]


@pytest.mark.parametrize("error", [ConnectionError("reset by peer"), TimeoutError("read"), "502"])
def test_read_each_waits_and_retries_a_read_the_network_or_the_hub_dropped(monkeypatch, hub_root, error):
    calls, waits = [], []

    def dropped_once(fs, path, columns, revision=None):
        calls.append(path)
        if len(calls) == 1:
            raise _StatusError(502) if error == "502" else error
        return pa.table({"a": [1]})

    monkeypatch.setattr(hub, "read_columns", dropped_once)
    monkeypatch.setattr(time, "sleep", waits.append)
    assert hub.read_each(FakeHub(hub_root), ["data/x/shard-00000.parquet"], ["a"])[0]["a"][0].as_py() == 1
    assert len(calls) == 2
    assert waits == [hub.READ_FIRST_WAIT_S]


def test_read_each_raises_a_missing_file_at_once(monkeypatch, hub_root):
    def missing(fs, path, columns, revision=None):
        raise _StatusError(404)

    monkeypatch.setattr(hub, "read_columns", missing)
    with pytest.raises(Exception, match="404"):
        hub.read_each(FakeHub(hub_root), ["data/x/shard-00000.parquet"], ["a"])


def test_list_files_asks_the_hub_only_for_the_folder_of_the_prefix(hub_root):
    asked = []

    class Api(FakeHub):
        @override
        def list_repo_tree(
            self, repo_id, *, path_in_repo=None, recursive=False, repo_type=None, revision=None
        ):
            asked.append((path_in_repo, recursive))
            return [
                SimpleNamespace(path=f"{path_in_repo}/{name}")
                for name in ["shard-00000.parquet", "notes.txt"]
            ]

    assert hub.list_files(Api(hub_root), "embeddings/mapillary/") == [
        "embeddings/mapillary/shard-00000.parquet"
    ]
    assert asked == [("embeddings/mapillary", True)]


def test_list_files_of_a_folder_that_is_not_on_the_hub_is_empty(hub_root):
    class Api(FakeHub):
        @override
        def list_repo_tree(
            self, repo_id, *, path_in_repo=None, recursive=False, repo_type=None, revision=None
        ):
            raise EntryNotFoundError("no such folder")

    assert hub.list_files(Api(hub_root), "embeddings/wikimedia/") == []


def test_stage_writes_a_parquet_file_under_the_folder_of_the_work_dir(tmp_path):

    table = pa.table({"photo_id": ["1", "2"]})
    local = hub.stage(table, tmp_path, "drop", "shard-00001.parquet")
    assert local == tmp_path / "drop" / "shard-00001.parquet"
    assert pq.read_table(local).equals(table)
    assert pq.ParquetFile(local).metadata.row_group(0).column(0).compression == "ZSTD"


def test_keyed_statuses_pairs_each_photo_with_its_status():
    table = pa.table({"platform": ["flickr", "mapillary"], "photo_id": ["1", "2"], "status": ["ok", "404"]})
    assert list(hub.keyed_statuses(table)) == [(("flickr", "1"), "ok"), (("mapillary", "2"), "404")]


def test_fetch_bytes_gets_a_whole_file_at_a_revision(monkeypatch):
    with serve(monkeypatch) as fake:
        old = fake.publish(REPO, {"a.parquet": b"old"})
        fake.publish(REPO, {"a.parquet": b"new"})
        assert hub.fetch_bytes("a.parquet") == b"new"
        assert hub.fetch_bytes("a.parquet", revision=hub.Revision(old)) == b"old"


def test_download_folders_fetches_the_folders_at_a_revision(monkeypatch, tmp_path):
    with serve(monkeypatch) as fake:
        old = fake.publish(REPO, {"index/a": b"1", "scores/deep/b": b"2", "data/c": b"3"})
        fake.publish(REPO, {"index/a": b"new"})
        local = hub.download_folders(["index", "scores"], tmp_path / "hub", hub.Revision(old))
    assert local == tmp_path / "hub"
    assert (local / "index/a").read_bytes() == b"1"
    assert (local / "scores/deep/b").read_bytes() == b"2"
    assert not (local / "data").exists()


def test_download_file_fetches_one_file_of_another_repo(monkeypatch, tmp_path):
    with serve(monkeypatch) as fake:
        fake.publish("someone/table", {"subset.parquet": b"rows"})
        local = hub.download_file("someone/table", "subset.parquet", tmp_path)
    assert local == tmp_path / "subset.parquet"
    assert local.read_bytes() == b"rows"


def test_commit_refuses_a_table_that_breaks_its_contract(tmp_path, hub_root):
    fake = FakeHub(hub_root)
    broken = tmp_path / "shard-00000.parquet"
    pl.DataFrame({"photo_id": ["1", "1"]}).write_parquet(broken)
    with pytest.raises(ContractError, match="photo_id: 1 repeated"):
        hub.commit(fake, [(broken, "data/a/shard-00000.parquet")], ["data/a/old.parquet"], "broken")
    assert fake.uploads == fake.deletes == []


def test_commit_and_list_reach_the_private_repo_when_asked(tmp_path, hub_root):
    private = FakeHub(hub_root, repo=hub.PRIVATE_REPO)
    local = tmp_path / "a.parquet"
    pq.write_table(
        pa.table(
            {
                "platform": ["flickr"],
                "photo_id": ["1"],
                "license": ["All Rights Reserved"],
                "image": [{"bytes": b"x", "path": None}],
            }
        ),
        local,
    )
    buffer = hub.CommitBuffer(private, "closed", repo=hub.PRIVATE_REPO)
    buffer.add(local, "data/flickr/shard-00000.parquet")
    buffer.flush()
    assert hub.list_files(private, "data/flickr/", hub.PRIVATE_REPO) == ["data/flickr/shard-00000.parquet"]
    table = hub.read_table(private, "data/flickr/shard-00000.parquet", hub.PRIVATE_REPO)
    assert table["photo_id"].to_pylist() == ["1"]


def test_a_public_commit_refuses_an_image_that_may_not_be_shared(tmp_path, hub_root):
    public = FakeHub(hub_root)
    local = tmp_path / "a.parquet"
    pq.write_table(
        pa.table(
            {
                "platform": ["flickr"],
                "photo_id": ["1"],
                "license": ["All Rights Reserved"],
                "image": [{"bytes": b"x", "path": None}],
            }
        ),
        local,
    )
    with pytest.raises(ContractError):
        hub.commit(public, [(local, "data/flickr/shard-00000.parquet")], [], "leak")
    assert public.uploads == []


def _new_file(tmp_path, content=b"new"):
    local = tmp_path / "new.bin"
    local.write_bytes(content)
    return local


def test_the_commits_of_a_step_share_one_pull_request_and_its_reads_follow(tmp_path, monkeypatch):
    with serve(monkeypatch) as fake:
        main = fake.publish(REPO, {"data/a.parquet": b"old"})
        api, fs = hub.connect()
        assert hub.file_size(fs, "data/a.parquet") == 3
        hub.commit(api, [(_new_file(tmp_path, b"newer"), "data/a.parquet")], [], "one step")
        hub.commit(api, [(_new_file(tmp_path), "data/b.parquet")], [], "one step")
        assert len(fake.pulls(REPO)) == 1
        assert fake.files(REPO) == {"data/a.parquet": b"old"}  # never main
        assert hub.list_files(api, "data/") == ["data/a.parquet", "data/b.parquet"]
        assert hub.file_size(fs, "data/a.parquet") == 5
        with hub.open_file(fs, "data/a.parquet") as handle:
            assert handle.read() == b"newer"
        with hub.open_file(fs, "data/a.parquet", revision=hub.Revision(main)) as handle:
            assert handle.read() == b"old"


def test_a_step_joins_the_pull_request_of_the_environment(tmp_path, monkeypatch):
    with serve(monkeypatch) as fake:
        fake.publish(REPO, {"a.bin": b"old"})
        monkeypatch.setenv("PHOTOS_PR", hub.open_pull_request("Captions"))
        api, _ = hub.connect()
        hub.commit(api, [(_new_file(tmp_path), "a.bin")], [], "one step")
        assert [title for _, title, _ in fake.pulls(REPO)] == ["Captions"]
        assert fake.files(REPO, "refs/pr/1") == {"a.bin": b"new"}


def test_each_repo_has_a_pull_request_of_its_own(tmp_path, monkeypatch):
    with serve(monkeypatch) as fake:
        for repo in (hub.PRIVATE_REPO, REPO):
            fake.publish(repo, {"README.md": b"card"})
        api, _ = hub.connect()
        for repo in (hub.PRIVATE_REPO, REPO, hub.PRIVATE_REPO):
            hub.commit(api, [(_new_file(tmp_path), "a.bin")], [], "move", repo=repo)
        assert [len(fake.pulls(repo)) for repo in (hub.PRIVATE_REPO, REPO)] == [1, 1]


def test_head_is_the_pull_request_of_the_environment_else_main(monkeypatch):
    assert hub.head() == "main"
    monkeypatch.setenv("PHOTOS_PR", "refs/pr/7")
    assert hub.head() == "refs/pr/7"


@pytest.mark.parametrize(("job", "waited"), [(None, 90), ("OAR_JOB_ID", 2550), ("CI", 2550)])
def test_a_person_is_told_of_a_lost_hub_sooner_than_a_job(monkeypatch, job, waited):
    for name in ("OAR_JOB_ID", "CI"):
        monkeypatch.delenv(name, raising=False)
    if job:
        monkeypatch.setenv(job, "1")
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)

    def lost(path):
        raise ConnectionError(path)

    with pytest.raises(ConnectionError):
        hub.each(["data/x/shard-00000.parquet"], lost)
    assert sum(waits) == waited
