import ast
import os
import random
import sys
from pathlib import Path

import pytest

from pampa_common.dispatch import worksite
from pampa_common.dispatch.worksite import WorkSite

A, B, C = "flickr/shard-00001.parquet", "flickr/shard-00002.parquet", "mapillary/shard-00000.parquet"


@pytest.fixture
def site(tmp_path):
    return WorkSite(tmp_path / "work")


def _write(text):
    return lambda path: path.write_text(text)


def _finish(site, job):
    site.complete(job, site.claim(job), _write("x"))


def test_an_empty_site_has_an_empty_snapshot(site):
    assert site.snapshot() == {
        "queue": [],
        "claimed": {},
        "outbox": [],
        "stats": {},
        "crashes": {},
    }


def test_enqueued_shards_are_listed_in_the_queue(site):
    site.enqueue([B, A, C])
    assert site.snapshot()["queue"] == [A, B, C]


def test_enqueue_keeps_a_shard_once(site):
    site.enqueue([A])
    site.enqueue([A])
    assert site.snapshot()["queue"] == [A]


def test_claim_moves_one_shard_from_the_queue_to_the_job(site):
    site.enqueue([A])
    assert site.claim("7", random.Random(0)) == A
    assert site.snapshot()["queue"] == []
    assert site.snapshot()["claimed"] == {"7": [A]}


def test_claim_on_an_empty_queue_gives_nothing(site):
    assert site.claim("7") is None


def test_every_shard_is_claimed_once(site):
    site.enqueue([A, B, C])
    claimed = [site.claim(job, random.Random(1)) for job in "123"]
    assert sorted(claimed) == [A, B, C]
    assert site.claim("4") is None


def test_a_shard_taken_by_another_worker_is_skipped(site, monkeypatch):
    site.enqueue([A, B])
    real_rename = Path.rename
    calls = []

    def rename(src, dst):
        calls.append(src)
        if len(calls) == 1:
            raise FileNotFoundError(src)
        return real_rename(src, dst)

    monkeypatch.setattr(Path, "rename", rename)
    assert site.claim("7", random.Random(0)) in {A, B}
    assert len(calls) == 2


def test_release_puts_a_claimed_shard_back_in_the_queue(site):
    site.enqueue([A])
    site.claim("7")
    site.release("7", A)
    assert site.snapshot()["queue"] == [A]
    assert site.snapshot()["claimed"] == {}


def test_complete_writes_the_outbox_file_and_counts_the_shard(site):
    site.enqueue([A, B])
    for _ in range(2):
        site.complete("7", site.claim("7"), _write("text"))
    snap = site.snapshot()
    assert snap["outbox"] == [A, B]
    assert snap["claimed"] == {}
    assert snap["stats"] == {"7": 2}
    assert (site.outbox_file(A)).read_text() == "text"


def test_a_failed_write_leaves_no_outbox_file_and_keeps_the_claim(site):
    site.enqueue([A])
    item = site.claim("7")

    def fail(path):
        path.write_text("half")
        raise OSError("disk")

    with pytest.raises(OSError, match="disk"):
        site.complete("7", item, fail)
    assert site.snapshot()["outbox"] == []
    assert site.snapshot()["claimed"] == {"7": [A]}


def test_a_worker_gives_back_what_it_did_not_finish(site):
    site.enqueue([A])
    site.claim("7")
    site.give_back("7")
    site.give_back("8")  # a worker that never claimed
    assert site.snapshot()["queue"] == [A]
    assert not (site.root / "claimed" / "7").exists()


def test_reclaim_requeues_the_shards_of_ended_jobs_only(site):
    site.enqueue([A, B, C])
    site.claim("1", random.Random(0))
    site.claim("2", random.Random(0))
    held = site.snapshot()["claimed"]
    site.reclaim(["2"])
    snap = site.snapshot()
    assert snap["claimed"] == {"2": held["2"]}
    assert sorted(snap["queue"]) == sorted([*held["1"], *({A, B, C} - {*held["1"], *held["2"]})])


def test_reclaim_drops_a_claim_whose_caption_is_already_in_the_outbox(site):
    site.enqueue([A])
    site.claim("1")
    site.outbox_file(A).parent.mkdir(parents=True)
    site.outbox_file(A).write_text("done")
    site.reclaim([])
    assert site.snapshot()["queue"] == []
    assert site.snapshot()["claimed"] == {}


def test_dequeue_removes_only_the_queued_shards_asked_for(site):
    site.enqueue([A, B])
    site.dequeue([A, C])
    assert site.snapshot()["queue"] == [B]


def test_remove_outbox_deletes_the_files_sent(site):
    site.enqueue([A, B])
    for _ in range(2):
        site.complete("7", site.claim("7"), _write("x"))
    site.remove_outbox([A, C])
    assert site.snapshot()["outbox"] == [B]


def test_partial_outbox_files_are_not_listed(site):
    site.outbox_file(A).parent.mkdir(parents=True)
    (site.outbox_file(A).parent / ".shard-00001.parquet.7.part").write_text("x")
    assert site.snapshot()["outbox"] == []


def test_a_stats_file_that_is_not_a_number_counts_zero(site):
    (site.root / "stats").mkdir(parents=True)
    (site.root / "stats" / "9").write_text("")
    assert site.snapshot()["stats"] == {"9": 0}


def test_an_item_is_a_name_of_one_or_two_plain_parts(site):
    for bad in ["", "../x/shard.parquet", "a/b/c.parquet", "a/.hidden", "/x", "a//b"]:
        with pytest.raises(ValueError, match="bad item"):
            site.enqueue([bad])


def test_an_item_without_a_group_works_the_same(site):
    site.enqueue(["item-00001.parquet"])
    _finish(site, "7")
    assert site.snapshot()["outbox"] == ["item-00001.parquet"]


def test_a_shard_claimed_while_the_queue_is_listed_is_skipped(site, monkeypatch):
    site.enqueue([A, B])
    listed = worksite._items(site.root / "queue")
    monkeypatch.setattr(worksite, "_items", lambda _folder: listed)
    site._queued(A).unlink()
    assert site.claim("7") == B


def test_run_gives_each_command_its_items(tmp_path):
    root = str(tmp_path / "work")
    assert worksite.run(root, "enqueue", [A, B, C]) == {}
    worksite.run(root, "dequeue", [C])
    WorkSite(Path(root)).claim("5")
    worksite.run(root, "reclaim", ["9"])
    assert worksite.run(root, "snapshot", [])["queue"] == [A, B]
    site = WorkSite(Path(root))
    _finish(site, "5")
    worksite.run(root, "remove-outbox", [A, B])
    assert site.snapshot()["outbox"] == []


def test_the_program_sent_to_a_frontend_uses_the_standard_library_only():
    tree = ast.parse(Path(worksite.__file__).read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {str(node.module) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert {name.split(".")[0] for name in imported} <= sys.stdlib_module_names


def test_claim_takes_the_shards_queued_first(site, monkeypatch):
    monkeypatch.setattr(worksite, "CLAIM_WINDOW", 1)
    site.enqueue([C, A])
    os.utime(site.root / "queue" / C, ns=(1, 1))
    os.utime(site.root / "queue" / A, ns=(2, 2))
    assert site.claim("7") == C


def _crash(site, job, *items):
    """The worker `job` crashes on the items it claims, which are the only ones in the queue."""
    site.dequeue(site.snapshot()["queue"])
    site.enqueue(items)
    list(site.claims(job))
    site.crashed(job)


def test_a_crash_is_noted_on_every_item_the_worker_held_and_they_are_queued_again(site):
    site.enqueue([A, B])
    site.claim("8")
    site.claim("7")
    site.crashed("7")
    seen = site.snapshot()
    (held,) = seen["claimed"]["8"]
    (crashed,) = seen["queue"]
    assert {held, crashed} == {A, B}
    assert seen["crashes"] == {crashed: 1}


def test_an_item_that_crashed_a_worker_is_claimed_alone(site):
    _crash(site, "1", A)
    site.enqueue([B, C])
    batches = []
    while batch := list(site.claims("2")):
        batches.append(batch)
        for item in batch:
            site.complete("2", item, _write("x"))
    assert sorted(map(sorted, batches)) in ([[A], [B, C]], [[A], [B], [C]])
    assert [A] in batches


def test_items_without_a_crash_are_claimed_together(site):
    site.enqueue([A, B, C])
    assert sorted(site.claims("1")) == [A, B, C]


def test_an_item_that_crashed_three_workers_is_not_claimed_until_its_crashes_are_forgotten(site):
    for job in "123":
        assert site.snapshot()["crashes"].get(A, 0) == int(job) - 1
        _crash(site, job, A)
    assert site.claim("4") is None
    site.forget_crashes([A, B])
    assert site.snapshot()["crashes"] == {}
    assert site.claim("4") == A


def test_items_given_up_do_not_hide_the_others(site, monkeypatch):
    monkeypatch.setattr(worksite, "CLAIM_WINDOW", 1)
    for job in "123":
        _crash(site, job, A)
    os.utime(site.root / "queue" / A, (1, 1))
    site.enqueue([B])
    assert site.claim("4") == B


def test_a_result_is_kept_when_its_claim_was_taken_back(site):
    site.complete("7", A, _write("x"))
    snapshot = site.snapshot()
    assert (snapshot["outbox"], snapshot["stats"]) == ([A], {"7": 1})


def test_a_worker_that_fails_before_it_writes_says_its_own_error(site):
    def fail(_path):
        raise OSError("no GPU")

    with pytest.raises(OSError, match="no GPU"):
        site.complete("7", A, fail)


def test_an_empty_count_of_a_worker_reads_as_none(site):
    (site.root / "stats").mkdir(parents=True)
    (site.root / "stats/7").write_text("")
    assert site.snapshot()["stats"] == {"7": 0}


def test_the_folders_of_a_claim_are_removed_from_the_deepest(site):
    folder = site.root / "claimed/7"
    (folder / "a/b/c").mkdir(parents=True)
    site.give_back("7")
    assert not folder.exists()


def test_a_claim_goes_back_to_a_queue_that_has_no_folder_yet(site):
    site.enqueue([A])
    site.claim("7")
    for folder in (site.root / "queue" / A).parents[:2]:
        folder.rmdir()
    site.release("7", A)
    assert site.snapshot()["queue"] == [A]
