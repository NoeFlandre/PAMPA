import shutil
from typing import Any

import polars as pl
import pytest
from fakes import FakeHub
from pampa_common.dispatch.grid import GridError
from pampa_common.dispatch.worksite import WorkSite, run

from pampa_photos.g5k import dispatch, models, pools
from pampa_photos.g5k.dispatch import CaptionStore, to_hub

ITEMS = ["flickr/shard-00000.parquet", "flickr/shard-00001.parquet", "mapillary/shard-00000.parquet"]
FOLDER = "captions/gemma4"


class FakeGrid:
    """The outboxes of the sites, as local folders. `down` holds what fails: a site, or an operation."""

    def __init__(self, root):
        self.root, self.down = root, set()
        self.pushed = []

    def _try(self, *names):
        if self.down & set(names):
            raise GridError(f"{names} failed")

    def site(self, name):
        return WorkSite(self.root / name / dispatch.ROOT)

    def pull(self, site, source, dest):
        self._try(site, "pull")
        assert source == "pampa-work/outbox"
        shutil.copytree(self.root / site / source, dest, dirs_exist_ok=True)

    def folder(self, site, root, command, items=()):
        self._try(site, "folder")
        return run(str(self.root / site / root), command, list(items))

    def push_code(self, site, source, dest):
        self._try(site)
        self.pushed.append((site, source, dest))


@pytest.fixture
def grid(tmp_path):
    return FakeGrid(tmp_path / "sites")


@pytest.fixture
def hub(hub_root):
    return FakeHub(hub_root)


@pytest.fixture
def make(grid, hub, tmp_path):
    def make(*finished):
        stage = tmp_path / "stage"
        return CaptionStore(grid, to_hub(hub, FOLDER, stage), set(finished), stage)

    return make


def caption(site, *items):
    """Finish items on a site."""
    site.enqueue(items)
    for _ in items:
        site.complete("1", site.claim("1"), pl.DataFrame({"photo_id": ["1"]}).write_parquet)
    return outbox(site)


def outbox(site):
    return site.snapshot()["outbox"]


def test_captions_reach_the_hub_in_one_commit_and_leave_every_outbox(grid, hub, make, tmp_path):
    store, nancy, sophia = make(), grid.site("nancy"), grid.site("sophia")
    store.collect("nancy", caption(nancy, *ITEMS[:2]), 0)
    store.collect("sophia", caption(sophia, *ITEMS[1:]), 0)
    assert hub.uploads == []
    store.close()
    assert {path for path, _ in hub.uploads} == {f"{FOLDER}/{item}" for item in ITEMS}
    assert {message for _, message in hub.uploads} == {"Captions: 3 shards"}
    assert outbox(nancy) == outbox(sophia) == []
    assert store.finished == set(ITEMS)
    assert not list((tmp_path / "stage").rglob("*.parquet"))


def test_a_commit_waits_for_its_interval(grid, hub, make):
    store, site = make(), grid.site("nancy")
    store.collect("nancy", caption(site, ITEMS[0]), 1000)
    store.collect("nancy", outbox(site), 1000 + dispatch.PUBLISH_S - 1)
    assert hub.uploads == []
    store.collect("nancy", outbox(site), 1000 + dispatch.PUBLISH_S)
    assert len(hub.uploads) == 1
    store.collect("nancy", caption(site, ITEMS[1]), 1001 + dispatch.PUBLISH_S)
    assert len(hub.uploads) == 1


def test_nothing_collected_makes_no_commit(hub, make):
    make().close()
    assert hub.uploads == []


def test_a_large_publication_is_split_into_several_commits(grid, hub, make, monkeypatch):
    monkeypatch.setattr(dispatch, "COMMIT_FILES", 2)
    store = make()
    store.collect("nancy", caption(grid.site("nancy"), *ITEMS), 0)
    store.close()
    assert [message for _, message in hub.uploads] == ["Captions: 2 shards"] * 2 + ["Captions: 1 shards"]
    assert store.finished == set(ITEMS)


def test_captions_already_on_the_hub_only_leave_the_outbox(grid, hub, make):
    store, site = make(ITEMS[0]), grid.site("nancy")
    store.collect("nancy", caption(site, ITEMS[0]), 0)
    store.close()
    assert (outbox(site), hub.uploads) == ([], [])


def test_an_outbox_that_cannot_be_copied_is_copied_later(grid, hub, make, capsys):
    store, site = make(), grid.site("nancy")
    caption(site, ITEMS[0])
    grid.down = {"pull"}
    store.collect("nancy", outbox(site), 0)
    store.close()
    assert (outbox(site), hub.uploads) == (ITEMS[:1], [])
    assert "nancy: outbox not copied: " in capsys.readouterr().out
    grid.down = set()
    store.collect("nancy", outbox(site), 60)
    store.close()
    assert (outbox(site), len(hub.uploads)) == ([], 1)


def test_an_outbox_that_cannot_be_cleared_is_cleared_later(grid, hub, make, capsys):
    store, site = make(), grid.site("nancy")
    store.collect("nancy", caption(site, ITEMS[0]), 0)
    grid.down = {"folder"}
    store.close()
    assert (outbox(site), store.finished) == (ITEMS[:1], {ITEMS[0]})
    said = capsys.readouterr().out
    assert "published 1 caption shards" in said
    assert "nancy: outbox not cleared: " in said
    grid.down = set()
    store.collect("nancy", outbox(site), 60)
    assert (outbox(site), len(hub.uploads)) == ([], 1)


def test_a_failed_commit_keeps_the_captions_for_the_next_one(grid, hub, make, monkeypatch):
    store, site = make(), grid.site("nancy")
    store.collect("nancy", caption(site, ITEMS[0]), 0)
    with monkeypatch.context() as patch:
        patch.setattr(dispatch.hub, "commit", lambda *_: (_ for _ in ()).throw(OSError("Hub")))
        with pytest.raises(OSError, match="Hub"):
            store.close()
    assert outbox(site) == ITEMS[:1]
    store.close()
    assert len(hub.uploads) == 1


def test_order_puts_the_sources_with_the_fewest_shards_left_first():
    shards = ["data/a/s1.parquet", "data/a/s2.parquet", "data/b/s1.parquet"]
    assert dispatch.order(shards, set()) == ["b/s1.parquet", "a/s1.parquet", "a/s2.parquet"]
    assert dispatch.order(shards, {"a/s1.parquet"}) == ["a/s2.parquet", "b/s1.parquet"]


def test_the_workers_of_a_captioner_run_the_image_of_the_code():
    project = dispatch.project(models.PROFILES["gemma"], "abc")
    assert project.worker(240) == "bash pampa/scripts/g5k/caption_worker.sh 220 abc gemma"
    assert (project.name, project.root, project.logs) == ("pampa-photos", dispatch.ROOT, dispatch.LOGS)
    assert (project.pools, project.limits) == (pools.POOLS, pools.LIMITS)
    assert (project.walltime, project.item_gb) == (dispatch.WALLTIME, dispatch.ITEM_GB)


def test_the_code_reaches_every_site_but_the_own_one(grid, tmp_path, capsys):
    grid.down = {"rennes"}
    dispatch.push_code(grid, tmp_path, own="nancy")
    assert grid.pushed == [("grenoble", tmp_path, "pampa"), ("sophia", tmp_path, "pampa")]
    assert "rennes: code not copied" in capsys.readouterr().out


def test_work_items_of_an_embedding_profile_are_the_single_caption_files(hub_root, write_table):
    profile = next(p for p in models.PROFILES.values() if p.items != "data")
    write_table(hub_root / f"{profile.items}/flickr/shard-00003.parquet", {"photo_id": ["3"]})
    write_table(hub_root / f"{profile.items}/flickr/shards-00000-00002.parquet", {"photo_id": ["0"]})
    assert dispatch.work_items(FakeHub(hub_root), profile) == [f"{profile.items}/flickr/shard-00003.parquet"]


@pytest.fixture
def main(grid, hub, tmp_path, monkeypatch):
    """Run `dispatch.main`. Its exit status, then what its launcher was made with and asked."""
    seen = []

    class Launcher:
        def __init__(self, name, sites, planner, grid, *, state_file, status_file):
            seen.append((name, set(sites), planner, state_file, status_file))

        def run(self, *, budget_s, poll_s):
            seen.append((budget_s, poll_s))
            return 3

    monkeypatch.setattr(dispatch.hub, "connect", lambda: (hub, hub))
    monkeypatch.setattr(dispatch, "Grid", lambda: grid)
    monkeypatch.setattr(dispatch, "Launcher", Launcher)
    options: dict[str, Any] = {
        "site": "nancy",
        "budget_minutes": 2,
        "poll_seconds": 5,
        "code_dir": tmp_path / "code",
        "code_commit": "abc",
        "stage": tmp_path / "stage",
        "model": "gemma",
        "home": tmp_path,
    }
    return lambda **more: (dispatch.main(options=dispatch.Options(**options, **more)), *seen)


def test_main_runs_the_launcher_on_the_shards_without_a_caption(main, hub, tmp_path):
    for path in (f"data/{ITEMS[0]}", f"data/{ITEMS[2]}", f"{FOLDER}/{ITEMS[0]}"):
        hub._store(path, b"x")
    status, (name, sites, planner, state, report), run = main()
    assert (name, sites, run) == ("pampa-photos", {"grenoble", "nancy", "rennes", "sophia"}, (120, 5))
    assert (status, planner.items, planner.store.finished) == (3, ITEMS[2:], {ITEMS[0]})
    assert state == tmp_path / ".cache/pampa-dispatch/pampa-photos.json"
    assert report == tmp_path / ".cache/pampa-dispatch/pampa-photos.status.json"


def test_a_trial_runs_its_shards_and_keeps_their_captions_in_the_home(main, grid, hub, tmp_path):
    kept = tmp_path / "pampa-work/trial/gemma"
    (kept / ITEMS[0]).parent.mkdir(parents=True)
    (kept / ITEMS[0]).touch()
    hub._store(f"{FOLDER}/{ITEMS[1]}", b"published")
    _, (_, _, planner, *_), _ = main(trial=" ".join(ITEMS[:2]))
    assert (planner.items, planner.store.finished) == ([ITEMS[1]], {ITEMS[0]})
    site = grid.site("nancy")
    planner.store.collect("nancy", caption(site, ITEMS[1]), 0)
    planner.store.close()
    assert pl.read_parquet(kept / ITEMS[1])["photo_id"].to_list() == ["1"]
    assert (outbox(site), hub.uploads) == ([], [])


def test_every_pool_is_an_abaca_cluster_with_at_least_24_gb():
    assert all(pool.memory_gb >= 24 and pool.queue == "abaca" for pool in pools.POOLS)
    assert len({pool.place for pool in pools.POOLS}) == len(pools.POOLS)


def test_the_launcher_publishes_the_captions_of_a_whole_run(main, grid, hub, tmp_path):
    hub._store(f"data/{ITEMS[0]}", b"x")
    _, (_, _, planner, *_), _ = main()
    assert grid.pushed == [(site, tmp_path / "code", "pampa") for site in ("grenoble", "rennes", "sophia")]
    assert planner.project.worker(240) == "bash pampa/scripts/g5k/caption_worker.sh 220 abc gemma"
    site = grid.site("nancy")
    planner.store.collect("nancy", caption(site, ITEMS[0]), 0)
    planner.store.close()
    assert hub.uploads == [(f"{FOLDER}/{ITEMS[0]}", "Captions: 1 shards")]
    assert outbox(site) == []
