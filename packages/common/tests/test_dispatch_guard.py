import signal
import sys

import pytest

from pampa_common.dispatch import guard
from pampa_common.dispatch.worksite import WorkSite

ITEM = "flickr/shard-00001.parquet"


@pytest.fixture
def site(tmp_path):
    site = WorkSite(tmp_path)
    site.enqueue([ITEM])
    site.claim("7")
    return site


def run(site, code):
    return guard.main([str(site.root), "7", sys.executable, "-c", code])


@pytest.mark.parametrize(
    ("code", "status"),
    [("raise SystemExit(5)", 5), ("import os; os.abort()", 134), ("import os; os._exit(139)", 139)],
)
def test_a_worker_that_crashes_leaves_a_crash_on_its_items_and_gives_them_back(site, code, status):
    assert run(site, code) == status
    seen = site.snapshot()
    assert (seen["queue"], seen["claimed"], seen["crashes"]) == ([ITEM], {}, {ITEM: 1})


@pytest.mark.parametrize("number", [signal.SIGKILL, signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_worker_that_was_killed_did_not_crash(site, number):
    die = f"import os, signal; signal.signal({number:d}, 0)" if number != signal.SIGKILL else "import os"
    assert run(site, f"{die}; os.kill(os.getpid(), {number:d})") == 128 + number
    assert site.snapshot()["crashes"] == {}
    assert site.snapshot()["claimed"] == {"7": [ITEM]}


def test_a_worker_that_ends_well_leaves_nothing_behind(site):
    assert run(site, "") == 0
    seen = site.snapshot()
    assert (seen["queue"], seen["crashes"]) == ([ITEM], {})
    assert not (site.root / "claimed" / "7").exists()


def test_a_worker_that_fails_ends_without_waiting_for_its_threads(monkeypatch, capsys):
    ended = []
    monkeypatch.setattr(guard.os, "_exit", ended.append)
    with guard.ends_at_once():
        raise MemoryError("the GPU is full")
    assert ended == [1]
    assert "MemoryError: the GPU is full" in capsys.readouterr().err


def test_a_worker_that_ends_well_or_stops_on_purpose_is_not_cut_short(monkeypatch):
    monkeypatch.setattr(guard.os, "_exit", lambda status: pytest.fail(f"ended with {status}"))
    with guard.ends_at_once():
        pass
    with pytest.raises(SystemExit), guard.ends_at_once():
        raise SystemExit(0)
