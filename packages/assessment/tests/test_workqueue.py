from pathlib import Path

import pytest

from pampa_assessment.workqueue import (
    claim,
    deliver,
    dequeue,
    enqueue,
    item_index,
    item_name,
    release,
    result_name,
    snapshot,
)


def test_item_names_round_trip_and_other_files_are_ignored() -> None:
    assert item_name(42) == "item-00042"
    assert result_name(42) == "item-00042.parquet"
    assert item_index("item-00042") == 42
    assert item_index("item-00042.parquet") == 42
    assert item_index(".item-00042.7.tmp") is None
    assert item_index("item-x") is None


def test_snapshot_of_an_empty_root_has_nothing(tmp_path: Path) -> None:
    found = snapshot(tmp_path)
    assert (found.queue, found.claimed, found.outbox) == (frozenset(), {}, frozenset())


def test_claims_take_the_lowest_items_once(tmp_path: Path) -> None:
    enqueue(tmp_path, [3, 1, 2])
    assert claim(tmp_path, "7", 2) == [1, 2]
    assert claim(tmp_path, "8", 5) == [3]
    assert claim(tmp_path, "9", 1) == []
    found = snapshot(tmp_path)
    assert found.claimed == {
        "7": frozenset({1, 2}),
        "8": frozenset({3}),
        "9": frozenset(),
    }


def test_a_claim_lost_to_another_worker_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    enqueue(tmp_path, [1, 2])
    real_rename = Path.rename

    def racing_rename(source: Path, target: Path) -> Path:
        if source.name == "item-00001":
            raise FileNotFoundError
        return real_rename(source, target)

    monkeypatch.setattr(Path, "rename", racing_rename)
    assert claim(tmp_path, "7", 2) == [2]


def test_deliver_moves_the_result_and_drops_the_claim(tmp_path: Path) -> None:
    enqueue(tmp_path, [4])
    claim(tmp_path, "7", 1)
    written = tmp_path / "tmpfile"
    written.write_text("rows")
    final = deliver(tmp_path, "7", 4, written)
    assert final.read_text() == "rows"
    found = snapshot(tmp_path)
    assert found.outbox == frozenset({4})
    assert found.claimed == {"7": frozenset()}


def test_release_returns_claims_to_the_queue(tmp_path: Path) -> None:
    enqueue(tmp_path, [1, 2])
    claim(tmp_path, "7", 2)
    (tmp_path / "claimed" / "7" / "stray").write_text("")
    assert release(tmp_path, "7") == [1, 2]
    assert release(tmp_path, "7") == []
    assert snapshot(tmp_path).queue == frozenset({1, 2})
    assert not (tmp_path / "claimed" / "7").exists()


def test_dequeue_reports_only_items_it_removed(tmp_path: Path) -> None:
    enqueue(tmp_path, [1])
    assert dequeue(tmp_path, [1, 2]) == [1]
    assert snapshot(tmp_path).queue == frozenset()


def test_dequeue_goes_on_after_an_item_that_is_gone(tmp_path: Path) -> None:
    enqueue(tmp_path, [2])
    enqueue(tmp_path, [3])  # the queue is there already
    assert dequeue(tmp_path, [1, 2, 3]) == [2, 3]


def test_deliver_and_release_make_the_folders_they_need(tmp_path: Path) -> None:
    root = tmp_path / "new" / "site"
    written = tmp_path / "result.tmp"
    written.write_text("x")
    assert deliver(root, "7", 4, written).read_text() == "x"  # no claim to drop
    enqueue(root, [5])
    claim(root, "8", 1)
    (root / "queue").rmdir()
    assert release(root, "8") == [5]
    assert snapshot(root).queue == {5}
