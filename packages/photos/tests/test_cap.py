import random

import polars as pl
import pytest
from fakes import FakeHub

from pampa_photos.attribution import PLATFORMS
from pampa_photos.curate import cap


def _rows(platform, cell, count):
    return [(platform, f"{platform}-{cell}-{n}", cell) for n in range(count)]


def test_keeps_the_cap_photos_of_an_over_full_cell_and_drops_the_rest():
    rows = _rows("mapillary", 7, 4)
    dropped = cap.select_drops(rows, cap=2)
    assert len(dropped) == 2
    assert dropped < {(p, i) for p, i, _ in rows}


def test_a_cell_at_or_under_the_cap_loses_nothing():
    assert cap.select_drops(_rows("wikimedia", 3, 3), cap=3) == set()


@pytest.mark.parametrize("platform", sorted(PLATFORMS))
def test_every_platform_is_capped(platform):
    assert len(cap.select_drops(_rows(platform, 1, 5), cap=2)) == 3


def test_each_platform_has_its_own_quota_in_a_shared_cell():
    rows = _rows("flickr", 1, 3) + _rows("inaturalist", 1, 3)
    dropped = cap.select_drops(rows, cap=2)
    assert sorted(p for p, _ in dropped) == ["flickr", "inaturalist"]


def test_the_kept_photos_are_the_cap_photos_with_the_smallest_keys():
    rows = _rows("mapillary", 9, 6)
    dropped = cap.select_drops(rows, cap=2)
    kept = {(p, i) for p, i, _ in rows} - dropped
    ranked = sorted(((p, i) for p, i, _ in rows), key=lambda pair: cap.rank_key(*pair))
    assert kept == set(ranked[:2])


def test_the_selection_does_not_depend_on_the_order_of_the_rows():
    rows = _rows("wikimedia", 4, 9) + _rows("mapillary", 5, 7)
    shuffled = rows[:]
    random.Random(3).shuffle(shuffled)
    assert cap.select_drops(rows, cap=3) == cap.select_drops(shuffled, cap=3)


def test_the_default_cap_is_one_thousand_photos_per_cell():
    assert cap.CAP == 1000
    assert cap.select_drops(_rows("mapillary", 2, 1000)) == set()
    assert len(cap.select_drops(_rows("mapillary", 2, 1001))) == 1


def test_located_keeps_only_stored_photos_with_coordinates():
    assert cap.located({"status": "ok", "lat": 1.0, "lon": 2.0})
    assert not cap.located({"status": "http_404", "lat": 1.0, "lon": 2.0})
    assert not cap.located({"status": "ok", "lat": None, "lon": 2.0})


# Paris and Lyon, far enough apart to sit in different cells of resolution 5.
PARIS, LYON = (48.85, 2.35), (45.76, 4.84)


def _index(write_table, tmp_path, rows):
    """An index part with (platform, photo id, place or None, status, shard) rows, as a FakeHub file."""
    columns = {
        "platform": [r[0] for r in rows],
        "photo_id": [r[1] for r in rows],
        "lat": [r[2][0] if r[2] else None for r in rows],
        "lon": [r[2][1] if r[2] else None for r in rows],
        "status": [r[3] for r in rows],
        "shard": [r[4] for r in rows],
    }
    return write_table(tmp_path / "part.parquet", columns)


def test_located_rows_are_the_stored_photos_with_coordinates(write_table, tmp_path, hub_root, steps):
    part = _index(
        write_table,
        tmp_path,
        [
            ("flickr", "1", PARIS, "ok", "s0"),
            ("flickr", "2", None, "ok", "s0"),
            ("flickr", "3", PARIS, "http_404", None),
            ("wikimedia", "4", LYON, "ok", "s1"),
        ],
    )
    hub = FakeHub(hub_root, {"index/part-00000.parquet": part})
    rows = cap.located_rows(hub, hub, ["platform", "photo_id"])
    assert rows == [{"platform": "flickr", "photo_id": "1"}, {"platform": "wikimedia", "photo_id": "4"}]
    assert "index parts read: started, 1 to do" in steps()


def test_dropped_photos_name_the_shard_of_each_photo_above_the_cap(write_table, tmp_path, hub_root):
    rows = [("mapillary", str(n), PARIS, "ok", f"s{n}") for n in range(3)]
    rows += [("mapillary", "9", LYON, "ok", "s9"), ("flickr", "f", PARIS, "ok", "sf")]
    hub = FakeHub(hub_root, {"index/part-00000.parquet": _index(write_table, tmp_path, rows)})
    dropped = cap.dropped_photos(hub, hub, cap=2)
    ranked = sorted(("mapillary", str(n)) for n in range(3))
    kept = set(sorted(ranked, key=lambda pair: cap.rank_key(*pair))[:2])
    assert dropped == [(p, i, f"s{i}") for p, i in ranked if (p, i) not in kept]


def test_the_command_writes_the_photos_above_the_cap_and_counts_them(tmp_path, monkeypatch, capsys):
    drops = [("flickr", "1", "flickr/a"), ("flickr", "2", "flickr/b"), ("mapillary", "3", "mapillary/a")]
    monkeypatch.setattr(cap.hub, "connect", lambda: (None, None))
    monkeypatch.setattr(cap, "dropped_photos", lambda *_: drops)
    out = tmp_path / "new" / "folder"
    for _ in range(2):  # a second run writes over the first
        cap.main(out=out)
    written = pl.read_parquet(out / "dropped.parquet")
    assert written.columns == ["platform", "photo_id", "shard"]
    assert written.rows() == drops
    said = capsys.readouterr().out.splitlines()[-1]
    assert "{'dropped': 3, 'per_platform': {'flickr': 2, 'mapillary': 1}}" in said
