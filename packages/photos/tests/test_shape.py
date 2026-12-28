import io

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from PIL import Image
from tables import data_shard, put

from pampa_photos.curate import shape
from pampa_photos.schema import FLAGS_DIR


def _png(pixels: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _wrapping() -> bytes:
    """A 2:1 picture whose left and right edges meet: a smooth band that repeats every turn."""
    x = np.arange(shape.SCORE_WIDTH)
    row = (127 + 120 * np.sin(2 * np.pi * x / shape.SCORE_WIDTH)).astype(np.uint8)
    band = np.stack([row, row, row], axis=1)
    return _png(np.broadcast_to(band, (shape.SCORE_WIDTH // 2, shape.SCORE_WIDTH, 3)))


def _cut() -> bytes:
    """A 2:1 picture whose edges do not meet: a ramp from black to white."""
    row = np.linspace(0, 255, shape.SCORE_WIDTH)
    return _png(
        np.broadcast_to(np.stack([row, row, row], axis=1), (shape.SCORE_WIDTH // 2, shape.SCORE_WIDTH, 3))
    )


def _square() -> bytes:
    return _png(np.full((400, 400, 3), 90))


def _rows(rows) -> pl.DataFrame:
    """A flags table from rows (platform, photo_id, shard number, edge score or None)."""
    measured = pl.DataFrame(
        [
            (platform, photo_id, f"{platform}/shard-{number:05d}.parquet", 2000, 1000, score)
            for platform, photo_id, number, score in rows
        ],
        schema=["platform", "photo_id", "shard", "width", "height", "edge_score"],
        orient="row",
    )
    return shape.unset(measured)


def test_dimensions_read_the_header_and_reject_bytes_that_are_not_images():
    assert shape.dimensions(_wrapping()) == (shape.SCORE_WIDTH, shape.SCORE_WIDTH // 2)
    assert shape.dimensions(b"not an image") is None


def test_is_candidate_wants_a_wide_image_twice_as_wide_as_high():
    assert shape.is_candidate(2000, 1000)
    assert shape.is_candidate(2000, 1010)
    assert not shape.is_candidate(2000, 1100)
    assert not shape.is_candidate(300, 150)
    assert shape.is_candidate(shape.MIN_WIDTH, shape.MIN_WIDTH // 2)


def test_edge_score_is_low_when_the_edges_meet_and_high_when_they_do_not():
    joined, cut = shape.edge_score(_wrapping()), shape.edge_score(_cut())
    assert joined is not None
    assert cut is not None
    assert joined * 10 < cut


def test_edge_score_is_the_step_at_the_edges_over_the_usual_step_between_columns():
    size = (shape.SCORE_WIDTH // 2, shape.SCORE_WIDTH, 3)
    noise = np.random.default_rng(0).integers(0, 256, size).astype(float)
    steps = np.abs(np.diff(noise, axis=1)).mean()
    expected = np.abs(noise[:, 0] - noise[:, -1]).mean() / steps
    assert shape.edge_score(_png(noise)) == pytest.approx(expected, rel=1e-4)
    halves = np.zeros(size)
    halves[:, shape.SCORE_WIDTH // 2 :] = 255  # one step only: far less than 1 a column on average
    assert shape.edge_score(_png(halves)) == pytest.approx(shape.SCORE_WIDTH - 1, rel=1e-4)
    assert shape.edge_score(_png(np.full(size, 90))) == 0.0


def test_edge_score_is_none_for_undecodable_bytes():
    assert shape.edge_score(b"not an image") is None


def test_check_keeps_a_row_for_every_readable_image_and_scores_only_the_2_to_1_ones(tmp_path):
    table = pq.read_table(
        put(
            tmp_path / "s.parquet",
            data_shard(
                [
                    ("flickr", "1", _wrapping()),
                    ("flickr", "2", _square()),
                    ("flickr", "3", None),
                    ("flickr", "4", b"not an image"),
                ]
            ),
        )
    )
    flags = shape.check(table, "flickr/shard-00007.parquet")
    assert flags.schema == shape.FLAGS_SCHEMA
    assert flags["photo_id"].to_list() == ["1", "2"]
    assert flags["edge_score"].is_null().to_list() == [False, True]
    assert flags["shard"].unique().to_list() == ["flickr/shard-00007.parquet"]


def test_the_threshold_is_the_quantile_of_the_mapillary_2_to_1_photos():
    rows = [("mapillary", str(i), 0, float(i)) for i in range(101)]
    flags = _rows([*rows, ("mapillary", "x", 0, None), ("flickr", "f", 0, 500.0)])
    assert shape.wrap_max(flags) == 98.0
    assert shape.wrap_max(_rows([("flickr", "f", 0, 1.0)])) is None


def test_one_rule_decides_every_platform():
    rows = [("mapillary", str(i), 0, float(i)) for i in range(101)]
    extra = [("flickr", "a", 0, 98.0), ("flickr", "b", 0, 98.5), ("inaturalist", "c", 0, None)]
    decided = shape.decide(_rows([*rows, *extra]))
    assert decided["is_360"].null_count() == 0
    assert decided.filter(pl.col("platform") != "mapillary")["is_360"].to_list() == [True, False, False]
    assert decided.filter(pl.col("platform") == "mapillary")["is_360"].sum() == 99


def test_without_mapillary_photos_nothing_is_a_360():
    assert shape.decide(_rows([("flickr", "a", 0, 0.1)]))["is_360"].to_list() == [False]


def test_pack_cuts_each_source_between_shards_and_names_the_range(tmp_path, monkeypatch):
    monkeypatch.setattr(shape, "PACK_ROWS", 2)
    flags = _rows(
        [
            ("flickr", "a", 3, 1.0),
            ("flickr", "b", 1, 1.0),
            ("flickr", "c", 1, None),
            ("wikimedia", "d", 2, 1.0),
        ]
    )
    files = shape.pack(flags, tmp_path)
    assert [repo for _, repo in files] == [
        f"{FLAGS_DIR}/flickr/shards-00001-00001.parquet",
        f"{FLAGS_DIR}/flickr/shards-00003-00003.parquet",
        f"{FLAGS_DIR}/wikimedia/shards-00002-00002.parquet",
    ]
    first = pl.read_parquet(files[0][0])
    assert first.schema == shape.FLAGS_SCHEMA
    assert first["photo_id"].to_list() == ["b", "c"]


def test_pack_keeps_a_shard_whole_even_above_the_pack_size(tmp_path, monkeypatch):
    monkeypatch.setattr(shape, "PACK_ROWS", 1)
    flags = _rows([("flickr", "a", 1, 1.0), ("flickr", "b", 1, 1.0)])
    assert [repo for _, repo in shape.pack(flags, tmp_path)] == [
        f"{FLAGS_DIR}/flickr/shards-00001-00001.parquet"
    ]


def test_read_flags_is_empty_before_the_first_sweep(hub_root):
    api = FakeHub(hub_root)
    assert shape.read_flags(api, api).schema == shape.FLAGS_SCHEMA


def test_read_flags_reads_files_written_before_a_check_was_added(hub_root):
    full = _rows([("flickr", "a", 0, 1.0)])
    for name, table in (("a", full), ("b", full.drop("is_360", "sea_km"))):
        put(hub_root / FLAGS_DIR / "flickr" / f"{name}.parquet", table.to_arrow())
    api = FakeHub(hub_root)
    flags = shape.read_flags(api, api)
    assert flags.height == 2
    assert flags.schema == shape.FLAGS_SCHEMA


def test_sweep_measures_only_the_shards_not_covered(tmp_path, hub_root, monkeypatch, steps):
    covered = put(tmp_path / "src" / "m.parquet", data_shard([("mapillary", "1", _wrapping())]))
    new = put(tmp_path / "src" / "f.parquet", data_shard([("flickr", "2", _wrapping())]))
    api = FakeHub(hub_root, {"data/mapillary/shard-00000.parquet": covered})
    shape.sweep(api, api, tmp_path / "work")
    (hub_root / "data/flickr").mkdir(parents=True)
    (hub_root / "data/flickr/shard-00000.parquet").write_bytes(
        new.read_bytes()
    )  # fetched since the last sweep
    measured = []
    check = shape.check
    monkeypatch.setattr(shape, "check", lambda table, shard: measured.append(shard) or check(table, shard))
    flags = shape.sweep(api, api, tmp_path / "work").sort("platform")
    assert measured == ["flickr/shard-00000.parquet"]  # mapillary is not measured again
    assert flags["photo_id"].to_list() == ["2", "1"]
    assert flags["is_360"].to_list() == [True, True]
    assert shape.read_flags(api, api).sort("platform").equals(flags)
    assert {message for _, message in api.uploads} == {"flags"}
    assert {"flags files read: started, 1 to do", "batches of shards measured: started, 1 to do"} <= steps()


def test_sweep_drops_the_flags_of_shards_no_longer_on_the_hub(tmp_path, hub_root):
    kept = put(tmp_path / "src" / "a.parquet", data_shard([("mapillary", "1", _square())]))
    gone = put(tmp_path / "src" / "b.parquet", data_shard([("mapillary", "2", _square())]))
    api = FakeHub(
        hub_root,
        {"data/mapillary/shard-00000.parquet": kept, "data/mapillary/shard-00001.parquet": gone},
    )
    shape.sweep(api, api, tmp_path / "work")
    (hub_root / "data/mapillary/shard-00001.parquet").unlink()  # resharded or removed since the last sweep
    flags = shape.sweep(api, api, tmp_path / "work")
    assert flags["shard"].to_list() == ["mapillary/shard-00000.parquet"]
    assert shape.read_flags(api, api)["shard"].to_list() == ["mapillary/shard-00000.parquet"]
    assert api.deletes == [f"{FLAGS_DIR}/mapillary/shards-00000-00001.parquet"]


def test_flags_written_with_the_data_folder_in_their_shard_are_read_without_it(tmp_path, hub_root):
    source = put(tmp_path / "src" / "a.parquet", data_shard([("mapillary", "1", _square())]))
    api = FakeHub(hub_root, {"data/mapillary/shard-00000.parquet": source})
    flags = shape.sweep(api, api, tmp_path / "work")
    old = flags.with_columns(shard="data/" + pl.col("shard"))
    old.write_parquet(hub_root / f"{FLAGS_DIR}/mapillary/shards-00000-00000.parquet")
    uploads = len(api.uploads)
    assert shape.sweep(api, api, tmp_path / "work").equals(flags)
    assert len(api.uploads) == uploads  # the shard is still covered: nothing is measured again


def test_sweep_with_nothing_stale_or_pending_commits_nothing(tmp_path, hub_root):
    source = put(tmp_path / "src" / "a.parquet", data_shard([("mapillary", "1", _square())]))
    api = FakeHub(hub_root, {"data/mapillary/shard-00000.parquet": source})
    shape.sweep(api, api, tmp_path / "work")
    before = (len(api.uploads), len(api.deletes))
    shape.sweep(api, api, tmp_path / "work")
    assert (len(api.uploads), len(api.deletes)) == before


def test_sweep_writes_every_checkpoint(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(shape, "CHECKPOINT_SHARDS", 1)
    files = {
        f"data/mapillary/shard-0000{n}.parquet": put(
            tmp_path / "src" / f"{n}.parquet", data_shard([("mapillary", str(n), _square())])
        )
        for n in range(2)
    }
    api = FakeHub(hub_root, files)
    commits = []
    monkeypatch.setattr(shape.hub, "commit", lambda *args: commits.append(len(args[1])))
    shape.sweep(api, api, tmp_path / "work")
    assert commits == [1, 1]
