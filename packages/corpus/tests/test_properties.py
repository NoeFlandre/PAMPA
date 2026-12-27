"""Properties of the core logic, checked on many generated inputs (Hypothesis) rather than a few examples.

Each test states a rule that must hold for any input: the H3 binning, the explorer's capped sample, the
one-row-per-polygon dedup, the row ids and text hashes, the shard writer and the region chunks.
"""

import hashlib
import tempfile
from pathlib import Path

import h3
import numpy as np
import polars as pl
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pampa_common.cells import with_cells
from pampa_common.digest import sha256_text

from pampa_corpus import contracts, explorer
from pampa_corpus.build import assemble, write
from pampa_corpus.label.text import has_no_letters
from pampa_corpus.publish import geo

latitudes = st.floats(-89.9, 89.9, allow_nan=False)
longitudes = st.floats(-179.9, 179.9, allow_nan=False)
places = st.tuples(latitudes, longitudes)
SLOW = settings(max_examples=40, deadline=None)  # each example writes Parquet files


# --- H3 binning ---------------------------------------------------------------


@given(st.lists(places, min_size=1, max_size=30), st.sampled_from(explorer.RESOLUTIONS))
def test_every_row_is_binned_to_the_cell_of_its_place_and_keeps_its_place_in_order(points, resolution):
    rows = pl.DataFrame(points, schema=["lat", "lon"], orient="row").with_row_index("row")
    binned = with_cells(rows, resolution)
    assert binned["row"].to_list() == rows["row"].to_list()
    assert binned["cell"].to_list() == [h3.latlng_to_cell(lat, lon, resolution) for lat, lon in points]


@given(st.lists(st.tuples(latitudes, longitudes, st.integers(0, 1000)), min_size=1, max_size=30))
def test_hex_counts_keep_every_count_once(points):
    frame = pl.DataFrame(points, schema=["lat", "lon", "n"], orient="row")
    counts = geo.hex_counts(frame)
    assert counts["n"].sum() == frame["n"].sum()
    assert counts["cell"].is_unique().all()


# --- The explorer's capped sample ---------------------------------------------


@given(st.lists(st.integers(1, 50), min_size=1, max_size=20), st.integers(0, 500))
def test_cap_is_the_largest_per_group_number_that_fits_the_target(sizes, target):
    groups = np.array(sizes)
    keep = explorer.cap(groups, target)
    assert 1 <= keep <= groups.max()
    assert keep == 1 or np.minimum(groups, keep).sum() <= target
    assert keep == groups.max() or np.minimum(groups, keep + 1).sum() > target


@st.composite
def pools(draw: st.DrawFn) -> pl.DataFrame:
    """Relevant rows at a few places and sources; some texts repeat, some are too short to sample."""
    n = draw(st.integers(1, 40))
    texts = st.sampled_from(["x" * explorer.MIN_CHARS + str(i) for i in range(8)] + ["short"])
    return pl.DataFrame(
        {
            "id": [f"{i:04d}" for i in range(n)],
            "text": draw(st.lists(texts, min_size=n, max_size=n)),
            "source": draw(st.lists(st.sampled_from(explorer.SOURCES), min_size=n, max_size=n)),
            "place": draw(
                st.lists(
                    st.sampled_from([(48.85, 2.35), (45.76, 4.84), (-33.9, 18.4)]), min_size=n, max_size=n
                )
            ),
        }
    ).with_columns(
        lat=pl.col("place").list.get(0),
        lon=pl.col("place").list.get(1),
        text_sha256=pl.col("text").map_elements(sha256_text, return_dtype=pl.String),
    )


def _sample(pool: pl.DataFrame, target: int) -> pl.DataFrame:
    rows = pool.drop("place").with_columns(
        *(
            pl.lit(None, pl.String).alias(c)
            for c in explorer.SENTENCE_COLUMNS
            if c not in {*pool.columns, "cell"}
        )
    )
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as scratch:
        pool.select("text_sha256").write_parquet(Path(folder) / "train-00000-of-00001.parquet")
        return explorer.sample(rows.lazy(), Path(folder), Path(scratch), target)


@SLOW
@given(pools(), st.integers(1, 40))
def test_every_cell_with_a_text_to_sample_keeps_at_least_one_and_no_text_twice(pool, target):
    sample = _sample(pool, target)
    # A text written more than once is sampled at its smallest id only, so only that row's cell must show.
    long = pool.filter(pl.col("text").str.len_chars() >= explorer.MIN_CHARS)
    first = with_cells(long.sort("id").unique("text_sha256", keep="first"), explorer.RESOLUTION)
    assert set(sample["cell"]) == set(first["cell"])
    assert sample.join(pool, on="id")["text_sha256"].is_unique().all()
    assert sample["id"].is_sorted()


@SLOW
@given(pools(), st.integers(1, 40))
def test_no_cell_and_source_gets_more_than_the_cap(pool, target):
    sample = _sample(pool, target)
    per_group = sample.join(pool, on="id").group_by("cell", "source").len()["len"].to_list()
    distinct = pool.filter(pl.col("text").str.len_chars() >= explorer.MIN_CHARS).unique("text_sha256")
    groups = with_cells(distinct, explorer.RESOLUTION).group_by("cell", "source").len()["len"].to_numpy()
    if groups.size:
        assert max(per_group) <= explorer.cap(groups, target)


# --- One row per polygon ------------------------------------------------------


@given(
    st.lists(
        st.tuples(
            st.sampled_from(["way/1", "way/2", "relation/3"]),
            st.sampled_from(["algeria-latest", "angola-latest"]),
        ),
        min_size=1,
        max_size=20,
    ),
    st.lists(st.sampled_from(list(assemble.SOURCE_RANK)), min_size=20, max_size=20),
)
def test_pick_polygons_keeps_each_polygon_once_from_its_best_region_and_source(pairs, sources):
    candidates = pl.DataFrame(
        {
            "polygon_id": [p for p, _ in pairs],
            "stem": [s for _, s in pairs],
            "source": sources[: len(pairs)],
            "name": "n",
            "osm_tag": "t",
            "lat": 1.0,
            "lon": 2.0,
            "area_m2": 3.0,
            "geometry": b"\x01",
        }
    )
    priority = pl.DataFrame({"stem": ["angola-latest", "algeria-latest"], "priority": [0, 1]})
    picked = assemble.pick_polygons(candidates.lazy(), priority.lazy()).collect()
    assert sorted(picked["polygon_id"]) == sorted(set(candidates["polygon_id"]))
    best = candidates.join(priority, on="stem").sort("priority").group_by("polygon_id").first()
    assert dict(picked.select("polygon_id", "region").iter_rows()) == {
        p: s.removesuffix("-latest") for p, s in best.select("polygon_id", "stem").iter_rows()
    }


# --- Row ids and text hashes ---------------------------------------------------


@given(
    st.lists(
        st.tuples(st.sampled_from(list(assemble.SOURCE_RANK)), st.text(), st.integers(0, 10**6)), unique=True
    )
)
def test_row_ids_are_one_per_source_document_and_position(keys):
    frame = pl.DataFrame(keys, schema=["source", "doc_key", "position"], orient="row")
    ids = frame.select(assemble.row_id())["id"]
    assert ids.is_unique().all()
    assert ids.str.len_chars().eq(32).all()
    assert ids.to_list() == frame.select(assemble.row_id())["id"].to_list()  # stable


@given(st.text())
def test_a_text_is_keyed_by_the_sha256_of_its_exact_bytes(text):
    assert sha256_text(text) == hashlib.sha256(text.encode()).hexdigest()
    assert has_no_letters(text) == (not any(ch.isalpha() for ch in text))


# --- Shards ---------------------------------------------------------------------


@SLOW
@given(st.lists(st.integers(0, 40), min_size=1, max_size=6), st.integers(1, 25))
@example(frame_sizes=[0, 1], per_shard=1)
def test_written_shards_hold_every_row_in_order_and_keep_the_contracts(frame_sizes, per_shard):
    frames, start = [], 0
    for size in frame_sizes:
        frames.append(pl.DataFrame({"id": [str(i) for i in range(start, start + size)]}))
        start += size
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "unlabelled"
        paths = write.write_stream(iter(frames), start, out, per_shard)
        assert len(paths) == -(-start // per_shard)
        written = pl.read_parquet(paths) if paths else pl.DataFrame({"id": []}, schema={"id": pl.String})
        assert written["id"].to_list() == [str(i) for i in range(start)]
        assert contracts.problems(Path(folder)) == []
