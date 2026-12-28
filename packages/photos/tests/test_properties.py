"""Properties of the core logic, checked on many generated inputs (Hypothesis).

Each test states a rule that must hold for any input, not only for the examples of the other tests: the
explorer sample keeps a photo for every cell the map shows, the density cap keeps exactly its quota, counts
and caption means cover every photo, and file names round-trip.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from pampa_photos import schema
from pampa_photos.curate import cap
from pampa_photos.publish import explorer

PLATFORMS = st.sampled_from(["flickr", "mapillary", "wikimedia", "inaturalist"])


@st.composite
def _photos(draw: st.DrawFn) -> pl.DataFrame:
    """Photos with a unique key and hash id, and a cell at two Detail sizes (`a` coarse, `b` fine)."""
    keys = draw(st.lists(st.tuples(PLATFORMS, st.text("0123456789", min_size=1, max_size=4)), unique=True))
    coarse = draw(st.lists(st.integers(0, 3), min_size=len(keys), max_size=len(keys)))
    fine = draw(st.lists(st.integers(0, 2), min_size=len(keys), max_size=len(keys)))
    return pl.DataFrame(
        {
            "platform": [p for p, _ in keys],
            "photo_id": [i for _, i in keys],
            "id": [explorer.photo_id(p, i) for p, i in keys],
            "a": coarse,
            "b": [c * 3 + f for c, f in zip(coarse, fine, strict=True)],  # each fine cell inside one coarse
        },
        schema={"platform": pl.String, "photo_id": pl.String, "id": pl.String, "a": pl.Int64, "b": pl.Int64},
    )


@given(_photos(), st.integers(1, 4))
def test_every_cell_the_map_shows_keeps_one_photo_of_each_of_its_platforms(photos, min_photos):
    sample = explorer.covering(photos, ["a", "b"], min_photos)
    for column in ("a", "b"):
        shown = photos.filter(pl.len().over(column) >= min_photos)
        wanted = shown.group_by(column, "platform").agg(pl.col("id").min())
        kept = sample.join(wanted, on=[column, "platform", "id"], how="semi")
        assert kept.height == wanted.height


@given(_photos(), st.integers(1, 4))
def test_the_sample_keeps_only_photos_some_shown_cell_needs(photos, min_photos):
    sample = explorer.covering(photos, ["a", "b"], min_photos)
    needed = pl.concat(
        photos.filter(pl.len().over(column) >= min_photos)
        .group_by(column, "platform")
        .agg(pl.col("id").min())
        .select("id")
        for column in ("a", "b")
    )
    assert set(sample["id"]) <= set(needed["id"])


@given(_photos(), st.integers(1, 4), st.randoms(use_true_random=False))
def test_the_sample_does_not_depend_on_the_order_of_the_photos(photos, min_photos, random):
    order = list(range(photos.height))
    random.shuffle(order)
    shuffled = photos[order]
    assert set(explorer.covering(shuffled, ["a", "b"], min_photos)["id"]) == set(
        explorer.covering(photos, ["a", "b"], min_photos)["id"]
    )


CAP_ROWS = st.lists(
    st.tuples(PLATFORMS, st.text("0123456789", min_size=1, max_size=4), st.integers(0, 3)),
    unique_by=lambda row: row[:2],
)


@given(CAP_ROWS, st.integers(1, 5))
def test_the_cap_keeps_exactly_its_quota_in_each_cell_with_the_smallest_keys(rows, quota):
    dropped = cap.select_drops(rows, cap=quota)
    for platform in {p for p, _, _ in rows}:
        for cell in {c for p, _, c in rows if p == platform}:
            members = [(p, i) for p, i, c in rows if (p, c) == (platform, cell)]
            gone = [m for m in members if m in dropped]
            kept = [m for m in members if m not in dropped]
            assert len(kept) == min(len(members), quota)
            assert all(cap.rank_key(*k) < cap.rank_key(*g) for k in kept for g in gone)


@given(CAP_ROWS, st.integers(1, 5), st.randoms(use_true_random=False))
def test_the_cap_does_not_depend_on_the_order_of_the_rows(rows, quota, random):
    shuffled = list(rows)
    random.shuffle(shuffled)
    assert cap.select_drops(shuffled, cap=quota) == cap.select_drops(rows, cap=quota)


PLACES = st.lists(
    st.tuples(
        PLATFORMS,
        st.text("0123456789", min_size=1, max_size=4),
        st.floats(-89.9, 89.9),
        st.floats(-179.9, 179.9),
        st.sampled_from(["ok", "http_404"]),
        st.sampled_from(["CC BY 4.0", "All Rights Reserved"]),
    ),
    unique_by=lambda row: row[:2],
    max_size=20,
)


def _index(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema=["platform", "photo_id", "lat", "lon", "status", "license"],
        orient="row",
    )


@given(PLACES)
def test_cell_counts_count_every_open_stored_photo_once_at_each_resolution(rows):
    counts = explorer.cell_counts(_index(rows), resolutions=(2, 5))
    open_photos = sum(1 for *_, status, lic in rows if status == "ok" and lic == "CC BY 4.0")
    for resolution in (2, 5):
        assert counts.filter(pl.col("resolution") == resolution)["photos"].sum() == open_photos


@settings(deadline=None)  # the first example warms up Polars, which can take longer than the default 200 ms
@given(PLACES, st.integers(1, 4), st.data())
def test_caption_means_do_not_depend_on_how_the_vectors_are_split_into_files(rows, files, data):
    photos = explorer.photo_cells(_index(rows), resolutions=(2, 4))
    vectors = data.draw(
        st.lists(
            st.lists(st.floats(-1, 1).filter(lambda v: abs(v) > 0.01), min_size=3, max_size=3),
            min_size=photos.height,
            max_size=photos.height,
        )
    )
    embeddings = photos.select(explorer.KEYS).with_columns(
        vector=pl.Series(vectors, dtype=pl.Array(pl.Float64, 3))
    )
    groups = explorer.cell_groups(photos, resolutions=(2, 4))

    def means(parts: list[pl.DataFrame]) -> pl.DataFrame:
        with TemporaryDirectory() as folder:
            paths = [Path(folder, f"{number}.parquet") for number in range(len(parts))]
            for path, part in zip(paths, parts, strict=True):
                part.write_parquet(path)
            return explorer.cell_means(groups[0], explorer.group_rows(paths, groups[1]), dims=3)

    expected = means([embeddings])
    got = means([embeddings.gather_every(files, offset=part) for part in range(files)])
    assert got.drop("vector").equals(expected.drop("vector"))
    if expected.height:
        np.testing.assert_allclose(
            np.array(got["vector"].to_list()), np.array(expected["vector"].to_list()), atol=1e-6
        )
    for resolution in (2, 4):
        assert got.filter(pl.col("resolution") == resolution)["photos"].sum() == photos.height


@given(st.integers(0, 99_998))
def test_shard_names_round_trip_and_sort_like_their_numbers(number):
    name = schema.shard_name(number)
    assert schema.shard_number(name) == number
    assert name < schema.shard_name(number + 1)
