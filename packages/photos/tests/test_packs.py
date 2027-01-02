import itertools

import pyarrow as pa
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pampa_photos import packs


def test_parse_reads_single_files_and_packs_and_refuses_the_rest():
    assert packs.parse("shard-00007.parquet") == packs.Covered("shard", 7, 7, packed=False)
    assert packs.parse("parts-00003-00009.parquet") == packs.Covered("part", 3, 9, packed=True)
    for bad in ["subset-00001.parquet", "shards-00001.parquet", "shard-00001-00002.parquet", "x.parquet"]:
        assert packs.parse(bad) is None


def test_names_of_a_pack_are_the_single_files_of_its_range():
    covered = packs.parse("shards-00003-00005.parquet")
    assert covered is not None
    assert covered.names() == [
        "shard-00003.parquet",
        "shard-00004.parquet",
        "shard-00005.parquet",
    ]


def test_is_single_tells_a_one_shard_file_from_a_pack():
    assert packs.is_single("captions/m/flickr/shard-00001.parquet")
    assert not packs.is_single("captions/m/flickr/shards-00001-00004.parquet")
    assert not packs.is_single("shape360/flickr/subset-00000.parquet")


def test_done_names_and_expand_open_the_packs():
    paths = ["e/flickr/shard-00009.parquet", "e/flickr/shards-00001-00002.parquet", "e/flickr/notes.parquet"]
    assert packs.done_names(paths) == {"shard-00009.parquet", "shard-00001.parquet", "shard-00002.parquet"}
    assert packs.expand([*paths, "top.parquet"]) == {
        "e/flickr/shard-00009.parquet",
        "e/flickr/shard-00001.parquet",
        "e/flickr/shard-00002.parquet",
        "e/flickr/notes.parquet",
        "top.parquet",
    }


@pytest.mark.parametrize(
    ("sizes", "budget", "expected"),
    [
        ([], 10, []),
        ([3, 3], 10, [(0, 2)]),
        ([10, 10, 10], 10, [(0, 1), (1, 1), (2, 1)]),
        ([10, 10, 10], 25, [(0, 2), (2, 1)]),
        ([10, 10, 10, 10, 10], 25, [(0, 2), (2, 2), (4, 1)]),
        ([5, 50, 5], 20, [(0, 1), (1, 1), (2, 1)]),  # an oversized item gets a piece of its own
        ([10, 10, 10, 12, 12, 1], 25, [(0, 2), (2, 2), (4, 2)]),  # each piece starts a new budget
    ],
)
def test_split_offsets_keeps_pieces_within_the_budget(sizes, budget, expected):
    assert packs.split_offsets(sizes, budget) == expected


SIZES = st.lists(st.integers(min_value=0, max_value=100), max_size=40)
BUDGETS = st.integers(min_value=1, max_value=150)


@given(SIZES, BUDGETS)
def test_split_offsets_covers_every_item_once_and_in_order(sizes, budget):
    pieces = packs.split_offsets(sizes, budget)
    covered = [i for start, length in pieces for i in range(start, start + length)]
    assert covered == list(range(len(sizes)))
    assert all(length >= 1 for _, length in pieces)


@given(SIZES, BUDGETS)
def test_split_offsets_keeps_each_piece_within_the_budget_unless_it_is_one_item(sizes, budget):
    for start, length in packs.split_offsets(sizes, budget):
        assert length == 1 or sum(sizes[start : start + length]) <= budget


@given(SIZES, BUDGETS)
def test_split_offsets_closes_a_piece_only_when_the_next_item_overflows_it(sizes, budget):
    pieces = packs.split_offsets(sizes, budget)
    for (start, length), (next_start, _) in itertools.pairwise(pieces):
        assert sum(sizes[start : start + length]) + sizes[next_start] > budget


def _rows(*rows: tuple[str, str]) -> pa.Table:
    """A table of (shard, photo_id) rows, with a float16 column that a pack keeps as it is."""
    shards, ids = zip(*rows, strict=True)
    return pa.table(
        {"photo_id": list(ids), "shard": list(shards), "value": pa.array([1.5] * len(ids), pa.float16())}
    )


def test_pack_cuts_each_source_between_shards_and_names_the_range():
    table = _rows(
        ("flickr/shard-00003.parquet", "a"),
        ("flickr/shard-00001.parquet", "c"),
        ("flickr/shard-00001.parquet", "b"),
        ("data/wikimedia/shard-00002.parquet", "d"),
    )
    packed = packs.pack(table, max_rows=2)
    assert [name for name, _ in packed] == [
        "flickr/shards-00001-00001.parquet",
        "flickr/shards-00003-00003.parquet",
        "wikimedia/shards-00002-00002.parquet",
    ]
    first = packed[0][1]
    assert first["photo_id"].to_pylist() == ["b", "c"]
    assert first.schema == table.schema


def test_pack_joins_small_shards_and_keeps_a_big_one_whole():
    table = _rows(
        ("flickr/shard-00000.parquet", "a"),
        ("flickr/shard-00001.parquet", "b"),
        ("flickr/shard-00002.parquet", "c"),
        ("flickr/shard-00002.parquet", "d"),
        ("flickr/shard-00002.parquet", "e"),
    )
    packed = packs.pack(table, max_rows=2)
    assert [(name, rows.num_rows) for name, rows in packed] == [
        ("flickr/shards-00000-00001.parquet", 2),
        ("flickr/shards-00002-00002.parquet", 3),
    ]
