from pampa_corpus.build import rewrite


def test_layout_copies_clean_files_rewrites_dirty_ones_and_adds_new_ones():
    old = ["e/train-00000-of-00002.parquet", "e/train-00001-of-00002.parquet"]
    layout = rewrite.layout("e", old, {"e/train-00001-of-00002.parquet"}, 1)
    assert layout.copies == {"e/train-00000-of-00003.parquet": "e/train-00000-of-00002.parquet"}
    assert layout.rewrites == {"e/train-00001-of-00003.parquet": "e/train-00001-of-00002.parquet"}
    assert layout.added == ["e/train-00002-of-00003.parquet"]
    assert layout.deletes == old


def test_layout_without_new_files_rewrites_in_place_and_deletes_nothing():
    old = ["e/train-00000-of-00002.parquet", "e/train-00001-of-00002.parquet"]
    layout = rewrite.layout("e", old, {old[1]}, 0)
    assert (layout.copies, layout.rewrites, layout.added, layout.deletes) == ({}, {old[1]: old[1]}, [], [])
