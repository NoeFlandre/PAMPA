from pampa_corpus.build import rewrite


def test_layout_renumbers_the_old_files_and_adds_new_ones():
    old = ["e/train-00000-of-00002.parquet", "e/train-00001-of-00002.parquet"]
    layout = rewrite.layout("e", old, 1)
    assert layout.copies == {
        "e/train-00000-of-00003.parquet": "e/train-00000-of-00002.parquet",
        "e/train-00001-of-00003.parquet": "e/train-00001-of-00002.parquet",
    }
    assert layout.added == ["e/train-00002-of-00003.parquet"]
    assert layout.deletes == old


def test_layout_without_new_files_changes_nothing():
    old = ["e/train-00000-of-00002.parquet", "e/train-00001-of-00002.parquet"]
    layout = rewrite.layout("e", old, 0)
    assert (layout.copies, layout.added, layout.deletes) == ({}, [], [])
