"""``pampa_common.files``: a file is replaced whole or not at all."""

from pathlib import Path

import pytest

from pampa_common import files


def test_replacing_swaps_the_file_in_at_once_and_leaves_no_temporary(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    path.write_text("old")
    with files.replacing(path) as temporary:
        temporary.write_text("new")
        assert path.read_text() == "old"  # a reader sees the old file until the block ends
    assert path.read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]


def test_two_writers_of_one_file_do_not_share_a_temporary(tmp_path: Path) -> None:
    path = tmp_path / "vectors.parquet"
    with files.replacing(path) as first, files.replacing(path) as second:
        assert first != second
        for temporary in (first, second):
            assert temporary.parent == tmp_path
            assert temporary.name.startswith("vectors.parquet.")
            assert temporary.suffix == ".tmp"  # no reader of *.parquet takes it for a table
            temporary.write_text(temporary.name)
    assert [p.name for p in tmp_path.iterdir()] == ["vectors.parquet"]


def test_save_passes_the_options_on_and_keeps_the_old_file_when_the_write_fails(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"

    def write(file: Path, text: str, *, end: str) -> None:
        file.write_text(text + end, encoding="utf-8")
        if not text:
            raise ValueError("empty")

    files.save(path, write, "a", end="!")
    assert path.read_text() == "a!"
    with pytest.raises(ValueError, match="empty"):
        files.save(path, write, "", end="!")
    assert path.read_text() == "a!"
    assert [p.name for p in tmp_path.iterdir()] == ["table.csv"]


def test_save_text_writes_utf8(tmp_path: Path) -> None:
    files.save_text(tmp_path / "card.md", "Forêt")
    assert (tmp_path / "card.md").read_bytes() == "Forêt".encode()


def test_replacing_keeps_the_old_file_and_drops_the_temporary_when_the_block_fails(tmp_path: Path) -> None:
    path = tmp_path / "table.parquet"
    path.write_text("old")

    def write_half() -> None:
        with files.replacing(path) as temporary:
            temporary.write_text("half")
            raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        write_half()
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["table.parquet"]


def test_replacing_tolerates_a_block_that_wrote_nothing_before_failing(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="down"), files.replacing(tmp_path / "a.bin"):
        raise OSError("down")
    assert not list(tmp_path.iterdir())
