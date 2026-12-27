"""``pampa_common.files``: a file is replaced whole or not at all."""

import os
import socket
import subprocess
import sys
import time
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


def test_the_temporary_is_beside_the_file_and_no_glob_for_its_type_finds_it(tmp_path: Path) -> None:
    with files.replacing(tmp_path / "vectors.parquet") as temporary:
        temporary.touch()
        assert temporary.parent == tmp_path
        assert temporary.name.startswith("vectors.parquet.")
        assert not list(tmp_path.glob("*.parquet"))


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


# Another process that writes `path`: it says when it is halfway, then waits for a line before it ends.
WRITER = """
import sys
from pathlib import Path
from pampa_common import files
with files.replacing(Path(sys.argv[1])) as temporary:
    temporary.write_text("theirs")
    print("halfway", flush=True)
    sys.stdin.readline()
"""


def _start_writer(path: Path) -> subprocess.Popen[str]:
    writer = subprocess.Popen(  # noqa: S603 (this Python, on the code above)
        [sys.executable, "-c", WRITER, str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert writer.stdout is not None
    assert writer.stdout.readline() == "halfway\n"
    return writer


def test_two_processes_can_replace_the_same_file_at_once(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    with _start_writer(path) as writer:
        with files.replacing(path) as temporary:
            temporary.write_text("ours")
        assert path.read_text() == "ours"
        writer.communicate("go on\n")
    assert writer.returncode == 0
    assert path.read_text() == "theirs"  # the last to end wins
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]


def test_the_next_write_in_the_folder_removes_what_a_killed_process_left(tmp_path: Path) -> None:
    with _start_writer(tmp_path / "a.json") as writer:
        writer.kill()
    assert len(list(tmp_path.iterdir())) == 1
    with files.replacing(tmp_path / "b.json") as temporary:
        temporary.touch()
    assert [p.name for p in tmp_path.iterdir()] == ["b.json"]


@pytest.mark.parametrize(("hours", "kept"), [(23, True), (25, False)])
def test_a_temporary_of_another_machine_is_removed_after_a_day(
    tmp_path: Path, hours: int, *, kept: bool
) -> None:
    # No process of this machine can have this number, so only the name of the machine protects the file.
    other = tmp_path / "a.json.9999999@another-node.tmp"
    other.touch()
    written = time.time() - hours * 3600
    os.utime(other, (written, written))
    with files.replacing(tmp_path / "b.json") as temporary:
        temporary.touch()
    assert other.exists() is kept


def test_a_temporary_of_someone_else_is_never_removed(tmp_path: Path) -> None:
    foreign = tmp_path / "download.tmp"
    foreign.touch()
    os.utime(foreign, (0, 0))
    with files.replacing(tmp_path / "b.json") as temporary:
        temporary.touch()
    assert foreign.exists()


def test_replacing_swaps_a_whole_folder(tmp_path: Path) -> None:
    path = tmp_path / "shards"
    path.mkdir()
    (path / "old").touch()
    with files.replacing(path) as temporary:
        temporary.mkdir()
        (temporary / "new").touch()
        assert [p.name for p in path.iterdir()] == ["old"]
    assert [p.name for p in path.iterdir()] == ["new"]
    assert [p.name for p in tmp_path.iterdir()] == ["shards"]


def test_replacing_drops_a_half_written_folder_when_the_block_fails(tmp_path: Path) -> None:
    def write_half() -> None:
        with files.replacing(tmp_path / "shards") as temporary:
            temporary.mkdir()
            (temporary / "half").touch()
            raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        write_half()
    assert not list(tmp_path.iterdir())


def test_the_next_write_removes_a_folder_that_a_killed_process_left(tmp_path: Path) -> None:
    with _start_writer(tmp_path / "a") as writer:
        writer.kill()
    [left] = tmp_path.iterdir()
    left.unlink()
    left.mkdir()
    (left / "half").touch()
    with files.replacing(tmp_path / "b.json") as temporary:
        temporary.touch()
    assert [p.name for p in tmp_path.iterdir()] == ["b.json"]


def test_replacing_starts_empty_when_a_killed_process_had_the_same_number(tmp_path: Path) -> None:
    left = tmp_path / f"shards.{os.getpid()}@{socket.gethostname()}.tmp"
    left.mkdir()
    (left / "half").touch()
    with files.replacing(tmp_path / "shards") as temporary:
        assert temporary == left
        temporary.mkdir()
    assert not list((tmp_path / "shards").iterdir())
