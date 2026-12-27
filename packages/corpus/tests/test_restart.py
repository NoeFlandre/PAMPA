"""A real job killed in the middle of each file it writes starts again, and gives the same tables."""

from killed import check_restart

STAGE = """
import pytest
from pampa_corpus import rebuild
from test_rebuild import _fake_stage
_fake_stage(pytest.MonkeyPatch(), folder)
rebuild._stage_extract("x-latest", folder, folder / "extracts.csv")
"""

SHARDS = """
import polars as pl
from pampa_corpus.build.write import write_stream
frames = (pl.DataFrame({"x": range(at, at + 500)}) for at in range(0, 2000, 500))
write_stream(frames, 2000, folder / "data", rows_per_shard=800, row_group_size=100)
"""


def test_an_extract_is_staged_again_after_a_kill(tmp_path):
    assert check_restart(STAGE, tmp_path) == 2


def test_a_folder_of_shards_is_written_again_after_a_kill(tmp_path):
    assert check_restart(SHARDS, tmp_path) == 3
