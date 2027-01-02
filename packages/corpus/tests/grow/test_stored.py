"""What is read of a release on the Hub: always the version that was asked for."""

import polars as pl
import pyarrow.dataset as ds
import pytest
import release
from rehearsal.in_process import hugging_face

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import stored

__all__ = ["hugging_face"]

REGIONS = {
    "data/website/eng_Latn": ("a", "m"),
    "data/website/fra_Latn": ("a", "m"),
    "data/wikipedia/eng_Latn": ("a", "m"),
}


@pytest.fixture
def rev(hugging_face):
    """A release with two files for each source and language, and a newer one where all of them are empty."""
    files = {
        release.shard(folder, number, 2): release.parquet(pl.DataFrame({"region": [first, f"{first}z"]}))
        for folder, regions in REGIONS.items()
        for number, first in enumerate(regions)
    }
    hugging_face.publish(REPO, files, tags=("v9.0",))
    hugging_face.publish(REPO, {release.shard("texts/none"): b"newer"})
    return hub.revision_of(REPO, "v9.0")


def _rows(*rows: tuple[str, str, str]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["source", "language", "region"], orient="row")


@pytest.mark.parametrize(
    ("rows", "files"),
    [
        (
            [("website", "eng_Latn", "b"), ("website", "fra_Latn", "n"), ("wikipedia", "eng_Latn", "z")],
            [("website/eng_Latn", 0), ("website/fra_Latn", 1), ("wikipedia/eng_Latn", 1)],
        ),
        ([("website", "deu_Latn", "b")], [("website/eng_Latn", 0)]),  # a new language still needs one file
    ],
)
def test_only_the_files_that_the_rows_join_are_downloaded(rev, tmp_path, rows, files):
    stored.fetch_files_for(_rows(*rows), rev, tmp_path / "release")
    found = {
        path.relative_to(tmp_path / "release").as_posix()
        for path in (tmp_path / "release").rglob("*.parquet")
    }
    assert found == {release.shard(f"data/{folder}", number, 2) for folder, number in files}


def test_the_rows_asked_for_are_read_from_every_file(rev, steps):
    found = stored.read(rev, ["data/website/"], ["region"], ds.field("region") != "a")
    assert found["region"].to_list() == ["az", "m", "mz"] * 2
    assert steps() == {"tables of data/website/ read: started, 4 to do"}
