"""The prepare commands' local steps: run roots, pools and the photo roots of each captioner."""

import json
from pathlib import Path

import polars as pl
import pytest
import typer

from pampa_assessment import settings
from pampa_assessment.cli import prepare
from pampa_assessment.publish.record import RunRecord
from support import photo_order

ROUND = settings.DEFAULT_ROUND


def _run(tmp_path: Path, task: str = "eunis") -> prepare.Translation:
    return prepare.Translation(
        source=tmp_path / "source",
        labelling_round=ROUND,
        task=task,
        translated=tmp_path / "translated",
        matched=tmp_path / "matched",
        workers=1,
        oversample=10,
    )


def _pool(height: int) -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "id": [f"s{index}" for index in range(height)],
            "text": "a",
            "cell": "c",
            "polygon_id": "p",
            "gold_codes": [[0]] * height,
            "extra": 1,
        }
    )


def test_local_scans_the_columns_of_the_local_copy(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    pl.DataFrame({"id": ["a"], "text": ["t"], "x": [1]}).write_parquet(tmp_path / "data" / "part.parquet")

    assert prepare._local(tmp_path, "data/*.parquet", ["id", "text"]).collect().columns == ["id", "text"]


@pytest.mark.parametrize(("task", "keep"), [("eunis", True), ("worldcover", False)])
def test_a_translated_run_writes_its_root_and_its_pool(tmp_path: Path, task: str, *, keep: bool) -> None:
    run = _run(tmp_path, task)
    order, legend = pl.DataFrame({"id": ["s0"]}), pl.DataFrame({"code": [0]})

    prepare._write_run(run.translated, order, legend, run, "translated")
    prepare._write_pool(run.translated, _pool(3), keep=keep)

    assert pl.read_parquet(run.translated / "order.parquet").equals(order)
    assert pl.read_parquet(run.translated / "legend.parquet").equals(legend)
    record = RunRecord.read(run.translated)
    assert (record.task, record.sentences, record.pool, record.labelling_round) == (
        task,
        "translated",
        3,
        ROUND,
    )
    assert record.folder.endswith("sentences/translated/" + settings.ROUND_FOLDERS[ROUND])
    pool = run.translated / "pool.parquet"
    assert pool.exists() is keep
    if keep:
        assert pl.read_parquet(pool).columns == prepare.POOL_COLUMNS


@pytest.fixture
def prepared(tmp_path: Path) -> Path:
    """A prepared photo folder: the order with both captions, and the pool."""
    folder = tmp_path / "prepared"
    folder.mkdir()
    photo_order().write_parquet(folder / "order.parquet")
    pl.DataFrame({"id": ["flickr/1"]}).write_parquet(folder / "pool.parquet")
    return folder


def test_a_photo_root_takes_one_captioners_text_and_the_eunis_legend(prepared: Path, tmp_path: Path) -> None:
    legend = tmp_path / "eunis.parquet"
    pl.DataFrame({"code": [1101]}).write_parquet(legend)
    root = tmp_path / "root"

    prepare._photo_root(prepared, root, "lfm3_vl", legend)

    assert pl.read_parquet(root / "order.parquet")["text"].to_list() == ["lfm words"]
    assert pl.read_parquet(root / "legend.parquet").equals(pl.read_parquet(legend))
    assert pl.read_parquet(root / "pool.parquet").equals(pl.read_parquet(prepared / "pool.parquet"))
    record = json.loads((root / "variant.json").read_text(encoding="utf-8"))
    assert record == {
        "landuse": "photos",
        "unit": "photo",
        "captioner": "lfm3_vl",
        "task": "eunis",
        "folder": "eunis/photos/lfm3_vl",
        "source_revision": settings.PHOTO_DATASET_REVISION,
    }


def test_a_worldcover_photo_root_writes_the_worldcover_legend(prepared: Path, tmp_path: Path) -> None:
    root = tmp_path / "root"

    prepare._photo_root(prepared, root, "gemma4", task="worldcover")

    assert pl.read_parquet(root / "legend.parquet").height > 0
    assert RunRecord.read(root).folder == "worldcover/photos/gemma4"


def test_a_eunis_photo_root_needs_a_legend(prepared: Path, tmp_path: Path) -> None:
    with pytest.raises(typer.BadParameter, match="--legend"):
        prepare._photo_root(prepared, tmp_path / "root", "gemma4")
