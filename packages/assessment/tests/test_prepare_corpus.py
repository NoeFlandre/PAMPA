"""The prepare commands from start to finish on a tiny corpus, without a map or a Hub."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest
from pampa_common.hub import Hub

from pampa_assessment import settings
from pampa_assessment.cli import hub_io, prepare
from pampa_assessment.prepare import worldcover
from pampa_assessment.prepare.labelling import Label

ROUND = settings.DEFAULT_ROUND
FILES = 3
PER_FILE = 8


def _sentences(file: int) -> pl.DataFrame:
    """One file of the corpus: half English, half translated, every fourth one linked to two polygons."""
    numbers = range(file * PER_FILE, (file + 1) * PER_FILE)
    return pl.DataFrame(
        {
            "id": [f"s{n}" for n in numbers],
            "text": [f"text {n}" for n in numbers],
            "translation": ["original" if n % 2 else "nllb" for n in numbers],
            "polygon_ids": [[f"way/{n}"] if n % 4 < 2 else [f"way/{n}", "way/0"] for n in numbers],
            "region": "france",
            "lat": 45.0,
            "lon": [5.0 + n % 8 for n in numbers],
            "text_en": [f"english {n}" for n in numbers],
            "translation_language": "fra_Latn",
        }
    )


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A local copy of the corpus. The round says no to the last file, and way/1 has no EUNIS label."""
    folder = tmp_path / "corpus"
    numbers = range(FILES * PER_FILE)
    polygons = [f"way/{n}" for n in numbers]
    tables = {f"data/fr/a/part-{file}.parquet": _sentences(file) for file in range(FILES)} | {
        settings.LABELLING_ROUNDS[ROUND]: pl.DataFrame(
            {"id": [f"s{n}" for n in numbers], "decision": ["yes" if n < 16 else "no" for n in numbers]}
        ),
        "polygons/eunis/part-0.parquet": pl.DataFrame(
            {
                "polygon_id": polygons,
                "eunis_code": [None if n == 1 else [1101, 9101] for n in numbers],
                "eunis_shares": [None if n == 1 else [0.95, 0.05] for n in numbers],
            }
        ),
        "polygons/shapes/part-0.parquet": pl.DataFrame(
            {"polygon_id": polygons, "geometry": [name.encode() for name in polygons]}
        ),
    }
    for name, table in tables.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(path)
    return folder


def _labels(shapes: list[bytes], *_: object) -> list[Label]:
    """The WorldCover map: way/9 lies on no classified pixel."""
    return [Label() if shape == b"way/9" else Label((10, 40), (0.6, 0.4), "polygon") for shape in shapes]


def _codes(lon: list[float], *_: object) -> list[int | None]:
    """The code under each photo: the one at 1° east lies on no classified pixel."""
    return [None if x == 1.0 else 1101 for x in lon]


@pytest.fixture(autouse=True)
def outside(corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Hub serves the local corpus, and the maps answer without a file."""

    def snapshot(_: Hub, _repo: str, names: list[str], *, revision: str) -> Path:
        assert revision == settings.SOURCE_DATASET_REVISION
        for name in names:
            (tmp_path / "hub" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(corpus / name, tmp_path / "hub" / name)
        return tmp_path / "hub"

    names = [path.relative_to(corpus).as_posix() for path in corpus.rglob("*.parquet")]
    monkeypatch.setattr(Hub, "snapshot", snapshot)

    def source_files(prefix: str, _revision: str = "") -> list[str]:
        return [name for name in names if name.startswith(prefix)]

    monkeypatch.setattr(hub_io, "source_files", source_files)
    monkeypatch.setattr(worldcover, "label_wkb", _labels)
    monkeypatch.setattr("pampa_assessment.prepare.photos.point_codes", _codes)
    monkeypatch.setattr(worldcover, "label_points", _codes)
    monkeypatch.setattr(prepare, "_write_worldcover_vrt", lambda folder: folder)
    monkeypatch.setattr(hub_io, "eunis_legend", lambda _folder: pl.DataFrame({"code": [1101]}))


def _read(root: Path, table: str) -> pl.DataFrame:
    return pl.read_parquet(root / f"{table}.parquet")


def _check_root(root: Path, *, order: set[str], pool: set[str]) -> None:
    assert set(_read(root, "order")["id"]) == order
    assert _read(root, "order")["position"].to_list() == list(range(len(order)))
    assert set(_read(root, "pool")["id"]) == pool
    # Only the run's own files stay: the parts of the pool are gone.
    assert {path.name for path in root.iterdir()} == {
        "legend.parquet",
        "order.parquet",
        "pool.parquet",
        "variant.json",
    }


@pytest.mark.parametrize("parts", [1, 2, 16])
def test_prepare_gives_the_same_run_however_many_parts_it_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], parts: int
) -> None:
    root = tmp_path / "root"
    prepare._prepare(root, parts=parts)

    # English, one polygon, decided yes, with a EUNIS label: s1 has no label.
    _check_root(root, order={"s5", "s9", "s13"}, pool={"s5", "s9", "s13"})
    assert _read(root, "pool").columns == prepare.POOL_COLUMNS
    assert _read(root, "order")["id"].to_list() == ["s9", "s13", "s5"]
    assert _read(root, "order")["gold_codes"].to_list() == [[1101]] * 3
    record = json.loads((root / "variant.json").read_text(encoding="utf-8"))
    assert record == {"landuse": "yes", "round": ROUND}
    assert capsys.readouterr().out.endswith("Z pool 3 sentences, order 3 rows\n")


def test_prepare_leaves_no_pool_when_a_later_step_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job script takes a root with a pool as done, so the pool comes last."""

    def fails(_folder: Path) -> None:
        raise OSError("no network")

    monkeypatch.setattr(hub_io, "eunis_legend", fails)
    with pytest.raises(OSError, match="no network"):
        prepare._prepare(tmp_path / "root")
    assert not (tmp_path / "root" / "pool.parquet").exists()


def test_prepare_takes_the_sentences_decided_no(tmp_path: Path) -> None:
    prepare._prepare(tmp_path / "root", landuse="no")
    _check_root(tmp_path / "root", order={"s17", "s21"}, pool={"s17", "s21"})


def test_prepare_worldcover_keeps_the_sentences_the_map_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    prepare._prepare_worldcover(root, ROUND, parts=2, workers=1, oversample=10)

    _check_root(root, order={"s1", "s5", "s13"}, pool={"s1", "s5", "s9", "s13"})
    assert "geometry" not in _read(root, "order").columns
    assert json.loads((root / "variant.json").read_text(encoding="utf-8"))["task"] == "worldcover"
    assert capsys.readouterr().out.endswith("Z pool 4, order 3\n")


def _translated(corpus: Path, tmp_path: Path, task: str) -> tuple[Path, Path]:
    translated, matched = tmp_path / "translated", tmp_path / "matched"
    prepare._prepare_translated(corpus, ROUND, task, translated, matched, workers=1, oversample=10)
    return translated, matched


def test_prepare_translated_matches_english_sentences_of_the_same_places(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shift = pl.read_parquet(corpus / "data/fr/a/part-0.parquet").with_columns(
        lon=pl.when(pl.col("id") == "s5").then(4.0 + 5.0).otherwise(pl.col("lon"))
    )
    shift.write_parquet(corpus / "data/fr/a/part-0.parquet")
    translated, matched = _translated(corpus, tmp_path, "eunis")

    _check_root(translated, order={"s0", "s4", "s8", "s12"}, pool={"s0", "s4", "s8", "s12"})
    # Of the English pool (s5, s9, s13), only s5 lies in a cell of the translated sample.
    _check_root(matched, order={"s5"}, pool={"s5", "s9", "s13"})
    texts = _read(translated, "order").sort("id").select("text", "source_text", "language")
    assert texts.row(0) == ("english 0", "text 0", "fra_Latn")
    assert capsys.readouterr().out.count("pool 4") == 1


def test_prepare_translated_with_worldcover_keeps_only_the_size_of_its_pools(
    corpus: Path, tmp_path: Path
) -> None:
    translated, matched = _translated(corpus, tmp_path, "worldcover")

    assert set(_read(translated, "order")["id"]) == {"s0", "s4", "s8", "s12"}
    assert _read(matched, "order").height == 0
    for root, size in ((translated, 4), (matched, 4)):
        assert not (root / "pool.parquet").exists()
        assert json.loads((root / "variant.json").read_text(encoding="utf-8"))["pool"] == size


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    """Five photos: the fourth was not stored and the fifth has a caption cut short."""
    keys = pl.DataFrame({"platform": "flickr", "photo_id": [str(n) for n in range(5)]})
    folder = tmp_path / "photos"
    folder.mkdir()
    keys.with_columns(
        lat=pl.lit(45.0),
        lon=pl.Series([float(n) for n in range(5)]),
        status=pl.Series(["ok"] * 3 + ["gone", "ok"]),
    ).write_parquet(folder / "index__part-0.parquet")
    for model in ("gemma-4-E4B-it", "LFM3-VL-2B"):
        keys.with_columns(
            caption=pl.lit(model + " ") + pl.col("photo_id"),
            finish_reason=pl.Series(["stop"] * 4 + ["length"]),
        ).write_parquet(folder / f"captions__{model}__part-0.parquet")
    return folder


Command = Callable[[Path, Path], None]


def _eunis_photos(photos: Path, out: Path) -> None:
    prepare._prepare_photos(photos, photos, photos, out)


def _worldcover_photos(photos: Path, out: Path) -> None:
    prepare._prepare_photos_worldcover(photos, photos, out, workers=1, oversample=10)


@pytest.mark.parametrize(
    ("command", "said"),
    [(_eunis_photos, "eligible 2 photos, order 2"), (_worldcover_photos, "paired 3, labelled 2, order 2")],
)
def test_the_photo_commands_give_both_captions_of_the_photos_on_the_map(
    photos: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: Command, said: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()

    command(photos, out)

    order = _read(out, "order").sort("id")
    assert order.select("id", "gemma4", "lfm3_vl").rows() == [
        ("flickr/0", "gemma-4-E4B-it 0", "LFM3-VL-2B 0"),
        ("flickr/2", "gemma-4-E4B-it 2", "LFM3-VL-2B 2"),
    ]
    assert order["gold_codes"].to_list() == [[1101], [1101]]
    assert set(_read(out, "pool")["id"]) == {"flickr/0", "flickr/2"}
    assert capsys.readouterr().out.endswith(f"Z {said}\n")
