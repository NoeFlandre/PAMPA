"""The checks of the dataset, on a small one: all hold, and each one sees the mistake it is made for."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import polars as pl
import pytest
import shapely
from pampa_common import countries
from typer.testing import CliRunner

from pampa_photos import cli, hub, layout
from pampa_photos.curate import location, shape
from pampa_photos.publish import card, crosscheck, explorer, stac

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

PLATFORMS = ("flickr", "mapillary")
PACK = "shards-00000-00001.parquet"
LAND = shapely.MultiPolygon([shapely.box(0, 40, 10, 50)])
TESTLAND = countries.borders_from(
    [
        {
            "properties": {"ADMIN": "Testland", "CONTINENT": "Europe"},
            "geometry": shapely.geometry.mapping(shapely.box(0, 40, 10, 50)),
        }
    ]
)


def _write(path: Path, table: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)


def _index() -> pl.DataFrame:
    """Three stored photos per platform, the last one far at sea, and one that could not be downloaded."""
    rows = [
        (platform, f"{platform[0]}{n}", f"{platform}/shard-0000{n % 2}.parquet", 45.0 + n, "ok")
        for platform in PLATFORMS
        for n in range(3)
    ]
    rows = [*rows, ("flickr", "gone", None, 45.0, "http_404")]
    names = ["platform", "photo_id", "shard", "lat", "status"]
    table = pl.DataFrame(rows, schema=names, orient="row").with_columns(
        lon=pl.when(pl.col("lat") == 47).then(-30.0).otherwise(5.0),
        license=pl.lit("CC BY 4.0"),
        bytes=pl.lit(1000),
        embedded=pl.col("status") == "ok",
        captured_at=pl.format("2020-01-0{}T10:00:00", pl.int_range(pl.len()) + 1),
    )
    return countries.place(table, TESTLAND)


def _captions(stored: pl.DataFrame, model: str) -> pl.DataFrame:
    """A caption per photo: complete, the first one stopped by its token budget."""
    cut = pl.int_range(pl.len()) == 0
    return stored.select(
        "platform",
        "photo_id",
        "shard",
        caption=pl.lit("A meadow by a lake."),
        finish_reason=pl.when(cut).then(pl.lit("length")).otherwise(pl.lit("stop")),
        n_new_tokens=pl.when(cut).then(256).otherwise(20),
        max_new_tokens=pl.lit(256),
        model=pl.lit(model),
    )


def _flags(root: Path, stored: pl.DataFrame) -> pl.DataFrame:
    """The flags as the pipeline writes them: size and edge score, then the location columns."""
    measured = stored.select(
        "platform",
        "photo_id",
        "shard",
        width=2000,
        height=1000,
        edge_score=pl.when(pl.col("platform") == "mapillary").then(1.0).otherwise(9.0),
    )
    captioned = location.read_caption_flags(root / "captions" / location.CAPTIONER)
    placed = location.location_flags(
        location.stored_photos(root / "index"), captioned, LAND, datetime(2026, 1, 1, tzinfo=UTC)
    )
    decided = shape.decide(shape.unset(measured)).drop(list(location.COLUMNS))
    return decided.join(placed, on=crosscheck.KEYS).select(list(shape.FLAGS_SCHEMA))


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A dataset of six stored photos, without its images, that keeps every promise."""
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    monkeypatch.setattr(countries, "natural_earth", lambda: TESTLAND)
    monkeypatch.setattr(location, "download_land", lambda _: [])
    monkeypatch.setattr(location, "load_land", lambda _: LAND)
    root = tmp_path / "release"
    index = _index()
    _write(root / "index/part-00000.parquet", index)
    stored = index.filter(pl.col("status") == "ok")
    keys = stored.select("platform", "photo_id", "shard")
    tables = {
        "scores": keys.with_columns(score_landscape=0.5),
        "embeddings": keys.with_columns(vector=pl.lit(0.0)),
        "polygons": keys.with_columns(polygon_id=pl.lit("way/1"), area_m2=pl.lit(1e4)),
        **{f"captions/{model}": _captions(stored, model) for model in layout.CAPTION_MODELS},
        **{
            f"caption_embeddings/{model}": keys.with_columns(vector=pl.lit(0.0))
            for model in layout.CAPTION_MODELS
        },
    }
    for folder, table in tables.items():
        _write_packs(root / folder, table)
    _write_packs(root / "flags", _flags(root, stored))
    _write(root / crosscheck.COUNTS, explorer.cell_counts(index))
    stac.write(index.lazy(), root, "x/y", datetime(2026, 1, 1, tzinfo=UTC))
    cells = "The captioned photos are in 3 of these cells."
    written = card.write_card(root, _card_folder(tmp_path)).read_text(encoding="utf-8")
    (root / "README.md").write_text(f"{written}\n{cells}\n", encoding="utf-8")
    return root


def _write_packs(folder: Path, table: pl.DataFrame) -> None:
    for platform in PLATFORMS:
        _write(folder / platform / PACK, table.filter(pl.col("platform") == platform))


def _card_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "dataset"
    folder.mkdir()
    for file in card.CARD_DIR.iterdir():
        if file.is_file():
            (folder / file.name).write_bytes(file.read_bytes())
    return folder


def _found(root: Path, promise: str) -> pl.DataFrame:
    [check] = [check for check in crosscheck.CHECKS if check.promise.startswith(promise)]
    return check.broken(root)


def test_a_sound_release_keeps_every_promise(release: Path) -> None:
    for check in crosscheck.CHECKS:
        assert all(any(release.glob(pattern)) for pattern in check.reads), check.promise
        found = check.broken(release)
        assert found.is_empty(), (check.promise, found.head().to_dicts())


def _first(column: str, value: object) -> Callable[[pl.DataFrame], pl.DataFrame]:
    """Put `value` in `column` of the first row."""

    def spoil(rows: pl.DataFrame) -> pl.DataFrame:
        first = pl.int_range(pl.len()) == 0
        spoilt = pl.when(first).then(pl.lit(value, dtype=rows.schema[column])).otherwise(pl.col(column))
        return rows.with_columns(spoilt.alias(column))

    return spoil


def _lose(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.slice(1)


def _with_folder(rows: pl.DataFrame) -> pl.DataFrame:
    """The shards as the flags named them up to v4.1.3, where no other table found them."""
    return rows.with_columns(shard="data/" + pl.col("shard"))


INDEX = "index/part-00000.parquet"
FLAGS = f"flags/flickr/{PACK}"
POLYGONS = f"polygons/flickr/{PACK}"
GEMMA = f"captions/{layout.GEMMA}/flickr/{PACK}"
BREAKS: list[tuple[str, str, Callable[[pl.DataFrame], pl.DataFrame]]] = [
    ("every table keeps", INDEX, _first("license", None)),
    ("every stored photo has its flags", FLAGS, _lose),
    ("every stored photo has its flags", FLAGS, _with_folder),
    ("every stored photo has its landscape score", f"scores/flickr/{PACK}", _first("photo_id", "gone")),
    ("every stored photo has its caption by gemma4", GEMMA, _first("shard", "flickr/shard-00001.parquet")),
    ("every stored photo has its image embedding", f"embeddings/mapillary/{PACK}", _lose),
    ("every pack holds", FLAGS, _with_folder),
    ("every pack holds", GEMMA, _first("platform", "mapillary")),
    ("every pack holds", GEMMA, _first("shard", "flickr/shard-00002.parquet")),
    ("every photo is in the country", INDEX, _first("country", "Elsewhere")),
    ("every photo is in the country", INDEX, _first("continent", None)),
    ("every caption has", GEMMA, _first("caption", " ")),
    ("every caption has", GEMMA, _first("n_new_tokens", 255)),
    ("every caption has", GEMMA, _first("n_new_tokens", 0)),
    ("every caption has", GEMMA, _first("finish_reason", "error")),
    (
        "every caption has",
        GEMMA,
        lambda rows: rows.with_columns(finish_reason=pl.lit("stop"), n_new_tokens=257),
    ),
    ("every photo in a Corpus polygon", POLYGONS, _first("photo_id", "gone")),
    ("every photo in a Corpus polygon", POLYGONS, _first("shard", "elsewhere")),
    ("every flag is", FLAGS, _first("at_sea", value=True)),
    ("every flag is", FLAGS, _first("is_360", value=True)),
    ("every flag is", FLAGS, _first("sea_km", 0.01)),
    ("every flag is", GEMMA, _first("caption", "The view from an airplane window.")),
    ("the Explorer's counts", crosscheck.COUNTS, _first("photos", 9)),
    ("the STAC Collection", INDEX, _first("lat", -10.0)),
    ("the STAC Collection", INDEX, _first("captured_at", "2019-01-01")),
    ("the card's numbers", FLAGS, _first("bad_timestamp", value=True)),
    ("the card's numbers", INDEX, _first("lat", -10.0)),
]


@pytest.mark.parametrize(("promise", "file", "spoil"), BREAKS)
def test_a_wrong_table_breaks_its_promise(
    release: Path, promise: str, file: str, spoil: Callable[[pl.DataFrame], pl.DataFrame]
) -> None:
    _write(release / file, spoil(pl.read_parquet(release / file)))
    assert _found(release, promise).height


def test_a_photo_without_its_row_and_a_row_without_its_photo_are_both_named(release: Path) -> None:
    broken = crosscheck._missing_from("flags/*/*.parquet")
    assert broken(release).is_empty()
    rows = pl.read_parquet(release / FLAGS)
    lost, moved = rows["photo_id"][0], rows["photo_id"][1]
    others = rows.slice(1).with_columns(
        shard=pl.when(pl.col("photo_id") == moved).then(pl.lit("elsewhere")).otherwise("shard")
    )
    _write(release / FLAGS, others)
    found = broken(release).sort("photo_id").select("platform", "photo_id", "found")
    assert sorted(found.rows()) == sorted([("flickr", lost, "here"), ("flickr", moved, "both")])


def test_a_broken_contract_names_its_file_and_its_problem(release: Path) -> None:
    empty = crosscheck.contracts_broken(release)
    assert empty.schema == {"file": pl.String, "problem": pl.String}
    _write(release / INDEX, pl.read_parquet(release / INDEX).with_columns(license=pl.lit(None, pl.String)))
    found = crosscheck.contracts_broken(release)
    assert INDEX in found["file"][0]


def test_a_distance_to_the_coast_that_differs_by_a_rounding_is_the_same(release: Path) -> None:
    rows = pl.read_parquet(release / FLAGS)
    _write(release / FLAGS, rows.with_columns(pl.col("sea_km") + 1e-6))
    assert _found(release, "every flag is").is_empty()


def test_the_date_of_the_card_is_not_compared(release: Path) -> None:
    text = (release / "README.md").read_text(encoding="utf-8")
    kept = [line for line in text.splitlines() if "Statistics updated" not in line]
    assert len(kept) < len(text.splitlines())
    (release / "README.md").write_text("\n".join(kept), encoding="utf-8")
    assert _found(release, "the card's numbers").is_empty()


def test_the_command_downloads_a_revision_and_fails_on_a_broken_promise(
    release: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []
    monkeypatch.setattr(hub, "download_files", lambda *args: asked.append(args))
    command = ["crosscheck", "--folder", str(release), "--revision", "refs/pr/24"]
    assert CliRunner().invoke(cli.app, command).exit_code == 0
    [(patterns, folder, revision)] = asked
    assert (folder, revision) == (release, "refs/pr/24")
    assert {"README.md", crosscheck.INDEX, crosscheck.FLAGS} <= set(patterns)
    assert not [pattern for pattern in patterns if "embeddings" in pattern or pattern.startswith("data")]
    CliRunner().invoke(cli.app, [*command, "--embeddings"])
    assert "embeddings/*/*.parquet" in asked[1][0]
    (release / "README.md").write_text("")
    assert CliRunner().invoke(cli.app, command).exit_code == 1
