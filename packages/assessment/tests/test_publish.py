"""Commits name every file under its variant folder, and clear the old root files."""

import json
from importlib.resources import files
from pathlib import Path

import h3
import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete

from pampa_assessment import publish
from pampa_assessment.contracts import ContractError
from pampa_assessment.publish import (
    HERO,
    SKELETON,
    CardStructureError,
    comparison_operations,
    legacy_deletions,
    locked,
    operations,
    photo_folder,
    redraw_operations,
    sample_places,
)


def _results(tmp_path: Path) -> tuple[Path, Path]:
    """A run's ``final`` folder and its ``knn`` folder, each file a small valid table."""
    out, knn = tmp_path / "final", tmp_path / "knn"
    for path in (
        out / "llm" / "predictions.parquet",
        out / "llm" / "metrics.parquet",
        knn / "metrics.parquet",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"id": [path.stem]}).write_parquet(path)
    (out / "README.md").write_text("card", encoding="utf-8")
    return out, knn


def test_operations_put_every_upload_under_the_variant_folder(tmp_path: Path) -> None:
    out, knn = _results(tmp_path)

    paths = sorted(op.path_in_repo for op in operations(out, [knn], prefix="eunis/sentences/no/lfm25/"))

    assert paths == [
        "eunis/sentences/no/lfm25/README.md",
        "eunis/sentences/no/lfm25/knn/metrics.parquet",
        "eunis/sentences/no/lfm25/llm/metrics.parquet",
        "eunis/sentences/no/lfm25/llm/predictions.parquet",
    ]


def test_operations_refuse_results_that_break_their_contracts(tmp_path: Path) -> None:
    out, knn = _results(tmp_path)
    pl.DataFrame({"id": ["a", "a"], "k": [5, 5]}).write_parquet(knn / "predictions.parquet")
    with pytest.raises(ContractError, match=r"knn/predictions.parquet: id, k: 1 repeated"):
        operations(out, [knn], prefix="eunis/sentences/no/lfm25/")


def test_legacy_deletions_clear_the_root_except_the_card_its_result_figures_citation_and_stac() -> None:
    paths = [
        "README.md",
        ".gitattributes",
        "metrics.parquet",
        "data/item-00000.parquet",
        "assets/worldmap.png",
        HERO,
        "eunis/sentences/yes/lfm25/README.md",
        "CITATION.cff",
        "stac/collection.json",
        "assets/landscape/scores.png",
        "assets/quality/corpus_length.png",
        "assets/results/by_k.png",
        "quality/summary.csv",
        "photo_flags/results.json",
    ]

    deleted = sorted(op.path_in_repo for op in legacy_deletions(paths))

    assert deleted == [
        "assets/landscape/scores.png",
        "assets/quality/corpus_length.png",
        "assets/worldmap.png",
        "data/item-00000.parquet",
        "metrics.parquet",
        "photo_flags/results.json",
        "quality/summary.csv",
    ]


def test_comparison_operations_write_the_root_readme_and_its_image() -> None:
    card, hero = comparison_operations("# card")
    assert (card.path_in_repo, card.path_or_fileobj) == ("README.md", b"# card")
    assert hero.path_in_repo == HERO
    assert isinstance(hero.path_or_fileobj, bytes)
    assert hero.path_or_fileobj.startswith(b"<svg ")


def _published_folder(snapshot: Path, name: str, unit: str) -> Path:
    folder = snapshot / name
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"unit": unit}), encoding="utf-8")
    cell = h3.latlng_to_cell(48.85, 2.35, 5)
    rows = {"cell": [cell], "lon": [2.35], "lat": [48.85], "text": ["x"]}
    (folder / "llm").mkdir()
    pl.DataFrame(rows).write_parquet(folder / "llm" / "predictions.parquet")
    return folder


def test_redraw_operations_redraw_every_published_map(tmp_path: Path) -> None:
    from shapely.geometry import box

    snapshot = tmp_path / "snapshot"
    _published_folder(snapshot, "eunis/photos/lfm3_vl", "photo")
    knn = _published_folder(snapshot, "worldcover/sentences/yes/lfm25", "sentence") / "knn"
    knn.mkdir()
    paris = h3.latlng_to_cell(48.85, 2.35, 2)
    pl.DataFrame({"parent": [paris], "test": [True]}).write_parquet(knn / "regions.parquet")
    (snapshot / "README.md").write_text("root card", encoding="utf-8")
    location = snapshot / "eunis/photos/lfm3_vl/location"  # a baseline: a summary but no map of its own
    location.mkdir()
    (location / "summary.json").write_text("{}", encoding="utf-8")

    shapes = {"worldcover/sentences/yes/lfm25": [box(2.3, 48.8, 2.4, 48.9)]}
    ops = redraw_operations(snapshot, shapes)

    assert [op.path_in_repo for op in ops] == [
        "eunis/photos/lfm3_vl/assets/worldmap.png",
        "worldcover/sentences/yes/lfm25/assets/worldmap.png",
        "worldcover/sentences/yes/lfm25/assets/polygons.png",
        "worldcover/sentences/yes/lfm25/assets/knn_split.png",
    ]
    assert all(Path(str(op.path_or_fileobj)).stat().st_size > 0 for op in ops)


def test_photo_folder_is_under_eunis_or_worldcover() -> None:
    assert photo_folder("gemma4", "eunis") == "eunis/photos/gemma4"
    assert photo_folder("lfm3_vl", "worldcover") == "worldcover/photos/lfm3_vl"


def _card_of_the_skeleton() -> str:
    """A card with exactly the frozen structure: each heading, and each table header with its rule."""
    lines = files("pampa_assessment").joinpath(SKELETON).read_text(encoding="utf-8").splitlines()
    return "".join(
        f"Intro:\n\n{line}\n|---|\n\n*Table: caption.*\n\n"
        if line.startswith("|")
        else f"{line}\n\nProse.\n\n"
        for line in lines
    )


def test_a_root_card_with_the_frozen_structure_goes_through() -> None:
    commit = [*comparison_operations(_card_of_the_skeleton()), CommitOperationDelete("old.parquet")]
    assert locked(commit) == commit


def test_a_root_card_with_a_new_section_is_refused() -> None:
    card = _card_of_the_skeleton().replace("## Limitations\n", "## Limitations\n## Roadmap\n")
    with pytest.raises(CardStructureError, match=r"\+## Roadmap"):
        locked(comparison_operations(card))


def test_a_root_card_with_a_table_without_a_legend_is_refused() -> None:
    card = _card_of_the_skeleton().replace("\n\n*Table: caption.*", "", 1)
    with pytest.raises(CardStructureError, match=r"no legend: \| Column \| Meaning"):
        locked(comparison_operations(card))


def test_only_the_root_card_is_held_to_the_skeleton() -> None:
    commit = [CommitOperationAdd("eunis/photos/gemma4/README.md", b"# Any folder card\n")]
    assert locked(commit) == commit


def test_sample_places_are_the_polygons_of_each_sentence_sample(tmp_path: Path) -> None:
    for folder, ids in (
        ("worldcover/sentences/yes/lfm25", ["b", "a", "b"]),
        ("worldcover/sentences/matched/gemma4", ["c"]),
        ("eunis/sentences/yes/lfm25", ["d"]),
        ("eunis/photos/lfm25", ["e"]),  # photos have no places map
    ):
        (tmp_path / folder / "llm").mkdir(parents=True)
        rows = {"polygon_id": ids, "source_revision": ["abc"] * len(ids)}
        pl.DataFrame(rows).write_parquet(tmp_path / folder / "llm" / "predictions.parquet")

    places = sample_places(tmp_path)

    assert {folder: (ids.to_list(), revision) for folder, (ids, revision) in places.items()} == {
        "eunis/sentences/yes/lfm25": (["d"], "abc"),
        "worldcover/sentences/matched/gemma4": (["c"], "abc"),
        "worldcover/sentences/yes/lfm25": (["a", "b"], "abc"),
    }


def test_the_split_map_gets_the_neighbour_and_the_test_regions_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[object] = []
    monkeypatch.setattr(publish, "draw", lambda _rows, path, unit: drawn.append(unit) or path)
    monkeypatch.setattr(publish, "draw_split", lambda train, test, path: drawn.append((train, test)) or path)
    regions = pl.DataFrame({"parent": ["a", "b", "c"], "test": [False, True, False]})

    paths = publish.draw_maps(pl.DataFrame(), tmp_path, publish.Maps("photo", regions))

    assert drawn == ["photo", (["a", "c"], ["b"])]
    assert paths == [tmp_path / "assets/worldmap.png", tmp_path / "assets/knn_split.png"]


def test_a_redrawn_map_speaks_of_the_unit_of_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    maps: dict[str, publish.Maps] = {}
    monkeypatch.setattr(
        publish, "draw_maps", lambda _rows, folder, asked: maps.update({folder.name: asked}) or []
    )
    _published_folder(tmp_path, "eunis/photos/gemma4", "photo")
    old = _published_folder(tmp_path, "eunis/sentences/yes/lfm25", "sentence")
    (old / "summary.json").write_text("{}", encoding="utf-8")

    assert redraw_operations(tmp_path, {}) == []
    assert maps == {"gemma4": publish.Maps("photo"), "lfm25": publish.Maps("sentence")}


def test_every_broken_rule_of_the_root_card_is_on_its_own_line() -> None:
    card = _card_of_the_skeleton().replace("## Limitations\n", "## Limitations\n## Roadmap\n## Later\n")
    with pytest.raises(CardStructureError, match=r"(?m)^\+## Roadmap\n\+## Later$"):
        locked(comparison_operations(card))


def test_a_round_without_a_folder_name_keeps_its_own() -> None:
    assert publish.variant_prefix("yes", "some-round") == "eunis/sentences/yes/some-round/"
