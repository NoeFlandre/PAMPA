"""Every pool of the root card, made by the commands from the tiny Corpus: prepared, answered and scored."""

from __future__ import annotations

from typing import TYPE_CHECKING

import world
from pampa_common.dispatch.worksite import WorkSite

from pampa_assessment import settings
from pampa_assessment.answer.worker import item_name
from pampa_assessment.layout import ROOT_POOLS
from pampa_assessment.publish.record import RunRecord
from pampa_assessment.settings import CAPTIONERS

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest
    from rehearsal.hub import FakeHub

    Run = Callable[..., str]

ITEMS = 5


def root_of(folder: Path, pool: str) -> Path:
    """The run root of a pool, as `eunis/sentences/yes/lfm25`."""
    return folder / pool.replace("/", "-")


def roots(folder: Path) -> list[object]:
    """The `--root` options that give every pool of `ROOT_POOLS` to a command."""
    return [arg for pool in ROOT_POOLS for arg in ("--root", root_of(folder, pool))]


def make(run: Run, hub: FakeHub, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the run root of every pool of `ROOT_POOLS` in `folder`, up to `finalize`."""
    source = copy_corpus(hub, folder / "corpus")
    for round_, labeller in settings.ROUND_FOLDERS.items():
        prepare_sentences(run, source, folder, round_, labeller)
    prepare_photos(run, folder)
    for number, pool in enumerate(ROOT_POOLS):
        root = root_of(folder, pool)
        assert RunRecord.read(root).prefix == f"{pool}/"
        # Each pool gets one answer to every text, right for some: the scores differ from pool to pool.
        habitat = pool.startswith("eunis")
        answers = ("MA211", "URBAN", "MA2") if habitat else ("TREE_COVER", "BUILT_UP", "PERMANENT_WATER")
        monkeypatch.setattr("vllm.ANSWER", f"FINAL: {answers[number % len(answers)]}")
        answer(run, root)


def copy_corpus(hub: FakeHub, folder: Path) -> Path:
    """A local copy of the published Corpus."""
    for path in hub.files(settings.SOURCE_DATASET):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(hub.read(settings.SOURCE_DATASET, path))
    return folder


def prepare_sentences(run: Run, source: Path, folder: Path, round_: str, labeller: str) -> None:
    """The roots of one labelling round: yes, no, translated and matched, for both maps."""
    for landuse in settings.LANDUSE_CHOICES:
        options = ("--round", round_, "--landuse", landuse, "--parts", 2)
        run("prepare", "--root", root_of(folder, f"eunis/sentences/{landuse}/{labeller}"), *options)
        land = root_of(folder, f"worldcover/sentences/{landuse}/{labeller}")
        run("prepare-worldcover", "--root", land, *options, "--workers", 1)
    for task in ("eunis", "worldcover"):
        translated, matched = (
            root_of(folder, f"{task}/sentences/{kind}/{labeller}") for kind in ("translated", "matched")
        )
        run(
            "prepare-translated", "--source", source, "--round", round_, "--task", task,
            "--translated", translated, "--matched", matched, "--workers", 1,
        )  # fmt: skip


def prepare_photos(run: Run, folder: Path) -> None:
    """The roots of both captioners, for both maps."""
    shards = world.photos(folder / "photos")
    shared = ("--compact", shards, "--index", shards, "--out")
    habitats = world.eunis_map(folder / "habitats.tif")
    run("prepare-photos", *shared, folder / "photos-eunis", "--raster", habitats)
    run("prepare-photos-worldcover", *shared, folder / "photos-worldcover", "--workers", 1)
    legend = root_of(folder, "eunis/sentences/yes/lfm25") / "legend.parquet"
    for captioner in CAPTIONERS:
        for task in ("eunis", "worldcover"):
            run(
                "photo-root", "--prepared", folder / f"photos-{task}", "--task", task, "--legend", legend,
                "--captioner", captioner, "--root", root_of(folder, f"{task}/photos/{captioner}"),
            )  # fmt: skip


def answer(run: Run, root: Path) -> None:
    """Answer a prepared root with the language model and the nearest neighbours, and score both."""
    model = root.parent / "model"
    model.mkdir(exist_ok=True)
    (model / "weights").touch()
    WorkSite(root).enqueue(item_name(number) for number in range(ITEMS))
    run(
        "work", "--root", root, "--job", 1, "--model-dir", model, "--walltime-minutes", 60,
        "--memory-mib", 45_000, "--gpu", "L40S",
    )  # fmt: skip
    (root / "outbox").rename(root / "results")
    sentences = RunRecord.read(root).unit == "sentence"
    if sentences:
        run("knn-vectors", "--root", root)
    run("knn-embed", "--root", root, "--model-dir", model)
    run("knn", "--root", root)
    if sentences:
        run("sample-shapes", "--root", root)
        run("knn-places", "--root", root)
    run("finalize", "--root", root)
