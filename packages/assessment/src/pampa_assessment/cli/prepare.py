"""The ``prepare*`` and ``photo-root`` commands: each run's pool, sample order, legend and record."""

from __future__ import annotations

import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated

import polars as pl
import typer
from huggingface_hub import CommitOperationAdd, CommitOperationDelete
from pampa_common import retry
from pampa_common.files import replacing
from pampa_common.log import say

from pampa_assessment import eunis, settings
from pampa_assessment.cli.hub_io import eunis_legend, hub_token, read_source, source_files
from pampa_assessment.cli.options import ROUNDS, TASKS, Folder, Root, Round, Workers, choice
from pampa_assessment.photos import (
    CAPTIONERS,
    captions_of,
    eligible_pool,
    for_captioner,
    gold_codes_of,
    keyed_photos,
    labelled_head,
    paired_photos,
    sampled_order,
    stored_index,
    texts_of,
)
from pampa_assessment.pool import (
    NLLB,
    ONE_POLYGON,
    ORIGINAL,
    add_cells,
    attach_gold,
    landuse_ids,
    select_sentences,
)
from pampa_assessment.prepare import (
    DECISION_COLUMNS,
    LABEL_COLUMNS,
    SENTENCE_COLUMNS,
    TRANSLATION_COLUMNS,
    build_pool,
    compact_labels,
    select_part,
)
from pampa_assessment.publish import (
    photo_folder,
    sentences_folder,
    worldcover_folder,
)
from pampa_assessment.record import RECORD_FILE, write_record
from pampa_assessment.sampling import matched_order, round_robin
from pampa_assessment.worldcover import (
    CORPUS_FOLDER,
    label_corpus,
    label_points,
    label_wkb,
    tile_corner,
    tile_keys,
    tile_url,
    vrt,
)
from pampa_assessment.worldcover import legend_table as worldcover_legend
from pampa_assessment.worldcover import with_gold as with_worldcover_gold

app = typer.Typer()


POOL_COLUMNS = ["id", "text", "cell", "polygon_id", "gold_codes"]


@app.command("prepare-worldcover", help="WorldCover pool")
def _prepare_worldcover(
    root: Root,
    round_: Round,
    parts: Workers = 16,
    workers: Workers = 16,
    oversample: Workers = 140_000,
    landuse: Annotated[str, choice(settings.LANDUSE_CHOICES)] = "yes",
) -> None:  # pragma: no cover
    decisions = read_source([settings.LABELLING_ROUNDS[round_]], DECISION_COLUMNS)
    relevant = landuse_ids(decisions, landuse)
    files = source_files("data/")
    pool = pl.concat(
        [
            add_cells(
                select_sentences(
                    read_source(select_part(files, part, parts), SENTENCE_COLUMNS),
                    relevant,
                )
            )
            for part in range(parts)
        ],
        how="vertical",
    )
    shapes = read_source(source_files("polygons/shapes/"), ["polygon_id", "geometry"])
    order = _worldcover_order(
        round_robin(pool, settings.SEED).head(oversample),
        shapes,
        root,
        workers,
    )
    order.write_parquet(root / "order.parquet")
    pool.select("id", "text", "cell", "polygon_id").write_parquet(root / "pool.parquet")
    worldcover_legend().write_parquet(root / "legend.parquet")
    record = {
        "landuse": landuse,
        "round": round_,
        "task": "worldcover",
        "folder": worldcover_folder(landuse, round_),
    }
    write_record(root, record)
    say(f"pool {pool.height:,}, order {order.height:,}")


def _worldcover_order(
    head: pl.DataFrame, shapes: pl.DataFrame, root: Path, workers: int
) -> pl.DataFrame:  # pragma: no cover
    """Label the polygons of an ordered head and keep the first sentences with gold."""
    head = head.join(shapes, on="polygon_id", how="inner").sort("position")
    labels = label_wkb(head["geometry"].to_list(), _write_worldcover_vrt(root), workers)
    return with_worldcover_gold(head.drop("geometry"), labels, settings.LIMIT)


def _local(source: Path, pattern: str, columns: list[str]) -> pl.LazyFrame:
    """Scan the given columns of a local copy of the corpus (no Hub reads)."""
    return pl.scan_parquet(source / pattern).select(columns)


@app.command("prepare-translated", help="Translated pool and its matched English pool")
def _prepare_translated(
    source: Folder,
    round_: Round,
    task: Annotated[str, choice(TASKS)],
    translated: Folder,
    matched: Folder,
    workers: Workers = 16,
    oversample: Workers = 140_000,
) -> None:  # pragma: no cover
    """Write the translated run's root and the matched English run's root.

    Both read one local copy of the corpus at the pinned revision (``--source``),
    so the sentences are read once for both. The matched English sample takes
    the cells of the translated sample, with the same sampler and seed.
    """
    decisions = _local(source, settings.LABELLING_ROUNDS[round_], DECISION_COLUMNS)
    landuse = landuse_ids(decisions.collect(), "yes")
    columns = [*SENTENCE_COLUMNS, *TRANSLATION_COLUMNS]
    sentences = _local(source, "data/*/*/*.parquet", columns).filter(ONE_POLYGON).collect()
    pools = {kind: select_sentences(sentences, landuse, kind) for kind in (NLLB, ORIGINAL)}
    run = Translation(source, round_, task, translated, matched, workers, oversample)
    prepare = _eunis_runs if task == "eunis" else _worldcover_runs
    pools, orders, legend = prepare(run, pools)
    roots = {NLLB: (translated, "translated"), ORIGINAL: (matched, "matched")}
    for kind, (root, sentences_kind) in roots.items():
        _write_run(root, orders[kind], legend, run, sentences_kind)
        _write_pool(root, pools[kind], keep=task == "eunis")


@dataclass(frozen=True)
class Translation:
    """The options of ``prepare-translated``, shared by the steps that build its two runs."""

    source: Path  # a local copy of the corpus at the pinned revision
    labelling_round: str
    task: str
    translated: Path  # the translated run's root
    matched: Path  # the matched English run's root
    workers: int
    oversample: int


Runs = tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame], pl.DataFrame]


def _eunis_runs(run: Translation, pools: dict[str, pl.DataFrame]) -> Runs:  # pragma: no cover
    """Return the pools with gold, both orders and the EUNIS legend."""
    labels = _local(run.source, "polygons/eunis/*.parquet", LABEL_COLUMNS)
    labels = compact_labels(labels.collect())
    pools = {kind: add_cells(attach_gold(pool, labels)) for kind, pool in pools.items()}
    translated = round_robin(pools[NLLB], settings.SEED).head(settings.LIMIT)
    matched = matched_order(pools[ORIGINAL], translated, settings.SEED)
    orders = {NLLB: translated, ORIGINAL: matched.head(settings.LIMIT)}
    return pools, orders, eunis_legend(run.translated)


def _worldcover_runs(run: Translation, pools: dict[str, pl.DataFrame]) -> Runs:  # pragma: no cover
    """Return the pools, both orders labelled with WorldCover, and its legend."""
    pools = {kind: add_cells(pool) for kind, pool in pools.items()}
    shapes = _local(run.source, "polygons/shapes/*.parquet", ["polygon_id", "geometry"]).collect()
    head = round_robin(pools[NLLB], settings.SEED).head(run.oversample)
    translated = _worldcover_order(head, shapes, run.translated, run.workers)
    head = matched_order(pools[ORIGINAL], translated, settings.SEED)
    matched = _worldcover_order(head.head(run.oversample), shapes, run.matched, run.workers)
    return pools, {NLLB: translated, ORIGINAL: matched}, worldcover_legend()


def _write_run(
    root: Path,
    order: pl.DataFrame,
    legend: pl.DataFrame,
    run: Translation,
    sentences: str,
) -> None:
    """Write one run's order, legend and record."""
    root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(root / "order.parquet")
    legend.write_parquet(root / "legend.parquet")
    record = {
        "landuse": "yes",
        "round": run.labelling_round,
        "task": run.task,
        "sentences": sentences,
        "folder": sentences_folder(run.task, sentences, run.labelling_round),
    }
    write_record(root, record)
    say(f"{sentences}: order {order.height:,}")


def _write_pool(root: Path, pool: pl.DataFrame, *, keep: bool) -> None:
    """Record the pool's size, and keep the pool itself when its gold is known.

    A WorldCover pool has gold only in its sample, so only its size is kept.
    """
    if keep:
        pool.select(*POOL_COLUMNS).write_parquet(root / "pool.parquet")
    written = json.loads((root / RECORD_FILE).read_text(encoding="utf-8"))
    write_record(root, {**written, "pool": pool.height})
    say(f"{written['sentences']}: pool {pool.height:,}")


@app.command("prepare", help="Build the order and legend")
def _prepare(
    root: Root,
    parts: Workers = 16,
    landuse: Annotated[str, choice(settings.LANDUSE_CHOICES)] = "yes",
    round_: Annotated[
        str,
        choice(
            ROUNDS, "--round", help_text="The labelling round whose land-use decisions pick the sentences"
        ),
    ] = settings.DEFAULT_ROUND,
) -> None:  # pragma: no cover
    labels = read_source(source_files("polygons/eunis/"), LABEL_COLUMNS)
    decisions = read_source([settings.LABELLING_ROUNDS[round_]], DECISION_COLUMNS)
    relevant = landuse_ids(decisions, landuse)
    sentence_files = source_files("data/")
    pools = [
        build_pool(
            read_source(select_part(sentence_files, part, parts), SENTENCE_COLUMNS),
            labels,
            relevant,
        )
        for part in range(parts)
    ]
    pool = pl.concat(pools, how="vertical")
    order = round_robin(pool, settings.SEED).head(settings.LIMIT)
    root.mkdir(parents=True, exist_ok=True)
    order.write_parquet(root / "order.parquet")
    write_record(root, {"landuse": landuse, "round": round_})
    eunis_legend(root).write_parquet(root / "legend.parquet")
    with replacing(root / "pool.parquet") as temporary:  # last: prepare.sh takes a root with a pool as done
        pool.select(POOL_COLUMNS).write_parquet(temporary)
    say(f"pool {pool.height:,} sentences, order {order.height:,} rows")


def _write_worldcover_vrt(folder: Path) -> Path:  # pragma: no cover
    """Write the VRT over ESA's public WorldCover tiles into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    raster = folder / "worldcover.vrt"
    raster.write_text(
        vrt([(*tile_corner(key), tile_url(key)) for key in tile_keys()]),
        encoding="utf-8",
    )
    return raster


SHAPES_FOLDER = "polygons/shapes/"


@app.command("label-corpus-worldcover", help="WorldCover labels of one file of the corpus' polygons")
def _label_corpus_worldcover(
    part: Annotated[str, typer.Option(help="A file of polygons/shapes/, as named on the Hub")],
    revision: Annotated[str, typer.Option(help="The corpus commit to read")],
    out: Folder,
    workers: Workers = 64,
) -> None:  # pragma: no cover
    target = out / PurePosixPath(part).name
    if target.is_file():
        say(f"{target.name} done already")
        return
    shapes = read_source([part], ["polygon_id", "lat", "lon", "geometry"], revision)
    raster = out / "worldcover.vrt"
    if not raster.is_file():
        _write_worldcover_vrt(out)
    table = label_corpus(shapes, raster, workers)
    table.write_parquet(out / f".{target.name}")
    (out / f".{target.name}").rename(target)
    labelled = table["max_worldcover_share_code"].is_not_null().sum()
    say(f"{target.name}: {table.height:,} polygons, {labelled:,} labelled")


def _eunis_map(folder: Path) -> Path:  # pragma: no cover (Zenodo download)
    """The EUNIS wall-to-wall map in ``folder``, downloaded from Zenodo once."""
    import zipfile

    raster = folder / eunis.MAP_MEMBER
    if not raster.is_file():
        archive = folder / "wall_to_wall.zip"
        retry.retry(lambda: urllib.request.urlretrieve(eunis.MAP_URL, archive))  # noqa: S310
        with zipfile.ZipFile(archive) as zipped:
            zipped.extract(eunis.MAP_MEMBER, folder)
        archive.unlink()
    return raster


@app.command("label-corpus-eunis", help="EUNIS labels of one file of the corpus' polygons")
def _label_corpus_eunis(
    part: Annotated[str, typer.Option(help="A file of polygons/shapes/, as named on the Hub")],
    revision: Annotated[str, typer.Option(help="The corpus commit to read")],
    out: Folder,
    workers: Workers = 8,
) -> None:
    target = out / PurePosixPath(part).name
    if target.is_file():
        say(f"{target.name} done already")
        return
    shapes = read_source([part], ["polygon_id", "geometry"], revision)
    table = eunis.label_corpus(shapes, _eunis_map(out), eunis.names(eunis_legend(out)), workers)
    table.write_parquet(out / f".{target.name}")
    (out / f".{target.name}").rename(target)
    labelled = table["max_eunis_share_code"].is_not_null().sum()
    say(f"{target.name}: {table.height:,} polygons, {labelled:,} labelled")


LABEL_FOLDERS = {"eunis": eunis.CORPUS_FOLDER, "worldcover": CORPUS_FOLDER}


def _check_parts(folder: str, parts: list[Path], shapes: list[str]) -> None:
    """Raise ``typer.BadParameter`` unless ``parts`` are named as the files of ``shapes``, one for one."""
    names = [path.name for path in parts]
    if names != sorted(PurePosixPath(path).name for path in shapes):
        raise typer.BadParameter(f"{folder} needs one labelled file per file of {SHAPES_FOLDER}, got {names}")


def label_operations(
    folder: str, parts: list[Path], shapes: list[str], published: list[str]
) -> list[CommitOperationAdd | CommitOperationDelete]:
    """One commit: a labelled file per file of ``shapes``; the folder's other ``published`` files go."""
    _check_parts(folder, parts, shapes)
    adds = {f"{folder}/{path.name}": path for path in parts}
    stale = sorted(set(published) - set(adds))
    return [
        *(CommitOperationAdd(name, str(path)) for name, path in adds.items()),
        *map(CommitOperationDelete, stale),
    ]


@app.command("publish-corpus-labels", help="Push the corpus' EUNIS or WorldCover labels in one pull request")
def _publish_corpus_labels(
    out: Folder,
    revision: Annotated[str, typer.Option(help="The corpus commit the labels were read from")],
    labels: Annotated[str, typer.Option(help="eunis or worldcover")],
    pr: Annotated[
        int | None, typer.Option(help="Add to this corpus pull request (its number) instead of opening one")
    ] = None,
) -> None:  # pragma: no cover
    # The commit starts from the head, once its polygons are checked to be those the labels were read from.
    from huggingface_hub import HfApi

    folder = LABEL_FOLDERS[labels]
    api = HfApi(token=hub_token())
    ref = f"refs/pr/{pr}" if pr else None
    head = api.dataset_info(settings.SOURCE_DATASET, revision=ref).sha

    def files(path: str, commit: str | None) -> dict[str, str | None]:
        tree = api.list_repo_tree(settings.SOURCE_DATASET, path, repo_type="dataset", revision=commit)
        return {item.path: getattr(getattr(item, "lfs", None), "sha256", None) for item in tree}

    shapes = files(SHAPES_FOLDER, revision)
    if shapes != files(SHAPES_FOLDER, head):
        raise typer.BadParameter(f"{SHAPES_FOLDER} changed since {revision}: label the head again")
    parts = sorted(out.glob("train-*.parquet"))
    operations = label_operations(folder, parts, list(shapes), list(files(folder, head)))
    info = api.create_commit(
        settings.SOURCE_DATASET,
        repo_type="dataset",
        operations=operations,
        commit_message=f"{folder}: labels of every polygon of {SHAPES_FOLDER} at {revision[:7]}",
        revision=ref,
        parent_commit=head,
        create_pr=ref is None,
    )
    typer.echo(info.pr_url or info.commit_url)


@app.command("prepare-photos-worldcover", help="Build the WorldCover photo pool and order")
def _prepare_photos_worldcover(
    compact: Folder, index: Folder, out: Folder, workers: Workers = 16, oversample: Workers = 130_000
) -> None:  # pragma: no cover
    photos = paired_photos(
        stored_index(index),
        captions_of(compact, "gemma4"),
        captions_of(compact, "lfm3_vl"),
    )
    head = round_robin(keyed_photos(photos), settings.SEED).head(oversample)
    raster = _write_worldcover_vrt(out)
    codes = label_points(head["lon"].to_list(), head["lat"].to_list(), raster, workers)
    labelled = labelled_head(head, codes, len(codes))
    pool = labelled.select("id", "cell", "polygon_id", "gold_codes", "region", "lat", "lon")
    order = labelled.head(settings.LIMIT).join(texts_of(photos), on="id", how="left")
    pool.write_parquet(out / "pool.parquet")
    order.write_parquet(out / "order.parquet")
    say(f"paired {photos.height:,}, labelled {pool.height:,}, order {order.height:,}")


@app.command("prepare-photos", help="Build the photo pool and order")
def _prepare_photos(compact: Folder, index: Folder, raster: Folder, out: Folder) -> None:  # pragma: no cover
    photos = paired_photos(
        stored_index(index),
        captions_of(compact, "gemma4"),
        captions_of(compact, "lfm3_vl"),
    )
    photos = gold_codes_of(photos, raster)
    pool = eligible_pool(photos)
    order = sampled_order(pool, texts_of(photos), settings.SEED, settings.LIMIT)
    out.mkdir(parents=True, exist_ok=True)
    pool.write_parquet(out / "pool.parquet")
    order.write_parquet(out / "order.parquet")
    say(f"eligible {pool.height:,} photos, order {order.height:,}")


@app.command("photo-root", help="Set up one captioner's run")
def _photo_root(
    prepared: Folder,
    root: Root,
    captioner: Annotated[str, choice(tuple(sorted(CAPTIONERS)))],
    legend: Annotated[Path | None, typer.Option()] = None,
    task: Annotated[str, choice(TASKS)] = "eunis",
    revision: Annotated[str, typer.Option()] = settings.PHOTO_DATASET_REVISION,
) -> None:
    if task == "eunis" and legend is None:
        raise typer.BadParameter("the EUNIS task needs --legend")
    root.mkdir(parents=True, exist_ok=True)
    order = pl.read_parquet(prepared / "order.parquet")
    for_captioner(order, captioner).write_parquet(root / "order.parquet")
    pl.read_parquet(prepared / "pool.parquet").write_parquet(root / "pool.parquet")
    if task == "worldcover" or legend is None:
        worldcover_legend().write_parquet(root / "legend.parquet")
    else:
        shutil.copyfile(legend, root / "legend.parquet")
    record = {
        "landuse": "photos",
        "unit": "photo",
        "captioner": captioner,
        "task": task,
        "folder": photo_folder(captioner, task),
        "source_revision": revision,
    }
    write_record(root, record)
