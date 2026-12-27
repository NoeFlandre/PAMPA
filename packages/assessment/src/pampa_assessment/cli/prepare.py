"""The ``prepare*`` and ``photo-root`` commands: each run's pool, sample order, legend and record."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated

import typer
from pampa_common.files import save, save_text
from pampa_common.log import counted, say, stage

from pampa_assessment import settings
from pampa_assessment.cli.options import ROUNDS, TASKS, Folder, Root, Round, Workers, choice

if TYPE_CHECKING:
    from collections.abc import Callable

    import polars as pl
    from pampa_common.hub import CommitOperationAdd, CommitOperationDelete

app = typer.Typer()


# The corpus is read in this many parts, so its 100 million sentences are never in memory together.
PARTS = 16
SHAPE_COLUMNS = ["polygon_id", "lat", "lon", "geometry"]
POOL_COLUMNS = ["id", "text", "cell", "polygon_id", "gold_codes"]


@app.command("prepare-worldcover", help="WorldCover pool")
def _prepare_worldcover(
    root: Root,
    round_: Round,
    parts: Workers = PARTS,
    workers: Workers = 16,
    oversample: Workers = 140_000,
    landuse: Annotated[str, choice(settings.LANDUSE_CHOICES)] = "yes",
) -> None:
    from pampa_common import parquet

    from pampa_assessment.cli.hub_io import polygon_shapes
    from pampa_assessment.prepare.pool import add_cells, select_sentences
    from pampa_assessment.prepare.sampling import round_robin
    from pampa_assessment.prepare.worldcover import legend_table as worldcover_legend
    from pampa_assessment.publish.pools import worldcover_folder
    from pampa_assessment.publish.record import write_record

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        pool = _corpus_pool(
            Path(folder), round_, landuse, parts, lambda rows, ids: add_cells(select_sentences(rows, ids))
        )
        head = round_robin(pool, settings.SEED, oversample)
        size = _keep_pool(root, pool, ["id", "text", "cell", "polygon_id"])
    shapes = polygon_shapes(head["polygon_id"].unique(), settings.SOURCE_DATASET_REVISION)
    order = _worldcover_order(head, shapes.lazy(), root, workers)
    parquet.save(root / "order.parquet", order)
    parquet.save(root / "legend.parquet", worldcover_legend())
    record = {
        "landuse": landuse,
        "round": round_,
        "task": "worldcover",
        "folder": worldcover_folder(landuse, round_),
    }
    write_record(root, record)
    say(f"pool {size:,}, order {order.height:,}")


def _corpus_pool(
    folder: Path,
    round_: str,
    landuse: str,
    parts: int,
    build: Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame],
) -> pl.LazyFrame:
    """Write the pool in ``folder``, a part of the corpus at a time, and return a scan of it.

    Only one part's sentences are ever in memory. ``build`` makes a part's rows from its sentences
    and the ids of those the round gave this decision.
    """
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.cli.hub_io import downloaded, read_source, source_files
    from pampa_assessment.prepare.corpus import SENTENCE_COLUMNS, select_part
    from pampa_assessment.prepare.pool import landuse_ids

    files = source_files("data/")
    parts = min(parts, len(files))
    with downloaded([settings.LABELLING_ROUNDS[round_]], settings.SOURCE_DATASET_REVISION) as decisions:
        for part in counted(range(parts), "parts of the Corpus read"):
            sentences = read_source(select_part(files, part, parts), SENTENCE_COLUMNS)
            ids = landuse_ids(pl.scan_parquet(decisions), landuse, sentences["id"])
            parquet.save(folder / f"part-{part:05d}.parquet", build(sentences, ids))
    return pl.scan_parquet(folder)


def _keep_pool(root: Path, pool: pl.LazyFrame, columns: list[str]) -> int:
    """Write the pool's ``columns`` in the run's root, and return its size."""
    from pampa_common import parquet

    parquet.save(root / "pool.parquet", pool.select(columns))
    return _size(pool)


def _size(pool: pl.LazyFrame) -> int:
    import polars as pl

    return int(pool.select(pl.len()).collect().item())


def _worldcover_order(head: pl.DataFrame, shapes: pl.LazyFrame, root: Path, workers: int) -> pl.DataFrame:
    """Label the polygons of an ordered head and keep the first sentences with gold."""
    import polars as pl

    from pampa_assessment.prepare.worldcover import label_wkb
    from pampa_assessment.prepare.worldcover import with_gold as with_worldcover_gold

    wanted = shapes.filter(pl.col("polygon_id").is_in(head["polygon_id"].unique().implode())).collect()
    head = head.join(wanted, on="polygon_id", how="inner").sort("position")
    labels = label_wkb(head["geometry"].to_list(), _write_worldcover_vrt(root), workers)
    return with_worldcover_gold(head.drop("geometry"), labels, settings.LIMIT)


def _local(source: Path, pattern: str, columns: list[str]) -> pl.LazyFrame:
    """Scan the given columns of a local copy of the corpus (no Hub reads)."""
    import polars as pl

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
) -> None:
    """Write the translated run's root and the matched English run's root.

    Both read one local copy of the corpus at the pinned revision (``--source``),
    so the sentences are read once for both. The matched English sample takes
    the cells of the translated sample, with the same sampler and seed.
    """
    from pampa_assessment.prepare.pool import NLLB, ORIGINAL

    run = Translation(source, round_, task, translated, matched, workers, oversample)
    prepare = _eunis_runs if task == "eunis" else _worldcover_runs
    roots = {NLLB: (translated, "translated"), ORIGINAL: (matched, "matched")}
    translated.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=translated) as folder:
        pools, orders, legend = prepare(run, Path(folder))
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


type Runs = tuple[dict[str, pl.LazyFrame], dict[str, pl.DataFrame], pl.DataFrame]


def _local_pools(
    folder: Path, run: Translation, build: Callable[[pl.DataFrame], pl.DataFrame]
) -> dict[str, pl.LazyFrame]:
    """Write the translated and the English pool in ``folder``, part by part (see ``_corpus_pool``).

    ``build`` adds the gold or the cells to a part's land-use sentences.
    """
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.prepare.corpus import (
        DECISION_COLUMNS,
        SENTENCE_COLUMNS,
        TRANSLATION_COLUMNS,
        select_part,
    )
    from pampa_assessment.prepare.pool import NLLB, ONE_POLYGON, ORIGINAL, landuse_ids, select_sentences

    decisions = _local(run.source, settings.LABELLING_ROUNDS[run.labelling_round], DECISION_COLUMNS)
    files = [str(path) for path in run.source.glob("data/*/*/*.parquet")]
    kinds = (NLLB, ORIGINAL)
    parts = min(PARTS, len(files))
    for part in counted(range(parts), "parts of the Corpus read"):
        scan = pl.scan_parquet(select_part(files, part, parts)).select(
            *SENTENCE_COLUMNS, *TRANSLATION_COLUMNS
        )
        sentences = scan.filter(ONE_POLYGON).collect()
        landuse = landuse_ids(decisions, "yes", sentences["id"])
        for kind in kinds:
            pool = build(select_sentences(sentences, landuse, kind))
            parquet.save(folder / f"{kind}-{part:05d}.parquet", pool)
    return {kind: pl.scan_parquet(folder / f"{kind}-*.parquet") for kind in kinds}


def _eunis_runs(run: Translation, folder: Path) -> Runs:
    """Return the pools with gold, both orders and the EUNIS legend."""
    from pampa_assessment.cli.hub_io import eunis_legend
    from pampa_assessment.prepare.corpus import LABEL_COLUMNS, compact_labels
    from pampa_assessment.prepare.pool import NLLB, ORIGINAL, add_cells, attach_gold
    from pampa_assessment.prepare.sampling import matched_order, round_robin

    labels = compact_labels(_local(run.source, "polygons/eunis/*.parquet", LABEL_COLUMNS).collect())
    pools = _local_pools(folder, run, lambda rows: add_cells(attach_gold(rows, labels)))
    translated = round_robin(pools[NLLB], settings.SEED, settings.LIMIT)
    matched = matched_order(pools[ORIGINAL], translated, settings.SEED, settings.LIMIT)
    orders = {NLLB: translated, ORIGINAL: matched}
    return pools, orders, eunis_legend(run.translated)


def _worldcover_runs(run: Translation, folder: Path) -> Runs:
    """Return the pools, both orders labelled with WorldCover, and its legend."""
    from pampa_assessment.prepare.pool import NLLB, ORIGINAL, add_cells
    from pampa_assessment.prepare.sampling import matched_order, round_robin
    from pampa_assessment.prepare.worldcover import legend_table as worldcover_legend

    pools = _local_pools(folder, run, add_cells)
    shapes = _local(run.source, "polygons/shapes/*.parquet", ["polygon_id", "geometry"])
    head = round_robin(pools[NLLB], settings.SEED, run.oversample)
    translated = _worldcover_order(head, shapes, run.translated, run.workers)
    head = matched_order(pools[ORIGINAL], translated, settings.SEED, run.oversample)
    matched = _worldcover_order(head, shapes, run.matched, run.workers)
    return pools, {NLLB: translated, ORIGINAL: matched}, worldcover_legend()


def _write_run(
    root: Path,
    order: pl.DataFrame,
    legend: pl.DataFrame,
    run: Translation,
    sentences: str,
) -> None:
    """Write one run's order, legend and record."""
    from pampa_common import parquet

    from pampa_assessment.publish.pools import sentences_folder
    from pampa_assessment.publish.record import write_record

    root.mkdir(parents=True, exist_ok=True)
    parquet.save(root / "order.parquet", order)
    parquet.save(root / "legend.parquet", legend)
    record = {
        "landuse": "yes",
        "round": run.labelling_round,
        "task": run.task,
        "sentences": sentences,
        "folder": sentences_folder(run.task, sentences, run.labelling_round),
    }
    write_record(root, record)
    say(f"{sentences}: order {order.height:,}")


def _write_pool(root: Path, pool: pl.LazyFrame, *, keep: bool) -> None:
    """Record the pool's size, and keep the pool itself when its gold is known.

    A WorldCover pool has gold only in its sample, so only its size is kept.
    """
    from pampa_assessment.publish.record import RECORD_FILE, write_record

    size = _keep_pool(root, pool, POOL_COLUMNS) if keep else _size(pool)
    written = json.loads((root / RECORD_FILE).read_text(encoding="utf-8"))
    write_record(root, {**written, "pool": size})
    say(f"{written['sentences']}: pool {size:,}")


@app.command("prepare", help="Build the order and legend")
def _prepare(
    root: Root,
    parts: Workers = PARTS,
    landuse: Annotated[str, choice(settings.LANDUSE_CHOICES)] = "yes",
    round_: Annotated[
        str,
        choice(
            ROUNDS, "--round", help_text="The labelling round whose land-use decisions pick the sentences"
        ),
    ] = settings.DEFAULT_ROUND,
) -> None:
    from pampa_common import parquet

    from pampa_assessment.cli.hub_io import eunis_legend, read_source, source_files
    from pampa_assessment.prepare.corpus import LABEL_COLUMNS, build_pool
    from pampa_assessment.prepare.sampling import round_robin
    from pampa_assessment.publish.record import write_record

    labels = read_source(source_files("polygons/eunis/"), LABEL_COLUMNS)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        pool = _corpus_pool(
            Path(folder), round_, landuse, parts, lambda rows, ids: build_pool(rows, labels, ids)
        )
        order = round_robin(pool, settings.SEED, settings.LIMIT)
        parquet.save(root / "order.parquet", order)
        write_record(root, {"landuse": landuse, "round": round_})
        parquet.save(root / "legend.parquet", eunis_legend(root))
        size = _keep_pool(root, pool, POOL_COLUMNS)  # last: prepare.sh takes a root with a pool as done
    say(f"pool {size:,} sentences, order {order.height:,} rows")


def _write_worldcover_vrt(folder: Path) -> Path:
    """Write the VRT over ESA's public WorldCover tiles into ``folder``."""
    from pampa_assessment.prepare.worldcover import tile_corner, tile_keys, tile_url, vrt

    folder.mkdir(parents=True, exist_ok=True)
    raster = folder / "worldcover.vrt"
    save_text(raster, vrt([(*tile_corner(key), tile_url(key)) for key in tile_keys()]))
    return raster


def _label_part(
    task: str, part: str, revision: str, out: Path, label: Callable[[pl.DataFrame], pl.DataFrame]
) -> None:
    """Write the ``task`` labels of one file of the corpus' polygons, unless ``out`` has them already."""
    from pampa_common import parquet

    from pampa_assessment.cli.hub_io import read_source

    target = out / PurePosixPath(part).name
    if target.is_file():
        say(f"{target.name} done already")
        return
    with stage(f"labels of {target.name}"):
        table = label(read_source([part], SHAPE_COLUMNS, revision))
    parquet.save(target, table)
    labelled = table[f"max_{task}_share_code"].is_not_null().sum()
    say(f"{target.name}: {table.height:,} polygons, {labelled:,} labelled")


@app.command("label-corpus-worldcover", help="WorldCover labels of one file of the corpus' polygons")
def _label_corpus_worldcover(
    part: Annotated[str, typer.Option(help="A file of polygons/shapes/, as named on the Hub")],
    revision: Annotated[str, typer.Option(help="The corpus commit to read")],
    out: Folder,
    workers: Workers = 64,
) -> None:
    from pampa_assessment.prepare.worldcover import label_corpus

    def label(shapes: pl.DataFrame) -> pl.DataFrame:
        raster = out / "worldcover.vrt"
        if not raster.is_file():
            _write_worldcover_vrt(out)
        return label_corpus(shapes, raster, workers)

    _label_part("worldcover", part, revision, out, label)


def _eunis_map(folder: Path) -> Path:
    """The pinned EUNIS wall-to-wall map in ``folder``, downloaded from Zenodo once."""
    import zipfile

    from pampa_common import pinned

    from pampa_assessment.prepare import eunis

    raster = folder / eunis.MAP_MEMBER
    if not raster.is_file():
        archive = pinned.fetch(eunis.MAP_URL, eunis.MAP_CHECKSUM, folder)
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
    from pampa_assessment.cli.hub_io import eunis_legend
    from pampa_assessment.prepare import eunis

    def label(shapes: pl.DataFrame) -> pl.DataFrame:
        return eunis.label_corpus(shapes, _eunis_map(out), eunis.names(eunis_legend(out)), workers)

    _label_part("eunis", part, revision, out, label)


def _check_parts(folder: str, parts: list[Path], shapes: list[str]) -> None:
    """Raise ``typer.BadParameter`` unless ``parts`` are named as the files of ``shapes``, one for one."""
    from pampa_assessment.cli.hub_io import POLYGON_SHAPES

    names = [path.name for path in parts]
    if names != sorted(PurePosixPath(path).name for path in shapes):
        raise typer.BadParameter(
            f"{folder} needs one labelled file per file of {POLYGON_SHAPES}, got {names}"
        )


def label_operations(
    folder: str, parts: list[Path], shapes: list[str], held: list[str]
) -> list[CommitOperationAdd | CommitOperationDelete]:
    """One commit: a labelled file per file of ``shapes``. The folder's other files go.

    They are picked from ``held``, all the corpus holds: the Hub refuses to list a folder not there yet.
    """
    from pampa_common.hub import CommitOperationAdd, CommitOperationDelete

    _check_parts(folder, parts, shapes)
    adds = {f"{folder}/{path.name}": path for path in parts}
    stale = sorted(path for path in {*held} - {*adds} if path.startswith(f"{folder}/"))
    return [
        *(CommitOperationAdd(name, str(path)) for name, path in adds.items()),
        *map(CommitOperationDelete, stale),
    ]


def _shape_files(revision: str) -> dict[str, str | None]:
    """The SHA-256 of each file of the corpus' polygons, by path."""
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import POLYGON_SHAPES

    tree = Hub().list_repo_tree(settings.SOURCE_DATASET, path_in_repo=POLYGON_SHAPES, revision=revision)
    return {item.path: getattr(getattr(item, "lfs", None), "sha256", None) for item in tree}


@app.command("publish-corpus-labels", help="Push the corpus' EUNIS or WorldCover labels in one pull request")
def _publish_corpus_labels(
    out: Folder,
    revision: Annotated[str, typer.Option(help="The corpus commit the labels were read from")],
    labels: Annotated[str, typer.Option(help="eunis or worldcover")],
    pr: Annotated[
        int | None, typer.Option(help="Add to this corpus pull request (its number) instead of opening one")
    ] = None,
) -> None:
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import POLYGON_SHAPES
    from pampa_assessment.prepare import eunis
    from pampa_assessment.prepare.worldcover import CORPUS_FOLDER

    # The commit starts from the head, once its polygons are checked to be those the labels were read from.
    folder = {"eunis": eunis.CORPUS_FOLDER, "worldcover": CORPUS_FOLDER}[labels]
    ref = f"refs/pr/{pr}" if pr else None
    head = Hub().revision(settings.SOURCE_DATASET, ref)
    shapes = _shape_files(revision)
    if shapes != _shape_files(head):
        raise typer.BadParameter(f"{POLYGON_SHAPES} changed since {revision}: label the head again")
    parts = sorted(out.glob("train-*.parquet"))
    held = Hub().list_repo_files(settings.SOURCE_DATASET, revision=head)
    operations = label_operations(folder, parts, list(shapes), held)
    info = Hub().create_commit(
        settings.SOURCE_DATASET,
        operations,
        commit_message=f"{folder}: labels of every polygon of {POLYGON_SHAPES} at {revision[:7]}",
        revision=ref,
        parent_commit=head,
    )
    typer.echo(info.pr_url or info.commit_url)


@app.command("prepare-photos-worldcover", help="Build the WorldCover photo pool and order")
def _prepare_photos_worldcover(
    compact: Folder, index: Folder, out: Folder, workers: Workers = 16, oversample: Workers = 130_000
) -> None:
    from pampa_common import parquet

    from pampa_assessment.prepare.photos import (
        captions_of,
        keyed_photos,
        labelled_head,
        paired_photos,
        stored_index,
        with_captions,
    )
    from pampa_assessment.prepare.sampling import round_robin
    from pampa_assessment.prepare.worldcover import label_points

    captions = [captions_of(compact, captioner) for captioner in ("gemma4", "lfm3_vl")]
    photos = paired_photos(stored_index(index), *captions)
    head = round_robin(keyed_photos(photos), settings.SEED, oversample)
    raster = _write_worldcover_vrt(out)
    codes = label_points(head["lon"].to_list(), head["lat"].to_list(), raster, workers)
    labelled = labelled_head(head, codes, len(codes))
    pool = labelled.select("id", "cell", "polygon_id", "gold_codes", "region", "lat", "lon")
    order = with_captions(labelled.head(settings.LIMIT), *captions)
    parquet.save(out / "pool.parquet", pool)
    parquet.save(out / "order.parquet", order)
    say(f"paired {photos.height:,}, labelled {pool.height:,}, order {order.height:,}")


@app.command("prepare-photos", help="Build the photo pool and order")
def _prepare_photos(compact: Folder, index: Folder, raster: Folder, out: Folder) -> None:
    from pampa_common import parquet

    from pampa_assessment.prepare.photos import (
        captions_of,
        eligible_pool,
        gold_codes_of,
        paired_photos,
        stored_index,
        with_captions,
    )
    from pampa_assessment.prepare.sampling import round_robin

    captions = [captions_of(compact, captioner) for captioner in ("gemma4", "lfm3_vl")]
    photos = paired_photos(stored_index(index), *captions)
    with stage("habitat of each photo"):
        photos = gold_codes_of(photos, raster)
    pool = eligible_pool(photos)
    order = with_captions(round_robin(pool, settings.SEED, settings.LIMIT), *captions)
    out.mkdir(parents=True, exist_ok=True)
    parquet.save(out / "pool.parquet", pool)
    parquet.save(out / "order.parquet", order)
    say(f"eligible {pool.height:,} photos, order {order.height:,}")


@app.command("photo-root", help="Set up one captioner's run")
def _photo_root(
    prepared: Folder,
    root: Root,
    captioner: Annotated[str, choice(tuple(sorted(settings.CAPTIONERS)))],
    legend: Annotated[Path | None, typer.Option()] = None,
    task: Annotated[str, choice(TASKS)] = "eunis",
    revision: Annotated[str, typer.Option()] = settings.PHOTO_DATASET_REVISION,
) -> None:
    import polars as pl
    from pampa_common import parquet

    from pampa_assessment.prepare.photos import for_captioner
    from pampa_assessment.prepare.worldcover import legend_table as worldcover_legend
    from pampa_assessment.publish.pools import photo_folder
    from pampa_assessment.publish.record import write_record

    if task == "eunis" and legend is None:
        raise typer.BadParameter("the EUNIS task needs --legend")
    root.mkdir(parents=True, exist_ok=True)
    parquet.reads(prepared.glob("*.parquet"))
    order = pl.read_parquet(prepared / "order.parquet")
    parquet.save(root / "order.parquet", for_captioner(order, captioner))
    parquet.save(root / "pool.parquet", pl.read_parquet(prepared / "pool.parquet"))
    if task == "worldcover" or legend is None:
        parquet.save(root / "legend.parquet", worldcover_legend())
    else:
        save(root / "legend.parquet", partial(shutil.copyfile, legend))
    record = {
        "landuse": "photos",
        "unit": "photo",
        "captioner": captioner,
        "task": task,
        "folder": photo_folder(captioner, task),
        "source_revision": revision,
    }
    write_record(root, record)
