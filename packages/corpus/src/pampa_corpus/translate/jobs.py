"""The translation's steps as they run on Grid'5000: plan the texts, then translate them (GPU jobs).

Every step reads the release from the Hub and the working files from the bucket, keeps its own files in
node-local scratch space, and deletes them as soon as they are uploaded.
"""

import shutil
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import polars as pl
from pampa_common import clock
from pampa_common.log import counted, say, stage

from pampa_corpus import hub, workqueue
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.translate import assemble, models, plan, worker

MEMORY_GB = 16  # NLLB 3.3B in float16 and its batches
MODEL_DIR = "model"


def planned(bucket: Bucket) -> set[str]:
    """The units already planned in the bucket."""
    return {Path(p).stem for p in bucket.files("plan/")}


def plan_unit(unit: str, rev: hub.Revision, bucket: Bucket, scratch: Path, identify: plan.Identify) -> None:
    """Plan one unit unless already done; its summary is uploaded last, as the mark that it is done."""
    if unit in planned(bucket):
        return
    folder = scratch / unit
    hub.snapshot(REPO, rev, folder / "in", [plan.pattern(unit)])
    unit_plan = plan.Plan()
    for path in sorted((folder / "in").rglob("*.parquet")):
        unit_plan.add(plan.rows(path), identify)
        path.unlink()
    *files, summary = plan.write(unit, unit_plan, folder / "out")
    bucket.put(files)
    bucket.put([summary])
    shutil.rmtree(folder)
    say(f"planned {unit}")


_IDENTIFY: Callable[[list[str]], tuple[list[str], list[float]]] | None = None


def _init_identify() -> None:
    global _IDENTIFY  # noqa: PLW0603  one GlotLID per worker process, loaded by the pool's initializer
    _IDENTIFY = models.GlotLid().predict


def _plan_in_process(unit: str, rev: hub.Revision, scratch: Path) -> None:
    if _IDENTIFY is None:
        raise RuntimeError("the worker process was started without _init_identify")
    plan_unit(unit, rev, Bucket(), scratch, _IDENTIFY)


def plan_all(scratch: Path, workers: int, only: list[str] | None, rev: hub.Revision) -> None:
    """Plan every unit at ``rev`` (or ``only`` those), ``workers`` at a time (Grid'5000 CPU job).

    Rows already translated are not planned again.
    """
    bucket = Bucket()
    bucket.create()
    units = only or plan.units(hub.list_files(REPO, rev))
    todo = [u for u in units if u not in planned(bucket)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_identify) as pool:
        plans = pool.map(_plan_in_process, todo, [rev] * len(todo), [scratch] * len(todo))
        list(counted(plans, "units planned", total=len(todo)))


def pending(bucket: Bucket) -> str:
    """The launcher's work items: one, the work shards left and the shards done.

    Planning may still add work shards; the result shards only grow, so they measure progress.
    """
    return workqueue.pending(bucket, key="nllb", memory_gb=MEMORY_GB, now=clock.now().timestamp())


def fetch_model(bucket: Bucket, scratch: Path) -> Path:
    """Download the converted model into ``scratch``."""
    folder = scratch / MODEL_DIR
    files = bucket.files(f"{MODEL_DIR}/")
    bucket.get([(path, scratch / path) for path in files])
    return folder


def translate(scratch: Path, offset: int, budget_s: float) -> int:
    """Translate work shards on the GPU until none is left or ``budget_s`` runs out; return how many."""
    bucket = Bucket()
    engine = models.Nllb(fetch_model(bucket, scratch))
    lid = models.GlotLid()
    transform = partial(worker.translate_shard, engine, lid.labels)
    return workqueue.Worker(bucket, transform, scratch, offset, budget_s).run()


def unit_results(unit: str, bucket: Bucket, folder: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One unit's translations and its routing overrides, downloaded into ``folder``."""
    files = [*bucket.files(f"results/{unit}/"), f"routes/{unit}.parquet"]
    bucket.get([(p, folder / p) for p in files])
    translations = assemble.load_translations(sorted((folder / "results").rglob("*.parquet")))
    return translations, pl.read_parquet(folder / "routes" / f"{unit}.parquet")


def upload_model(folder: Path, bucket: Bucket) -> None:
    """Upload the converted model's files under ``model/``."""
    bucket.create()
    with stage("upload of the model"):
        bucket.put(
            [(path, f"{MODEL_DIR}/{path.name}") for path in sorted(folder.iterdir()) if path.is_file()]
        )
