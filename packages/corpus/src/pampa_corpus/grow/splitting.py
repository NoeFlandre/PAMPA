"""Split the texts of ``texts/added`` into sentences, and add them to ``data/`` in their pull request.

The articles that no release split (``grow.unsplit``) go with them, in the same jobs.

    plan (CPU job)   the texts with their content, in work shards
    work (GPU jobs)  ``pampa_corpus.workqueue``: SaT and GlotLID, as ``grow.split`` does for one region
    fill (CPU job)   one commit: the files of ``data/`` that the new sentences join

The labels, the translations and the vectors of the new sentences stay empty: the jobs of ``label.new``,
``translate`` and ``embedding`` fill what is empty.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

import polars as pl
from pampa_common import clock, parquet
from pampa_common.failures import CannotRunError
from pampa_common.log import say, stage

from pampa_corpus import hub, workqueue
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import add, find, gained, split, stored, unsplit, wiki
from pampa_corpus.grow.fetched import FOLDER
from pampa_corpus.translate.models import GlotLid

BUCKET = "NoeFlandre/georeset-split"
MEMORY_GB = 12
MESSAGE = "Add the sentences of the new places, and of the articles never split"
# Texts and documents in a work shard: a few minutes on one GPU.
PER_SHARD = {"pages": 2_000, "articles": 4_000, "unsplit": 4_000}
_KEY = {"pages": "url", "articles": "document_id", "unsplit": "document_id"}

Texts = tuple[dict[str, pl.DataFrame], pl.DataFrame]


def _with_text(table: Path) -> pl.DataFrame:
    """The rows of a table of ``texts/added`` that have a text."""
    return pl.read_parquet(table / "*.parquet").filter(text_status="success")


@stage("new texts read")
def _texts(pr: int, scratch: Path) -> Texts:
    """(the pages and the sections of the articles of pull request ``pr``; the places of each document)."""
    rev = hub.pull_request_revision(REPO, pr)
    folder = hub.snapshot(REPO, rev, scratch / "added", [f"{FOLDER}/*"]) / FOLDER
    pages = _with_text(folder / "pages")
    of_pages = pages.select(doc_key="url", polygon_id="polygon_ids").explode("polygon_id")
    of_articles, sections = wiki.documents(
        _with_text(folder / "articles").rename({"polygon_ids": "polygon_id"}).explode("polygon_id"), rev
    )
    return {"pages": pages.select("url", "text"), "articles": sections}, pl.concat([of_pages, of_articles])


def _shards(texts: pl.DataFrame, name: str, folder: Path) -> dict[str, Path]:
    """``texts`` in work shards of whole documents, each named by them: the same plan gives the same names."""
    key = _KEY[name]
    shards: dict[str, Path] = {}
    for keys in texts.select(key).unique().sort(key).iter_slices(PER_SHARD[name]):
        digest = hashlib.sha256("\n".join(keys[key]).encode()).hexdigest()[:16]
        part = texts.join(keys, on=key, how="semi")
        shards[f"{name}/{digest}.parquet"] = parquet.save(folder / name / f"{digest}.parquet", part)
    return shards


def plan(pr: int, scratch: Path, bucket: Bucket) -> dict[str, int]:
    """Queue the texts of pull request ``pr``; returns how many work shards each kind has left."""
    bucket.create()
    texts, _ = _texts(pr, scratch)
    texts["unsplit"] = unsplit.sections(hub.pull_request_revision(REPO, pr))
    done = set(bucket.files("results/"))
    queued: dict[str, int] = {}
    for name, table in texts.items():
        shards = _shards(table, name, scratch / "work")
        left = {shard: file for shard, file in shards.items() if f"results/{shard}" not in done}
        bucket.put([(file, f"work/{shard}") for shard, file in left.items()])
        queued[name] = len(left)
    return queued


def pending(bucket: Bucket) -> str:
    """The launcher's work item (``pampa_common.dispatch``)."""
    return workqueue.pending(bucket, "split", MEMORY_GB, clock.now().timestamp())


def _splitter() -> Callable[[pl.DataFrame], pl.DataFrame]:
    """What makes the sentences of a work shard. The models are loaded once."""
    sat, glotlid = split.Sat(), GlotLid()

    def transform(shard: pl.DataFrame) -> pl.DataFrame:
        if "section_index" in shard.columns:
            return split.articles(shard, sat)
        return split.pages(shard, sat, glotlid)

    return transform


def work(scratch: Path, offset: int, budget_s: float, bucket: Bucket) -> int:
    """Split work shards within ``budget_s``; returns how many."""
    queue = workqueue.Worker(bucket, pl.DataFrame, scratch, offset, budget_s)
    queue.sweep()
    if not queue.next_shard():
        return 0
    queue.transform = _splitter()
    return queue.run()


def _sentences(bucket: Bucket, scratch: Path) -> pl.DataFrame:
    """The sentences that the jobs made."""
    if bucket.files("work/"):
        raise CannotRunError(
            "Work shards are left: splitting is not finished.", "Run split-new-work until none is left."
        )
    files = [(name, scratch / name) for name in sorted(bucket.files("results/"))]
    if not files:
        raise CannotRunError("No text was split.", "Run split-new-plan, then split-new-work.")
    bucket.get(files)
    return pl.concat(pl.read_parquet(file) for _, file in files)


def fill(pr: int, folder: Path, scratch: Path, bucket: Bucket) -> int:
    """Commit the new sentences to pull request ``pr``; returns how many there are.

    ``folder`` is what ``gained-scan`` wrote. The place of a sentence comes from its polygons there, unless
    the release has the polygon. The rebuild then gives every row its final places.
    """
    sentences = _sentences(bucket, scratch)
    _, added = _texts(pr, scratch)
    rev, release = hub.pull_request_revision(REPO, pr), scratch / "release"
    links = pl.concat([added, unsplit.links(rev)])
    sentences = sentences.join(links.select("doc_key").unique(), on="doc_key", how="semi")
    candidates = pl.read_parquet(folder / gained.POLYGONS / "*.parquet")
    rows = add.placed(sentences, find.places(candidates, links, rev).documents)
    stored.fetch_files_for(rows, rev, release)
    written = add.add(rows, release, scratch / "out")
    files = {str(path.relative_to(scratch / "out")): path for path in written}
    hub.add_to_pr(REPO, pr, files, MESSAGE)
    say(f"{rows.height:,} new sentences in {len(files)} files")
    return rows.height
