"""Check the real translation and embedding jobs against the published Corpus.

Between two releases, nothing runs the two models on a GPU. This check does it after a library update, or to
try the launcher (``pampa_common.dispatch``) with real work:

    plan (CPU job)    some published sentences go to the two private buckets as ordinary work, under
                      ``work/check/``, and what was published for them beside it, under ``check/``
    work (GPU jobs)   the usual ``translate_job.sh`` and ``embed_job.sh``, by hand or through the launcher
    report (CPU job)  the new translations and vectors compared with the published ones, against pass marks

It writes to the buckets only, never to the dataset, and ``clear`` deletes nothing but its own files.
"""

import re
from collections.abc import Callable
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.log import stage
from pampa_common.marks import Mark, share, vector_marks
from pampa_common.text_keys import text_key

from pampa_corpus import embedding, hub
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.translate import languages, recheck, route
from pampa_corpus.translate import plan as translation

CHECK = "check"
SHARDS = 8  # enough for several jobs to share the work
DATA_FILES = 4  # files of data/ read, of up to a million rows each
SAME_TRANSLATIONS = 0.95  # a batch holds other sentences than the first time, which moves the last digits
TRANSLATED = ["text_en", "translation_flags"]  # what the translation gives
FOLDER = embedding.FOLDERS[0]
KEY = embedding.KEY_COLUMN[FOLDER]


def translations(rows: pl.DataFrame, count: int, seed: int) -> pl.DataFrame:
    """Up to ``count`` published translations of ``rows``: the work of the job, and what it gave then.

    Only sentences translated from the language they are labelled with: their text went to the model as it is
    (``translate.route`` changes the others). Sorted as the plan of a release sorts them.
    """
    as_labelled = pl.col("language") == pl.col("translation_language")
    published = rows.filter(pl.col("translation") == route.NLLB, as_labelled)
    distinct = published.unique(["language", "text"], maintain_order=True)
    drawn = distinct.sample(min(count, distinct.height), seed=seed)
    key = pl.col("id").cast(pl.Binary).alias("key")
    return translation.ordered(drawn.select(key, "translation_language", "text", *TRANSLATED))


def embedded(rows: pl.DataFrame, vectors: pl.DataFrame, count: int, seed: int) -> pl.DataFrame:
    """Up to ``count`` texts of ``rows`` that have a vector in ``vectors``, each with its vector."""
    texts = rows.unique("text", maintain_order=True).select(text_key().alias("key"), "text")
    found = texts.join(vectors.rename({KEY: "key"}), on="key", maintain_order="left")
    return found.sample(min(count, found.height), seed=seed).select(
        pl.lit(FOLDER).alias("folder"), "key", "text", "vector"
    )


def data_files(names: list[str]) -> list[str]:
    """The first file of the ``DATA_FILES`` largest languages other than English, by their number of files."""
    first = [name for name in names if re.match(r"data/.*/train-00000-of-", name)]
    others = [name for name in first if f"/{languages.ENGLISH}/" not in name]
    return sorted(others, key=lambda name: name.rpartition("-of-")[2], reverse=True)[:DATA_FILES]


def _refuse_if_busy(buckets: tuple[Bucket, Bucket]) -> None:
    for bucket in buckets:
        bucket.create()
        if any(bucket.files(f"{folder}/") for folder in ("work", "claims")):
            raise SystemExit(f"{bucket.id} holds work already: finish it, or run gpu-check-clear")


def queue(bucket: Bucket, work: pl.DataFrame, answers: list[str], scratch: Path) -> None:
    """Put ``work`` in the bucket in up to ``SHARDS`` shards, without its ``answers``, which go beside it."""
    scratch.mkdir(parents=True, exist_ok=True)
    known = scratch / "known.parquet"
    parquet.save(known, work.select("key", *answers))
    files: list[tuple[Path | bytes, str]] = [(known, f"{CHECK}/known.parquet")]
    for number in range(min(SHARDS, work.height)):
        shard = scratch / f"{number:05d}.parquet"
        parquet.save(shard, work.drop(answers).gather_every(SHARDS, number))
        files.append((shard, f"work/{CHECK}/{shard.name}"))
    bucket.put(files)


BROKEN = f"work/{CHECK}/broken.parquet"


def add_broken(bucket: Bucket, scratch: Path) -> None:
    """Add a shard that no job can do, to see the launcher give it up."""
    broken = scratch / "broken.parquet"
    parquet.save(broken, pl.DataFrame({"nothing": [0]}))
    bucket.put([(broken, BROKEN)])


@stage("published sentences queued to be done again")
def plan(
    buckets: tuple[Bucket, Bucket], release: str, scratch: Path, count: int, seed: int, *, broken: bool
) -> None:
    """Queue ``count`` published sentences to translate and ``count`` to embed (and a ``broken`` shard).

    Refuses when a bucket still holds work: the check must not mix with a release.
    """
    _refuse_if_busy(buckets)
    rev = hub.revision_of(REPO, release)
    names = sorted(hub.list_files(REPO, rev))
    data = data_files(names)
    *_, vectors = (name for name in names if name.startswith(f"{FOLDER}/"))  # each holds texts of all kinds
    folder = hub.snapshot(REPO, rev, scratch / "release", [*data, vectors])
    columns = ["id", "text", "language", "translation", "translation_language", *TRANSLATED]
    rows = pl.concat(pl.read_parquet(folder / name, columns=columns) for name in data)
    translate, embed = buckets
    queue(translate, translations(rows, count, seed), TRANSLATED, scratch / "translate")
    queue(
        embed, embedded(rows, pl.read_parquet(folder / vectors), count, seed), ["vector"], scratch / "embed"
    )
    if broken:
        add_broken(translate, scratch)


def compare_translations(known: pl.DataFrame, made: pl.DataFrame) -> list[Mark]:
    """How many sentences came back, with the same translation and the same flags."""
    both = known.join(made, on="key", suffix="_new")
    same = both.filter(pl.col("text_en") == pl.col("text_en_new")).height
    # Those of `check-translations` need the whole release: a job does not give them.
    of_job = pl.col("translation_flags").list.eval(pl.element().filter(~pl.element().is_in(recheck.ADDED)))
    flags = both.filter(of_job == pl.col("translation_flags_new")).height
    return [
        Mark("sentences translated", share(both.height, known.height), 1.0),
        Mark("translations the same as published", share(same, both.height), SAME_TRANSLATIONS),
        Mark("translation flags the same as published", share(flags, both.height), SAME_TRANSLATIONS),
    ]


def compare_vectors(known: pl.DataFrame, made: pl.DataFrame) -> list[Mark]:
    """How many texts came back, and how close their vectors are to the published ones."""
    both = known.join(made, on="key", suffix="_new")
    return [
        Mark("texts embedded", share(both.height, known.height), 1.0),
        *vector_marks(both["vector"].to_numpy(), both["vector_new"].to_numpy()),
    ]


Compare = Callable[[pl.DataFrame, pl.DataFrame], list[Mark]]
COMPARE: tuple[Compare, Compare] = (compare_translations, compare_vectors)


@stage("answers of the jobs compared")
def report(buckets: tuple[Bucket, Bucket], scratch: Path) -> list[Mark]:
    """The marks of both jobs, from what they left in the buckets."""
    marks: list[Mark] = []
    for bucket, compare in zip(buckets, COMPARE, strict=True):
        names = [f"{CHECK}/known.parquet", *bucket.files(f"results/{CHECK}/")]
        folder = scratch / bucket.id.replace("/", "-")
        bucket.get([(name, folder / name) for name in names])
        known, *made = (pl.read_parquet(folder / name) for name in names)
        marks += compare(known, pl.concat(made) if made else known.clear())
    return marks


def clear(buckets: tuple[Bucket, Bucket]) -> None:
    """Delete the files of the check from the buckets, and only those."""
    for bucket in buckets:
        mine = [
            bucket.files(f"{folder}{CHECK}/") for folder in ("", "work/", "claims/", "results/", "crashes/")
        ]
        bucket.delete([path for paths in mine for path in paths])
