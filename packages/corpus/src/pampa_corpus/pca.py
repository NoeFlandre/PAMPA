"""PCA maps of the relevant sentences on the corpus: multilingual, and English (original and translated).

compute   (CPU job) a release's pull request: the relevant sentences placed by the SHA-256 of their text (one
          place per distinct text, the smallest ``id`` keeps it), lined up with the vectors of ``embeddings``
          (``text_sha256``) and ``embeddings_en`` (``text_en_sha256``); translations failing a check of
          ``DROPPED_FLAGS`` are left out; ``themes.compute`` for both maps, into the bucket
propose   (CPU job) the release's card with the two maps, its figures, and a pull request on the dataset
          with only the figures and the card
render    (CPU job) the card of a release's pull request, with the two maps, committed to it
"""

import json
from pathlib import Path

import polars as pl
from pampa_common.digest import sha256_text

from pampa_corpus import hub, next_release
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.pipeline import Layout
from pampa_corpus.build.release import REPO
from pampa_corpus.label import attach
from pampa_corpus.label.text import KEY_COLUMN
from pampa_corpus.publish import report, stats, themes

BUCKET = "NoeFlandre/georeset-pca"
ENGLISH_LANGUAGE = "eng_Latn"
PR_TITLE = "Principal components maps rebuilt on the text-keyed vectors"
CORPORA = (themes.LANDUSE, themes.ENGLISH_POOL)  # the two maps, in the order of the card
KEPT_ON_PR = ("assets", *hub.ROOT_FILES)  # the others are the release's, unchanged
DROPPED_FLAGS = ("length_ratio_outlier", "wrong_language")  # translation checks that keep a text off the map
CARD_MESSAGE = "Card, figures and STAC Collection of this release"
# What the card reads besides data/ and polygons/: both rounds' decisions (not their raw/). It only counts the
# vectors, 78 GB, which ``hub.count_rows`` does without downloading them.
CARD_READ = [f"{attach.folder(name)}/decisions.parquet" for name in (attach.CURRENT, attach.GEMMA)]
PLACE = ("language", "lat", "lon")


def flagged() -> pl.Expr:
    """A translation that failed one of ``DROPPED_FLAGS``."""
    hit = pl.col("translation_flags").list.eval(pl.element().is_in(DROPPED_FLAGS)).list.any()
    return hit.fill_null(False)


def _hashed(texts: pl.Series) -> pl.Series:
    """The SHA-256 of each text: the key of its vector."""
    return pl.Series([sha256_text(text) for text in texts.to_list()], dtype=pl.String)


def _placed_once(rows: pl.LazyFrame, scratch: Path) -> pl.DataFrame:
    """The place of each distinct ``text`` of ``rows``: the one of its smallest ``id``.

    ``id`` becomes the SHA-256 of the text. The texts are read once and not kept: ``scratch`` holds their
    hashes and places while they are made distinct.
    """
    key = pl.col("text").map_batches(_hashed, return_dtype=pl.String, is_elementwise=True)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    rows.select("id", *PLACE, key=key).sink_parquet(scratch)
    first = stats.smallest_ids(pl.scan_parquet(scratch), "key")
    scratch.unlink()
    return first.select(pl.col("key").alias("id"), *PLACE)


def originals(data: pl.LazyFrame, scratch: Path) -> pl.DataFrame:
    """The relevant sentences, one row per distinct text: the SHA-256 of its text as ``id``, and its place."""
    return _placed_once(data.filter(pl.col("landuse")), scratch / "originals.parquet")


def translations(data: pl.LazyFrame, scratch: Path) -> pl.DataFrame:
    """The relevant sentences' passing translations, one row per distinct ``text_en``.

    Each row has the SHA-256 of ``text_en`` as ``id``, and its place (a text flagged on some rows keeps the
    place of an unflagged one).
    """
    rows = data.filter(pl.col("landuse") & (pl.col("translation") == "nllb") & ~flagged())
    rows = rows.select("id", "lat", "lon", text="text_en", language=pl.lit(ENGLISH_LANGUAGE))
    return _placed_once(rows, scratch / "translations.parquet")


def aligned(places: pl.DataFrame, vectors: list[Path], out: Path) -> list[Path]:
    """Per vectors file, the places of its keys, in the file's order: what ``themes`` reads row for row."""
    out.mkdir(parents=True, exist_ok=True)
    shards = []
    for i, path in enumerate(vectors):
        keys = pl.read_parquet(path, columns=[KEY_COLUMN[path.parent.name]]).to_series().rename("id")
        shard = keys.to_frame().join(places, on="id", how="inner", maintain_order="left")
        shards.append(out / f"{i:05d}.parquet")
        shard.write_parquet(shards[-1])
    return shards


def pools(
    landuse: list[Path], translated: list[Path], vectors: Path
) -> list[tuple[str, list[Path], list[Path], list[str]]]:
    """Each map's inputs: its corpus, sentence shards, vector shards and language filter per shard."""
    relevant = sorted((vectors / "embeddings").glob("train-*.parquet"))
    english = sorted((vectors / "embeddings_en").glob("train-*.parquet"))
    return [
        (themes.LANDUSE.name, landuse, relevant, [""] * len(landuse)),
        (
            themes.ENGLISH_POOL.name,
            [*landuse, *translated],
            [*relevant, *english],
            [ENGLISH_LANGUAGE] * len(landuse) + [""] * len(translated),
        ),
    ]


def sentence_shards(data: pl.LazyFrame, vectors: Path, scratch: Path) -> tuple[list[Path], list[Path]]:
    """The relevant sentences lined up with ``embeddings``, then the translations with ``embeddings_en``."""
    landuse = aligned(
        originals(data, scratch),
        sorted((vectors / "embeddings").glob("train-*.parquet")),
        scratch / "landuse",
    )
    english = sorted((vectors / "embeddings_en").glob("train-*.parquet"))
    return landuse, aligned(translations(data, scratch), english, scratch / "translated")


def compute(
    pr: int, scratch: Path, work: Path, bucket: Bucket
) -> None:  # pragma: no cover (Grid'5000 CPU job)
    """Compute the PCA of pull request ``pr``'s embeddings, at its places, and upload it to the bucket."""
    bucket.create()
    rev = hub.pull_request_revision(REPO, pr)
    folder = scratch / "release"
    patterns = [
        "data/*",
        f"{attach.folder(attach.CURRENT)}/decisions.parquet",
        "embeddings/*",
        "embeddings_en/*",
    ]
    hub.snapshot(REPO, rev, folder, patterns)
    data = attach.corpus(folder, scratch)
    landuse, translated = sentence_shards(data, folder, scratch)
    for name, sentences, vectors, languages in pools(landuse, translated, folder):
        themes.compute(sentences, vectors, work, themes.CORPORA[name], languages=languages)
        out = work / "themes" / name
        bucket.put([(path, f"themes/{name}/{path.name}") for path in sorted(out.glob("*"))])


def fetch_themes(work: Path, bucket: Bucket) -> None:
    """The outputs ``compute`` left in the bucket, back into ``work/themes``."""
    for corpus in CORPORA:
        files = bucket.files(f"themes/{corpus.name}/")
        bucket.get([(path, work / "themes" / corpus.name / Path(path).name) for path in files])


def _fetch_counted(release: str, out: Path, work: Path) -> None:
    """What the card of ``release`` reads: files into ``out``, context and vector counts into ``work``."""
    next_release.fetch_release(out, work, release)
    rev = hub.revision_of(REPO, release)
    hub.snapshot(REPO, rev, out, CARD_READ)
    counts = {folder: hub.count_rows(REPO, rev, folder) for folder in KEY_COLUMN}
    (work / report.VECTOR_COUNTS).write_text(json.dumps(counts))


def propose(
    release: str, out: Path, work: Path, bucket: Bucket
) -> str:  # pragma: no cover (Grid'5000 CPU job)
    """The card of ``release`` with the maps, and a pull request with only the figures and the card."""
    _fetch_counted(release, out, work)
    fetch_themes(work, bucket)
    report.build_card(Layout(work, out), REPO)
    drop = [path.name for path in out.iterdir() if path.name not in KEPT_ON_PR]
    return hub.propose(out, REPO, PR_TITLE, drop)


def render(pr: int, out: Path, work: Path, bucket: Bucket) -> None:  # pragma: no cover (Grid'5000 CPU job)
    """The card of pull request ``pr``, with the maps in the bucket, committed to it with its figures."""
    ref = f"refs/pr/{pr}"
    _fetch_counted(ref, out, work)
    fetch_themes(work, bucket)
    report.build_card(Layout(work, out), REPO)
    written = [
        *(out / name for name in hub.ROOT_FILES),
        *(out / "assets").rglob("*"),
        *(out / "stac").rglob("*"),
    ]
    hub.add_to_pr(REPO, pr, {p.relative_to(out).as_posix(): p for p in written if p.is_file()}, CARD_MESSAGE)
