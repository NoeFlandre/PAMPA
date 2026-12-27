"""The benchmark's steps as Grid'5000 jobs run them: plan, generate (GPU), metrics (GPU), assemble.

Every step keeps its files in node-local scratch space and shares its work through a private Hub bucket:

    work/<model>/<benchmark>.<corpus_lang>.parquet      segments a model has still to translate
    claims/...                                          a generating job's claim (``workqueue``)
    results/<model>/<benchmark>.<corpus_lang>.parquet   their translations, with the run's provenance
    scored/<model>/<benchmark>.<corpus_lang>.parquet    the same with COMET-22 and MetricX-24

``plan`` keeps every published row generated with its model's settings (``kept``) and plans the rest: all of
NLLB (now run as the corpus runs it), the Qwen3.8 rows generated without its template, the rows generated in
float16 by a model that runs in bfloat16, and the Tatoeba languages some models never ran (#466). ``assemble``
joins the kept rows and the new ones into the benchmark's folder and opens a pull request of the PAMPA Corpus.
"""

import shutil
from collections.abc import Sequence
from functools import partial
from itertools import chain
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.failures import CannotRunError
from pampa_common.log import counted, say, stage

from pampa_corpus import hub, workqueue
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.translate import models as corpus_models
from pampa_corpus.translation_benchmark import card, config, generate, results, score, testsets

BUCKET = "NoeFlandre/pampa-translation-benchmark"
FOLDER = "benchmarks/translation"
SEGMENT_KEY = ["model", *results.KEY]
VLLM_SOFTWARE = ("vllm", "transformers", "torch")
NLLB_SOFTWARE = ("ctranslate2", "transformers")


def stale(models: pl.DataFrame) -> pl.Expr:
    """Rows generated otherwise than their model runs now: another template, dtype or engine."""
    settings = models.select(
        "model",
        template=pl.col("prompt"),
        dtype=pl.when(pl.col("model") == config.NLLB).then(pl.lit("float16")).otherwise(pl.lit("bfloat16")),
        engine=pl.when(pl.col("model") == config.NLLB).then(pl.lit("ctranslate2")).otherwise(pl.lit("vllm")),
    )
    expected = {
        name: dict(zip(settings["model"], settings[name], strict=True))
        for name in ("template", "dtype", "engine")
    }
    return (
        (pl.col("prompt_template") != pl.col("model").replace_strict(expected["template"]))
        | (pl.col("dtype") != pl.col("model").replace_strict(expected["dtype"]))
        | (pl.col("backend") != pl.col("model").replace_strict(expected["engine"]))
    )


def kept(published: pl.LazyFrame, models: pl.DataFrame) -> pl.LazyFrame:
    """The published rows generated with their model's settings, each segment once."""
    return published.filter(~stale(models)).unique(SEGMENT_KEY, keep="first", maintain_order=True)


def todo(segments: pl.DataFrame, kept_keys: pl.DataFrame, model: str) -> pl.DataFrame:
    """The segments ``model`` has no kept row for."""
    done = kept_keys.filter(pl.col("model") == model).select(results.KEY)
    return segments.join(done, on=list(results.KEY), how="anti")


@stage("published segments compared with the test sets")
def mismatches(segments: pl.DataFrame, published: pl.LazyFrame) -> pl.DataFrame:
    """Published segments the test sets do not hold, or hold with another source or reference."""
    columns = [*results.KEY, "source", "reference"]
    distinct = published.select(columns).unique().collect()
    return distinct.join(segments.select(columns), on=columns, how="anti")


def _published(scratch: Path) -> pl.LazyFrame:
    rev = hub.revision(REPO)
    hub.snapshot(REPO, rev, scratch / "hub", [f"{FOLDER}/scores/**"])
    return results.read_scores(scratch / "hub" / FOLDER / "scores", columns=None)


def plan(scratch: Path, bucket: Bucket | None = None) -> dict[str, int]:
    """Check the test sets against the published segments, then upload every model's work shards.

    Returns the segments planned per model. Planning twice plans nothing new: shards already in the bucket
    (to do or done) are kept.
    """
    bucket = bucket or Bucket(BUCKET)
    bucket.create()
    testsets.download(scratch / "testsets")
    segments = testsets.segments(scratch / "testsets").with_columns(
        neural_covered=pl.col("corpus_lang").replace_strict(_neural())
    )
    published = _published(scratch)
    wrong = mismatches(segments, published)
    if len(wrong):
        raise ValueError(f"{len(wrong)} published segments differ from the test sets, first: {wrong.row(0)}")
    keys = kept(published, config.read_models()).select(SEGMENT_KEY).collect()
    existing = set(bucket.files("work/")) | set(bucket.files("results/"))
    planned: dict[str, int] = {}
    pairs: list[tuple[Path, str]] = []
    for name in config.read_models()["model"].to_list():
        left = todo(segments, keys, name)
        planned[name] = len(left)
        pairs += shards(left, f"work/{name}", existing, scratch)
        say(f"{name}: {len(left)} segments to translate")
    bucket.put(pairs)  # one call: the Hub library sends it in a few large batches
    shutil.rmtree(scratch)
    return planned


def shards(segments: pl.DataFrame, folder: str, existing: set[str], scratch: Path) -> list[tuple[Path, str]]:
    """Write one shard per test set and language of ``segments`` under ``scratch``, the pairs to upload.

    A shard already to do or done in the bucket (``existing``) is skipped. Each pair is ``(local file, path in
    the bucket)``.
    """
    pairs = []
    for (benchmark, language), part in segments.group_by("benchmark", "corpus_lang", maintain_order=True):
        path = f"{folder}/{benchmark}.{language}.parquet"
        if path in existing or path.replace("work/", "results/", 1) in existing:
            continue
        local = scratch / path
        local.parent.mkdir(parents=True, exist_ok=True)
        parquet.save(local, part)
        pairs.append((local, path))
    return pairs


def _neural() -> dict[str, bool]:
    languages = config.read_languages()
    return dict(zip(languages["corpus_lang"], languages["neural"], strict=True))


def translate(name: str, scratch: Path, offset: int, budget_s: float, nllb: Path | None = None) -> int:
    """Translate ``name``'s work shards until none is left or ``budget_s`` runs out. Returns how many.

    ``nllb``: NLLB converted for CTranslate2, for the NLLB model.
    """
    import torch

    model = config.model(name)
    gpus = torch.cuda.device_count()  # a model too large for one GPU is split over the job's GPUs
    gpu = torch.cuda.get_device_name() if gpus == 1 else f"{gpus} x {torch.cuda.get_device_name()}"
    if name == config.NLLB:
        if nllb is None:
            raise CannotRunError("NLLB runs from its CTranslate2 conversion.", "Pass its folder with --nllb.")
        run = partial(generate.with_nllb, corpus_models.Nllb(nllb))
        software = NLLB_SOFTWARE
    else:
        languages = config.read_languages().filter(pl.col("prompt_code").is_not_null())
        codes = dict(zip(languages["corpus_lang"], languages["prompt_code"], strict=True))
        llm = generate.engine(model, gpus)
        run = partial(generate.with_vllm, llm, model, codes=codes)
        software = VLLM_SOFTWARE
    columns = generate.provenance(model, gpu, software)

    def transform(segments: pl.DataFrame) -> pl.DataFrame:
        return run(segments).with_columns(**{k: pl.lit(v) for k, v in columns.items()})

    worker = workqueue.Worker(Bucket(BUCKET), transform, scratch, offset, budget_s, folder=f"{name}/")
    return worker.run()


def fetch(prefix: str, models: Sequence[str], dest: Path, bucket: Bucket | None = None) -> list[Path]:
    """Download the ``prefix`` shards of ``models`` (all when empty) into ``dest``, and return their paths.

    For ``results``, only the shards not yet ``scored``: the metrics job's input.
    """
    bucket = bucket or Bucket(BUCKET)
    pairs = [(p, dest / p) for p in _wanted(prefix, models, bucket)]
    bucket.get(pairs)
    return [local for _, local in pairs]


def _wanted(prefix: str, models: Sequence[str], bucket: Bucket) -> list[str]:
    folders = [f"{prefix}/{m}" for m in models] or [f"{prefix}/"]
    paths = list(chain.from_iterable(map(bucket.files, folders)))
    done = _done(prefix, bucket)
    return [p for p in paths if p not in done]


def _done(prefix: str, bucket: Bucket) -> set[str]:
    """The shards of ``prefix`` to skip: for ``results``, those already scored."""
    if prefix != "results":
        return set()
    return {p.replace("scored/", "results/", 1) for p in bucket.files("scored/")}


def put(folder: Path, prefix: str, bucket: Bucket | None = None) -> None:
    """Upload every shard under ``folder`` to ``prefix/``, at the same relative path."""
    bucket = bucket or Bucket(BUCKET)
    files = sorted(folder.rglob("*.parquet"))
    bucket.put([(path, f"{prefix}/{path.relative_to(folder)}") for path in files])


def new_rows(paths: Sequence[Path]) -> pl.DataFrame:
    """The scored shards, checked (chrF++, language, failures) and named by their model folder."""
    lid = corpus_models.GlotLid()
    parts = [
        score.check(pl.read_parquet(path), lid.labels).with_columns(model=pl.lit(path.parent.name))
        for path in counted(paths, "scored files checked")
    ]
    return pl.concat(parts, how="diagonal_relaxed")


def write_scores(rows: pl.DataFrame, out: Path) -> list[Path]:
    """``scores/<model>/<benchmark>.parquet``, each sorted by language and segment. Returns their paths."""
    written = []
    for (model, benchmark), part in rows.group_by("model", "benchmark", maintain_order=True):
        path = out / "scores" / str(model) / f"{benchmark}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered = part.drop("model").sort("corpus_lang", pl.col("segment_id").cast(pl.Int64))
        parquet.save(path, ordered, compression="zstd")
        written.append(path)
    return written


def assemble(scratch: Path, out: Path) -> str:
    """Join the kept published rows and the new scored ones into ``out``, with the card and its figure.

    Then propose ``out`` as a pull request of the PAMPA Corpus, its ``benchmarks/translation/`` replaced.
    """
    published = _published(scratch)
    models = config.read_models()
    kept_rows = kept(published, models).collect()
    fresh = new_rows(fetch("scored", [], scratch / "bucket"))
    columns = kept_rows.columns
    rows = pl.concat([kept_rows, fresh.select(columns)], how="vertical_relaxed")
    write_scores(rows, out)
    shutil.rmtree(scratch)
    card.write(results.read_scores(out / "scores"), models, out)
    return hub.publish_snapshot(
        out,
        REPO,
        "Translation benchmark: rerun and rescored, every model on the same sentences",
        replaces=["**"],
        path_in_repo=FOLDER,
        per_file=True,
    )
