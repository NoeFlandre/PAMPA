"""``pampa-corpus`` command line: one step of the corpus pipeline per command, each resumable.

Each command imports its step when it runs, so ``--help`` is fast and a job needs only the libraries of its
own step. ``pampa_corpus.defaults`` holds what the help shows.
"""

import enum
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from pampa_common import failures, marks
from pampa_common.cli import Part, parse_part, pull_request_number
from pampa_common.files import save

from pampa_corpus import defaults
from pampa_corpus.label import config as label_config
from pampa_corpus.label.text import KEY_COLUMN

if TYPE_CHECKING:
    from collections.abc import Callable

    from pampa_corpus.bucket import Bucket

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,  # an unexpected error shows the plain traceback, in a job's log too
)
Work = Annotated[Path, typer.Option(help="Work folder: downloads, and files that only later steps read.")]
Out = Annotated[Path, typer.Option(help="Directory holding the publishable dataset.")]
Workers = Annotated[int, typer.Option(help="Parallel memory-heavy jobs.")]
Regions = Annotated[list[str] | None, typer.Option("--region", help="Geofabrik stems (default: all).")]


@app.callback()
def options(
    *, details: Annotated[bool, typer.Option("--details", help=failures.DETAILS_HELP)] = False
) -> None:
    """Build and publish the PAMPA Corpus, one step per command."""
    failures.DETAILS.set(details)


PullRequest = Annotated[
    int,
    typer.Option(
        "--pr",
        parser=lambda text: pull_request_number(str(text)),
        metavar="N",
        help="The dataset pull request of the next release: its number, or refs/pr/N.",
    ),
]
BudgetMinutes = Annotated[
    float, typer.Option(help="Time budget: no shard starts that may not end within these minutes.")
]


ALL = Part(0, 1)
TryAgain = Annotated[bool, typer.Option("--try-again", help="First forget the shards given up.")]


def _pending(bucket: "Bucket", items: "Callable[[Bucket], str]", *, try_again: bool) -> None:
    from pampa_corpus import workqueue

    if try_again:
        workqueue.try_again(bucket)
    typer.echo(items(bucket))


@app.command("translate-plan")
def translate_plan(
    work: Work = Path("/tmp/pampa-plan"),
    workers: Workers = 8,
    unit: Annotated[list[str] | None, typer.Option(help="Plan only this unit (repeatable).")] = None,
    *,
    pr: PullRequest,
) -> None:
    """Route the untranslated rows of a pull request, upload the texts to translate (CPU job)."""
    from pampa_corpus import hub
    from pampa_corpus.build.release import REPO
    from pampa_corpus.translate import jobs as translation

    translation.plan_all(work, workers, unit, hub.pull_request_revision(REPO, pr))


@app.command("translate-fill")
def translate_fill(
    pr: PullRequest,
    out: Out = Path("/tmp/pampa-out"),
    work: Work = Path("/tmp/pampa-assemble"),
) -> None:
    """Fill the translations of the pull request's untranslated rows and commit their files (CPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.translate import fill

    typer.echo(f"{fill.fill_all(pr, Bucket(), out, work)} files filled")


@app.command("translate-pending")
def translate_pending(*, try_again: TryAgain = False) -> None:
    """Work items for the launcher (pampa_common.dispatch): the work shards left in the bucket."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.translate import jobs as translation

    _pending(Bucket(), translation.pending, try_again=try_again)


@app.command("translate-work")
def translate_work(
    work: Work = Path("/tmp/pampa-translate"),
    offset: Annotated[int, typer.Option(help="Where in the shard list this job starts.")] = 0,
    budget_minutes: BudgetMinutes = 50,
) -> None:
    """Translate work shards on this node's GPU until the time budget runs out (GPU job)."""
    from pampa_corpus.translate import jobs as translation

    typer.echo(f"{translation.translate(work, offset, budget_minutes * 60)} shards translated")


@app.command("translate-upload-model")
def translate_upload_model(folder: Path) -> None:
    """Upload NLLB converted for CTranslate2 to the bucket (``scripts/g5k/convert_model.sh``)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.translate import jobs as translation

    translation.upload_model(folder, Bucket())


VectorFolder = enum.StrEnum("VectorFolder", {folder: folder for folder in KEY_COLUMN})
VectorFolders = Annotated[
    list[VectorFolder] | None,
    typer.Option("--vectors", help="A vector folder to work on (repeat for several, default: both)."),
]


def _folders(folders: list[VectorFolder] | None) -> tuple[str, ...]:
    """The vector folders named, as strings; all of them when none is."""
    return tuple(map(str, folders or KEY_COLUMN))


@app.command("embed-plan")
def embed_plan(
    pr: PullRequest, work: Work = Path("/tmp/pampa-embed-plan"), vectors: VectorFolders = None
) -> None:
    """Queue the relevant texts with no vector and record the vectors no text needs (CPU job)."""
    from pampa_corpus import embedding
    from pampa_corpus.bucket import Bucket

    plan = embedding.plan(pr, work, Bucket(embedding.BUCKET), _folders(vectors))
    typer.echo(json.dumps(plan, indent=2))


@app.command("embed-pending")
def embed_pending(*, try_again: TryAgain = False) -> None:
    """Work items for the launcher (pampa_common.dispatch): the work shards left in the bucket."""
    from pampa_corpus import embedding
    from pampa_corpus.bucket import Bucket

    _pending(Bucket(embedding.BUCKET), embedding.pending, try_again=try_again)


EmbedBucket = Annotated[
    str,
    typer.Option(
        "--bucket",
        envvar="EMBED_BUCKET",
        help="Private bucket of the embedding jobs, another one for a check.",
    ),
]


@app.command("embed-work")
def embed_work(
    work: Work = Path("/tmp/pampa-embed"),
    offset: Annotated[int, typer.Option(help="Where in the shard list this job starts.")] = 0,
    budget_minutes: BudgetMinutes = 50,
    dtype: Annotated[
        str | None,
        typer.Option(
            envvar="DTYPE", help="float16 on a GPU without bfloat16: the model then runs in float32."
        ),
    ] = None,
    bucket: EmbedBucket = defaults.EMBED_BUCKET,
) -> None:
    """Embed work shards on this node's GPU until the time budget runs out (GPU job)."""
    from pampa_corpus import embedding

    typer.echo(f"{embedding.work(work, offset, budget_minutes * 60, dtype, bucket)} shards embedded")


@app.command("embed-fill")
def embed_fill(
    pr: PullRequest, work: Work = Path("/tmp/pampa-embed-fill"), vectors: VectorFolders = None
) -> None:
    """Commit each vector folder of the pull request with its new vectors in, its orphans out (CPU job)."""
    from pampa_corpus import embedding
    from pampa_corpus.bucket import Bucket

    embedding.fill(pr, work, Bucket(embedding.BUCKET), _folders(vectors))


@app.command("pca-compute")
def pca_compute(
    pr: PullRequest,
    work: Work = Path("/tmp/pampa-pca-work"),
) -> None:
    """PCA of the pull request's relevant sentences, multilingual and English (CPU job).

    English covers the original and the translated sentences. The outputs go to the bucket.
    """
    from pampa_corpus import pca
    from pampa_corpus.bucket import Bucket

    pca.compute(pr, work, Bucket(pca.BUCKET))


@app.command("pca-propose")
def pca_propose(
    revision: Annotated[str, typer.Option(help="Tag or commit of the corpus release to add the maps to.")],
    out: Out = Path("/tmp/pampa-pca-out"),
    work: Work = Path("/tmp/pampa-pca-work"),
) -> None:
    """The card with the two maps, and a pull request with only the figures and the card (CPU job)."""
    from pampa_corpus import pca
    from pampa_corpus.bucket import Bucket

    typer.echo(pca.propose(revision, out, work, Bucket(pca.BUCKET)))


@app.command("card-render")
def card_render(
    pr: PullRequest,
    out: Out = Path("/tmp/pampa-card-out"),
    work: Work = Path("/tmp/pampa-card-work"),
) -> None:
    """Render the card of a release's pull request, with the two maps, and commit it there (CPU job)."""
    from pampa_corpus import pca
    from pampa_corpus.bucket import Bucket

    pca.render(pr, out, work, Bucket(pca.BUCKET))


@app.command("relevance-pareto")
def relevance_pareto(
    out: Annotated[Path, typer.Option(help="The PNG to write.")] = Path(defaults.PARETO_FIGURE),
) -> None:
    """Draw the relevance benchmark's Pareto frontier from its results on the Hub (laptop-size job)."""
    from pampa_corpus import hub
    from pampa_corpus.build.release import REPO
    from pampa_corpus.publish import figures, pareto

    points = pareto.read_points(hub.download(REPO, pareto.RUNS, hub.revision(REPO)))
    typer.echo(figures.pareto_frontier(points, pareto.frontier(points), out))


@app.command("relevance-card")
def relevance_card_render(
    folder: Annotated[Path, typer.Argument(help="The benchmark folder, with its runs.parquet.")],
) -> None:
    """Write the relevance benchmark's README from its runs.parquet."""
    from pampa_corpus.relevance_benchmark import card as relevance_card

    typer.echo(relevance_card.write(folder))


Model = Annotated[str, typer.Option(help="A model of the translation benchmark (its folder name).")]


@app.command("benchmark-plan")
def benchmark_plan(work: Work = Path("/tmp/pampa-benchmark")) -> None:
    """Check the test sets against the published segments and plan every model's reruns (CPU job)."""
    from pampa_corpus.translation_benchmark import jobs as benchmark

    for model, segments in benchmark.plan(work).items():
        typer.echo(f"{model}: {segments}")


@app.command("benchmark-translate")
def benchmark_translate(
    model: Model,
    work: Work = Path("/tmp/pampa-benchmark"),
    offset: Annotated[int, typer.Option(help="Where in the work list to start (the job id).")] = 0,
    budget_minutes: BudgetMinutes = 50,
    nllb: Annotated[Path | None, typer.Option(help="NLLB converted for CTranslate2.")] = None,
) -> None:
    """Translate one model's work shards on the GPU until none is left or time runs out."""
    from pampa_corpus.translation_benchmark import jobs as benchmark

    typer.echo(f"{benchmark.translate(model, work, offset, budget_minutes * 60, nllb)} shards translated")


@app.command("benchmark-fetch")
def benchmark_fetch(
    prefix: Annotated[str, typer.Argument(help="results (those not yet scored) or scored.")],
    dest: Path,
    model: Annotated[
        list[str] | None, typer.Option(help="Only this model's shards (repeat for several).")
    ] = None,
) -> None:
    """Download shards of the benchmark's bucket into DEST, one path per line."""
    from pampa_corpus.translation_benchmark import jobs as benchmark

    for path in benchmark.fetch(prefix, model or [], dest):
        typer.echo(path)


@app.command("benchmark-put")
def benchmark_put(folder: Path, prefix: Annotated[str, typer.Argument(help="Where in the bucket.")]) -> None:
    """Upload the shards under FOLDER to the benchmark's bucket, at the same relative paths."""
    from pampa_corpus.translation_benchmark import jobs as benchmark

    benchmark.put(folder, prefix)


@app.command("benchmark-assemble")
def benchmark_assemble(
    work: Work = Path("/tmp/pampa-benchmark"),
    out: Out = Path("/tmp/pampa-benchmark-out"),
) -> None:
    """Join kept and new rows, write the card and figure, and propose them to the PAMPA Corpus (CPU job)."""
    from pampa_corpus.translation_benchmark import jobs as benchmark

    typer.echo(benchmark.assemble(work, out))


LabelBucket = Annotated[str, typer.Option(help="Private bucket of one labelling check.")]


@app.command("label-plan")
def label_plan(
    bucket: LabelBucket,
    work: Work = Path("/tmp/pampa-label"),
    sample: Annotated[int, typer.Option(help="Rows to label: half relevant, half not.")] = 48,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
) -> None:
    """Sample corpus rows and upload their tokenized prompts to the bucket (CPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import jobs as labelling

    labelling.plan_corpus(Bucket(bucket), work, sample, seed)


@app.command("label-work")
def label_work(bucket: LabelBucket, work: Work = Path("/tmp/pampa-label")) -> None:
    """Label the sampled texts on this node's GPU and upload the generations (GPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import jobs as labelling

    labelling.work_on_gpu(Bucket(bucket), work)


@app.command("label-report")
def label_report(
    bucket: LabelBucket,
    work: Work = Path("/tmp/pampa-label"),
    at_least: Annotated[
        float | None,
        typer.Option(help="The share of rows that must keep their label, or exit with status 1."),
    ] = None,
) -> None:
    """Compare the sampled rows' decisions with their existing labels."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import jobs as labelling

    found = labelling.report(Bucket(bucket), work)
    typer.echo(json.dumps(found, indent=2))
    if at_least is not None:
        same = marks.share(found["matches"], found["rows"])
        marks.settle([marks.Mark("labels the same as published", same, at_least)])


@app.command("label-remove")
def label_remove(bucket: LabelBucket) -> None:
    """Delete the labelling check's bucket."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import jobs as labelling

    labelling.remove(Bucket(bucket))


@app.command("label-new-plan")
def label_new_plan(pr: PullRequest, work: Work = Path("/tmp/pampa-label-new")) -> None:
    """Queue the texts of a pull request that a model has not labelled yet (CPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import new

    typer.echo(json.dumps(new.plan(pr, work, Bucket(new.BUCKET)), indent=2))


@app.command("label-new-pending")
def label_new_pending(*, try_again: TryAgain = False) -> None:
    """Work items for the launcher (pampa_common.dispatch): the work shards left in the bucket."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import new

    _pending(Bucket(new.BUCKET), new.pending, try_again=try_again)


@app.command("label-new-work")
def label_new_work(
    work: Work = Path("/tmp/pampa-label-new"),
    offset: Annotated[
        int, typer.Option(help="Which model comes first, and where in its shards this job starts.")
    ] = 0,
    budget_minutes: BudgetMinutes = 50,
) -> None:
    """Label work shards on this node's GPU until the time budget runs out (GPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import new

    typer.echo(f"{new.work(work, offset, budget_minutes * 60, Bucket(new.BUCKET))} shards labelled")


@app.command("label-new-fill")
def label_new_fill(pr: PullRequest, work: Work = Path("/tmp/pampa-label-new-fill")) -> None:
    """Commit the labels of the new sentences to the pull request (CPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.label import new

    typer.echo(json.dumps(new.fill(pr, work, Bucket(new.BUCKET)), indent=2))


@app.command("split-new-plan")
def split_new_plan(pr: PullRequest, work: Work = Path("/tmp/pampa-split-new")) -> None:
    """Queue the texts that a pull request has in texts/added, to split into sentences (CPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.grow import splitting

    typer.echo(json.dumps(splitting.plan(pr, work, Bucket(splitting.BUCKET)), indent=2))


@app.command("split-new-pending")
def split_new_pending(*, try_again: TryAgain = False) -> None:
    """Work items for the launcher (pampa_common.dispatch): the texts left to split."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.grow import splitting

    _pending(Bucket(splitting.BUCKET), splitting.pending, try_again=try_again)


@app.command("split-new-work")
def split_new_work(
    work: Work = Path("/tmp/pampa-split-new"),
    offset: Annotated[int, typer.Option(help="Where in the list of shards this job starts.")] = 0,
    budget_minutes: BudgetMinutes = 50,
) -> None:
    """Split work shards on this node's GPU until the time budget runs out (GPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.grow import splitting

    done = splitting.work(work, offset, budget_minutes * 60, Bucket(splitting.BUCKET))
    typer.echo(f"{done} shards split")


@app.command("split-new-fill")
def split_new_fill(
    pr: PullRequest,
    folder: Annotated[Path, typer.Option(help="The folder gained-scan wrote.")],
    work: Work = Path("/tmp/pampa-split-new-fill"),
) -> None:
    """Commit the new sentences to data/ in the pull request (CPU job)."""
    from pampa_corpus.bucket import Bucket
    from pampa_corpus.grow import splitting

    count = splitting.fill(pr, folder, work, Bucket(splitting.BUCKET))
    typer.echo(f"{count:,} sentences added")


def _checked(embed_bucket: str) -> "tuple[Bucket, Bucket]":
    """The buckets of the translation and of the embedding."""
    from pampa_corpus.bucket import Bucket

    return Bucket(), Bucket(embed_bucket)


@app.command("gpu-check-plan")
def gpu_check_plan(
    revision: Annotated[str, typer.Option(help="The published version to compare with, a tag or a commit.")],
    work: Work = Path("/tmp/pampa-gpu-check"),
    sample: Annotated[int, typer.Option(help="Sentences to translate, and texts to embed.")] = 2000,
    seed: Annotated[int, typer.Option(help="Sampling seed.")] = 0,
    bucket: EmbedBucket = defaults.EMBED_BUCKET,
    *,
    broken: Annotated[bool, typer.Option("--broken", help="Add a shard that crashes its jobs.")] = False,
) -> None:
    """Queue published sentences to translate and embed again, in the buckets of both jobs (CPU job)."""
    from pampa_corpus import gpu_check

    gpu_check.plan(_checked(bucket), revision, work, sample, seed, broken=broken)


@app.command("gpu-check-report")
def gpu_check_report(
    work: Work = Path("/tmp/pampa-gpu-check"), bucket: EmbedBucket = defaults.EMBED_BUCKET
) -> None:
    """Compare the new translations and vectors with the published ones; exit 1 if they differ too much."""
    from pampa_corpus import gpu_check

    marks.settle(gpu_check.report(_checked(bucket), work))


@app.command("gpu-check-clear")
def gpu_check_clear(bucket: EmbedBucket = defaults.EMBED_BUCKET) -> None:
    """Delete what the check put in the buckets of both jobs, and only that."""
    from pampa_corpus import gpu_check

    gpu_check.clear(_checked(bucket))


@app.command("repair-benchmark")
def repair_benchmark(
    modes: Annotated[list[str], typer.Option("--mode", help="lfm25, gemma4 or gemma4-direct.")],
    cut_only: Annotated[bool, typer.Option(help="Only the items LFM2.5's benchmark run cut off.")] = False,
    limit: Annotated[int | None, typer.Option(help="Only the first items by hash (speed canary).")] = None,
    max_running_requests: Annotated[
        int, typer.Option(help="Requests at once (speed canary), 0 for SGLang's own.")
    ] = label_config.MAX_RUNNING_REQUESTS,
    draft: Annotated[bool, typer.Option(help="Gemma's multi-token-prediction draft (speed canary).")] = False,
    work: Work = Path("/tmp/pampa-repair-benchmark"),
) -> None:
    """Score each mode on the benchmark's labels, and time it (GPU job)."""
    from pampa_corpus.label import repair

    running = max_running_requests or None
    report = repair.benchmark(modes, work, cut_only=cut_only, limit=limit, running=running, draft=draft)
    typer.echo(json.dumps(report, indent=2))


@app.command("explorer-build")
def explorer_build(
    revision: Annotated[str, typer.Option(help="Tag or commit of the corpus release to explore.")],
    work: Work = Path("/tmp/pampa-explorer"),
    out: Out = Path("space/data"),
    sample: Annotated[int, typer.Option(help="Sentences in the sample.")] = defaults.EXPLORER_SAMPLE,
) -> None:
    """Download a release and write the explorer Space's data: cells, sample, index, manifest (CPU job)."""
    from pampa_corpus import explorer, hub
    from pampa_corpus.build.release import REPO
    from pampa_corpus.label import attach

    commit = hub.revision_of(REPO, revision)
    patterns = [
        "data/*",
        "embeddings/*",
        "embeddings_en/*",
        f"{attach.folder(attach.CURRENT)}/decisions.parquet",
    ]
    hub.snapshot(REPO, commit, work, patterns)
    typer.echo(json.dumps(explorer.build(work, out, commit, sample), indent=1))


@app.command("explorer-publish")
def explorer_publish(
    folder: Annotated[
        Path | None, typer.Option(help="The data written by explorer-build. Without it, only the app goes.")
    ] = None,
    app_dir: Annotated[Path, typer.Option("--app", help="The Space's code.")] = Path("space"),
) -> None:
    """Open a pull request with the explorer's data, if given, on its dataset, and one with the app.

    Prints their URLs. The app reads the data at the commit DATA_REVISION of its app.py. To show new data,
    merge it, set DATA_REVISION to the merged commit, then run this again without --folder.
    """
    from pampa_corpus import explorer

    if folder is not None:
        typer.echo(explorer.publish_data(folder))
    typer.echo(explorer.publish_app(app_dir))
    if folder is not None:
        typer.echo(
            "To show the new data, set DATA_REVISION in space/app.py to the commit of the merged data, "
            "then run explorer-publish without --folder."
        )


@app.command("geofabrik-fetch")
def geofabrik_fetch(
    out: Annotated[Path, typer.Option(help="Directory to download into.")],
    region: Regions = None,
) -> None:
    """Download the Geofabrik extracts the Corpus was built from, each checked against its SHA-256."""
    from pampa_corpus import geofabrik

    for path in geofabrik.fetch(out, region or ()):
        typer.echo(path)


@app.command("geofabrik-index")
def geofabrik_index(
    pbf: Annotated[Path, typer.Option(help="The directory geofabrik-fetch wrote.")],
    manifests: Annotated[
        Path, typer.Option(help="The Corpus's sources/description/manifests/ directory, at tag v4.0.2.")
    ],
    out: Annotated[Path, typer.Option(help="The CSV to write.")] = Path(defaults.EXTRACTS_INDEX),
) -> None:
    """Write the extracts dataset's index: each extract's header, size, SHA-256, polygons (needs osmium)."""
    from pampa_corpus import geofabrik

    index = geofabrik.index(pbf.glob("*.osm.pbf"), manifests)
    save(out, index.write_csv)
    typer.echo(f"{index.height} extracts")


@app.command("geofabrik-count")
def geofabrik_count(
    out: Annotated[Path, typer.Option(help="Directory of the per-extract cell files.")],
    part: Annotated[
        Part,
        typer.Option(parser=parse_part, metavar="K/N", help="Only the extracts whose number is K mod N."),
    ] = ALL,
    work: Work = Path("/tmp/pampa-geofabrik"),
) -> None:
    """Write the H3 cell of every polygon of a share of the Geofabrik extracts (CPU job, needs osmium)."""
    from pampa_corpus import geofabrik

    geofabrik.count_regions(geofabrik.stems(*part), out, work)


@app.command("geofabrik-map")
def geofabrik_map(
    folder: Annotated[Path, typer.Option(help="The directory geofabrik-count wrote.")],
    out: Annotated[Path, typer.Option(help="The PNG to write.")] = Path("polygons_map.png"),
    counts: Annotated[Path, typer.Option(help="The Parquet file of the polygons per cell to write.")] = Path(
        "polygons_per_cell.parquet"
    ),
    expect: Annotated[int | None, typer.Option(help="Stop unless there are this many polygons.")] = None,
    publish: Annotated[bool, typer.Option(help="Open a pull request with both on the extracts.")] = False,
) -> None:
    """Count the polygons of every Geofabrik extract per H3 cell, each OSM object once, and draw them."""
    from pampa_corpus import geofabrik, hub

    polygons = geofabrik.write_counts(folder, counts)
    typer.echo(f"{polygons:,} polygons")
    if expect not in (None, polygons):
        raise SystemExit(f"FAIL: {expect:,} polygons expected")
    geofabrik.draw(counts, out)
    if publish:
        files = {geofabrik.MAP: out, geofabrik.COUNTS: counts}
        typer.echo(hub.publish_files(geofabrik.EXTRACTS, files, "Map and counts of the polygons per H3 cell"))


@app.command("extract")
def extract_polygons(
    source: Annotated[defaults.Source, typer.Option(help="The upstream dataset whose selection to apply.")],
    pbf: Annotated[Path, typer.Argument(help="A Geofabrik extract (.osm.pbf).")],
    out: Annotated[Path, typer.Argument(help="The Parquet file of the kept polygons.")],
) -> None:
    """Write the polygons of an extract that one upstream dataset kept (needs osmium)."""
    from pampa_corpus import extract

    typer.echo(f"{extract.extract(pbf, source, out):,} {source} polygons")


@app.command("extract-compare")
def extract_compare(
    pbf: Annotated[Path, typer.Argument(help="A Geofabrik extract (.osm.pbf).")],
) -> None:
    """Count the polygons that the shared rule gains and loses in an extract, per source (needs osmium)."""
    from pampa_corpus import extract

    for source, published, shared, gained, lost in extract.compare(pbf):
        typer.echo(
            f"{source}: {published:,} published, {shared:,} with the shared rule, "
            f"{gained:,} gained, {lost:,} lost"
        )


@app.command("gained-scan")
def gained_scan(
    out: Annotated[Path, typer.Option(help="Folder of the tables of each extract.")],
    part: Annotated[
        Part,
        typer.Option(parser=parse_part, metavar="K/N", help="Only the extracts whose number is K mod N."),
    ] = ALL,
    work: Work = Path("/tmp/pampa-gained"),
) -> None:
    """List the places that the shared rule adds in every extract, and what their tags name (needs osmium)."""
    from pampa_corpus import geofabrik
    from pampa_corpus.grow import gained

    gained.scan(geofabrik.stems(*part), out, work)


@app.command("gained-list")
def gained_list(
    folder: Annotated[Path, typer.Option(help="The folder gained-scan wrote.")],
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the Corpus to compare with.")],
    out: Annotated[Path, typer.Option(help="Folder of the lists to write.")],
    work: Work = Path("/tmp/pampa-gained"),
) -> None:
    """List the pages and articles that the new places name and a release does not have."""
    from pampa_corpus.grow import listed

    for what, count in listed.write(folder, revision, out, work).items():
        typer.echo(f"{count:,} {what}")


@app.command("gained-read")
def gained_read(
    folder: Annotated[Path, typer.Option(help="The folder gained-list wrote. What is read goes beside.")],
    sample: Annotated[
        int | None, typer.Option(min=1, help="Read only the texts of this many places, for a trial.")
    ] = None,
    budget_minutes: Annotated[
        float, typer.Option(help="Start no new file after this many minutes. One takes up to 20.")
    ] = 100,
) -> None:
    """Read the pages and articles of the new places, at the pace that Wikimedia allows. No upload."""
    from pampa_corpus.grow import reading

    reading.read(folder, sample=sample, budget_minutes=budget_minutes)


@app.command("gained-texts")
def gained_texts(
    folder: Annotated[Path, typer.Option(help="The folder gained-list wrote, once gained-read is done.")],
    out: Annotated[Path, typer.Option(help="Folder of the tables, as the Hub has them.")],
) -> None:
    """Write what was read as the tables of texts/added, checked against the lists. No upload."""
    from pampa_corpus.grow import fetched

    for what, count in fetched.write(folder, out).items():
        typer.echo(f"{count:,} {what}")


@app.command("text-lengths")
def text_lengths(
    revision: Annotated[
        str, typer.Option(help="Tag, commit or refs/pr/N of the Corpus whose texts/ to read.")
    ],
    out: Annotated[Path, typer.Option(help="The JSON file to write.")] = Path("text-lengths.json"),
    work: Work = Path("/tmp/pampa-text-lengths"),
) -> None:
    """Length of each source's text at the language-identification stage, from texts/."""
    from pampa_corpus import lengths

    typer.echo(f"wrote {lengths.main(revision, out, work)}")


@app.command("rebuild")
def rebuild_cmd(
    pr: PullRequest,
    work: Work = Path("/tmp/pampa-rebuild"),
    workers: Workers = 8,
) -> None:
    """Build data/, polygons/ and texts/osm/ from the extracts and texts/, in the pull request."""
    from pampa_corpus import rebuild

    report = rebuild.run(pr, work, workers)
    typer.echo(json.dumps(report, indent=2, default=str))


@app.command("rebuild-check")
def rebuild_check_cmd(
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the dataset to compare with.")],
    region: Annotated[
        list[str] | None, typer.Option(help="Rebuild only this region, such as andorra (repeatable).")
    ] = None,
    neighbour: Annotated[
        list[str] | None, typer.Option(help="A region whose extract overlaps it, read too (repeatable).")
    ] = None,
    carried: Annotated[
        int, typer.Option(help="Texts known to have no polygon in the extracts (80 in the whole Corpus).")
    ] = 0,
    work: Work = Path("/tmp/pampa-rebuild-check"),
    workers: Workers = 4,
) -> None:
    """Rebuild a region, or the whole Corpus, from its raw inputs and compare it with a release. No upload."""
    from pampa_corpus import rebuild_check

    failed = rebuild_check.check(
        revision, work, workers, regions=region or [], neighbours=neighbour or [], carried=carried
    )
    if failed:
        raise typer.Exit(1)


@app.command("grow")
def grow_corpus(
    region: Annotated[str, typer.Option(help="The region whose new texts are added, such as andorra.")],
    revision: Annotated[
        str, typer.Option(help="Tag, commit or refs/pr/N of the dataset to add to.")
    ] = "main",
    pbf: Annotated[
        Path | None,
        typer.Option(exists=True, help="A newer extract of the region. Default: the one of the releases."),
    ] = None,
    lost: Annotated[
        bool,
        typer.Option("--lost", help="Also read the pages that the release could not, or an archive's copy."),
    ] = False,
    work: Work = Path("/tmp/pampa-grow"),
    *,
    propose: Annotated[
        bool, typer.Option("--propose", help="Open a draft pull request of the dataset with the files.")
    ] = False,
) -> None:
    """Read the web pages and articles of a region that a release does not have, and add them.

    Nothing is uploaded without --propose.
    """
    from pampa_corpus.grow import run

    if propose:
        run.refuse(revision, lost=lost)
    files = run.grow(revision, region, pbf, work, lost=lost)
    for path in files:
        typer.echo(path)
    if propose and files:
        number = run.propose(files, work, revision, region)
        typer.echo(f"Draft pull request {number}. The jobs that it needs, in order:")
        typer.echo(f"make next-steps DATASET=corpus REVISION=refs/pr/{number}")


@app.command("read-lost")
def read_lost(
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the dataset.")] = "main",
    work: Work = Path("/tmp/pampa-grow"),
) -> None:
    """Read the pages of all regions that a release could not, or an archive's copy. Days, no upload."""
    from pampa_corpus.grow import run

    typer.echo(f"{run.read_lost(revision, work):,} pages have a text now, in {work}")


@app.command("grow-check")
def grow_check(
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the dataset to compare with.")],
    region: Annotated[str, typer.Option(help="The region whose texts are split again, such as andorra.")],
    at_least: Annotated[
        float, typer.Option(min=0, max=1, help="Fail when a smaller share of the sentences is the same.")
    ] = 0.999,
    work: Work = Path("/tmp/pampa-grow-check"),
) -> None:
    """Split the stored texts of a region again, add documents again, compare with a release. No upload."""
    from pampa_corpus.grow import check

    marks.settle(check.check(revision, work, region, at_least))


@app.command("check-translations")
def check_translations(
    folder: Annotated[Path, typer.Option(help="A local copy of the release, with the whole of data/.")],
    workers: Workers = 4,
) -> None:
    """Flag the translations of data/ that change a fact or are invented (16 GB of memory, 6 GB of disk)."""
    import tempfile

    from pampa_corpus.label import attach
    from pampa_corpus.translate import recheck

    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        changed = recheck.check(attach.data_files(folder), Path(scratch), workers)
    typer.echo(f"{changed} files changed")


@app.command("label-columns")
def label_columns(
    folder: Annotated[Path, typer.Option(help="A local copy of the release, with data/ and labels/.")],
) -> None:
    """Write each model's label beside every sentence of data/, from labels/ (9 GB of memory)."""
    import tempfile

    from pampa_corpus.label import attach

    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        typer.echo(f"{len(attach.label_columns(folder, Path(scratch)))} files written")


@app.command("text-issues")
def text_issues(
    folder: Annotated[Path, typer.Option(help="A local copy of the release, with data/ and texts/website/.")],
) -> None:
    """Say beside every sentence of data/ why it is probably not about its place, if a reason is known."""
    from pampa_corpus import issues

    typer.echo(f"{len(issues.issue_column(folder))} files written")


@app.command("crosscheck")
def crosscheck_release(
    folder: Annotated[Path, typer.Option(help="Where to download the release, or where it already is.")],
    revision: Annotated[str, typer.Option(help="Tag, commit or refs/pr/N of the dataset.")] = "main",
    embeddings: Annotated[bool, typer.Option("--embeddings", help="Check the vectors too (54 GB).")] = False,
) -> None:
    """Check that a release's tables agree with each other and with its card (16 GB of memory)."""
    from pampa_common import crosscheck as common_crosscheck

    from pampa_corpus import crosscheck, hub
    from pampa_corpus.build.release import REPO

    commit = hub.revision_of(REPO, revision)
    common_crosscheck.crosscheck(
        folder,
        crosscheck.CHECKS,
        lambda patterns: hub.snapshot(REPO, commit, folder, patterns),
        embeddings=embeddings,
    )


def main() -> None:
    """Run the command line: ``pampa-corpus <command> [options]``."""
    failures.run(app, "pampa-corpus")
