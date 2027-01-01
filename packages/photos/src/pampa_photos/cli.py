"""The command line of the pipeline: `pampa-photos <command> [options]`.

A step that writes to the Hub opens a pull request on the dataset, or adds to the one that `--pr` names, which
it then reads instead of main. The options that many commands share (`--pr`, `--work`, `--inputs`) can also be
given once for all by an environment variable, which `--help` names.

`pampa-photos --help` lists the commands in the order of the pipeline (docs/pipeline.md), and
`pampa-photos <command> --help` shows the options of one. `python -m pampa_photos` is the same
command line.

Each command imports its step only when it runs, so a job needs only the libraries of its own steps: the GPU
steps' torch, transformers and vLLM, the maps' matplotlib. For the same reason `--help` is fast: a test checks
that it loads none of them.

Exit status:

- 0: the step finished.
- 1: the step failed, for the reason it prints (`--details` before the command shows all of it), or `verify`
  found a problem.
- 2: a usage error: an unknown command or option, or a bad value.
- 3: `dispatch` spent its time budget, and the next launcher job takes over.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, cast

import typer
from pampa_common import failures
from pampa_common.cli import Part, one_of, parse_part
from pampa_common.dispatch.guard import ends_at_once

from pampa_photos import layout
from pampa_photos.cli_options import INPUTS, PULL_REQUEST, REQUESTS_PER_SECOND, TOKEN_FILE, WORK, reads
from pampa_photos.config import work_root
from pampa_photos.g5k.models import CAPTIONERS, MAX_NEW_TOKENS, PROFILES, PROMPT_VERSION, PROMPT_VERSIONS
from pampa_photos.layout import ALL_SOURCES, LANDSCAPE, READ_WORKERS, REPO, SOURCES

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,  # job logs keep the plain traceback
    rich_markup_mode=None,
)
mosaic = typer.Typer(help="Mosaics of the landscape score bands, for the card.", no_args_is_help=True)
app.add_typer(mosaic, name="landscape-mosaic")


@app.callback()
def options(
    *, details: Annotated[bool, typer.Option("--details", help=failures.DETAILS_HELP)] = False
) -> None:
    """Recover the PAMPA Photos and publish them on the Hub, one step per command."""
    failures.DETAILS.set(details)


# The explorer's steps and Hub repositories, named here so that `--help` needs none of its libraries; a test
# keeps them equal to pampa_photos.publish.explorer's.
EXPLORER_STEPS = ("counts", "means", "plan", "thumbs", "captions", "assemble", "publish", "all")
EXPLORER_SPACE = "NoeFlandre/PAMPA-Photos-Explorer"
EXPLORER_SAMPLE_REPO = REPO


def _choice(choices: tuple[str, ...], help_text: str | None = None) -> typer.models.OptionInfo:
    option = typer.Option(parser=one_of(choices), metavar="|".join(choices), help=help_text)
    return cast("typer.models.OptionInfo", option)  # pragma: no mutate (types only)


SourceOption = Annotated[str, _choice(ALL_SOURCES, "the platform")]
OneSource = Annotated[str | None, _choice(ALL_SOURCES, "the platform")]
PartOption = Annotated[
    Part, typer.Option(parser=parse_part, metavar="K/N", help="only the shards whose number is K mod N")
]
BudgetOption = Annotated[float | None, typer.Option(help="no new shard after this many minutes")]
CaptionModel = Annotated[str, _choice(layout.CAPTION_MODELS, "the captions")]
SiteWork = Annotated[Path, typer.Option("--work", help="the work folder of the site")]
Job = Annotated[str, typer.Option(help="the OAR job id of this worker")]
NO_PART = Part(0, 1)


@app.command("open-pr")
def open_pr(title: Annotated[str, typer.Argument(help="what the pull request brings")]) -> None:
    """Open an empty pull request on the dataset and print its name, for jobs to share with `--pr`."""
    from pampa_photos import hub

    typer.echo(hub.open_pull_request(title))


# --- Sources and photos, in the order of the pipeline ---------------------------------------------------


@app.command()
@reads(INPUTS, WORK)
def manifest() -> None:
    """Every photo with a public https link."""
    from pampa_photos.fetch import manifest as step

    step.main()


@app.command()
@reads(WORK)
def landscape() -> None:
    """The iNaturalist landscape subset."""
    from pampa_photos.fetch import landscape as step

    step.main()


@app.command()
@reads(WORK, PULL_REQUEST)
def fetch(
    source: Annotated[str, _choice(SOURCES, "the platform")],
    workers: Annotated[int, typer.Option(help="downloads at once")] = 8,
) -> None:
    """Download the photos of one source as Parquet shards."""
    from pampa_photos.fetch import photos as step

    step.main(source=source, workers=workers)


@app.command("mapillary-fetch")
@reads(INPUTS, WORK, PULL_REQUEST, TOKEN_FILE)
def mapillary_fetch(limit: Annotated[int, typer.Option(help="photos to ask for in this run")] = 2000) -> None:
    """Capped fetch of the mapillary:// photos (Graph API)."""
    from pampa_photos.fetch import mapillary_fetch as step

    step.main(limit=limit)


@app.command()
@reads(WORK, PULL_REQUEST)
def cap(out: Annotated[Path | None, typer.Option(help="default: cap/ in the work folder")] = None) -> None:
    """Photos above the cap of 1,000 per H3 cell, selected with a fixed seed (no change on the Hub)."""
    from pampa_photos.curate import cap as step

    step.main(out=out or work_root() / "cap")


@app.command("rewrite-cap")
@reads(WORK, PULL_REQUEST)
def rewrite_cap(
    part: PartOption = NO_PART,
    only_index: Annotated[bool, typer.Option(help="rewrite the index parts and the flags only")] = False,
) -> None:
    """Remove the photos above the cap from the shards, the index and the flags."""
    from pampa_photos.curate import rewrite as step

    step.main(part=part, only_index=only_index)


@app.command()
@reads(WORK, PULL_REQUEST)
def private(
    part: PartOption = NO_PART,
    check: Annotated[
        bool, typer.Option(help="compare the public files with the private repo (no change)")
    ] = False,
) -> None:
    """Move the images whose license does not allow sharing them to the private repo."""
    from pampa_photos.curate import private as step

    step.main(part=part, check_only=check)


@app.command()
@reads(WORK, PULL_REQUEST)
def shape() -> None:
    """The 360° check of the stored images: writes `is_360` to the flags table."""
    from pampa_photos.curate import shape as step

    step.main()


@app.command()
@reads(WORK, PULL_REQUEST)
def location() -> None:
    """Location artifacts of the stored photos (index and captions): writes them to the flags table."""
    from pampa_photos.curate import shape as step

    step.locate()


@app.command()
@reads(WORK, PULL_REQUEST)
def polygons() -> None:
    """The Corpus polygons that each stored photo was taken in: writes the polygons table."""
    from pampa_photos.curate import polygons as step

    step.main()


# --- Embeddings and scores ------------------------------------------------------------------------------


@app.command()
@reads(WORK, PULL_REQUEST)
def embed(
    source: Annotated[str, _choice(tuple(s for s in ALL_SOURCES if s != LANDSCAPE), "the platform")],
    part: PartOption = NO_PART,
    budget_minutes: BudgetOption = None,
    reverse: Annotated[bool, typer.Option(help="take the shards from the last one back")] = False,
) -> None:
    """SigLIP2 embeddings of the stored photos (GPU if any)."""
    from pampa_photos.embed import images as step
    from pampa_photos.shards import Share

    step.main(source=source, share=Share(part, budget_minutes, reverse))


@app.command("landscape-embeddings")
@reads(WORK, PULL_REQUEST)
def landscape_embeddings() -> None:
    """Copy the embeddings of the landscape subset."""
    from pampa_photos.embed import landscape_embeddings as step

    step.main()


@app.command("landscape-score")
@reads(WORK, PULL_REQUEST)
def landscape_score(
    source: OneSource = None,
    thresholds: Annotated[bool, typer.Option(help="give every source its quantile thresholds")] = False,
    calibrate: Annotated[bool, typer.Option(help="fit the calibration of the negatives")] = False,
) -> None:
    """Landscape score of the embedded photos: one score file per platform."""
    from pampa_photos.embed import landscape_score as step

    step.main(source=source, thresholds=thresholds, calibrate=calibrate)


@mosaic.command("preview")
@reads(WORK, PULL_REQUEST)
def mosaic_preview(
    out: Annotated[Path | None, typer.Option(help="default: preview/ in the work folder")] = None,
) -> None:
    """Quantile rows of the mosaic, written to --out."""
    from pampa_photos.publish import landscape_mosaic as step

    step.preview_main(out=out or work_root() / "preview")


@mosaic.command("publish")
@reads(WORK, PULL_REQUEST)
def mosaic_publish(source: OneSource = None) -> None:
    """The mosaics of the thresholds, uploaded to the dataset."""
    from pampa_photos.publish import landscape_mosaic as step

    step.publish_main(source=source)


# --- Captions -------------------------------------------------------------------------------------------


@app.command()
@reads(PULL_REQUEST)
def caption(
    work: SiteWork,
    job: Job,
    model_dir: Annotated[Path, typer.Option(help="local model files (the weights are deleted once loaded)")],
    gpu_memory_gb: Annotated[float, typer.Option(help="memory of the GPU, sizes vLLM")],
    budget_minutes: Annotated[float, typer.Option(help="claim no shard after this")],
    model: Annotated[str, _choice(CAPTIONERS, "the captioner")] = "gemma",
    prompt_version: Annotated[str, _choice(PROMPT_VERSIONS, "the prompt")] = PROMPT_VERSION,
    max_new_tokens: Annotated[int, typer.Option(help="token budget of the first try")] = MAX_NEW_TOKENS,
    code_commit: Annotated[str, typer.Option(help="commit of the code, recorded per row")] = "unknown",
) -> None:
    """Caption worker: the shards of the site queue (GPU, vLLM)."""
    from pampa_photos.caption import worker as step

    with ends_at_once():
        options = step.Options(
            work_dir=work,
            job=job,
            model_dir=model_dir,
            gpu_memory_gb=gpu_memory_gb,
            budget_minutes=budget_minutes,
            model=model,
            prompt_version=prompt_version,
            max_new_tokens=max_new_tokens,
            code_commit=code_commit,
        )
        step.main(options=options)


@app.command()
@reads(PULL_REQUEST)
def dispatch(
    site: Annotated[str, typer.Option(help="the site this launcher runs on")],
    budget_minutes: Annotated[float, typer.Option(help="stop after this many minutes")],
    work: Annotated[Path, typer.Option(help="local folder for the collected captions")],
    code_commit: Annotated[str, typer.Option(envvar="CODE_COMMIT", help="commit of the code")],
    model: Annotated[str, _choice(tuple(PROFILES), "the captioner")] = "lfm",
    poll_seconds: Annotated[float, typer.Option(help="seconds between two cycles")] = 60.0,
    code_dir: Annotated[Path | None, typer.Option(help="the code checkout (default: ~/pampa)")] = None,
    trial: Annotated[
        str,
        typer.Option(help="only these shards, published or not, their captions kept in ~/pampa-work/trial"),
    ] = "",
) -> None:
    """Keep caption workers running on Grid'5000 until done (exit 3: budget spent)."""
    from pampa_photos.g5k import dispatch as step

    home = Path.home()
    options = step.Options(
        site=site,
        budget_minutes=budget_minutes,
        stage=work,
        model=model,
        poll_seconds=poll_seconds,
        code_dir=code_dir or home / step.CODE,
        home=home,
        code_commit=code_commit,
        trial=trial,
    )
    raise typer.Exit(step.main(options=options))


@app.command("caption-embed")
@reads(WORK, PULL_REQUEST)
def caption_embed(
    source: SourceOption,
    model: CaptionModel = layout.GEMMA,
    part: PartOption = NO_PART,
    budget_minutes: BudgetOption = None,
) -> None:
    """Harrier embeddings of the captions (GPU if any)."""
    from pampa_photos.caption import caption_embed as step
    from pampa_photos.shards import Share

    step.main(source=source, model=model, share=Share(part, budget_minutes))


@app.command("caption-embed-queue")
@reads(PULL_REQUEST)
def caption_embed_queue(
    work: SiteWork,
    job: Job,
    model: CaptionModel,
    model_dir: Annotated[Path, typer.Option(help="local copy of the embedding model")],
    budget_minutes: Annotated[float, typer.Option(help="claim no shard after this")],
) -> None:
    """Harrier embeddings of the caption shards of a site queue (GPU)."""
    from pampa_photos.caption import caption_embed as step

    with ends_at_once():
        step.queue_main(
            work_dir=work, job=job, model=model, model_dir=model_dir, budget_minutes=budget_minutes
        )


@app.command("caption-check")
def caption_check(
    item: Annotated[str, typer.Argument(help="the item of the queue: <source>/<shard or pack>")],
    folder: Annotated[Path, typer.Option(help="the outbox of the site: ~/pampa-work/outbox")],
    model: Annotated[str, _choice(tuple(PROFILES), "the worker's model")] = "gemma",
    revision: Annotated[str, typer.Option(help="tag or commit of the dataset to compare with")] = "main",
) -> None:
    """A worker's captions or embeddings against the published ones (exit 1 when they are too far)."""
    from pampa_photos.caption import caption_check as step
    from pampa_photos.hub import Revision

    step.main(results=folder, model=model, item=item, revision=Revision(revision))


@app.command("caption-similarity")
@reads(WORK, PULL_REQUEST)
def caption_similarity() -> None:
    """Cosine of each photo's Gemma and LFM caption embeddings: writes it to the flags table."""
    from pampa_photos.curate import shape as step

    step.compare_captions()


@app.command("caption-agreement")
@reads(WORK, PULL_REQUEST)
def caption_agreement() -> None:
    """Caption similarity against random pairs: the card's numbers and figures, written into dataset/."""
    from pampa_photos.publish import caption_agreement as step

    step.main()


@app.command("caption-counts")
@reads(WORK, PULL_REQUEST)
def caption_counts() -> None:
    """The captioned photos per H3 cell, all platforms pooled: the card's density map, into dataset/."""
    from pampa_photos.publish import caption_counts as step

    step.main()


@app.command("caption-pca")
@reads(WORK, PULL_REQUEST)
def caption_pca(source: SourceOption, model: CaptionModel = layout.GEMMA) -> None:
    """PCA maps of the caption embeddings, per platform."""
    from pampa_photos.publish import caption_pca as step

    step.main(source=source, model=model)


# --- Index, card, checks and the explorer ---------------------------------------------------------------


@app.command()
@reads(INPUTS, WORK, PULL_REQUEST)
def index() -> None:
    """Status of every photo of the source table."""
    from pampa_photos.fetch import index as step

    step.main()


@app.command()
@reads(WORK, PULL_REQUEST)
def maps(source: OneSource = None) -> None:
    """The maps of each subset (or of one with --source)."""
    from pampa_photos.publish import maps as step

    step.main(source=source)


@app.command()
@reads(WORK, PULL_REQUEST)
def card(
    publish: Annotated[bool, typer.Option(help="send the card, or only write dataset/README.md")] = True,
) -> None:
    """The dataset card, with statistics from the index."""
    from pampa_photos.publish import card as step

    step.main(publish=publish)


@app.command()
@reads(PULL_REQUEST)
def verify() -> None:
    """File sizes and duplicate photos on the Hub (exit 1 on a problem)."""
    from pampa_photos.publish import verify as step

    step.main()


@app.command()
@reads(WORK)
def crosscheck(
    folder: Annotated[
        Path | None,
        typer.Option(help="where the release is, or goes (default: crosscheck/ in PHOTOS_WORK)"),
    ] = None,
    revision: Annotated[str, typer.Option(help="tag, commit or refs/pr/N of the dataset")] = "main",
    embeddings: Annotated[
        bool, typer.Option("--embeddings", help="check the vectors too (tens of GB)")
    ] = False,
) -> None:
    """Whether the tables, the borders and the card agree with each other (exit 1 on a problem)."""
    from pampa_photos.publish import crosscheck as step

    step.main(folder or work_root() / "crosscheck", revision, embeddings=embeddings)


@app.command("rebuild-check")
@reads(WORK)
def rebuild_check(
    region: Annotated[str, typer.Option(help="the region whose Corpus polygons are looked up again")],
    revision: Annotated[str, typer.Option(help="tag, commit or refs/pr/N of the dataset")] = "main",
) -> None:
    """Make the published columns of a few photos again and compare them (exit 1 on a difference)."""
    from pampa_photos.publish import rebuild_check as step

    if step.check(revision, work_root() / "rebuild-check", ALL_SOURCES, region):
        raise typer.Exit(1)


@app.command()
@reads(WORK, PULL_REQUEST, REQUESTS_PER_SECOND)
def explorer(
    step_name: Annotated[
        str, typer.Argument(parser=one_of(EXPLORER_STEPS), metavar="|".join(EXPLORER_STEPS))
    ],
    revision: Annotated[str, typer.Option(help="commit of the dataset to read")],
    out: Annotated[
        Path | None, typer.Option(help="work folder of the steps (default: explorer/ in the work folder)")
    ] = None,
    part: PartOption = NO_PART,
    workers: Annotated[int, typer.Option(help="files read at once")] = READ_WORKERS,
    processes: Annotated[int, typer.Option(help="all: thumbnail processes at once")] = 8,
    space: Annotated[str, typer.Option(help="publish: the Space to update")] = EXPLORER_SPACE,
    sample_repo: Annotated[
        str, typer.Option(help="publish: the dataset repo of the sample")
    ] = EXPLORER_SAMPLE_REPO,
    code_only: Annotated[bool, typer.Option(help="publish: send the code, not the sample")] = False,
    publish: Annotated[bool, typer.Option(help="all: open the pull requests at the end")] = True,
) -> None:
    """The sample of the explorer Space: one STEP, or all of them."""
    from pampa_photos.hub import Revision
    from pampa_photos.publish import explorer as step

    options = step.Options(
        revision=Revision(revision),
        out=out or work_root() / "explorer",
        part=part,
        workers=workers,
        parts=processes,
        space=space,
        sample_repo=sample_repo,
        code_only=code_only,
        publish=publish,
    )
    step.main(step=step_name, options=options)


def main() -> None:
    """Run the command line: `pampa-photos <command> [options]`."""
    failures.run(app, "pampa-photos")
