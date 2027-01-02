"""The photo commands, from the source table to the explorer, each on what the one before wrote."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import photo_world
import polars as pl
import pytest
from fake_hub import httpx2
from offline import TESTLAND
from pampa_common import countries, hub, worldmap
from pampa_common.dispatch.worksite import WorkSite
from pampa_common.hub import CommitOperationAdd
from pampa_common.retry import Pacer
from photos import parquet
from rehearsal.cluster import TOKEN
from rehearsal.in_process import gpu_libraries, runner, serve, stand_in

from pampa_photos import layout
from pampa_photos.caption import worker
from pampa_photos.cli import app
from pampa_photos.curate import cap
from pampa_photos.fetch import links, mapillary_fetch
from pampa_photos.hub import PRIVATE_REPO, REPO
from pampa_photos.layout import EXTRA_SOURCES, LANDSCAPE
from pampa_photos.publish import explorer

PACKAGE = Path(__file__).resolve().parents[2]
PULL = "refs/pr/1"
STORED = ("flickr", "mapillary", LANDSCAPE, *EXTRA_SOURCES)
# The commands that need not say where they are (`runner`).
QUICK = {
    "open-pr",
    "caption",
    "caption-embed-queue",
}
run = runner(app, QUICK)


class _Session:
    """The client's HTTP session, for the one step that asks for whole files itself."""

    def __init__(self, fake) -> None:
        self.fake = fake

    def request(self, method: str, url: str, **_: object) -> httpx2.Response:
        """Answer the download of one file at a revision."""
        revision, path = httpx2.URL(url).path.partition("/resolve/")[2].split("/", 1)
        content = self.fake.read(REPO, path, revision)
        return httpx2.Response(200, content=content, request=httpx2.Request(method, url))


def prepare(folder: Path, monkeypatch: pytest.MonkeyPatch):
    """Everything the commands reach, kept in `folder`: the Hub, other sites, the inputs and the checkout."""
    fake = stand_in(folder / "hugging-face", monkeypatch)
    photo_world.sites(serve(monkeypatch), monkeypatch, folder / "sites")
    token = folder / "mapillary"
    token.write_text(photo_world.TOKEN)
    for name, value in {
        "PHOTOS_INPUTS": folder / "inputs",
        "PHOTOS_WORK": folder / "work",
        "MLY_TOKEN_FILE": token,
        "HF_TOKEN": TOKEN,
    }.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.chdir(folder / "checkout")
    monkeypatch.setattr(countries, "natural_earth", lambda: TESTLAND)
    monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: [])
    monkeypatch.setattr(explorer, "_PACER", Pacer(1e9))
    monkeypatch.setattr(hub, "get_session", lambda: _Session(fake))
    monkeypatch.setattr(mapillary_fetch, "REQUESTS_PER_SECOND", 1e9)
    monkeypatch.setattr(worker, "IDLE_S", 0)
    return fake


def make(folder: Path, fake) -> None:
    """Run the pipeline on one pull request, in the order of docs/pipeline.md, and merge it."""
    fetch_photos()
    score_photos()
    write_captions(folder, fake)
    fake.merge(REPO, 1)


def fetch_photos() -> None:
    """The photos and their index."""
    run("manifest")
    run("landscape")
    for source in ("flickr", "mapillary", LANDSCAPE):
        run("fetch", "--source", source)
    run("mapillary-fetch", "--limit", 10)
    run("index")


def score_photos() -> None:
    """The photo embeddings and the landscape scores."""
    for source in ("flickr", "mapillary", *EXTRA_SOURCES):
        run("embed", "--source", source)
    run("landscape-embeddings")
    run("landscape-score", "--calibrate")
    run("landscape-score")
    run("landscape-score", "--thresholds")


def write_captions(folder: Path, fake) -> None:
    """Both models' captions and their embeddings, some by the workers of a site, some without a site."""
    photos = under(fake, "data/")
    for model, name in (("gemma", layout.GEMMA), ("lfm", layout.LFM)):
        command = ("caption", "--gpu-memory-gb", 24, "--model", model)
        work_queue(folder / model, fake, photos, f"captions/{name}", *command)
    for source in STORED:
        run("caption-embed", "--source", source)
    items = under(fake, f"captions/{layout.LFM}/")
    command = ("caption-embed-queue", "--model", layout.LFM)
    work_queue(folder / "embed", fake, items, f"caption_embeddings/{layout.LFM}", *command)


def under(fake, folder: str) -> list[str]:
    """The files of a folder of the pipeline's pull request, named from that folder."""
    return [path.removeprefix(folder) for path in fake.files(REPO, PULL) if path.startswith(folder)]


def work_queue(folder: Path, fake, items: list[str], out: str, *command: object) -> None:
    """Run a GPU worker on a site's queue, then publish what it left, as the launcher does."""
    site = work(folder, items, *command)
    adds = [CommitOperationAdd(f"{out}/{item}", str(site.outbox_file(item))) for item in items]
    fake.commit(REPO, "dataset", PULL, adds, "Captions")


def work(folder: Path, items: list[str], *command: object) -> WorkSite:
    """Run a GPU worker on a site's queue."""
    site = WorkSite(folder)
    site.enqueue(items)
    model = folder / "model"
    model.mkdir()
    (model / "config.json").touch()
    (model / "weights.safetensors").touch()
    run(*command, "--work", folder, "--job", 7, "--model-dir", model, "--budget-minutes", 5)
    return site


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """The folder where the commands made the whole dataset."""
    folder = tmp_path_factory.mktemp("pipeline")
    photo_world.inputs(folder / "inputs")
    shutil.copytree(PACKAGE / "dataset", folder / "checkout" / "dataset")
    shutil.copytree(PACKAGE / "space", folder / "checkout" / "space", ignore=shutil.ignore_patterns(".venv"))
    with pytest.MonkeyPatch.context() as monkeypatch, gpu_libraries(monkeypatch):
        fake = prepare(folder, monkeypatch)
        photo_world.publish(fake, PRIVATE_REPO)
        assert run("open-pr", "The photos") == f"{PULL}\n"
        monkeypatch.setenv("PHOTOS_PR", PULL)
        make(folder, fake)
    return folder


@pytest.fixture
def dataset(pipeline, tmp_path, monkeypatch):
    """A Hub of its own for a test, where the pipeline's dataset is on main."""
    for part in ("hugging-face", "checkout", "work"):
        shutil.copytree(pipeline / part, tmp_path / part)
    return prepare(tmp_path, monkeypatch)


def read(fake, folder: str, revision: str | None = None) -> pl.DataFrame:
    """Every file of a table of the dataset."""
    paths = [path for path in sorted(fake.files(REPO, revision)) if path.startswith(f"{folder}/")]
    frames = [pl.read_parquet(fake.read(REPO, path, revision)) for path in paths]
    return pl.concat(frames, how="diagonal_relaxed")


def added(fake) -> set[str]:
    """The files that the last pull request adds, changes or deletes."""
    before, after = fake.files(REPO), fake.files(REPO, fake.pull_requests(REPO)[-1])
    return {path for path in {*before, *after} if before.get(path) != after.get(path)}


def test_every_photo_is_indexed_with_what_became_of_it(dataset):
    index = read(dataset, "index")
    assert index.height == photo_world.source_table().height + len(photo_world.INATURALIST) + 1
    gone = index.filter(pl.col("status") != "ok")
    assert dict(zip(gone["photo_id"], gone["status"], strict=True)) == {"f0": "http_404", "gone": "http_404"}


def test_someone_else_fetches_the_photos_again_from_the_published_index(dataset, tmp_path, monkeypatch):
    """With no private table and no photo stored yet, only the index of the published dataset."""
    published = read(dataset, "index")
    index = {path: dataset.read(REPO, path) for path in dataset.files(REPO) if path.startswith("index/")}
    fresh = tmp_path / "someone-else"
    (fresh / "checkout").mkdir(parents=True)
    fake = prepare(fresh, monkeypatch)
    monkeypatch.delenv("PHOTOS_INPUTS")
    commons = published.filter(platform=links.WIKIMEDIA).select("photo_id", "url")
    monkeypatch.setattr(links, "wikimedia_links", lambda: commons)
    fake.publish(REPO, index)
    monkeypatch.setenv("PHOTOS_PR", run("open-pr", "The photos again").strip())
    run("manifest")
    for source in ("flickr", LANDSCAPE):
        run("fetch", "--source", source)
    run("mapillary-fetch", "--limit", 100)
    run("index")
    again = read(fake, "index", PULL)
    key = ["platform", "photo_id", "url", "lat", "lon", "captured_at", "license", "country", "continent"]
    assert again.select(key).equals(published.select(key))
    fetched = pl.col("platform").is_in(["flickr", "mapillary", LANDSCAPE])
    assert again.filter(fetched)["status"].equals(published.filter(fetched)["status"])


def test_every_stored_photo_has_its_vector_score_and_captions(dataset):
    stored = read(dataset, "index").filter(status="ok")["photo_id"].len()
    for folder in ("embeddings", "scores", *(f"captions/{model}" for model in layout.CAPTION_MODELS)):
        assert read(dataset, folder).height == stored, folder
    for model in layout.CAPTION_MODELS:
        assert read(dataset, f"caption_embeddings/{model}").height == stored


def test_the_flags_table_gathers_its_three_checks(dataset, monkeypatch):
    monkeypatch.setenv("PHOTOS_PR", run("open-pr", "Flags").strip())
    assert "flags: 1 photos are 360s" in run("shape")
    assert "'at_sea': 0" in run("location")
    assert "caption similarity: 100 photos" in run("caption-similarity")
    flags = read(dataset, "flags", dataset.pull_requests(REPO)[-1])
    assert flags.filter("is_360")["photo_id"].to_list() == [photo_world.PANORAMA]
    assert flags["caption_similarity"].null_count() == 0


def test_the_photos_of_three_spots_are_in_the_polygon_of_the_corpus(dataset, monkeypatch):
    monkeypatch.setenv("PHOTOS_PR", run("open-pr", "Polygons").strip())
    said = run("polygons")
    links = read(dataset, "polygons", dataset.pull_requests(REPO)[-1])
    stored = read(dataset, "index").filter(pl.col("status") == "ok", pl.col("lat") < 5)
    assert links.height == stored.height
    assert f"polygons: {stored.height} photos in 1 polygons" in said


@pytest.fixture
def flagged(dataset, monkeypatch):
    """The dataset with its flags and its polygons, and the model that embedded the photos."""
    monkeypatch.setenv("PHOTOS_PR", run("open-pr", "Flags").strip())
    for command in ("shape", "location", "caption-similarity", "polygons"):
        run(command)
    dataset.merge(REPO, len(dataset.pull_requests(REPO)))
    monkeypatch.delenv("PHOTOS_PR")
    with gpu_libraries(monkeypatch):
        yield dataset


REBUILD = ("rebuild-check", "--region", "testland")


def test_the_published_columns_are_made_again_and_nothing_is_uploaded(flagged):
    before = flagged.pull_requests(REPO)
    assert "8 held, 0 failed, 0 skipped" in run(*REBUILD)
    assert "8 held, 0 failed, 0 skipped" in run(*REBUILD)  # in the folder of the run before
    assert flagged.pull_requests(REPO) == before


FIRST = pl.int_range(pl.len()) == 0
OTHER = [1.0] + [0.0] * 767
FAULTS = {
    "the images give the published sizes and edge scores": ("flags", pl.col("width") + 1),
    "the edge scores give the published 360s": ("flags", ~pl.col("is_360")),
    "the index gives the published location flags": ("flags", pl.col("sea_km") + 1),
    "the captions give the published flags": ("flags", ~pl.col("aircraft_view")),
    "the caption vectors give the published similarity": ("flags", pl.col("caption_similarity") - 0.1),
    "the image vectors give the published landscape scores": ("scores", pl.col("score_landscape") + 0.01),
    "the model gives the published image vectors": (
        "embeddings",
        pl.when(FIRST).then(pl.lit(OTHER, dtype=pl.List(pl.Float32))).otherwise("vector").alias("vector"),
    ),
    "the photos are in the published polygons": ("polygons", pl.lit("way/1").alias("photo_id")),
}


@pytest.mark.parametrize("promise", FAULTS)
def test_a_published_value_that_is_not_made_again_fails(flagged, promise):
    folder, change = FAULTS[promise]
    files = {path: flagged.read(REPO, path) for path in flagged.files(REPO)}
    path = next(path for path in sorted(files) if path.startswith(f"{folder}/mapillary/"))
    flagged.publish(
        REPO, {**files, path: parquet(pl.read_parquet(files[path]).with_columns(change).to_arrow())}
    )
    assert f"FAILED: {promise}: " in run(*REBUILD, code=1)


def test_a_refused_date_that_has_come_since_is_still_refused(flagged, monkeypatch):
    """The run took place before 2020-05-09, the date of some photos, which it refused."""
    files = {path: flagged.read(REPO, path) for path in flagged.files(REPO)}
    index = read(flagged, "index").select("platform", "photo_id", late=pl.col("captured_at") > "2020-05-09")
    for path in [path for path in files if path.startswith("flags/")]:
        flags = pl.read_parquet(files[path]).join(index, on=["platform", "photo_id"], maintain_order="left")
        flags = flags.with_columns(bad_timestamp=pl.col("bad_timestamp") | pl.col("late")).drop("late")
        files[path] = parquet(flags.to_arrow())
    flagged.publish(REPO, files)
    assert "8 held" in run(*REBUILD)


def test_the_card_is_made_from_the_flags_and_the_figures(dataset, monkeypatch):
    monkeypatch.setenv("PHOTOS_PR", run("open-pr", "Card").strip())
    for command in ("shape", "location", "caption-similarity", "caption-agreement", "caption-counts"):
        run(command)
    assert Path("dataset", layout.CAPTION_COUNTS).stat().st_size
    assert json.loads(Path("dataset", layout.CAPTION_AGREEMENT).read_text(encoding="utf-8"))["photos"] == 100
    run("card")
    assert {"README.md", "CITATION.cff", layout.CAPTION_AGREEMENT_MAP} <= added(dataset)


def test_every_subset_has_its_maps_and_mosaics(dataset, monkeypatch):
    monkeypatch.setenv("PHOTOS_PR", run("open-pr", "Maps").strip())
    run("maps")
    run("maps", "--source", LANDSCAPE)
    run("maps", "--source", "flickr")
    run("caption-pca", "--source", "flickr")
    run("landscape-mosaic", "publish")
    run("landscape-mosaic", "preview")
    assert layout.CAPTION_PCA.format(model=layout.GEMMA, source="flickr") in added(dataset)
    assert {path.rsplit("/", 1)[0] for path in added(dataset)} >= {"assets/mosaics"}


def test_the_photos_above_the_cap_leave_every_table(dataset, monkeypatch):
    monkeypatch.setattr(cap, "dropped_photos", partial(cap.dropped_photos, cap=5))
    move_the_closed_images(dataset)
    run("cap", "--out", "cap")
    dropped = pl.read_parquet("cap/dropped.parquet")
    assert dropped.height
    monkeypatch.setenv("PHOTOS_PR", run("open-pr", "Cap").strip())
    run("rewrite-cap")
    run("rewrite-cap", "--only-index")
    pull = dataset.pull_requests(REPO)[-1]
    for folder in ("data", "index", "embeddings", "scores", f"captions/{layout.LFM}"):
        left = read(dataset, folder, pull)
        assert left.join(dropped, on=["platform", "photo_id"], how="semi").is_empty(), folder


def move_the_closed_images(fake) -> None:
    """Move them and merge both pull requests, the private one first."""
    run("private")
    fake.merge(PRIVATE_REPO, 1)
    fake.merge(REPO, len(fake.pull_requests(REPO)))


def test_the_images_that_may_not_be_shared_move_to_the_private_dataset(dataset):
    assert "'public_closed_images': 2" in run("private", "--check")
    move_the_closed_images(dataset)
    checked = run("private", "--check")
    assert "'private_photos': 2, 'missing': 0, 'unexpected': 0, 'public_closed_images': 0" in checked


@pytest.mark.parametrize(
    ("worker", "command"),
    [
        ("gemma", ("caption", "--gpu-memory-gb", 24, "--model", "gemma")),
        ("lfm-embed", ("caption-embed-queue", "--model", layout.LFM)),
    ],
)
@pytest.mark.usefixtures("dataset")
def test_a_worker_makes_what_is_published_again(tmp_path, monkeypatch, worker, command):
    item = "flickr/shard-00000.parquet"
    with gpu_libraries(monkeypatch):
        work(tmp_path / "site", [item], *command)
    said = run("caption-check", item, "--folder", tmp_path / "site" / "outbox", "--model", worker)
    assert said.count("PASS") >= 3
    assert "FAIL" not in said


def test_verify_finds_nothing_wrong_with_the_dataset(dataset):
    assert run("verify").endswith("OK\n")


def test_the_explorer_gets_its_sample_and_its_code(dataset, monkeypatch):
    monkeypatch.setattr(explorer, "ProcessPoolExecutor", lambda workers, **_: ThreadPoolExecutor(workers))
    move_the_closed_images(dataset)
    revision = ("--revision", dataset.sha(REPO, "dataset"))
    before = len(dataset.pull_requests(REPO))
    run("explorer", "all", *revision, "--processes", 2, "--no-publish")
    assert len(dataset.pull_requests(REPO)) == before
    assert "Pull requests to merge, in this order" in run("explorer", "all", *revision, "--processes", 2)
    sample = dataset.files(REPO, dataset.pull_requests(REPO)[-1])
    assert {"explorer/photos.parquet", "explorer/means.parquet", "explorer/README.md"} <= set(sample)
    code = dataset.files(explorer.SPACE, "refs/pr/1", "space")
    assert "app.py" in code
    run("explorer", "publish", *revision, "--code-only")
    assert dataset.pull_requests(explorer.SPACE, "space") == ["refs/pr/1", "refs/pr/2"]
