import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import h3
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from photos_explorer.catalog import Catalog
from PIL import Image
from typer.testing import CliRunner

from pampa_photos import cli, explorer
from pampa_photos.contracts import ContractError
from pampa_photos.hub import REPO, Revision

if TYPE_CHECKING:
    from huggingface_hub import HfApi

    from pampa_photos.hub import HubFs


@pytest.fixture(autouse=True)
def _every_cell_shown(monkeypatch):
    """Tests use a handful of photos: the map shows a cell with one, so the sample keeps them."""
    monkeypatch.setattr(explorer, "MIN_CELL_PHOTOS", 1)


def index_rows(**columns) -> pl.DataFrame:
    n = len(next(iter(columns.values())))
    base = {
        "platform": ["flickr"] * n,
        "photo_id": [str(i) for i in range(n)],
        "lat": [48.85] * n,
        "lon": [2.35] * n,
        "license": ["CC BY 2.0"] * n,
        "status": ["ok"] * n,
        "shard": ["flickr/shard-00000.parquet"] * n,
    }
    return pl.DataFrame(base | columns)


def test_photo_ids_are_stable_hashes_not_random():
    assert explorer.photo_id("flickr", "1") == explorer.photo_id("flickr", "1")
    assert explorer.photo_id("flickr", "1") != explorer.photo_id("mapillary", "1")


def test_plan_keeps_stored_openly_licensed_photos_with_their_credit():
    rows = index_rows(
        license=["CC BY 2.0", "All Rights Reserved", "CC-BY-NC"],
        status=["ok", "ok", "http_404"],
    )
    plan = explorer.plan(rows)
    assert plan.select("photo_id", "license_name", "license_url", "credit", "page").to_dicts() == [
        {
            "photo_id": "0",
            "license_name": "CC BY 2.0",
            "license_url": "https://creativecommons.org/licenses/by/2.0/",
            "credit": "Author on Flickr",
            "page": "https://www.flickr.com/photo.gne?id=0",
        }
    ]


def test_plan_gives_each_photo_its_h3_cell_and_sorts_by_cell():
    rows = index_rows(lat=[48.85, -33.86, 48.85], lon=[2.35, 151.2, 2.35])
    plan = explorer.plan(rows)
    assert plan["cell"].to_list() == sorted(plan["cell"].to_list())
    assert plan["cell"].n_unique() == 2
    assert all(len(cell) == 15 for cell in plan["cell"].to_list())


def test_plan_credits_known_authors_and_links_their_pages():
    rows = index_rows(platform=["wikimedia", "flickr"], photo_id=["abc", "7"], lat=[1.0, 2.0], lon=[1.0, 2.0])
    sources = pl.DataFrame(
        {
            "platform": ["wikimedia"],
            "photo_id": ["abc"],
            "author": ["Jane Doe"],
            "page": ["https://c.org/File:A"],
        }
    )
    plan = explorer.plan(rows, sources=sources).sort("platform")
    assert plan.select("credit", "page").rows() == [
        ("Author on Flickr", "https://www.flickr.com/photo.gne?id=7"),
        ("Jane Doe, via Wikimedia Commons", "https://c.org/File:A"),
    ]


def test_wikimedia_sources_come_from_the_landmarks_attribution_file(tmp_path):
    csv = tmp_path / "train_attribution.csv"
    csv.write_text(
        "id,url,author,license,title\n"
        'abc,http://commons.wikimedia.org/wiki/File:A.jpg,"Doe, Jane",CC BY 2.0(x),File:A.jpg\n'
        "def,http://commons.wikimedia.org/wiki/File:B.jpg,,CC BY 2.0(x),File:B.jpg\n"
    )
    assert explorer.wikimedia_sources(csv).rows() == [
        ("wikimedia", "abc", "Doe, Jane", "https://commons.wikimedia.org/wiki/File:A.jpg"),
        ("wikimedia", "def", None, "https://commons.wikimedia.org/wiki/File:B.jpg"),
    ]


def test_plan_drops_photos_without_coordinates():
    rows = index_rows(lat=[None, 10.0], lon=[1.0, 10.0])
    assert explorer.plan(rows)["photo_id"].to_list() == ["1"]


def jpeg(width: int, height: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), (40, 120, 200)).save(out, "JPEG")
    return out.getvalue()


@pytest.mark.parametrize(
    ("size", "expected"), [((1200, 800), (384, 256)), ((300, 600), (192, 384)), ((100, 50), (100, 50))]
)
def test_thumbnail_fits_the_longest_side_and_never_enlarges(size, expected):
    thumb = explorer.thumbnail(jpeg(*size))
    assert thumb is not None
    with Image.open(io.BytesIO(thumb)) as image:
        assert image.format == "WEBP"
        assert image.size == expected


def test_thumbnail_handles_greyscale_and_alpha():
    for mode in ("L", "RGBA", "P"):
        out = io.BytesIO()
        Image.new(mode, (50, 50)).save(out, "PNG")
        thumb = explorer.thumbnail(out.getvalue())
        assert thumb is not None
        with Image.open(io.BytesIO(thumb)) as image:
            assert image.mode == "RGB"


def test_thumbnail_of_a_broken_image_is_none():
    assert explorer.thumbnail(b"not an image") is None


def test_vectors_stack_in_float16_in_the_order_asked():
    table = pl.DataFrame(
        {"platform": ["a", "a"], "photo_id": ["2", "1"], "vector": [[0.0, 1.0], [1.0, 0.0]]}
    ).cast({"vector": pl.Array(pl.Float16, 2)})
    keys = pl.DataFrame({"platform": ["a", "a"], "photo_id": ["1", "2"]})
    out = explorer.vectors(keys, table)
    assert out.dtype == np.float16
    assert out.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_vectors_fail_when_a_photo_has_none():
    table = pl.DataFrame({"platform": ["a"], "photo_id": ["1"], "vector": [[1.0]]}).cast(
        {"vector": pl.Array(pl.Float16, 1)}
    )
    keys = pl.DataFrame({"platform": ["a", "a"], "photo_id": ["1", "2"]})
    with pytest.raises(ValueError, match="1 of 2"):
        explorer.vectors(keys, table)


# Reading the dataset: a small repo in the fake hub.

REV = Revision("abc123")
COUNTS = pl.DataFrame({"resolution": [3], "cell": ["x"], "platform": ["flickr"], "photos": [1]})


def image_struct(data: bytes) -> dict[str, Any]:
    return {"bytes": data, "path": None}


@pytest.fixture
def repo(hub_root: Path, write_table, monkeypatch):
    shard = "flickr/shard-00000.parquet"
    keys = {"platform": ["flickr", "flickr"], "photo_id": ["1", "2"]}
    write_table(
        hub_root / "data" / shard, keys | {"image": [image_struct(jpeg(800, 400)), image_struct(b"bad")]}
    )
    for model in explorer.MODELS:
        write_table(
            hub_root / "captions" / model / shard, keys | {"caption": [f"{model} one", f"{model} two"]}
        )
        write_table(
            hub_root / "caption_embeddings" / model / shard,
            keys | {"vector": pa.array([[1.0, 0.0], [0.0, 1.0]], pa.list_(pa.float32(), 2))},
        )
    write_table(
        hub_root / "scores" / "flickr" / "part-00009.parquet", keys | {"score_landscape": [0.5, 0.25]}
    )
    write_table(
        hub_root / "index" / "part-00000.parquet",
        {
            "platform": ["flickr"] * 3,
            "photo_id": ["1", "2", "3"],
            "lat": [1.0, 40.0, 1.0],
            "lon": [2.0, 40.0, 2.0],
            "license": ["CC BY 2.0", "CC0", "All Rights Reserved"],
            "status": ["ok"] * 3,
            "shard": [shard] * 3,
            "url": ["x"] * 3,
        },
    )
    fake = FakeHub(hub_root)

    # The explorer reads one GET per file: in the tests those are the fake hub's files.
    def fetch(path: str, token: str | None = None, revision: str | None = None) -> bytes:
        return (hub_root / path).read_bytes()

    monkeypatch.setattr(explorer.hub, "fetch_bytes", fetch)
    return fake


def test_build_plan_reads_the_index_and_the_scores_at_the_revision(repo):
    files = repo.list_repo_files(REPO, repo_type="dataset")
    plan = explorer.build_plan(repo, files, REV)
    assert sorted(plan.select("photo_id", "score_landscape").rows()) == [("1", 0.5), ("2", 0.25)]
    assert set(repo.revisions) == {REV}


def test_the_three_steps_build_the_files_of_the_space(repo, tmp_path):
    plan = explorer.build_plan(repo, repo.list_repo_files(REPO, repo_type="dataset"), REV)
    explorer.run_thumbs(plan, (0, 1), REV, tmp_path)
    explorer.run_thumbs(plan, (1, 2), REV, tmp_path)
    thumbs = pl.read_parquet(tmp_path / "thumbs" / "*.parquet")
    files = repo.list_repo_files(REPO, repo_type="dataset")
    captions = explorer.read_captions(files, plan.select(explorer.KEYS), REV)
    counts = explorer.assemble(plan, thumbs, captions, COUNTS, revision=REV, out=tmp_path / "space")
    assert counts == {"planned": 2, "photos": 1, "uncovered": 1}
    photos = pl.read_parquet(tmp_path / "space" / "photos.parquet")
    assert photos.select("photo_id", "caption_gemma4", "caption_lfm3_vl", "score_landscape", "credit").row(
        0
    ) == (
        "1",
        "gemma4 one",
        "lfm3_vl one",
        0.5,
        "Author on Flickr",
    )
    assert pl.read_parquet(tmp_path / "space" / "thumbs.parquet")["photo_id"].to_list() == ["1"]
    assert np.load(tmp_path / "space" / "vectors-lfm3_vl.npy").tolist() == [[1.0, 0.0]]
    meta = json.loads((tmp_path / "space" / "meta.json").read_text())
    assert meta == {
        "dataset": REPO,
        "revision": REV,
        "planned": 2,
        "photos": 1,
        "uncovered": 1,
        "platforms": {"flickr": 1},
    }
    # The Space reads what assemble writes.
    photo = Catalog(tmp_path / "space").photos.row(0, named=True)
    assert (photo["photo_id"], photo["caption_lfm3_vl"], photo["score_landscape"]) == (
        "1",
        "lfm3_vl one",
        0.5,
    )


def test_a_part_without_planned_shards_writes_nothing(repo, tmp_path):
    plan = explorer.build_plan(repo, repo.list_repo_files(REPO, repo_type="dataset"), REV)
    assert explorer.run_thumbs(plan, (1, 2), REV, tmp_path) is None
    assert not (tmp_path / "thumbs").exists()


def test_the_command_line_names_the_step_the_revision_and_the_part(monkeypatch):
    seen = []
    monkeypatch.setattr(explorer, "main", lambda **kwargs: seen.append(kwargs))
    argv = ["explorer", "thumbs", "--revision", REV, "--out", "w", "--part", "3/8"]
    assert CliRunner().invoke(cli.app, argv).exit_code == 0
    [call] = seen
    assert (call["step"], call["options"].revision, call["options"].part) == ("thumbs", REV, (3, 8))


def test_the_sample_has_no_size_to_ask_for():
    # It is one photo per occupied finest cell, whatever the dataset holds.
    argv = ["explorer", "plan", "--revision", REV, "--target", "1000"]
    assert CliRunner().invoke(cli.app, argv).exit_code == 2


def test_the_work_folder_defaults_to_the_run_folder(monkeypatch):
    monkeypatch.setenv("PHOTOS_WORK", "run")
    seen = []
    monkeypatch.setattr(explorer, "main", lambda **kwargs: seen.append(kwargs["options"]))
    assert CliRunner().invoke(cli.app, ["explorer", "all", "--revision", REV]).exit_code == 0
    assert (str(seen[0].out), seen[0].parts, seen[0].space) == ("run/explorer", 8, explorer.SPACE)


class FakeSpaceApi:
    def __init__(self):
        self.uploads, self.created, self.hardware = [], [], []

    def create_repo(self, repo_id, **kwargs):
        self.created.append((repo_id, kwargs))

    def request_space_hardware(self, repo_id, hardware):
        self.hardware.append((repo_id, hardware))

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)
        return SimpleNamespace(pr_url="https://hf.co/pr/7" if kwargs.get("create_pr") else None)


def _sample(tmp_path):
    """A sample folder holding only its meta.json."""
    sample = tmp_path / "sample"
    sample.mkdir()
    (sample / "meta.json").write_text(json.dumps({"revision": REV, "photos": 1234}))
    return sample


def test_publish_sends_the_code_then_the_sample_to_the_space(tmp_path):
    api = FakeSpaceApi()
    explorer.publish(cast("HfApi", api), tmp_path / "code", _sample(tmp_path), "me/space", REV)
    code, data = api.uploads
    assert api.created[0] == ("me/space", {"repo_type": "space", "space_sdk": "gradio", "exist_ok": True})
    assert api.hardware == [("me/space", "zero-a10g")]
    assert (code["repo_id"], code["repo_type"], code["folder_path"]) == (
        "me/space",
        "space",
        tmp_path / "code",
    )
    assert code["allow_patterns"] == explorer.SPACE_FILES
    assert code["delete_patterns"] == explorer.SPACE_FILES
    assert data["repo_id"] == explorer.SAMPLE_REPO == "NoeFlandre/PAMPA-Photos"
    assert data["path_in_repo"] == explorer.SAMPLE_FOLDER == "explorer"
    assert data["delete_patterns"] == ["*.parquet", "*.npy"]  # files of an older sample go
    assert data["repo_type"] == "dataset"
    assert data["folder_path"] == tmp_path / "sample"
    assert REV in data["commit_message"]


def test_publish_leaves_python_bytecode_out_of_the_space(tmp_path):
    api = FakeSpaceApi()
    explorer.publish(cast("HfApi", api), tmp_path / "code", None, "me/space", REV)
    assert api.uploads[0]["ignore_patterns"] == ["**/__pycache__/**", "*.pyc"]


def test_publish_gives_the_sample_a_card_naming_its_revision_and_files(tmp_path):
    sample = _sample(tmp_path)
    explorer.publish(cast("HfApi", FakeSpaceApi()), tmp_path / "code", sample, "me/space", REV)
    card = (sample / "README.md").read_text()
    assert card.startswith("# Photos Explorer data\n")  # a folder README of the dataset, not a card
    assert f"at revision `{REV[:7]}`" in card
    assert "1,234 openly licensed photos, one per platform in each" in card
    for name in ("photos.parquet", "thumbs.parquet", "vectors-lfm3_vl.npy", "means.parquet", "meta.json"):
        assert f"`{name}`" in card


def test_publish_refuses_a_sample_that_breaks_its_contract_before_sending_anything(tmp_path):
    sample = _sample(tmp_path)
    pl.DataFrame({"platform": ["flickr"], "photo_id": ["1"], "license": [None]}).write_parquet(
        sample / "photos.parquet"
    )
    api = FakeSpaceApi()
    with pytest.raises(ContractError, match="license: 1 null"):
        explorer.publish(cast("HfApi", api), tmp_path / "code", sample, "me/space", REV)
    assert api.created == api.uploads == []


def test_publish_as_a_pull_request_sends_only_the_sample_and_returns_its_url(tmp_path):
    api = FakeSpaceApi()
    url = explorer.publish(cast("HfApi", api), tmp_path / "code", _sample(tmp_path), "me/space", REV, pr=True)
    [data] = api.uploads  # the Space keeps its code, which reads the merged sample
    assert url == "https://hf.co/pr/7"
    assert data["create_pr"] is True
    assert data["path_in_repo"] == explorer.SAMPLE_FOLDER
    assert data["delete_patterns"] == ["*.parquet", "*.npy"]
    assert api.created == api.hardware == []


def test_publish_straight_to_main_returns_no_pull_request(tmp_path):
    api = FakeSpaceApi()
    assert explorer.publish(cast("HfApi", api), tmp_path / "code", _sample(tmp_path), "me/space", REV) is None
    assert api.uploads[1]["create_pr"] is False


def test_the_publish_step_names_the_pull_request_and_what_comes_after_it(tmp_path, capsys):
    out = tmp_path
    _sample(out).rename(out / "space")
    options = explorer.Options(revision=REV, out=out, pr=True)
    api = FakeSpaceApi()
    explorer.STEPS["publish"](
        cast("HfApi", api), cast("HubFs", api), options, (0, 1)
    )  # publish reads no file
    assert (
        "Sample sent as https://hf.co/pr/7; send the code (--code-only) once it is merged"
        in capsys.readouterr().out
    )


def test_publish_without_a_sample_sends_only_the_code(tmp_path):
    api = FakeSpaceApi()
    explorer.publish(cast("HfApi", api), tmp_path / "code", None, "me/space", REV)
    assert len(api.uploads) == 1


def test_a_part_already_written_is_not_read_again(repo, tmp_path, monkeypatch):
    plan = explorer.build_plan(repo, repo.list_repo_files(REPO, repo_type="dataset"), REV)
    first = explorer.run_thumbs(plan, (0, 1), REV, tmp_path)
    assert first is not None
    monkeypatch.setattr(explorer.hub, "fetch_bytes", lambda *_, **__: pytest.fail("read again"))
    assert explorer.run_thumbs(plan, (0, 1), REV, tmp_path) == first
    assert pl.read_parquet(first)["photo_id"].to_list() == ["1"]


def test_every_part_takes_its_share_of_the_files():
    assert explorer._every(["d", "a", "c", "b"], (1, 2)) == ["b", "d"]
    assert explorer._every(["a", "b"], (0, 3)) == ["a"]


def test_the_parts_of_the_captions_merge_into_the_whole(repo):
    files = repo.list_repo_files(REPO, repo_type="dataset")
    plan = explorer.build_plan(repo, files, REV)
    keys = plan.select(explorer.KEYS)
    whole = explorer.read_captions(files, keys, REV)
    parts = [explorer.read_captions(files, keys, REV, part=(i, 2)) for i in range(2)]
    merged = explorer.merge_captions(parts).sort(explorer.KEYS)
    assert merged.equals(whole.sort(explorer.KEYS))
    assert merged["caption_gemma4"].to_list() == ["gemma4 one", "gemma4 two"]


def test_a_part_without_files_of_its_own_returns_no_photos(repo):
    files = repo.list_repo_files(REPO, repo_type="dataset")
    keys = pl.DataFrame({"platform": ["flickr"], "photo_id": ["1"]})
    empty = explorer.read_captions(files, keys, REV, part=(5, 8))
    assert empty.columns == explorer.KEYS
    assert empty.height == 0


def test_a_read_is_one_request_at_the_revision(repo, monkeypatch):
    seen = []

    def fetch(path: str, revision: str | None = None) -> bytes:
        seen.append((path, revision))
        return _parquet()

    monkeypatch.setattr(explorer.hub, "fetch_bytes", fetch)
    frame = explorer.read("index/part-00000.parquet", ["platform"], REV)
    assert seen == [("index/part-00000.parquet", REV)]
    assert frame.columns == ["platform"]


def _parquet() -> bytes:
    out = io.BytesIO()
    pq.write_table(pa.table({"platform": ["flickr"]}), out)
    return out.getvalue()


def test_every_read_waits_for_the_pacer(repo, monkeypatch):
    waits = []

    class Recording:
        def wait(self):
            waits.append(True)

    monkeypatch.setattr(explorer, "_PACER", Recording())
    explorer.read("index/part-00000.parquet", ["platform"], REV)
    assert waits == [True]


def test_cell_counts_count_every_open_photo_at_each_resolution():
    index = index_rows(
        platform=["flickr", "flickr", "mapillary", "flickr"],
        license=["CC BY 2.0", "CC BY 2.0", "CC BY 2.0", "All Rights Reserved"],
        lat=[1.0, 1.0, 1.0, 1.0],
        lon=[2.0, 2.0, 2.0, 2.0],
    )
    counts = explorer.cell_counts(index, resolutions=(2, 3))
    assert sorted(counts.rows()) == sorted(
        [
            (2, h3.latlng_to_cell(1.0, 2.0, 2), "flickr", 2),
            (2, h3.latlng_to_cell(1.0, 2.0, 2), "mapillary", 1),
            (3, h3.latlng_to_cell(1.0, 2.0, 3), "flickr", 2),
            (3, h3.latlng_to_cell(1.0, 2.0, 3), "mapillary", 1),
        ]
    )


def test_cell_means_average_the_unit_vectors_of_each_cell_and_platform_at_every_resolution():
    cells = pl.DataFrame(
        {
            "platform": ["a", "a", "b", "b"],
            "photo_id": ["1", "2", "3", "4"],
            "cell": ["c1", "c1", "c1", "c2"],
            "cell_r2": ["d1", "d1", "d1", "d1"],
        }
    )
    means = explorer.CellMeans(cells, dims=2, resolutions=(2, 4))
    means.add(
        pl.DataFrame(
            {"platform": ["a", "a"], "photo_id": ["1", "2"], "vector": [[3.0, 0.0], [0.0, 2.0]]}
        ).cast({"vector": pl.Array(pl.Float16, 2)})
    )
    means.add(
        pl.DataFrame(
            {"platform": ["b", "x"], "photo_id": ["3", "9"], "vector": [[0.0, 5.0], [1.0, 1.0]]}
        ).cast({"vector": pl.Array(pl.Float16, 2)})
    )
    frame = means.frame()
    assert frame.schema == pl.Schema(
        {
            "resolution": pl.UInt8,
            "cell": pl.String,
            "platform": pl.String,
            "photos": pl.Int64,
            "vector": pl.List(pl.Float32),
        }
    )
    rows = {(r, c, p): (n, v) for r, c, p, n, v in frame.rows()}
    assert set(rows) == {(2, "d1", "a"), (2, "d1", "b"), (4, "c1", "a"), (4, "c1", "b")}  # c2 has no vector
    # The mean of the unit vectors, not renormalised: weighted by photos, platforms pool into the cell's mean.
    assert rows[(4, "c1", "a")][0] == 2
    assert rows[(4, "c1", "a")][1] == pytest.approx([0.5, 0.5])
    assert rows[(2, "d1", "b")] == (1, pytest.approx([0.0, 1.0]))


def test_cell_means_skip_a_file_with_none_of_the_photos():
    # Found by Hypothesis: a file of photos left out (not open, not located) has no vector to add.
    cells = pl.DataFrame({"platform": ["a"], "photo_id": ["1"], "cell": ["c1"]})
    means = explorer.CellMeans(cells, dims=2, resolutions=(4,))
    means.add(
        pl.DataFrame({"platform": ["x"], "photo_id": ["9"], "vector": [[1.0, 1.0]]}).cast(
            {"vector": pl.Array(pl.Float16, 2)}
        )
    )
    assert means.frame().is_empty()


def test_photo_cells_give_each_open_located_stored_photo_its_cell_at_every_resolution():
    index = index_rows(
        photo_id=["1", "1", "2", "3", "4"],
        license=["CC BY 2.0", "CC BY 2.0", "All Rights Reserved", "CC BY 2.0", "CC BY 2.0"],
        status=["ok", "ok", "ok", "missing", "ok"],
        lat=[1.0, 1.0, 1.0, 1.0, None],
    )
    cells = explorer.photo_cells(index, resolutions=(2, 4))
    assert cells.rows() == [("flickr", "1", h3.latlng_to_cell(1.0, 2.35, 2), h3.latlng_to_cell(1.0, 2.35, 4))]
    assert cells.columns == ["platform", "photo_id", "cell_r2", "cell"]


def test_covering_takes_the_smallest_hash_of_each_platform_of_each_cell_shown():
    frame = pl.DataFrame(
        {
            "platform": ["flickr"] * 4 + ["mapillary", "flickr"],
            "cell": ["A"] * 5 + ["B"],
            "id": ["d", "b", "c", "e", "z", "a"],
        }
    )
    kept = explorer.covering(frame, ["cell"], min_photos=5)
    # A shows five photos: its smallest flickr hash and its only mapillary one. B, with one, is not shown.
    assert sorted(kept["id"].to_list()) == ["b", "z"]


def test_covering_covers_each_detail_size():
    frame = pl.DataFrame(
        {"platform": ["flickr"] * 4, "coarse": ["A"] * 4, "fine": ["a", "a", "b", "b"], "id": list("dcba")}
    )
    kept = explorer.covering(frame, ["coarse", "fine"], min_photos=2)
    assert sorted(kept["id"].to_list()) == ["a", "c"]


def test_every_platform_of_every_cell_shown_has_a_photo_in_the_plan_at_every_detail_size(monkeypatch):
    monkeypatch.setattr(explorer, "MIN_CELL_PHOTOS", 5)
    rng = np.random.default_rng(0)
    n = 3_000
    rows = index_rows(
        platform=rng.choice(["flickr", "mapillary", "inaturalist"], n).tolist(),
        lat=rng.normal(45.0, 0.5, n).tolist(),
        lon=rng.normal(5.0, 0.5, n).tolist(),
    )
    sample = explorer.plan(rows)
    assert explorer.uncovered(sample, explorer.cell_counts(rows)) == 0
    assert sample.height < n


def test_uncovered_counts_the_platforms_of_cells_shown_without_a_photo(monkeypatch):
    monkeypatch.setattr(explorer, "MIN_CELL_PHOTOS", 5)
    counts = pl.DataFrame(
        {
            "resolution": [4, 4, 4, 5],
            "cell": ["A", "A", "B", "a"],
            "platform": ["flickr", "mapillary", "flickr", "flickr"],
            "photos": [6, 1, 2, 9],
        },
        schema_overrides={"resolution": pl.UInt8},
    )
    photos = pl.DataFrame({"platform": ["flickr"], "cell": ["A"], "cell_r5": ["a"]})
    # A's mapillary photo has no sampled photo; B is too sparse to be shown.
    assert explorer.uncovered(photos, counts, resolutions=(4, 5)) == 1


def test_local_means_read_the_downloaded_index_and_caption_embeddings_of_both_models(tmp_path):
    (tmp_path / "index").mkdir()
    index_rows(photo_id=["1", "2"]).write_parquet(tmp_path / "index" / "part-00000.parquet")
    index_rows(photo_id=["3"], lat=[-30.0]).write_parquet(tmp_path / "index" / "part-00001.parquet")
    for model, vector in (("gemma4", [1.0, 0.0]), ("lfm3_vl", [0.0, 1.0])):
        folder = tmp_path / "caption_embeddings" / model / "flickr"
        folder.mkdir(parents=True)
        pl.DataFrame(
            {
                "platform": ["flickr"] * 2,
                "photo_id": ["1", "3"],
                "vector": [vector] * 2,
                "shard": ["s"] * 2,
            }
        ).cast({"vector": pl.Array(pl.Float32, 2)}).write_parquet(folder / "shards-00000-00001.parquet")
    frame = explorer.local_means(tmp_path, dims=2, resolutions=(4,))
    rows = {row["cell"]: row for row in frame.iter_rows(named=True)}
    paris, south = h3.latlng_to_cell(48.85, 2.35, 4), h3.latlng_to_cell(-30.0, 2.35, 4)
    assert set(rows) == {paris, south}
    assert rows[paris]["photos"] == 2
    assert rows[paris]["vector"] == pytest.approx([0.5, 0.5])


def test_the_steps_run_in_spawned_processes(monkeypatch):
    """A process forked after Polars started its threads can wait forever on a lock one of them held."""
    pools = []
    monkeypatch.setattr(explorer, "ProcessPoolExecutor", lambda n, mp_context: pools.append((n, mp_context)))
    explorer.process_pool(9)
    assert [(n, context.get_start_method()) for n, context in pools] == [(9, "spawn")]


def test_all_runs_every_step_in_one_job():
    # `all` once left out `counts` and `means`, so `assemble` found no counts.parquet (OAR 7140277).
    ran = []
    options = explorer.Options(revision=REV, out=Path("out"), workers=1, parts=2)
    explorer.run_all(options, lambda _options, name, part=None: ran.append((name, part)), ThreadPoolExecutor)
    assert ran[:3] == [("counts", None), ("means", None), ("plan", None)]
    assert sorted(ran[3:6], key=str) == [("captions", None), ("thumbs", (0, 2)), ("thumbs", (1, 2))]
    assert ran[6:] == [("assemble", None), ("publish", None)]
    assert {name for name, _ in ran} == set(explorer.STEPS)
