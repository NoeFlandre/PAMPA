import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, cast, override

import h3
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fake_hub import serve
from fakes import FakeHub
from pampa_common.contracts import ContractError
from pampa_common.hub import Hub
from photos_explorer.catalog import Catalog
from PIL import Image
from typer.testing import CliRunner

from pampa_photos import cli
from pampa_photos.hub import REPO, Revision
from pampa_photos.publish import explorer

SPACE_APP = Path(__file__).parents[1] / "space"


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


def test_the_plan_drops_the_index_columns_that_the_credit_replaces():
    columns = explorer.plan(index_rows(photo_id=["0"])).columns
    assert not {"license", "status", "author"} & set(columns)
    assert {"license_name", "license_url", "credit", "page", "shard"} <= set(columns)


def test_wikimedia_sources_come_from_the_landmarks_attribution_file(tmp_path):
    csv = tmp_path / "train_attribution.csv"
    csv.write_text(
        "id,url,author,license,title\n"
        '0012,http://commons.wikimedia.org/wiki/File:A.jpg,"Doe, Jane",CC BY 2.0(x),File:A.jpg\n'
        "0013,http://commons.wikimedia.org/wiki/File:B.jpg,,CC BY 2.0(x),File:B.jpg\n"
    )
    assert explorer.wikimedia_sources(csv).rows() == [
        ("wikimedia", "0012", "Doe, Jane", "https://commons.wikimedia.org/wiki/File:A.jpg"),
        ("wikimedia", "0013", None, "https://commons.wikimedia.org/wiki/File:B.jpg"),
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


def test_a_photo_too_large_to_open_has_no_thumbnail_and_does_not_stop_the_step(monkeypatch):
    """PIL refuses its size as a decompression bomb. The models skip such a photo too (``embed.readable``)."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert explorer.thumbnail(jpeg(50, 50)) is None


def test_a_photo_cut_short_has_the_thumbnail_of_what_is_left():
    thumb = explorer.thumbnail(jpeg(400, 300)[:-200])
    assert thumb is not None
    with Image.open(io.BytesIO(thumb)) as image:
        assert image.size == (384, 288)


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


def options(out: Path, **changed) -> explorer.Options:
    return explorer.Options(revision=REV, out=out, **changed)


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
    def fetch(path: str, revision: str | None = None) -> bytes:
        return (hub_root / path).read_bytes()

    monkeypatch.setattr(explorer.hub, "fetch_bytes", fetch)
    return fake


def test_build_plan_reads_the_index_and_the_scores_at_the_revision(repo, steps):
    files = repo.list_repo_files(REPO, repo_type="dataset")
    plan = explorer.build_plan(repo, files, REV)
    assert sorted(plan.select("photo_id", "score_landscape").rows()) == [("1", 0.5), ("2", 0.25)]
    assert set(repo.revisions) == {REV}
    assert {"index parts read: started, 1 to do", "score files read: started, 1 to do"} <= steps()


def _write_steps(work: Path, plan: pl.DataFrame) -> None:
    """The tables that `assemble` reads beside the thumbnails and the captions."""
    plan.write_parquet(work / "plan.parquet")
    for name in ("counts", "means"):
        COUNTS.write_parquet(work / f"{name}.parquet")


def test_the_three_steps_build_the_files_of_the_space(repo, tmp_path):
    files = repo.list_repo_files(REPO, repo_type="dataset")
    plan = explorer.build_plan(repo, files, REV)
    explorer.run_thumbs(plan, (0, 1), REV, tmp_path)
    explorer.run_thumbs(plan, (1, 2), REV, tmp_path)
    explorer.run_captions(files, plan.select(explorer.KEYS), (0, 1), options(tmp_path))
    _write_steps(tmp_path, plan)
    counts = explorer.assemble(tmp_path, REV)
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
    # What thumbs.parquet and the .npy files hold is not in photos.parquet a second time.
    assert not [c for c in photos.columns if c in {"thumb", "shard"} or c.startswith("vector")]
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


def _sample(tmp_path):
    """A sample folder holding only its meta.json."""
    sample = tmp_path / "sample"
    sample.mkdir()
    (sample / "meta.json").write_text(json.dumps({"revision": REV, "photos": 1234}))
    return sample


def _code(tmp_path):
    """The code of a Space, with files that stay in this repository."""
    code = tmp_path / "code"
    for name in (
        "app.py",
        "photos_explorer/ui.py",
        "photos_explorer/__pycache__/ui.pyc",
        "tests/test_app.py",
    ):
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        (code / name).write_text(name)
    return code


SAMPLE_PR = f"https://huggingface.co/datasets/{explorer.SAMPLE_REPO}/discussions/1"


def test_publish_opens_a_pull_request_for_the_sample_then_one_for_the_code(tmp_path, monkeypatch):
    with serve(monkeypatch) as fake:
        old = {"explorer/old.parquet": b"old", "explorer/notes.md": b"kept", "data/a.parquet": b"photo"}
        fake.publish(explorer.SAMPLE_REPO, old)
        fake.publish(
            "me/space", {"app.py": b"old", "photos_explorer/gone.py": b"old", "x": b"kept"}, kind="spaces"
        )
        urls = explorer.publish(Hub(), _code(tmp_path), _sample(tmp_path), "me/space", REV)
        sample = fake.files(explorer.SAMPLE_REPO, "refs/pr/1")
        code = fake.files("me/space", "refs/pr/1", kind="spaces")
        assert fake.files(explorer.SAMPLE_REPO) == old  # never main
    assert urls == [SAMPLE_PR, "https://huggingface.co/spaces/me/space/discussions/1"]
    # The tables of an older sample go, the rest of the dataset stays.
    kept = {"explorer/notes.md", "data/a.parquet"}
    assert sample.keys() == kept | {"explorer/meta.json", "explorer/README.md"}
    assert code == {
        "app.py": b"app.py",
        "photos_explorer/ui.py": b"photos_explorer/ui.py",
        "x": b"kept",
    }


def test_publish_sends_the_files_shared_by_both_explorers(monkeypatch):
    # A Space is complete on its own. The upload follows a link to a file, not a link to a folder, so each
    # shared file has its own link.
    with serve(monkeypatch) as fake:
        explorer.publish(Hub(), SPACE_APP, None, "me/space", REV)
        sent = fake.files("me/space", "refs/pr/1", kind="spaces")
    shared = (SPACE_APP / "explorer_base" / "page.py").resolve().parent
    files = {
        f"explorer_base/{p.relative_to(shared).as_posix()}" for p in shared.rglob("*.*") if p.suffix != ".pyc"
    }
    assert files
    assert files <= sent.keys()


def test_publish_gives_the_sample_a_card_naming_its_revision_and_files(tmp_path, monkeypatch):
    sample = _sample(tmp_path)
    (sample / "meta.json").write_text(json.dumps({"revision": "0123456789", "photos": 1234}))
    with serve(monkeypatch) as fake:
        fake.publish(explorer.SAMPLE_REPO, {"README.md": b"card"})
        explorer.publish(Hub(), _code(tmp_path), sample, "me/space", REV)
    card = (sample / "README.md").read_text()
    assert card.startswith("# Photos Explorer data\n")  # a folder README of the dataset, not a card
    assert "at revision `0123456`" in card
    assert "[PAMPA Photos Explorer](https://huggingface.co/spaces/me/space)" in card
    assert "1,234 openly licensed photos, one per platform in each" in card
    for name in ("photos.parquet", "thumbs.parquet", "vectors-lfm3_vl.npy", "means.parquet", "meta.json"):
        assert f"`{name}`" in card


def test_publish_refuses_a_sample_that_breaks_its_contract_before_sending_anything(tmp_path, monkeypatch):
    sample = _sample(tmp_path)
    pl.DataFrame({"platform": ["flickr"], "photo_id": ["1"], "license": [None]}).write_parquet(
        sample / "photos.parquet"
    )
    with serve(monkeypatch) as fake:
        with pytest.raises(ContractError, match="license: 1 null"):
            explorer.publish(Hub(), _code(tmp_path), sample, "me/space", REV)
        assert fake.requests == []


def _publish_step(monkeypatch, options):
    """Run the last step on a fake Hub: it sends the Space of this repository."""
    with serve(monkeypatch) as fake:
        fake.publish(explorer.SAMPLE_REPO, {"README.md": b"card"})
        explorer.STEPS["publish"](Hub(), Hub(), options, (0, 1))
        return fake


def test_the_publish_step_names_the_pull_requests_in_the_order_to_merge_them(tmp_path, monkeypatch, capsys):
    _sample(tmp_path).rename(tmp_path / "space")
    fake = _publish_step(monkeypatch, explorer.Options(revision=REV, out=tmp_path))
    said = capsys.readouterr().out
    assert f"in this order: {SAMPLE_PR}, https://huggingface.co/spaces/{explorer.SPACE}/discussions/1" in said
    assert "set SAMPLE_REVISION in space/app.py" in said  # the Space reads one exact commit
    assert f"explorer/: Space sample of the dataset at {REV}" in fake.messages(explorer.SAMPLE_REPO)
    assert "Code from PAMPA packages/photos/space" in fake.messages(explorer.SPACE, kind="spaces")
    code = fake.files(explorer.SPACE, "refs/pr/1", kind="spaces")
    assert code["app.py"] == Path("space/app.py").read_bytes()


def test_the_publish_step_for_the_code_alone_asks_for_no_new_commit(tmp_path, monkeypatch, capsys):
    fake = _publish_step(monkeypatch, explorer.Options(revision=REV, out=tmp_path, code_only=True))
    assert fake.pulls(explorer.SAMPLE_REPO) == []
    assert "SAMPLE_REVISION" not in capsys.readouterr().out


def test_a_part_already_written_is_not_read_again(repo, tmp_path, monkeypatch, steps):
    plan = explorer.build_plan(repo, repo.list_repo_files(REPO, repo_type="dataset"), REV)
    first = explorer.run_thumbs(plan, (0, 1), REV, tmp_path)
    assert first is not None
    monkeypatch.setattr(explorer.hub, "fetch_bytes", lambda *_, **__: pytest.fail("read again"))
    assert explorer.run_thumbs(plan, (0, 1), REV, tmp_path) == first
    assert pl.read_parquet(first)["photo_id"].to_list() == ["1"]
    assert "batches of shards made thumbnails, part 0: started, 1 to do" in steps()


def test_every_part_takes_its_share_of_the_files():
    assert explorer._every(["d", "a", "c", "b"], (1, 2)) == ["b", "d"]
    assert explorer._every(["a", "b"], (0, 3)) == ["a"]


def test_the_parts_of_the_captions_hold_the_whole_between_them(repo, hub_root, tmp_path, write_table, steps):
    for model in explorer.MODELS:
        write_table(
            hub_root / "captions" / model / "flickr" / "shard-00001.parquet",
            {"platform": ["flickr"] * 2, "photo_id": ["3", "4"], "caption": ["three", "not asked for"]},
        )
    files = repo.list_repo_files(REPO, repo_type="dataset")
    keys = pl.DataFrame({"platform": ["flickr"] * 3, "photo_id": ["1", "2", "3"]})
    for part in range(2):
        explorer.run_captions(files, keys, (part, 2), options(tmp_path))
    read = pl.read_parquet(tmp_path / "captions" / "gemma4" / "*.parquet")
    assert read["caption"].to_list() == ["gemma4 one", "gemma4 two", "three"]
    # One file per part that has files to read: the embeddings have one, the captions two.
    assert len(list(tmp_path.rglob("captions/*/*.parquet"))) == 4
    assert len(list(tmp_path.rglob("caption_embeddings/*/*.parquet"))) == 2
    assert "files of captions/gemma4 read: started, 1 to do" in steps()


def test_matching_rows_let_go_of_the_texts_of_the_others():
    texts = pl.DataFrame({"platform": ["a"] * 1000, "photo_id": map(str, range(1000)), "caption": "x" * 1000})
    kept = explorer._matching(texts, texts.select(explorer.KEYS).head(1))
    assert kept.equals(texts.head(1))
    assert kept.estimated_size() < 10_000


@pytest.mark.parametrize("at_once", [1, 2, 100])
def test_assemble_keeps_the_order_of_the_plan_whatever_it_holds_at_once(
    tmp_path, monkeypatch, at_once, steps
):
    monkeypatch.setattr(explorer, "THUMB_ROWS", at_once)
    ids = [str(i) for i in range(5)]
    plan = explorer.plan(index_rows(photo_id=ids, lat=[float(10 * i) for i in range(5)]))
    _write_steps(tmp_path, plan)
    for part, mine in enumerate((["4", "0", "2"], ["2", "3", "1"])):  # photo 2 is in both
        keys = {"platform": ["flickr"] * 3, "photo_id": mine}
        tables = [("thumbs", {"thumb": [f"{i} {part}".encode() for i in mine]})]
        for model in explorer.MODELS:
            tables.append((f"captions/{model}", {"caption": [f"{model} {i} {part}" for i in mine]}))
            vector = pl.Series([[float(i), part] for i in mine], dtype=pl.Array(pl.Float32, 2))
            tables.append((f"caption_embeddings/{model}", {"vector": vector}))
        for folder, column in tables:
            explorer._write(pl.DataFrame({**keys, **column}), tmp_path / folder / f"part-{part:05d}.parquet")
    explorer.assemble(tmp_path, REV)
    space = tmp_path / "space"
    order = plan["photo_id"].to_list()
    first = {i: 0 if i in {"4", "0", "2"} else 1 for i in ids}  # the part a photo is taken from
    thumbs, photos = (pl.read_parquet(space / f"{name}.parquet") for name in ("thumbs", "photos"))
    assert thumbs.rows() == [("flickr", i, f"{i} {first[i]}".encode()) for i in order]
    assert photos["photo_id"].to_list() == order
    assert photos["caption_lfm3_vl"].to_list() == [f"lfm3_vl {i} {first[i]}" for i in order]
    assert np.load(space / "vectors-gemma4.npy").tolist() == [[float(i), first[i]] for i in order]
    assert "models with their captions and vectors: started, 2 to do" in steps()


def test_a_table_written_in_pieces_appears_only_when_it_is_whole(tmp_path):
    def pieces():
        yield pl.DataFrame({"a": [1]})
        yield pl.DataFrame({"a": [2]})
        assert list(tmp_path.glob("*.parquet")) == []
        raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        explorer._write_pieces(pieces(), tmp_path / "t.parquet")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("repo")
@pytest.mark.parametrize("shards_at_once", [1, 2, 64])
def test_the_thumbnails_are_the_same_whatever_is_read_at_once(
    hub_root, tmp_path, monkeypatch, write_table, shards_at_once
):
    monkeypatch.setattr(explorer, "THUMB_SHARDS", shards_at_once)
    shards = [f"flickr/shard-{n:05d}.parquet" for n in range(3)]
    for n, shard in enumerate(shards):
        row = {"platform": ["flickr"], "photo_id": [str(n)], "image": [image_struct(jpeg(40 + n, 20))]}
        write_table(hub_root / "data" / shard, row)
    plan = explorer.plan(index_rows(photo_id=["0", "1", "2"], shard=shards, lat=[1.0, 20.0, 40.0]))
    written = explorer.run_thumbs(plan, (0, 1), REV, tmp_path)
    assert written is not None
    assert pl.read_parquet(written)["photo_id"].to_list() == ["0", "1", "2"]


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
    pq.write_table(pa.table({"platform": ["flickr"], "url": ["x"]}), out)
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


def cell_means(folder: Path, cells: pl.DataFrame, *files: pl.DataFrame, resolutions=(4,)) -> pl.DataFrame:
    """The means of every group of `cells` over `files` of caption vectors of 2 dimensions."""
    paths = [folder / f"{number}.parquet" for number in range(len(files))]
    for path, file in zip(paths, files, strict=True):
        file.cast({"vector": pl.Array(pl.Float16, 2)}).write_parquet(path)
    groups, photos = explorer.cell_groups(cells, resolutions)
    return explorer.cell_means(groups, explorer.group_rows(paths, photos), dims=2)


def test_cell_means_average_the_unit_vectors_of_each_cell_and_platform_at_every_resolution(tmp_path):
    cells = pl.DataFrame(
        {
            "platform": ["a", "a", "b", "b"],
            "photo_id": ["1", "2", "3", "4"],
            "cell": ["c1", "c1", "c1", "c2"],
            "cell_r2": ["d1", "d1", "d1", "d1"],
        }
    )
    frame = cell_means(
        tmp_path,
        cells,
        pl.DataFrame({"platform": ["a", "a"], "photo_id": ["1", "2"], "vector": [[3.0, 0.0], [0.0, 2.0]]}),
        pl.DataFrame({"platform": ["b", "x"], "photo_id": ["3", "9"], "vector": [[0.0, 5.0], [1.0, 1.0]]}),
        resolutions=(2, 4),
    )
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


def test_cell_means_skip_a_file_with_none_of_the_photos(tmp_path):
    # Found by Hypothesis: a file of photos left out (not open, not located) has no vector to add.
    cells = pl.DataFrame({"platform": ["a"], "photo_id": ["1"], "cell": ["c1"]})
    other = pl.DataFrame({"platform": ["x"], "photo_id": ["9"], "vector": [[1.0, 1.0]]})
    assert cell_means(tmp_path, cells, other).is_empty()


def test_the_groups_of_each_file_do_not_depend_on_how_many_files_are_looked_up_together(
    tmp_path, monkeypatch
):
    photos = pl.DataFrame(
        {"platform": ["a"] * 3, "photo_id": ["1", "2", "3"], "2": [0, 0, 1], "4": [2, 3, 4]}
    )
    paths = [tmp_path / name for name in ("x", "y", "z")]
    for path, ids in zip(paths, (["3", "9"], ["1"], ["2", "1", "3"]), strict=True):
        pl.DataFrame({"platform": "a", "photo_id": ids}).write_parquet(path)
    for files in (1, 2, 100):
        monkeypatch.setattr(explorer, "KEY_FILES", files)
        rows = [rows.tolist() for rows in explorer.group_rows(paths, photos).values()]
        assert rows == [[[1, 4], [-1, -1]], [[0, 2]], [[0, 3], [0, 2], [1, 4]]]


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
    order = sample.select("cell", "platform", "photo_id").rows()
    assert order == sorted(order)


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
    frame = pl.concat(explorer.local_means(tmp_path, dims=2, resolutions=(4,)))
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
    sizes, given = [], []

    def step(options: explorer.Options, name: str, part: tuple[int, int] | None = None) -> None:
        given.append(options)
        ran.append((name, part))

    def pool(workers: int) -> ThreadPoolExecutor:
        sizes.append(workers)
        return ThreadPoolExecutor(1)

    explorer.run_all(options, step, pool)
    assert sizes == [3]  # a process per part of the thumbnails, and one for the captions
    assert given == [options] * len(ran)
    assert ran[:3] == [("counts", None), ("means", None), ("plan", None)]
    assert sorted(ran[3:6], key=str) == [("captions", None), ("thumbs", (0, 2)), ("thumbs", (1, 2))]
    assert ran[6:] == [("assemble", None), ("publish", None)]
    assert {name for name, _ in ran} == set(explorer.STEPS)
    ran.clear()
    explorer.run_all(replace(options, publish=False), step, pool)
    assert ran[6:] == [("assemble", None)]


class FakeHubAtRevisions(FakeHub):
    """The fake hub, which also notes the revision of each listing, and None for a file read without one."""

    @override
    def _local(self, path: str) -> Path:
        if "@" not in path:
            self.revisions.append(None)
        return super()._local(path)

    @override
    def list_repo_files(
        self, repo_id: str, *, repo_type: str | None = None, revision: str | None = None
    ) -> list[str]:
        self.revisions.append(revision)
        return super().list_repo_files(repo_id, repo_type=repo_type)


def test_every_step_reads_the_revision_asked_for_with_the_workers_asked_for(
    repo, hub_root, tmp_path, monkeypatch
):
    """A step that forgets the revision reads main, which may have changed since the step before it."""
    fake = FakeHubAtRevisions(hub_root)
    fetch, each = explorer.hub.fetch_bytes, explorer.hub.each
    workers = []

    def fetch_at(path: str, revision: str | None = None) -> bytes:
        fake.revisions.append(revision)
        return fetch(path)

    def each_with(paths, one, asked=None):
        workers.append(asked)
        return each(paths, one, 1)

    monkeypatch.setattr(explorer.hub, "fetch_bytes", fetch_at)
    monkeypatch.setattr(explorer.hub, "each", each_with)
    sources = pl.DataFrame(schema=explorer.SOURCES_SCHEMA)
    monkeypatch.setattr(explorer, "wikimedia_sources", lambda _csv: sources)
    monkeypatch.setattr(explorer.pinned, "fetch", lambda *_: tmp_path / "attribution.csv")
    out = tmp_path / "new" / "work"
    options = explorer.Options(revision=REV, out=out, workers=3)
    for step in ("counts", "plan", "thumbs", "captions"):
        fake.revisions.clear()
        workers.clear()
        explorer.STEPS[step](cast("Hub", fake), cast("Hub", fake), options, (0, 1))
        assert set(fake.revisions) == {REV}, step
        assert set(workers) == {3}, step
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.parquet")) == [
        *(
            f"{folder}/{m}/part-00000.parquet"
            for folder in ("caption_embeddings", "captions")
            for m in explorer.MODELS
        ),
        "counts.parquet",
        "plan.parquet",
        "thumbs/part-00000.parquet",
    ]


def test_the_means_step_reads_a_copy_of_the_revision_and_deletes_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    asked = []

    def download(folders, local, revision):
        asked.append((folders, local, revision))
        local.mkdir(parents=True)
        return local

    monkeypatch.setattr(explorer.hub, "download_folders", download)
    monkeypatch.setattr(explorer, "local_means", lambda local: iter([pl.DataFrame({"read": [str(local)]})]))
    options = explorer.Options(revision=REV, out=tmp_path / "out")
    explorer.STEPS["means"](cast("Hub", object()), cast("Hub", object()), options, (0, 1))
    local = tmp_path / "work" / "means-hub"
    assert asked == [(["index", "caption_embeddings"], local, REV)]
    assert pl.read_parquet(tmp_path / "out" / "means.parquet")["read"].to_list() == [str(local)]
    assert not local.exists()


def test_build_plan_credits_the_sources_and_reads_index_parts_of_other_number_types(
    repo, hub_root, write_table
):
    part = index_rows(platform=["wikimedia"], photo_id=["w"], lat=[-20.0], lon=[30.0])
    write_table(
        hub_root / "index" / "part-00001.parquet",
        part.cast({"lat": pl.Float32, "lon": pl.Float32}).to_arrow(),
    )
    sources = pl.DataFrame(
        {"platform": ["wikimedia"], "photo_id": ["w"], "author": ["Jane Doe"], "page": ["https://c.org/w"]}
    )
    plan = explorer.build_plan(repo, repo.list_repo_files(REPO, repo_type="dataset"), REV, sources)
    row = plan.row(by_predicate=pl.col("photo_id") == "w", named=True)
    assert (row["credit"], row["page"]) == ("Jane Doe, via Wikimedia Commons", "https://c.org/w")


@pytest.mark.usefixtures("repo")
def test_the_counts_step_reads_index_parts_of_other_number_types(hub_root, tmp_path, write_table):
    part = index_rows(photo_id=["w"], lat=[-20.0], lon=[30.0])
    write_table(
        hub_root / "index" / "part-00001.parquet",
        part.cast({"lat": pl.Float32, "lon": pl.Float32}).to_arrow(),
    )
    fake = FakeHubAtRevisions(hub_root)
    options = explorer.Options(revision=REV, out=tmp_path)
    explorer.STEPS["counts"](cast("Hub", fake), cast("Hub", fake), options, (0, 1))
    counts = pl.read_parquet(tmp_path / "counts.parquet").filter(pl.col("resolution") == explorer.RESOLUTION)
    assert counts["photos"].to_list() == [1, 1, 1]


def test_a_photo_scored_twice_stays_one_row_of_the_plan(repo, hub_root, write_table):
    again = {"platform": ["flickr"], "photo_id": ["1"], "score_landscape": [0.75]}
    write_table(hub_root / "scores" / "flickr" / "part-00010.parquet", again)
    plan = explorer.build_plan(repo, repo.list_repo_files(REPO, repo_type="dataset"), REV)
    assert sorted(plan["photo_id"].to_list()) == ["1", "2"]


def test_cell_means_list_the_platforms_of_a_cell_in_order(tmp_path, steps):
    platforms = ["wikimedia", "flickr", "mapillary", "inaturalist", "geograph"]
    keys = {"platform": platforms, "photo_id": ["1"] * 5}
    cells = pl.DataFrame({**keys, "cell": ["c1"] * 5})
    means = cell_means(tmp_path, cells, pl.DataFrame(keys).with_columns(vector=pl.Series([[1.0, 0.0]] * 5)))
    assert means["platform"].to_list() == sorted(platforms)
    assert "caption vector files averaged: started, 1 to do" in steps()


def test_a_photo_listed_twice_with_other_values_counts_once():
    index = index_rows(
        photo_id=["1", "1"], shard=["flickr/shard-00000.parquet", "flickr/shard-00001.parquet"]
    )
    assert explorer.photo_cells(index).height == 1


def test_a_photo_with_a_missing_caption_is_left_out_of_the_sample(tmp_path):
    keys = pl.DataFrame({"platform": ["flickr"] * 2, "photo_id": ["0", "1"]})
    _write_steps(tmp_path, explorer.plan(index_rows(photo_id=["0", "1"], lat=[1.0, 40.0])))
    columns = {
        "thumb": pl.Series([b"a", b"b"]),
        "caption": pl.Series(["one", None]),
        "vector": pl.Series([[1.0, 0.0]] * 2, dtype=pl.Array(pl.Float32, 2)),
    }
    for folder, column in [("thumbs", "thumb"), *explorer.caption_folders()]:
        table = keys.with_columns(columns[column].alias(column))
        explorer._write(table, tmp_path / folder / "part-00000.parquet")
    assert explorer.assemble(tmp_path, REV)["photos"] == 1
    assert pl.read_parquet(tmp_path / "space" / "photos.parquet")["photo_id"].to_list() == ["0"]


@pytest.mark.parametrize("at_once", [1, 2, 3])
def test_local_means_are_the_same_whatever_number_of_groups_is_summed_at_once(tmp_path, monkeypatch, at_once):
    ids = [str(i) for i in range(6)]
    (tmp_path / "index").mkdir()
    places = index_rows(
        photo_id=ids, lat=[1.0, 1.0, 20.0, 40.0, 40.0, 60.0], platform=["flickr", "wildobs"] * 3
    )
    places.write_parquet(tmp_path / "index" / "part-00000.parquet")
    (tmp_path / "caption_embeddings").mkdir()
    vectors = pl.Series(np.random.default_rng(0).normal(size=(6, 3)), dtype=pl.Array(pl.Float64, 3))
    for part in range(2):
        mine = places.select(explorer.KEYS).with_columns(vector=vectors).gather_every(2, offset=part)
        mine.write_parquet(tmp_path / "caption_embeddings" / f"{part}.parquet")
    whole = pl.concat(explorer.local_means(tmp_path, dims=3, resolutions=(2, 4)))
    monkeypatch.setattr(explorer, "MEANS_GROUPS", at_once)
    pieces = list(explorer.local_means(tmp_path, dims=3, resolutions=(2, 4)))
    assert len(pieces) == -(-whole.height // at_once)
    assert whole["photos"].sum() == 12
    assert pl.concat(pieces).equals(whole)


def test_cell_counts_without_any_open_photo_keep_their_columns():
    counts = explorer.cell_counts(index_rows(status=["http_404"]), resolutions=(4,))
    assert counts.is_empty()
    assert counts.schema["cell"] == pl.String
    assert counts.schema["resolution"] == pl.UInt8


def test_cell_means_bring_short_vectors_to_unit_length_too(tmp_path):
    cells = pl.DataFrame({"platform": ["a"], "photo_id": ["1"], "cell": ["c1"]})
    short = pl.DataFrame({"platform": ["a"], "photo_id": ["1"], "vector": [[0.25, 0.0]]})
    assert cell_means(tmp_path, cells, short)["vector"].to_list() == [[1.0, 0.0]]


def test_local_means_read_only_the_columns_they_need_of_each_index_part(tmp_path):
    (tmp_path / "index").mkdir()
    index_rows(photo_id=["1"]).write_parquet(tmp_path / "index" / "part-00000.parquet")
    index_rows(photo_id=["2"]).with_columns(pl.col("lat").cast(pl.Float32), url=pl.lit("x")).write_parquet(
        tmp_path / "index" / "part-00001.parquet"
    )
    assert pl.concat(explorer.local_means(tmp_path, dims=2, resolutions=(4,))).is_empty()  # no caption vector
