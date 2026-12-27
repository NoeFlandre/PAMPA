import json
import runpy
from pathlib import Path

import faiss
import h3
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fake_hub import serve
from pampa_common import parquet
from pampa_common.contracts import ContractError
from pampa_common.digest import sha256_text
from pampa_common.vectors import vector_column
from typer.testing import CliRunner

from pampa_corpus import cli, explorer, hub
from pampa_corpus.hub import Revision
from pampa_corpus.label import attach
from pampa_corpus.label.text import KEY_COLUMN
from pampa_corpus.publish import geo, stats

SPACE_APP = Path(__file__).parents[1] / "space"
SPACE_TESTS = SPACE_APP / "tests"

PARIS = (48.85, 2.35)
LYON = (45.76, 4.84)
DIM = 8

# id, text, text_en, translation, language, source, decision, place
ROWS = [
    ("a1", "Des champs.", "Fields.", "nllb", "fra_Latn", "website", "yes", PARIS),
    ("a2", "Des vignes.", "Vineyards.", "nllb", "fra_Latn", "website", "yes", PARIS),
    ("a3", "Une forêt.", "A forest.", "nllb", "fra_Latn", "website", "yes", PARIS),
    ("a4", "Une boulangerie.", "A bakery.", "nllb", "fra_Latn", "website", "no", PARIS),
    ("a5", "Des champs.", "Fields.", "nllb", "fra_Latn", "website", "yes", PARIS),  # a1's text again
    ("b1", "Wheat fields.", "Wheat fields.", "original", "eng_Latn", "wikipedia", "yes", PARIS),
    ("c1", "Des champs !", "Fields.", "nllb", "fra_Latn", "website", "yes", LYON),
    ("c2", "Le Rhône.", "The Rhone.", "nllb", "fra_Latn", "osm_description", "yes", LYON),
    ("c3", "Sans vecteur.", "No vector.", "nllb", "fra_Latn", "website", "yes", LYON),
]
PAD = " Au bord de la rivière, sous les collines."  # sampled texts have at least MIN_CHARS
ROWS = [(r[0], r[1] + PAD, *r[2:]) for r in ROWS]
# d1 is too short to sample.
ROWS.append(("d1", "Un champ.", "A field.", "nllb", "fra_Latn", "website", "yes", PARIS))
EMBEDDED = ["a1", "a2", "a3", "b1", "c1", "c2", "d1"]  # c3's text has no vector yet
ENGLISH = ["a1", "a2", "a3", "c2"]  # c1 shares "Fields." with a1: one vector per distinct text
TEXTS = {r[0]: r[1] for r in ROWS}
TEXTS_EN = {r[0]: r[2] for r in ROWS}


def _vector(key: str, kind: int) -> np.ndarray:
    seed = sum(map(ord, key)) * 2 + kind
    v = np.random.default_rng(seed).normal(size=DIM)
    return v / np.linalg.norm(v)


def _vectors_file(folder: Path, ids: list[str], kind: int) -> None:
    """The vectors of ``ids``' texts (or translations), keyed by the texts' SHA-256, as in the release."""
    folder.mkdir(parents=True)
    vectors = np.stack([_vector(i, kind) for i in ids])
    texts = TEXTS if kind == explorer.TEXT else TEXTS_EN
    table = pa.table({KEY_COLUMN[folder.name]: [sha256_text(texts[i]) for i in ids]})
    pq.write_table(table.append_column("vector", vector_column(vectors)), folder / "train-00000.parquet")


@pytest.fixture
def release(tmp_path: Path) -> Path:
    rows = pl.DataFrame(
        [(*r[:6], *r[7], f"https://x/{r[0]}", f"name {r[0]}", "landuse=farmland") for r in ROWS],
        schema=[
            "id",
            "text",
            "text_en",
            "translation",
            "language",
            "source",
            "lat",
            "lon",
            "url",
            "name",
            "osm_tag",
        ],
        orient="row",
    )
    for (source, language), part in rows.partition_by("source", "language", as_dict=True).items():
        folder = tmp_path / "data" / str(source) / str(language)
        folder.mkdir(parents=True)
        part.write_parquet(folder / "train-00000.parquet")
    labels = tmp_path / attach.folder(attach.CURRENT)
    labels.mkdir(parents=True)
    decisions = {"id": [r[0] for r in ROWS], "text_sha256": [sha256_text(r[1]) for r in ROWS]}
    pl.DataFrame({**decisions, "decision": [r[6] for r in ROWS]}).write_parquet(labels / "decisions.parquet")
    _vectors_file(tmp_path / "embeddings", EMBEDDED, explorer.TEXT)
    _vectors_file(tmp_path / "embeddings_en", ENGLISH, explorer.ENGLISH)
    return tmp_path


def _cell(place: tuple[float, float]) -> str:
    return str(h3.latlng_to_cell(*place, explorer.RESOLUTION))


@pytest.mark.parametrize(
    ("sizes", "target", "expected"),
    [
        ([5, 1, 1], 7, 5),  # everything fits
        ([5, 1, 1], 6, 4),
        ([5, 3, 1], 5, 2),
        ([5, 5], 1, 1),  # never below one per group
    ],
)
def test_cap_is_the_largest_per_group_size_within_the_target(sizes, target, expected):
    assert explorer.cap(np.array(sizes), target) == expected


def test_cell_counts_cover_every_relevant_sentence_per_source(release):
    cells = explorer.cell_counts(explorer.relevant(release, release / "scratch"))
    columns = ["relevant", *explorer.SOURCES]
    got = {row[0]: row[1:] for row in cells.select("cell", *columns).iter_rows()}
    # relevant, website, osm_description, wikipedia, wikivoyage; a5, c3 and d1 count: they are relevant.
    assert got == {_cell(PARIS): (6, 5, 0, 1, 0), _cell(LYON): (3, 2, 1, 0, 0)}
    assert cells.sort("cell")["language"].to_list() == ["fra_Latn", "fra_Latn"]  # Paris: 5 French, 1 English


def test_sample_caps_each_cell_and_source_and_keeps_each_embedded_text_once(release):
    sample = explorer.sample(
        explorer.relevant(release, release / "scratch"), release / "embeddings", release / "scratch", target=5
    )
    # Paris: website 3 (a5 repeats a1, d1 is short), wikipedia 1.
    # Lyon: website 1 (c3 has no vector), description 1.
    assert sorted(sample["id"]) == ["a1", "a2", "b1", "c1", "c2"]
    assert sample["cell"].to_list() == [_cell(p) for p in (PARIS, PARIS, PARIS, LYON, LYON)]
    assert sample.columns == list(explorer.SENTENCE_COLUMNS)


def test_vectors_give_each_sentence_its_text_vector_and_its_translation_s(release):
    sample = explorer.sample(
        explorer.relevant(release, release / "scratch"),
        release / "embeddings",
        release / "scratch",
        target=10,
    )
    ids, vectors = explorer.vectors(sample, release, release / "vectors.npy")
    rows = dict(zip(sample["id"], range(sample.height), strict=True))
    got = {int(i): v for i, v in zip(ids, vectors, strict=True)}
    # Every row has its text vector; translated rows also the vector of their English text, by text:
    # c1 ("Fields.") gets a1's; b1 is English already, so its one vector serves both.
    english = {"a1": "a1", "a2": "a2", "a3": "a3", "c1": "a1", "c2": "c2"}
    assert len(got) == len(rows) + len(english)
    for key, row in rows.items():
        np.testing.assert_allclose(got[explorer.vector_id(row, explorer.TEXT)], _vector(key, 0), atol=1e-3)
    for key, source in english.items():
        np.testing.assert_allclose(
            got[explorer.vector_id(rows[key], explorer.ENGLISH)], _vector(source, 1), atol=1e-3
        )
    assert vectors.dtype == np.float32


def test_search_finds_each_sentence_by_either_vector_and_reports_its_row(release):
    sample = explorer.sample(
        explorer.relevant(release, release / "scratch"),
        release / "embeddings",
        release / "scratch",
        target=10,
    )
    ids, vectors = explorer.vectors(sample, release, release / "vectors.npy")
    index = explorer.index(vectors, ids, "IVF1,Flat")
    row = sample["id"].to_list().index("c2")
    for kind in (explorer.TEXT, explorer.ENGLISH):
        _, found = index.search(_vector("c2", kind)[None].astype(np.float32), 1)
        assert found[0, 0] // 2 == row


def test_build_writes_the_space_data_and_its_manifest(release, tmp_path):
    out = tmp_path / "space-data"
    manifest = explorer.build(release, out, revision=Revision("abc123"), target=10, factory="IVF1,Flat")
    sentences = pl.read_parquet(out / "sentences.parquet")
    cells = pl.read_parquet(out / "cells.parquet")
    assert sentences.height == 6
    assert cells.filter(pl.col("cell") == _cell(PARIS))["sampled"].item() == 4
    assert explorer.read_index(out / "index.faiss").ntotal == 6 + 5
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert manifest["revision"] == "abc123"
    assert manifest["sentences"] == 6
    assert manifest["model"] == "microsoft/harrier-oss-v1-0.6b"
    assert manifest["prompt"].startswith("Instruct: Identify the land use")
    assert manifest["resolution"] == explorer.RESOLUTION
    assert manifest["places"] == pl.read_parquet(out / "places.parquet").height == 0  # no cell has PLACE_MIN
    assert np.load(out / "places.npy").shape[1] == explorer.PLACE_DIMS
    breakdown = pl.read_parquet(out / "breakdown.parquet")
    assert np.load(out / "breakdown.npy").shape == (breakdown.height, explorer.REDUCED_DIMS)
    own = breakdown.filter(pl.col("resolution") == explorer.RESOLUTION)
    # Every relevant text with a vector, once per place, source and language: a5 repeats a1, c3 has none.
    assert own["embedded"].sum() == 7
    assert own["relevant"].sum() == 9
    assert not (out / "scoped_places.parquet").exists()


def test_build_writes_the_files_the_space_reads(release, tmp_path):
    out = tmp_path / "space-data"
    explorer.build(release, out, revision=Revision("abc123"), target=10, factory="IVF1,Flat")
    # The Space has its own environment: its contract module is run from its file.
    contract = runpy.run_path(str(SPACE_TESTS / "contract.py"))
    assert contract["describe"](out) == contract["contract"]()


def test_the_command_builds_from_the_tagged_release(release, tmp_path, monkeypatch):

    fetched = []
    monkeypatch.setattr(hub, "revision_of", lambda repo, ref: f"{repo}@{ref}")
    monkeypatch.setattr(hub, "snapshot", lambda repo, rev, dest, patterns: fetched.append((rev, dest)))
    build = explorer.build  # a small index: the release fixture holds a few vectors, too few for FACTORY
    monkeypatch.setattr(explorer, "build", lambda *args: build(*args, factory="IVF1,Flat"))
    out = tmp_path / "out"
    args = ["explorer-build", "--revision", "v2.3", "--work", str(release), "--out", str(out)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert fetched == [("NoeFlandre/PAMPA-Corpus@v2.3", release)]
    manifest = result.output[result.output.index("{") :]
    assert json.loads(manifest)["revision"] == "NoeFlandre/PAMPA-Corpus@v2.3"


def test_the_command_asks_for_the_release(monkeypatch):
    # A default would go out of date at the next release and build an old map without a word.
    monkeypatch.setattr(hub, "revision_of", lambda repo, ref: pytest.fail(f"read {ref}"))
    result = CliRunner().invoke(cli.app, ["explorer-build"])
    assert result.exit_code == 2
    assert "Missing option" in result.output


@pytest.fixture
def fake_hub(monkeypatch):
    """A fake Hub that holds an older build of the explorer's data."""
    with serve(monkeypatch) as fake:
        fake.publish(explorer.DATA_REPO, {"README.md": b"the corpus", "explorer/old.npy": b""})
        yield fake


def _space(folder: Path) -> Path:
    folder.mkdir()
    (folder / "app.py").write_text("app")
    (folder / "Makefile").write_text("not sent")
    return folder


def test_publish_without_data_sends_only_the_app(fake_hub, tmp_path):
    # A change to the Space's code reaches the Space without rebuilding its data on Grid'5000.
    result = CliRunner().invoke(cli.app, ["explorer-publish", "--app", str(_space(tmp_path / "space"))])
    assert result.exit_code == 0, result.output
    assert fake_hub.files(explorer.SPACE, "refs/pr/1", "spaces") == {"app.py": b"app"}
    assert fake_hub.pulls(explorer.DATA_REPO) == []


def test_publish_sends_the_files_shared_by_both_explorers(fake_hub):
    # A Space is complete on its own. The upload follows a link to a file, not a link to a folder, so each
    # shared file has its own link.
    hub.publish_space(SPACE_APP, explorer.SPACE, explorer.APP)
    sent = fake_hub.files(explorer.SPACE, "refs/pr/1", "spaces")
    shared = (SPACE_APP / "explorer_base" / "page.py").resolve().parent
    files = {
        f"explorer_base/{p.relative_to(shared).as_posix()}" for p in shared.rglob("*.*") if p.suffix != ".pyc"
    }
    assert files
    assert files <= sent.keys()


def test_publish_opens_a_pull_request_for_the_data_then_one_for_the_app(fake_hub, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(
        json.dumps({"revision": "b9975a6eb6a3", "resolution": 4, "sentences": 7})
    )
    app_dir = _space(tmp_path / "space")
    result = CliRunner().invoke(cli.app, ["explorer-publish", "--folder", str(data), "--app", str(app_dir)])
    assert result.exit_code == 0, result.output
    assert explorer.DATA_REPO == "NoeFlandre/PAMPA-Corpus"  # the explorer's data is a folder of the corpus
    sent = fake_hub.files(explorer.DATA_REPO, "refs/pr/1")
    assert sent.keys() == {"README.md", "explorer/README.md", "explorer/manifest.json"}  # the old build goes
    assert sent["README.md"] == b"the corpus"
    assert b"sample of 7 relevant" in sent["explorer/README.md"]
    assert [line for line in result.output.splitlines() if line.startswith("https")] == [  # in merge order
        f"https://huggingface.co/datasets/{explorer.DATA_REPO}/discussions/1",
        f"https://huggingface.co/spaces/{explorer.SPACE}/discussions/1",
    ]


def test_principal_axes_keep_the_sample_s_text_vectors_on_its_main_axes(release):
    sample = explorer.sample(
        explorer.relevant(release, release / "scratch"),
        release / "embeddings",
        release / "scratch",
        target=10,
    )
    ids, vectors = explorer.vectors(sample, release, release / "vectors.npy")
    text = vectors[ids % 2 == explorer.TEXT]
    centre, axes = explorer.principal_axes(text, release / "centred.npy")
    assert axes.shape == (DIM, explorer.REDUCED_DIMS)
    centred = text - text.mean(axis=0)
    rows = (text - centre) @ axes
    # The sample has fewer texts than dimensions: its axes keep every distance between them.
    assert np.allclose(rows @ rows.T, centred @ centred.T, atol=1e-4)


def _shard(folder: Path, name: str, rows: list[tuple[str, np.ndarray]]) -> None:
    """A shard of the embeddings: each text's key and vector."""
    folder.mkdir(parents=True, exist_ok=True)
    keys = [sha256_text(r[0]) for r in rows]
    vectors = np.stack([r[1] for r in rows]).astype(np.float16)
    table = pa.table({"text_sha256": keys, "vector": vector_column(vectors)})
    pq.write_table(table, folder / name)


IDENTITY = (np.zeros(8, np.float32), np.eye(8, explorer.REDUCED_DIMS, dtype=np.float32))  # no projection


def _texts(rows: list[tuple[object, ...]]) -> pl.DataFrame:
    """Texts as ``texts_of`` gives them: key, place, source, language, and whether the text counts there."""
    texts = pl.DataFrame(rows, schema=["key", "lat", "lon", "source", "language", "first"], orient="row")
    sha256 = pl.col("key").map_elements(sha256_text, return_dtype=pl.String)
    return texts.with_columns(sha256.alias("key")).with_columns(explorer.short_key("key").alias("key"))


def _paris(
    key: str, source: str = "website", language: str = "fra_Latn", *, first: bool = True
) -> tuple[object, ...]:
    return (key, *PARIS, source, language, first)


def _lyon(key: str) -> tuple[object, ...]:
    return (key, *LYON, "website", "fra_Latn", True)


def _means(
    texts: pl.DataFrame, embeddings: Path, projection: tuple[np.ndarray, np.ndarray]
) -> explorer.PlaceMeans:
    """The means of ``texts`` at the map's own resolution."""
    groups = explorer.breakdown(texts.lazy()).filter(resolution=explorer.RESOLUTION)
    return explorer.place_means(texts, embeddings, projection, groups)


def test_texts_count_once_unfiltered_and_in_every_place_source_and_language_they_are_written_in():
    rows = pl.LazyFrame(
        [
            ("x1", "f" * 64, *PARIS, "website", "fra_Latn"),
            ("x2", "f" * 64, *PARIS, "website", "fra_Latn"),  # the same text again, at the same place
            ("x0", "f" * 64, *LYON, "wikipedia", "eng_Latn"),  # and elsewhere, with the smallest id
        ],
        schema=["id", "text_sha256", "lat", "lon", "source", "language"],
        orient="row",
    )
    texts = explorer.texts_of(rows).sort(pl.col("source").cast(pl.String))
    assert texts.rows() == [
        (2**128 - 1, *PARIS, "website", "fra_Latn", False),
        (2**128 - 1, *LYON, "wikipedia", "eng_Latn", True),
    ]


def test_place_means_average_every_text_of_each_place_across_shards(tmp_path, steps):
    e = np.eye(8, dtype=np.float32)
    texts = _texts([_paris(f"p{i}") for i in range(5)] + [_lyon(f"l{i}") for i in range(5)])
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [("p0", e[0]), ("p1", e[1]), ("p2", e[2]), ("l0", e[5]), ("l1", e[5])])
    _shard(emb, "train-00001.parquet", [("p3", e[3]), ("p4", e[4]), ("l2", e[6]), ("l3", e[7]), ("l4", e[0])])
    means = _means(texts, emb, IDENTITY)
    cells, vectors = means.places[explorer.RESOLUTION]
    assert sorted(cells) == sorted([_cell(PARIS), _cell(LYON)])
    paris = vectors[cells.index(_cell(PARIS))]
    assert np.allclose(paris, e[:5].mean(axis=0), atol=1e-3)  # five texts, averaged over both shards
    colours, alike = explorer.full_places(means.places)[explorer.RESOLUTION]
    assert sorted(colours["cell"]) == sorted(cells)
    assert alike.shape[0] == 2
    assert {"vector files averaged per place: started, 2 to do"} <= steps()


def test_place_means_also_average_each_place_source_and_language_on_the_main_axes(tmp_path):
    e = np.eye(8, dtype=np.float32)
    texts = _texts(
        [_paris("p0"), _paris("p1")]
        + [_paris(f"p{i}", "wikipedia", "eng_Latn") for i in (2, 3, 4)]
        + [_paris("p0", "wikipedia", "eng_Latn", first=False)]  # p0 again, in Wikipedia
    )
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [(f"p{i}", e[i]) for i in range(5)])
    centre = np.full(8, 0.5, np.float32)
    means = _means(texts, emb, (centre, IDENTITY[1]))
    _, places = means.places[explorer.RESOLUTION]
    assert np.allclose(places[0], e[:5].mean(axis=0), atol=1e-3)  # p0 counts once in the place
    groups = means.groups.with_row_index("at").sort("source")
    assert groups.select("resolution", "cell", "source", "language", "embedded").rows() == [
        (explorer.RESOLUTION, _cell(PARIS), "website", "fra_Latn", 2),
        (explorer.RESOLUTION, _cell(PARIS), "wikipedia", "eng_Latn", 4),
    ]
    reduced = means.reduced[groups["at"].to_numpy()].astype(np.float32)
    assert means.reduced.dtype == np.float16
    assert np.allclose(reduced[0, :8], e[[0, 1]].mean(axis=0) - centre, atol=1e-3)
    assert np.allclose(reduced[1, :8], e[[0, 2, 3, 4]].mean(axis=0) - centre, atol=1e-3)


def test_one_place_has_no_pca_and_an_unmatched_shard_is_skipped(tmp_path):
    e = np.eye(8, dtype=np.float32)
    texts = _texts([_paris(f"p{i}") for i in range(5)])
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [(f"p{i}", e[i]) for i in range(5)])
    _shard(emb, "train-00001.parquet", [("unknown", e[0])])  # no relevant text has this key
    places = _means(texts, emb, IDENTITY).places
    colours, alike = explorer.full_places(places)[explorer.RESOLUTION]
    assert colours.height == 0
    assert alike.shape == (0, explorer.PLACE_DIMS)


def test_places_with_too_few_texts_are_left_out(tmp_path):
    e = np.eye(8, dtype=np.float32)
    texts = _texts([_paris("a"), _paris("b")])
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [("a", e[0]), ("b", e[1])])
    means = _means(texts, emb, IDENTITY)
    cells, vectors = means.places[explorer.RESOLUTION]
    assert cells == []
    assert vectors.shape == (0, 8)
    assert means.groups["embedded"].to_list() == [2]  # a filter's places pool their groups: none is dropped


def test_each_resolution_column_holds_cells_of_that_resolution():
    sentences = pl.DataFrame(
        {"lat": [PARIS[0], LYON[0]], "lon": [PARIS[1], LYON[1]], "cell": [_cell(PARIS), _cell(LYON)]}
    )
    out = explorer.with_resolutions(sentences)
    for r in explorer.RESOLUTIONS:
        if r != explorer.RESOLUTION:
            column = out[f"cell_r{r}"].to_list()
            assert [h3.get_resolution(c) for c in column] == [r, r]
    assert out["cell"].to_list() == [_cell(PARIS), _cell(LYON)]


def test_the_data_readme_is_a_folder_readme_without_a_card_header():
    readme = explorer.DATA_CARD.format(revision="abc1234", resolution=4, sentences=10)
    assert not readme.startswith("---")
    assert readme.startswith("# Corpus Explorer data")


def test_the_data_card_names_every_file_the_build_writes():
    card = explorer.DATA_CARD.format(revision="abc1234", resolution=4, sentences=10)
    files = ("cells", "sentences", "breakdown", "places")
    for name in (
        *(f"{f}.parquet" for f in files),
        "index.faiss",
        "places.npy",
        "breakdown.npy",
        "manifest.json",
    ):
        assert f"`{name}`" in card


def test_publish_data_never_pushes_data_that_breaks_its_contracts(fake_hub, tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"revision": "b9975a6", "resolution": 4, "sentences": 1})
    )
    pl.DataFrame({"id": [1], "lat": [91.0], "lon": [0.0]}).write_parquet(tmp_path / "sentences.parquet")
    with pytest.raises(ContractError, match=r"sentences\.parquet: lat: 1 outside \[-90, 90\]"):
        explorer.publish_data(tmp_path)
    assert fake_hub.requests == []


def test_cap_of_no_group_is_one():
    # Found by the property tests: a pool with no text to sample (all short, or none with a vector).
    assert explorer.cap(np.array([], dtype=np.int64), 10) == 1


def test_a_release_with_no_text_to_sample_gives_an_empty_sample(release):
    rows = explorer.relevant(release, release / "scratch").with_columns(text=pl.lit("Short."))
    sample = explorer.sample(rows, release / "embeddings", release / "scratch", target=5)
    assert sample.height == 0
    assert sample.columns == list(explorer.SENTENCE_COLUMNS)


def _place_pca(means: np.ndarray) -> np.ndarray:
    """The places' principal component scores, computed directly: what ``_pca_places`` should find."""
    unit = means / np.linalg.norm(means, axis=1, keepdims=True)
    centred = unit - unit.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    return centred @ axes[: int((spread > 1e-6 * spread[0]).sum())].T


def test_place_pca_without_two_places_is_empty():
    colours, alike = explorer._pca_places(["a"], np.ones((1, 4)))
    assert colours.schema == {"cell": pl.String, "r": pl.UInt8, "g": pl.UInt8, "b": pl.UInt8}
    assert alike.shape == (0, explorer.PLACE_DIMS)
    assert alike.dtype == np.float16


def test_place_pca_colours_and_vectors_follow_the_principal_axes():
    means = np.random.default_rng(0).normal(size=(6, 8))
    colours, alike = explorer._pca_places(list("abcdef"), means)
    scores = _place_pca(means)
    rgb = np.round(stats.unit_scale(scores[:, :3]) * 255)
    assert colours.schema == {"cell": pl.String, "r": pl.UInt8, "g": pl.UInt8, "b": pl.UInt8}
    assert colours["cell"].to_list() == list("abcdef")
    assert colours.select("r", "g", "b").to_numpy().tolist() == rgb.tolist()
    assert colours["r"].max() == 255
    assert alike.dtype == np.float16
    assert alike.shape == scores.shape == (6, 5)  # six centred places span five axes
    np.testing.assert_allclose(np.linalg.norm(alike.astype(float), axis=1), 1, atol=1e-3)
    cosines = scores @ scores.T / np.outer(*[np.linalg.norm(scores, axis=1)] * 2)
    np.testing.assert_allclose(alike.astype(float) @ alike.T.astype(float), cosines, atol=2e-3)


def test_place_pca_ignores_each_mean_vectors_length():
    means = np.random.default_rng(1).normal(size=(5, 8))
    lengths = np.array([[1.0], [3.0], [0.5], [7.0], [2.0]])
    plain, scaled = (
        explorer._pca_places(list("abcde"), means),
        explorer._pca_places(list("abcde"), means * lengths),
    )
    assert plain[0].equals(scaled[0])
    np.testing.assert_array_equal(plain[1], scaled[1])


def test_place_pca_of_two_places_has_one_axis_and_pads_the_colours():
    colours, alike = explorer._pca_places(["a", "b"], np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    assert alike.shape == (2, 1)
    assert sorted(colours["r"].to_list()) == [0, 255]
    assert colours["g"].to_list() == colours["b"].to_list() == [0, 0]


def test_publish_data_checks_each_file_as_its_own_table(fake_hub, tmp_path):
    """cells, sentences, places...: separate tables, so their schemas may differ."""
    (tmp_path / "manifest.json").write_text(
        json.dumps({"revision": "b9975a6", "resolution": 4, "sentences": 1})
    )
    parquet.save(tmp_path / "cells.parquet", pl.DataFrame({"cell": ["a"], "n": [1]}))
    parquet.save(tmp_path / "sentences.parquet", pl.DataFrame({"id": [1], "lat": [1.0], "lon": [2.0]}))
    explorer.publish_data(tmp_path)
    assert {"explorer/cells.parquet", "explorer/sentences.parquet"} <= fake_hub.files(
        explorer.DATA_REPO, "refs/pr/1"
    ).keys()


def test_build_keeps_to_its_target_and_can_rebuild_into_a_new_nested_folder(release, tmp_path):
    out = tmp_path / "builds" / "space-data"  # neither folder exists yet
    for _ in range(2):  # a second build overwrites the first
        manifest = explorer.build(release, out, revision=Revision("abc123"), target=3, factory="IVF1,Flat")
    assert manifest["sentences"] < 6  # the sample keeps near the target, not every relevant sentence
    assert (out / "manifest.json").read_text() == json.dumps(manifest, indent=1)
    assert manifest["areas"] == {str(r): geo.cell_area_km2(r) for r in explorer.RESOLUTIONS}
    assert list(manifest["areas"]) == ["2", "3", "4", "5", "6"]


def test_a_text_of_exactly_min_chars_is_sampled(release):
    rows = explorer.relevant(release, release / "scratch").with_columns(text=pl.lit("x" * explorer.MIN_CHARS))
    assert explorer.sample(rows, release / "embeddings", release / "scratch", target=5).height > 0


def test_the_map_s_own_resolution_is_the_cell_column():
    assert explorer.cell_column(explorer.RESOLUTION) == "cell"
    assert explorer.cell_column(explorer.RESOLUTION - 1) == f"cell_r{explorer.RESOLUTION - 1}"


def test_principal_axes_centre_the_vectors_and_come_main_axis_first(tmp_path):
    # Far from the origin, spread along x: centred, the main axis is x, not the offset's y.
    vectors = np.array([[-5.0, 100.0], [5.0, 100.0], [0.0, 100.5]])
    centre, axes = explorer.principal_axes(vectors, tmp_path / "centred.npy")
    assert np.allclose(centre, [0.0, 100.0 + 0.5 / 3])
    assert np.allclose(np.abs(axes[:, 0]), [1.0, 0.0])
    assert axes.dtype == np.float32


@pytest.mark.parametrize("places", [6, 16, 17, 500])
def test_the_axes_of_the_places_are_those_of_all_their_vectors(places):
    rows = np.random.default_rng(0).normal(size=(places, 8)).astype(np.float32)
    square = explorer._square(rows)
    assert len(square) == (8 if places > 16 else places)
    _, spread, axes = np.linalg.svd(rows, full_matrices=False)
    _, less, same = np.linalg.svd(square, full_matrices=False)
    assert less.astype(np.float32).tolist() == spread.tolist()
    assert same.astype(np.float32).tolist() == axes.tolist()


def test_a_place_short_of_vectors_is_left_out_though_it_has_enough_texts(tmp_path):
    texts = _texts([_paris(f"p{i}") for i in range(5)])
    emb = tmp_path / "embeddings"
    _shard(emb, "train-00000.parquet", [(f"p{i}", np.eye(8)[i]) for i in range(4)])
    assert _means(texts, emb, IDENTITY).places[explorer.RESOLUTION][0] == []


def test_the_size_of_the_pieces_never_changes_the_means(tmp_path, monkeypatch):
    texts = _texts([_paris(f"p{i}") for i in range(7)] + [_lyon(f"l{i}") for i in range(6)])
    emb = tmp_path / "embeddings"
    vectors = np.random.default_rng(0).normal(size=(13, 8))
    _shard(emb, "train-00000.parquet", list(zip([f"p{i}" for i in range(7)], vectors, strict=False)))
    _shard(emb, "train-00001.parquet", [(f"l{i}", vectors[7 + i]) for i in range(6)])
    whole = _means(texts, emb, IDENTITY)
    monkeypatch.setattr(explorer, "TEXTS_AT_A_TIME", 2)
    pieces = _means(texts, emb, IDENTITY)
    (cells, means), (same, again) = (m.places[explorer.RESOLUTION] for m in (whole, pieces))
    assert cells == same == sorted([_cell(PARIS), _cell(LYON)])
    assert np.array_equal(means, again)


def test_publish_data_writes_its_readme_and_names_the_revision(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(hub, "publish_snapshot", lambda *args, **options: sent.append(args) or "url")
    manifest = {"revision": "b9975a6eb6a3", "resolution": 4, "sentences": 7}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert explorer.publish_data(tmp_path) == "url"
    card = explorer.DATA_CARD.format(revision="b9975a6", resolution=4, sentences=7)
    assert (tmp_path / "README.md").read_text() == card
    assert sent == [(tmp_path, explorer.DATA_REPO, "explorer/: Space data from the corpus at b9975a6")]


def test_publish_app_sends_the_app_folder(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(hub, "publish_space", lambda *args: sent.append(args) or "url")
    assert explorer.publish_app(tmp_path) == "url"
    assert sent == [(tmp_path, explorer.SPACE, explorer.APP)]


def _without_lyon(release: Path) -> None:
    """The release before Lyon's texts were embedded."""
    path = release / "embeddings" / "train-00000.parquet"
    lyon = [sha256_text(TEXTS[key]) for key in ("c1", "c2")]
    table = pq.read_table(path)
    kept = [key not in lyon for key in table.column("text_sha256").to_pylist()]
    pq.write_table(table.filter(pa.array(kept)), path)


def test_build_counts_zero_where_no_text_has_a_vector(release, tmp_path):
    _without_lyon(release)
    out = tmp_path / "space-data"
    explorer.build(release, out, revision=Revision("abc123"), target=10, factory="IVF1,Flat")
    cells = pl.read_parquet(out / "cells.parquet")
    assert dict(cells.select("cell", "sampled").iter_rows()) == {_cell(PARIS): 4, _cell(LYON): 0}
    breakdown = pl.read_parquet(out / "breakdown.parquet")
    lyon = breakdown["cell"] == _cell(LYON)
    assert breakdown.filter(lyon)["embedded"].to_list() == [0, 0]
    assert not np.load(out / "breakdown.npy")[lyon.to_numpy()].any()


def test_build_numbers_the_places_of_every_resolution_in_one_run(release, tmp_path, monkeypatch):
    monkeypatch.setattr(explorer, "PLACE_MIN", 1)
    fitted = []
    principal_axes = explorer.principal_axes
    monkeypatch.setattr(
        explorer, "principal_axes", lambda v, path: fitted.append(v) or principal_axes(v, path)
    )
    out = tmp_path / "space-data"
    explorer.build(release, out, revision=Revision("abc123"), target=10, factory="IVF1,Flat")
    places = pl.read_parquet(out / "places.parquet")
    assert places["at"].to_list() == list(range(2 * len(explorer.RESOLUTIONS)))  # Paris and Lyon in each
    assert places["resolution"].to_list() == [r for r in explorer.RESOLUTIONS for _ in range(2)]
    assert len(np.load(out / "places.npy")) == places.height
    # The axes are those of the sample's texts, not of their translations.
    sampled = pl.read_parquet(out / "sentences.parquet")["id"]
    np.testing.assert_allclose(fitted[0], [_vector(key, explorer.TEXT) for key in sampled], atol=1e-3)


def test_breakdown_places_each_row_at_its_own_resolution(release):
    rows = explorer.breakdown(explorer.relevant(release, release))
    assert [h3.get_resolution(cell) for cell in rows["cell"]] == rows["resolution"].to_list()
    assert rows["resolution"].unique().sort().to_list() == list(explorer.RESOLUTIONS)


def test_the_index_compares_vectors_by_inner_product():
    ids = np.arange(2)
    index = explorer.index(np.array([[1.0, 0.0], [3.0, 3.0]], np.float32), ids, "IVF1,Flat")
    scores, found = index.search(np.array([[1.0, 0.0]], np.float32), 2)
    assert found.tolist() == [[1, 0]]  # the longer vector first, though the other is the nearest
    assert scores.tolist() == [[3.0, 1.0]]


def test_the_rotation_makes_the_compression_as_close_as_the_one_faiss_trains():
    drawn = np.random.default_rng(0)
    # Values that go together lie in different halves: only a rotation can bring them together.
    vectors = (drawn.normal(size=(2000, 4)) @ drawn.normal(size=(4, 8))).astype(np.float32)
    ids = np.arange(len(vectors))

    def loss(index: faiss.Index) -> float:
        return float(((index.sa_decode(index.sa_encode(vectors)) - vectors) ** 2).sum())

    plain, theirs = (faiss.index_factory(8, name) for name in ("PQ2", "OPQ2,PQ2"))
    plain.train(vectors)
    theirs.train(vectors)
    ours = explorer.index(vectors, ids, "OPQ2,IVF1,PQ2")
    assert isinstance(ours, faiss.IndexPreTransform)
    opq = faiss.downcast_VectorTransform(ours.chain.at(0))
    assert isinstance(opq, faiss.OPQMatrix)
    rotation = faiss.vector_to_array(opq.A).reshape(8, 8)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(8), atol=1e-5)
    assert loss(ours) < 1.1 * loss(theirs) < 0.5 * loss(plain)


def test_place_pca_tells_apart_places_that_differ_very_little():
    means = np.array([[1.0, 0.0, 0.0], [1.0, 1e-4, 0.0], [1.0, 0.0, 2e-4]])
    _, alike = explorer._pca_places(list("abc"), means)
    assert alike.shape == (3, 2)


def test_a_short_key_is_the_first_half_of_the_sha256():
    sha256 = "0123456789abcdef" * 2 + "f" * 32
    key = pl.DataFrame({"sha256": [sha256]}).select(explorer.short_key("sha256")).to_series()
    assert (key.dtype, key.item()) == (pl.UInt128, int(sha256[:32], 16))


def test_a_build_keeps_its_temporary_files_in_the_release_and_deletes_them(release, tmp_path, monkeypatch):
    seen = []

    def build(folder, scratch, *_, **settings):
        seen.append((scratch.parent, scratch.name.partition("-")[0], scratch.is_dir(), settings))

    monkeypatch.setattr(explorer, "_build", build)
    explorer.build(release, tmp_path / "out", Revision("abc123"), 10, "IVF1,Flat")
    assert seen == [(release, "explorer", True, {"target": 10, "factory": "IVF1,Flat"})]
    assert not list(release.glob("explorer-*"))


def test_the_data_replaces_every_kind_of_file_of_an_older_build(fake_hub, tmp_path):
    old = ("cells.parquet", "places.npy", "index.faiss")
    kept = {"README.md": b"the corpus", "explorer/notes.txt": b"by hand"}
    fake_hub.publish(explorer.DATA_REPO, kept | {f"explorer/{name}": b"" for name in old})
    (tmp_path / "manifest.json").write_text(
        json.dumps({"revision": "b9975a6eb6a3", "resolution": 4, "sentences": 7})
    )
    explorer.publish_data(tmp_path)
    sent = fake_hub.files(explorer.DATA_REPO, "refs/pr/1")
    assert sent.keys() == {*kept, "explorer/README.md", "explorer/manifest.json"}


def _spread() -> np.ndarray:
    """Vectors away from the origin, longer on some axes, and turned."""
    rng = np.random.default_rng(5)
    turn = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    return ((rng.normal(size=(600, 8)) * np.arange(8, 0, -1)) @ turn + 3).astype(np.float32)


def test_the_index_is_the_same_at_each_build_and_holds_every_vector_once(monkeypatch, steps):
    vectors = _spread()
    ids = np.arange(len(vectors)) * 3
    monkeypatch.setattr(explorer, "TRAIN", 300)  # picked among the vectors
    whole = faiss.serialize_index(explorer.index(vectors, ids, "OPQ2,IVF2,PQ2x4"))
    assert np.array_equal(whole, faiss.serialize_index(explorer.index(vectors, ids, "OPQ2,IVF2,PQ2x4")))
    monkeypatch.setattr(explorer, "ADDED", 250)  # in three parts
    parts = explorer.index(vectors, ids, "OPQ2,IVF2,PQ2x4")
    assert parts.ntotal == len(vectors)
    flat = explorer.index(vectors, ids, "IVF1,Flat")
    distances, found = flat.search(vectors, len(vectors))
    assert (np.sort(found, axis=1) == ids).all()
    assert np.allclose(distances[:, 0], (vectors @ vectors.T).max(axis=1), rtol=1e-4)
    assert {
        "rounds of training of the rotation of the search index: started, 50 to do",
        "training of the search index: started",
        "parts of the search index: started, 3 to do",
    } <= steps()


def test_the_rotation_is_ready_to_use_and_does_not_depend_on_where_the_vectors_are():
    vectors = _spread()
    turned = []
    for moved in (vectors, vectors + 50):
        opq = faiss.OPQMatrix(8, 2)
        explorer._train_rotation(opq, moved)
        assert opq.is_trained
        assert opq.is_orthonormal
        turned.append(faiss.vector_to_array(opq.A).reshape(8, 8))
    assert np.allclose(turned[0] @ turned[0].T, np.eye(8), atol=1e-4)
    assert np.allclose(*turned, atol=0.05)


def test_the_centred_vectors_are_written_to_the_file_given(tmp_path):
    vectors = _spread()
    explorer.principal_axes(vectors, tmp_path / "centred.npy")
    assert np.allclose(np.load(tmp_path / "centred.npy"), vectors - vectors.mean(axis=0), atol=1e-4)
