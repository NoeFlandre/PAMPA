import json

import polars as pl
import pytest
from huggingface_hub import DatasetCard
from pampa_common import worldmap

from pampa_corpus.build import release
from pampa_corpus.publish import card, report, stac

TRANSLATION = {"distinct": 2, "model": "m/x", "revision": "r", "threshold": 0.9, "release": "s"}


def _write(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)


@pytest.fixture
def release_files(layout, monkeypatch):
    """The small release with everything the card reads: translations, EUNIS, WorldCover and maps."""
    for path in layout.out.glob("data/*/*/*.parquet"):
        pl.read_parquet(path).with_columns(
            translation=pl.lit("nllb"),
            translation_language="language",
            translation_flags=pl.lit(["truncated"]),
        ).write_parquet(path)
    for name, codes in (("eunis", ["T1", None, None]), ("worldcover", [10, 20, None])):
        labels = pl.DataFrame({"polygon_id": ["way/1", "way/2", "way/3"], f"max_{name}_share_code": codes})
        _write(layout.out / "polygons" / name / "train-0.parquet", labels)
    layout.work.mkdir(parents=True)
    (layout.work / "vectors.json").write_text('{"embeddings": 3, "embeddings_en": 1}')
    (layout.work / "translation.json").write_text(json.dumps(TRANSLATION))
    monkeypatch.setattr(
        report.themes,
        "render",
        lambda _work, _assets, corpus: card.Themes(corpus, "m", "p", 1, 1, [0.5, 0.2]),
    )
    return layout


def test_build_card(release_files):
    out = release_files.out
    readme = report.build_card(release_files, "me/data")
    assert readme == out / "README.md"
    text = readme.read_text()
    assert 'load_dataset("me/data"' in text
    assert f"* **Code.** {release.CODE_URL}" in text
    assert DatasetCard(text).data.to_dict()["pretty_name"] == "PAMPA Corpus"
    assert "**4 sentences in 2 languages about 2 places of OpenStreetMap.**" in text
    assert "4 sentences have an English translation" in text
    assert "`embeddings` holds 3 vectors" in text
    assert "The same model embeds the 1 distinct translations" in text
    assert "1 of the 3 polygons have a label" in text  # EUNIS
    assert "2 of the 3 polygons have a label" in text  # WorldCover
    for name in ["map.png", *report.SENTENCE_MAPS]:
        assert (out / "assets" / name).exists()
    assert (out / "assets" / "languages.png").exists()
    assert (out / "assets" / "areas.png").exists()
    assert json.loads((out / stac.PATH).read_text())["id"] == "me-data"
    assert f"]({stac.PATH})" in text
    assert (out / "assets" / "pipeline.svg").read_bytes() == report.HERO.read_bytes()
    assert text.index("# PAMPA Corpus") < text.index("](assets/pipeline.svg)")
    assert report.partitions(out) == [("website", "eng_Latn"), ("wikipedia", "fra_Latn")]


@pytest.mark.parametrize("missing", ["vectors.json", "translation.json"])
def test_build_card_refuses_a_release_without_all_its_numbers(release_files, missing):
    """A card without one of its sections is never published."""
    (release_files.work / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        report.build_card(release_files, "me/data")


def test_hero_is_the_pipeline_drawing_of_tools_hero():
    assert 'viewBox="0 0 1460 420"' in report.HERO.read_text()  # common/tools/hero: the corpus canvas


def test_hero_alt_text_walks_the_pipeline():
    alt = card.hero_alt(88)
    assert "in 88 languages" in alt
    steps = [
        "OpenStreetMap polygons",
        "websites",
        "Wikipedia",
        "sentences",
        "LFM2.5",
        "NLLB",
        "Harrier",
        "Hub",
    ]
    assert [alt.index(step) for step in steps] == sorted(alt.index(step) for step in steps)
    assert "Harrier embeds the relevant sentences" in alt  # embedding.py embeds only those


def test_theme_context_renders_both_maps_and_counts_their_vectors(tmp_path, monkeypatch):
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    (work / "vectors.json").write_text('{"embeddings": 3}')
    calls = []

    def render(*given):
        calls.append(given)
        return card.Themes(given[-1], "m", "p", 1, 1, [])

    monkeypatch.setattr(report.themes, "render", render)
    both = [report.themes.LANDUSE, report.themes.ENGLISH_POOL]
    assert report.theme_context(work, out) == tuple(card.Themes(c, "m", "p", 1, 1, [], 3) for c in both)
    assert calls == [(work, out / "assets", corpus) for corpus in both]


def _translated(out, folder, rows):

    path = out / folder / "train-00000-of-00001.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema={
            "source": pl.String,
            "language": pl.String,
            "translation": pl.String,
            "translation_language": pl.String,
            "translation_flags": pl.List(pl.String),
        },
        orient="row",
    ).write_parquet(path)


def test_translation_context_reads_the_summary_and_the_shards(tmp_path):
    out, work = tmp_path / "out", tmp_path / "work"
    _translated(
        out,
        "data/wikipedia/fra_Latn",
        [
            ("wikipedia", "fra_Latn", "nllb", "fra_Latn", ["truncated"]),
            ("wikipedia", "fra_Latn", "nllb", "fra_Latn", []),
        ],
    )
    _translated(
        out,
        "data/website/hin_Deva",
        [
            ("website", "eng_Latn", "original", None, []),
            ("website", "hin_Deva", "nllb", "deu_Latn", ["empty", "truncated"]),
        ],
    )
    work.mkdir()
    (work / "translation.json").write_text(json.dumps(TRANSLATION))
    context = report.translation_context(out, work)
    assert context.kinds.rows() == [("nllb", 3), ("original", 1)]
    assert context.flags.rows() == [("truncated", 2, 2 / 3), ("empty", 1, 1 / 3)]
    assert (context.redetected, context.redetected_sentences) == (1, 1)
    assert (context.distinct, context.languages, context.model, context.revision, context.threshold) == (
        2,
        2,
        "m/x",
        "r",
        0.9,
    )


def test_translation_context_reads_its_files_by_their_exact_names(tmp_path, monkeypatch):

    names = []

    class Seen(type(tmp_path)):
        def __truediv__(self, name):
            names.append(name)
            return super().__truediv__(name)

    out, work = tmp_path / "out", tmp_path / "work"
    _translated(out, "data/wikipedia/fra_Latn", [("wikipedia", "fra_Latn", "nllb", "fra_Latn", [])])
    work.mkdir()
    (work / "translation.json").write_text(json.dumps(TRANSLATION))
    scanned, scan = [], pl.scan_parquet
    monkeypatch.setattr(pl, "scan_parquet", lambda path: scanned.append(path) or scan(path))
    report.translation_context(out, Seen(work))
    assert names == ["translation.json"]
    assert scanned == [out / "data" / "*" / "*" / "*.parquet"]


@pytest.mark.parametrize("name", ["eunis", "worldcover"])
def test_labelled_polygons_counts_those_with_a_label(tmp_path, name):
    labels = pl.DataFrame(
        {"polygon_id": ["way/1", "way/2", "way/3"], f"max_{name}_share_code": [10, None, 20]}
    )
    _write(tmp_path / "polygons" / name / "train-0.parquet", labels)
    assert report.labelled_polygons(tmp_path, name) == 2


def test_build_card_records_the_image_it_ran_from(release_files, monkeypatch):
    image = "cr.hf.co/noeflandre/pampa-corpus@sha256:" + "b" * 64
    monkeypatch.setenv("PAMPA_IMAGE", image)
    text = report.build_card(release_files, "me/data").read_text()
    assert f"* **Code.** {release.CODE_URL}, run from the container image `{image}`" in text


def test_draw_maps_draws_every_sentence_then_each_subset(tmp_path, monkeypatch):
    data = pl.LazyFrame(
        {
            "lat": [48.85, 45.76],
            "lon": [2.35, 4.83],
            "landuse": [True, False],
            "source": ["website", "wikipedia"],
        }
    )
    drawn = []
    monkeypatch.setattr(
        worldmap,
        "counts_map",
        lambda cells, values, path, label: drawn.append((path.name, int(values.sum()), label)),
    )
    report.draw_maps(data, tmp_path)
    label = "Sentences per H3 cell (resolution 5). Light grey: land with no sentence."
    assert drawn == [
        ("map.png", 2, label),
        ("map_landuse.png", 1, label),
        ("map_website.png", 1, label),
        ("map_description.png", 0, label),
        ("map_wikimedia.png", 1, label),
    ]


def test_labels_context_compares_both_rounds_and_writes_their_agreement(tmp_path):
    rows = pl.LazyFrame({"label_lfm25": ["yes", "no"], "label_gemma4": ["yes", "yes"]})
    labels = report.labels_context(rows, tmp_path)
    assert (labels.both_decided, labels.agree) == (2, 1)
    assert json.loads((tmp_path / "labels" / "agreement.json").read_text())["disagree"] == 1
