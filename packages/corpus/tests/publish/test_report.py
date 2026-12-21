import json
import struct
from dataclasses import replace

import polars as pl
from huggingface_hub import DatasetCard

from pampa_corpus.build import release
from pampa_corpus.label import attach
from pampa_corpus.publish import card, report, stac


def test_build_card(layout):
    readme = report.build_card(layout, "me/data")
    assert readme == layout.out / "README.md"
    text = readme.read_text()
    assert 'load_dataset("me/data"' in text
    assert f"* **Code.** {release.CODE_URL}" in text
    assert DatasetCard(text).data.to_dict()["pretty_name"] == "PAMPA Corpus"
    assert "**4 sentences in 2 languages about 2 places of OpenStreetMap.**" in text
    assert "regardless of the labels:" in text
    for name in ["map.png", *report.SENTENCE_MAPS]:
        assert (layout.out / "assets" / name).exists()
    assert (layout.out / "assets" / "languages.png").exists()
    assert (layout.out / "assets" / "areas.png").exists()
    assert json.loads((layout.out / stac.PATH).read_text())["id"] == "me-data"
    assert f"]({stac.PATH})" in text
    assert (layout.out / "assets" / "pipeline.png").read_bytes()[:4] == b"\x89PNG"
    assert text.index("# PAMPA Corpus") < text.index("](assets/pipeline.png)")
    assert report.partitions(layout.out) == [("website", "eng_Latn"), ("wikipedia", "fra_Latn")]


def test_plain_card_uses_plain_hero(layout):
    report.build_card(layout, "me/data")
    assert (layout.out / "assets" / "pipeline.png").read_bytes() == report.HERO.read_bytes()


def test_hero_is_the_pipeline_drawing_of_tools_hero():
    width, height = struct.unpack(">II", report.HERO.read_bytes()[16:24])
    assert (width, height) == (2920, 840)  # common/tools/hero: a 1460 x 420 canvas at twice the size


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


def test_theme_context_renders_each_computed_pca_and_counts_its_vectors(tmp_path, monkeypatch):
    work, out = tmp_path / "work", tmp_path / "out"
    assert report.theme_context(work, out) == ()
    (work / "themes" / "english").mkdir(parents=True)
    (work / "themes" / "english" / "summary.json").write_text("{}")
    folder = out / report.themes.ENGLISH.folder
    folder.mkdir(parents=True)
    pl.DataFrame({"text_sha256": ["a", "b", "c"]}).write_parquet(folder / "train-00000-of-00001.parquet")
    rendered = card.Themes(report.themes.ENGLISH, "m", "p", 1, 1, [])
    calls = []
    monkeypatch.setattr(
        report.themes, "render", lambda w, assets, corpus: calls.append((w, assets, corpus)) or rendered
    )
    assert report.theme_context(work, out) == (replace(rendered, vectors=3),)
    assert calls == [(work, out / "assets", report.themes.ENGLISH)]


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
    assert report.translation_context(out, work) is None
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
    meta = {"distinct": 2, "model": "m/x", "revision": "r", "threshold": 0.9, "release": "s"}
    (work / "translation.json").write_text(json.dumps(meta))
    context = report.translation_context(out, work)
    assert context is not None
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
    meta = {"distinct": 1, "model": "m/x", "revision": "r", "threshold": 0.9, "release": "s"}
    (work / "translation.json").write_text(json.dumps(meta))
    scanned, scan = [], pl.scan_parquet
    monkeypatch.setattr(pl, "scan_parquet", lambda path: scanned.append(path) or scan(path))
    assert report.translation_context(out, Seen(work)) is not None
    assert names == ["translation.json"]
    assert scanned == [out / "data" / "*" / "*" / "*.parquet"]


def test_extras_context_counts_the_eunis_labels(tmp_path, monkeypatch):

    out = tmp_path / "out"
    assert report.extras_context(out) is None
    (out / "polygons" / "eunis").mkdir(parents=True)
    pl.DataFrame(
        {"polygon_id": ["way/1", "way/2", "way/3"], "max_eunis_share_code": ["T1", None, "C1"]}
    ).write_parquet(out / "polygons" / "eunis" / "train-0.parquet")
    assert report.extras_context(out) == report.card.Extras(labelled=2)


def test_build_card_adds_the_eunis_labels(layout):

    for folder in ("embeddings", "polygons/eunis"):
        (layout.out / folder).mkdir(parents=True)
    pl.DataFrame({"id": ["a"]}).write_parquet(layout.out / "embeddings" / "train-0.parquet")
    pl.DataFrame({"polygon_id": ["way/1"], "max_eunis_share_code": ["T1"]}).write_parquet(
        layout.out / "polygons" / "eunis" / "train-0.parquet"
    )
    text = report.build_card(layout, "me/data").read_text()
    assert "## EUNIS labels" in text
    assert "1 of the 3 polygons have a label" in text


def test_english_context_counts_the_vectors(tmp_path, monkeypatch):

    out = tmp_path / "out"
    assert report.english_context(out) is None
    (out / "embeddings_en").mkdir(parents=True)
    pl.DataFrame({"id": ["a", "b"]}).write_parquet(out / "embeddings_en" / "train-0.parquet")
    scanned, scan = [], pl.scan_parquet
    monkeypatch.setattr(pl, "scan_parquet", lambda path: scanned.append(path) or scan(path))
    assert report.english_context(out) == report.card.English(embedded=2)
    assert [str(p.relative_to(out)) for p in scanned] == ["embeddings_en/*.parquet"]


def test_build_card_adds_the_english_vectors(layout):

    (layout.out / "embeddings_en").mkdir(parents=True)
    pl.DataFrame({"id": ["a"]}).write_parquet(layout.out / "embeddings_en" / "train-0.parquet")
    text = report.build_card(layout, "me/data").read_text()
    assert "**Embeddings of the English translations.** The same model embeds the 1 distinct" in text


def test_build_card_records_the_image_it_ran_from(layout, monkeypatch):
    image = "cr.hf.co/noeflandre/pampa-corpus@sha256:" + "b" * 64
    monkeypatch.setenv("PAMPA_IMAGE", image)
    text = report.build_card(layout, "me/data").read_text()
    assert f"* **Code.** {release.CODE_URL}, run from the container image `{image}`" in text


def test_worldcover_context_counts_the_worldcover_labels(tmp_path):
    out = tmp_path / "out"
    assert report.worldcover_context(out) is None
    (out / "polygons" / "worldcover").mkdir(parents=True)
    pl.DataFrame(
        {"polygon_id": ["way/1", "way/2", "way/3"], "max_worldcover_share_code": [10, None, None]}
    ).write_parquet(out / "polygons" / "worldcover" / "train-0.parquet")
    assert report.worldcover_context(out) == report.card.WorldCover(labelled=1)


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
        report.worldmap,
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
    for name, decision in ((attach.CURRENT, ["yes", "no"]), (attach.GEMMA, ["yes", "yes"])):
        (tmp_path / attach.folder(name)).mkdir(parents=True)
        table = pl.DataFrame({"id": ["a", "b"], "decision": decision, "failure": [None, None]})
        table.with_columns(pl.col("failure").cast(pl.String)).write_parquet(
            tmp_path / attach.folder(name) / "decisions.parquet"
        )

    labels = report.labels_context(tmp_path)

    assert labels is not None
    assert (labels.both_decided, labels.agree) == (2, 1)
    assert json.loads((tmp_path / "labels" / "agreement.json").read_text())["disagree"] == 1


def test_labels_context_is_none_without_both_rounds(tmp_path):
    assert report.labels_context(tmp_path) is None


def test_build_card_gives_the_card_every_context_read_from_the_release(layout, monkeypatch):
    calls = {}
    for name in ("labels", "theme", "translation", "extras", "english", "worldcover"):
        monkeypatch.setattr(
            report, f"{name}_context", lambda *paths, name=name: calls.setdefault(name, paths) and name
        )
    rendered = []
    monkeypatch.setattr(card, "render", lambda context: rendered.append(context) or "card")
    monkeypatch.setattr(report.citation, "write", lambda context, out: None)
    report.build_card(layout, "me/data")
    (context,) = rendered
    assert (context.labels, context.themes, context.translation) == ("labels", "theme", "translation")
    assert (context.extras, context.english, context.worldcover) == ("extras", "english", "worldcover")
    out, work = layout.out, layout.work
    assert calls == {
        "labels": (out,),
        "theme": (work, out),
        "translation": (out, work),
        "extras": (out,),
        "english": (out,),
        "worldcover": (out,),
    }
