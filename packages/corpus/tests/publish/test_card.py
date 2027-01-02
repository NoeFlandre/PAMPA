import os
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import DatasetCard
from pampa_common.skeleton import changes, missing_legends

from pampa_corpus import pca
from pampa_corpus.publish import card, themes
from pampa_corpus.tables import LICENSES
from tests.conftest import LABELS


def test_fmt_and_pct():
    assert card.fmt(1234567) == "1,234,567"
    assert card.pct(0.1234) == "12.3%"


def test_table():
    df = pl.DataFrame({"a": ["x", "y"], "b": [1000, 2]})
    out = card.table(df, {"a": ("Source", str), "b": ("Rows", card.fmt)})
    assert out == "| Source | Rows |\n|---|---:|\n| x | 1,000 |\n| y | 2 |"


def test_configs_give_one_config_per_kind_of_table():
    configs = card.configs(("lfm25-dspark-p2fb4856", "gemma4-e4b-p2fb4856"))
    assert [c["config_name"] for c in configs] == [
        "sentences",
        "labels_lfm25",
        "labels_gemma4",
        "shapes",
    ]
    assert configs[0]["default"] is True
    assert [c["data_files"][0]["path"] for c in configs] == [
        [
            "data/wikipedia/*/*.parquet",
            "data/wikivoyage/*/*.parquet",
            "data/website/*/*.parquet",
            "data/osm_description/*/*.parquet",
        ],
        "labels/lfm25/decisions.parquet",
        "labels/gemma4/decisions.parquet",
        "polygons/shapes/*.parquet",
    ]


def test_the_sentences_config_lists_every_source_once():
    assert sorted(card.SOURCES) == sorted(LICENSES)


def test_folder_configs():
    assert card.folder_configs(("labels/r/embeddings", "polygons/eunis")) == [
        {
            "config_name": "embeddings",
            "data_files": [{"split": "train", "path": "labels/r/embeddings/*.parquet"}],
        },
        {"config_name": "eunis", "data_files": [{"split": "train", "path": "polygons/eunis/*.parquet"}]},
    ]
    assert card.folder_configs(()) == []


@pytest.mark.parametrize(
    ("n", "label"),
    [
        (0, "n<1K"),
        (999, "n<1K"),
        (1000, "1K<n<10K"),
        (99_999_999, "10M<n<100M"),
        (10**8, "100M<n<1B"),
        (10**9, "1B<n<10B"),
    ],
)
def test_size_category(n, label):
    assert card.size_category(n) == label


def test_iso_codes():
    assert card.iso_codes(["fra_Latn", "fra_Cyrl", "und_Zzzz", "eng_Latn"]) == ["eng", "fra"]


def _themes(corpus, texts, hexagons, vectors=0):
    return card.Themes(
        corpus=corpus,
        model="org/model",
        prompt="Instruct: x\nQuery: ",
        texts=texts,
        hexagons=hexagons,
        explained=[0.4, 0.2, 0.1],
        vectors=vectors,
    )


def _context():
    by_source = pl.DataFrame(
        {
            "source": ["wikipedia", "total"],
            "sentences": [10, 10],
            "words": [50, 50],
            "polygons": [3, 3],
            "languages": [1, 1],
            "regions": [2, 2],
            "landuse": [0.4, 0.4],
            "lfm_failed": [0.1, 0.1],
            "gemma": [0.45, 0.45],
            "gemma_failed": [0.05, 0.05],
        }
    )
    translation = card.Translation(
        kinds=pl.DataFrame({"translation": ["nllb", "original"], "sentences": [7, 3]}),
        flags=pl.DataFrame({"flag": ["truncated"], "sentences": [1], "share": [1 / 7]}),
        distinct=6,
        languages=2,
        redetected=1,
        redetected_sentences=3,
        model="facebook/nllb-200-3.3B",
        revision="1a07f7d195896b2114afcb79b7b57ab512e7b43e",
        threshold=0.9,
    )
    return card.Context(
        repo_id="me/data",
        by_source=by_source,
        continents=pl.DataFrame({"continent": ["Europe", None], "sentences": [10, 1], "polygons": [3, 1]}),
        partitions=[("wikipedia", "fra_Latn")],
        polygons=7,
        areas=pl.DataFrame({"p10": [10.0], "p25": [25.0], "p50": [500.0], "p75": [20_000.0], "p90": [3e6]}),
        code_url="https://github.com/me/code",
        labels=LABELS,
        themes=(_themes(themes.LANDUSE, 1234, 56, 987), _themes(themes.ENGLISH_POOL, 1111, 44, 987)),
        translation=translation,
        extras=card.Extras(labelled=6),
        worldcover=card.WorldCover(labelled=5),
        english=card.English(embedded=4),
    )


def test_render_is_a_valid_card():
    text = card.render(_context())
    meta = DatasetCard(text).data.to_dict()
    assert meta["license"] == ["odbl", "cc-by-sa-4.0", "other", "cc0-1.0", "cc-by-2.0", "cc-by-4.0"]
    assert meta["language"] == ["fra"]
    assert meta["size_categories"] == ["n<1K"]
    assert [c["config_name"] for c in meta["configs"]] == [
        "sentences",
        "labels_lfm25",
        "labels_gemma4",
        "shapes",
        "embeddings",
        "eunis",
        "worldcover",
        "embeddings_en",
    ]
    assert "# PAMPA Corpus" in text
    assert "| wikipedia | 10 | 50 | 3 | 1 | 2 | 40.0% |" in text
    assert "**total**" in text
    assert 'load_dataset("me/data", data_files="data/*/fra_Latn/*.parquet", split="train")' in text
    assert 'pl.col("label_lfm25") == "yes"' in text
    assert "$" not in text.replace("$ ", "")


def test_card_keeps_the_top_short_the_detail_maps_folded_and_no_emoji():
    """The card opens like the other PAMPA cards: plain links, then the main map; detail maps fold away."""
    text = card.render(_context())
    top = text[: text.index("## How to use it")]
    assert "\N{WORLD MAP}" not in text
    assert "\N{BAR CHART}" not in text
    assert "[**Corpus Explorer**]" in top
    assert "[**PAMPA Assessment**]" in top
    maps = text.index("<summary>Maps per source and of the relevant sentences</summary>")
    assert maps < text.index("](assets/map_website.png)") < text.index("</details>", maps)


def test_parts():
    assert card.parts("<!-- a -->\nx\n\n<!-- b -->\n y\n") == {"a": "x\n", "b": " y"}


def test_example_language_prefers_french_else_first():
    def example(partitions):
        ctx = _context()
        text = card.render(replace(ctx, partitions=partitions))
        return text.split('load_dataset("me/data", data_files="data/*/')[1].split("/")[0]

    assert example([("s", "deu_Latn"), ("s", "fra_Latn")]) == "fra_Latn"
    assert example([("s", "eng_Latn"), ("s", "deu_Latn")]) == "deu_Latn"


@pytest.mark.parametrize(
    ("m2", "text"),
    [
        (12.3, "12 m²"),
        (9_999, "9,999 m²"),
        (10_000, "1.0 ha"),
        (523_000, "52.3 ha"),
        (520_501, "52.1 ha"),
        (1_000_000, "1.0 km²"),
        (3_477_486_032_789.2, "3,477,486.0 km²"),
    ],
)
def test_area(m2, text):
    assert card.area(m2) == text


@pytest.mark.parametrize(
    ("template", "parts"),
    [
        (card.THEMES_TEMPLATE, card.THEME_PARTS),
        (card.TRANSLATION_TEMPLATE, card.TRANSLATION_PARTS),
        (card.EXTRAS_TEMPLATE, card.EXTRAS_PARTS),
        (card.ENGLISH_TEMPLATE, card.ENGLISH_PARTS),
        (card.WORLDCOVER_TEMPLATE, card.WORLDCOVER_PARTS),
    ],
)
def test_a_template_has_every_part(template, parts):
    assert tuple(card.parts(template.read_text())) == parts


def test_the_english_map_leaves_out_the_translations_the_card_names():
    assert pca.DROPPED_FLAGS == ("length_ratio_outlier", "wrong_language")
    names = " or ".join(f"`{flag}`" for flag in pca.DROPPED_FLAGS)
    assert f"It leaves out the translations flagged {names}." in card.render(_context())


def test_variance_names_each_axis_share_in_order():
    assert card._variance(_context().themes[0]) == "40.0%, 20.0% and 10.0%"


SNAPSHOT = Path(__file__).parents[1] / "data" / "card_snapshot.md"


def test_the_card_matches_its_snapshot():
    """Every word of the card, so no other test here repeats what it says.

    Regenerate with ``UPDATE_SNAPSHOTS=1`` after reviewing a change.
    """
    text = card.render(_context())
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_text(text)
    assert text == SNAPSHOT.read_text()


def test_headline_counts_languages_not_their_scripts():
    partitions = [
        ("wikipedia", "srp_Cyrl"),
        ("wikipedia", "srp_Latn"),
        ("website", "fra_Latn"),
        ("website", "und_Zzzz"),
    ]
    text = card.render(replace(_context(), partitions=partitions))
    assert "**10 sentences in 2 languages about" in text
    assert "![How the corpus is made. " in text
    assert "split into sentences in 2 languages." in text
    assert "The corpus has 2 languages. Some have more than one script, so there are 3 labels." in text


def test_card_closes_with_considerations_licence_changelog_and_citation():
    text = card.render(_context())
    ends = ["## Considerations for using the data", "## License", "## Changelog", "## Citation"]
    assert [text.index(section) for section in ends] == sorted(text.index(s) for s in ends)
    assert "| v2.6 | 2026-12-05 |" in text


def test_every_table_and_figure_of_the_card_has_a_legend():
    assert missing_legends(card.render(_context())) == []


SKELETON = Path(card.__file__).parent / "templates" / "card.skeleton"


def test_the_full_card_has_the_frozen_structure():
    """The full card's headings and table columns, frozen: only generated numbers change between releases.

    A section, heading or column added, renamed or dropped rewrites the skeleton in the same pull request,
    with the reason (``python -m pampa_common.skeleton write README.md SKELETON``).
    """
    assert changes(card.render(_context()), SKELETON.read_text()) == []


def test_render_refuses_a_table_or_figure_without_a_legend(tmp_path, monkeypatch):
    template = tmp_path / "card.md"
    template.write_text(
        card.TEMPLATE.read_text().replace("*Figure: sentences per language label", "Sentences")
    )
    monkeypatch.setattr(card, "TEMPLATE", template)
    with pytest.raises(ValueError, match=r"languages\.png"):
        card.render(_context())


HUB = "https://huggingface.co/datasets/me/data/tree/main"


def test_card_points_at_the_texts_the_provenance_and_the_benchmarks():
    text = card.render(_context())
    for folder in ("texts", "benchmarks/relevance"):
        assert f"[`{folder}/`]({HUB}/{folder})" in text
    assert f"[`benchmarks/translation/`]({HUB}/benchmarks/translation)" in text
    assert "datasets/NoeFlandre/osm-polygon-website-tag)" not in text
    assert "datasets/NoeFlandre/benchmark-llms-landuse-relevance" not in text
    assert "datasets/NoeFlandre/llms-xx-to-en-translation" not in text
    assert "\ntexts/<source>/<table>/train-*.parquet     the fetched pages and articles" in text
    assert "\nprovenance/                                the upstream cards, manifests and code" in text
    assert "Each folder has a README." in text
    assert "/sources/" not in text.replace("provenance/sources/", "")


def test_card_licence_covers_the_sources_and_benchmarks():
    licence = card.render(_context()).split("## License\n", 1)[1].split("\n## ", 1)[0]
    assert "Wikidata facts in `texts/wikidata/`: [CC0 1.0]" in licence
    assert "`benchmarks/`: the terms above, and the licenses of FLORES+, Tatoeba, NTREX and WMT" in licence


def test_card_links_no_satellite_repo():
    """The satellite repos are private: the card links the monorepo and ``provenance/`` only."""
    text = card.render(_context())
    satellites = ("osm-polygon-", "filter-osm-datasets", "llms-xx-to-en", "benchmark-llms-landuse")
    assert not [s for s in satellites if f"github.com/NoeFlandre/{s}" in text]
    assert "* **Code.** https://github.com/me/code" in text


def test_card_cites_the_seven_authors_in_order():
    text = card.render(_context())
    assert "author       = {Flandre, No{\\'e} Y. and Aniraj, Ananthu and Interdonato, " in text
    assert "Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego}," in text


def test_card_body_has_no_semicolon():
    """Plain English, short sentences: no semicolon anywhere in the full card (Noé, 2026-12-13)."""
    body = card.render(_context()).split("---", 2)[2]
    assert ";" not in body


def test_a_long_path_keeps_one_space_before_its_description():
    column = card._FILES_COLUMN
    assert card._files_cell("a" * (column - 1)) == "a" * (column - 1) + " "
    assert card._files_cell("a" * column) == "a" * column + " "
