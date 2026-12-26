"""The short card of each pool folder: what it scores, its level-1 results first, then its files."""

import re
from dataclasses import replace

import polars as pl

from pampa_assessment import settings
from pampa_assessment.card import LEGEND_RECORD, WORLDCOVER_RECORD, KnnResults
from pampa_assessment.comparison import Variant
from pampa_assessment.folder_readme import folder_readme
from pampa_assessment.knn import CARD_K
from pampa_assessment.layout import FOLDERS
from pampa_assessment.scoring import Summary

SUMMARY = Summary(
    sentences=100_000,
    truncated=0,
    gold_per_sentence=1.4,
    predicted_per_sentence=2.8,
    baseline_class="URBAN",
    baseline_share=0.36,
)


def scores(**values: float) -> dict[str, float]:
    """Return a score row with an interval of 0.01 around each value."""
    row: dict[str, float] = {}
    for name, value in values.items():
        row |= {name: value, f"{name}_low": value - 0.01, f"{name}_high": value + 0.01}
    return row


LOCATION = pl.DataFrame(
    [
        {"level": 1, "metric": "micro_f1", "location": 0.314, "gap": 0.050},
        {"level": 1, "metric": "macro_f1", "location": 0.185, "gap": 0.001},
    ]
)


def pool(**changes: object) -> Variant:
    """Return a EUNIS sentence pool with its held-out, neighbour and location scores."""
    model = scores(micro_f1=0.333, macro_f1=0.204, baseline_micro_f1=0.282, baseline_macro_f1=0.038)
    held_out = pl.DataFrame([{"sentences": 18_530, "level": 1, "baseline": "URBAN", **model}])
    knn = pl.DataFrame([{"k": CARD_K, "level": 1, **scores(micro_f1=0.364, macro_f1=0.186)}])
    balanced = pl.DataFrame(
        [{"level": 1, "sentences": 97_060, **scores(micro_f1=0.360, baseline_micro_f1=0.347)}]
    )
    base = Variant(
        landuse="yes",
        metrics=pl.DataFrame([{"prefix": 100_000, "level": 1, **model}]),
        summary=SUMMARY,
        pool=2_228_299,
        knn=KnnResults(knn, {}, pl.DataFrame()),
        labelling_round="gemma4-e4b-p2fb4856",
        folder="eunis/sentences/yes/gemma4/",
        held_out=held_out,
        location=LOCATION,
        balanced=balanced,
    )
    return replace(base, **changes)


FILES = [
    "README.md",
    "summary.json",
    "llm/predictions.parquet",
    "llm/metrics.parquet",
    "llm/held_out.parquet",
    "knn/predictions.parquet",
    "knn/metrics.parquet",
    "location/gap.parquet",
    "analyses/balanced/metrics.parquet",
    "assets/worldmap.png",
]


def prose(card: str) -> list[str]:
    """Return the card's lines of running text: no title, table, or blank line."""
    return [line for line in card.splitlines() if line and not line.startswith(("#", "|"))]


def test_the_results_come_first_and_name_every_method_on_the_held_out_texts() -> None:
    card = folder_readme(pool(), FILES)

    assert card.index("## Results") < card.index("## Files")
    assert "18,530 sentences of the held-out regions" in card
    assert "| Majority class (`URBAN`) | 0.282 [0.272, 0.292] | 0.038 [0.028, 0.048] |" in card
    assert "| Nearest neighbours by location only | 0.314 | 0.185 |" in card
    assert f"| Nearest neighbours by text, k = {CARD_K} | 0.364 [0.354, 0.374] |" in card
    assert "| Language model, zero-shot | 0.333 [0.323, 0.343] | 0.204 [0.194, 0.214] |" in card


def test_the_takeaways_are_computed_from_the_scores() -> None:
    card = folder_readme(pool(), FILES)

    assert "The language model scores above the majority class on macro F1 (0.204 against 0.038)." in card
    assert "Nearest neighbours by text score above location only on micro F1 (0.364 against 0.314)." in card
    worse = pool(location=LOCATION.with_columns(location=pl.lit(0.9)))
    assert "score below location only on micro F1 (0.364 against 0.900)" in folder_readme(worse, FILES)


def test_the_card_is_short_plain_text_without_semicolons_or_colons() -> None:
    for each in (pool(), pool(unit="photo", landuse="photos", captioner="lfm3_vl", balanced=None)):
        card = folder_readme(each, FILES)
        assert len(card.splitlines()) <= 40
        for line in prose(card):
            assert ";" not in line, line
            assert not re.search(r":(\s|$)", line), line  # a colon in a link's address is fine


def test_each_kind_of_pool_says_what_it_scores_and_what_it_is_set_against() -> None:
    assert "that Gemma 4 E4B-it labelled as describing land use" in folder_readme(pool(), FILES)
    other = folder_readme(pool(landuse="no"), FILES)
    assert "labelled as not describing land use" in other
    assert other.startswith("# EUNIS habitats from other sentences, labelled by Gemma 4 E4B-it\n")
    translated = folder_readme(pool(sentences="translated"), FILES)
    assert "machine-translated into English" in translated
    assert "Against English sentences, on the H3 cells both groups share" in translated
    assert translated.startswith(
        "# EUNIS habitats from translated land-use sentences, labelled by Gemma 4 E4B-it\n"
    )
    matched = folder_readme(pool(sentences="matched"), FILES)
    assert "Against the translated sentences, on the H3 cells" in matched
    assert "# EUNIS habitats from English land-use sentences of the translated cells, labelled by" in matched
    assert "Against the sentences not labelled as describing land use" in folder_readme(pool(), FILES)
    photo = folder_readme(
        pool(unit="photo", landuse="photos", captioner="lfm3_vl", task="worldcover", balanced=None), FILES
    )
    assert "captions that LFM3-VL-2B wrote" in photo
    assert photo.startswith("# WorldCover land cover from LFM3-VL-2B photo captions\n")
    assert f"[ESA WorldCover 2021]({WORLDCOVER_RECORD}) class of the map pixel under its photo" in photo
    assert "Against" not in photo


def test_the_pair_scores_are_the_balanced_ones() -> None:
    card = folder_readme(pool(), FILES)
    assert "the language model scores 0.360 micro F1 on 97,060 sentences" in card
    assert "The majority class scores 0.347." in card


def test_the_file_list_names_only_what_the_folder_holds() -> None:
    card = folder_readme(pool(), FILES)
    files = card[card.index("## Files") :]

    for listed in ("`summary.json`", "`llm/`", "`knn/`", "`location/`", "`analyses/balanced/`", "`assets/`"):
        assert listed in files
    for absent in ("`knn_places/`", "`location_places/`", "`analyses/filters/`", "README.md"):
        assert absent not in files


def test_the_card_links_the_dataset_card_and_its_sources() -> None:
    card = folder_readme(pool(), FILES)
    assert f"https://huggingface.co/datasets/{settings.RESULTS_DATASET}" in card
    assert f"https://huggingface.co/datasets/{settings.SOURCE_DATASET}" in card


def test_the_whole_card_of_a_photo_pool_reads_in_one_minute() -> None:
    photo = pool(unit="photo", landuse="photos", captioner="lfm3_vl", balanced=None)
    results = f"https://huggingface.co/datasets/{settings.RESULTS_DATASET}"
    scale = "from 0 to 1, higher is better. Brackets give the 95% bootstrap interval."
    assert folder_readme(photo, ["README.md", "summary.json"]) == (
        "# EUNIS habitats from LFM3-VL-2B photo captions\n\n"
        "This folder scores 100,000 captions that LFM3-VL-2B wrote for "
        f"[PAMPA Photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). "
        f"A caption's true class is the [EUNIS habitat map]({LEGEND_RECORD}) class of the map pixel under "
        f"its photo. The [dataset card]({results}) explains the method and compares every pool.\n\n"
        "## Results\n\n"
        f"Level-1 F1 on the 18,530 captions of the held-out regions, {scale}\n\n"
        "| Method | Micro F1 | Macro F1 |\n|---|---|---|\n"
        "| Majority class (`URBAN`) | 0.282 [0.272, 0.292] | 0.038 [0.028, 0.048] |\n"
        "| Nearest neighbours by location only | 0.314 | 0.185 |\n"
        f"| Nearest neighbours by text, k = {CARD_K} | 0.364 [0.354, 0.374] | 0.186 [0.176, 0.196] |\n"
        "| Language model, zero-shot | 0.333 [0.323, 0.343] | 0.204 [0.194, 0.214] |\n\n"
        "The language model scores above the majority class on macro F1 (0.204 against 0.038). "
        "Nearest neighbours by text score above location only on micro F1 (0.364 against 0.314).\n\n"
        "## Files\n\n"
        "| File or folder | What it holds |\n|---|---|\n"
        f"| `summary.json` | {FOLDERS['summary.json']} |\n"
    )


def test_only_a_matched_pool_says_that_it_shares_the_cells_of_the_translated_one() -> None:
    shared = (
        "This folder scores 100,000 English sentences of the "
        f"[PAMPA Corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) that Gemma 4 E4B-it "
        "labelled as describing land use. They come from the same cells as the translated sentences. "
        "A sentence's true classes"
    )
    assert shared in folder_readme(pool(sentences="matched"), FILES)
    alone = folder_readme(pool(), FILES)
    assert "labelled as describing land use. A sentence's true classes" in alone


def test_a_pool_without_a_pair_goes_from_the_takeaways_to_the_files() -> None:
    card = folder_readme(pool(balanced=None), FILES)
    assert "Against" not in card
    assert "on micro F1 (0.364 against 0.314).\n\n## Files\n" in card
    # Photo pools have no pair, even when a balanced table is there.
    assert "Against" not in folder_readme(pool(unit="photo", landuse="photos", captioner="gemma4"), FILES)


def test_a_reading_without_scores_is_left_out() -> None:
    card = folder_readme(pool(location=None), FILES)
    assert "| Nearest neighbours by location only |" not in card
    assert "Nearest neighbours by text score" not in card
    assert "The language model scores above the majority class" in card


def test_equal_scores_are_not_above() -> None:
    same = LOCATION.with_columns(location=pl.lit(0.364))
    assert "score below location only on micro F1 (0.364 against 0.364)" in folder_readme(
        pool(location=same), FILES
    )


def test_the_majority_class_is_the_one_of_the_held_out_texts() -> None:
    summary = replace(SUMMARY, baseline_class="FOREST")
    assert "| Majority class (`URBAN`) |" in folder_readme(pool(summary=summary), FILES)
