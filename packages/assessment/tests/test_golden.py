"""Characterisation tests: the rendered dataset cards must not change by accident.

The golden files were written from the code before the refactor. A refactor
that changes a byte of the card fails here; an intended change regenerates
them with ``GOLDEN_UPDATE=1 pytest tests/test_golden.py``.
"""

import os
from dataclasses import replace
from pathlib import Path

from pampa_common.skeleton import missing_legends

from pampa_assessment.card import (
    render,
    render_photo_card,
    render_worldcover_card,
)
from pampa_assessment.comparison import Variant, render_comparison
from pampa_assessment.folder_readme import folder_readme
from pampa_assessment.legend import Legend
from pampa_assessment.scoring import score_prefixes, summarize
from support import full_card, make_results
from test_comparison import make_variant
from test_folder_readme import FILES, pool

GOLDEN = Path(__file__).parent / "golden"


def check_golden(name: str, text: str) -> None:
    target = GOLDEN / name
    if os.environ.get("GOLDEN_UPDATE"):
        target.write_text(text, encoding="utf-8")
    assert text == target.read_text(encoding="utf-8")


def test_llm_only_card_is_unchanged(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    check_golden("card_llm_only.md", render(metrics, summarize(rows), legend, pool=10))


def test_full_card_with_both_experiments_is_unchanged(legend: Legend) -> None:
    check_golden("card_full.md", full_card(legend))


def test_photo_and_worldcover_cards_are_unchanged(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    summary = summarize(rows)
    photo = render_photo_card(metrics, summary, 10, "gemma4", "abcdef0123", task="eunis")
    check_golden("card_photo.md", photo)
    worldcover = render_worldcover_card(metrics, summary, 10, "gemma4-e4b-p2fb4856", "no")
    check_golden("card_worldcover.md", worldcover)


def _root_pools(legend: Legend) -> list[Variant]:
    """Pools of every kind the root card shows: both labellers, WorldCover, photos."""
    yes = make_variant(legend, "yes", 10)
    return [
        yes,
        make_variant(legend, "no", 20),
        make_variant(legend, "yes", 30, "gemma4-e4b-p2fb4856"),
        make_variant(legend, "no", 35, "gemma4-e4b-p2fb4856"),
        replace(
            yes,
            knn=None,
            places=None,
            folder="worldcover/sentences/yes/lfm25/",
            task="worldcover",
        ),
        replace(
            yes,
            landuse="photos",
            places=None,
            folder="eunis/photos/lfm3_vl/",
            unit="photo",
            captioner="lfm3_vl",
        ),
    ]


def test_root_card_is_unchanged(legend: Legend) -> None:
    check_golden("card_root.md", render_comparison(_root_pools(legend), ["A run still to come"]))


def test_folder_card_is_unchanged() -> None:
    check_golden("card_folder.md", folder_readme(pool(), FILES))


def test_every_table_and_figure_of_the_root_card_has_a_legend(legend: Legend) -> None:
    assert missing_legends(render_comparison(_root_pools(legend), ["A run still to come"])) == []


def test_root_card_states_the_license_of_both_land_cover_maps(legend: Legend) -> None:
    text = render_comparison(_root_pools(legend), ["A run still to come"])
    assert text.startswith("---\nlicense:\n- odbl\n- cc-by-sa-4.0\n- cc-by-4.0\n- other\n")
    assert "and ESA WorldCover 2021, which give the truth classes, are under [CC BY 4.0]" in text


def test_root_card_says_plainly_why_the_photo_results_revision_is_gone(legend: Legend) -> None:
    text = render_comparison(_root_pools(legend), ["A run still to come"])
    assert (
        "The photo results were computed at revision `67fb36d`, which each pool's `summary.json` names"
        in text
    )
    assert "which no longer exists" not in text


def test_root_card_cites_the_seven_authors_in_order(legend: Legend) -> None:
    text = render_comparison(_root_pools(legend), ["A run still to come"])
    assert "author       = {Flandre, No{\\'e} Y. and Aniraj, Ananthu and Interdonato, " in text
    assert "Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego}," in text
