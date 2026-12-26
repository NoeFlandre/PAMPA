"""The short card of a pool folder: what the pool scores, its level-1 results, then its files.

Plain sentences, read in a minute: the four readings of the root card's first chart on the
pool's held-out texts, a sentence on each comparison, the pool against its paired group where
it has one, and one row per subfolder it holds. The dataset card gives the method.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pampa_common.card import table

from pampa_assessment import settings
from pampa_assessment.card import LEGEND_RECORD, WORLDCOVER_RECORD
from pampa_assessment.comparison.chart_rows import Point, signal_points
from pampa_assessment.comparison.pools import compared_row, paired_row
from pampa_assessment.knn import CARD_K
from pampa_assessment.layout import FOLDERS
from pampa_assessment.photos import CAPTIONERS

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pampa_assessment.comparison.pools import Variant

DATASET_URL = f"https://huggingface.co/datasets/{settings.RESULTS_DATASET}"
# Each eval's map: its name, link and what a text's truth is.
MAPS = {
    "eunis": ("EUNIS habitats", "EUNIS habitat map", LEGEND_RECORD),
    "worldcover": ("WorldCover land cover", "ESA WorldCover 2021", WORLDCOVER_RECORD),
}
# The group a sentence pool is set against, by its kind of sentences, then its land-use label.
PARTNERS = {
    "translated": "English sentences",
    "matched": "the translated sentences",
    "yes": "the sentences not labelled as describing land use",
    "no": "the sentences labelled as describing land use",
}
_MORE = f"The [dataset card]({DATASET_URL}) explains the method and compares every pool."
_SCALE = "from 0 to 1, higher is better. Brackets give the 95% bootstrap interval."
METHODS = (
    "Majority class (`{baseline}`)",
    "Nearest neighbours by location only",
    f"Nearest neighbours by text, k = {CARD_K}",
    "Language model, zero-shot",
)


def folder_readme(pool: Variant, files: Iterable[str]) -> str:
    """Return the short card of ``pool``'s folder, whose files (relative to it) are ``files``."""
    texts = "captions" if pool.unit == "photo" else "sentences"
    micro, macro = signal_points(pool, "micro_f1"), signal_points(pool, "macro_f1")
    sections = [
        f"# {MAPS[pool.task][0]} from {_title(pool)}",
        f"{_what(pool)} {_truth(pool)} {_MORE}",
        "## Results",
        _results(pool, texts, micro, macro),
        " ".join(_takeaways(micro, macro)),
        _pair(pool),
        "## Files",
        _files(files),
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def _results(pool: Variant, texts: str, micro: list[Point | None], macro: list[Point | None]) -> str:
    """Return the level-1 scores of the four readings on the held-out texts, with their intro."""
    held_out = compared_row(pool)
    baseline = held_out.get("baseline", pool.summary.baseline_class)
    rows = [
        [method.format(baseline=baseline), _cell(row_micro), _cell(row_macro)]
        for method, row_micro, row_macro in zip(METHODS, micro, macro, strict=True)
        if row_micro is not None and row_macro is not None
    ]
    tested = int(held_out.get("sentences", pool.summary.sentences))
    intro = f"Level-1 F1 on the {tested:,} {texts} of the held-out regions, {_SCALE}"
    return f"{intro}\n\n{table(['Method', 'Micro F1', 'Macro F1'], rows, left=3)}"


def _title(pool: Variant) -> str:
    """Return the pool's texts in a few words: the captioner, or the sentences and their labeller."""
    if pool.unit == "photo":
        return f"{CAPTIONERS[pool.captioner][0]} photo captions"
    kind = "land-use sentences" if pool.landuse == "yes" else "other sentences"
    kind = {"translated": f"translated {kind}", "matched": f"English {kind} of the translated cells"}.get(
        pool.sentences, kind
    )
    return f"{kind}, labelled by {settings.LABELLER_NAMES[pool.labelling_round]}"


def _what(pool: Variant) -> str:
    """Return the sentence that says which texts the pool scores."""
    count = f"{pool.summary.sentences:,}"
    if pool.unit == "photo":
        photos = f"[PAMPA Photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET})"
        return f"This folder scores {count} captions that {CAPTIONERS[pool.captioner][0]} wrote for {photos}."
    corpus = f"[PAMPA Corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET})"
    labeller = settings.LABELLER_NAMES[pool.labelling_round]
    label = "describing land use" if pool.landuse == "yes" else "not describing land use"
    if pool.sentences == "translated":
        return (
            f"This folder scores {count} sentences of the {corpus} written in other languages and "
            f"machine-translated into English, which {labeller} labelled as {label}."
        )
    cells = (
        " They come from the same cells as the translated sentences." if pool.sentences == "matched" else ""
    )
    english = f"This folder scores {count} English sentences of the {corpus}"
    return f"{english} that {labeller} labelled as {label}.{cells}"


def _truth(pool: Variant) -> str:
    """Return the sentence that says what a text's true classes are."""
    _, name, url = MAPS[pool.task]
    if pool.unit == "photo":
        return f"A caption's true class is the [{name}]({url}) class of the map pixel under its photo."
    return (
        f"A sentence's true classes are the [{name}]({url}) classes that cover at least 10% of its polygon."
    )


def _cell(point: Point) -> str:
    """Return a score with its interval in brackets, or alone when it has none."""
    value, low, high = point
    return f"{value:.3f}" if low == high == value else f"{value:.3f} [{low:.3f}, {high:.3f}]"


def _takeaways(micro: list[Point | None], macro: list[Point | None]) -> list[str]:
    """Return the model against the majority class on macro F1, and text against location on micro F1."""
    majority, location, knn, model = range(4)
    lines = [
        _compare("The language model scores", macro[model], "the majority class", macro[majority], "macro")
    ]
    lines.append(
        _compare("Nearest neighbours by text score", micro[knn], "location only", micro[location], "micro")
    )
    return [line for line in lines if line]


def _compare(subject: str, first: Point | None, other: str, second: Point | None, metric: str) -> str:
    if first is None or second is None:
        return ""
    side = "above" if first[0] > second[0] else "below"
    return f"{subject} {side} {other} on {metric} F1 ({first[0]:.3f} against {second[0]:.3f})."


def _pair(pool: Variant) -> str:
    """Return the pool's scores against its paired group, for a sentence pool that has them."""
    if pool.balanced is None or pool.unit == "photo":
        return ""
    row = paired_row(pool)
    partner = PARTNERS.get(pool.sentences, PARTNERS.get(pool.landuse, ""))
    return (
        f"Against {partner}, on the H3 cells both groups share and at one class mix, the language model "
        f"scores {row['micro_f1']:.3f} micro F1 on {int(row['sentences']):,} sentences. "
        f"The majority class scores {row['baseline_micro_f1']:.3f}."
    )


def _files(files: Iterable[str]) -> str:
    """Return one row per file or subfolder of ``FOLDERS`` that the folder holds."""
    held = list(files)
    rows = [
        [f"`{name}`", text]
        for name, text in FOLDERS.items()
        if any(path == name or path.startswith(name) for path in held)
    ]
    return table(["File or folder", "What it holds"], rows, left=2)
