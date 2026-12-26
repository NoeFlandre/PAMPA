"""Render the dataset card of the results dataset from the scores."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import polars as pl
from pampa_common.card import code_reference

from pampa_assessment import settings
from pampa_assessment.knn import SPLIT_RESOLUTION, TEST_SHARE, VOTE_SHARE
from pampa_assessment.layout import (
    KNN_DIR,
    KNN_MAP,
    LLM_LANGUAGES,
    LLM_METRICS,
    LLM_PREDICTIONS,
    MAP,
    METRICS,
    PLACES_DIR,
    PREDICTIONS,
    SUMMARY,
    files_section,
)
from pampa_assessment.legend import MAX_LEVEL
from pampa_assessment.metrics import CONFIDENCE, RESAMPLES
from pampa_assessment.photos import CAPTIONERS
from pampa_assessment.places import ALL, BUCKETS
from pampa_assessment.prompt import build_messages, candidates
from pampa_assessment.scoring import F1_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pampa_assessment.legend import EunisClass, Legend
    from pampa_assessment.scoring import Summary

# The predictions quote corpus texts, which keep their licenses: ODbL (OpenStreetMap), CC BY-SA 4.0
# (Wikipedia, Wikivoyage) and other (websites, photos); the truth comes from the EUNIS habitat maps and
# ESA WorldCover, both CC BY 4.0. The MIT code license does not apply.
META = """---
license:
- odbl
- cc-by-sa-4.0
- cc-by-4.0
- other
pretty_name: PAMPA Assessment
size_categories:
- 1M<n<10M
task_categories:
- text-classification
language:
- eng
tags:
- eunis
- habitat
- land-cover
- worldcover
- openstreetmap
- geospatial
"""

KEPT = {
    "yes": "marked as describing land use",
    "no": "marked as not describing land use",
}
# Where a run's English comes from: (title suffix, the sentences kept).
SENTENCES = {
    "original": ("", "sentences written in English"),
    "translated": (
        ", translated",
        (
            "sentences written in other languages and machine-translated into "
            "English with NLLB-200 3.3B (the corpus' `text_en`)"
        ),
    ),
    "matched": (
        ", English in the translated cells",
        ("sentences written in English, in the H3 cells of the matching translated sample"),
    ),
}


# The evals, in card order: (task, unit, heading).
EVALS = (
    ("eunis", "sentence", "EUNIS habitats, corpus sentences"),
    ("eunis", "photo", "EUNIS habitats, photo captions"),
    ("worldcover", "sentence", "WorldCover land cover, corpus sentences"),
    ("worldcover", "photo", "WorldCover land cover, photo captions"),
)
# What a sentence pool's land-use decision means, in the pool's name.
MEANING = {"yes": "describes land use", "no": "does not"}
CODE_URL = "https://github.com/NoeFlandre/PAMPA/tree/main/packages/assessment"
CODE = f"[`packages/assessment`]({CODE_URL})"  # the card's link to the code (``pampa_common.card``)


def pool_name(
    unit: str,
    landuse: str,
    *,
    labelling_round: str = settings.DEFAULT_ROUND,
    captioner: str = "",
    sentences: str = "original",
) -> str:
    """Return a pool's name: its captioner, or its labeller, decision and text."""
    if unit == "photo":
        return f"{CAPTIONERS[captioner][0]} captions"
    labeller = settings.LABELLER_NAMES[labelling_round]
    return f"{labeller}, {MEANING[landuse]}{SENTENCES[sentences][0]}"


def card_title(
    task: str,
    unit: str,
    landuse: str,
    *,
    labelling_round: str = settings.DEFAULT_ROUND,
    captioner: str = "",
    sentences: str = "original",
) -> str:
    """Return a folder card's title, as the root card names the pool."""
    name = pool_name(
        unit,
        landuse,
        labelling_round=labelling_round,
        captioner=captioner,
        sentences=sentences,
    )
    return f"{next(h for t, u, h in EVALS if t == task and u == unit)}: {name}"


@dataclass(frozen=True)
class KnnResults:
    """What the KNN job wrote: scores per k and level, counts, and the regions."""

    metrics: pl.DataFrame
    summary: dict[str, int]
    regions: pl.DataFrame


@dataclass(frozen=True)
class PlaceResults:
    """What the per-place KNN job wrote: scores per k, size group and level."""

    metrics: pl.DataFrame
    summary: dict[str, int]


LEGEND_RECORD = settings.LEGEND_URL.split("/files/")[0]

_F1 = ("micro", "macro")
INTERVAL_NOTE = (
    f"- **Intervals:** each score is followed by its {CONFIDENCE:.0%} bootstrap "
    f"interval in brackets ({RESAMPLES:,} resamples of the texts with replacement, "
    "fixed seed). Two scores whose intervals overlap are not told apart."
)
RESULTS_HEADER = [
    "Level",
    "Model micro F1",
    "Model macro F1",
    "Baseline micro F1",
    "Baseline macro F1",
]


def _short(revision: str) -> str:
    return revision[:7]


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a Markdown table with one header row and one line per row."""
    lines = [f"| {' | '.join(header)} |", f"|{'---|' * len(header)}"]
    lines.extend(f"| {' | '.join(row)} |" for row in rows)
    return "\n".join(lines)


def exhibit(intro: str, body: str, caption: str) -> str:
    """Return a table or figures with their legend: ``intro`` before, an italic caption after.

    The caption reads ``*Figure: …*`` under images and ``*Table: …*`` under a table, the form
    ``pampa_common.skeleton.missing_legends`` checks.
    """
    kind = "Figure" if body.lstrip().startswith("![") else "Table"
    return f"{intro}\n\n{body.strip()}\n\n*{kind}: {caption}*"


def folded(summary: str, body: str) -> str:
    """Return ``body`` folded under a ``summary`` line the reader clicks to open."""
    return f"<details>\n<summary>{summary}</summary>\n\n{body.strip()}\n\n</details>\n"


def scored(row: Mapping[str, Any], column: str) -> str:
    """Return a score to three decimals, then its 95% interval when the row has one."""
    value = f"{row[column]:.3f}"
    if f"{column}_low" not in row:
        return value
    return f"{value} [{row[f'{column}_low']:.3f}, {row[f'{column}_high']:.3f}]"


def results_table(metrics: pl.DataFrame, prefix: int) -> str:
    """Return the Markdown table of one prefix, one row per level."""
    rows = metrics.filter(metrics["prefix"] == prefix).sort("level")
    return markdown_table(
        RESULTS_HEADER,
        [
            [
                str(row["level"]),
                *(scored(row, column) for column in F1_COLUMNS),
            ]
            for row in rows.iter_rows(named=True)
        ],
    )


def results_section(metrics: pl.DataFrame, summary: Summary, unit: str = "sentence") -> str:
    """Return the table of the full run, the takeaway, and where smaller samples are."""
    prefixes = sorted(set(metrics["prefix"].to_list()))
    smaller = " and ".join(f"{prefix:,}" for prefix in prefixes[:-1])
    lines = [
        results_table(metrics, prefixes[-1]),
        "",
        f"**In short:** {takeaway(metrics, summary, unit)}",
    ]
    if smaller:
        lines += [
            "",
            f"Scores on the first {smaller} {unit}s are in `{LLM_METRICS}`.",
        ]
    return "\n".join(lines)


def takeaway(metrics: pl.DataFrame, summary: Summary, unit: str = "sentence") -> str:
    """Return the plain-words summary of the full run against the baseline."""
    rows = metrics.filter(metrics["prefix"] == metrics["prefix"].max()).sort("level")
    micro, macro = _wins(rows, "micro_f1"), _wins(rows, "macro_f1")
    amount = "more" if summary.predicted_per_sentence > summary.gold_per_sentence else "fewer"
    return (
        f"the model names {amount} classes than the map shows "
        f"({summary.predicted_per_sentence:.2f} against {summary.gold_per_sentence:.2f} per {unit}). "
        f"It beats the one-word baseline on micro F1 {_levels(micro)} and on macro F1 {_levels(macro)}. "
        "Macro F1 favours the model because the baseline never names a rare class."
    )


def _wins(rows: pl.DataFrame, column: str) -> list[int]:
    wins = rows.filter(rows[column] > rows[f"baseline_{column}"])["level"].to_list()
    return cast("list[int]", wins)  # pragma: no mutate (types only)


def _levels(levels: list[int]) -> str:
    if not levels:
        return "at no level"
    if len(levels) == MAX_LEVEL:
        return "at every level"
    return "at level " + " and ".join(str(level) for level in levels) + " only"


def prompt_example(legend: Legend) -> str:
    """Return the prompt as sent, with the class list shortened for reading."""
    system, user = build_messages("<sentence>", legend)
    lines = user["content"].splitlines()
    classes = [line for line in lines if line.startswith("- ")]
    shown = [*classes[:6], f"... ({len(classes)} classes in total, one per line)"]
    shown.append(classes[-1])
    head = lines[: lines.index(classes[0])]
    tail = lines[lines.index(classes[-1]) + 1 :]
    return "\n".join(
        [
            "[system]",
            system["content"],
            "",
            "[user]",
            *head,
            *shown,
            *tail,
        ]
    )


def level_counts(legend: Legend) -> dict[int, int]:
    """Return how many classes the legend has at each level."""
    return {
        level: len({c.path[level - 1] for c in legend if c.depth >= level})
        for level in range(1, MAX_LEVEL + 1)
    }


COLUMNS = {
    "id": "Sentence id in the source corpus",
    "text": "The sentence given to the model",
    "region": "Region of the source corpus",
    "polygon_id": "OpenStreetMap polygon the sentence describes",
    "cell": "H3 cell (resolution 5) used for sampling",
    "lat": "Latitude of the place",
    "lon": "Longitude of the place",
    "round": "Sampling round of the sentence in its cell",
    "position": "Position in the sampling order (0 to 99,999)",
    "gold_codes": "True classes, as EUNIS map codes",
    "gold_identifiers": "True classes, as EUNIS identifiers",
    "raw_output": "Full model answer",
    "finish_reason": "`stop` (answer ended) or `length` (cut at the token limit)",
    "predicted": "Classes the model named that exist in the list",
    "invalid": "Names the model gave that are not in the list",
    "parse_error": "Empty, `truncated` or `no_final_line`",
    "prompt_version, model, model_revision, source_revision, seed, engine, "
    "gpu, created_at": "Run details: prompt, model, source, seed, engine, GPU, time",
}


def _published(knn: KnnResults | None, places: PlaceResults | None = None) -> list[str]:
    """Return the files a run publishes in its pool folder, by the methods it ran."""
    paths = ["README.md", SUMMARY, LLM_PREDICTIONS, LLM_METRICS, MAP]
    if knn is not None:
        paths += [
            f"{KNN_DIR}/{name}" for name in (PREDICTIONS, METRICS, "neighbours.parquet", "regions.parquet")
        ]
        paths.append(KNN_MAP)
    if places is not None:
        paths += [f"{PLACES_DIR}/{name}" for name in (PREDICTIONS, METRICS)]
    return paths


def columns_table() -> str:
    """Return the Markdown table that describes every result column."""
    rows = [
        f"| {', '.join(f'`{name}`' for name in names.split(', '))} | {text} |"
        for names, text in COLUMNS.items()
    ]
    return "\n".join(["| Column | Meaning |", "|---|---|", *rows])


def _broad_and_example(finest: list[EunisClass]) -> tuple[str, EunisClass]:
    broad = [c for c in finest if c.depth < MAX_LEVEL]
    example = next(c for c in finest if c.depth == MAX_LEVEL)
    return _code_list(broad), example


def _code_list(classes: list[EunisClass]) -> str:
    return ", ".join(f"`{c.identifier}`" for c in classes)


def knn_table(metrics: pl.DataFrame) -> str:
    """Return one row per k and one for the baseline, micro then macro F1 per level."""
    levels = sorted(set(metrics["level"].to_list()))
    header = ["k", *_level_names("Micro", levels), *_level_names("Macro", levels)]
    rows = [[str(k), *_scores(metrics.filter(pl.col("k") == k))] for k in sorted(set(metrics["k"].to_list()))]
    first = metrics.filter(pl.col("k") == metrics["k"].min())
    baseline = f"Always `{first['baseline'][0]}`"
    rows.append([baseline, *_scores(first, "baseline_")])
    return markdown_table(header, rows)


def _level_names(metric: str, levels: Sequence[int]) -> list[str]:
    """Return the column names of one metric: the first names it, then levels."""
    return [f"{metric} F1 L{levels[0]}", *(f"L{level}" for level in levels[1:])]


def _scores(frame: pl.DataFrame, prefix: str = "") -> list[str]:
    """Return micro F1 at every level, then macro F1, of ``prefix`` columns."""
    rows = frame.sort("level").to_dicts()
    return [scored(row, f"{prefix}{metric}_f1") for metric in _F1 for row in rows]


def knn_section(knn: KnnResults, noun: str = "sentence", *, numbered: bool = True) -> str:
    """Return the plain-words section of the nearest-neighbour test.

    ``noun`` is what a text is (sentence or caption). Counts the run did not record,
    as for a card rebuilt from the Hub, come from the scores and the regions.
    """
    n = knn.summary
    test_cells = n.get("test_cells", int(knn.regions["test"].sum()))
    cells = n.get("train_cells", knn.regions.height - test_cells) + test_cells
    heading, test = _knn_framing(knn, noun, numbered=numbered)
    classes = "habitat classes" if numbered else "classes"
    return f"""
## {heading}

No language model: each test {noun} takes the {classes} of the most similar {noun}s **from other regions**.

- **Regions:** the map is cut into H3 hexagons of resolution {SPLIT_RESOLUTION} (about 87,000 km²). {test_cells} of {cells} hexagons ({TEST_SHARE:.0%}, chosen at random with seed {settings.SEED}) are test regions.
- **Test:** {test}
{_knn_neighbours(n, noun)}- **Similarity:** cosine between {_vectors(noun)} (`microsoft/harrier-oss-v1-0.6b`).
- **Vote:** a class is predicted when at least {VOTE_SHARE:.0%} of the k nearest neighbours have it; if none does, the most frequent one is.

{knn_table(knn.metrics)}

![Neighbour and test regions](assets/knn_split.png)
"""


def _ends(metrics: pl.DataFrame) -> tuple[int, ...]:
    """Return the first and last level scored, once each."""
    levels = sorted(set(metrics["level"].to_list()))
    return tuple(dict.fromkeys((levels[0], levels[-1])))


def _knn_framing(knn: KnnResults, noun: str, *, numbered: bool) -> tuple[str, str]:
    """Return the nearest-neighbour section's heading and its test line."""
    n = knn.summary
    tested = n.get("test_sentences", max(knn.metrics["sentences"].to_list()))
    missing = n.get("test_without_vector", 0)
    note = f" {missing:,} test {noun}s have no stored embedding and are left out." if missing else ""
    if numbered:
        return (
            f"Experiment 2: nearest neighbours per {noun}",
            f"the {tested:,} {noun}s of experiment 1 that lie in test regions.{note}",
        )
    return (
        f"Nearest neighbours per {noun}",
        f"the {tested:,} {noun}s of the sample that lie in test regions.{note}",
    )


def _knn_neighbours(n: Mapping[str, int], noun: str) -> str:
    """Return the neighbours line, with the run's counts when it recorded them."""
    if "train_sentences" not in n:
        return f"- **Neighbours:** the pool {noun}s in the other regions, less any text that is also in the test.\n"
    return f"- **Neighbours:** the {n['train_sentences']:,} pool {noun}s in the other regions. {n['train_dropped_copies']:,} more were left out because the same text is also in the test, and {n['train_without_vector']:,} more have no stored embedding.\n"


def _vectors(noun: str) -> str:
    """Return whose embeddings the neighbours are found with."""
    if noun == "sentence":
        return "the corpus's own sentence embeddings"
    return "the photo dataset's caption embeddings"


def place_breakdown(metrics: pl.DataFrame) -> str:
    """Return micro F1 at the first and last level for each size group and k."""
    ks = sorted(set(metrics["k"].to_list()))
    ends = _ends(metrics)
    header = ["Sentences per place", "Places", *(f"k={k}" for k in ks)]
    groups = metrics.filter(pl.col("bucket") != ALL)
    present = set(groups["bucket"].to_list())
    rows = [
        _bucket_row(groups.filter(pl.col("bucket") == name), name, ks, ends)
        for _, name in BUCKETS
        if name in present
    ]
    return markdown_table(header, rows)


def _bucket_row(rows: pl.DataFrame, name: str, ks: list[int], ends: tuple[int, ...]) -> list[str]:
    cells = []
    for k in ks:
        levels = {row["level"]: row for row in rows.filter(pl.col("k") == k).to_dicts()}
        cells.append(" / ".join(scored(levels[level], "micro_f1") for level in ends))
    return [name, f"{rows['sentences'][0]:,}", *cells]


def place_section(places: PlaceResults, *, numbered: bool = True) -> str:
    """Return the plain-words section of the per-place nearest-neighbour test.

    Counts the run did not record, as for a card rebuilt from the Hub, come from
    the scores.
    """
    n = places.summary
    overall = places.metrics.filter(pl.col("bucket") == ALL).drop("bucket")
    tested = n.get("test_places", max(overall["sentences"].to_list()))
    ends = _ends(places.metrics)
    named = " and ".join(str(level) for level in ends)
    levels = f"level{'s' if len(ends) > 1 else ''} {named}"
    neighbours = (
        f"{n['train_places']:,} places in the other regions"
        if "train_places" in n
        else "the places in the other regions"
    )
    heading, earlier = (
        ("Experiment 3: nearest neighbours per place", "experiment 2")
        if numbered
        else ("Nearest neighbours per place", "the test above")
    )
    return f"""
## {heading}

The same test as {earlier}, but per place instead of per sentence: a place is one OpenStreetMap polygon, described by **all** its sentences.

- **Places:** a place's vector is the mean of its sentences' vectors. Its true classes are the polygon's.
- **Test:** the {tested:,} test places are the polygons of {earlier}'s test sentences, each built from its sample sentences.
- **Neighbours:** {neighbours}, built the same way; a test place is never a neighbour.
- **Vote and scoring:** as in {earlier}.

{knn_table(overall)}

Micro F1 at {levels}, by how many sentences a place has:

{place_breakdown(places.metrics)}
"""


def front_matter(configs: str = "") -> str:
    """Return the YAML header of a card, with the dataset configs of the root card.

    The Hub reads configs only from the root README, so folder cards list none.
    """
    listed = f"configs:\n{configs}" if configs else ""
    return f"{META}{listed}---\n"


PHOTO_DATASET = settings.PHOTO_DATASET
WORLDCOVER_RECORD = "https://esa-worldcover.org/en/data-access"


def render_worldcover_card(
    metrics: pl.DataFrame,
    summary: Summary,
    pool: int,
    labelling_round: str,
    landuse: str,
    *,
    sentences: str = "original",
    source_revision: str = settings.SOURCE_DATASET_REVISION,
    languages: pl.DataFrame | None = None,
    knn: KnnResults | None = None,
    places: PlaceResults | None = None,
) -> str:
    """Return the full README of one WorldCover run: one level, eleven classes."""
    labeller = settings.LABELLER_NAMES.get(labelling_round, labelling_round)
    kept = SENTENCES[sentences][1]
    top = metrics.filter(pl.col("level") == 1)
    title = card_title(
        "worldcover",
        "sentence",
        landuse,
        labelling_round=labelling_round,
        sentences=sentences,
    )
    body = f"""
# PAMPA Assessment: {title}

How well does a language model name the land cover a sentence describes, worldwide? Each sentence is checked against [ESA WorldCover 2021]({WORLDCOVER_RECORD}), a 10 m land-cover map of the whole world with eleven classes. This eval is separate from the EUNIS one: it has its own prompt and its own sample.

![Map of the sentences: one hexagon per sampling area, coloured by number of sentences](assets/worldmap.png)

## Scoring

- **Truth:** every WorldCover class that covers at least 10% of the place's polygon.
- **Classes:** the eleven classes of the map, one level, no hierarchy.
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers. **Macro F1** scores each class on its own and averages them.
- **Baseline:** always answer the most common true class of the sample.
{INTERVAL_NOTE}

## Sentences

- **Source:** [{settings.SOURCE_DATASET}](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), revision `{_short(source_revision)}`.
- **Kept:** {kept}, {KEPT[landuse]} by {labeller}, linked to exactly one polygon, anywhere in the world: {pool:,} sentences.
- **Sample:** the corpus sampler (round-robin over H3 cells, seed {settings.SEED}), keeping the first {summary.sentences:,} sentences whose polygon has a WorldCover class.
- **Model:** `{settings.MODEL_ID}`, revision `{_short(settings.MODEL_REVISION)}`, {settings.DTYPE}, prompt `worldcover-zero-shot-v1`.

## Results

{results_section(top, summary)}
{language_section(languages, (1,))}{experiment_sections(knn, places, numbered=False, levels=(1,))}"""
    return front_matter() + body


@dataclass(frozen=True)
class PhotoTask:
    """What a photo card says about one map: its question, truth, classes and levels."""

    question: str
    truth: str
    classes: str
    model: str
    levels: tuple[int, ...]


PHOTO_TASKS = {
    "eunis": PhotoTask(
        question="the habitat under the photo? A language model reads one caption and names the EUNIS habitat classes it thinks the place has. The model, the prompt and the scoring are the corpus eval's, so these numbers can be read beside the sentence runs.",
        truth="the single EUNIS class of the map's pixel under the photo's coordinates. Nodata pixels are dropped.",
        classes="answers use the classes of the map's legend.\n- **Levels:** EUNIS is a tree. Answers are scored at level 1, 2 and 3, as in the corpus.",
        model="",
        levels=(1, 2, 3),
    ),
    "worldcover": PhotoTask(
        question=f"the land cover under the photo, worldwide? A language model reads one caption and names the [ESA WorldCover 2021]({WORLDCOVER_RECORD}) classes it thinks the place has. The model, the prompt and the scoring are the WorldCover sentence eval's, so these numbers can be read beside the sentence runs.",
        truth="the single WorldCover class of the map's pixel under the photo's coordinates. Nodata pixels are dropped.",
        classes="the eleven classes of the map, one level, no hierarchy.",
        model=", prompt `worldcover-zero-shot-v1`",
        levels=(1,),
    ),
}


def render_photo_card(
    metrics: pl.DataFrame,
    summary: Summary,
    pool: int,
    captioner: str,
    source_revision: str,
    *,
    task: str = "eunis",
    knn: KnnResults | None = None,
) -> str:
    """Return the full README of one captioner's photo run, for the EUNIS or WorldCover map."""
    name, source = CAPTIONERS[captioner]
    about = PHOTO_TASKS[task]
    scored = metrics.filter(pl.col("level").is_in(about.levels))
    title = card_title(task, "photo", "photos", captioner=captioner)
    body = f"""
# PAMPA Assessment: {title}

How much does a photo's caption tell about {about.question}

![Map of the photos: one hexagon per sampling area, coloured by number of photos](assets/worldmap.png)

## Scoring

- **Truth:** {about.truth}
- **Classes:** {about.classes}
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers. **Macro F1** scores each class on its own and averages them.
- **Baseline:** always answer the most common true class of the sample.
{INTERVAL_NOTE}

## Photos

- **Source:** [{PHOTO_DATASET}](https://huggingface.co/datasets/{PHOTO_DATASET}), revision `{_short(source_revision)}`. Captions by [{name}](https://huggingface.co/{source}).
- **Kept:** stored photos with both captions finished within the token budget and a classified pixel under them: {pool:,} photos.
- **Sample:** each photo gets its H3 cell (resolution 5). Cells take turns, one photo from every cell, then a second from every cell, in a fixed random order (seed {settings.SEED}). The first {summary.sentences:,} photos are kept.
- **Model:** `{settings.MODEL_ID}`, revision `{_short(settings.MODEL_REVISION)}`, {settings.DTYPE}{about.model}.

## Results

{results_section(scored, summary, unit="photo")}
{experiment_sections(knn, None, "caption", numbered=False, levels=about.levels)}
{files_section(_published(knn))}"""
    return front_matter() + body


def language_table(scores: pl.DataFrame, levels: Sequence[int]) -> str:
    """Return one row per source language: its sentences and F1 at each level."""
    header = ["Language", "Sentences"] + [f"L{level} {metric} F1" for level in levels for metric in _F1]
    languages = scores["language"].unique(maintain_order=True).to_list()
    rows = [_language_row(scores, language, levels) for language in languages]
    return markdown_table(header, rows)


def _language_row(scores: pl.DataFrame, language: str, levels: Sequence[int]) -> list[str]:
    own = scores.filter(pl.col("language") == language).sort("level")
    kept = own.filter(pl.col("level").is_in(list(levels)))
    cells = [scored(row, f"{metric}_f1") for row in kept.iter_rows(named=True) for metric in _F1]
    return [f"`{language}`", f"{own['sentences'][0]:,}", *cells]


def language_section(scores: pl.DataFrame | None, levels: Sequence[int]) -> str:
    """Return the scores of the most common source languages, or nothing."""
    if scores is None:
        return ""
    return f"""
### By source language

The same answers, split by the language each sentence was translated from (the {scores["language"].n_unique()} most common; all in `{LLM_LANGUAGES}`):

{language_table(scores, levels)}
"""


def experiment_sections(
    knn: KnnResults | None,
    places: PlaceResults | None,
    noun: str = "sentence",
    *,
    numbered: bool = True,
    levels: Sequence[int] = tuple(range(1, MAX_LEVEL + 1)),
) -> str:
    """Return the sections of the nearest-neighbour experiments that ran, at `levels`."""
    kept = pl.col("level").is_in(list(levels))
    return (
        knn_section(replace(knn, metrics=knn.metrics.filter(kept)), noun, numbered=numbered) if knn else ""
    ) + (
        place_section(replace(places, metrics=places.metrics.filter(kept)), numbered=numbered)
        if places
        else ""
    )


def render(
    metrics: pl.DataFrame,
    summary: Summary,
    legend: Legend,
    pool: int,
    *,
    knn: KnnResults | None = None,
    places: PlaceResults | None = None,
    landuse: str = "yes",
    labelling_round: str = settings.DEFAULT_ROUND,
    sentences: str = "original",
    source_revision: str = settings.SOURCE_DATASET_REVISION,
    languages: pl.DataFrame | None = None,
) -> str:
    """Return the full README of one land-use pool's results."""
    kept = SENTENCES[sentences][1]
    counts = level_counts(legend)
    finest = candidates(legend)
    broad, example = _broad_and_example(finest)
    truncated = 100 * summary.truncated / summary.sentences
    title = card_title(
        "eunis",
        "sentence",
        landuse,
        labelling_round=labelling_round,
        sentences=sentences,
    )
    body = f"""
# PAMPA Assessment: {title}

How much does a sentence about a place tell about the habitat there? Three experiments on English sentences from the [PAMPA Corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), all checked against the [EUNIS habitat map]({LEGEND_RECORD}):

1. **A language model reads each sentence** and names the habitat classes ({summary.sentences:,} sentences).
2. **Nearest neighbours per sentence:** each sentence takes the classes of the most similar sentences from other regions.
3. **Nearest neighbours per place:** the same, with all the sentences about a place pooled together.

![Map of the sentences: one hexagon per sampling area, coloured by number of sentences](assets/worldmap.png)

## Scoring

- **Truth:** the classes that cover at least 10% of the place's OpenStreetMap polygon on the EUNIS habitat map.
- **Classes:** answers use the {len(finest)} most detailed classes of the map's legend: {counts[MAX_LEVEL]} level-3 classes (for example `{example.identifier}` {example.name}) plus {len(finest) - counts[MAX_LEVEL]} classes with no finer split ({broad}).
- **Levels:** EUNIS is a tree. Level 1 has {counts[1]} broad classes, level 2 has {counts[2]}, level 3 has {counts[3]}. Answers are scored at all three: at level 1, `{example.identifier}` counts as `{example.path[0]}`. A class with no finer split keeps its name at every level.
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers, so common classes weigh most. **Macro F1** scores each class on its own and averages them, so rare classes count as much as common ones.
- **Baseline:** always answer the most common true class of the test set.
{INTERVAL_NOTE}

## Sentences

- **Source:** [{settings.SOURCE_DATASET}](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), revision `{_short(source_revision)}`.
- **Kept:** {kept}, {KEPT[landuse]}, and linked to exactly one polygon that has an EUNIS label: {pool:,} sentences.
- **Sample:** each sentence gets its H3 cell (resolution 5, about 250 km²). Cells take turns: one sentence from every cell, then a second from every cell, and so on, in a fixed random order (seed {settings.SEED}). The first {summary.sentences:,} sentences are kept. Any first part of this order is spread evenly over the map, so the first 1,000 or 10,000 rows are fair smaller samples.

## Experiment 1: a language model reads each sentence

[`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) read each sentence and named the habitat classes it thought the place has. The baseline here answers `{summary.baseline_class}` (in {summary.baseline_share:.0%} of sentences).

| Measure | Value |
|---|---|
| Sentences | {summary.sentences:,} |
| True classes per sentence (average) | {summary.gold_per_sentence:.2f} |
| Classes named by the model per sentence (average) | {summary.predicted_per_sentence:.2f} |
| Answers cut at {settings.MAX_NEW_TOKENS:,} tokens (counted as empty) | {truncated:.0f}% |

{results_section(metrics, summary)}
{language_section(languages, (1, 2, 3))}
### Prompt

Zero-shot: no examples. The full list of {len(finest)} classes is in every prompt.

```text
{prompt_example(legend)}
```

The last `FINAL:` line is read. Names not in the list are dropped (kept in `invalid`). An answer without a `FINAL:` line, or cut at the token limit, counts as empty.

### Settings

- **Model:** `{settings.MODEL_ID}`, revision `{_short(settings.MODEL_REVISION)}`, {settings.DTYPE}.
- **Decoding:** greedy (always the most likely token), repetition penalty {settings.REPETITION_PENALTY}, up to {settings.MAX_NEW_TOKENS:,} new tokens. The chat template's thinking mode is off, but the model still reasons briefly in its answer before the `FINAL:` line.
- **Engine:** `{settings.ENGINE}`, on Grid'5000 GPUs.

{experiment_sections(knn, places)}
{files_section(_published(knn, places), columns_table())}
## Limitations

- The truth comes from a modelled habitat map, not from the sentence. A sentence about a hotel may sit in a forest polygon.
- Experiment 1 uses one prompt, no examples and no tuning.
- Source texts keep their own licences (ODbL, CC-BY-SA 4.0 and others).

Code: {code_reference(CODE)}.
"""
    return front_matter() + body
