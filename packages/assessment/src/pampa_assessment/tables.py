"""The one description of the assessment tables: every config of the root card, column by column.

The nightly card check, the card's column table and ``docs/tables.md`` all read ``DATASET`` (see
``pampa_common.tables``). A new column is described here first.
"""

from __future__ import annotations

from pampa_common.tables import Column, Dataset, Field, Table, card_table

# The columns of the language model's answers, as the card shows them.
ANSWER_FIELDS = (
    Field(
        "Id of the text in its source: the sentence, or `<platform>/<photo_id>` for a caption",
        Column("id", "string", required=True),
    ),
    Field(
        "The text given to the model: a sentence or a photo caption", Column("text", "string", required=True)
    ),
    Field(
        "Region of the source corpus, or the platform of the photo", Column("region", "string", required=True)
    ),
    Field(
        "OpenStreetMap polygon the sentence describes, by its id in the Corpus since `v5.0`. For a caption, "
        "the same as `id`",
        Column("polygon_id", "string", required=True),
    ),
    Field("H3 cell (resolution 5) used for sampling", Column("cell", "string", required=True)),
    Field("Latitude of the place", Column("lat", "float64", required=True)),
    Field("Longitude of the place", Column("lon", "float64", required=True)),
    Field("Sampling round of the text in its cell", Column("round", "int64", required=True)),
    Field("Position in the sampling order (0 to 99,999)", Column("position", "int64", required=True)),
    Field(
        "True classes, as codes of the EUNIS or WorldCover map",
        Column("gold_codes", "list[int64]", required=True),
    ),
    Field(
        "True classes, as EUNIS or WorldCover identifiers",
        Column("gold_identifiers", "list[string]", required=True),
    ),
    Field("Full model answer", Column("raw_output", "string", required=True)),
    Field(
        "`stop` (answer ended) or `length` (cut at the token limit)",
        Column("finish_reason", "string", values=("stop", "length"), required=True),
    ),
    Field(
        "Classes the model named that exist in the list", Column("predicted", "list[string]", required=True)
    ),
    Field("Names the model gave that are not in the list", Column("invalid", "list[string]", required=True)),
    Field(
        "Empty, `truncated` or `no_final_line`",
        Column("parse_error", "string", values=("", "truncated", "no_final_line"), required=True),
    ),
    Field(
        "Run details: prompt, model, source, seed, engine, GPU, time",
        Column("prompt_version", "string", required=True),
        Column("model", "string", required=True),
        Column("model_revision", "string", required=True),
        Column("source_revision", "string", required=True),
        Column("seed", "int64", required=True),
        Column("engine", "string", required=True),
        Column("gpu", "string", required=True),
        Column("created_at", "string", required=True),
    ),
)
# What every table says of its pool.
POOL_FIELDS = (
    Field(
        "The map that gives the true classes: `eunis` or `worldcover`",
        Column("task", "string", values=("eunis", "worldcover"), required=True),
    ),
    Field(
        "What the text is: `sentences` (a corpus sentence) or `photos` (a photo caption)",
        Column("unit", "string", values=("sentences", "photos"), required=True),
    ),
    Field(
        "The group of sentences: `yes` or `no` (labelled as describing land use or not), `translated` "
        "(not in `llm_predictions`), or "
        "`matched` (English, from the same cells as the translated ones). Null for captions",
        Column("pool", "string", values=("yes", "no", "translated", "matched")),
    ),
    Field(
        "The labelling round of the sentences in the corpus. Null for captions",
        Column("labelling_round", "string", values=("lfm25-dspark-p2fb4856", "gemma4-e4b-p2fb4856")),
    ),
    Field(
        "The model that wrote the captions, `gemma4` or `lfm3_vl`. Null for sentences",
        Column("captioner", "string", values=("gemma4", "lfm3_vl")),
    ),
    Field(
        "The dataset the texts come from. `GeoReSeT-Corpus` and `GeoReSeT-geotagged-photos` are the former "
        "names of `PAMPA-Corpus` and `PAMPA-Photos`",
        Column("source_dataset", "string", required=True),
    ),
)
_REVISIONS = (
    Field(
        "The commit of that dataset",
        Column("source_revision", "string", required=True),
        on_card=False,
    ),
    Field(
        "The language model, or the embedding model of the nearest neighbours, and its commit",
        Column("model", "string", required=True),
        Column("model_revision", "string", required=True),
        on_card=False,
    ),
)


_K = Field(
    "The number of neighbours. Null for the language model",
    Column("k", "int64"),
    on_card=False,
)
_LEVEL = Field(
    "The level of the classes, 1 is the broadest",
    Column("level", "int64", required=True),
    on_card=False,
)


def _gap(metric: str) -> Field:
    """The gap in ``metric`` between a source and Wikipedia, with the ends of its interval."""
    return Field(
        f"The {metric} F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. "
        "Null for Wikipedia, Wikivoyage and `all`",
        *(Column(f"{metric}_f1_gap{end}", "float64") for end in ("", "_low", "_high")),
        on_card=False,
    )


def _described(name: str, meaning: str, kind: str = "string", values: tuple[str, ...] = ()) -> Field:
    """A column that is always filled, for the docs page."""
    return Field(meaning, Column(name, kind, values, required=True), on_card=False)


SOURCE_NAMES = ("wikipedia", "website", "osm_description", "wikivoyage")


def _scores(prefix: str, what: str, interval: str = "95% bootstrap interval") -> tuple[Field, ...]:
    """The micro and macro F1 of ``what``, each with the ends of its interval."""
    return tuple(
        Field(
            f"The {metric} F1 of {what} (0 to 1), and its {interval}",
            *(Column(f"{prefix}{metric}_f1{end}", "float64", required=True) for end in ("", "_low", "_high")),
            on_card=False,
        )
        for metric in ("micro", "macro")
    )


DATASET = Dataset(
    "NoeFlandre/PAMPA-Assessment",
    (
        Table(
            "results",
            ("results/metrics.parquet",),
            "One row per pool, method, k and level",
            (
                *POOL_FIELDS,
                *_REVISIONS,
                Field(
                    "The language model, or the nearest neighbours of each text or of each place",
                    Column("method", "string", values=("llm", "knn", "knn_places"), required=True),
                    on_card=False,
                ),
                _K,
                _LEVEL,
                Field("The texts scored", Column("texts", "int64", required=True), on_card=False),
                *_scores("", "the method"),
                Field(
                    "The class the baseline always answers",
                    Column("baseline", "string", required=True),
                    on_card=False,
                ),
                *_scores("baseline_", "the baseline"),
                Field(
                    "The classes that the macro F1 averages",
                    Column("labels", "int64", required=True),
                    on_card=False,
                ),
            ),
        ),
        Table(
            "captioners",
            ("results/captioners.parquet",),
            "One row per map, method, level and metric: both captioners on the same test photos",
            (
                POOL_FIELDS[0],
                Field(
                    "The language model, or the nearest neighbours of each caption",
                    Column("method", "string", values=("llm", "knn"), required=True),
                    on_card=False,
                ),
                _K,
                _LEVEL,
                Field(
                    "The score of the row, a micro or a macro F1",
                    Column("metric", "string", values=("micro_f1", "macro_f1"), required=True),
                    on_card=False,
                ),
                Field("The photos scored", Column("texts", "int64", required=True), on_card=False),
                Field(
                    "The score of the captions of each captioner (0 to 1)",
                    Column("gemma4", "float64", required=True),
                    Column("lfm3_vl", "float64", required=True),
                    on_card=False,
                ),
                Field(
                    "`gemma4` minus `lfm3_vl`, and its 95% interval from resamples of the same photos",
                    *(Column(f"gap{end}", "float64", required=True) for end in ("", "_low", "_high")),
                    on_card=False,
                ),
            ),
        ),
        Table(
            "sources",
            ("results/sources.parquet",),
            "The held-out sentences on land use scored per source: one row per pool, mix, source and method",
            (
                *(field for field in POOL_FIELDS if field.columns[0].name not in {"unit", "captioner"}),
                _REVISIONS[0],
                _described(
                    "mix",
                    "`sampled`: the texts as they are. `same`: weighted so that the three large sources have "
                    "the same mix of classes",
                    values=("sampled", "same"),
                ),
                _described(
                    "source", "The source of the texts, or `all` of them", values=("all", *SOURCE_NAMES)
                ),
                _described(
                    "training_texts",
                    "The texts of that source among which the neighbours are found. A text takes its "
                    "neighbours from every source",
                    "int64",
                ),
                _described(
                    "method",
                    "The most common class of the texts, the neighbours by location only, the neighbours by "
                    "text, or the language model",
                    values=("majority", "location", "knn", "llm"),
                ),
                Field(
                    "The number of neighbours. Null without neighbours", Column("k", "int64"), on_card=False
                ),
                _LEVEL,
                _described("texts", "The texts scored", "int64"),
                _described("texts_weighted", "Those with a weight above 0", "int64"),
                *_scores("", "the method", "95% interval, from resamples of the test regions"),
                _gap("micro"),
                _gap("macro"),
            ),
        ),
        Table(
            "text_sources",
            ("results/text_sources.parquet",),
            "One row per text of the pools of sentences on land use, with its source",
            (
                _described("id", "The `id` of the text"),
                _described(
                    "source", "Its source, the first folder of its path in the corpus", values=SOURCE_NAMES
                ),
            ),
        ),
        Table(
            "llm_predictions",
            # The answers on translated sentences have two more columns: they stay files.
            tuple(
                f"*/{texts}/*/llm/predictions.parquet"
                for texts in ("photos", "sentences/yes", "sentences/no", "sentences/matched")
            ),
            "One row per text, with the answer of the language model",
            (*ANSWER_FIELDS, *POOL_FIELDS),
        ),
        Table(
            "knn_predictions",
            ("*/photos/*/knn/predictions.parquet", "*/sentences/*/*/knn/predictions.parquet"),
            "One row per text and k, with the classes of its nearest neighbours",
            (
                *POOL_FIELDS,
                *_REVISIONS,
                Field(
                    "The `id` of the text",
                    Column("id", "string", required=True),
                    on_card=False,
                ),
                Field("The number of neighbours", Column("k", "int64", required=True), on_card=False),
                Field(
                    "The true classes",
                    Column("gold_identifiers", "list[string]", required=True),
                    on_card=False,
                ),
                Field(
                    "The classes the neighbours vote for",
                    Column("predicted", "list[string]", required=True),
                    on_card=False,
                ),
            ),
        ),
    ),
    (card_table((*ANSWER_FIELDS, *POOL_FIELDS), ("Column", "Meaning")),),
)
