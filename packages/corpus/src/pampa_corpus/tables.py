"""The one description of the corpus' tables: every config of its card, column by column.

The nightly card check, the data contracts, the card's column tables and ``docs/tables.md`` all read
``DATASET`` (see ``pampa_common.tables``). A new column is described here first.
"""

from pampa_common.countries import CONTINENTS
from pampa_common.tables import WITH_TYPE, Column, Dataset, Field, Table, card_table

# The licence of the sentences of each source.
LICENSES = {
    "website": "other",
    "osm_description": "ODbL-1.0",
    "wikipedia": "CC-BY-SA-4.0",
    "wikivoyage": "CC-BY-SA-4.0",
}
_BORDERS = (
    "The country and continent of `lat` and `lon`, from the "
    "[Natural Earth](https://www.naturalearthdata.com) v5.1.2 borders. A place outside every border takes "
    "the nearest one within 0.1°, and is empty farther out at sea"
)
_VECTOR = Column("vector", "list[float16, 1024]", required=True)

SENTENCE_FIELDS = (
    Field("The id of the sentence", Column("id", "string", required=True)),
    Field("The sentence", Column("text", "string", required=True)),
    Field("Language and script, for example `fra_Latn`", Column("language", "string", required=True)),
    Field(
        "`website`, `osm_description`, `wikipedia` or `wikivoyage`",
        Column("source", "string", values=tuple(LICENSES), required=True),
    ),
    Field(
        "The polygons that the text is linked to, for example `way/123`",
        Column("polygon_ids", "list[string]", required=True),
    ),
    Field(
        "The Geofabrik extract of the first polygon, for example `afghanistan`",
        Column("region", "string", required=True),
    ),
    Field(_BORDERS, Column("country", "string"), Column("continent", "string", values=CONTINENTS)),
    Field(
        "The centre of the first polygon (WGS 84)",
        Column("lat", "float64", required=True),
        Column("lon", "float64", required=True),
    ),
    Field("The OSM `name` of the first polygon", Column("name", "string")),
    Field(
        "The main OSM tag of the first polygon, for example `landuse=forest`",
        Column("osm_tag", "string"),
    ),
    Field("The area of the first polygon, in m²", Column("area_m2", "float64", required=True)),
    Field(
        "The web page, the OSM object or the exact Wikipedia revision",
        Column("url", "string", required=True),
    ),
    Field(
        "`ODbL-1.0`, `CC-BY-SA-4.0` or `other`",
        Column("license", "string", values=("ODbL-1.0", "CC-BY-SA-4.0", "other"), required=True),
    ),
)
TRANSLATION_FIELDS = (
    Field("The sentence in English, null when not translated", Column("text_en", "string")),
    Field(
        "`original` (already English), `nllb` (translated) or `unsupported`",
        Column("translation", "string", values=("original", "nllb", "unsupported"), required=True),
    ),
    Field(
        "The NLLB code of the source language, for example `fra_Latn`",
        Column("translation_language", "string"),
    ),
    Field(
        "The checks that the translation failed, for example `wrong_language`",
        Column(
            "translation_flags",
            "list[string]",
            values=(
                "empty",
                "repetition_loop",
                "length_ratio_outlier",
                "untranslated_copy",
                "wrong_language",
                "truncated",
                "input_truncated",
            ),
        ),
    ),
)
LABEL_FIELDS = (
    Field(
        "Whether the sentence describes land use, says each model: `yes`, `no`, or `failed` when it gave no "
        "usable answer. The same as `decision` in `labels/`",
        *(
            Column(f"label_{alias}", "string", values=("yes", "no", "failed"), required=True)
            for alias in ("lfm25", "gemma4")
        ),
    ),
)
# Why a text is not about the place it is linked to.
PAGE_ISSUES = ("gambling", "takeover", "spam", "domain_notice", "hosting_notice")
ISSUE_FIELDS = (
    Field(
        "Why the text is probably not about the place, null when nothing was found. The web page now shows: "
        "`gambling`, `takeover` (likely another owner), `spam` (adult, drugs, pharmacy or loans), "
        "`domain_notice` (for sale, parked or expired) or `hosting_notice` (suspended or empty site)",
        Column("text_issue", "string", values=PAGE_ISSUES),
    ),
)
DECISION_FIELDS = (
    Field("The `id` of the sentence", Column("id", "string", required=True)),
    Field("The SHA-256 of `text`", Column("text_sha256", "string", required=True)),
    Field(
        "`yes`, `no`, or `failed` when the model gave no usable answer",
        Column("decision", "string", values=("yes", "no", "failed"), required=True),
    ),
    Field(
        "Why the answer is not usable. Null when it is usable, or when the model never labelled the sentence",
        Column(
            "failure",
            "string",
            values=(
                "input_too_long",
                "truncated",
                "unclosed_think",
                "empty",
                "ambiguous",
                "non_english_token",
                "no_label",
            ),
        ),
    ),
    Field(
        "`reasoned` (after thinking) or `direct`, null when `failed`",
        Column("answer", "string", values=("reasoned", "direct")),
    ),
)
SHAPE_FIELDS = (
    Field("The polygon, for example `way/123`", Column("polygon_id", "string", required=True)),
    Field(
        "The type of the OpenStreetMap object",
        Column("osm_type", "string", values=("way", "relation"), required=True),
    ),
    Field("The number of the OpenStreetMap object", Column("osm_id", "int64", required=True)),
    Field("The OSM `name` of the polygon", Column("name", "string")),
    Field("The main OSM tag of the polygon, for example `landuse=forest`", Column("osm_tag", "string")),
    Field(
        "The Geofabrik extract of the polygon, for example `afghanistan`",
        Column("region", "string", required=True),
    ),
    Field(_BORDERS, Column("country", "string"), Column("continent", "string", values=CONTINENTS)),
    Field(
        "The centre of the polygon (WGS 84)",
        Column("lat", "float64", required=True),
        Column("lon", "float64", required=True),
    ),
    Field("The area of the polygon, in m²", Column("area_m2", "float64", required=True)),
    Field("The shape, as WKB (GeoParquet, WGS 84)", Column("geometry", "binary", required=True)),
)

_HOME = Field(
    "The region of the text, as in `sentences`, or `several` when it is written in more than one. The rows "
    "are sorted by it, `several` first",
    Column("region", "string", required=True),
)


def _map_labels(prefix: str, name: str) -> Table:
    """The labels that a land map gives the polygons: ``polygons/<prefix>``."""
    label = Column(f"max_{prefix}_share_label", "string")
    return Table(
        prefix,
        (f"polygons/{prefix}/*.parquet",),
        f"One row per polygon, with its {name} classes",
        (
            Field("The `polygon_id` of `shapes`", Column("polygon_id", "string", required=True)),
            Field(
                "Whether the bounding box of the polygon touches the map",
                Column("overlaps_raster", "bool", required=True),
            ),
            Field(f"The {name} codes in the polygon", Column(f"{prefix}_code", "list[uint16]")),
            Field("The share of each code, in the same order", Column(f"{prefix}_shares", "list[float64]")),
            Field("The code with the largest share", Column(f"max_{prefix}_share_code", "uint16")),
            Field("The name of that code", label),
            Field(
                "`polygon` (the pixels inside it) or `centroid` (the pixel under its centre, when no pixel "
                "centre is inside)",
                Column("label_method", "string", values=("polygon", "centroid")),
            ),
            Field(
                "Why the polygon has no label, else null",
                Column(
                    "unlabelled_reason",
                    "string",
                    values=("bounding_box_no_overlap", "centroid_outside_raster", "nodata", "all_nodata"),
                ),
            ),
        ),
    )


DATASET = Dataset(
    "NoeFlandre/PAMPA-Corpus",
    (
        Table(
            "sentences",
            ("data/*/*/*.parquet",),
            "One row per sentence",
            (*SENTENCE_FIELDS, *TRANSLATION_FIELDS, *LABEL_FIELDS, *ISSUE_FIELDS),
        ),
        *(
            Table(
                f"labels_{alias}",
                (f"labels/{alias}/decisions.parquet",),
                f"One row per sentence, with the label of {model}",
                DECISION_FIELDS,
            )
            for alias, model in (("lfm25", "LFM2.5"), ("gemma4", "Gemma"))
        ),
        Table("shapes", ("polygons/shapes/*.parquet",), "One row per polygon", SHAPE_FIELDS),
        Table(
            "embeddings",
            ("embeddings/*.parquet",),
            "One row per distinct text of the sentences that at least one model labelled relevant",
            (
                Field("The SHA-256 of `text`", Column("text_sha256", "string", required=True)),
                _HOME,
                Field("The embedding of the text, of length 1", _VECTOR),
            ),
        ),
        _map_labels("eunis", "EUNIS"),
        _map_labels("worldcover", "ESA WorldCover"),
        Table(
            "embeddings_en",
            ("embeddings_en/*.parquet",),
            "One row per distinct English translation of those sentences",
            (
                Field("The SHA-256 of `text_en`", Column("text_en_sha256", "string", required=True)),
                _HOME,
                Field("The embedding of the translation, of length 1", _VECTOR),
            ),
        ),
    ),
    (
        card_table((*SENTENCE_FIELDS, *TRANSLATION_FIELDS, *LABEL_FIELDS, *ISSUE_FIELDS), WITH_TYPE),
        card_table(DECISION_FIELDS, WITH_TYPE),
    ),
)
