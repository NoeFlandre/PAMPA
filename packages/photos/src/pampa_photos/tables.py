"""The one description of the photo tables: every config of the card, column by column.

The nightly card check, the card's column table and ``docs/tables.md`` all read ``DATASET`` (see
``pampa_common.tables``). A new column is described here first. The configs of one platform (``flickr``, ...)
load a part of ``photos``.
"""

from __future__ import annotations

from pampa_common.countries import CONTINENTS
from pampa_common.tables import Column, Dataset, Field, Table, card_table

PLATFORMS = (
    "flickr",
    "inaturalist",
    "iwildcam",
    "mapillary",
    "snapshotusa",
    "wikimedia",
    "wildlife_insights",
    "wildobs",
)
_SIDES = "`embeddings`: 768 numbers; caption embeddings: 1,024 numbers"

KEY = Field(
    "the photo on its platform; joins every config",
    Column("platform", "string", values=PLATFORMS, required=True),
    Column("photo_id", "string", required=True),
)
IMAGE = Field(
    "the photo (Hugging Face `Image`); empty when its license does not allow sharing it",
    Column("image", "struct[bytes: binary, path: string]"),
)
PLACE = Field(
    "as in the source table",
    Column("lat", "float64", required=True),
    Column("lon", "float64", required=True),
)
COUNTRY = Field(
    "from `lat` and `lon`, Natural Earth v5.1.2 (see [Photos](#photos)); empty at sea",
    Column("country", "string"),
    Column("continent", "string", values=CONTINENTS),
)
CAPTURED = Field(
    "when the photo was taken, as its platform gives it, in text: iNaturalist gives the date only, and "
    "Flickr the camera's local time (its `Z` is not a real time zone)",
    Column("captured_at", "string"),
)
LICENSE = Field("the license of the photo", Column("license", "string", required=True))
LINKS = Field(
    "public link of the photo (its page for Mapillary, empty for the camera traps), link downloaded",
    Column("url", "string"),
    Column("fetch_url", "string"),
)
STATUS = Field("`ok`, or why there is no photo (`http_404`, ...)", Column("status", "string", required=True))
BYTES = Field("size of the image", Column("bytes", "int64", required=True))
CAPTION = Field(
    "captions: the paragraph, why it stopped, its length in tokens",
    Column("caption", "string", required=True),
    Column("finish_reason", "string", values=("stop", "length"), required=True),
    Column("n_new_tokens", "int32", required=True),
)
IMAGE_VECTOR = Field(_SIDES, Column("vector", "list[float16, 768]", required=True))
CAPTION_VECTOR = Field(_SIDES, Column("vector", "list[float16, 1024]", required=True))
SCORE = Field("`scores`: the landscape score", Column("score_landscape", "float64", required=True))
_FILE = (
    "every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried"
)
POLYGON = Field(
    "`polygons`: a polygon of [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) that "
    "the photo was taken in, for example `way/123`, and its area in m²",
    Column("polygon_id", "string", required=True),
    Column("area_m2", "float64", required=True),
)
INDEX_SHARD = Field(_FILE, Column("shard", "string"))
SHARD = Field(_FILE, Column("shard", "string", required=True))
EMBEDDED = Field(
    "`index`: whether the photo has an image embedding", Column("embedded", "bool", required=True)
)
SHAPE = Field(
    "`flags`: image size, how well its edges join (filled only for the 360° candidates, photos at least 400 "
    "px wide and twice as wide as high; empty otherwise), 360° panorama",
    Column("width", "int32", required=True),
    Column("height", "int32", required=True),
    Column("edge_score", "float64"),
    Column("is_360", "bool", required=True),
)
LOCATION = Field(
    "`flags`: location artifacts",
    *(
        Column(name, "bool", required=True)
        for name in (
            "bad_location",
            "coarse_location",
            "stacked_location",
            "at_sea",
            "aircraft_view",
            "not_photo",
            "bad_timestamp",
        )
    ),
)
DISTANCES = Field(
    "`flags`: distance to the coast in km (0 on land), photos of the platform on the same point",
    Column("sea_km", "float64", required=True),
    Column("pile", "int32", required=True),
)
SIMILARITY = Field(
    "`flags`: cosine of the photo's two caption embeddings",
    Column("caption_similarity", "float32", required=True),
)
RUN = (
    Field(
        "captions: the name and the SHA-256 of the prompt",
        Column("prompt_version", "string", required=True),
        Column("prompt_sha256", "string", required=True),
    ),
    Field(
        "captions: the caption model and its commit on the Hub",
        Column("model", "string", required=True),
        Column("model_revision", "string", required=True),
    ),
    Field(
        "captions: the commit of the code that wrote the caption, `unknown` or `smoke` for some of the first "
        "runs",
        Column("code_commit", "string", required=True),
    ),
    Field(
        "captions: the sampling settings",
        Column("temperature", "float64", required=True),
        Column("top_p", "float64", required=True),
        Column("top_k", "int32", required=True),
        Column("seed", "int64", required=True),
    ),
    Field(
        "captions: the visual tokens per photo, and the most tokens a caption could have",
        Column("image_budget", "int32", required=True),
        Column("max_new_tokens", "int32", required=True),
    ),
    Field(
        "captions: when the caption was written (UTC), in text",
        Column("generated_at", "string", required=True),
    ),
)
# The card's column table, in its order.
CARD_FIELDS = (
    KEY,
    IMAGE,
    PLACE,
    COUNTRY,
    CAPTURED,
    LICENSE,
    LINKS,
    STATUS,
    BYTES,
    CAPTION,
    *RUN,
    IMAGE_VECTOR,
    CAPTION_VECTOR,
    SCORE,
    INDEX_SHARD,
    SHARD,
    EMBEDDED,
    SHAPE,
    LOCATION,
    DISTANCES,
    SIMILARITY,
    POLYGON,
)

# What the card leaves out.
_LINK = Field("public link of the photo, as in `photos`", Column("url", "string"), on_card=False)

DATASET = Dataset(
    "NoeFlandre/PAMPA-Photos",
    (
        Table(
            "photos",
            ("data/*/*.parquet",),
            "One row per photo that was downloaded, or that its host refused",
            (KEY, IMAGE, PLACE, COUNTRY, CAPTURED, LICENSE, LINKS, STATUS, BYTES),
        ),
        Table(
            "index",
            ("index/*.parquet",),
            "One row per link of the source table, with a photo or not",
            (KEY, PLACE, COUNTRY, CAPTURED, LICENSE, _LINK, STATUS, BYTES, INDEX_SHARD, EMBEDDED),
        ),
        Table(
            "embeddings",
            ("embeddings/*/*.parquet",),
            "One row per photo, with its SigLIP2 embedding",
            (KEY, IMAGE_VECTOR, SHARD),
        ),
        Table("scores", ("scores/*/*.parquet",), "One row per photo", (KEY, SCORE, SHARD)),
        Table(
            "flags",
            ("flags/*/*.parquet",),
            "One row per photo",
            (KEY, SHARD, SHAPE, LOCATION, DISTANCES, SIMILARITY),
        ),
        Table(
            "polygons",
            ("polygons/*/*.parquet",),
            "One row per photo and Corpus polygon that holds its point, of at most 100 km²",
            (KEY, POLYGON, SHARD),
        ),
        *(
            Table(
                f"captions_{alias}",
                (f"captions/{alias}/*/*.parquet",),
                f"One row per photo, with the caption of {model}",
                (KEY, CAPTION, *RUN, SHARD),
            )
            for alias, model in (("gemma4", "Gemma 4 E4B"), ("lfm3_vl", "LFM3-VL-2B"))
        ),
        *(
            Table(
                f"caption_embeddings_{alias}",
                (f"caption_embeddings/{alias}/*/*.parquet",),
                f"One row per caption of {model}, with its Harrier embedding",
                (KEY, CAPTION_VECTOR, SHARD),
            )
            for alias, model in (("gemma4", "Gemma 4 E4B"), ("lfm3_vl", "LFM3-VL-2B"))
        ),
    ),
    (card_table(CARD_FIELDS, ("column", "meaning")),),
)
