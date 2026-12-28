"""The data the diagrams show, read from the releases of ``releases.csv`` and from the packages' settings.

Writes, next to this file:

- ``numbers.json``: the counts of the two pipeline diagrams, and the settings the assessment and ground-truth
  diagrams state
- ``teaser/data.json``: the polygon, the sentence, the photo, the captions and the labels of the teaser

Each part of ``numbers.json`` and the teaser name the revision they were read at, so the tests can tell when
one is older than its release. Reads only the columns it needs over the network: a few hundred MB, 2 minutes.

Run:  uv run --project ../packages/assessment --with ../packages/photos python read_data.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import polars as pl
import shapely
from pampa_assessment import settings
from pampa_assessment.neighbours import knn
from pampa_assessment.prepare import pool
from pampa_photos.curate import cap

HERE = Path(__file__).parent
with (HERE / "releases.csv").open(encoding="utf-8") as file:
    RELEASES = {row["dataset"]: row for row in csv.DictReader(file)}
NUMBERS = HERE / "numbers.json"
TEASER = HERE / "teaser" / "data.json"

POLYGON = "way/330756627"
SENTENCE = "cf031fdc568c1f4075af86b5f7ecba4d"
SENTENCE_FOLDER = "data/wikipedia/deu_Latn"
PHOTO = "05da6bea8a9e743a"  # on Wikimedia, taken inside POLYGON
# The parts of each caption the teaser quotes, word for word.
EXCERPTS = {
    "gemma4": (
        "wide stretches of light tan, sandy bare soil",
        "alongside patches of low, rugged vegetation",
    ),
    "lfm3_vl": (
        "a coastal or dune environment, characterized by a combination of sandy soils and sparse vegetation",
    ),
}
SCHEMES = ("eunis", "worldcover")


def scan(dataset: str, files: str) -> pl.LazyFrame:
    """The Parquet ``files`` of ``dataset`` at its release."""
    release = RELEASES[dataset]
    return pl.scan_parquet(f"hf://datasets/{release['repo']}@{release['revision']}/{files}")


def count(rows: pl.LazyFrame) -> int:
    """How many rows ``rows`` has."""
    return int(rows.select(pl.len()).collect(engine="streaming").item())


def only(rows: pl.LazyFrame) -> dict[str, Any]:
    """The single row of ``rows``. Any other number of rows is an error."""
    found = rows.collect(engine="streaming")
    if found.height != 1:
        message = f"expected one row, found {found.height}"
        raise ValueError(message)
    return found.row(0, named=True)


def corpus_numbers() -> dict[str, Any]:
    """Sentences, polygons with text, and sentences each model labels as describing land use."""
    data = scan("corpus", "data/*/*/*.parquet")
    said_yes = {
        f"{model}_relevant": count(
            scan("corpus", f"labels/{folder}/decisions.parquet").filter(pl.col("decision") == "yes")
        )
        for model, folder in (("lfm", "lfm25"), ("gemma", "gemma4"))
    }
    return {
        "revision": RELEASES["corpus"]["revision"],
        "sentences": count(data),
        "polygons": count(data.select(pl.col("polygon_ids").explode()).unique()),
        **said_yes,
    }


def photos_numbers() -> dict[str, Any]:
    """Photos in the dataset (those whose image was downloaded) and the platforms they come from."""
    photos = scan("photos", "index/*.parquet").filter(pl.col("status") == "ok")
    return {
        "revision": RELEASES["photos"]["revision"],
        "photos": count(photos),
        "platforms": count(photos.select("platform").unique()),
    }


def settings_numbers() -> dict[str, float]:
    """The settings the diagrams state, from the code that applies them."""
    return {
        "photos_per_cell": cap.CAP,
        "class_min_share": pool.GOLD_MIN_SHARE,
        "sampled_texts": settings.LIMIT,
        "sampling_resolution": pool.H3_RESOLUTION,
        "split_resolution": knn.SPLIT_RESOLUTION,
        "test_share": knn.TEST_SHARE,
        "vote_share": knn.VOTE_SHARE,
    }


def excerpt(caption: str, parts: tuple[str, ...]) -> str:
    """``parts`` of ``caption`` as one quote. A part the caption does not hold is an error."""
    missing = [part for part in parts if part not in caption]
    if missing:
        message = f"not in the caption: {missing}"
        raise ValueError(message)
    return f'"… {" … ".join(parts)}\u00a0…"'  # no line break before the last mark


def labels(scheme: str) -> dict[str, Any]:
    """The polygon's class with the largest share, that share, and the class of the photo's pixel."""
    polygons = scan("corpus", f"polygons/{scheme}/*.parquet")
    code, name = pl.col(f"max_{scheme}_share_code"), pl.col(f"max_{scheme}_share_label")
    polygon = only(polygons.filter(pl.col("polygon_id") == POLYGON))
    photos = scan("assessment", f"{scheme}/photos/gemma4/llm/predictions.parquet")
    pixel = only(photos.filter(pl.col("id") == f"wikimedia/{PHOTO}").select("gold_codes"))
    [pixel_code] = pixel["gold_codes"]
    pixel_name = polygons.filter(code == pixel_code).select(name).first().collect().item()
    return {
        "polygon": polygon[f"max_{scheme}_share_label"].replace(" - ", " "),
        "share": max(polygon[f"{scheme}_shares"]),
        "photo": pixel_name.replace(" - ", " "),
    }


def teaser() -> dict[str, Any]:
    """Everything the teaser shows of its polygon, sentence and photo."""
    photo = pl.col("photo_id") == PHOTO
    polygon = only(scan("corpus", "polygons/shapes/*.parquet").filter(pl.col("polygon_id") == POLYGON))
    sentence = only(scan("corpus", f"{SENTENCE_FOLDER}/*.parquet").filter(pl.col("id") == SENTENCE))
    point = only(scan("photos", "index/*.parquet").filter(photo, pl.col("platform") == "wikimedia"))
    captions = {
        model: only(scan("photos", f"captions/{model}/wikimedia/*.parquet").filter(photo))["caption"]
        for model in EXCERPTS
    }
    return {
        "revisions": {name: RELEASES[name]["revision"] for name in ("corpus", "photos", "assessment")},
        "polygon": {
            "id": POLYGON,
            "area_m2": polygon["area_m2"],
            "rings": [
                shapely.get_coordinates(part.exterior).tolist()
                for part in shapely.get_parts(shapely.from_wkb(polygon["geometry"]))
            ],
        },
        "sentence": {"text": sentence["text"].strip(), "text_en": sentence["text_en"]},
        "photo": {"lat": point["lat"], "lon": point["lon"]},
        "captions": {model: excerpt(captions[model], parts) for model, parts in EXCERPTS.items()},
        "labels": {scheme: labels(scheme) for scheme in SCHEMES},
    }


def write(path: Path, values: dict[str, Any], indent: int | None = 2) -> None:
    """``values`` as JSON in ``path``."""
    path.write_text(json.dumps(values, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    """Read both files' values and write them."""
    write(
        NUMBERS,
        {"corpus": corpus_numbers(), "photos": photos_numbers(), "settings": settings_numbers()},
    )
    write(TEASER, teaser(), indent=None)


if __name__ == "__main__":
    main()
