"""A tiny Corpus: what the published one holds, in its folders and columns, with a few hundred sentences."""

from __future__ import annotations

import hashlib
import io
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from huggingface_hub import CommitOperationAdd
from pampa_common import harrier
from pampa_common.digest import sha256_text
from rehearsal.inside import standins

from pampa_corpus import facts, geofabrik
from pampa_corpus.build.release import REPO
from pampa_corpus.label import repair
from pampa_corpus.tables import LICENSES
from pampa_corpus.translate import models

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

TAGS = ("v1.0", "v2.3", "v2.4", "v4.0.2", "v5.3")
PLACES = ((1.0, 1.0), (1.0, 8.0), (8.0, 1.0), (8.0, 8.0))  # far apart: four cells of the maps
TEXTS_PER_PLACE = 21  # a cell of the PCA maps needs 20
CARD = "# PAMPA Corpus\n\nNLLB translated 84 (84 distinct texts from the sentences).\n"
TRANSLATED = {
    "translation": pl.String,
    "translation_language": pl.String,
    "translation_flags": pl.List(pl.String),
}

ARTICLE = "https://fr.wikipedia.org/w/index.php?oldid={}"  # the permalink of a place's article


def page(place: int) -> str:
    """The website of a place."""
    return f"https://example.org/{place}"


def parquet(frame: pl.DataFrame | pa.Table) -> bytes:
    """A table as the bytes of a Parquet file."""
    table = frame.to_arrow() if isinstance(frame, pl.DataFrame) else frame
    stream = io.BytesIO()
    pq.write_table(table, stream, compression="zstd")
    return stream.getvalue()


def shard(folder: str, number: int = 0, total: int = 1) -> str:
    """The path of one file of a table."""
    return f"{folder}/train-{number:05d}-of-{total:05d}.parquet"


def _exported(places: Sequence[int]) -> bytes:
    """What osmium exports from an extract: the polygons of some places, each with its website."""
    lines = []
    for place in places:
        lat, lon = PLACES[place]
        box = shapely.to_wkb(shapely.box(lon - 0.1, lat - 0.1, lon + 0.1, lat + 0.1), hex=True)
        tags = json.dumps({"landuse": "forest", "name": f"Place {place}", "website": page(place)})
        lines.append(f"{box}\tway\t{place + 1}\t{tags}\n")
    return "".join(lines).encode()


def extract_files(extracts: Mapping[str, Sequence[int]]) -> dict[str, bytes]:
    """The dataset of the raw extracts: each stem's file, which holds these places, and the index."""
    data = {f"{stem}.osm.pbf": _exported(places) for stem, places in extracts.items()}
    index = "".join(f"{name},{hashlib.sha256(content).hexdigest()}\n" for name, content in data.items())
    return {**data, geofabrik.INDEX: f"file,sha256\n{index}".encode()}


def fetched_texts() -> dict[str, bytes]:
    """The tables of `texts/` that the rebuild reads: each place has an article, and no description."""
    numbers = range(len(PLACES))
    documents = pl.DataFrame(
        {
            "document_id": [f"article-{i}" for i in numbers],
            "language": ["fr"] * len(PLACES),
            "project": ["wikipedia"] * len(PLACES),
            "revision_id": [100 + i for i in numbers],
            "wikidata": [f"Q{i + 1}" for i in numbers],
            "title": [f"Lieu {i}" for i in numbers],
            "page_id": [10 + i for i in numbers],
            "full_text": ["The rebuild does not read it."] * len(PLACES),
        }
    )
    descriptions = {
        "description_identity": pl.String,
        "osm_type": pl.String,
        "osm_id": pl.Int64,
        "sentences": pl.List(pl.String),
    }
    tables = {
        "osm/wiki_links": documents.select(
            "document_id",
            polygon_id=pl.Series([f"testland-latest:way:{2 * (i + 1)}" for i in numbers]),
            osm_type=pl.lit("way"),
            osm_id=pl.Series([2 * (i + 1) for i in numbers]),
        ),
        "osm/descriptions": pl.DataFrame(schema=descriptions),
        "wikidata/facts": pl.DataFrame(
            schema=dict.fromkeys(facts.READ, pl.String) | {"numeric_value": pl.Float64}
        ),
        "wikipedia/documents": documents,
        "wikivoyage/documents": documents.clear(),
    }
    return {shard(f"texts/{name}"): parquet(table) for name, table in tables.items()}


def close_editions() -> dict[str, bytes]:
    """More tables of `texts/`: an article that no release split, and one that has sentences.

    Their editions are close to a language of SaT, but it does not know their codes.
    """
    articles = pl.DataFrame(
        {
            "document_id": ["never-split", "split"],
            "language": ["arz", "simple"],
            "project": ["wikipedia"] * 2,
            "revision_id": [500, 501],
            "wikidata": ["Q1", "Q2"],
            "title": ["Place 0", "Place 1"],
            "page_id": [50, 51],
        }
    )
    sections = articles.select("document_id", "project", "language", "revision_id").with_columns(
        section_index=pl.lit(0, pl.Int64), text=pl.Series(["Ghaba. Bohayra.", "A wood."])
    )
    known = sentence("wikipedia", "eng_Latn", "A wood.", 1)
    known["url"] = "https://simple.wikipedia.org/w/index.php?oldid=501"
    links = articles.select(
        "document_id",
        polygon_id=pl.Series(["way/1", "way/2"]),
        osm_type=pl.lit("way"),
        osm_id=pl.Series([1, 2]),
    )
    return {
        shard("texts/wikipedia/documents", 1, 2): parquet(articles),
        shard("texts/wikipedia/sections"): parquet(sections),
        shard("texts/osm/wiki_links", 1, 2): parquet(links),
        shard("data/wikipedia/eng_Latn"): parquet(rows([known])),
    }


def relevant(text: str) -> str:
    """The label that both models give: a sentence that names a forest is relevant."""
    return "yes" if "forest" in text.lower() else "no"


def sentence(source: str, language: str, text: str, place: int, *, translated: bool = True) -> dict[str, Any]:
    """One row of `data/`. The fake NLLB translates by writing in capitals."""
    english = language == "eng_Latn"
    lat, lon = PLACES[place]
    row = {
        "id": sha256_text(f"{source}{text}{place}")[:32],
        "text": text,
        "language": language,
        "source": source,
        "polygon_ids": [f"way/{place + 1}"],
        "region": "testland",
        "country": "Testland",
        "continent": "Europe",
        "lat": lat,
        "lon": lon,
        "name": f"Place {place}",
        "osm_tag": "landuse=forest",
        "area_m2": 100.0 * (place + 1),
        "url": page(place) if source == "website" else ARTICLE.format(100 + place),
        "license": LICENSES[source],
        "text_en": None,
        "translation": None,
        "translation_language": None,
        "translation_flags": None,
        "label_lfm25": relevant(text),
        "label_gemma4": relevant(text),
        "text_issue": None,
    }
    if translated:
        row["text_en"] = text if english else text.upper()
        row["translation"] = "original" if english else "nllb"
        row["translation_language"] = None if english else language
        row["translation_flags"] = [] if english else ["untranslated_copy"]  # what the checks say of it
    return row


def rows(sentences: Sequence[dict[str, Any]]) -> pl.DataFrame:
    """Rows of `data/`, with the types they are published in."""
    return pl.DataFrame(
        sentences, schema_overrides={"text_en": pl.String, "text_issue": pl.String, **TRANSLATED}
    )


def published_sentences() -> dict[str, list[dict[str, Any]]]:
    """The rows on main, per folder: each place has relevant ones in both languages, and some that are not."""
    numbers = [(place, i) for place in range(len(PLACES)) for i in range(TEXTS_PER_PLACE)]
    return {
        "data/website/eng_Latn": [
            sentence("website", "eng_Latn", f"The forest number {i} of place {p} is old and quiet.", p)
            for p, i in numbers
        ],
        "data/wikipedia/fra_Latn": [
            sentence("wikipedia", "fra_Latn", f"La grande forest {i} du lieu {p} est ancienne.", p)
            for p, i in numbers
        ]
        + [sentence("wikipedia", "fra_Latn", f"Horaires du lieu {p}.", p) for p in range(len(PLACES))],
    }


def new_sentences() -> dict[str, list[dict[str, Any]]]:
    """The rows of the pull request: main's, and some without a translation."""
    data = published_sentences()
    data["data/website/eng_Latn"] += [
        sentence("website", "eng_Latn", "A NEW FOREST TRAIL.", 0, translated=False)
    ]
    data["data/wikipedia/fra_Latn"] += [
        sentence("wikipedia", "fra_Latn", f"Une nouvelle forest {i}.", 1, translated=False) for i in range(3)
    ]
    data["data/wikipedia/deu_Latn"] = [
        sentence("wikipedia", "deu_Latn", f"Der neue forest {i}.", 2, translated=False) for i in range(2)
    ]
    return data


def decisions(data: dict[str, list[dict[str, Any]]]) -> bytes:
    """A labelling round's decisions."""
    every = [row for part in data.values() for row in part]
    return parquet(
        pl.DataFrame(
            {
                "id": [row["id"] for row in every],
                "text_sha256": [sha256_text(row["text"]) for row in every],
                "decision": [relevant(row["text"]) for row in every],
                "failure": pl.Series([None] * len(every), dtype=pl.String),
                "answer": ["reasoned"] * len(every),
            }
        )
    )


def vectors(key: str, texts: Sequence[str]) -> bytes:
    """A file of vectors, keyed by the hash of their text: those that the fake model gives."""
    drawn = np.stack([standins.vector(harrier.PROMPT + text, 1024) for text in texts])
    flat = pa.array(drawn.astype(np.float16).reshape(-1), type=pa.float16())
    column = pa.FixedSizeListArray.from_arrays(flat, 1024)
    return parquet(pa.table({key: [sha256_text(text) for text in texts], "vector": column}))


def _vector_files(folder: str, key: str, texts: Sequence[str]) -> dict[str, bytes]:
    """The vectors of `texts` in two files, the second with one no sentence uses."""
    half = len(texts) // 2
    return {
        shard(folder, 0, 2): vectors(key, texts[:half]),
        shard(folder, 1, 2): vectors(key, [*texts[half:], "a text that left the corpus"]),
    }


def shapes() -> bytes:
    boxes = [shapely.multipolygons([shapely.box(x - 0.1, y - 0.1, x + 0.1, y + 0.1)]) for y, x in PLACES]
    n = len(PLACES)
    return parquet(
        pl.DataFrame(
            {
                "polygon_id": [f"way/{i + 1}" for i in range(n)],
                "osm_type": ["way"] * n,
                "osm_id": list(range(1, n + 1)),
                "name": [f"Place {i}" for i in range(n)],
                "osm_tag": ["landuse=forest"] * n,
                "region": ["testland"] * n,
                "country": ["Testland"] * n,
                "continent": ["Europe"] * n,
                "lat": [lat for lat, _ in PLACES],
                "lon": [lon for _, lon in PLACES],
                "area_m2": [100.0 * (i + 1) for i in range(n)],
                "geometry": [shapely.to_wkb(box) for box in boxes],
            }
        )
    )


def files() -> dict[str, bytes]:
    """Every file of the published release."""
    data = published_sentences()
    kept = [row for part in data.values() for row in part if relevant(row["text"]) == "yes"]
    translated = [row["text_en"] for row in kept if row["translation"] == "nllb"]
    return {
        **{shard(folder): parquet(rows(part)) for folder, part in data.items()},
        "labels/lfm25/decisions.parquet": decisions(data),
        "labels/gemma4/decisions.parquet": decisions(data),
        **_vector_files("embeddings", "text_sha256", [row["text"] for row in kept]),
        **_vector_files("embeddings_en", "text_en_sha256", translated),
        shard("polygons/shapes"): shapes(),
        "README.md": CARD.encode(),
    }


def publish(hub) -> None:
    """The release on main and under its tags, pull request 1 with new rows, and two small models."""
    hub.publish(REPO, files(), tags=TAGS)
    assert hub.open_pull_request(REPO) == 1
    data = new_sentences()
    added = {
        **{shard(folder): parquet(rows(part)) for folder, part in data.items()},
        "labels/lfm25/decisions.parquet": decisions(data),
        "labels/gemma4/decisions.parquet": decisions(data),
    }
    operations = [CommitOperationAdd(path, content) for path, content in added.items()]
    hub.commit(REPO, "dataset", "refs/pr/1", operations, "New rows")
    hub.publish(
        models.GLOTLID_REPO, {models.GLOTLID_FILE: b"GlotLID"}, "model", tags=(models.GLOTLID_REVISION,)
    )


def raw_answers(alias: str) -> dict[str, bytes]:
    """The published outputs of a model, in two files."""
    folder = f"labels/{alias}/raw"
    return {shard(folder, i, 2): parquet(pl.DataFrame({"raw_output": [f"{alias} {i}"]})) for i in range(2)}


def propose_unlabelled(hub) -> None:
    """A pull request with main's sentences, three new ones, and one whose text already has its labels."""
    data = published_sentences()
    known = data["data/website/eng_Latn"][0]["text"]
    texts = ("A forest nobody labelled.", "A menu nobody labelled.", "Another forest, not labelled.", known)
    data["data/website/eng_Latn"] += [
        {**sentence("website", "eng_Latn", text, 3), "label_lfm25": None, "label_gemma4": None}
        for text in texts
    ]
    path = "data/website/eng_Latn"
    added = {shard(path): parquet(rows(data[path])), **raw_answers("lfm25"), **raw_answers("gemma4")}
    pull = hub.open_pull_request(REPO)
    operations = [CommitOperationAdd(name, content) for name, content in added.items()]
    hub.commit(REPO, "dataset", f"refs/pr/{pull}", operations, "New sentences")


def publish_benchmark(hub) -> None:
    """The relevance benchmark, at the revision that the labelling rounds are scored on."""
    main = hub.sha(REPO)
    items = pl.DataFrame(
        {
            "item_id": ["a", "b", "c"],
            "sentence": ["A forest.", "A menu.", "A forest path."],
            "label": ["yes", "no", "yes"],
        }
    )
    predictions = items.select(
        "item_id", run=pl.lit(repair.BENCHMARK_RUN), truncated=pl.col("item_id") == "c"
    )
    benchmark = {
        f"{repair.BENCHMARK}/items.parquet": parquet(items),
        f"{repair.BENCHMARK}/predictions.parquet": parquet(predictions),
    }
    hub.publish(REPO, benchmark, tags=(str(repair.BENCHMARK_REVISION),))
    hub.set_main(REPO, main)
