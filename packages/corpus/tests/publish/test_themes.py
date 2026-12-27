import json
import re
from dataclasses import replace

import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pampa_common.layout import shard_file
from pampa_common.world import cell_rings

from pampa_corpus.publish import card, geo, stats, themes

# Five places, far apart, each with its own direction in a 4-d embedding space.
PLACES = [(48.8, 2.3), (-33.9, 18.4), (35.7, 139.7), (40.7, -74.0), (-22.9, -43.2)]
LANGUAGES = ["fra_Latn", "afr_Latn", "jpn_Jpan", "eng_Latn", "por_Latn"]


def _write_sentences(data: pl.LazyFrame, out, shards: int) -> int:
    """The distinct relevant texts (``id``, ``text``, ``language``, ``lat``, ``lon``) in ``shards`` files."""
    relevant = data.filter(pl.col("landuse")).select("id", "text", "language", "lat", "lon")
    rows = stats.smallest_ids(relevant, "text")
    out.mkdir(parents=True, exist_ok=True)
    size = -(-rows.height // shards)
    for i in range(shards):
        rows.slice(i * size, size).write_parquet(out / shard_file(i, shards))
    return rows.height


def _data(per_place: int) -> pl.LazyFrame:
    rng = np.random.default_rng(0)
    rows = []
    for p, ((lat, lon), language) in enumerate(zip(PLACES, LANGUAGES, strict=True)):
        rows.extend(
            (f"{p:02d}{i:04d}", f"place {p} sentence {i}", True, language, lat, lon) for i in range(per_place)
        )
    rows.append(("zz", "not relevant", False, "eng_Latn", 0.0, 0.0))
    rows.append(("zy", "place 0 sentence 0", True, "eng_Latn", 1.0, 1.0))  # duplicate text, larger id
    frame = pl.DataFrame(rows, schema=["id", "text", "landuse", "language", "lat", "lon"], orient="row")
    return frame.sample(fraction=1.0, shuffle=True, seed=int(rng.integers(100))).lazy()


def _embed(sentences, out):
    """The embeddings shard layout: id, lat, lon and a float16 vector per row."""
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(1)
    for path in sentences:
        rows = pq.read_table(path, columns=["id", "lat", "lon", "text"])
        places = [int(t.split()[1]) for t in rows.column("text").to_pylist()]
        vectors = np.eye(5, 4)[places] * (1 + np.arange(5)[places, None]) + rng.normal(
            0, 0.05, (len(places), 4)
        )
        flat = pa.array(vectors.astype(np.float16).reshape(-1), type=pa.float16())
        table = rows.drop_columns("text").append_column("vector", pa.FixedSizeListArray.from_arrays(flat, 4))
        pq.write_table(table, out / path.name)
    return sorted(out.glob("*.parquet"))


@pytest.fixture
def computed(tmp_path, monkeypatch):
    n = _write_sentences(_data(12), tmp_path / "sentences", 3)
    sentences = sorted((tmp_path / "sentences").glob("*.parquet"))
    embeddings = _embed(sentences, tmp_path / "embeddings")
    corpus = replace(themes.LANDUSE, min_texts=10)
    out = themes.compute(sentences, [str(p) for p in embeddings], tmp_path / "work", corpus)
    return n, out, tmp_path


def test_landuse_sentences_are_the_distinct_relevant_rows(tmp_path):
    n = _write_sentences(_data(12), tmp_path, 4)
    assert n == 60
    names = sorted(p.name for p in tmp_path.glob("*.parquet"))
    assert names == [shard_file(i, 4) for i in range(4)]
    assert names[0] == "train-00000-of-00004.parquet"
    rows = pl.read_parquet(tmp_path / "*.parquet")
    assert rows.columns == ["id", "text", "language", "lat", "lon"]
    assert rows["id"].to_list() == sorted(rows["id"].to_list())
    assert rows["text"].n_unique() == 60
    assert "zy" not in rows["id"]


def test_read_vectors(tmp_path):
    _write_sentences(_data(2), tmp_path / "s", 1)
    (path,) = _embed(sorted((tmp_path / "s").glob("*.parquet")), tmp_path / "e")
    ids, vectors = themes.read_vectors(str(path))
    assert ids.to_list() == pl.read_parquet(path)["id"].to_list()
    assert vectors.dtype == np.float16
    assert vectors.shape == (10, 4)


def test_compute(computed):
    n, out, _ = computed
    assert out.name == "landuse"
    hexagons = pl.read_parquet(out / "hexagons.parquet")
    assert hexagons.height == 5
    assert hexagons["n"].to_list() == [12] * 5
    assert hexagons.columns == ["hexagon", "n", "pc1", "pc2", "pc3"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sentences"] == n
    assert summary["cells"] == 5
    assert summary["explained"][0] > summary["explained"][1] > summary["explained"][2] > 0
    assert len(summary["explained"]) == themes.COMPONENTS
    assert sorted(p.name for p in out.iterdir()) == ["cells.parquet", "hexagons.parquet", "summary.json"]
    cells = pl.read_parquet(out / "cells.parquet")
    assert dict(list(cells.schema.items())[:2]) == {"cell": pl.UInt64, "n": pl.Int64}
    assert cells["n"].sum() == n


def test_compute_rejects_mismatched_shards(tmp_path):
    _write_sentences(_data(2), tmp_path / "s", 2)
    sentences = sorted((tmp_path / "s").glob("*.parquet"))
    embeddings = _embed(sentences, tmp_path / "e")
    with pytest.raises(ValueError, match="row for row"):
        themes.compute(sentences, embeddings[::-1], tmp_path / "w")


def _few_land_cells(monkeypatch):
    """A few land cells instead of the world's 75,000: drawing those takes 10 s a test."""
    land = np.array(
        sorted(h3_int.latlng_to_cell(lat, lon, geo.CELL_RESOLUTION) for lat, lon in PLACES), np.uint64
    )
    monkeypatch.setattr(themes.worldmap, "_land_rings", lambda resolution: cell_rings(land)[0])


def test_render(computed, monkeypatch):
    _few_land_cells(monkeypatch)
    _, _, tmp_path = computed
    corpus = replace(themes.LANDUSE, min_texts=10)
    result = themes.render(tmp_path / "work", tmp_path / "assets", corpus)
    assert isinstance(result, card.Themes)
    assert result.hexagons == 5
    assert result.corpus.min_texts == 10
    assert result.explained == pytest.approx(
        json.loads((tmp_path / "work/themes/landuse/summary.json").read_text())["explained"]
    )
    for name in ("map_pca.png", "map_pc1.png", "map_pc2.png", "map_pc3.png"):
        assert (tmp_path / "assets" / name).read_bytes()[:4] == b"\x89PNG"
    assert not (tmp_path / "work" / "pca_axes.md").exists()


def test_render_names_files_by_corpus(computed, monkeypatch):
    _few_land_cells(monkeypatch)
    _, out, tmp_path = computed
    work = tmp_path / "work"
    out.rename(work / "themes" / "english_pool")
    corpus = replace(themes.ENGLISH_POOL, min_texts=10)
    result = themes.render(work, tmp_path / "assets", corpus)
    assert result.corpus is corpus
    for name in ("map_pca_english_pool.png", "map_pc1_english_pool.png", "map_pc3_english_pool.png"):
        assert (tmp_path / "assets" / name).is_file()


def test_pairs_keep_only_one_language_with_its_vectors(tmp_path):
    _write_sentences(_data(4), tmp_path / "s", 2)
    sentences = sorted((tmp_path / "s").glob("*.parquet"))
    embeddings = _embed(sentences, tmp_path / "e")
    pairs = list(themes._pairs(sentences, embeddings, ["eng_Latn"] * len(sentences)))
    rows = pl.concat([rows for rows, _ in pairs])
    assert rows["language"].unique().to_list() == ["eng_Latn"]
    assert rows.height == 4
    for rows, vectors in pairs:
        assert len(vectors) == rows.height
        # Place 3 (English) has the longest vectors, 4 times the unit one plus noise.
        assert np.all(np.linalg.norm(vectors, axis=1) > 3.5)
    assert sum(len(v) for _, v in themes._pairs(sentences, embeddings, [""] * len(sentences))) == 20


def test_prefetched_keeps_order_whatever_the_lookahead():
    items = list(range(7))
    for ahead in (1, 3, 10):
        assert list(themes._prefetched(lambda x: x * x, items, ahead)) == [x * x for x in items]


def test_cell_means_average_each_text_in_its_cell_once(tmp_path):
    # Two neighbouring resolution-5 cells: 3 texts in one, 1 in the other. Each cell's mean is over its own
    # texts, each counted once.

    cell = int(geo.h3_cells(np.array([2.35]), np.array([48.85]))[0])
    parent = h3_int.cell_to_parent(cell, geo.CELL_RESOLUTION - 1)
    near = np.array(sorted(h3_int.cell_to_children(parent, geo.CELL_RESOLUTION))[:2], np.uint64)
    lat, lon = np.array([h3_int.cell_to_latlng(int(c)) for c in near]).T
    rows = pl.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "text": ["1", "2", "3", "4"],
            "language": ["eng_Latn"] * 4,
            "lat": [lat[0]] * 3 + [lat[1]],
            "lon": [lon[0]] * 3 + [lon[1]],
        }
    )
    (tmp_path / "s").mkdir()
    rows.write_parquet(tmp_path / "s" / "x.parquet")
    cells = themes._locate([tmp_path / "s" / "x.parquet"], [""])
    assert cells.ids.tolist() == [int(c) for c in near]
    assert cells.texts.tolist() == [3, 1]
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    means = themes._cell_means([(rows, vectors)], cells)
    assert means.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    kept, display_means, texts = themes._display(cells, means, 1)
    assert kept.tolist() == [int(c) for c in near]
    assert display_means.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert texts.tolist() == [3, 1]
    assert themes._display(cells, means, 5)[0].size == 0


def test_read_vectors_takes_the_text_key_as_id(tmp_path):
    vector = pa.array([[1.0, 2.0]], type=pa.list_(pa.float16(), 2))
    pq.write_table(pa.table({"text_en_sha256": ["k"], "vector": vector}), tmp_path / "v.parquet")
    ids, vectors = themes.read_vectors(tmp_path / "v.parquet")
    assert ids.name == "id"
    assert ids.to_list() == ["k"]
    assert vectors.tolist() == [[1.0, 2.0]]


def test_pairs_leave_out_vectors_without_a_place(tmp_path):
    vector = pa.array([[1.0], [2.0], [3.0]], type=pa.list_(pa.float16(), 1))
    pq.write_table(pa.table({"text_sha256": ["a", "b", "c"], "vector": vector}), tmp_path / "v.parquet")
    pl.DataFrame(
        {"id": ["a", "c"], "language": ["x", "x"], "lat": [0.0, 0.0], "lon": [0.0, 0.0]}
    ).write_parquet(tmp_path / "s.parquet")
    ((rows, vectors),) = themes._pairs([tmp_path / "s.parquet"], [tmp_path / "v.parquet"], [""])
    assert rows["id"].to_list() == ["a", "c"]
    assert vectors.tolist() == [[1.0], [3.0]]


def test_the_embedding_model_is_pinned_to_a_commit():
    # The corpus vectors come from this exact revision of the model, not whatever is on main.
    assert re.fullmatch(r"[0-9a-f]{40}", themes.MODEL_REVISION)


def test_cell_means_sum_every_chunk_of_every_shard_once(monkeypatch):
    monkeypatch.setattr(themes, "CHUNK_ROWS", 2)
    placements = [
        (np.arange(5), np.array([0, 1, 0, 0, 1])),
        (np.arange(3), np.array([1, 1, 0])),
    ]
    cells = themes._Cells(np.array([7, 9], np.uint64), placements, np.array([4, 4]), 8)
    first = np.array([[1.0], [10.0], [2.0], [3.0], [20.0]])
    second = np.array([[30.0], [40.0], [6.0]])
    means = themes._cell_means([(pl.DataFrame(), first), (pl.DataFrame(), second)], cells)
    assert means.tolist() == [[12 / 4], [100 / 4]]


def test_locate_counts_only_the_rows_in_the_language_asked_for(tmp_path):
    _write_sentences(_data(4), tmp_path / "s", 1)
    sentences = sorted((tmp_path / "s").glob("*.parquet"))
    one = themes._locate(sentences, ["eng_Latn"])
    assert (one.total, one.texts.tolist()) == (4, [4])
    assert themes._locate(sentences, [""]).total == 20


def test_prefetched_reads_no_further_than_its_lookahead():
    taken = []

    def items():
        for i in range(6):
            taken.append(i)
            yield i

    loaded = themes._prefetched(str, items(), 2)
    assert next(loaded) == "0"
    assert taken == [0, 1, 2]  # the one given, and two more in the background
    assert list(loaded) == ["1", "2", "3", "4", "5"]


def test_render_says_what_was_embedded_and_labels_each_axis(computed, monkeypatch):
    n, _, tmp_path = computed
    labels = []
    monkeypatch.setattr(themes.worldmap, "rgb_map", lambda index, rgb, path, label: labels.append(label))
    monkeypatch.setattr(themes.worldmap, "diverging_map", lambda i, v, m, label, path: labels.append(label))
    facts = themes.render(tmp_path / "work", tmp_path / "assets", replace(themes.LANDUSE, min_texts=10))
    assert (facts.model, facts.prompt, facts.texts) == (themes.MODEL, themes.PROMPT, n)
    grey = "grey: land with fewer than 10 sentences per resolution-5 cell"
    assert labels[0].endswith(f"\n{grey}")
    assert [label.split(" (")[0] for label in labels[1:]] == ["PC1", "PC2", "PC3"]
    assert all(label.endswith(f"({grey})") for label in labels[1:])
