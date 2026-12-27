from datetime import date

import polars as pl
from tables import card_index

from pampa_photos import layout
from pampa_photos.embed import landscape_score
from pampa_photos.publish import card, landscape_mosaic

SCORES = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "flickr", "mapillary"],
        "photo_id": ["1", "2", "3", "4"],
        "score_landscape": [0.05, 0.2, 0.4, 0.3],
    }
)
THRESHOLDS: dict[str, tuple[float, ...]] = {
    "flickr": (0.05, 0.1, 0.2, 0.3, 0.4, 0.5),
    "mapillary": (0.1, 0.2, 0.25, 0.3, 0.35, 0.4),
}


def test_landscape_score_table_counts_the_photos_at_or_above_each_threshold():
    table = card.landscape_score_table(SCORES, THRESHOLDS)
    assert table.startswith("| platform | thresholds |")
    assert "| flickr | 0.05 / 0.1 / 0.2 / 0.3 / 0.4 / 0.5 | 3 | 2 | 2 | 1 | 1 | 0 |" in table
    assert "| mapillary | 0.1 / 0.2 / 0.25 / 0.3 / 0.35 / 0.4 | 1 | 1 | 1 | 1 | 0 | 0 |" in table


def test_there_is_a_rank_for_each_threshold():
    assert len(card.LANDSCAPE_RANKS) == landscape_score.THRESHOLDS_PER_SOURCE


def test_landscape_score_table_without_thresholds_has_no_rows():
    table = card.landscape_score_table(card.NO_SCORES, {})
    assert "| platform |" in table
    assert table.count("\n") == 1


def test_render_fills_the_landscape_placeholders():
    index = card_index()
    text = card.render(
        card.Sources(
            index,
            scores=SCORES,
            thresholds=THRESHOLDS,
        ),
        "{landscape_scored} scored\n{landscape_score_table}",
        date(2026, 11, 16),
    )
    assert text.startswith("4 scored\n")
    assert "| flickr | 0.05 /" in text


def test_write_card_reads_the_scores_and_the_thresholds_beside_the_index(tmp_path):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    (work / "scores" / "flickr").mkdir(parents=True)
    card_index().write_parquet(work / "index" / "part-00000.parquet")
    SCORES.filter(pl.col("platform") == "flickr").write_parquet(
        work / "scores" / "flickr" / "shard-00000.parquet"
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{landscape_scored}|{landscape_score_table}", encoding="utf-8")
    (dataset / "landscape_thresholds.json").write_text(
        '{"thresholds": {"flickr": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]}}', encoding="utf-8"
    )
    text = card.write_card(work, dataset).read_text(encoding="utf-8")
    assert text.startswith("3|")
    assert "| flickr | 0.05 / 0.1 / 0.2 / 0.3 / 0.4 / 0.5 | 3 | 2 | 2 | 1 | 1 | 0 |" in text


def test_write_card_without_scores_or_thresholds_leaves_the_table_empty(tmp_path):
    (tmp_path / "index").mkdir()
    card_index().write_parquet(tmp_path / "index" / "part-00000.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{landscape_scored}", encoding="utf-8")
    assert card.write_card(tmp_path, dataset).read_text(encoding="utf-8") == "0"


def test_the_readers_give_the_written_tables(tmp_path):
    scores = tmp_path / "shard-00000.parquet"
    SCORES.write_parquet(scores)
    assert card.read_scores([str(scores)]).columns == ["platform", landscape_score.SCORE]
    assert card.read_shape([str(scores)]).equals(SCORES)


def test_read_scores_and_shape_without_paths_are_empty():
    assert card.read_scores([]).height == 0
    assert card.read_shape([]).height == 0


def test_the_card_links_every_landscape_mosaic_and_embeds_none():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    for source in landscape_mosaic.PUBLISHED:
        assert f"]({layout.LANDSCAPE_MOSAIC.format(source=source)})" in template
    assert "![Landscape score" not in template
