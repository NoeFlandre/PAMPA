import numpy as np
import polars as pl
import pytest

from pampa_corpus.publish import stats


def _data():
    return pl.LazyFrame(
        {
            "text": ["a b c", "d e", "f", "g h"],
            "landuse": [True, False, True, True],
            "language": ["fra_Latn", "fra_Latn", "eng_Latn", "fra_Latn"],
            "source": ["wikipedia", "wikipedia", "website", "website"],
            "polygon_ids": [["way/1"], ["way/1", "way/2"], ["way/3"], ["way/3"]],
            "region": ["italy", "centro", "italy", "italy"],
            "continent": ["europe", "europe", "europe", "africa"],
            "lat": [1.0, 1.0, 2.0, 2.0],
            "lon": [3.0, 3.0, 4.0, 4.0],
        }
    )


def test_by_source_and_total():
    out = stats.by_source(_data())
    assert out["source"].to_list() == ["website", "wikipedia", "total"]
    wiki = out.row(1, named=True)
    assert wiki == {
        "source": "wikipedia",
        "sentences": 2,
        "words": 5,
        "polygons": 2,
        "languages": 1,
        "regions": 2,
        "landuse": 0.5,
    }
    total = out.row(2, named=True)
    assert (total["sentences"], total["words"], total["polygons"], total["languages"]) == (4, 8, 3, 2)
    assert total["landuse"] == 0.75


def test_by_source_gives_the_gemma_shares_when_the_rows_have_its_decision():
    data = _data().with_columns(gemma=pl.Series(["yes", "no", "failed", "yes"]))
    out = stats.by_source(data)
    assert out.columns[-2:] == ["gemma", "gemma_failed"]
    shares = {row["source"]: (row["gemma"], row["gemma_failed"]) for row in out.iter_rows(named=True)}
    assert shares["total"] == (0.5, 0.25)
    # A sentence Gemma has no decision for is not relevant to it, and counts as one it did not answer.
    none = stats.by_source(_data().with_columns(gemma=pl.Series(["yes", None, "no", "no"])))
    shares = {row["source"]: (row["gemma"], row["gemma_failed"]) for row in none.iter_rows(named=True)}
    assert shares == {"wikipedia": (0.5, 0.5), "website": (0.0, 0.0), "total": (0.25, 0.25)}


def test_by_source_has_no_gemma_columns_without_its_decision():
    assert "gemma" not in stats.by_source(_data()).columns


def test_by_source_order_follows_size():
    data = _data().with_columns(source=pl.Series(["a", "b", "b", "b"]))
    assert stats.by_source(data)["source"].to_list() == ["b", "a", "total"]


def test_top_languages():
    out = stats.top_languages(_data(), 1)
    assert out.rows() == [("fra_Latn", 3)]


def test_by_continent():
    out = stats.by_continent(_data())
    assert out.rows() == [("europe", 3, 3), ("africa", 1, 1)]


def test_by_continent_puts_the_sentences_at_sea_last_however_many():
    data = _data().with_columns(continent=pl.Series([None, None, None, "africa"], dtype=pl.String))
    assert stats.by_continent(data).rows() == [("africa", 1, 1), (None, 3, 3)]


def test_points():
    out = stats.points(_data()).sort("lat")
    assert out.rows() == [(1.0, 3.0, 2), (2.0, 4.0, 2)]


def test_by_source_gives_lfm25s_no_answer_share_when_the_rows_have_it():
    data = _data().with_columns(lfm_failed=pl.Series([True, None, False, False]))
    out = stats.by_source(data)
    assert out.columns[-1] == "lfm_failed"
    assert out.filter(pl.col("source") == "total")["lfm_failed"].item() == 0.25


def test_ties_break_by_name():
    data = _data().with_columns(
        language=pl.Series(["b", "b", "a", "a"]), continent=pl.Series(["y", "y", "x", "x"])
    )
    assert stats.top_languages(data, 2)["language"].to_list() == ["a", "b"]
    assert stats.by_continent(data)["continent"].to_list() == ["x", "y"]


def test_polygon_areas_quantiles_and_total():
    polygons = pl.LazyFrame({"area_m2": [float(x) for x in range(1, 101)]})
    out = stats.polygon_areas(polygons)
    assert out.columns == ["p10", "p25", "p50", "p75", "p90"]
    assert out.row(0) == (10.0, 25.0, 50.0, 75.0, 90.0)


def test_with_text_keeps_the_polygons_a_sentence_links_to():
    data = pl.LazyFrame({"polygon_ids": [["way/1", "way/2"], ["way/2"], ["way/9"]]})
    polygons = pl.LazyFrame({"polygon_id": ["way/1", "way/2", "way/3"], "area_m2": [1.0, 2.0, 3.0]})
    assert stats.with_text(data, polygons).collect().sort("polygon_id")["polygon_id"].to_list() == [
        "way/1",
        "way/2",
    ]


def test_area_histogram_counts_polygons_in_log_bins_spanning_every_area():
    polygons = pl.LazyFrame({"area_m2": [0.0, 2.0, 5.0, 30.0, 999.0, 1000.0, 2.5e6]})
    bins = stats.area_histogram(polygons, per_decade=1)
    assert bins.columns == ["lower_m2", "upper_m2", "polygons"]
    assert bins["lower_m2"].to_list() == pytest.approx([1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6])
    assert bins["upper_m2"].to_list() == pytest.approx([10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7])
    # Under 1 m² (a degenerate ring) counts in the first bin; an edge belongs to the bin it opens.
    assert bins["polygons"].to_list() == [3, 1, 1, 1, 0, 0, 1]
    assert bins["polygons"].sum() == 7


def test_area_histogram_splits_each_decade():
    bins = stats.area_histogram(pl.LazyFrame({"area_m2": [1.0, 5.0, 9.0]}), per_decade=4)
    assert bins.height == 4
    assert bins["lower_m2"][1] == pytest.approx(10**0.25)
    assert bins["polygons"].to_list() == [1, 0, 1, 1]


def test_area_histogram_of_no_polygon_is_one_empty_decade():
    empty = stats.area_histogram(pl.LazyFrame({"area_m2": []}, schema={"area_m2": pl.Float64}), per_decade=2)
    assert empty["polygons"].to_list() == [0, 0]
    assert stats.area_histogram(pl.LazyFrame({"area_m2": [1000.0]}), per_decade=1)["polygons"].to_list() == [
        0,
        0,
        0,
        1,
    ]


def test_landuse_sentences_keeps_relevant_distinct_texts():
    data = pl.LazyFrame(
        {
            "id": ["c", "a", "b", "d"],
            "text": ["x", "x", "y", "z"],
            "landuse": [True, True, False, True],
            "language": ["fra_Latn", "eng_Latn", "fra_Latn", "deu_Latn"],
            "lat": [1.0, 2.0, 3.0, 4.0],
            "lon": [5.0, 6.0, 7.0, 8.0],
            "source": ["w", "w", "w", "w"],
        }
    )
    out = stats.landuse_sentences(data).collect()
    assert out.columns == ["id", "text", "language", "lat", "lon"]
    assert out.rows() == [("a", "x", "eng_Latn", 2.0, 6.0), ("d", "z", "deu_Latn", 4.0, 8.0)]


def test_group_sums():
    values = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    present, sums, sizes = stats.group_sums(np.array([3, -1, 3, 0]), values)
    assert present.tolist() == [0, 3]
    assert sums.tolist() == [[7.0, 8.0], [6.0, 8.0]]
    assert sums.dtype == np.float64
    assert sizes.tolist() == [1, 2]


def test_group_sums_of_nothing():
    present, sums, sizes = stats.group_sums(np.array([-1]), np.ones((1, 2)))
    assert present.size == 0
    assert sums.shape == (0, 2)
    assert sizes.size == 0


def test_pca_recovers_the_main_direction():
    rng = np.random.default_rng(0)
    t = rng.normal(size=500)
    x = np.column_stack([3 * t, -3 * t, rng.normal(scale=0.1, size=500)]) + 5
    fit = stats.pca(x, 2)
    assert fit.components.shape == (2, 3)
    assert np.allclose(np.abs(fit.components[0]), [2**-0.5, 2**-0.5, 0], atol=0.01)
    assert fit.components[0][np.abs(fit.components[0]).argmax()] > 0
    assert fit.explained[0] > 0.99
    assert fit.explained.sum() <= 1
    assert np.allclose(fit.mean, x.mean(axis=0))
    scores = fit.scores(x)
    assert np.allclose(scores.mean(axis=0), 0)
    assert np.allclose(scores[:, 0] ** 2, ((x - x.mean(axis=0)) @ fit.components[0]) ** 2)


def test_pca_sign_is_fixed_by_the_largest_loading():
    x = np.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.1]])
    assert stats.pca(x, 1).components[0][0] > 0
    assert stats.pca(-x, 1).components[0][0] > 0


def test_unit_scale_clips_at_percentiles():
    scores = np.column_stack([np.arange(101.0), np.full(101, 4.0)])
    out = stats.unit_scale(scores)
    assert out[0, 0] == 0
    assert out[100, 0] == 1
    assert out[50, 0] == pytest.approx(0.5)
    assert out[2, 0] == 0
    assert out[98, 0] == 1
    assert out[3, 0] == pytest.approx(1 / 96)
    assert (out[:, 1] == 0).all()


def test_dominant_language_breaks_ties_by_name():
    counts = pl.DataFrame(
        {"hexagon": [1, 1, 2, 2, 2], "language": ["b", "a", "z", "y", "x"], "n": [5, 5, 1, 3, 2]}
    )
    assert stats.dominant_language(counts).rows() == [(1, "a"), (2, "y")]
    many = pl.DataFrame({"hexagon": range(300, 0, -1), "language": "a", "n": 1})
    assert stats.dominant_language(many)["hexagon"].to_list() == list(range(1, 301))


def test_unit_scale_with_shared_limits():
    scores = np.array([[0.0], [10.0]])
    limits = np.array([[0.0], [20.0]])
    np.testing.assert_allclose(stats.unit_scale(scores, limits), [[0.0], [0.5]])
    same = np.array([[4.0], [4.0]])  # limits without a width: the distance itself
    np.testing.assert_allclose(stats.unit_scale(np.array([[4.5]]), same), [[0.5]])


def test_translation_stats_without_translated_rows():
    rows = pl.LazyFrame(
        {"translation": ["original"], "translation_language": [None], "translation_flags": [[]]},
        schema={
            "translation": pl.String,
            "translation_language": pl.String,
            "translation_flags": pl.List(pl.String),
        },
    )
    assert stats.translation_kinds(rows).rows() == [("original", 1)]
    assert stats.translation_flags(rows).height == 0
    assert stats.translation_languages(rows) == 0


def test_translation_kinds_break_ties_by_name():
    rows = pl.LazyFrame({"translation": ["nllb", "original", "unsplit", "unsplit"]})
    assert stats.translation_kinds(rows).rows() == [("unsplit", 2), ("nllb", 1), ("original", 1)]


def test_translation_flags_shares_and_ties():
    rows = pl.LazyFrame(
        {
            "translation": ["nllb", "original"],
            "translation_language": ["fra_Latn", None],
            "translation_flags": [["truncated", "empty"], []],
        }
    )
    assert stats.translation_flags(rows).rows() == [("empty", 1, 1.0), ("truncated", 1, 1.0)]


def test_translation_kinds_sort_tied_kinds_by_name():
    names = ["unsupported", "original", "nllb", "unsplit", "zz", "aa", "mm"]
    assert [
        kind for kind, _ in stats.translation_kinds(pl.LazyFrame({"translation": names})).rows()
    ] == sorted(names)


def test_symmetric_limit():
    assert stats.symmetric_limit(np.arange(-10.0, 91.0)) == pytest.approx(88.0)
    assert stats.symmetric_limit(np.arange(-90.0, 11.0)) == pytest.approx(88.0)


def test_by_source_counts_languages_not_their_scripts_or_the_undetermined_one():
    data = _data().with_columns(language=pl.Series(["srp_Cyrl", "srp_Latn", "und_Zzzz", "fra_Latn"]))
    languages = dict(stats.by_source(data).select("source", "languages").iter_rows())
    assert languages == {"wikipedia": 1, "website": 1, "total": 2}
    data = _data().with_columns(language=pl.Series(["fra_Latn", "fra_Latn", "und_Zzzz", "und_Zzzz"]))
    languages = dict(stats.by_source(data).select("source", "languages").iter_rows())
    assert languages == {"wikipedia": 1, "website": 0, "total": 1}  # a source of none is still a row


def test_redetected_languages_are_only_website_sentences_read_as_another_language():
    rows = pl.LazyFrame(
        {
            "source": ["website", "website", "wikipedia", "website", "website"],
            "language": ["hin_Deva", "hin_Deva", "cmn_Hani", "fra_Latn", "fra_Latn"],
            "translation_language": ["mri_Latn", "hin_Deva", "zho_Hant", "zho_Hans", None],
        }
    )
    assert stats.redetected_languages(rows) == (1, 1)  # zho is also a wikipedia row's own language


def test_redetected_languages_without_translated_rows():
    rows = pl.LazyFrame(
        {"source": ["website"], "language": ["eng_Latn"], "translation_language": [None]},
        schema={"source": pl.String, "language": pl.String, "translation_language": pl.String},
    )
    assert stats.redetected_languages(rows) == (0, 0)


def test_translation_languages_counts_languages_not_their_scripts():
    rows = pl.LazyFrame({"translation_language": ["zho_Hans", "zho_Hant", "fra_Latn", None]})
    assert stats.translation_languages(rows) == 2


def test_pca_explains_by_squared_spread_at_any_scale():
    # Spread 2 along x and 1 along y: shares of variance 4/5 and 1/5, even when the data is tiny.
    x = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0], [0.0, -1.0]]) * 1e-3
    assert np.allclose(stats.pca(x, 2).explained, [0.8, 0.2])


def test_pca_of_constant_rows_explains_nothing():
    assert np.array_equal(stats.pca(np.ones((3, 2)), 2).explained, [0.0, 0.0])


def test_pca_with_fewer_rows_than_columns():
    x = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    fit = stats.pca(x, 1)
    assert fit.components.shape == (1, 4)
    assert fit.components[0][np.abs(fit.components[0]).argmax()] > 0
