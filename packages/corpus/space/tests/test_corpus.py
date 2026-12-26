from itertools import product

import numpy as np
import polars as pl
import pytest
from conftest import COARSE, LYON, PARIS, cell, cell_at, vector

from corpus_explorer import corpus as corpus_module
from corpus_explorer.corpus import Corpus


@pytest.fixture
def corpus(data) -> Corpus:
    return Corpus(data)


def test_a_cell_lists_its_sentences_filtered_by_source_and_language(corpus):
    paris = cell(PARIS)
    assert corpus.in_cell(paris)["id"].to_list() == ["a1", "a2", "a3"]
    assert corpus.in_cell(paris, ["website"])["id"].to_list() == ["a1"]
    assert corpus.in_cell(paris, [], ["eng_Latn"])["id"].to_list() == ["a2"]
    assert corpus.in_cell(paris, [], [])["id"].to_list() == ["a1", "a2", "a3"]  # no filter
    assert corpus.in_cell("unknown").height == 0


def test_search_matches_a_sentence_by_its_text_or_its_translation(corpus):
    by_translation = corpus.search(vector(3, 1), k=2)
    assert by_translation["id"].to_list()[0] == "b1"
    assert by_translation["score"][0] == pytest.approx(1)
    by_text = corpus.search(vector(0, 0), k=1)
    assert by_text["id"].to_list() == ["a1"]


def test_search_returns_each_sentence_once_with_its_best_score(corpus):
    both = (vector(0, 0) + 0.5 * vector(0, 1)) / np.sqrt(1.25)
    hits = corpus.search(both, k=10)
    assert hits["id"].to_list().count("a1") == 1
    assert hits.filter(hits["id"] == "a1")["score"].item() == pytest.approx(1 / np.sqrt(1.25))
    assert hits["score"].is_sorted(descending=True)


def test_search_filters_by_source_and_language(corpus):
    query = (2 * vector(0, 0) + vector(1, 0) + vector(3, 0)) / np.sqrt(6)
    assert corpus.search(query, 10, ["website"])["id"].to_list() == ["a1", "b1"]
    assert corpus.search(query, 10, [], ["eng_Latn"])["id"].to_list() == ["a2"]
    assert corpus.search(query, k=1)["id"].len() == 1


def test_a_filtered_search_visits_the_whole_index(corpus, monkeypatch):
    """A search of everything visits the closest lists only, which may hold no sentence the filters keep."""
    monkeypatch.setattr(corpus_module, "NPROBE", 1)
    for source, texts in {"website": {"a1", "b1"}, "wikipedia": {"a2"}, "osm_description": {"a3"}}.items():
        for row, kind in product(range(4), range(2)):
            assert set(corpus.search(vector(row, kind), 10, [source])["id"]) == texts, (source, row, kind)


def test_a_search_among_no_sentence_finds_none(corpus):
    assert corpus.search(vector(0, 0), 10, ["website"], ["eng_Latn"]).height == 0


def test_matches_per_cell_count_hits_and_keep_the_best_score(corpus):
    query = (2 * vector(0, 0) + vector(1, 0) + vector(3, 0)) / np.sqrt(6)
    cells = corpus.per_cell(corpus.search(query, k=3))
    assert cells.rows() == [
        (cell(PARIS), 2, pytest.approx(2 / np.sqrt(6))),
        (cell(LYON), 1, pytest.approx(1 / np.sqrt(6))),
    ]


def test_surprise_picks_a_cell_with_a_sampled_sentence_under_the_filters(corpus):
    picks = {corpus.surprise(np.random.default_rng(seed), [], []) for seed in range(20)}
    assert picks == {cell(PARIS), cell(LYON)}
    english = {corpus.surprise(np.random.default_rng(seed), [], ["eng_Latn"]) for seed in range(20)}
    assert english == {cell(PARIS)}  # only Paris has a sampled English sentence
    assert corpus.surprise(np.random.default_rng(0), ["wikipedia"], []) == cell(PARIS)


def test_the_corpus_knows_its_languages_cells_and_totals(corpus):
    assert corpus.languages == ["fra_Latn", "eng_Latn"]  # most sentences first
    assert corpus.relevant == 160
    assert corpus.manifest["revision"] == "abc123"
    assert corpus.layers() == [
        (cell(PARIS), 120, "#ff1000", "fra_Latn", "website"),
        (cell(LYON), 40, "#0000ff", "fra_Latn", "website"),
    ]
    assert corpus.cell_info(cell(LYON))["website"] == 40
    assert corpus.cell_info("unknown") is None
    assert corpus.cell_info(cell(PARIS), ["wikipedia"])["relevant"] == 40
    assert corpus.cell_info(cell(PARIS), ["wikipedia"])["website"] == 0
    assert corpus.cell_info(cell(LYON), ["wikipedia"]) is None


def test_similar_places_are_the_closest_mean_vectors_but_the_place_itself(corpus):
    alike = corpus.similar(cell(PARIS))
    assert corpus.similar(cell(PARIS), ["wikipedia"]).height == 0  # Lyon has no Wikipedia sentence
    assert alike["cell"].to_list() == [cell(LYON)]
    assert alike["similarity"][0] == pytest.approx(0.6, abs=1e-3)
    assert corpus.similar("unknown").height == 0


def test_compare_says_which_query_each_place_leans_to(corpus):
    lyon, paris = vector(3, 0), vector(0, 0)  # each query matches one place's sentence exactly
    lean = corpus.compare(lyon, paris, k=2)  # the second match of each scores 0, the floor elsewhere
    assert lean["cell"].to_list() == [cell(LYON), cell(PARIS)]
    assert lean["lean"].to_list() == pytest.approx([1.0, -1.0])
    nothing = corpus.compare(lyon, paris, 1, [], ["deu_Latn"])
    assert nothing.height == 0


def test_layers_follow_the_source_and_language_filters(corpus):
    everything = {row[0]: row for row in corpus.layers([], [])}
    assert everything[cell(PARIS)][1] == 120
    assert everything[cell(LYON)][1] == 40
    only_wikipedia = {row[0]: row for row in corpus.layers(["wikipedia"], [])}
    assert set(only_wikipedia) == {cell(PARIS)}
    assert only_wikipedia[cell(PARIS)][1] == 40
    assert only_wikipedia[cell(PARIS)][3:] == ("eng_Latn", "wikipedia")
    only_french = {row[0]: row for row in corpus.layers([], ["fra_Latn"])}
    assert only_french[cell(PARIS)][1] == 80
    assert only_french[cell(LYON)][1] == 40


def _pca(corpus, sources=(), languages=(), resolution=None) -> dict:
    return {row[0]: row[2] for row in corpus.layers(sources, languages, resolution=resolution)}


def test_the_pca_follows_any_filter_at_every_resolution(corpus):
    # Paris's website texts and Lyon's sit at opposite ends of the first axis: red and black.
    assert _pca(corpus, ["website"]) == {cell(PARIS): "#ff0000", cell(LYON): "#000000"}
    assert _pca(corpus, [], ["fra_Latn"]) == {cell(PARIS): "#ff0000", cell(LYON): "#000000"}
    coarse = _pca(corpus, ["website", "osm_description"], ["fra_Latn"], COARSE)
    assert coarse == {cell_at(PARIS, COARSE): "#ff0000", cell_at(LYON, COARSE): "#000000"}


def test_a_filter_s_place_pools_its_sources_and_languages_by_their_texts():
    rows = pl.DataFrame({"at": [0, 1, 2], "cell": ["p", "p", "l"], "embedded": [6, 2, 5]})
    reduced = np.array([[1, 0], [0, 1], [-1, 0]], np.float16)
    cells, means = corpus_module.pooled(rows, reduced)
    assert cells == ["l", "p"]
    np.testing.assert_allclose(means, [[-1, 0], [0.75, 0.25]])


def test_no_filter_or_every_source_shows_the_pca_of_every_relevant_text(corpus):
    everything = _pca(corpus)
    assert everything[cell(PARIS)] == "#ff1000"
    assert everything[cell(LYON)] == "#0000ff"
    assert _pca(corpus, list(corpus_module.SOURCES)) == everything


def test_a_filter_with_fewer_than_two_places_of_enough_texts_has_no_pca(corpus, monkeypatch):
    assert _pca(corpus, ["wikipedia"]) == {cell(PARIS): None}  # one place: no axis to colour along
    monkeypatch.setattr(corpus_module, "PLACE_MIN", 6)
    assert set(_pca(corpus, ["website"]).values()) == {None}  # Lyon has 5 texts with a vector


def test_layers_at_a_coarser_resolution_count_its_own_cells(corpus):
    layers = corpus.layers([], [], resolution=COARSE)
    assert sum(row[1] for row in layers) == 160
    assert {row[0] for row in layers} == {cell_at(PARIS, COARSE), cell_at(LYON, COARSE)}
    assert all(row[2] is not None for row in layers)  # every resolution has its own all-sentences PCA


def test_a_cell_with_too_few_sentences_is_hidden(data, monkeypatch):
    monkeypatch.setattr(corpus_module, "MIN_CELL_SENTENCES", 50)  # Lyon has 40, Paris 120
    corpus = Corpus(data)
    assert {row[0] for row in corpus.layers([], [], resolution=COARSE)} == {cell_at(PARIS, COARSE)}
    assert {row[0] for row in corpus.layers([], [])} == {cell(PARIS)}


def test_places_like_this_at_a_coarser_resolution(corpus):
    alike = corpus.similar(cell_at(PARIS, COARSE), resolution=COARSE)
    if cell_at(PARIS, COARSE) != cell_at(LYON, COARSE):
        assert alike["cell"].to_list() == [cell_at(LYON, COARSE)]
        assert alike["similarity"][0] == pytest.approx(0.6, abs=1e-3)
    assert corpus.similar(cell_at(PARIS, COARSE), resolution=COARSE).columns == ["cell", "similarity"]


def test_the_unfiltered_map_is_ready_at_every_resolution_once_loaded(corpus, monkeypatch):
    def unexpected(*_):
        raise AssertionError("the unfiltered layers were computed again")

    monkeypatch.setattr(corpus_module, "keep", unexpected)
    for resolution in corpus.resolutions:
        assert corpus.layers(resolution=resolution)


def test_a_filter_s_layers_are_computed_once_whatever_the_order_of_its_choices(corpus, monkeypatch):
    first = corpus.layers(["wikipedia", "website"], ["fra_Latn", "eng_Latn"])
    monkeypatch.setattr(corpus_module, "keep", lambda *_: pytest.fail("computed again"))
    assert corpus.layers(["website", "wikipedia"], ["eng_Latn", "fra_Latn"]) == first


def test_the_pca_colours_are_those_of_the_principal_axes():
    means = np.random.default_rng(0).normal(size=(500, 16)) * np.linspace(3, 0.1, 16)
    centred = means - means.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2][:3]
    axes *= np.sign(axes[np.arange(3), np.abs(axes).argmax(axis=1)])[:, None]
    scores = centred @ axes.T
    low, high = np.percentile(scores, [2, 98], axis=0)
    channels = (np.clip((scores - low) / (high - low), 0, 1) * 255).round().astype(int)
    expected = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in channels]
    assert corpus_module.pca_colours(means.astype(np.float32)) == expected
