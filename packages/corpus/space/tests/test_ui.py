import asyncio
import json
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
from conftest import COARSE, LYON, PARIS, cell, cell_at, vector
from serving import drawn

from corpus_explorer import ui
from corpus_explorer.corpus import Corpus
from explorer_base import page
from explorer_base.explorer import AUTO, HINT, K

QUERIES = {
    "vines": vector(0, 0),
    "lyon": vector(3, 0),
    "rhone": (vector(0, 1) + 2 * vector(3, 1)) / np.sqrt(5),
}


@pytest.fixture
def explorer(data) -> ui.Explorer:
    return ui.Explorer(Corpus(data), QUERIES.__getitem__, np.random.default_rng(0))


def test_a_search_lights_up_the_matching_cells_and_lists_the_matches(explorer):
    world, panel, scores = explorer.search(" rhone ", [], [], k=2)
    state = json.loads(world)
    assert [m[0] for m in state["matches"]] == [cell(LYON), cell(PARIS)]
    assert state["selected"] is None
    assert state["focus"]
    assert "“rhone”" in panel
    assert "2 closest sentences in 2 places" in panel
    assert panel.index("Le Rhône") < panel.index("Des vignes")
    assert len(scores) == 2


def test_a_new_search_or_comparison_asks_the_map_to_show_its_matches(explorer):
    world, _, scores = explorer.search("rhone", [], [])
    assert json.loads(world)["focus"] is True
    assert json.loads(explorer.run("rhone", "vines", [], [])[0])["focus"] is True
    assert json.loads(explorer.search("  ", [], [])[0])["focus"] is False
    assert json.loads(explorer.pick(cell(PARIS), scores, [], [])[0])["focus"] is False


def test_an_empty_search_clears_the_matches(explorer):
    world, panel, scores = explorer.search("  ", [], [])
    assert json.loads(world)["matches"] == []
    assert scores == {}
    assert "Type what a place looks like" in panel


def test_picking_a_cell_lists_its_sentences_with_the_last_matches_first(explorer):
    _, _, scores = explorer.search("rhone", [], [], k=2)
    world, panel = explorer.pick(cell(PARIS), scores, [], [])
    state = json.loads(world)
    assert state["selected"] == cell(PARIS)
    assert not state["focus"]
    assert len(state["matches"]) == 2
    assert "120 relevant sentences in this cell" in panel
    assert panel.index("Des vignes") < panel.index("Wheat fields")  # the match first
    _, website = explorer.pick(cell(PARIS), {}, ["website"], [])
    assert "Des vignes" in website
    assert "Wheat" not in website


def test_picking_an_empty_cell_says_so(explorer):
    world, panel = explorer.pick("8a2a1072b59ffff", {}, [], [])
    assert "No sentence here matches these filters" in panel
    assert json.loads(world)["selected"] is None


def test_surprise_flies_to_a_place_and_forgets_the_search(explorer):
    world, panel, scores, chosen = explorer.surprise([], [])
    state = json.loads(world)
    assert state["focus"]
    assert state["selected"] == chosen in {cell(PARIS), cell(LYON)}
    assert "in this cell" in panel
    assert scores == {}


def test_the_page_wires_the_map_search_and_panel(explorer):
    demo = ui.blocks(explorer)
    assert isinstance(demo, gr.Blocks)
    world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
    assert json.loads(world.value)["resolution"] == COARSE  # the whole world: the biggest cells
    pick = next(d for d in demo.fns.values() if d.name == "pick")
    event = gr.EventData(world, {"cell": cell(LYON)})
    _, panel, *chosen = pick.fn(event, {}, [], [])
    assert "Le Rhône" in panel
    assert chosen == [cell(LYON), 4]  # the cell and its own size
    chip = next(d for d in demo.fns.values() if d.name == "<lambda>")
    assert chip.fn() in ui.EXAMPLES


def test_launch_serves_the_page_dark_with_its_theme_and_style(explorer, monkeypatch):
    demo = ui.blocks(explorer)
    seen = {}
    monkeypatch.setattr(demo, "launch", lambda **options: seen.update(options))
    ui.launch(demo, explorer)
    assert seen["ssr_mode"] is False  # Hugging Face turns it on, and Gradio's style then wins over ours
    assert seen["theme"] is page.THEME
    assert "gx-card" in seen["css"]
    assert "dark" in seen["js"]
    assert "**160 sentences that describe the land**, in 2 languages" in " ".join(
        ui._about(explorer.corpus).split()
    )


def test_the_about_text_is_in_short_plain_sentences(explorer):
    about = " ".join(ui._about(explorer.corpus).split())  # as Markdown reads it: line breaks are spaces
    assert ";" not in about.split("```")[0]  # the citation's BibTeX aside
    assert "resolution" not in about  # the hexagons' size follows the zoom or the Detail menu
    assert "follows the zoom" in about
    assert f"at revision `{explorer.corpus.manifest['revision'][:7]}`" in about


def test_languages_are_counted_once_whatever_their_script():
    assert ui.language_count(["srp_Cyrl", "srp_Latn", "eng_Latn"]) == 2


def test_a_filter_change_redoes_the_search_else_the_selected_cell_else_nothing(explorer):
    world, panel, _ = explorer.refresh("rhone", "", cell(PARIS), ["website"], [], k=10)
    assert "Le Rhône" in panel
    assert "Wheat" not in panel
    assert json.loads(world)["matches"]
    world, panel, scores = explorer.refresh(" ", "", cell(PARIS), [], ["eng_Latn"])
    assert "Wheat fields" in panel
    assert "Des vignes" not in panel
    assert scores == {}
    assert json.loads(world)["selected"] == cell(PARIS)
    world, panel, scores = explorer.refresh("", "", None, [], [])
    assert drawn(explorer, world)
    assert isinstance(panel, type(gr.skip()))
    assert isinstance(scores, type(gr.skip()))


def test_two_queries_compare_and_one_searches(explorer):
    world, panel, scores = explorer.run("lyon", "vines", [], [], k=2)
    lean = json.loads(world)["compare"]
    assert [c for c, _ in lean] == [cell(LYON), cell(PARIS)]
    assert lean[0][1] > 0 > lean[1][1]
    assert "gx-columns" in panel
    assert "“lyon”</span> vs" in panel
    assert scores == {}
    assert panel.index("Le Rhône") < panel.index("Des vignes")  # each query's own column first
    _, alone, _ = explorer.run("", "vines", [], [])
    assert "“vines”" in alone
    assert "gx-columns" not in alone
    assert explorer.refresh("", "vines", None, [], [])[1] == alone


def test_similar_places_glow_and_show_one_sentence_each(explorer):
    world, panel = explorer.similar(cell(PARIS), [], [])
    state = json.loads(world)
    assert state["selected"] == cell(PARIS)
    assert [c for c, _ in state["similar"]] == [cell(LYON)]
    assert "1 place that read alike" in panel
    assert "Le Rhône" in panel
    assert "too few" in explorer.similar("8a2a1072b59ffff", [], [])[1]


def test_the_map_gets_every_cell_and_language_name(explorer):
    demo = ui.blocks(explorer)
    world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
    assert world.props["names"] == {"fra_Latn": "French", "eng_Latn": "English"}
    similar = next(d for d in demo.fns.values() if d.name == "similar")
    _, panel = similar.fn(gr.EventData(world, {"cell": cell(PARIS)}), [], [])
    assert "read alike" in panel


def test_clear_puts_the_plain_map_back_and_forgets_the_search_and_selection(explorer):
    explorer.search("rhone", [], [], k=2)
    world, panel, scores, selected, query, other = explorer.clear([], [])
    assert json.loads(world) == json.loads(explorer.world())
    assert json.loads(world)["matches"] == []
    assert json.loads(world)["selected"] is None
    assert panel == HINT
    assert scores == {}
    assert selected is None
    assert (query, other) == ("", "")


def test_the_page_has_a_clear_button_that_resets_the_search(explorer):
    demo = ui.blocks(explorer)
    assert any(d.name == "clear" for d in demo.fns.values())
    assert [b.elem_id for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-clear"] == [
        "gx-clear"
    ]


def test_the_map_state_carries_the_filtered_layers_and_names_their_pca(explorer):
    world = explorer.world(["website"], [])
    paris, lyon = (
        [cell(PARIS), 70, "#ff0000", "fra_Latn", "website"],
        [cell(LYON), 40, "#000000", "fra_Latn", "website"],
    )
    assert drawn(explorer, world) == sorted([paris, lyon])
    assert json.loads(world)["pca_label"] == "Website"
    assert json.loads(explorer.world())["pca_label"] == "all sentences"


@pytest.mark.parametrize(
    ("sources", "languages", "label"),
    [
        ([], [], "all sentences"),
        (["website", "osm_description", "wikipedia", "wikivoyage"], [], "all sentences"),
        (["wikipedia"], [], "Wikipedia"),
        (["website", "wikipedia"], [], "Website and Wikipedia"),
        (["website", "wikipedia", "wikivoyage"], [], "Website, Wikipedia and Wikivoyage"),
        ([], ["fra_Latn"], "French"),
        ([], ["fra_Latn", "eng_Latn"], "French and English"),
        (["wikipedia"], ["fra_Latn"], "Wikipedia, in French"),
    ],
)
def test_the_pca_is_named_for_its_sources_and_languages(sources, languages, label):
    assert ui.pca_label(sources, languages) == label


def test_changing_a_filter_redraws_the_map_even_without_a_search(explorer):
    world, panel, scores = explorer.refresh("", "", None, ["wikipedia"], [])
    assert [c[0] for c in drawn(explorer, world)] == [cell(PARIS)]
    assert panel is not None
    assert scores is not None


def test_surprise_respects_the_language_filter(explorer):
    for _ in range(5):
        *_, chosen = explorer.surprise([], ["eng_Latn"])
        assert chosen == cell(PARIS)


def test_the_header_counts_only_what_the_filters_keep(explorer):
    _, panel = explorer.pick(cell(PARIS), {}, ["wikipedia"], [])
    assert "40 relevant sentences in this cell" in panel
    assert "Wikipedia 40" in panel
    world, panel = explorer.pick(cell(LYON), {}, ["wikipedia"], [])
    assert "No sentence here matches these filters" in panel
    assert json.loads(world)["selected"] == cell(LYON)


def test_similar_places_are_only_those_the_filters_keep(explorer):
    world, _ = explorer.similar(cell(PARIS), ["wikipedia"], [])
    assert json.loads(world)["similar"] == []


def test_surprise_with_no_place_in_the_filters_says_so(explorer):
    world, panel, scores, chosen = explorer.surprise([], ["rus_Cyrl"])
    assert "nothing to surprise you with" in panel
    assert chosen is None
    assert scores == {}
    assert json.loads(world)["selected"] is None


def test_the_map_names_its_resolution_and_counts_at_it(explorer):
    world = explorer.world(resolution=COARSE)
    assert json.loads(world)["resolution"] == COARSE
    assert sum(c[1] for c in drawn(explorer, world)) == 160
    assert json.loads(explorer.world())["resolution"] == 4


def test_a_coarse_cell_lists_the_sentences_inside_it(explorer):
    world, panel = explorer.pick(cell_at(PARIS, COARSE), {}, [], [], resolution=COARSE)
    assert "Des vignes en terrasses" in panel
    assert json.loads(world)["resolution"] == COARSE


def test_places_like_this_work_at_any_detail(explorer):
    world, panel = explorer.similar(cell_at(PARIS, COARSE), [], [], resolution=COARSE)
    assert json.loads(world)["resolution"] == COARSE
    assert "read alike" in panel


def test_the_zoom_sets_the_detail_when_it_is_automatic(explorer):
    demo = ui.blocks(explorer)
    world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
    zoom = next(d for d in demo.fns.values() if d.name == "zoom")
    state, resolution, selected = zoom.fn([], [], {}, True, gr.EventData(world, {"resolution": COARSE}))
    assert json.loads(state)["resolution"] == COARSE
    assert resolution == COARSE
    assert selected is None
    kept = zoom.fn([], [], {}, False, gr.EventData(world, {"resolution": COARSE}))
    assert all(isinstance(out, type(gr.skip())) for out in kept)


def test_the_detail_choice_pins_a_size_and_redraws_at_once_or_leaves_it_to_the_zoom(explorer):
    pinned = explorer.detail(str(COARSE), "", "", None, K, [], [])
    resolution, auto, world, *_ = pinned
    assert (resolution, auto) == (COARSE, False)
    assert json.loads(world)["resolution"] == COARSE
    resolution, auto, *redraw = explorer.detail(AUTO, "", "", None, K, [], [])
    assert auto is True
    assert all(isinstance(out, type(gr.skip())) for out in (resolution, *redraw))


def test_only_the_tools_for_assistants_are_a_public_api(explorer):
    api = ui.blocks(explorer).get_api_info()
    assert list(api["named_endpoints"]) == ["/search_sentences", "/sentences_around"]
    assert api["unnamed_endpoints"] == {}


def test_the_search_of_the_page_still_answers_programs(explorer):
    api = ui.blocks(explorer).get_api_info(all_endpoints=True)
    inputs = [p["parameter_name"] for p in api["named_endpoints"]["/search"]["parameters"]]
    assert inputs == ["query", "other", "sources", "languages", "k"]


def test_an_assistant_gets_a_sentence_with_its_place_source_licence_and_link(explorer):
    [found] = json.loads(explorer.search_sentences("lyon", 1))["results"]
    assert found == {
        "quote": "Le Rhône et ses berges.",
        "machine_translation": "The Rhone and its banks.",
        "language": "French",
        "source": "Website",
        "place": "Place b1",
        "osm_tag": "landuse=farmland",
        "lat": LYON[0],
        "lon": LYON[1],
        "licence": "Rights of the website's owner, quoted for research",
        "link": "https://x/b1",
        "similarity": 1.0,
    }


def test_an_assistant_gets_the_sentences_around_a_point_with_their_distance(explorer):
    answer = json.loads(explorer.sentences_around(*PARIS, radius_km=450))
    assert answer["found"] == 4
    assert [result["source"] for result in answer["results"]] == [
        "Website",
        "Wikipedia",
        "OSM description",
        "Website",
    ]
    assert [result["km"] for result in answer["results"]] == [0, 0, 0, pytest.approx(392, abs=2)]
    assert "machine_translation" not in answer["results"][1]  # it is in English already


def test_the_method_names_the_judge_of_relevance(explorer):
    method = " ".join(ui._about(explorer.corpus).split())
    assert "[`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B)" in method
    assert "Gemma" in method
    assert explorer.corpus.manifest["model"] in method


def test_every_event_reaches_the_explorer_through_gradio_with_its_inputs_in_order(explorer):
    demo = ui.blocks(explorer)

    def panel_after(name: str, *inputs) -> str:
        event = next(fn for fn in demo.fns.values() if fn.name == name)
        return asyncio.run(demo.process_api(block_fn=event, inputs=list(inputs), state=None))["data"][1]

    detail = explorer.corpus.resolution
    matches = panel_after("search", "rhone", "", ["website"], ["fra_Latn"], detail, 10)
    assert "2 closest sentences in 2 places" in matches
    assert "Le Rhône" in matches
    assert "Wheat fields" in panel_after("refresh", "rhone", "", None, detail, 10, ["wikipedia"], [])
    assert "Wheat fields" in panel_after("surprise", detail, [], ["eng_Latn"])
    assert panel_after("clear", detail, ["website"], []) == HINT


def test_a_selected_cell_of_another_size_is_dropped(explorer):
    world, panel, scores = explorer.refresh("", "", cell(PARIS), [], [], resolution=COARSE)
    assert json.loads(world)["selected"] is None
    assert panel == HINT
    assert scores == {}


def test_the_map_state_has_no_cells_and_names_the_same_ones_whatever_the_order_of_the_filters(explorer):
    states = [json.loads(explorer.world(sources)) for sources in ([], None, ["wikipedia", "website"])]
    assert all("cells" not in state for state in states)
    assert [state["filters"] for state in states] == [[[], []], [[], []], [["website", "wikipedia"], []]]
    assert json.loads(explorer.world())["filters"] == [[], []]


def test_a_query_is_encoded_once(data):
    asked = []
    explorer = ui.Explorer(Corpus(data), lambda query: asked.append(query) or vector(0, 0))
    explorer.search("vines", [], [])
    explorer.search(" vines ", ["website"], [])
    assert asked == ["vines"]


def test_several_visitors_are_served_at_the_same_time(explorer, monkeypatch):
    demo = ui.blocks(explorer)
    monkeypatch.setattr(demo, "launch", lambda **options: None)
    ui.launch(demo, explorer)
    assert demo._queue.default_concurrency_limit == page.TOGETHER > 1


def test_the_page_and_the_readme_give_the_address_for_assistants(explorer):
    readme = Path(__file__).absolute().parents[1] / "README.md"
    assert ui.ASSISTANTS in ui._about(explorer.corpus)
    assert ui.ASSISTANTS in readme.read_text()


def test_the_matches_of_the_last_search_come_in_the_order_of_the_sample(explorer):
    hits = explorer._hits({2: 0.25, 0: 0.5})
    assert hits.select("row", "score").rows() == [(0, 0.5), (2, 0.25)]
    assert hits.drop("score").equals(explorer.corpus.sentences[[0, 2]])
