import asyncio
import json
from pathlib import Path

import gradio as gr
import h3
import numpy as np
import pytest
from conftest import LATS, LONS, cell_of
from serving import drawn

from explorer_base import page
from explorer_base.encoder import with_fallback
from explorer_base.explorer import AUTO, HINT, K
from photos_explorer import ui
from photos_explorer.corpus import Corpus

CELL_A = h3.latlng_to_cell(48.85, 2.35, 4)


def fake_encode(query: str) -> np.ndarray:
    """Maps each word of the query to a basis vector: photo 0 for 'a', photo 3 for 'd', and so on."""
    vectors = {"a": [1.0, 0, 0, 0], "b": [0, 1.0, 0, 0], "c": [0, 0, 1.0, 0], "d": [0, 0, 0, 1.0]}
    return np.array(vectors.get(query.strip(), [0.5, 0.5, 0.5, 0.5]), dtype=np.float32)


@pytest.fixture
def explorer(sample):
    return ui.Explorer(Corpus(sample), fake_encode, np.random.default_rng(0))


def test_a_search_shows_the_matching_photos_as_cards_and_glows_their_cells(explorer):
    world, panel, scores = explorer.search("a", [])
    assert "gx-photo" in panel
    assert "A river. Trees." in panel
    assert 'loading="lazy" src="gradio_api/thumbs/abc/0"' in panel
    assert scores
    assert max(scores, key=scores.get) == 0
    assert '"matches"' in world


def test_a_new_search_or_comparison_asks_the_map_to_show_its_matches(explorer):
    world, _, scores = explorer.search("a", [])
    assert json.loads(world)["focus"] is True
    assert json.loads(explorer.run("a", "d", [])[0])["focus"] is True
    assert json.loads(explorer.search("  ", [])[0])["focus"] is False
    assert json.loads(explorer.pick(CELL_A, scores, [])[0])["focus"] is False


def test_an_empty_search_asks_for_a_description(explorer):
    _, panel, scores = explorer.search("   ", [])
    assert "Type what a place looks like" in panel
    assert scores == {}


def test_a_comparison_shows_both_queries_and_their_closest_photos(explorer):
    world, panel, scores = explorer.run("a", "d", [])
    assert "vs" in panel
    assert panel.count("gx-photo") >= 2
    assert scores == {}
    assert '"compare"' in world


def test_a_click_shows_the_cell_and_its_photos(explorer):
    world, panel = explorer.pick(CELL_A, {}, [])
    assert "20 photos in this cell" in panel
    assert f'"selected": "{CELL_A}"' in world


def test_a_click_on_an_empty_place_says_so(explorer):
    _, panel = explorer.pick("8000000ffffffff", {}, [])
    assert "No photo here matches" in panel


def test_places_like_this_lists_the_alike_places_with_a_photo_each(explorer):
    world, panel = explorer.similar(CELL_A, [])
    assert "that read alike" in panel
    assert '"similar"' in world


def test_places_like_this_says_in_plain_text_when_a_cell_has_too_few_photos(explorer):
    _, panel = explorer.similar("8000000ffffffff", [])
    assert '<p class="gx-empty">This cell has too few photos to compare.</p>' in panel


@pytest.mark.parametrize("resolution", [3, 4, 5, 6])
def test_places_like_this_lights_up_the_alike_places_at_every_detail_size(explorer, resolution):
    cell = cell_of(LATS[0], LONS[0], resolution)
    world, panel = explorer.similar(cell, [], resolution=resolution)
    alike = json.loads(world)["similar"]
    assert alike
    assert all(h3.get_resolution(c) == resolution for c, _ in alike)
    assert json.loads(world)["selected"] == cell
    assert "that read alike" in panel


def test_surprise_flies_to_a_place_and_selects_it(explorer):
    world, _panel, scores, cell = explorer.surprise([])
    assert cell is not None
    assert f'"selected": "{cell}", "focus": true' in world
    assert scores == {}


def test_surprise_with_nothing_to_show_says_so(explorer):
    _, panel, _, cell = explorer.surprise(["wildobs"])
    assert cell is None
    assert "nothing to surprise you with" in panel


def test_clear_drops_the_search_selection_and_boxes(explorer):
    _world, panel, scores, selected, query, other = explorer.clear([])
    assert panel == HINT
    assert scores == {}
    assert selected is None
    assert query == ""
    assert other == ""


def test_refresh_reruns_the_last_search_under_the_new_filters(explorer):
    _, panel, _ = explorer.refresh("a", "", None, ["mapillary"])
    assert "gx-photo" in panel
    assert "Mapillary" in panel


def test_refresh_with_nothing_to_redo_keeps_the_panel(explorer):
    _, panel, _ = explorer.refresh("", "", None, [])
    assert panel is not None


def test_the_fallback_encoder_runs_when_the_gpu_fails():
    calls, warned = [], []

    def failing(query):
        raise RuntimeError("no GPU")

    def cpu(query):
        calls.append(query)
        return np.array([1.0], dtype=np.float32)

    encode = with_fallback(failing, lambda: cpu, warn=warned.append)
    assert encode("a").tolist() == [1.0]
    assert encode("b").tolist() == [1.0]
    assert calls == ["a", "b"]
    assert len(warned) == 2


def test_a_pick_with_matches_puts_the_best_photo_first(explorer):
    _, _, scores = explorer.search("a", [])
    _, panel = explorer.pick(CELL_A, scores, [])
    assert "A river. Trees." in panel


def test_refresh_of_a_selected_place_keeps_it(explorer):
    _, panel, scores = explorer.refresh("", "", CELL_A, [])
    assert "20 photos in this cell" in panel
    assert scores == {}


def test_a_new_detail_size_drops_the_selected_place_of_the_old_size(explorer):
    # The cell is of size 4: at size 5 it is no place, not a place without photos.
    world, panel, _ = explorer.refresh("", "", CELL_A, [], resolution=5)
    assert panel == HINT
    assert json.loads(world)["selected"] is None


def test_the_about_text_states_the_counts_and_the_model(explorer):
    about = " ".join(ui._about(explorer.corpus).split())  # as Markdown reads it: line breaks are spaces
    assert "40 openly licensed photos" in about  # every open photo, as the map counts them
    assert "a sample of 4 photos" in about
    assert "microsoft/harrier-oss-v1-0.6b" in about
    assert "at revision `abc`" in about


def test_the_about_text_is_in_short_plain_sentences(explorer):
    about = " ".join(ui._about(explorer.corpus).split())  # as Markdown reads it: line breaks are spaces
    assert ";" not in about.split("```")[0]  # the citation's BibTeX aside
    assert "resolution" not in about  # the hexagons' size follows the zoom or the Detail menu
    assert "follows the zoom" in about


def test_the_filter_controls_offer_the_platforms_and_the_detail(explorer):
    controls = ui._controls(explorer.corpus)
    [sources], detail, k = controls.filters, controls.detail, controls.k
    assert [value for _, value in sources.choices] == list(ui.views.PLATFORMS)
    assert [value for _, value in detail.choices] == [AUTO, "2", "3", "4", "5", "6"]
    assert k.value == K
    assert detail.value == AUTO
    assert detail.interactive is not False


def test_the_page_opens_at_the_detail_of_the_world_view(explorer):
    assert page.START_ZOOM < 2.5
    assert ui.START == 2
    world = _world(ui.blocks(explorer))
    assert f'data-zoom="{page.START_ZOOM}"' in world.html_template
    assert json.loads(world.value)["resolution"] == 2


def test_a_search_at_the_coarse_detail_lists_its_cells(explorer):
    _, panel, _ = explorer.search("a", [], resolution=2)
    assert "closest photo" in panel


@pytest.mark.parametrize(
    ("platforms", "label"),
    [
        ([], "all photos"),
        (["flickr"], "Flickr photos"),
        (["flickr", "mapillary", "inaturalist"], "Flickr, Mapillary and iNaturalist photos"),
    ],
)
def test_the_pca_is_named_for_its_platforms(platforms, label):
    assert ui.pca_label(platforms) == label


def test_the_map_state_names_the_pca_of_the_filters(explorer):
    world = explorer.world(["flickr", "inaturalist"])
    assert json.loads(world)["pca_label"] == "Flickr and iNaturalist photos"
    assert sorted(c[2] for c in drawn(explorer, world)) == ["#000000", "#ff0000"]


def test_a_filter_that_keeps_no_photo_draws_no_cell(explorer):
    assert drawn(explorer, explorer.world(["wildobs"])) == []


def test_only_the_tools_for_assistants_are_a_public_api(explorer):
    api = ui.blocks(explorer).get_api_info()
    assert list(api["named_endpoints"]) == ["/search_photos", "/photos_around"]
    assert api["unnamed_endpoints"] == {}


def test_the_search_of_the_page_still_answers_programs(explorer):
    api = ui.blocks(explorer).get_api_info(all_endpoints=True)
    inputs = [p["parameter_name"] for p in api["named_endpoints"]["/search"]["parameters"]]
    assert inputs == ["query", "other", "platforms", "k"]


def test_an_assistant_gets_a_photo_with_its_captions_licence_credit_and_link(explorer):
    [found] = json.loads(explorer.search_photos("a", 1))["results"]
    assert found == {
        "captions": {"Gemma 4 E4B": "A river. Trees.", "LFM3-VL 2B": "Water and trees on the banks."},
        "platform": "Flickr",
        "lat": LATS[0],
        "lon": LONS[0],
        "licence": "CC BY 2.0",
        "licence_link": "https://creativecommons.org/licenses/by/2.0/",
        "credit": "Author on Flickr",
        "link": "https://example.org/0",
        "similarity": 1.0,
    }


def test_an_assistant_gets_the_photos_around_a_point_with_their_distance(explorer):
    answer = json.loads(explorer.photos_around(LATS[0], LONS[0], 5))
    assert answer["found"] == 2
    assert [result["platform"] for result in answer["results"]] == ["Flickr", "Mapillary"]
    assert [result["km"] for result in answer["results"]] == [0, pytest.approx(1.33, abs=0.01)]


def _event(demo, name):
    return next(d for d in demo.fns.values() if d.name == name)


def _world(demo):
    return next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")


def test_the_zoom_sets_the_detail_when_it_is_automatic(explorer):
    demo = ui.blocks(explorer)
    zoom = _event(demo, "zoom")
    state, resolution, selected = zoom.fn([], {}, True, 2, gr.EventData(_world(demo), {"zoom": 3.0}))
    assert json.loads(state)["resolution"] == 3
    assert resolution == 3
    assert selected is None
    pinned = zoom.fn([], {}, False, 2, gr.EventData(_world(demo), {"zoom": 3.0}))
    same = zoom.fn([], {}, True, 3, gr.EventData(_world(demo), {"zoom": 3.2}))
    assert all(isinstance(out, type(gr.skip())) for out in (*pinned, *same))


def test_the_detail_choice_pins_a_size_or_leaves_it_to_the_zoom(explorer):
    set_detail = _event(ui.blocks(explorer), "set_detail")
    assert set_detail.fn("3") == (3, False)
    assert set_detail.fn(AUTO)[1] is True


def test_launch_serves_the_page_dark_with_the_shared_style_then_its_own(explorer, monkeypatch):
    demo = ui.blocks(explorer)
    seen = {}
    monkeypatch.setattr(demo, "launch", lambda **options: seen.update(options))
    ui.launch(demo, explorer)
    assert seen["ssr_mode"] is False  # Hugging Face turns it on, and Gradio's style then wins over ours
    assert seen["theme"] is page.THEME
    assert "dark" in seen["js"]
    assert 0 < seen["css"].index(".gx-card {") < seen["css"].index(".gx-thumb {")


def test_every_event_reaches_the_explorer_through_gradio_with_its_inputs_in_order(explorer):
    demo = ui.blocks(explorer)

    def panel_after(name: str, *inputs, **event) -> str:
        data = gr.EventData(_world(demo), event) if event else None
        run = demo.process_api(block_fn=_event(demo, name), inputs=list(inputs), state=None, event_data=data)
        return asyncio.run(run)["data"][1]

    assert "1 closest photo in 1 place" in panel_after("search", "a", "", ["flickr"], ui.START, 10)
    assert "Mapillary" in panel_after("refresh", "a", "", None, ui.START, 10, ["mapillary"])
    assert "Mapillary 10" in panel_after("surprise", ui.START, ["mapillary"])
    assert panel_after("clear", ui.START, ["mapillary"]) == HINT
    coarse = cell_of(LATS[0], LONS[0], ui.START)
    assert "2 places that read alike" in panel_after("similar", [], cell=coarse)


def test_an_explorer_draws_at_random_without_a_seed(sample):
    assert ui.Explorer(Corpus(sample), fake_encode).surprise([])[-1]


def test_the_page_and_the_readme_give_the_address_for_assistants(explorer):
    readme = Path(__file__).absolute().parents[1] / "README.md"
    assert ui.ASSISTANTS in ui._about(explorer.corpus)
    assert ui.ASSISTANTS in readme.read_text()
