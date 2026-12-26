"""Smoke test: the Space's page is served, and a click on a map cell goes through Gradio to the panel.

The page is launched on a local port as on the Space, from a data folder shaped as ``explorer-build`` writes
it; the click is the ``pick`` event the map sends, processed by Gradio as a visitor's click is.
"""

import asyncio
import json
import urllib.request

import gradio as gr
import numpy as np
from conftest import LYON, cell

from corpus_explorer import ui
from corpus_explorer.corpus import Corpus


def test_the_page_is_served_and_a_click_on_a_cell_lists_its_sentences(data):
    demo = ui.blocks(ui.Explorer(Corpus(data), lambda query: np.zeros(8, np.float32)))
    demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
    try:
        assert demo.local_url
        with urllib.request.urlopen(demo.local_url) as page:  # noqa: S310  the page just launched
            assert page.status == 200
            assert "PAMPA Corpus Explorer" in page.read().decode()
        world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
        pick = next(fn for fn in demo.fns.values() if fn.name == "pick")
        inputs = [{}, [], []]
        click = gr.EventData(world, {"cell": cell(LYON)})
        out = asyncio.run(demo.process_api(block_fn=pick, inputs=inputs, state=None, event_data=click))
        world_state, panel, *_ = out[
            "data"
        ]  # the selected cell and its size are kept in the visitor's session
        assert json.loads(world_state)["selected"] == cell(LYON)
        assert "Le Rhône" in panel
    finally:
        demo.close()
