"""Smoke test: the Space's page is served, and a click on a map cell goes through Gradio to the panel.

The page is launched on a local port as on the Space, from a sample folder shaped as ``explorer assemble``
writes it; the click is the ``pick`` event the map sends, processed by Gradio as a visitor's click is.
"""

import asyncio
import json
import urllib.request

import gradio as gr
import h3
import numpy as np

from photos_explorer import ui
from photos_explorer.corpus import Corpus

PARIS = h3.latlng_to_cell(48.85, 2.35, ui.START)  # a cell at the Detail the page opens at


def test_the_page_is_served_and_a_click_on_a_cell_shows_its_photos(sample):
    demo = ui.blocks(ui.Explorer(Corpus(sample), lambda _: np.zeros(4, np.float32), np.random.default_rng(0)))
    demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", quiet=True)
    try:
        assert demo.local_url
        with urllib.request.urlopen(demo.local_url) as page:  # noqa: S310  the page just launched
            assert page.status == 200
            assert "PAMPA Photos Explorer" in page.read().decode()
        world = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "gx-world")
        pick = next(fn for fn in demo.fns.values() if fn.name == "pick")
        click = gr.EventData(world, {"cell": PARIS})
        out = asyncio.run(
            demo.process_api(block_fn=pick, inputs=[{}, ui.START, []], state=None, event_data=click)
        )
        # The search scores and the Detail are the visitor's session state: the page has just opened.
        world_state, panel, _ = out["data"]
        assert json.loads(world_state)["selected"] == PARIS
        assert "gx-photo" in panel
    finally:
        demo.close()
