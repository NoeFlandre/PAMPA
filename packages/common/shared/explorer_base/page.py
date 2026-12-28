"""The page both explorers share: a search bar with examples and filters, then a map beside a reading panel.

``blocks`` lays it out with Gradio and wires the events the two have in common. An app gives it a ``Page``
(what it says), its filters, and its own events: a zoom and the Detail menu. ``launch`` serves the page with
the explorers' dark theme and style.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from string import Template

import gradio as gr
import h3

from explorer_base.explorer import AUTO, HINT, Explorer, K, Scores
from explorer_base.sample import Cell, Filter, Sample

ASSETS = files("explorer_base").joinpath("assets")
START_ZOOM = 1.4  # the map's opening zoom: the whole world
TOGETHER = 10  # visitors whose searches (or clicks, or filters) run at the same time. The others wait.
PRIVATE = "private"  # an event the page uses that is not part of its API
# The browser refuses a library whose content is not the one hashed here.
LIBRARIES = (
    '<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.css"'
    ' integrity="sha384-uTttxo/aOKbdE5RlD/SPzSDoDmNvGlUYPjONi2MN/b7c9HPSvW07OIuyP7uL6jxK"'
    ' crossorigin="anonymous">'
    '<script src="https://unpkg.com/maplibre-gl@5.24.2/dist/maplibre-gl.js"'
    ' integrity="sha384-X6kbdejl82fAIaiA17OIV7LfhWyT6rQvwuUjE6h1+vcrMM+DMjVkzy6lgHDrNksF"'
    ' crossorigin="anonymous"></script>'
    '<script src="https://unpkg.com/h3-js@4.1.0/dist/h3-js.umd.js"'
    ' integrity="sha384-nKUDlg+fT0U/eEt4KWP9n034kLe/eVj6k7CVjbu6qfRhJdEyinlGajS9+9AU+UZ5"'
    ' crossorigin="anonymous"></script>'
    '<script src="https://unpkg.com/deck.gl@9.0.38/dist.min.js"'
    ' integrity="sha384-tEG529toczQRv/bqd2PyHy5vTO49FMjQri0c1oB44gSkYiNouZz8L9yNTVx0YGl+"'
    ' crossorigin="anonymous"></script>'
)
# The same scripts, asked for with the page: they download while Gradio starts, not after.
PRELOADS = "".join(
    f'<link rel="preload" as="script" href={source}>'
    for source in re.findall(r"<script src=(.+?)></script>", LIBRARIES)
)
CITATION = Template("""```bibtex
@misc{flandre2026pampa,
  title  = {$title},
  author = {Flandre, No{\\'e} Y. and Aniraj, Ananthu and Interdonato, Roberto and Riffaud de Turckheim, Hugo
            and Beery, Sara and Lobry, Sylvain and Marcos, Diego},
  year   = {2026},
  url    = {$url}
}
```""")
THEME = gr.themes.Base(
    primary_hue="lime",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill_dark="#0b0e14",
    block_background_fill_dark="#131821",
    background_fill_secondary_dark="#131821",
    border_color_primary_dark="#232a36",
    body_text_color_dark="#e6e8ee",
    body_text_color_subdued_dark="#8b93a4",
    input_placeholder_color_dark="#b9bfcc",
    button_primary_background_fill_dark="#9ccf6a",
    button_primary_text_color_dark="#0b0e14",
)
DARK = "() => document.body.classList.add('dark')"  # the explorers are dark whatever the system theme


@dataclass(frozen=True)
class Page:
    """What an app's page says and shows."""

    title: str
    tagline: str
    placeholder: str  # of the search box
    examples: Sequence[str]  # queries to try
    layers: dict[str, str]  # the map's buttons after Density and PCA: each layer's name
    about: str  # Markdown
    script: str  # the app's own map.js, which starts the shared one
    start: int  # the resolution the page opens at
    props: dict = field(default_factory=dict)  # what the app's map.js reads besides the map's state


@dataclass(frozen=True)
class Controls:
    """The filters of a page, in the order of its sample, its Detail menu and its number of matches."""

    filters: Sequence[gr.CheckboxGroup | gr.Dropdown]
    detail: gr.Dropdown
    k: gr.Slider


@dataclass(frozen=True)
class Parts:
    """The parts of the page an app's own events read and write."""

    controls: Controls
    query: gr.Textbox
    other: gr.Textbox
    world: gr.HTML
    panel: gr.HTML
    scores: gr.State  # the last search
    selected: gr.State  # the selected cell
    current: gr.State  # the detail the map shows
    auto: gr.State  # whether the zoom sets the detail
    redraw: tuple[
        Callable, list, list
    ]  # the event of a filter that changes: its function, inputs and outputs


def detail_menu(corpus: Sample, info: str) -> gr.Dropdown:
    """The size of the cells: by zoom, or pinned."""
    sizes = [(f"{corpus.areas[str(r)]} km² per cell", str(r)) for r in corpus.resolutions]
    return gr.Dropdown([("Auto, by zoom", AUTO), *sizes], value=AUTO, label="Detail", info=info, scale=2)


def source_pills(names: dict[str, str], label: str) -> gr.CheckboxGroup:
    """The sources as pills, by name."""
    choices = [(name, key) for key, name in names.items()]
    return gr.CheckboxGroup(choices, label=label, info="None ticked: all.", elem_id="gx-sources", scale=3)


def matches_slider(noun: str) -> gr.Slider:
    """How many matches a search keeps."""
    return gr.Slider(10, 1000, value=K, step=10, label="Matches", info=f"Closest {noun}s kept.", scale=1)


def citation(title: str, url: str) -> str:
    """The BibTeX entry of a dataset, as Markdown."""
    return CITATION.substitute(title=title, url=url)


def _map(layers: dict[str, str]) -> str:
    """The map's HTML, with a button for each of the app's ``layers``."""
    buttons = "".join(
        f'<button data-layer="{layer}" aria-pressed="false">{name}</button>' for layer, name in layers.items()
    )
    return f"""<div class="gx-wrap"><div class="gx-map" data-zoom="{START_ZOOM}"></div>
<div class="gx-layers" role="group" aria-label="Map colours">
<button data-layer="density" aria-pressed="true">Density</button>
<button data-layer="pca" aria-pressed="false">PCA</button>
{buttons}</div>
<button class="gx-alike" hidden>Places like this</button>
<div class="gx-legend"></div>
<p class="gx-said" role="status"></p></div>"""


def _search_on_click(chip: gr.Button, query: gr.Textbox, search: tuple) -> None:
    """A click on ``chip`` writes its text in ``query``, then runs ``search``."""
    chip.click(lambda text=chip.value: text, outputs=query, api_visibility=PRIVATE).then(
        *search, api_visibility=PRIVATE
    )


class _Events:
    """The events of ``explorer`` as Gradio calls them: by position, with the detail, then the filters."""

    def __init__(self, explorer: Explorer) -> None:
        self.explorer = explorer

    def refresh(
        self, query: str, other: str, cell: Cell | None, resolution: int, k: int, *filters: Filter
    ) -> tuple:
        return self.explorer.refresh(query, other, cell, *filters, resolution=resolution, k=k)

    # A click on the map gives the hex string of an H3 cell, which tells its own resolution. The map can show
    # another one than the page's detail: a comparison has its own, and a zoom may still be on its way.

    def pick(self, evt: gr.EventData, scores: Scores, *filters: Filter) -> tuple[str, str, Cell, int]:
        cell, resolution = Cell(evt.cell), h3.get_resolution(evt.cell)
        return (*self.explorer.pick(cell, scores, *filters, resolution=resolution), cell, resolution)

    def similar(self, evt: gr.EventData, *filters: Filter) -> tuple[str, str]:
        return self.explorer.similar(Cell(evt.cell), *filters, resolution=h3.get_resolution(evt.cell))

    def surprise(self, resolution: int, *filters: Filter) -> tuple[str, str, Scores, Cell | None]:
        return self.explorer.surprise(*filters, resolution=resolution)

    def clear(self, resolution: int, *filters: Filter) -> tuple[str, str, Scores, None, str, str]:
        return self.explorer.clear(*filters, resolution=resolution)


def blocks(
    explorer: Explorer,
    page: Page,
    *,
    run: Callable,
    controls: Callable[[], Controls],
    wire: Callable[[Parts], None],
) -> gr.Blocks:
    """The whole page.

    ``run`` is the search, as the ``/search`` endpoint names its inputs: the two queries, the filters, the
    detail and the number of matches. ``controls`` makes the filters, and ``wire`` the app's own events.
    """
    with gr.Blocks(title=page.title, fill_width=True) as demo:
        scores = gr.State({})
        selected = gr.State(None)
        current = gr.State(page.start)
        auto = gr.State(True)
        with gr.Row(elem_id="gx-hero"):
            gr.Markdown(f"# {page.title}\n{page.tagline}")
            surprise_button = gr.Button("🎲 Surprise me", elem_id="gx-surprise", scale=0, variant="secondary")
        with gr.Row(elem_id="gx-search"):
            query = gr.Textbox(
                placeholder=page.placeholder,
                label="Describe a landscape",  # for screen readers
                show_label=False,
                submit_btn="Search",
                scale=3,
            )
            other = gr.Textbox(
                placeholder="Compare with… (optional): “open-pit mine”",
                label="Compare with",
                show_label=False,
                submit_btn="Compare",
                elem_id="gx-other",
                scale=2,
            )
            clear_button = gr.Button("Clear", elem_id="gx-clear", scale=0, variant="secondary")
        with gr.Row(elem_id="gx-chips"):
            gr.HTML('<span class="gx-try">Try</span>', elem_classes="gx-try-box")
            chips = [gr.Button(text, size="sm", elem_classes="gx-chip") for text in page.examples]
        with gr.Row(elem_id="gx-filters", equal_height=True):
            made = controls()
        with gr.Row(elem_id="gx-main", equal_height=True):
            world = gr.HTML(
                explorer.world(resolution=page.start),
                html_template=_map(page.layers),
                js_on_load=ASSETS.joinpath("base.js").read_text() + page.script,
                head=LIBRARIES,
                elem_id="gx-world",
                scale=3,
                **page.props,
            )
            panel = gr.HTML(HINT, elem_id="gx-panel", scale=2, max_height=640)
        with gr.Accordion("About, method, download and cite", open=False, elem_id="gx-about"):
            gr.Markdown(page.about)

        filters, k = list(made.filters), made.k
        shown = [world, panel, scores]
        search = (run, [query, other, *filters, current, k], shown)
        # Programs can still call the page's search, but it answers with the page's HTML. So the API shown to
        # people and to AI assistants is the tools.
        query.submit(*search, api_name="search", api_visibility="undocumented")
        for tool in explorer.tools():
            gr.api(tool)
        other.submit(*search, api_visibility=PRIVATE)
        for chip in chips:
            _search_on_click(chip, query, search)

        events = _Events(explorer)
        redraw = (events.refresh, [query, other, selected, current, k, *filters], shown)
        for control in (*filters, k):
            control.change(*redraw, api_visibility=PRIVATE)

        world.pick(events.pick, [scores, *filters], [world, panel, selected, current], api_visibility=PRIVATE)

        world.similar(events.similar, filters, [world, panel], api_visibility=PRIVATE)

        surprise_button.click(
            events.surprise, [current, *filters], [world, panel, scores, selected], api_visibility=PRIVATE
        )

        clear_button.click(
            events.clear,
            [current, *filters],
            [world, panel, scores, selected, query, other],
            api_visibility=PRIVATE,
        )
        wire(Parts(made, query, other, world, panel, scores, selected, current, auto, redraw))
    return demo


def launch(demo: gr.Blocks, explorer: Explorer, style: str) -> None:
    """Serve ``demo`` with the explorers' dark theme and style, then the app's own ``style``.

    Not rendered on the server (SSR), which Hugging Face turns on by default: that puts Gradio's own style
    after ours, so the map's buttons and the colours of the panel would be lost.
    """
    demo.queue(default_concurrency_limit=TOGETHER)
    demo.launch(
        theme=THEME,
        css=ASSETS.joinpath("base.css").read_text() + style,
        js=DARK,
        head=PRELOADS,
        app_kwargs={"routes": explorer.routes()},
        ssr_mode=False,
        mcp_server=True,  # AI assistants can call the explorer's tools, at /gradio_api/mcp/
    )
