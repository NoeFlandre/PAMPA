"""The app: a search bar with example queries and filters, then a world map beside a reading panel.

``Explorer`` holds what the events do, as plain methods that take and return values, so they are tested
without a browser; ``blocks`` lays them out with Gradio, and ``launch`` serves them with the theme and style.
"""

import json
from collections.abc import Callable, Sequence
from importlib.resources import files

import gradio as gr
import numpy as np
import polars as pl

from corpus_explorer import views
from corpus_explorer.corpus import Cell, Corpus

DATASET = "https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus"
ASSESSMENT = "https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment"
CODE = "https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus"
EXAMPLES = (
    "vineyards on terraced hillsides",
    "mangroves along a tidal coast",
    "rice paddies",
    "open-pit mine",
    "glacier at the head of a valley",
    "olive groves",
    "dense tropical rainforest",
    "salt flats",
    "wind farm",
    "city park with a lake",
)
K = 200  # matches shown by default
AUTO = "auto"  # the Detail choice that follows the zoom
LEGEND_LANGUAGES = 10  # languages with their own colour on the language layer and in its legend
HINT = '<p class="gx-empty">Click a cell, search, or press “Surprise me”.</p>'
NOTHING_HERE = '<p class="gx-empty">No sentence here matches these filters.</p>'
NO_SURPRISE = (
    '<p class="gx-empty">No place matches these filters, so there is nothing to surprise you with.</p>'
)
SHOWN = 8  # closest sentences listed per query in a comparison
ASSETS = files("corpus_explorer").joinpath("assets")
LIBRARIES = (
    '<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css">'
    '<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>'
    '<script src="https://unpkg.com/h3-js@4.1.0/dist/h3-js.umd.js"></script>'
    '<script src="https://unpkg.com/deck.gl@9.0.38/dist.min.js"></script>'
)
CITATION = """```bibtex
@misc{flandre2026pampa,
  title  = {PAMPA Corpus},
  author = {Flandre, No{\\'e} Y. and Aniraj, Ananthu and Interdonato, Roberto and Riffaud de Turckheim, Hugo
            and Beery, Sara and Lobry, Sylvain and Marcos, Diego},
  year   = {2026},
  url    = {https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus}
}
```"""

Encode = Callable[[str], np.ndarray]
Scores = dict[int, float]  # the last search: sample row → score


def map_value(
    corpus: Corpus,
    sources: Sequence[str] = (),
    languages: Sequence[str] = (),
    scores: Scores | None = None,
    selected: Cell | None = None,
    focus: bool = False,
    similar: list | None = None,
    compare: list | None = None,
    resolution: int | None = None,
) -> str:
    """The map's state, as the page's script reads it.

    The cells at ``resolution`` the filters keep, with their PCA; the search's cells of matches; the selected
    cell; the places that read like it; and a comparison.
    ``focus`` moves the map to the selected cell, or without one to the matches when none is in view.
    """
    resolution = corpus.resolution if resolution is None else resolution
    state = {
        "resolution": resolution,
        "cells": corpus.layers(sources, languages, resolution),
        "pca_label": pca_label(sources, languages),
        "matches": _matches(corpus, scores, resolution),
        "selected": selected,
        "focus": focus,
        "similar": similar or [],
    }
    return json.dumps({**state, "compare": compare or []})


def _matches(corpus: Corpus, scores: Scores | None, resolution: int) -> list[tuple]:
    """The search's matches per cell at ``resolution``, or none without a search."""
    return corpus.per_cell(_hits(corpus, scores), resolution).rows() if scores else []


def _names(names: list[str]) -> str:
    """``names`` as a phrase: "a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def pca_label(sources: Sequence[str], languages: Sequence[str]) -> str:
    """What the PCA the filters show is of: its sources, in its languages, or all sentences."""
    return (
        ", in ".join(p for p in (_source_phrase(sources), _language_phrase(languages)) if p)
        or "all sentences"
    )


def _source_phrase(sources: Sequence[str]) -> str:
    """The sources a filter keeps, by name; nothing when it keeps them all (or none)."""
    if set(sources) == set(views.SOURCES):
        return ""
    kept = [name for source, name in views.SOURCES.items() if source in sources]
    return _names(kept) if kept else ""


def _language_phrase(languages: Sequence[str]) -> str:
    """The languages a filter keeps, by name; nothing when it keeps them all."""
    return _names([views.language_name(language) for language in languages]) if languages else ""


def _hits(corpus: Corpus, scores: Scores) -> pl.DataFrame:
    frame = pl.DataFrame(
        {"row": list(scores), "score": list(scores.values())}, schema={"row": pl.UInt32, "score": pl.Float32}
    )
    return corpus.sentences.join(frame, on="row")


class Explorer:
    """What happens on a search, a click on the map, a surprise, and a clear, at a chosen resolution."""

    def __init__(self, corpus: Corpus, encode: Encode, rng: np.random.Generator | None = None) -> None:
        self.corpus = corpus
        self.encode = encode
        self.rng = rng or np.random.default_rng()

    def search(
        self,
        query: str,
        sources: Sequence[str],
        languages: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple[str, str, Scores]:
        """The map with the matches of ``query``, the matches as cards, and their scores for later clicks."""
        query = query.strip()
        if not query:
            return (
                map_value(self.corpus, sources, languages, resolution=resolution),
                '<p class="gx-empty">Type what a place looks like.</p>',
                {},
            )
        hits = self.corpus.search(self.encode(query), int(k), sources, languages)
        scores = dict(zip(hits["row"].to_list(), hits["score"].to_list(), strict=True))
        head = views.results_header(query, hits.height, self.corpus.per_cell(hits, resolution).height)
        world = map_value(self.corpus, sources, languages, scores, focus=True, resolution=resolution)
        return world, head + views.cards(hits), scores

    def run(
        self,
        query: str,
        other: str,
        sources: Sequence[str],
        languages: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple[str, str, Scores]:
        """A search, or a comparison when both ``query`` and ``other`` are given."""
        if query.strip() and other.strip():
            return self.compare(query, other, sources, languages, resolution, k)
        return self.search(query or other, sources, languages, resolution, k)

    def compare(
        self,
        first: str,
        second: str,
        sources: Sequence[str],
        languages: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple[str, str, Scores]:
        """The map coloured by which query each place leans to, and the closest sentences to each.

        It works on the map's own cells: the comparison has no coarser or finer version yet.
        """
        a, b = self.encode(first.strip()), self.encode(second.strip())
        lean = self.corpus.compare(a, b, int(k), sources, languages)
        best = [views.cards(self.corpus.search(v, SHOWN, sources, languages)) for v in (a, b)]
        panel = views.compare_header(first.strip(), second.strip(), lean.height) + views.columns(*best)
        compare = lean.select("cell", "lean").rows()
        return map_value(self.corpus, sources, languages, focus=True, compare=compare), panel, {}

    def similar(
        self, cell: Cell, sources: Sequence[str], languages: Sequence[str], resolution: int | None = None
    ) -> tuple[str, str]:
        """The map with the places that read like ``cell`` glowing, and one sentence of each."""
        resolution = self.corpus.resolution if resolution is None else resolution
        alike = self.corpus.similar(cell, sources, languages, resolution)
        column = self.corpus.column(resolution)
        mine = self.corpus.sentences.filter(pl.col(column).is_in(alike["cell"].implode()))
        shown = ["text", "text_en", "translation", "language", "source", "url", "name", "osm_tag"]
        one = mine.group_by(column, maintain_order=True).agg(pl.col(shown).first()).rename({column: "cell"})
        rows = alike.join(one, on="cell").sort("similarity", descending=True)
        info = self.corpus.cell_info(cell, sources, languages, resolution) or {"relevant": 0}
        world = map_value(
            self.corpus, sources, languages, selected=cell, similar=alike.rows(), resolution=resolution
        )
        return world, views.similar_header(info, rows.height) + views.place_cards(rows)

    def pick(
        self,
        cell: Cell,
        scores: Scores,
        sources: Sequence[str],
        languages: Sequence[str],
        resolution: int | None = None,
        focus: bool = False,
    ) -> tuple[str, str]:
        """The map with ``cell`` selected, and its sentences: the last search's matches first."""
        info = self.corpus.cell_info(cell, sources, languages, resolution)
        if info is None:
            # A real place that the filters leave with nothing stays selected.
            selected = cell if self.corpus.has_cell(cell, resolution) else None
            world = map_value(self.corpus, sources, languages, scores, selected, resolution=resolution)
            return world, NOTHING_HERE
        rows = self.corpus.in_cell(cell, sources, languages, resolution)
        if scores:
            rows = rows.join(_hits(self.corpus, scores).select("row", "score"), on="row", how="left")
            rows = rows.sort("score", descending=True, nulls_last=True, maintain_order=True)
        panel = views.cell_header(info, rows.height) + views.cards(rows)
        world = map_value(self.corpus, sources, languages, scores, cell, focus, resolution=resolution)
        return world, panel

    def surprise(
        self, sources: Sequence[str], languages: Sequence[str], resolution: int | None = None
    ) -> tuple[str, str, Scores, Cell | None]:
        """A random place the filters keep, flown to, with no search; and the place, now selected."""
        cell = self.corpus.surprise(self.rng, sources, languages, resolution)
        if cell is None:
            return map_value(self.corpus, sources, languages, resolution=resolution), NO_SURPRISE, {}, None
        return (*self.pick(cell, {}, sources, languages, resolution, focus=True), {}, cell)

    def refresh(
        self,
        query: str,
        other: str,
        cell: Cell | None,
        sources: Sequence[str],
        languages: Sequence[str],
        resolution: int | None = None,
        k: int = K,
    ) -> tuple:
        """After a filter or the detail changes: the search again, else the selected cell, else the map."""
        if query.strip() or other.strip():
            return self.run(query, other, sources, languages, resolution, k)
        if cell:
            return (*self.pick(cell, {}, sources, languages, resolution), {})
        return map_value(self.corpus, sources, languages, resolution=resolution), gr.skip(), gr.skip()

    def detail(
        self,
        choice: str,
        query: str,
        other: str,
        cell: Cell | None,
        sources: Sequence[str],
        languages: Sequence[str],
        k: int = K,
    ) -> tuple:
        """The Detail choice: a size pins the detail and redraws the map at it, in one round trip.

        Auto leaves the detail and the map to the zoom. Returns the detail, whether it is auto, and the
        redraw.
        """
        if choice == AUTO:
            return gr.skip(), True, gr.skip(), gr.skip(), gr.skip()
        resolution = int(choice)
        return resolution, False, *self.refresh(query, other, cell, sources, languages, resolution, k)

    def zoom(
        self, sources: list[str], languages: list[str], scores: Scores, is_auto: bool, evt: gr.EventData
    ) -> tuple:
        """The map at the detail the zoom asks for, when the Detail is automatic.

        The old selection is for the old cells, so it goes.
        """
        if not is_auto:
            return gr.skip(), gr.skip(), gr.skip()
        resolution = int(evt.resolution)
        return map_value(self.corpus, sources, languages, scores, resolution=resolution), resolution, None

    def clear(
        self, sources: Sequence[str], languages: Sequence[str], resolution: int | None = None
    ) -> tuple[str, str, Scores, None, str, str]:
        """The plain map under the filters: no search, no selection, empty search boxes."""
        return map_value(self.corpus, sources, languages, resolution=resolution), HINT, {}, None, "", ""


def language_count(labels: Sequence[str]) -> int:
    """How many languages the labels (``srp_Cyrl``, ``srp_Latn``) name: each once, whatever its script."""
    return len({label.split("_")[0] for label in labels})


def _about(corpus: Corpus) -> str:
    """What the page shows, where it comes from, and how to download and cite it, in plain words."""
    m = corpus.manifest
    return f"""**{corpus.relevant:,} sentences that describe the land**, in {language_count(corpus.languages)}
languages. They come from websites, OpenStreetMap descriptions, Wikipedia and Wikivoyage. Each sentence is
tied to the OpenStreetMap place it talks about.

* **Which sentences:** an AI model, [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B),
  read each sentence. It kept the ones that describe land use, land cover or the environment, as seen from
  above. The corpus has a second judge, Gemma. It is not used here.
* **Map:** it counts every kept sentence. Each hexagon is an [H3](https://h3geo.org) cell. Its size follows
  the zoom, or the *Detail* menu.
* **Reading and search:** they use a sample of {m["sentences"]:,} sentences. Each place and source gets the
  same number, so quiet corners of the world show up too.
* **Search:** [`{m["model"]}`](https://huggingface.co/{m["model"]}) turns your words into a vector. It is
  compared with each sentence and its English translation. Each sentence counts once, with its better match.
* **Data:** [PAMPA Corpus]({DATASET}), at revision `{m["revision"][:7]}`. See also the [code]({CODE}).
* **How good are the labels?** See the [PAMPA Assessment]({ASSESSMENT}).
* **Licences:** OpenStreetMap text is under ODbL. Wikipedia and Wikivoyage text is under CC BY-SA 4.0. Each
  card links its source. Website text belongs to its owners and is shown for research.

**Cite:**

{CITATION}"""


def _filters(corpus: Corpus) -> tuple[gr.CheckboxGroup, gr.Dropdown, gr.Dropdown, gr.Slider]:
    """Sources as pills, languages by name, the size of the cells, and how many matches a search keeps."""
    detail = gr.Dropdown(
        [("Auto, by zoom", AUTO)]
        + [(f"{corpus.areas[str(r)]} km² per cell", str(r)) for r in corpus.resolutions],
        value=AUTO,
        label="Detail",
        info="Size of the cells: by zoom, or pinned.",
        scale=2,
    )
    sources = gr.CheckboxGroup(
        [(label, key) for key, label in views.SOURCES.items()],
        label="Sources",
        info="None ticked: all.",
        elem_id="gx-sources",
        scale=3,
    )
    languages = gr.Dropdown(
        [(views.language_name(code), code) for code in corpus.languages],
        multiselect=True,
        label="Languages",
        info="Of the original sentence. Empty: all.",
        scale=2,
    )
    k = gr.Slider(10, 1000, value=K, step=10, label="Matches", info="Closest sentences kept.", scale=1)
    return sources, languages, detail, k


MAP = """<div class="gx-wrap"><div class="gx-map"></div>
<div class="gx-layers" role="group" aria-label="Map colours">
<button data-layer="density" class="on">Density</button><button data-layer="pca">PCA</button>
<button data-layer="language">Language</button><button data-layer="source">Source</button></div>
<button class="gx-alike" hidden>Places like this</button>
<div class="gx-legend"></div></div>"""


PRIVATE = "private"  # an event the page uses that is not part of its API


def _search_on_click(chip: gr.Button, query: gr.Textbox, search: tuple) -> None:
    """A click on ``chip`` writes its text in ``query``, then runs ``search``."""
    chip.click(lambda text=chip.value: text, outputs=query, api_visibility=PRIVATE).then(
        *search, api_visibility=PRIVATE
    )


def _refresh_on_change(
    controls: Sequence[gr.CheckboxGroup | gr.Dropdown | gr.Slider],
    refresh: Callable,
    inputs: list,
    outputs: list,
) -> None:
    """A change of any of ``controls`` redraws ``outputs`` with ``refresh``."""
    for control in controls:
        control.change(refresh, inputs, outputs, api_visibility=PRIVATE)


def blocks(explorer: Explorer) -> gr.Blocks:
    """The whole page."""
    corpus = explorer.corpus

    with gr.Blocks(title="PAMPA Corpus Explorer", fill_width=True) as demo:
        scores = gr.State({})
        selected = gr.State(None)
        current = gr.State(corpus.resolution)  # the detail the map shows
        auto = gr.State(True)  # whether zoom sets the detail
        with gr.Row(elem_id="gx-hero"):
            gr.Markdown("# PAMPA Corpus Explorer\nWhat people write about the land, everywhere on Earth.")
            surprise = gr.Button("🎲 Surprise me", elem_id="gx-surprise", scale=0, variant="secondary")
        with gr.Row(elem_id="gx-search"):
            query = gr.Textbox(
                placeholder="Describe a landscape, in any language: “vineyards on terraced hillsides”",
                show_label=False,
                submit_btn="Search",
                scale=3,
            )
            other = gr.Textbox(
                placeholder="Compare with… (optional): “open-pit mine”",
                show_label=False,
                submit_btn="Compare",
                elem_id="gx-other",
                scale=2,
            )
            clear = gr.Button("Clear", elem_id="gx-clear", scale=0, variant="secondary")
        with gr.Row(elem_id="gx-chips"):
            gr.HTML('<span class="gx-try">Try</span>', elem_classes="gx-try-box")
            chips = [gr.Button(text, size="sm", elem_classes="gx-chip") for text in EXAMPLES]
        with gr.Row(elem_id="gx-filters", equal_height=True):
            sources, languages, detail, k = _filters(corpus)
        with gr.Row(equal_height=True):
            world = gr.HTML(
                map_value(corpus),
                html_template=MAP,
                js_on_load=ASSETS.joinpath("map.js").read_text(),
                head=LIBRARIES,
                names={code: views.language_name(code) for code in corpus.languages[:LEGEND_LANGUAGES]},
                elem_id="gx-world",
                scale=3,
            )
            panel = gr.HTML(
                HINT,
                elem_id="gx-panel",
                scale=2,
                max_height=640,
            )
        with gr.Accordion("About, method, download and cite", open=False, elem_id="gx-about"):
            gr.Markdown(_about(corpus))

        filters = [sources, languages]
        search = (explorer.run, [query, other, *filters, current, k], [world, panel, scores])
        query.submit(*search, api_name="search")  # the one API endpoint; the page's other events stay private
        other.submit(*search, api_visibility=PRIVATE)
        for chip in chips:
            _search_on_click(chip, query, search)
        shown = [world, panel, scores]
        _refresh_on_change(
            (*filters, k), explorer.refresh, [query, other, selected, *filters, current, k], shown
        )
        detail.change(
            explorer.detail,
            [detail, query, other, selected, *filters, k],
            [current, auto, *shown],
            api_visibility=PRIVATE,
        )

        def pick(
            scores: Scores, sources: list[str], languages: list[str], resolution: int, evt: gr.EventData
        ) -> tuple[str, str, Cell]:
            cell = Cell(evt.cell)  # the map's click: the hex string of an H3 cell
            return (*explorer.pick(cell, scores, sources, languages, resolution), cell)

        world.pick(pick, [scores, *filters, current], [world, panel, selected], api_visibility=PRIVATE)

        def similar(
            sources: list[str], languages: list[str], resolution: int, evt: gr.EventData
        ) -> tuple[str, str]:
            return explorer.similar(Cell(evt.cell), sources, languages, resolution)

        world.similar(similar, [*filters, current], [world, panel], api_visibility=PRIVATE)

        world.zoom(
            explorer.zoom, [*filters, scores, auto], [world, current, selected], api_visibility=PRIVATE
        )
        surprise.click(
            explorer.surprise, [*filters, current], [world, panel, scores, selected], api_visibility=PRIVATE
        )
        clear.click(
            explorer.clear,
            [*filters, current],
            [world, panel, scores, selected, query, other],
            api_visibility=PRIVATE,
        )
    return demo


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
    button_primary_background_fill_dark="#9ccf6a",
    button_primary_text_color_dark="#0b0e14",
)


DARK = "() => document.body.classList.add('dark')"  # the explorers are dark whatever the system theme


def launch(demo: gr.Blocks) -> None:
    """Serve ``demo`` with the explorers' dark theme and style."""
    demo.launch(theme=THEME, css=ASSETS.joinpath("style.css").read_text(), js=DARK)
