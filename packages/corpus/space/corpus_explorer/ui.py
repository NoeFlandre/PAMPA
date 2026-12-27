"""The Corpus Explorer's page: what it says, its filters, and the events it does not share.

The map shows sentences, filtered by source and by language. ``explorer_base`` holds what it has in common
with the Photos Explorer: the search, the clicks and the layout.
"""

from collections.abc import Callable, Sequence
from importlib.resources import files

import gradio as gr
import polars as pl

from corpus_explorer import views
from corpus_explorer.corpus import Corpus
from explorer_base import explorer as base
from explorer_base import page, tools
from explorer_base.explorer import AUTO, Scores
from explorer_base.headers import listed
from explorer_base.page import citation
from explorer_base.sample import Cell, Filter

DATASET = views.WORDS.dataset
ASSESSMENT = "https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment"
ASSISTANTS = "https://noeflandre-pampa-corpus-explorer.hf.space/gradio_api/mcp/"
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
LEGEND_LANGUAGES = 10  # languages with their own colour on the language layer and in its legend
ASSETS = files("corpus_explorer").joinpath("assets")


def pca_label(sources: Sequence[str] = (), languages: Sequence[str] = ()) -> str:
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
    return listed(kept) if kept else ""


def _language_phrase(languages: Sequence[str]) -> str:
    """The languages a filter keeps, by name; nothing when it keeps them all."""
    return listed([views.language_name(language) for language in languages]) if languages else ""


class Explorer(base.Explorer):
    """The events of the page, on the sentences of the corpus."""

    WORDS = views.WORDS
    corpus: Corpus

    def card(self, row: dict) -> str:
        """One sentence as HTML."""
        return views.card(row, self.corpus.manifest["revision"])

    def cell_header(self, info: dict, shown: int) -> str:
        """Above a cell's sentences."""
        return views.cell_header(info, shown)

    def pca_label(self, *filters: Filter) -> str:
        """What the PCA the filters show is of."""
        return pca_label(*(kept or () for kept in filters))

    def rows_of(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> pl.DataFrame:
        """Every sampled sentence of ``cell``."""
        return self.corpus.in_cell(cell, *filters, resolution=resolution)

    def tools(self) -> list[Callable[..., str]]:
        """What AI assistants can call."""
        return [self.search_sentences, self.sentences_around]

    def search_sentences(self, query: str, limit: int = 10) -> str:
        """Find what people write about a kind of land or landscape, anywhere on Earth.

        Searches PAMPA by meaning: sentences from Wikipedia, Wikivoyage, OpenStreetMap and websites that
        describe land use, land cover or the environment of a real place. Each comes with its place,
        coordinates, source, licence and link, best match first.

        Args:
            query: What the land looks like or is used for, in any language, such as "sheep on salt marshes".
            limit: How many sentences to give, 20 at most.
        """
        return tools.search(self, query, limit)

    def sentences_around(self, lat: float, lon: float, radius_km: float = 10, limit: int = 10) -> str:
        """Read what people write about the land around a point.

        Gives the PAMPA sentences whose place is closest to the point, from Wikipedia, Wikivoyage,
        OpenStreetMap and websites, each with its distance, source, licence and link. "found" counts all
        those within the radius.

        Args:
            lat: Latitude of the point, in degrees, from -90 to 90.
            lon: Longitude of the point, in degrees, from -180 to 180.
            radius_km: How far to look, in kilometres, 500 at most.
            limit: How many sentences to give, 20 at most.
        """
        return tools.around(self, lat, lon, radius_km, limit)

    def entry(self, row: dict) -> dict:
        """One sentence as an assistant reads it."""
        return views.entry(row)

    def covers(self) -> str:
        """What the sample holds and leaves out."""
        return (
            f"A sample of {self.corpus.sentences.height:,} of the {self.corpus.relevant:,} PAMPA sentences "
            "that describe the land. Finding nothing does not mean that nothing is written. "
            f"All of them: {DATASET}"
        )

    def detail(
        self, choice: str, query: str, other: str, cell: Cell | None, k: int, *filters: Filter
    ) -> tuple:
        """The Detail choice: a size pins the detail and redraws the map at it, in one round trip.

        Auto leaves the detail and the map to the zoom. Returns the detail, whether it is auto, and the
        redraw.
        """
        if choice == AUTO:
            return gr.skip(), True, gr.skip(), gr.skip(), gr.skip()
        resolution = int(choice)
        return resolution, False, *self.refresh(query, other, cell, *filters, resolution=resolution, k=k)

    def zoom(
        self, sources: list[str], languages: list[str], scores: Scores, is_auto: bool, evt: gr.EventData
    ) -> tuple:
        """The map at the detail the zoom asks for, when the Detail is automatic.

        The old selection is for the old cells, so it goes.
        """
        if not is_auto:
            return gr.skip(), gr.skip(), gr.skip()
        resolution = int(evt.resolution)
        return self.world(sources, languages, scores=scores, resolution=resolution), resolution, None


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
* **From an AI assistant:** add `{ASSISTANTS}` to Claude or another
  assistant. It can then search these sentences and look around any point.
* **Data:** [PAMPA Corpus]({DATASET}), at revision `{m["revision"][:7]}`. See also the [code]({CODE}).
* **How good are the labels?** See the [PAMPA Assessment]({ASSESSMENT}).
* **A mistake?** Press *This is wrong* on its card. A report opens on Hugging Face, already filled in. Say
  what is wrong and send it. You need a free account there.
* **Licences:** OpenStreetMap text is under ODbL. Wikipedia and Wikivoyage text is under CC BY-SA 4.0. Each
  card links its source. Website text belongs to its owners and is shown for research.

**Cite:**

{citation("PAMPA Corpus", DATASET)}"""


def _controls(corpus: Corpus) -> page.Controls:
    """The size of the cells, sources as pills, languages by name, and how many matches a search keeps."""
    detail = page.detail_menu(corpus, "Size of the cells: by zoom, or pinned.")
    sources = page.source_pills(views.SOURCES, "Sources")
    languages = gr.Dropdown(
        [(views.language_name(code), code) for code in corpus.languages],
        multiselect=True,
        label="Languages",
        info="Of the original sentence. Empty: all.",
        scale=2,
    )
    return page.Controls([sources, languages], detail, page.matches_slider(views.WORDS.noun))


def blocks(explorer: Explorer) -> gr.Blocks:
    """The whole page."""
    corpus = explorer.corpus

    def search(
        query: str, other: str, sources: list[str], languages: list[str], resolution: int, k: int
    ) -> tuple[str, str, Scores]:
        """A search, or a comparison when both ``query`` and ``other`` are given."""
        return explorer.run(query, other, sources, languages, resolution=resolution, k=k)

    def wire(parts: page.Parts) -> None:
        controls = parts.controls
        controls.detail.change(
            explorer.detail,
            [controls.detail, parts.query, parts.other, parts.selected, controls.k, *controls.filters],
            [parts.current, parts.auto, parts.world, parts.panel, parts.scores],
            api_visibility=page.PRIVATE,
        )
        parts.world.zoom(
            explorer.zoom,
            [*controls.filters, parts.scores, parts.auto],
            [parts.world, parts.current, parts.selected],
            api_visibility=page.PRIVATE,
        )

    says = page.Page(
        title="PAMPA Corpus Explorer",
        tagline="What people write about the land, everywhere on Earth.",
        placeholder="Describe a landscape, in any language: “vineyards on terraced hillsides”",
        examples=EXAMPLES,
        layers={"language": "Language", "source": "Source"},
        about=_about(corpus),
        script=ASSETS.joinpath("map.js").read_text(),
        start=corpus.resolutions[0],  # the opening zoom shows the whole world, so the biggest cells
        props={"names": {code: views.language_name(code) for code in corpus.languages[:LEGEND_LANGUAGES]}},
    )
    return page.blocks(explorer, says, run=search, controls=lambda: _controls(corpus), wire=wire)


def launch(demo: gr.Blocks, explorer: Explorer) -> None:
    """Serve ``demo`` with the explorers' style and this one's."""
    page.launch(demo, explorer, ASSETS.joinpath("style.css").read_text())
