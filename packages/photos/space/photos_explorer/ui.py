"""The Photos Explorer's page: what it says, its filter, and the events it does not share.

The map shows photos, filtered by platform. Each is a card with its thumbnail and both captions.
``explorer_base`` holds what it has in common with the Corpus Explorer: the search, the clicks and the layout.
"""

from collections.abc import Callable, Sequence
from importlib.resources import files

import gradio as gr
import polars as pl
from starlette.routing import Route

from explorer_base import explorer as base
from explorer_base import page, tools
from explorer_base.explorer import AUTO, Scores
from explorer_base.headers import listed
from explorer_base.page import START_ZOOM, citation
from explorer_base.sample import Cell, Filter
from photos_explorer import thumbs, views
from photos_explorer.corpus import Corpus, resolution_for_zoom

DATASET = views.WORDS.dataset
SAMPLE = "https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos/tree/main/explorer"
ASSISTANTS = "https://noeflandre-pampa-photos-explorer.hf.space/gradio_api/mcp/"
CODE = "https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos"
EXAMPLES = (
    "rice terraces on a hillside",
    "snow-covered mountain peaks",
    "a flooded street after heavy rain",
    "sand dunes in the desert",
    "vineyards on rolling hills",
    "mangroves along a muddy coast",
    "a dense tropical rainforest",
    "an open-pit mine",
)
START = resolution_for_zoom(START_ZOOM)  # the Detail size the page opens at, the one of its opening zoom
ASSETS = files("photos_explorer").joinpath("assets")


def pca_label(platforms: Sequence[str] = ()) -> str:
    """What the PCA shown is of: "a, b and c photos" for the platforms a filter keeps, or all photos."""
    named = [label for key, label in views.PLATFORMS.items() if key in platforms]
    return f"{listed(named)} photos" if named else "all photos"


class Explorer(base.Explorer):
    """The events of the page, on the photos of the sample."""

    WORDS = views.WORDS
    corpus: Corpus

    def routes(self) -> list[Route]:
        """The map's cells, and the thumbnails."""
        return [*super().routes(), thumbs.route(self.corpus)]

    def card(self, row: dict) -> str:
        """One photo as HTML, with its thumbnail."""
        return views.card(row, thumbs.address(self.corpus, row["row"]), self.corpus.catalog.revision)

    def cell_header(self, info: dict, shown: int) -> str:
        """Above a cell's photos."""
        return views.cell_header(info, shown)

    def pca_label(self, *filters: Filter) -> str:
        """What the PCA the filter shows is of."""
        return pca_label(*(kept or () for kept in filters))

    def rows_of(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> pl.DataFrame:
        """A few photos of ``cell``, drawn at random: a coarse cell has many."""
        return self.corpus.sample_in_cell(cell, self.rng, *filters, resolution=resolution)

    def tools(self) -> list[Callable[..., str]]:
        """What AI assistants can call."""
        return [self.search_photos, self.photos_around]

    def search_photos(self, query: str, limit: int = 10) -> str:
        """Find open, geotagged photos of a kind of land or landscape, anywhere on Earth.

        Searches the captions of PAMPA Photos by meaning. Two AI models wrote the captions, and nobody
        checked them. Each photo comes with its captions, coordinates, platform, licence, credit and the link
        of its page, best match first.

        Args:
            query: What the photo shows, in plain words, such as "rice terraces on a hillside".
            limit: How many photos to give, 20 at most.
        """
        return tools.search(self, query, limit)

    def photos_around(self, lat: float, lon: float, radius_km: float = 10, limit: int = 10) -> str:
        """See what the land looks like around a point, from open, geotagged photos.

        Gives the PAMPA photos taken closest to the point, each with its distance, two captions written by AI
        models, platform, licence, credit and the link of its page. "found" counts all those within the
        radius.

        Args:
            lat: Latitude of the point, in degrees, from -90 to 90.
            lon: Longitude of the point, in degrees, from -180 to 180.
            radius_km: How far to look, in kilometres, 500 at most.
            limit: How many photos to give, 20 at most.
        """
        return tools.around(self, lat, lon, radius_km, limit)

    def entry(self, row: dict) -> dict:
        """One photo as an assistant reads it."""
        return views.entry(row)

    def covers(self) -> str:
        """What the sample holds and leaves out."""
        return (
            f"A sample of {self.corpus.sampled:,} of the {self.corpus.total:,} open PAMPA photos: one per "
            "platform in each part of the map. Finding nothing does not mean that no photo exists. "
            f"All of them: {DATASET}"
        )

    def zoom(self, sources: list[str], scores: Scores, is_auto: bool, shown: int, evt: gr.EventData) -> tuple:
        """The map at the detail of the new zoom, when the Detail is automatic and that detail is new.

        The old selection is for the old cells, so it goes.
        """
        resolution = resolution_for_zoom(evt.zoom)
        if not is_auto or resolution == shown:
            return gr.skip(), gr.skip(), gr.skip()
        return self.world(sources, scores=scores, resolution=resolution), resolution, None


def _about(corpus: Corpus) -> str:
    """What the page shows, where it comes from, and how to download and cite it, in plain words."""
    revision, model = corpus.manifest["revision"][:7], corpus.manifest["model"]
    return f"""**{corpus.total:,} openly licensed photos** from {len(views.PLATFORMS)} sources. Each photo has
a licence, a credit and two descriptions written by AI models (Gemma 4 E4B and LFM3-VL 2B).

* **Map:** it counts every photo. Each hexagon is an [H3](https://h3geo.org) cell. Its size follows the
  zoom, or the *Detail* menu. In the *PCA* layer, places with similar descriptions get similar colours.
* **Photos and search:** they use a sample of {corpus.sampled:,} photos, with a thumbnail. Each hexagon has
  one photo from each of its sources, at every size.
* **Search:** [`{model}`](https://huggingface.co/{model}) turns your words into a vector. The
  closest descriptions win. Each photo counts once, with its better description.
* **From an AI assistant:** add `{ASSISTANTS}` to Claude or another
  assistant. It can then search these photos and look around any point.
* **Data:** [PAMPA Geotagged Photos]({DATASET}). The sample is the [`explorer/`]({SAMPLE}) folder, at
  revision `{revision}`. See also the [code]({CODE}).
* **A mistake?** Press *This is wrong* on the photo. A report opens on Hugging Face, already filled in. Say
  what is wrong and send it. You need a free account there.
* **Licences:** each photo shows its licence and a link to its source page, which names the author. Photos
  marked "All Rights Reserved" are not shown.

**Cite:**

{citation("PAMPA Geotagged Photos", DATASET)}"""


def _controls(corpus: Corpus) -> page.Controls:
    """The size of the cells, platforms as pills, and how many matches a search keeps."""
    detail = page.detail_menu(corpus, "Size of the hexagons: by zoom, or pinned.")
    platforms = page.source_pills(views.PLATFORMS, "Platforms")
    return page.Controls([platforms], detail, page.matches_slider(views.WORDS.noun))


def set_detail(choice: str) -> tuple:
    """The Detail choice: auto leaves the detail to the zoom; a size pins it."""
    if choice == AUTO:
        return gr.skip(), True
    return int(choice), False


def blocks(explorer: Explorer) -> gr.Blocks:
    """The whole page."""

    def search(
        query: str, other: str, platforms: list[str], resolution: int, k: int
    ) -> tuple[str, str, Scores]:
        """A search, or a comparison when both ``query`` and ``other`` are given."""
        return explorer.run(query, other, platforms, resolution=resolution, k=k)

    def wire(parts: page.Parts) -> None:
        detail = parts.controls.detail
        detail.change(set_detail, [detail], [parts.current, parts.auto], api_visibility=page.PRIVATE).then(
            *parts.redraw, api_visibility=page.PRIVATE
        )
        parts.world.zoom(
            explorer.zoom,
            [*parts.controls.filters, parts.scores, parts.auto, parts.current],
            [parts.world, parts.current, parts.selected],
            api_visibility=page.PRIVATE,
        )

    says = page.Page(
        title="PAMPA Photos Explorer",
        tagline="What the land looks like, photo by photo, everywhere on Earth.",
        placeholder="Describe a landscape: “rice terraces on a hillside”",
        examples=EXAMPLES,
        layers={"source": "Platform"},
        about=_about(explorer.corpus),
        script=ASSETS.joinpath("map.js").read_text(),
        start=START,
    )
    return page.blocks(explorer, says, run=search, controls=lambda: _controls(explorer.corpus), wire=wire)


def launch(demo: gr.Blocks, explorer: Explorer) -> None:
    """Serve ``demo`` with the explorers' style and this one's."""
    page.launch(demo, explorer, ASSETS.joinpath("style.css").read_text())
