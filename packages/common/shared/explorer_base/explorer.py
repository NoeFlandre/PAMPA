"""What the events of both explorers do: a search, a comparison, a click on the map, a surprise, a clear.

They are plain methods that take and return values, so they are tested without a browser. ``page`` lays the
page out and calls them.
"""

import functools
import gzip
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from itertools import zip_longest
from typing import ClassVar

import gradio as gr
import h3
import numpy as np
import polars as pl
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from explorer_base import headers
from explorer_base.cache import Kept
from explorer_base.encoder import Encode
from explorer_base.sample import Cell, Filter, Sample

K = 200  # matches shown by default
SHOWN = 8  # closest rows listed per query in a comparison
QUERIES_KEPT = 1_000  # queries whose vector is kept: the examples of the page need the GPU once
MAPS_KEPT = 32  # maps kept packed, of a few MB at most
FINEST = 15  # the smallest size of an H3 cell
PLACE = 2**52 - 1  # the bits of an H3 cell that say where it is. Those before say its size.
AUTO = "auto"  # the Detail choice that follows the zoom
HINT = headers.message("Click a cell, search, or press “Surprise me”.")

Scores = dict[int, float]  # the last search: sample row → score


class Explorer(ABC):
    """What happens on each event, for the filters and the resolution (Detail size) of the page.

    ``filters`` are those of the sample, in its order. Most events return the map's state, as the page's
    script reads it, then the reading panel.
    """

    WORDS: ClassVar[headers.Words]

    def __init__(self, corpus: Sample, encode: Encode, rng: np.random.Generator | None = None) -> None:
        self.corpus = corpus
        self.encode = functools.lru_cache(maxsize=QUERIES_KEPT)(encode)
        self.rng = rng or np.random.default_rng()
        self._packed = Kept(self._pack, MAPS_KEPT)

    def routes(self) -> list[Route]:
        """What the server answers besides the page and its events: here, the map's cells.

        An address starts with ``/gradio_api``: on the Space, Gradio's front server sends only that to Python.
        """

        def cells(request: Request) -> Response:
            asked = {key: json.loads(value) for key, value in request.query_params.items()}
            return Response(
                self.cells(asked), media_type="application/json", headers={"Content-Encoding": "gzip"}
            )

        return [Route("/gradio_api/cells", cells)]

    @abstractmethod
    def card(self, row: dict) -> str:
        """One row of the sample as HTML."""

    @abstractmethod
    def cell_header(self, info: dict, shown: int) -> str:
        """Above a cell's rows: what it holds, and how many of its rows are shown."""

    @abstractmethod
    def pca_label(self, *filters: Filter) -> str:
        """What the PCA the filters show is of."""

    @abstractmethod
    def rows_of(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> pl.DataFrame:
        """The rows a click on ``cell`` lists when there is no search."""

    @abstractmethod
    def tools(self) -> list[Callable[..., str]]:
        """What AI assistants can call: a search by meaning, then what is around a point (see ``tools``)."""

    @abstractmethod
    def entry(self, row: dict) -> dict:
        """One row of the sample as an assistant reads it: its text, place, source, licence and link."""

    @abstractmethod
    def covers(self) -> str:
        """What the sample holds and leaves out, so that an assistant does not take it for everything."""

    def world(
        self,
        *filters: Filter,
        scores: Scores | None = None,
        selected: Cell | None = None,
        focus: bool = False,
        similar: Sequence[tuple] = (),
        compare: Sequence[tuple] = (),
        resolution: int | None = None,
    ) -> str:
        """The map's state, as the page's script reads it.

        The ``resolution`` and the ``filters`` tell the page which cells to ask for (see ``cells``). Then the
        label of their PCA, the search's cells of matches, the selected cell, the places that read like it,
        and a comparison.
        ``focus`` moves the map to the selected cell, or without one to the matches when none is in view.
        """
        resolution = self.corpus.resolution if resolution is None else resolution
        state = {
            "resolution": resolution,
            "filters": [sorted(kept or ()) for kept, _ in zip_longest(filters, self.corpus.FILTERS)],
            "pca_label": self.pca_label(*filters),
            "matches": self.corpus.per_cell(self._hits(scores), resolution).rows() if scores else [],
            "selected": selected,
            "focus": focus,
            "similar": similar,
            "compare": compare,
        }
        return json.dumps(state)

    def cells(self, asked: dict) -> bytes:
        """The map's cells of the ``resolution`` and ``filters`` of a map's state, packed for the page.

        They are megabytes at the finest Detail size, and most events leave them as they are. So the page asks
        for them apart, only when they change, and keeps the last ones. They come as gzipped JSON.

        The JSON is one list per column, the cells first and in order. All cells of a size share their first
        and last bits, so each is written as the number in between, less the one before: half the bytes.
        """
        return self._packed(int(asked["resolution"]), *(tuple(kept) for kept in asked["filters"]))

    def _pack(self, resolution: int, *filters: tuple[str, ...]) -> bytes:
        rows = self.corpus.layers(*filters, resolution=resolution)
        table = pl.DataFrame({str(i): column for i, column in enumerate(zip(*rows, strict=True))})
        if table.is_empty():
            return gzip.compress(b"[[]]")
        table = table.sort("0")
        shared = 3 * (FINEST - resolution)  # three bits for each size that the cells do not have, all at 1
        numbers = (table["0"].str.to_integer(base=16, dtype=pl.Int64) & PLACE) // 2**shared
        steps = numbers.diff().fill_null(numbers.first())
        columns = [column.to_list() for column in (steps, *table.get_columns()[1:])]
        packed = json.dumps(columns, separators=(",", ":"))
        return gzip.compress(packed.encode(), compresslevel=5)

    def _hits(self, scores: Scores) -> pl.DataFrame:
        """The rows of the last search, in order, with their ``score``."""
        rows = sorted(scores)  # a row's number is its place in the sample
        found = self.corpus.sentences[rows]
        return found.with_columns(score=pl.Series([scores[row] for row in rows], dtype=pl.Float32))

    def _cards(self, rows: pl.DataFrame, empty: str | None = None) -> str:
        """Every row of ``rows`` as a card, or the message ``empty``."""
        shown = (self.card(row) for row in rows.iter_rows(named=True))
        return headers.cards(shown, empty or f"No {self.WORDS.noun} matches these filters.")

    def search(
        self, query: str, *filters: Filter, resolution: int | None = None, k: int = K
    ) -> tuple[str, str, Scores]:
        """The map with the matches of ``query``, the matches as cards, and their scores for later clicks."""
        query = query.strip()
        if not query:
            world = self.world(*filters, resolution=resolution)
            return world, headers.message("Type what a place looks like."), {}
        hits = self.corpus.search(self.encode(query), int(k), *filters)
        scores = dict(zip(hits["row"].to_list(), hits["score"].to_list(), strict=True))
        cells = self.corpus.per_cell(hits, resolution).height
        head = headers.results_header(query, hits.height, cells, self.WORDS)
        world = self.world(*filters, scores=scores, focus=True, resolution=resolution)
        return world, head + self._cards(hits), scores

    def run(
        self, query: str, other: str, *filters: Filter, resolution: int | None = None, k: int = K
    ) -> tuple[str, str, Scores]:
        """A search, or a comparison when both ``query`` and ``other`` are given."""
        if query.strip() and other.strip():
            return self.compare(query, other, *filters, k=k)
        return self.search(query or other, *filters, resolution=resolution, k=k)

    def compare(self, first: str, second: str, *filters: Filter, k: int = K) -> tuple[str, str, Scores]:
        """The map coloured by which query each place leans to, and the closest rows to each.

        It works on the map's own cells: the comparison has no coarser or finer version yet.
        """
        a, b = self.encode(first.strip()), self.encode(second.strip())
        lean = self.corpus.compare(a, b, int(k), *filters)
        best = [self._cards(self.corpus.search(v, SHOWN, *filters)) for v in (a, b)]
        head = headers.compare_header(first.strip(), second.strip(), lean.height, self.WORDS)
        world = self.world(*filters, focus=True, compare=lean.select("cell", "lean").rows())
        return world, head + headers.columns(*best), {}

    def similar(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> tuple[str, str]:
        """The map with the places that read like ``cell`` glowing, and one row of each."""
        alike = self.corpus.similar(cell, *filters, resolution=resolution)
        column = pl.col(self.corpus.column(resolution))
        theirs = self.corpus.sentences.filter(column.is_in(alike["cell"].implode())).with_columns(cell=column)
        one = theirs.group_by("cell", maintain_order=True).first()
        rows = alike.join(one, on="cell").sort("similarity", descending=True).rename({"similarity": "score"})
        info = self.corpus.cell_info(cell, *filters, resolution=resolution) or {"relevant": 0}
        world = self.world(*filters, selected=cell, similar=alike.rows(), resolution=resolution)
        head = headers.similar_header(info, rows.height, self.WORDS)
        return world, head + self._cards(rows, self.WORDS.too_few)

    def pick(
        self,
        cell: Cell,
        scores: Scores,
        *filters: Filter,
        resolution: int | None = None,
        focus: bool = False,
    ) -> tuple[str, str]:
        """The map with ``cell`` selected, and its rows: the last search's matches first."""
        info = self.corpus.cell_info(cell, *filters, resolution=resolution)
        if info is None:
            # A real place that the filters leave with nothing stays selected.
            selected = cell if self.corpus.has_cell(cell, resolution) else None
            world = self.world(*filters, scores=scores, selected=selected, resolution=resolution)
            return world, headers.message(f"No {self.WORDS.noun} here matches these filters.")
        if scores:
            rows = self.corpus.in_cell(cell, *filters, resolution=resolution)
            rows = rows.join(self._hits(scores).select("row", "score"), on="row", how="left")
            rows = rows.sort("score", descending=True, nulls_last=True, maintain_order=True)
        else:
            rows = self.rows_of(cell, *filters, resolution=resolution)
        world = self.world(*filters, scores=scores, selected=cell, focus=focus, resolution=resolution)
        return world, self.cell_header(info, rows.height) + self._cards(rows)

    def surprise(
        self, *filters: Filter, resolution: int | None = None
    ) -> tuple[str, str, Scores, Cell | None]:
        """A random place the filters keep, flown to, with no search. And the place, now selected."""
        cell = self.corpus.surprise(self.rng, *filters, resolution=resolution)
        if cell is None:
            none = f"No {self.WORDS.nowhere} matches these filters, so there is nothing to surprise you with."
            return self.world(*filters, resolution=resolution), headers.message(none), {}, None
        return (*self.pick(cell, {}, *filters, resolution=resolution, focus=True), {}, cell)

    def _of_size(self, cell: Cell, resolution: int | None) -> bool:
        """Whether ``cell`` is of the Detail size ``resolution`` (the map's own when None)."""
        return h3.get_resolution(cell) == (self.corpus.resolution if resolution is None else resolution)

    def refresh(
        self,
        query: str,
        other: str,
        cell: Cell | None,
        *filters: Filter,
        resolution: int | None = None,
        k: int = K,
    ) -> tuple:
        """After a filter or the detail changes: the search again, else the selected cell, else the map.

        A selected cell of another Detail size is dropped: it is no place there.
        """
        if query.strip() or other.strip():
            return self.run(query, other, *filters, resolution=resolution, k=k)
        if not cell:
            return self.world(*filters, resolution=resolution), gr.skip(), gr.skip()
        if self._of_size(cell, resolution):
            return (*self.pick(cell, {}, *filters, resolution=resolution), {})
        return self.world(*filters, resolution=resolution), HINT, {}

    def clear(
        self, *filters: Filter, resolution: int | None = None
    ) -> tuple[str, str, Scores, None, str, str]:
        """The plain map under the filters: no search, no selection, empty search boxes."""
        return self.world(*filters, resolution=resolution), HINT, {}, None, "", ""
