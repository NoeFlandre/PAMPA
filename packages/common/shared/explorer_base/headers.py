"""The HTML both explorers show around their cards: the headers, a link, a score, and the messages.

Every text from the data or from a visitor is escaped, and only ``http(s)`` links are kept.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from html import escape
from urllib.parse import urlencode


@dataclass(frozen=True)
class Words:
    """What an app calls the things it shows."""

    dataset: str  # the address of the dataset's page
    noun: str  # one row of the sample: "photo"
    vectors: str  # what the places are compared by: "captions"
    open_match: str  # what a click on a match does: "see its photos"
    open_place: str  # what a click on a place that reads alike does
    nowhere: str  # what "Surprise me" did not find: "photo"
    too_few: str  # why a cell has no place that reads alike


def count(n: int, unit: str) -> str:
    """``1 photo``, ``1,204 photos``."""
    return f"{n:,} {unit}{'' if n == 1 else 's'}"


def listed(names: list[str]) -> str:
    """``names`` as a phrase: "a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def link(url: str | None, text: str) -> str:
    """``text`` as a link to ``url``, or nothing when it is not a web address."""
    if url and url.startswith(("https://", "http://")):
        return f'<a href="{escape(url)}" target="_blank" rel="noopener nofollow">{escape(text)}</a>'
    return ""


def report(name: str, text: str, revision: str, words: Words) -> str:
    """A link that opens a report on the row ``name``, filled in, on the dataset's page.

    Nothing is sent: the visitor completes the report and sends it from Hugging Face. ``text`` is what the
    card shows of the row. It is written as code, on one line, so that a name or a link in it does nothing.
    """
    line = " ".join(text.split())
    description = (
        f"**What is wrong?** (write it here)\n\n\n***\nThe {words.noun} `{name}`, at revision "
        f"`{revision[:7]}`, seen in the explorer:\n\n    {line}"
    )
    form = urlencode({"title": f"Wrong {words.noun}: {name}", "description": description})
    return (
        f'<a class="gx-report" href="{escape(f"{words.dataset}/discussions/new?{form}")}" target="_blank"'
        ' rel="noopener nofollow">This is wrong</a>'
    )


def score(row: dict) -> str:
    """The match score of a search's row, or nothing."""
    return f'<span class="gx-score">{row["score"]:.2f}</span>' if row.get("score") is not None else ""


def message(text: str) -> str:
    """``text`` in place of the cards."""
    return f'<p class="gx-empty">{escape(text)}</p>'


def cards(shown: Iterable[str], empty: str) -> str:
    """The cards ``shown``, one under the other, or the message ``empty`` when there is none."""
    html = "".join(shown)
    return f'<div class="gx-cards">{html}</div>' if html else message(empty)


def columns(left: str, right: str) -> str:
    """Two blocks side by side."""
    return f'<div class="gx-columns"><div>{left}</div><div>{right}</div></div>'


def results_header(query: str, hits: int, cells: int, words: Words) -> str:
    """Above the search results."""
    return (
        f'<div class="gx-head"><h2>“{escape(query)}”</h2>'
        f'<p class="gx-muted">{count(hits, f"closest {words.noun}")} in {count(cells, "place")}, best first. '
        f"Click a glowing cell to {words.open_match}.</p></div>"
    )


def compare_header(first: str, second: str, places: int, words: Words) -> str:
    """Above a comparison: the two queries in their map colours."""
    return (
        f'<div class="gx-head"><h2><span class="gx-first">“{escape(first)}”</span> vs '
        f'<span class="gx-second">“{escape(second)}”</span></h2>'
        f'<p class="gx-muted">{count(places, "place")} matched either. Each is coloured by the one it leans '
        f"to, brighter the stronger. Below, the closest {words.noun}s to each.</p></div>"
    )


def similar_header(info: dict, places: int, words: Words) -> str:
    """Above the places that read like the selected one."""
    return (
        f'<div class="gx-head"><h2>{count(places, "place")} that read alike</h2>'
        f'<p class="gx-muted">Closest to this cell ({count(info["relevant"], words.noun)}) by the mean of '
        f"their {words.vectors}' vectors. They glow on the map; "
        f"click one to {words.open_place}.</p></div>"
    )
