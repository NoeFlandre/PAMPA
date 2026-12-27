"""What the app shows as HTML: sentence cards and the header above those of a cell.

Every text from the corpus is escaped, and only ``http(s)`` links are kept.
"""

from html import escape

import langcodes

from explorer_base.headers import Words, count, link, report, score
from explorer_base.tools import quoted

SOURCES = {
    "website": "Website",
    "osm_description": "OSM description",
    "wikipedia": "Wikipedia",
    "wikivoyage": "Wikivoyage",
}

LICENCES = {
    "website": "Rights of the website's owner, quoted for research",
    "osm_description": "ODbL 1.0, © OpenStreetMap contributors",
    "wikipedia": "CC BY-SA 4.0",
    "wikivoyage": "CC BY-SA 4.0",
}

WORDS = Words(
    dataset="https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus",
    noun="sentence",
    vectors="sentences",
    open_match="read what is written there",
    open_place="read it",
    nowhere="place",
    too_few="This cell has too few sampled sentences to compare.",
)
# The start of a row's text in a report. Hugging Face refuses a long address, and its sign-in page encodes the
# address again: a letter can then take 20 characters.
EXCERPT = 120


def language_name(code: str) -> str:
    """``fra_Latn`` → ``French``; the code itself when it is not a known language."""
    name = langcodes.get(code.split("_", maxsplit=1)[0]).display_name()
    return code if name.startswith("Unknown") else name


def language_tag(code: str) -> str:
    """``fra_Latn`` → ``fr``, as a web page names a language: screen readers then pronounce the text in it."""
    return langcodes.standardize_tag(code)


def card(row: dict, revision: str) -> str:
    """One sentence: the original, its English translation when it was translated, and where it comes from.

    A last link reports it as wrong, at this ``revision`` of the dataset.
    """
    return (
        f'<article class="gx-card">{score(row)}<p class="gx-text" lang="{language_tag(row["language"])}">'
        f"{escape(row['text'])}</p>"
        f"{_translation(row)}"
        f'<footer><span class="gx-badge gx-{row["source"]}">{SOURCES[row["source"]]}</span> '
        f"{escape(language_name(row['language']))}{_place(row)}{_source(row)} · "
        f"{report(row['id'], row['text'][:EXCERPT], revision, WORDS)}"
        "</footer></article>"
    )


def _source(row: dict) -> str:
    """`` · source``, a link to the sentence's page, or nothing."""
    page = link(row["url"], "source")
    return " · " + page if page else ""


def _translation(row: dict) -> str:
    """The English translation under the original, or nothing."""
    text = english(row)
    return f'<p class="gx-en">{escape(text)}</p>' if text else ""


def english(row: dict) -> str | None:
    """The English translation of a translated sentence, or nothing."""
    return row["text_en"] if row["translation"] == "nllb" and row["text_en"] else None


def _place(row: dict) -> str:
    """`` · name · tag`` of the sentence's place, or nothing."""
    place = " · ".join(escape(p) for p in (row["name"], row["osm_tag"]) if p)
    return " · " + place if place else ""


def entry(row: dict) -> dict:
    """One sentence as an AI assistant reads it."""
    text = english(row)
    return {
        "quote": quoted(row["text"]),
        **({"machine_translation": quoted(text)} if text else {}),
        "language": language_name(row["language"]),
        "source": SOURCES[row["source"]],
        "place": row["name"],
        "osm_tag": row["osm_tag"],
        "lat": round(row["lat"], 5),
        "lon": round(row["lon"], 5),
        "licence": LICENCES[row["source"]],
        "link": web_address(row["url"]),
    }


def web_address(url: str) -> str:
    """``url`` as a link. Some OpenStreetMap places give their website with no ``http``, as people type it."""
    return url if url.lower().startswith(("https://", "http://")) else f"http://{url}"


def cell_header(info: dict, shown: int) -> str:
    """Above a cell's sentences: how many relevant sentences it has, per source, and how many are shown."""
    parts = [f"{SOURCES[s]} {info[s]:,}" for s in SOURCES if info[s]]
    return (
        f'<div class="gx-head"><h2>{count(info["relevant"], "relevant sentence")} in this cell</h2>'
        f'<p>{" · ".join(parts)}</p><p class="gx-muted">Showing {count(shown, "sentence")} of the sample.</p>'
        "</div>"
    )
