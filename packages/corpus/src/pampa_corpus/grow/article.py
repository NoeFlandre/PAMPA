"""The sections of a Wikipedia or Wikivoyage article, from its page.

They are those of ``texts/wikipedia/sections``: the lead, then the text under each heading, without tables,
notes and formatting. ``grow.split`` then makes the sentences.
"""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from lxml import html

_CONTENT = "//*[@id='mw-content-text']/*[contains(concat(' ', @class, ' '), ' mw-parser-output ')]"
_HEADINGS = {f"h{level}": level for level in range(2, 7)}
_LEFT_OUT = ("script", "style", "table", "sup")
_WITHOUT_TEXT = ("references", "external links", "bibliography", "notes", "further reading")
_TEMPLATE = re.compile(r"\{\{[^}]*\}\}")
_NUMBERS = re.compile(r'"wg(ArticleId|RevisionId)":(\d+)')  # in the page's own settings, which are JavaScript


class Section(NamedTuple):
    """One section of an article: a row of ``texts/wikipedia/sections``."""

    section_index: int
    heading: str
    level: int
    text: str


class Article(NamedTuple):
    """An article: its page, the revision that was read, and its sections."""

    page_id: int
    revision_id: int
    sections: list[Section]


def _clean(pieces: list[str]) -> str:
    """One line of text, without the marks of a template that failed."""
    text = unicodedata.normalize("NFC", " ".join(pieces))
    return " ".join(_TEMPLATE.sub("", text).split())


def _pieces(element: "html.HtmlElement", level: int = 0) -> Iterator[tuple[int, str]]:
    """The texts inside ``element``, in order, each with the level of the heading that holds it (0: none).

    A heading starts with its level below zero.
    """
    if not isinstance(element.tag, str) or element.tag in _LEFT_OUT:
        return
    here = _HEADINGS.get(element.tag, level)
    if here != level:
        yield -here, ""
    yield here, _text(element.text)
    for child in element:
        yield from _pieces(child, here)
        yield here, _text(child.tail)


def _text(text: str | None) -> str:
    return text or ""


def _under_headings(content: "html.HtmlElement") -> Iterator[tuple[int, str, str]]:
    """The level, the heading and the text of the lead and of each section."""
    level, texts = 0, defaultdict[bool, list[str]](list)
    for at, text in _pieces(content):
        if at < 0:
            yield level, _clean(texts[True]), _clean(texts[False])
            level, texts = -at, defaultdict(list)
        texts[at > 0].append(text)
    yield level, _clean(texts[True]), _clean(texts[False])


def sections(content: "html.HtmlElement") -> list[Section]:
    """The sections of the ``content`` of an article that have a text, but for lists of sources and links."""
    return [
        Section(index, heading, level, text)
        for index, (level, heading, text) in enumerate(_under_headings(content))
        if text and heading.casefold() not in _WITHOUT_TEXT
    ]


def _content(page: str) -> "html.HtmlElement | None":
    """The content of the article on ``page``: none when there is no article, or nothing at all."""
    from lxml import html  # the `grow` extra

    try:
        found = html.document_fromstring(page).xpath(_CONTENT)
    except html.etree.ParserError:
        return None
    return next((element for element in found if isinstance(element, html.HtmlElement)), None)


def article(content: bytes) -> Article | None:
    """The article on a page of Wikipedia or Wikivoyage, or none when the page has no article."""
    page = content.decode("utf-8", "replace")
    numbers = {name: int(value) for name, value in _NUMBERS.findall(page)}
    body = _content(page)
    if body is None or not all(numbers.get(name) for name in ("ArticleId", "RevisionId")):
        return None
    return Article(numbers["ArticleId"], numbers["RevisionId"], sections(body))
