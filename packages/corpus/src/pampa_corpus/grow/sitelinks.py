"""The articles that Wikidata links to many entities, from its monthly dump.

``grow.wiki`` asks Wikidata for each entity, which is right for the few new ones of a region. The shared rule
adds about 100,000 at once, more than a day of requests. Wikidata publishes the same links as one file, the
table ``wb_items_per_site``, and asks heavy readers to take it.
"""

import gzip
import re
from collections.abc import Collection, Iterator
from pathlib import Path
from urllib.parse import quote

import polars as pl
from pampa_common import pinned
from pampa_common.log import counted

from pampa_corpus.grow.split import SAT_LANGUAGES
from pampa_corpus.rebuild import ARTICLES

DUMP = "https://dumps.wikimedia.org/wikidatawiki/20261201/wikidatawiki-20261201-wb_items_per_site.sql.gz"
CHECKSUM = "c1a9784398b5cb85ea978ebf6134669e606bc43cfa8e8a03a38fa0cc9b492a12"
SCHEMA = dict.fromkeys(("wikidata", "project", "language", "title"), pl.String)

_SITES = {
    (f"{language}wiki" if project == "wikipedia" else f"{language}{project}"): (project, language)
    for project in ARTICLES
    for language in SAT_LANGUAGES
}
# One row of the table: its number, the entity, the site and the title, as MySQL writes them.
_ROW = re.compile(r"\(\d+,(\d+),'(\w+)','((?:[^'\\]|\\.)*)'\)")
_ESCAPED = re.compile(r"\\(.)")


def address(project: str, language: str, title: str) -> str:
    """The address of an article."""
    return f"https://{language}.{project}.org/wiki/{quote(title.replace(' ', '_'))}"


def _rows(dump: Path, numbers: Collection[int]) -> Iterator[tuple[str, str, str, str]]:
    with gzip.open(dump, "rt", encoding="utf-8") as lines:
        for line in counted(lines, "lines of the links of Wikidata read"):
            for number, site, title in _ROW.findall(line):
                if site in _SITES and int(number) in numbers:
                    yield (f"Q{number}", *_SITES[site], _ESCAPED.sub(r"\1", title))


def articles(wikidata: Collection[str], dump: Path) -> pl.DataFrame:
    """The articles of the entities ``wikidata`` in the languages of ``grow.split``, as ``SCHEMA``."""
    numbers = {int(qid.removeprefix("Q")) for qid in wikidata}
    return pl.DataFrame(list(_rows(dump, numbers)), schema=SCHEMA, orient="row").sort(list(SCHEMA))


def fetch(folder: Path) -> Path:
    """The dump in ``folder``, downloaded once (1.9 GB)."""
    return pinned.fetch(DUMP, CHECKSUM, folder)
