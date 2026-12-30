"""Read the pages and the articles that ``grow.listed`` lists, over days, in as many runs as it takes.

    pampa-corpus gained-read --folder listed/ --budget-minutes 100

An address always goes to the same file, chosen by its hash, and ``grow.kept`` saves a file every 100
addresses. So a run can stop at any moment, and the next one goes on, also when the lists have grown. The
pages and the articles are read side by side: Wikimedia is one site, asked up to 200 times per minute, and the
pages are on many sites.
"""

import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import polars as pl
from pampa_common.digest import sha256_text
from pampa_common.failures import CannotRunError
from pampa_common.log import counted, say

from pampa_corpus.grow import wiki
from pampa_corpus.grow.kept import kept
from pampa_corpus.grow.web import Page, Web

READ = "read"  # the folder of what was read, beside the lists
# How many files the addresses are spread over: about 1,000 in each for the whole list.
FILES = {"pages": 64, "articles": 1024}
PAUSES_S = (10, 60, 600)  # before an article is asked again
_BUSY = {"http_429", "http_503", "robots_unavailable"}
_PASSING = _BUSY | {"http_500", "http_502", "http_504", "IncompleteRead", "TimeoutError", "URLError"}
_PAGE = dict.fromkeys(Page._fields, pl.String)


def _number(text: str) -> int:
    """A number that is always the same for a text, and spread evenly."""
    return int(sha256_text(text)[:12], 16)


def _drawn(table: pl.DataFrame, places: set[str]) -> pl.DataFrame:
    return table.filter(pl.col("polygon_ids").list.eval(pl.element().is_in(places)).list.any())


def draw(lists: Mapping[str, pl.DataFrame], sample: int) -> dict[str, pl.DataFrame]:
    """The addresses of ``sample`` places of ``lists``, the same ones each time."""
    ids = set(pl.concat([table["polygon_ids"].explode() for table in lists.values()]))
    places = set(sorted(ids, key=_number)[:sample])
    return {name: _drawn(table, places) for name, table in lists.items()}


def _article(web: Web, url: str) -> wiki.ArticlePage:
    """The article at ``url``, asked again later and later while Wikimedia is busy or does not answer.

    A run stops when it stays busy: nothing is kept as missing because of it.
    """
    found = wiki.read_article(web, url)
    for pause in PAUSES_S:
        if found.reason not in _PASSING:
            return found
        time.sleep(pause)
        found = wiki.read_article(web, url)
    if found.reason in _BUSY:
        raise CannotRunError(f"Wikimedia is still busy ({url}).", "Run the same command again later.")
    return found


def _files(urls: pl.Series, files: int) -> dict[int, list[str]]:
    """The addresses of each file, by its number."""
    of_file: dict[int, list[str]] = {}
    for url in urls:
        of_file.setdefault(_number(url) % files, []).append(url)
    return dict(sorted(of_file.items()))


def _read(
    urls: pl.Series,
    out: Path,
    schema: Mapping[str, pl.DataType | type[pl.DataType]],
    read: Callable[[str], tuple[object, ...]],
    end: float,
) -> bool:
    """Read ``urls`` into the files of ``out``, and whether all are read before ``end``."""
    files = _files(urls, FILES[out.name])
    for number, some in counted(files.items(), f"groups of {out.name} read", total=len(files)):
        if time.monotonic() > end:
            return False
        kept(out / f"{number:04d}.parquet", some, schema, read)
    return True


def _lists(folder: Path, sample: int | None) -> dict[str, pl.DataFrame]:
    """The lists of ``folder``, or what ``sample`` of their places name."""
    lists = {name: pl.read_parquet(folder / f"{name}.parquet") for name in FILES}
    return lists if sample is None else draw(lists, sample)


def read(folder: Path, *, sample: int | None, budget_minutes: float) -> bool:
    """Read the lists of ``folder`` into its folder ``READ``, and whether nothing is left.

    With ``sample``, only what that many places name. After ``budget_minutes`` no new file is started.
    """
    lists, out = _lists(folder, sample), folder / READ
    end, web = time.monotonic() + 60 * budget_minutes, Web()
    with ThreadPoolExecutor(len(FILES)) as pool:
        pages = pool.submit(_read, lists["pages"]["url"], out / "pages", _PAGE, web.page, end)
        article = partial(_article, web)
        articles = pool.submit(_read, lists["articles"]["url"], out / "articles", wiki.ARTICLE, article, end)
        done = pages.result() and articles.result()
    say("everything is read" if done else "time is up: run the same command again to go on")
    return done
