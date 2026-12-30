"""English that NLLB invents when the source is not a real sentence: a name, a link, coordinates, a footnote.

It then falls back on a sentence that it learned. The name of a car dealer became "The Commission has not yet
received any comments from interested parties." One translation alone does not show it, but all of them do.
``habits`` finds, over a whole release:

* the English sentences given to several texts of one language that have nothing in common
* the openings (first words) after which the numbers of the source are nearly always gone

``invented`` then marks the translations with one of these, and the English made of a source without any word.
"""

import re
import shutil
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.log import counted

from pampa_corpus.translate import route
from pampa_corpus.translate.numbers import plain

PARTS = 32  # the translations are read this many parts at a time, each with all the uses of its English
PAIR = ["translation_language", "text", "text_en"]

_OPENING_CHARS, _OPENING_WORDS = 90, 4
_TESTED = 10  # texts with a number that an opening needs before it counts
_ALWAYS, _OFTEN = 0.75, 0.3  # share of them that lost it: enough alone, or when this text lost its own too

_USES, _READ = 5, 60  # texts that share an English sentence: how many it takes, and how many are compared
_SAME_LANGUAGE = 8  # of these, how many of one language
_PAIRS = 3  # pairs of texts compared, at least
_ALIKE = 0.25  # the mean share of common trigrams under which they are unrelated

_ENGLISH_WORD = r"[A-Za-z][A-Za-z']+"
_LINK = (
    r"(?i)(?:https?\s?:\s?//|www\s?\.\s?)[^\s<>()\x22]+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|\b(?:[a-z0-9-]+\.)+(?:com|org|net|info|eu|gov|edu|io|wales|cymru|a[te]|b[egr]|c[hnz]|de|dk|e[es]|f[ir]|gr"
    r"|h[ru]|i[st]|jp|kr|l[tv]|n[lo]|p[lt]|r[osu]|s[eik]|tr|u[ak])\b(?:/[^\s<>()\x22]*)?"
)
_LETTERS = r"[\p{L}\p{M}]"
# Scripts where one character can be a word.
_SHORT_WORDS = r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}\p{Thai}\p{Lao}\p{Myanmar}\p{Khmer}]"


@dataclass(frozen=True)
class Habits:
    """What NLLB repeats: whole sentences, and the share of the numbers lost after each opening."""

    sentences: frozenset[str]
    openings: pl.DataFrame  # opening, share


def _opening(english: pl.Expr) -> pl.Expr:
    """The first words of a translation, each number as 0."""
    start = english.str.slice(0, _OPENING_CHARS).str.to_lowercase().str.replace_all(" '", "'", literal=True)
    return (
        start.str.replace_all(r"\d+", "0")
        .str.extract_all(r"[a-z']+|♪|0")
        .list.head(_OPENING_WORDS)
        .list.join(" ")
    )


def lost_numbers(source: str, english: str) -> bool | None:
    """The English has none of the source's numbers of two digits or more. None when it has no such number."""
    numbers = re.findall(r"\d{2,}", plain(source))
    if not numbers:
        return None
    after = plain(english)
    return not any(number.lstrip("0") in after for number in numbers)


def _with_opening(rows: pl.DataFrame) -> pl.DataFrame:
    """``rows`` with the ``opening`` of their English, and whether their numbers are ``lost``."""
    lost = [lost_numbers(*pair) for pair in rows.select("text", "text_en").iter_rows()]
    return rows.with_columns(opening=_opening(pl.col("text_en")), lost=pl.Series(lost, dtype=pl.Boolean))


def _trigrams(text: str) -> set[str]:
    words = f" {' '.join(re.sub(r'[\W\d_]+', ' ', text.lower()).split())} "
    return {words[i : i + 3] for i in range(len(words) - 2)}


def _common(a: set[str], b: set[str]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def unrelated(languages: Iterable[str], texts: Iterable[str]) -> bool:
    """Whether the ``texts`` of each language have little in common: few letters in a row are the same."""
    grouped: dict[str, list[set[str]]] = {}
    for language, text in zip(languages, texts, strict=True):
        grouped.setdefault(language, []).append(_trigrams(text))
    pairs = [_common(a, b) for same in grouped.values() for a, b in combinations(same[:_SAME_LANGUAGE], 2)]
    return len(pairs) >= _PAIRS and sum(pairs) / len(pairs) < _ALIKE


def _repeated(pairs: pl.DataFrame) -> list[str]:
    """The English sentences of ``pairs`` that several unrelated texts share."""
    shared = (
        pairs.filter(pl.col("text_en").str.count_matches(_ENGLISH_WORD) >= _USES)
        .sort(PAIR)
        .group_by("text_en", maintain_order=True)
        .agg(pl.len(), pl.col("translation_language", "text").head(_READ))
        .filter(pl.col("len") >= _USES)
    )
    columns = shared.select("text_en", "translation_language", "text").iter_rows()
    return [english for english, languages, texts in columns if unrelated(languages, texts)]


def _split(file: Path, scratch: Path) -> None:
    """Write the distinct translations of a data file, in ``PARTS`` parts by their English."""
    rows = pl.scan_parquet(file).filter(translation=route.NLLB).select(PAIR).unique().collect()
    parts = rows.with_columns(part=pl.col("text_en").hash(seed=0) % PARTS).partition_by("part", as_dict=True)
    for (part,), found in parts.items():
        parquet.save(scratch / str(part) / f"{'-'.join(file.parts[-3:])}", found.drop("part"))


def _count(folder: Path) -> tuple[list[str], pl.DataFrame]:
    """The repeated sentences of a part, and how many texts of each opening have numbers, and lost them."""
    pairs = pl.scan_parquet(folder / "*.parquet").unique().collect()
    tested = _with_opening(pairs).filter(pl.col("lost").is_not_null())
    return _repeated(pairs), tested.group_by("opening").agg(tested=pl.len(), lost=pl.col("lost").sum())


def _openings(counts: Iterable[pl.DataFrame]) -> pl.DataFrame:
    """The openings after which the numbers are often gone, with the share of texts that lost them."""
    long = (pl.col("opening").str.count_matches(" ") > 1) | pl.col("opening").str.contains("♪", literal=True)
    return (
        pl.concat(counts)
        .group_by("opening")
        .agg(pl.col("tested", "lost").sum())
        .filter(long, pl.col("tested") >= _TESTED)
        .select("opening", share=pl.col("lost") / pl.col("tested"))
        .filter(pl.col("share") >= _OFTEN)
        .sort("opening")
    )


def habits(files: list[Path], scratch: Path, workers: int) -> Habits:
    """What NLLB repeats in the translations of ``files``, the whole ``data/`` of a release.

    ``scratch`` holds the distinct translations meanwhile. A part of the release would show fewer habits.
    """
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        split = pool.map(partial(_split, scratch=scratch), files)
        list(counted(split, "files split by their English", total=len(files)))
        folders = sorted(scratch.iterdir())
        found = list(counted(pool.map(_count, folders), "parts searched for habits", total=len(folders)))
    for folder in folders:
        shutil.rmtree(folder)
    return Habits(
        frozenset(text for texts, _ in found for text in texts), _openings(count for _, count in found)
    )


def _made_of_nothing() -> pl.Expr:
    """English words from a source that is only a link, or has no word at all, such as coordinates."""
    source, english = (pl.col(name).str.replace_all(_LINK, " ") for name in ("text", "text_en"))
    words = english.str.count_matches(_ENGLISH_WORD)
    link = (source != pl.col("text")) & ~source.str.contains(_LETTERS + "{2}") & (words > 1)
    return link | (~source.str.contains(f"{_LETTERS}{{3}}|{_SHORT_WORDS}") & (words > 2))  # noqa: PLR2004  (a phrase)


def invented(rows: pl.DataFrame, known: Habits) -> pl.Series:
    """Whether the English of each of ``rows`` (``PAIR``) has nothing to do with its source."""
    lost, share = pl.col("lost"), pl.col("share")
    opening = (lost.fill_null(True) & (share >= _ALWAYS)) | (lost & (share >= _OFTEN))
    repeated = pl.col("text_en").is_in(known.sentences)
    joined = _with_opening(rows).join(known.openings, on="opening", how="left", maintain_order="left")
    return joined.select(invented=_made_of_nothing() | repeated | opening.fill_null(False))["invented"]
