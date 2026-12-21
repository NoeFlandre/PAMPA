"""The five test sets, read from the Hub at pinned revisions into one table of segments.

A segment is one source sentence and its English reference: ``benchmark``, ``corpus_lang``, ``bench_lang``
(the language's code in the test set), ``segment_id`` (its place in the test set), ``source`` and
``reference``. The pairing functions are pure, and ``download`` fetches each test set's files once.
"""

import csv
import json
from collections.abc import Callable
from pathlib import Path

import polars as pl

from pampa_corpus import hub
from pampa_corpus.translation_benchmark.config import TESTSETS, read_languages

SEGMENT = dict.fromkeys(
    ("benchmark", "corpus_lang", "bench_lang", "segment_id", "source", "reference"), pl.String
)
# The repositories at the commits the published runs read (November 2026).
REPOS = {
    "flores_plus_devtest": ("openlanguagedata/flores_plus", "1147e2dc59f37fbb5c22fd8478770de02cd399f9"),
    "ntrex_128": ("davidstap/NTREX", "fd20d54141b6da952d5c68a2989472892489da0f"),
    "tatoeba_xen": ("Helsinki-NLP/tatoeba_mt", "f337793bd1dbb50077995b8df53e16bc58451f33"),
    "wmt22_xen": ("haoranxu/WMT22-Test", "07fcdcd4e89a57c5ceb60394e99a578ce36c2794"),
    "wmt23_xen": ("haoranxu/WMT23-Test", "19c6f6f18f37bc2bd58306a2b20c93bcbaa4e75a"),
}
FLORES_ENGLISH, NTREX_ENGLISH, TATOEBA_ENGLISH, WMT_ENGLISH = "eng_Latn", "eng_Latn", "eng", "en"


def _segments(
    benchmark: str, corpus_lang: str, bench_lang: str, pairs: list[tuple[str, str, str]]
) -> pl.DataFrame:
    rows = [(benchmark, corpus_lang, bench_lang, *pair) for pair in pairs]
    return pl.DataFrame(rows, schema=SEGMENT, orient="row")


def pair_flores(source_lines: list[str], reference_lines: list[str]) -> list[tuple[str, str, str]]:
    """FLORES+ devtest: JSON lines with ``id`` and ``text``, paired on ``id``, without empty sources."""
    source = {str(r["id"]): r["text"] for r in map(json.loads, source_lines) if r["text"]}
    reference = {str(r["id"]): r["text"] for r in map(json.loads, reference_lines)}
    return [(i, source[i], reference[i]) for i in sorted(source.keys() & reference.keys(), key=int)]


def pair_lines(source_lines: list[str], reference_lines: list[str]) -> list[tuple[str, str, str]]:
    """NTREX-128: one sentence per line, the same line in every language (a length mismatch raises)."""
    return [(str(i), s, r) for i, (s, r) in enumerate(zip(source_lines, reference_lines, strict=True))]


def pair_tatoeba(lines: list[str]) -> list[tuple[str, str, str]]:
    """Tatoeba: a TSV of either direction, turned so that English is the reference, without one-sided pairs.

    A segment keeps its row's place in the file, the rows left out included.
    """
    pairs: list[tuple[str, str, str]] = []
    for i, row in enumerate(csv.DictReader(lines, delimiter="\t")):
        english_first = row["sourceLang"] == TATOEBA_ENGLISH
        source, reference = (
            (row["targetString"], row["sourceString"])
            if english_first
            else (row["sourceString"], row["targetString"])
        )
        if source and reference:
            pairs.append((str(i), source, reference))
    return pairs


def pair_wmt(rows: list[dict[str, dict[str, str]]], bench_lang: str) -> list[tuple[str, str, str]]:
    """WMT: rows shaped ``{"xx-en": {"xx": source, "en": reference}}``."""
    config = f"{bench_lang}-{WMT_ENGLISH}"
    return [(str(i), row[config][bench_lang], row[config][WMT_ENGLISH]) for i, row in enumerate(rows)]


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _flores(folder: Path, code: str) -> list[tuple[str, str, str]]:
    devtest = folder / "devtest"
    return pair_flores(_lines(devtest / f"{code}.jsonl"), _lines(devtest / f"{FLORES_ENGLISH}.jsonl"))


def _ntrex(folder: Path, code: str) -> list[tuple[str, str, str]]:
    def text(language: str) -> list[str]:
        return _lines(next((folder / "data" / language).glob("*.txt")))

    return pair_lines(text(code), text(NTREX_ENGLISH))


def _tatoeba(folder: Path, code: str) -> list[tuple[str, str, str]]:
    test = folder / "data" / "test"
    for pair in (f"{code}-{TATOEBA_ENGLISH}", f"{TATOEBA_ENGLISH}-{code}"):
        if (path := test / f"tatoeba-test.{pair}.tsv").exists():
            return pair_tatoeba(_lines(path))
    raise FileNotFoundError(f"no Tatoeba test file pairs {code} with English")


def _wmt(folder: Path, code: str) -> list[tuple[str, str, str]]:
    return pair_wmt(pl.read_parquet(folder / f"{code}-{WMT_ENGLISH}" / "*.parquet").to_dicts(), code)


READERS: dict[str, Callable[[Path, str], list[tuple[str, str, str]]]] = {
    "flores_plus_devtest": _flores,
    "ntrex_128": _ntrex,
    "tatoeba_xen": _tatoeba,
    "wmt22_xen": _wmt,
    "wmt23_xen": _wmt,
}


# Each test set's files for a language code ``c``, and the English codes whose files pair with them.
FILES = {
    "flores_plus_devtest": ("devtest/{c}.jsonl",),
    "ntrex_128": ("data/{c}/*",),
    "tatoeba_xen": ("data/test/tatoeba-test.{c}-eng.tsv", "data/test/tatoeba-test.eng-{c}.tsv"),
    "wmt22_xen": (f"{{c}}-{WMT_ENGLISH}/*",),
    "wmt23_xen": (f"{{c}}-{WMT_ENGLISH}/*",),
}
ENGLISH = {"flores_plus_devtest": [FLORES_ENGLISH], "ntrex_128": [NTREX_ENGLISH]}


def patterns(benchmark: str, codes: list[str]) -> list[str]:
    """The files of ``benchmark`` that hold ``codes`` and English."""
    return [f.format(c=c) for c in [*codes, *ENGLISH.get(benchmark, [])] for f in FILES[benchmark]]


def download(folder: Path) -> None:
    """Download the files of each test set the corpus languages need, once, into ``folder/<benchmark>``."""
    languages = read_languages()
    for benchmark in TESTSETS:
        codes = languages[benchmark].drop_nulls().to_list()
        repo, revision = REPOS[benchmark]
        hub.snapshot(repo, hub.Revision(revision), folder / benchmark, patterns(benchmark, codes))


def segments(folder: Path) -> pl.DataFrame:
    """Every segment of every test set in every corpus language, from the files ``download`` fetched."""
    parts = []
    for row in read_languages().iter_rows(named=True):
        for benchmark in TESTSETS:
            if code := row[benchmark]:
                pairs = READERS[benchmark](folder / benchmark, code)
                parts.append(_segments(benchmark, row["corpus_lang"], code, pairs))
    return pl.concat(parts)
