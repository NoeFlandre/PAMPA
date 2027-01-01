"""Count the errors that the texts of a release are known to have, and refuse a release where one jumps.

The other checks of ``crosscheck`` compare tables. They let through a web page about online gambling or an
English sentence that NLLB invented, because such a row agrees with every table. Rules find these errors
(``grow.foreign``, ``issues``, ``translate.recheck``), and two columns mark them: ``text_issue`` and
``translation_flags``. This module reads ``data/`` again with the same rules:

* ``unmarked`` finds the sentences that the rules mark and the columns do not, as when new texts came and the
  commands that mark them did not run.
* ``jumps`` compares the share of each error with the one of the last release that was looked at
  (``ACCEPTED``).

An error that no rule knows stays unseen.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import polars as pl
from pampa_common.log import counted

from pampa_corpus.grow.foreign import foreign, likely
from pampa_corpus.issues import COLUMN, EDIT_FOOTER
from pampa_corpus.label import attach
from pampa_corpus.translate import facts, route
from pampa_corpus.translate.recheck import INVENTED

PAGES = "web pages"  # the one group of ``SIZES`` that counts pages and not sentences
NOT_MARKED = ", not marked"
# The sentences of each source, or the web pages, and how many have each error. Counted on v5.4 with the
# marks that v5.5 adds. Raise a number only in a pull request that says why the new errors are acceptable.
SIZES = {
    "osm_description": 1_041_913,
    "website": 38_216_091,
    "wikipedia": 59_324_231,
    "wikivoyage": 1_304_851,
    PAGES: 1_068_089,
}
ACCEPTED = {
    "osm_description": {
        "empty": 67,
        "invented": 50_060,
        "length_ratio_outlier": 46_122,
        "number_changed": 301,
        "repetition_loop": 452,
        "truncated": 667,
        "unit_changed": 83,
        "untranslated_copy": 23_483,
        "wrong_language": 73_017,
    },
    PAGES: {
        f"squatted{NOT_MARKED}": 49,
        f"visitor_check{NOT_MARKED}": 100,
    },
    "website": {
        "direction_changed": 86,
        "domain_notice": 36_308,
        "empty": 279,
        "gambling": 850_018,
        "hosting_notice": 12_403,
        "input_truncated": 464,
        "invented": 1_569_247,
        "length_ratio_outlier": 1_613_474,
        "number_changed": 28_737,
        "repetition_loop": 26_871,
        "spam": 11_382,
        "takeover": 51_852,
        "truncated": 38_099,
        "unit_changed": 19_475,
        "untranslated_copy": 367_614,
        "wrong_language": 1_989_878,
    },
    "wikipedia": {
        "direction_changed": 619,
        "edit_footer": 53_332,
        "empty": 3_994,
        "input_truncated": 3_537,
        "invented": 2_460_020,
        "length_ratio_outlier": 3_595_601,
        "number_changed": 429_189,
        "repetition_loop": 226_730,
        "truncated": 361_834,
        "unit_changed": 73_641,
        "untranslated_copy": 657_047,
        "wrong_language": 3_046_343,
    },
    "wikivoyage": {
        "direction_changed": 5,
        "edit_footer": 725,
        "empty": 518,
        "input_truncated": 11,
        "invented": 62_031,
        "length_ratio_outlier": 49_834,
        "number_changed": 4_331,
        "repetition_loop": 1_894,
        "truncated": 4_167,
        "unit_changed": 434,
        "untranslated_copy": 5_508,
        "wrong_language": 46_211,
    },
}
TIMES, MORE = 1.1, 20  # an error jumps when it is more common than accepted by a tenth, and by 20 rows
SAMPLE = "0"  # the translations checked again: those whose ``id`` starts with it, one in 16
WORKERS = 4
_FLAGS = "translation_flags"


def _sentence_errors(rows: pl.LazyFrame) -> pl.DataFrame:
    """The marks of the sentences of each source, with how many have them and one of their ids."""
    marks = pl.concat(
        [
            rows.select("source", "id", error=_FLAGS).explode("error"),
            rows.select("source", "id", error=COLUMN),
        ]
    )
    found = (
        marks.drop_nulls("error").group_by("source", "error").agg(found=pl.len(), example=pl.col("id").min())
    )
    sizes = rows.group_by("source").agg(of=pl.len())
    counts = found.join(sizes, on="source").rename({"source": "where"})
    return counts.select("where", "error", "found", "of", "example").collect(engine="streaming")


def _foreign_pages(file: Path) -> pl.DataFrame:
    """The web pages of a data file that are someone else's and that no ``text_issue`` marks."""
    rows = pl.scan_parquet(file).filter(pl.col("source") == "website", pl.col(COLUMN).is_null())
    pages = rows.group_by("url", maintain_order=True).agg(pl.col("text").str.join("\n"))
    found = pages.filter(likely(pl.col("text"))).collect()
    why = pl.col("text").map_elements(foreign, return_dtype=pl.String)
    return found.select("url", error=why + NOT_MARKED).drop_nulls("error")


def _page_errors(files: list[Path], rows: pl.LazyFrame) -> pl.DataFrame:
    """The same as ``_sentence_errors``, for the web pages that nothing marks."""
    read = counted(map(_foreign_pages, files), "files searched for pages of someone else", total=len(files))
    size = rows.filter(pl.col("source") == "website").select(pl.col("url").n_unique())
    return (
        pl.concat(read)
        .unique("url")
        .group_by("error")
        .agg(found=pl.len(), example=pl.col("url").min())
        .select(
            pl.lit(PAGES).alias("where"),
            "error",
            "found",
            pl.lit(size.collect(engine="streaming").item(), pl.get_index_type()).alias("of"),
            "example",
        )
    )


def counts(root: Path) -> pl.DataFrame:
    """Each known error of the release in ``root``, how many are ``found`` ``of`` how many, and an example."""
    files = attach.data_files(root)
    rows = pl.scan_parquet(files)
    return pl.concat([_sentence_errors(rows), _page_errors(files, rows)]).sort("where", "error")


def _accepted() -> pl.DataFrame:
    """The share of each error of ``ACCEPTED``."""
    shares = [
        (where, error, found / SIZES[where])
        for where, errors in ACCEPTED.items()
        for error, found in errors.items()
    ]
    return pl.DataFrame(
        shares, schema={"where": pl.String, "error": pl.String, "share": pl.Float64}, orient="row"
    )


def jumps(root: Path) -> pl.DataFrame:
    """The errors that are clearly more common than accepted, with how many were ``allowed``."""
    allowed = (pl.col("share").fill_null(0) * pl.col("of") * TIMES + MORE).round().cast(pl.Int64)
    found = counts(root).join(_accepted(), on=["where", "error"], how="left", maintain_order="left")
    wrong = found.with_columns(allowed=allowed).filter(pl.col("found") > pl.col("allowed"))
    return wrong.select("where", "error", "found", "of", "allowed", "example")


def _wrong_marks(file: Path) -> pl.DataFrame:
    """The sentences of a data file whose marks are not those that the rules give today."""
    rows = pl.scan_parquet(file)
    footers = rows.filter(
        pl.col("source").str.starts_with("wiki"),
        pl.col(COLUMN).is_null(),
        pl.col("text").str.strip_chars().str.contains(EDIT_FOOTER),
    )
    translated = rows.filter(
        pl.col("translation") == route.NLLB,
        pl.col("id").str.starts_with(SAMPLE),
        ~pl.col(_FLAGS).list.contains(INVENTED),
    )
    columns = ["id", "text", "text_en", "translation_language"]
    marked = pl.col(_FLAGS).list.eval(pl.element().filter(pl.element().is_in(facts.NAMES)))
    sample = translated.select(*columns, marked=marked).collect()
    said = [facts.failed(*pair) for pair in sample.select(columns[1:]).iter_rows()]
    checked = sample.with_columns(rules_say=pl.Series(said, dtype=pl.List(pl.String)))
    wrong = checked.filter(pl.col("marked").list.sort() != pl.col("rules_say").list.sort())
    none = pl.lit([], pl.List(pl.String))
    missing = footers.select(*columns, marked=none, rules_say=pl.lit(["edit_footer"])).collect()
    return pl.concat([missing, wrong])


def unmarked(root: Path) -> pl.DataFrame:
    """The sentences whose marks are not those that the rules give today, in a sample of the translations.

    What to do is to run ``check-translations`` and ``text-issues`` again. ``invented`` is not checked: it
    depends on all the translations, and the same command writes it.
    """
    files = attach.data_files(root)
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        return pl.concat(
            counted(pool.map(_wrong_marks, files), "files whose marks are checked", total=len(files))
        )
