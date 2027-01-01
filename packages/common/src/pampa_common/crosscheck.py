"""Check that the tables of a published dataset agree with each other, and with its card.

The data contracts of each package look at one table at a time, before it is uploaded. A ``Check`` looks
across tables, on a local copy of a whole release: its ``promise`` says in words what must hold, and
``broken`` finds the rows for which it does not. ``crosscheck`` downloads a release and reports every check of
it, with a few of the rows at fault.
Needs the ``tools`` extra.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import polars.selectors as cs

from pampa_common.log import say, stage

EXAMPLES = 3  # rows at fault shown per failed check
CLOSE = 1e-7  # two numbers this near are equal: relative above 1, else absolute
DIGITS = 9  # significant digits compared first, finer than CLOSE
PARTS = 16  # the keys of two tables are compared one part at a time, to keep the memory low


@dataclass(frozen=True)
class Check:
    """One promise about a release: the files it reads, and the rows that break it (none when it holds).

    ``reads`` are patterns under the release's folder. With no file for one of them, the check is skipped.
    """

    promise: str
    reads: tuple[str, ...]
    broken: Callable[[Path], pl.DataFrame]


def differences(
    here: pl.LazyFrame, there: pl.LazyFrame, *, on: str | list[str], subset: bool = False
) -> pl.DataFrame:
    """The keys ``on`` for which two tables disagree, with both values of every column they share.

    ``found`` says how: the key is only ``here`` or only ``there``, it is ``repeated`` in a table, or it is in
    ``both`` with different values. With ``subset``, ``there`` may hold keys that ``here`` lacks. Two tables
    of 100 million rows fit in 16 GB: their hashes are compared first, and only the rows that differ are read.
    """
    keys = [on] if isinstance(on, str) else on
    shared = _shared(here, there, keys)
    odd = _odd_keys(*(_hashes(table, keys, shared) for table in (here, there)), subset=subset)
    mine = pl.struct(keys).hash().is_in(odd.implode())
    ours = here.select(*keys, *shared, _here=True).filter(mine)
    theirs = there.select(*keys, pl.col(shared).name.suffix("_there"), _there=True).filter(mine)
    joined = ours.join(theirs, on=keys, how="left" if subset else "full", coalesce=True)
    rows = joined.collect(engine="streaming").with_columns(found=_found(keys, shared))
    wrong = rows.filter(pl.col("found").is_not_null()).drop("_here", "_there")
    return wrong.sort(pl.all()).unique(keys, keep="first", maintain_order=True)  # the same row at each run


def _differs(name: str, dtype: pl.DataType) -> pl.Expr:
    """Whether a row of ``differences`` has two values of ``name`` (numbers: more than ``CLOSE`` apart)."""
    here, there = pl.col(name), pl.col(f"{name}_there")
    if not dtype.is_float():
        return here.ne_missing(there)
    apart = (here - there).abs() > CLOSE * pl.max_horizontal(1.0, there.abs())
    return apart.fill_null(here.is_null() != there.is_null())


def changed(rebuilt: pl.LazyFrame, published: pl.LazyFrame, on: str | list[str]) -> pl.DataFrame:
    """The keys ``on`` that only one table has, or whose rows differ, with the ``columns`` that differ.

    The last digits of a number depend on the computer, so they are not a difference (``CLOSE``).
    """
    rounded = cs.float().round_sig_figs(DIGITS)
    rows = differences(rebuilt.with_columns(rounded), published.with_columns(rounded), on=on)
    shared = {name: dtype for name, dtype in rows.schema.items() if f"{name}_there" in rows.columns}
    names = [pl.when(_differs(name, dtype)).then(pl.lit(name)) for name, dtype in shared.items()]
    found = pl.col("found").replace({"here": "only rebuilt", "there": "only published", "both": "different"})
    return (
        rows.select(on, found=found, columns=pl.concat_list(names).list.drop_nulls())
        .filter((pl.col("found") != "different") | (pl.col("columns").list.len() > 0))
        .with_columns(columns=pl.when(pl.col("found") == "different").then("columns"))
        .sort(on)
    )


def _shared(here: pl.LazyFrame, there: pl.LazyFrame, keys: list[str]) -> list[str]:
    """The columns of ``here``, other than the keys, that ``there`` has too."""
    names = set(there.collect_schema().names()).difference(keys)
    return [name for name in here.collect_schema().names() if name in names]


def _found(keys: list[str], shared: list[str]) -> pl.Expr:
    """How the two sides of a joined row disagree (see ``differences``), null when they do not."""
    differs = pl.any_horizontal(False, *(pl.col(n).ne_missing(pl.col(f"{n}_there")) for n in shared))
    return (
        pl.when(pl.struct(keys).is_duplicated())
        .then(pl.lit("repeated"))
        .when(pl.col("_there").is_null())
        .then(pl.lit("here"))
        .when(pl.col("_here").is_null())
        .then(pl.lit("there"))
        .when(differs)
        .then(pl.lit("both"))
    )


def _hashes(table: pl.LazyFrame, keys: list[str], shared: list[str]) -> pl.DataFrame:
    """The hash of each row's key, and of its whole content."""
    columns = [*keys, *shared]
    hashes = table.select(key=pl.struct(keys).hash(), row=pl.struct(columns).hash())
    return hashes.collect(engine="streaming")


def _odd_keys(here: pl.DataFrame, there: pl.DataFrame, *, subset: bool) -> pl.Series:
    """The hashes of the keys that are repeated in a table, or whose row is not the same in both."""
    parts = [
        _odd_part(*(table.filter(pl.col("key") % PARTS == part) for table in (here, there)), subset=subset)
        for part in range(PARTS)
    ]
    return pl.concat(parts).unique()


def _odd_part(ours: pl.DataFrame, theirs: pl.DataFrame, *, subset: bool) -> pl.Series:
    odd = [
        ours.join(theirs, on="row", how="anti"),
        ours.filter(ours["key"].is_duplicated()),
        theirs.filter(theirs["key"].is_duplicated()),
    ]
    if not subset:
        odd.append(theirs.join(ours, on="row", how="anti"))
    return pl.concat(odd)["key"]


def unsaid(card: str, given: str) -> pl.DataFrame:
    """The lines of ``given``, computed from the data, that ``card`` does not hold (however it wraps them)."""
    text = " ".join(card.split())
    lines = [line for line in given.splitlines() if " ".join(line.split()) not in text]
    return pl.DataFrame({"the data gives": lines}, schema={"the data gives": pl.String})


def crosscheck(
    folder: Path, checks: Sequence[Check], download: Callable[[list[str]], object], *, embeddings: bool
) -> None:
    """Get the files that ``checks`` read into ``folder``, and run them. Exits with status 1 if one fails.

    ``download`` gets the files that match a list of patterns. The embeddings are tens of gigabytes: without
    ``embeddings`` they are not downloaded, and their checks are skipped.
    """
    download(_files(checks, embeddings=embeddings))
    if run(folder, checks):
        raise SystemExit(1)


def _files(checks: Sequence[Check], *, embeddings: bool) -> list[str]:
    patterns = set[str]().union(*(check.reads for check in checks))
    return sorted(pattern for pattern in patterns if embeddings or "embeddings" not in pattern)


def run(folder: Path, checks: Iterable[Check]) -> int:
    """Report every check of the release in ``folder``; return how many failed."""
    ends = Counter(_report(folder, check) for check in checks)
    say(f"{ends['held']} held, {ends['failed']} failed, {ends['skipped']} skipped")
    return ends["failed"]


def _report(folder: Path, check: Check) -> str:
    """Run one check, and say and return how it ended: ``held``, ``failed`` or ``skipped``."""
    if absent := _absent(folder, check.reads):
        say(f"SKIPPED: {check.promise}: {', '.join(absent)} is not in the folder")
        return "skipped"
    with stage(check.promise):
        rows = check.broken(folder)
    if rows.is_empty():
        say(f"ok: {check.promise}")
        return "held"
    say(f"FAILED: {check.promise}: {rows.height:,} rows")
    for row in rows.head(EXAMPLES).iter_rows(named=True):
        say(f"  {row}")
    return "failed"


def _absent(folder: Path, patterns: Iterable[str]) -> list[str]:
    return [pattern for pattern in patterns if not any(folder.glob(pattern))]
