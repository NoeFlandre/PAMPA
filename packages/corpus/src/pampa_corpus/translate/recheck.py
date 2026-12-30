"""Look again at the translations of a whole release, for those that read well and say something else.

The checks of the GPU jobs (``checks``) see one output at a time and only its form. These run on ``data/``
once every row has its translation, and add their names to ``translation_flags``. ``text_en`` and the other
flags stay as they are.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from pampa_common.log import counted

from pampa_corpus.build.rewrite import write_columns
from pampa_corpus.translate import facts, route
from pampa_corpus.translate.invented import PAIR, Habits, habits, invented

INVENTED = "invented"
ADDED = (INVENTED, *facts.NAMES)
_COLUMN = "translation_flags"


def _names(rows: pl.DataFrame, known: Habits) -> pl.Series:
    """The names of the checks that each of ``rows`` (``PAIR``) fails. An invented one has only that name."""
    made_up = invented(rows, known)
    pairs = rows.select("text", "text_en", "translation_language").iter_rows()
    names = [[INVENTED] if new else facts.failed(*pair) for new, pair in zip(made_up, pairs, strict=True)]
    return pl.Series(names, dtype=pl.List(pl.String))


def checked(rows: pl.DataFrame, known: Habits) -> pl.Series:
    """The flags of ``rows``: those of the GPU jobs, then those of these checks, made again."""
    numbered = rows.with_row_index("row")
    todo = numbered.filter(translation=route.NLLB)
    new = todo.select("row", new=_names(todo.select(PAIR), known))
    kept = pl.col(_COLUMN).list.eval(pl.element().filter(~pl.element().is_in(ADDED)))
    joined = numbered.join(new, on="row", how="left", maintain_order="left")
    flags = pl.when(pl.col("new").is_null()).then(_COLUMN).otherwise(pl.concat_list(kept, "new"))
    return joined.select(flags.alias(_COLUMN))[_COLUMN]


def _check_file(path: Path, known: Habits) -> bool:
    """Write the flags of the data file at ``path``. False when they are there already."""
    old = pq.read_table(path)
    rows = pl.DataFrame(old.select([*PAIR, "translation", _COLUMN]))
    flags = checked(rows, known)
    if flags.equals(rows[_COLUMN]):
        return False
    write_columns(path, old, {_COLUMN: flags})
    return True


def check(files: list[Path], scratch: Path, workers: int) -> int:
    """Flag the translations of ``files``, the whole ``data/`` of a release: how many files changed."""
    known = habits(files, scratch, workers)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        done = pool.map(partial(_check_file, known=known), files)
        return sum(counted(done, "files checked", total=len(files)))
