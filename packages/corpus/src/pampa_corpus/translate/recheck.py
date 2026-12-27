"""Check again, with GlotLID v3, that each NLLB translation of the release is English.

``wrong_language`` in ``translation_flags`` is the one check that depends on the language identifier
(``checks.with_language``). Until v4.0, GlotLID was the repo's ``model.bin``: v3, then v4 from 2026-12-10,
so v4.0's new and edited rows were checked with v4. ``recheck_all`` runs v3 (``models.GlotLid``) on every
NLLB translation of ``data/`` on ``main``, rewrites the ``translation_flags`` of the files whose flags change
and commits them to a new pull request of the dataset. The other columns and files stay as they are.
"""

import json
import operator
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common.log import counted, say

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.translate import checks, models, route
from pampa_corpus.translate.fill import write_columns

TITLE = "Check the translations' language with GlotLID v3, as the corpus's languages"
COUNTS = ("nllb", "wrong_before", "wrong_after", "changed", "files")
Identify = Callable[[list[str]], list[str]]


def recheck_file(path: Path, identify: Identify) -> dict[str, int]:
    """Set ``wrong_language`` again in the data file at ``path``, rewritten only if a row changes."""
    old = pq.read_table(path)
    frame = pl.DataFrame(old).with_row_index("row")
    nllb = frame.filter(pl.col("translation") == route.NLLB)
    texts = nllb["text_en"].fill_null("").to_list()
    flags = [f or [] for f in nllb["translation_flags"].to_list()]
    new = list(map(checks.with_language, flags, texts, identify(texts)))
    changed = sum(map(operator.ne, flags, new))
    if changed:
        _write(path, old, frame["translation_flags"].to_list(), dict(zip(nllb["row"], new, strict=True)))
    return {
        "nllb": nllb.height,
        "wrong_before": _wrong(flags),
        "wrong_after": _wrong(new),
        "changed": changed,
        "files": int(changed > 0),
    }


def _wrong(flags: list[list[str]]) -> int:
    return sum("wrong_language" in f for f in flags)


def _write(path: Path, old: pa.Table, column: list[list[str] | None], rows: dict[int, list[str]]) -> None:
    """Write ``old`` back to ``path`` with ``translation_flags`` set to ``rows`` at their indices."""
    column = [rows.get(i, value) for i, value in enumerate(column)]
    write_columns(path, old, {"translation_flags": pl.Series(column, dtype=pl.List(pl.String))})


def totals(counts: Iterable[dict[str, int]]) -> dict[str, int]:
    """The counts of every file, added up."""
    total = dict.fromkeys(COUNTS, 0)
    for one in counts:
        for name in COUNTS:
            total[name] += one[name]
    return total


_LID: models.GlotLid | None = None


def _load() -> None:
    global _LID  # noqa: PLW0603  one GlotLID per worker process, loaded by the pool's initializer
    _LID = models.GlotLid()


def _recheck_in_process(path: Path) -> dict[str, int]:
    if _LID is None:
        raise RuntimeError("the worker process was started without _load")
    return recheck_file(path, _LID.labels)


def recheck_all(scratch: Path, workers: int) -> str:
    """Recheck every data file of ``main``; commit the rewritten ones to a new PR and return its URL."""
    rev = hub.revision(REPO)
    hub.snapshot(REPO, rev, scratch, ["data/*"])
    paths = sorted(scratch.glob("data/*/*/*.parquet"))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_load) as pool:
        counts = list(counted(pool.map(_recheck_in_process, paths), "files checked", total=len(paths)))
    total = totals(counts)
    say(json.dumps(total))
    changed = {
        p.relative_to(scratch).as_posix(): p for p, c in zip(paths, counts, strict=True) if c["changed"]
    }
    if not changed:
        return "no flag changed: nothing to commit"
    pr = hub.open_pull_request(REPO, TITLE)
    hub.add_to_pr(REPO, pr, changed, TITLE)
    return f"https://huggingface.co/datasets/{REPO}/discussions/{pr}"
