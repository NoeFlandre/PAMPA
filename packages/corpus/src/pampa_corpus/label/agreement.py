"""How the two labelling rounds' decisions compare: the counts the card and ``labels/agreement.json`` give.

Each round's ``decisions.parquet`` holds one ``decision`` per sentence id: ``yes``, ``no`` or ``failed``,
with the ``failure`` reason (null for a sentence the round never labelled, such as the ones v4.0 added or
edited after the LFM2.5 round). ``agree`` counts the sentences both rounds decided the same way.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import polars as pl

DECIDED = ("yes", "no")
# The join runs on one part of the ids at a time: 100 million ids at once do not fit in 16 GB.
PARTS = 16
PATH = "labels/agreement.json"
# The keys of that file, in its order.
JSON_KEYS = ("rows", "both_decided", "agree", "disagree", "lfm_failed", "gemma_failed")


@dataclass(frozen=True)
class Agreement:
    """Sentence counts of the LFM2.5 (``lfm``) and Gemma (``gemma``) rounds."""

    rows: int
    lfm_yes: int
    gemma_yes: int
    lfm_failed: int
    lfm_unlabelled: int  # failed without a reason: never labelled by the round
    gemma_failed: int
    both_decided: int
    agree: int

    @property
    def disagree(self) -> int:
        """Sentences both rounds decided, differently."""
        return self.both_decided - self.agree

    def json(self) -> str:
        """``labels/agreement.json``: the counts it has always held."""
        values = asdict(self) | {"disagree": self.disagree}
        return json.dumps({key: values[key] for key in JSON_KEYS}, indent=2) + "\n"


def agreement(lfm: pl.LazyFrame, gemma: pl.LazyFrame, parts: int = PARTS) -> Agreement:
    """The counts of the two rounds' decisions (``id``, ``decision``, ``failure``), joined on ``id``.

    The ids are split into ``parts`` by hash, and each part joined on its own.
    """
    counts = [_counts(lfm, gemma, pl.col("id").hash(seed=0) % parts == part) for part in range(parts)]
    return Agreement(**{name: sum(part[name] for part in counts) for name in counts[0]})


def _counts(lfm: pl.LazyFrame, gemma: pl.LazyFrame, part: pl.Expr) -> dict[str, int]:
    """The counts of the sentences whose id is in ``part``."""
    both = (
        lfm.filter(part)
        .select("id", lfm="decision", lfm_failure="failure")
        .join(gemma.filter(part).select("id", gemma="decision"), on="id", how="full", coalesce=True)
    )
    lfm_decided, gemma_decided = pl.col("lfm").is_in(DECIDED), pl.col("gemma").is_in(DECIDED)
    counts = both.select(
        rows=pl.len(),
        lfm_yes=(pl.col("lfm") == "yes").sum(),
        gemma_yes=(pl.col("gemma") == "yes").sum(),
        lfm_failed=(pl.col("lfm") == "failed").sum(),
        lfm_unlabelled=((pl.col("lfm") == "failed") & pl.col("lfm_failure").is_null()).sum(),
        gemma_failed=(pl.col("gemma") == "failed").sum(),
        both_decided=(lfm_decided & gemma_decided).sum(),
        agree=(lfm_decided & gemma_decided & (pl.col("lfm") == pl.col("gemma"))).sum(),
    ).collect(engine="streaming")
    return {name: int(value) for name, value in counts.row(0, named=True).items()}


def read(release: Path, lfm_folder: str, gemma_folder: str) -> Agreement:
    """The agreement of the two rounds' ``decisions.parquet`` in ``release``."""
    return agreement(
        pl.scan_parquet(release / lfm_folder / "decisions.parquet"),
        pl.scan_parquet(release / gemma_folder / "decisions.parquet"),
    )
