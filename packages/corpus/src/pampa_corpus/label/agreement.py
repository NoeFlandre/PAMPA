"""How the two labelling rounds' decisions compare: the counts the card and ``labels/agreement.json`` give.

Each sentence of ``data/`` has the decision of each round beside it: ``yes``, ``no`` or ``failed``.
``agree`` counts the sentences both rounds decided the same way.
"""

import json
from dataclasses import asdict, dataclass

import polars as pl

from pampa_corpus.label import attach

DECIDED = ("yes", "no")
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


def agreement(rows: pl.LazyFrame) -> Agreement:
    """The counts of the two rounds' decisions, from their columns (``attach.COLUMNS``) in ``rows``."""
    lfm, gemma = (pl.col(attach.COLUMNS[name]) for name in (attach.CURRENT, attach.GEMMA))
    decided = lfm.is_in(DECIDED) & gemma.is_in(DECIDED)
    counts = rows.select(
        rows=pl.len(),
        lfm_yes=(lfm == "yes").sum(),
        gemma_yes=(gemma == "yes").sum(),
        lfm_failed=(lfm == "failed").sum(),
        gemma_failed=(gemma == "failed").sum(),
        both_decided=decided.sum(),
        agree=(decided & (lfm == gemma)).sum(),
    ).collect(engine="streaming")
    return Agreement(**{name: int(value) for name, value in counts.row(0, named=True).items()})
