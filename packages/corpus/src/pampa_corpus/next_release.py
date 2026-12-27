"""The pull request that makes the next release: fetch a release with its card's context, then finalize.

The context is what only the release's card keeps: the translation summary.
"""

import json
import re
from pathlib import Path

from pampa_common.files import save_text

from pampa_corpus import hub
from pampa_corpus.build import release as published
from pampa_corpus.build.release import REPO
from pampa_corpus.publish.report import TranslationSummary
from pampa_corpus.translate import models, route

_DISTINCT = re.compile(r"\(([\d,]+) distinct texts from")


def translation_summary(card: str) -> TranslationSummary:
    """``work/translation.json`` of a translated release: count from its card, settings from the code."""
    (distinct,) = _DISTINCT.findall(card)
    return {
        "distinct": int(distinct.replace(",", "")),
        "model": models.NLLB_REPO,
        "revision": models.NLLB_REVISION,
        "threshold": route.THRESHOLD,
    }


def _write(path: Path, value: TranslationSummary) -> None:
    save_text(path, json.dumps(value, indent=2))


def restore_context(work: Path) -> None:
    """What the card needs that only the release's card keeps.

    Read from ``work/corpus/README.md``: the translation summary.
    """
    card = (work / "corpus" / "README.md").read_text(encoding="utf-8")
    _write(work / "translation.json", translation_summary(card))


def fetch_release(out: Path, work: Path, release: str) -> None:
    """The ``release`` tag into ``out`` (its corpus folders); its context into ``work``."""
    published.fetch_corpus(REPO, hub.revision_of(REPO, release), out, work)
    restore_context(work)
