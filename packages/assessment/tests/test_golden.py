"""Characterisation tests: the rendered folder cards must not change by accident.

The golden files were written from the code before the refactor. A refactor
that changes a byte of the card fails here; an intended change regenerates
them with ``GOLDEN_UPDATE=1 pytest tests/test_golden.py``.
"""

import os
from pathlib import Path

from pampa_assessment.publish.folder_readme import folder_readme
from test_folder_readme import FILES, pool

GOLDEN = Path(__file__).parent / "golden"


def check_golden(name: str, text: str) -> None:
    target = GOLDEN / name
    if os.environ.get("GOLDEN_UPDATE"):
        target.write_text(text, encoding="utf-8")
    assert text == target.read_text(encoding="utf-8")


def test_folder_card_is_unchanged() -> None:
    check_golden("card_folder.md", folder_readme(pool(), FILES))
