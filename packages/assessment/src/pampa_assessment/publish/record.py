"""What a run is, as recorded in its root's ``variant.json`` by the prepare commands.

Roots made before a key was recorded read with that key's default, so every
command sees the same run whatever its age.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from pampa_common.files import save_text

from pampa_assessment import settings
from pampa_assessment.identifiers import Revision
from pampa_assessment.publish.card import card_title
from pampa_assessment.publish.pools import variant_prefix

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

RECORD_FILE = "variant.json"
# ``variant.json`` names the labelling round ``round``.
_RENAMED = {"round": "labelling_round"}


@dataclass(frozen=True)
class RunRecord:
    """One run: its pool, labelling round, task, unit, sentences and Hub folder.

    ``sentences`` says where the English comes from (``card.SENTENCES``); ``pool``
    counts the pool when the run keeps no ``pool.parquet`` of it (0 otherwise).
    """

    landuse: str
    labelling_round: str = settings.DEFAULT_ROUND
    task: str = "eunis"
    unit: str = "sentence"
    captioner: str = ""
    source_revision: str = ""
    folder: str = ""
    sentences: str = "original"
    pool: int = 0

    @classmethod
    def read(cls, root: Path) -> RunRecord:
        """Read the record of the run in ``root``."""
        written = json.loads((root / RECORD_FILE).read_text(encoding="utf-8"))
        known = {field.name for field in fields(cls)}
        named = {_RENAMED.get(key, key): value for key, value in written.items()}
        return cls(**{key: value for key, value in named.items() if key in known})

    @property
    def prefix(self) -> str:
        """Return the run's folder on the Hub, ending with a slash."""
        if self.folder:
            return f"{self.folder}/"
        return variant_prefix(self.landuse, self.labelling_round)

    @property
    def commit_message(self) -> str:
        """Return the message of the commit that publishes the run."""
        title = card_title(
            self.task,
            self.unit,
            self.landuse,
            labelling_round=self.labelling_round,
            captioner=self.captioner,
            sentences=self.sentences,
        )
        return f"Publish {self.prefix.rstrip('/')}: {title}"

    @property
    def read_revision(self) -> Revision:
        """Return the revision of the run's source: its own, or the pinned corpus."""
        return Revision(self.source_revision) if self.source_revision else settings.SOURCE_DATASET_REVISION


def write_record(root: Path, record: Mapping[str, str | int]) -> None:
    """Write the record of the run in ``root``, as the prepare commands give it."""
    save_text(root / RECORD_FILE, json.dumps(record))
