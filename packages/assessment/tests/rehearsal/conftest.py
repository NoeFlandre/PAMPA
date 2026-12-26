"""A tiny evaluation: the Corpus on the fake Hub, and the code deployed on every site."""

from __future__ import annotations

import corpus
import pytest
from rehearsal.fixtures import code, grid

__all__ = ["code", "grid"]
IMAGE = "noeflandre/pampa-assessment"


@pytest.fixture
def deployed(grid):
    """The grid with the code deployed from a laptop, as the runbook gives it, and a run sized to the data."""
    grid.push_images(IMAGE)
    corpus.publish(grid.hub)
    grid.cluster.serve("eunis_legend_detailed.csv").write_text(corpus.legend_csv())
    grid.cluster.configure("pampa_assessment.settings", LIMIT=corpus.LIMIT, ITEM_SIZE=corpus.ITEM_SIZE)
    grid.cluster.configure("pampa_assessment.scoring", PREFIXES=[corpus.LIMIT // 2, corpus.LIMIT])
    grid.cluster.configure("vllm", ANSWER="FINAL: MA211")
    script = grid.code / "packages" / "assessment" / "scripts" / "g5k" / "deploy.sh"
    done = grid.cluster.shell(f"bash {script} login main")
    assert done.stdout.count("deployed to") == 4, done.stdout + done.stderr
    return grid
