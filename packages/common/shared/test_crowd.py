"""Five visitors at once: the crowd of ``tools/visitors`` on the small test data, with no failed action.

Shared by both explorer Spaces (each links it into its tests/). The same script measures bigger crowds on the
real data, by hand.
"""

import asyncio
import importlib.util
from pathlib import Path

from serving import served

CROWD = Path(__file__).resolve().parents[1] / "tools" / "visitors" / "crowd.py"


def test_a_small_crowd_uses_the_whole_page_with_no_failure(everywhere, monkeypatch):
    spec = importlib.util.spec_from_file_location("crowd", CROWD)
    assert spec
    assert spec.loader
    crowd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(crowd)
    monkeypatch.setattr(crowd, "PAUSE", (0, 0.05))
    monkeypatch.setattr(crowd, "ARRIVAL", 0.5)
    with served(everywhere, monkeypatch) as url:
        assert asyncio.run(crowd.crowd(url, 5)) == 0
