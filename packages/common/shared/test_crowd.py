"""Five visitors at once: the crowd of ``tools/visitors`` on the small test data, with no failed action.

Shared by both explorer Spaces (each links it into its tests/). The same script measures bigger crowds on the
real data, by hand.
"""

import asyncio

import crowd
from serving import served


def test_a_small_crowd_uses_the_whole_page_with_no_failure(everywhere, monkeypatch):
    monkeypatch.setattr(crowd, "PAUSE", (0, 0.05))
    monkeypatch.setattr(crowd, "ARRIVAL", 0.5)
    with served(everywhere, monkeypatch) as url:
        assert asyncio.run(crowd.crowd(url, 5)) == 0
