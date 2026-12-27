"""A command that fails for a reason the user can fix says it in a few lines, not in a traceback."""

import pytest
from fake_hub import serve
from rehearsal.in_process import failure

from pampa_corpus import cli, geofabrik
from pampa_corpus.build.release import REPO

MOST_LINES = 4


@pytest.mark.parametrize(
    "args",
    [
        ["crosscheck", "--folder", "data", "--revision", "v9"],
        ["explorer-build", "--release", "v9", "--scratch", "scratch", "--out", "out"],
        ["relevance-pareto"],
        ["relevance-card", "benchmark"],
        ["geofabrik-fetch", "--out", "pbf"],
    ],
    ids=lambda args: args[0],
)
def test_the_message_is_short(monkeypatch, tmp_path, args):
    monkeypatch.chdir(tmp_path)
    with serve(monkeypatch) as almost_empty:
        for repo in (REPO, geofabrik.EXTRACTS):
            almost_empty.publish(repo, {"README.md": b"# Card"})
        assert len(failure(cli.main, "pampa-corpus", *args)) == MOST_LINES
