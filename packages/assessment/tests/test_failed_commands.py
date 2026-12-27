"""A command that fails for a reason the user can fix says it in a few lines, not in a traceback."""

import pytest
from rehearsal.in_process import failure

from fake_hub import serve
from pampa_assessment import cli, settings

MOST_LINES = 4


@pytest.mark.parametrize(
    "args",
    [
        ["knn-root", "--root", "root", "--pool", "worldcover/photos/lfm3_vl"],
        ["knn-compare", "--root", "root", "--pool", "worldcover/photos/lfm3_vl"],
        ["knn", "--root", "root"],
        ["sample-shapes", "--root", "root"],
    ],
    ids=lambda args: args[0],
)
def test_the_message_is_short(monkeypatch, tmp_path, args):
    monkeypatch.chdir(tmp_path)
    with serve(monkeypatch) as almost_empty:
        for repo in (settings.RESULTS_DATASET, settings.SOURCE_DATASET):
            almost_empty.publish(repo, {"README.md": b"# Card"})
        assert len(failure(cli.main, "pampa-assessment", *args)) == MOST_LINES
