"""A command that fails for a reason the user can fix says it in a few lines, not in a traceback."""

import pytest
from fake_hub import ROUTES, serve
from rehearsal.in_process import failure

from pampa_photos import cli
from pampa_photos.hub import REPO

MOST_LINES = 4


@pytest.mark.parametrize(
    "args",
    [
        ["crosscheck", "--folder", "data", "--revision", "v9"],
        ["card", "--no-publish"],
        ["maps"],
        ["caption-counts"],
        ["landscape-mosaic", "preview"],
    ],
    ids=lambda args: args[0],
)
def test_the_message_is_short(monkeypatch, tmp_path, args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    with serve(monkeypatch) as fake:
        fake.publish(REPO, {"README.md": b"# Card"})
        for route, *_ in ROUTES:
            fake.fail(route, *[401] * 100)  # a wrong key
        lines = failure(cli.main, "pampa-photos", *args)
    assert len(lines) == MOST_LINES
    assert lines[1].startswith("  Why: Hugging Face refused access to ")
