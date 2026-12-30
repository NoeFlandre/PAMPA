"""The dataset that the steps read and write: the published one, or a copy of one's own."""

import subprocess
import sys

import pytest

from pampa_photos import layout


@pytest.mark.parametrize(
    ("given", "repo"),
    [({}, layout.PUBLISHED), ({"PHOTOS_REPO": ""}, layout.PUBLISHED), ({"PHOTOS_REPO": "me/x"}, "me/x")],
)
def test_the_environment_names_the_dataset(given, repo):
    """In a Python of its own: the name is read once, when the package is imported."""
    code = "from pampa_photos import hub, layout; print(hub.REPO, layout.PUBLISHED)"
    command = [sys.executable, "-c", code]
    done = subprocess.run(command, env=given, capture_output=True, text=True, check=True)  # noqa: S603
    assert done.stdout.split() == [repo, "NoeFlandre/PAMPA-Photos"]
