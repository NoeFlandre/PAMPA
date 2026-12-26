"""PAMPA Photos on the fake Hub, and its code checked out on Nancy as the documentation says."""

from __future__ import annotations

import photos
import pytest
from rehearsal.fixtures import code, grid

__all__ = ["code", "dataset", "grid"]
IMAGE = "noeflandre/pampa-photos"


@pytest.fixture
def dataset(grid):
    """The grid with the dataset published, and `~/pampa` on Nancy. The dispatcher copies it elsewhere."""
    grid.clone("pampa-repo", "nancy")
    home = grid.cluster.home("nancy")
    (home / "pampa").symlink_to("pampa-repo/packages/photos")
    (home / "pampa-logs" / "PAMPA-Photos").mkdir(parents=True)
    grid.push_images(IMAGE)
    photos.publish(grid.hub)
    return grid
