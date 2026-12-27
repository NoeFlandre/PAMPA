from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from limits.steps import STEPS

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("name", STEPS)
def test_a_heavy_step_runs_on_a_little_of_its_data(name: str, tmp_path: Path):
    step = STEPS[name]
    step.make(tmp_path, 2_000)
    assert step.run(tmp_path) > 0
