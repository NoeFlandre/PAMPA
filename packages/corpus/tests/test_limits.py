from pathlib import Path

import pytest
from limits.steps import STEPS


@pytest.mark.parametrize("name", STEPS)
def test_a_heavy_step_runs_on_a_little_of_its_data(name: str, tmp_path: Path):
    step = STEPS[name]
    step.make(tmp_path, 60_000)
    assert step.run(tmp_path) > 0
