"""No job script is left out: a new one needs a rehearsal."""

from pathlib import Path

from rehearsal.fixtures import never_run


def test_every_job_script_is_rehearsed():
    assert never_run(Path(__file__).parents[2]) == []
