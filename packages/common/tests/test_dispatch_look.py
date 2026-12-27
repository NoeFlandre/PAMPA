import subprocess

import pytest

from pampa_common.dispatch import look as module
from pampa_common.dispatch.grid import Grid
from pampa_common.dispatch.look import look, main

GPU = "state: Alive\nproperties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO\n"
QUOTA = "Disk quotas:\nnfs:/home/me 4000000 25000000 100000000 1 0 0\n"
GOOD = {
    "quota": QUOTA,
    "du ": "18 model\n",
    "oarstat": "{}",
    "stat": "yes\n",
    "curl": "yes\n",
    "oarnodes": GPU,
}


def answer(answers, argv):
    """What a site says to a command: the answer of the first word it holds."""
    return next(text for word, text in answers.items() if word in argv[-1])


def site_answering(**changes):
    return Grid(lambda argv, _stdin: answer(GOOD | changes, argv))


def test_a_good_site_passes_and_its_answers_are_shown(capsys):
    marks = list(look(site_answering(), "nancy", 19))
    assert [mark.passes for mark in marks] == [True] * 5
    assert [mark.value for mark in marks] == [21.0, 1, 1, 1, 1]
    said = capsys.readouterr().out
    assert QUOTA in said
    assert "18 model" in said
    assert "nancy: free GPUs: {'gres|L40S': 1}" in said


@pytest.mark.parametrize(
    ("changes", "failed"),
    [
        ({"quota": QUOTA.replace(" 4000000", " 9000000")}, "GB free in the home"),
        ({"stat": ""}, "token only its owner can read"),
        ({"curl": ""}, "token the Hub accepts"),
        ({"oarstat": '{"3": {"name": "old", "state": "Running"}}'}, "no job left"),
        ({"quota": "no such command"}, "answers"),
    ],
)
def test_what_is_wrong_on_a_site_fails(changes, failed):
    marks = look(site_answering(**changes), "nancy", 19)
    assert [mark.what for mark in marks if not mark.passes] == [f"nancy: {failed}"]


def test_no_free_gpu_is_only_told():
    assert all(mark.passes for mark in look(site_answering(oarnodes=""), "nancy", 19))


def test_a_silent_site_fails_and_the_others_are_looked_at(monkeypatch, capsys):
    def run(argv, _stdin):
        if "rennes.grid5000.fr" in argv:
            raise subprocess.TimeoutExpired("ssh", 300)
        return answer(GOOD, argv)

    monkeypatch.setattr(module, "Grid", lambda: Grid(run))
    with pytest.raises(SystemExit) as stopped:
        main(["rennes", "sophia"])
    assert stopped.value.code == 1
    said = capsys.readouterr().out
    assert "timed out" in said
    assert "PASS: sophia: no job left" in said
