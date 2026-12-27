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
    assert "FAIL: rennes: answers: 0.0000 (at least 1)" in said
    assert "PASS: sophia: no job left" in said


@pytest.fixture
def asked(monkeypatch):
    """The sites that the command asks, each once and in order."""
    hosts: dict[str, None] = {}

    def run(argv, _stdin):
        hosts[argv[-2]] = None
        return answer(GOOD, argv)

    monkeypatch.setattr(module, "Grid", lambda: Grid(run))
    return hosts


def test_only_the_named_site_is_asked_and_its_marks_carry_its_name(asked):
    marks = list(look(module.Grid(), "nancy", 19))
    assert list(asked) == ["nancy.grid5000.fr"]
    assert [mark.what for mark in marks] == [
        "nancy: GB free in the home",
        "nancy: token only its owner can read",
        "nancy: token the Hub accepts",
        "nancy: no job left",
        "nancy: free GPUs",
    ]


def test_a_job_that_is_left_is_named(capsys):
    jobs = '{"3": {"name": "old", "state": "Running"}}'
    list(look(site_answering(oarstat=jobs), "nancy", 19))
    assert "nancy: job 3 old is Running\n" in capsys.readouterr().out


def test_every_site_is_asked_when_none_is_named(asked):
    main([])
    assert list(asked) == [f"{site}.grid5000.fr" for site in module.SITES]


def test_the_room_that_a_home_must_have_is_an_option(asked, capsys):
    main(["--room", "20.5", "nancy"])
    assert "GB free in the home: 21.0000 (at least 20.5)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--room", "21.5", "nancy"])


def test_the_help_says_what_the_command_does_and_its_options(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert "[--room GB] [SITE ...]" in said
    assert "Look at every site before a run: it only reads. positional" in said
    assert "--room GB least free space in a home" in said
