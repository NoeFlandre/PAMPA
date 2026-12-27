"""Reads of many files that say how many are done."""

import re

import pytest

from pampa_photos import reads


def test_a_read_of_many_files_keeps_their_order_and_says_how_many_are_done(capsys, monkeypatch):
    monkeypatch.setattr(reads.Count.__init__, "__kwdefaults__", {"every": 0})
    assert reads.each(["a", "b", "c"], str.upper, 2, name="score files read") == ["A", "B", "C"]
    said = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]
    assert said[0] == "score files read: started, 3 to do"
    assert [re.sub(r" in .*", "", line) for line in said[1:]] == [
        "score files read: 1 of 3",
        "score files read: 2 of 3",
        "score files read: 3 of 3",
        "score files read: 3 done",
    ]


def test_a_read_that_fails_never_says_it_is_done(capsys):
    def broken(path: str) -> str:
        raise ValueError(path)

    with pytest.raises(ValueError, match="a"):
        reads.each(["a"], broken, name="score files read")
    assert " done" not in capsys.readouterr().out
