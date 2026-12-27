"""``pampa_common.option_names``: the older names still work, and the check of the names."""

import pytest

from pampa_common import option_names

PAGE = """# Commands

* `--details`: Not an option of a command.

## `pampa-x build`

* `--revision <str>`: The version, see `--other`.
* `--publish / --no-publish`: Send it.
* `--help`: Show this message and exit.

## `pampa-x mosaic`

### `pampa-x mosaic preview`

* `--out <path>`: Where.
"""


@pytest.fixture(autouse=True)
def names(monkeypatch):
    """Two programs and few words."""
    monkeypatch.setattr(option_names, "WORDS", {"--revision": "", "--publish": "", "--out": ""})
    old = {
        "pampa-x": {
            "*": {"--release": "--revision"},
            "build": {"--no-upload": "--no-publish"},
            "mosaic": {"--to": "--out"},
        }
    }
    monkeypatch.setattr(option_names, "OLD", old)


def test_an_old_name_becomes_the_new_one_and_says_so_once(capsys):
    args = ["--details", "build", "--release", "v1", "--release=v2", "--no-upload"]
    assert option_names.todays("pampa-x", args) == [
        "--details",
        "build",
        "--revision",
        "v1",
        "--revision=v2",
        "--no-publish",
    ]
    assert capsys.readouterr().err == (
        "--release is now --revision. The old name still works in this version.\n"
        "--no-upload is now --no-publish. The old name still works in this version.\n"
    )


@pytest.mark.parametrize(
    ("program", "args"),
    [
        ("pampa-x", ["build", "--revision", "v1"]),
        ("pampa-x", ["other", "--no-upload"]),  # the old name of another command
        ("pampa-y", ["build", "--release", "v1"]),
        ("pampa-x", []),
    ],
)
def test_other_arguments_stay_as_they_are(capsys, program, args):
    assert option_names.todays(program, args) == args
    assert not capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "part"),
    [
        (["--shard", "3", "--shards", "8"], "3/8"),
        (["--shard=3", "--shards=8"], "3/8"),
        (["--shards", "8"], "0/8"),
        (["--shard", "0"], "0/1"),
    ],
)
def test_the_two_options_of_a_share_become_one(capsys, old, part):
    args = ["geofabrik-count", *old, "--out", "cells"]
    assert option_names.todays("pampa-corpus", args) == ["geofabrik-count", "--out", "cells", "--part", part]
    assert "--shard K --shards N is now --part K/N." in capsys.readouterr().err


def test_a_share_with_its_new_name_stays_as_it_is(capsys):
    args = ["geofabrik-count", "--part", "3/8"]
    assert option_names.todays("pampa-corpus", args) == args
    assert not capsys.readouterr().err


def test_good_names_have_no_flaw():
    assert option_names.flaws([PAGE]) == []


def test_a_name_out_of_the_list_is_a_flaw():
    page = PAGE.replace("--out <path>", "--dest <path>")
    assert option_names.flaws([page]) == [
        "pampa-x mosaic preview: --dest is not in WORDS of option_names.py",
        "WORDS lists --out, which no command has",
        "OLD turns a name of pampa-x mosaic into --out, which it lacks",
    ]


def test_an_old_name_that_a_command_still_has_is_a_flaw(monkeypatch):
    monkeypatch.setitem(option_names.WORDS, "--release", "")
    page = PAGE + "* `--release <str>`: The version.\n"
    assert option_names.flaws([page]) == [
        "pampa-x mosaic preview: --release is the old name of --revision",
    ]


def test_the_check_reads_the_pages(tmp_path, capsys):
    page = tmp_path / "commands.md"
    page.write_text(PAGE, encoding="utf-8")
    assert option_names.main([str(page)]) == 0
    assert capsys.readouterr().out == "3 option names, one for each thing\n"
    page.write_text(PAGE.replace("--revision", "--tag"), encoding="utf-8")
    assert option_names.main([str(page)]) == 1
    assert "pampa-x build: --tag is not in WORDS" in capsys.readouterr().out
