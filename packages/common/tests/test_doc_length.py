import io

import pytest

from pampa_common.doc_length import LIMIT, main


@pytest.fixture
def check(tmp_path, monkeypatch, capsys):
    """Checks a repository that holds one page: the exit status and what is printed."""
    monkeypatch.chdir(tmp_path)

    def run(page, name="docs/page.md"):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(page, encoding="utf-8")
        monkeypatch.setattr("sys.stdin", io.StringIO(f"{name}\ncode.py\n"))
        return main(), capsys.readouterr().out

    return run


def test_a_page_at_the_limit_passes(check):
    assert check("word " * LIMIT) == (0, f"1 pages: none is over {LIMIT} words\n")


def test_a_longer_page_fails_with_its_length_and_what_to_do(check):
    status, printed = check("word " * (LIMIT + 1))
    assert status == 1
    assert printed == (
        f"docs/page.md: {LIMIT + 1} words, over {LIMIT}. Remove what is said elsewhere or finished, "
        "or split it. If neither helps, say why in the page: <!-- long page: the reason -->\n"
    )


def test_code_blocks_comments_and_table_lines_are_not_words(check):
    block = "```bash\n" + "make check\n" * LIMIT + "```\n"
    listed = "    ```bash\n" + "make check\n" * LIMIT + "    ```\n"
    comment = f"<!-- {'word ' * LIMIT}\n -->\n"
    assert check("one\n" + block + listed + comment + "| --- | : |\n" * LIMIT)[0] == 0


def test_words_after_a_code_block_still_count(check):
    assert check("```\ncode\n```\n" + "word " * (LIMIT + 1) + "\n```\ncode\n```\n")[0] == 1


def test_a_long_page_that_says_why_passes(check):
    assert check("<!-- long page: one table -->\n" + "word " * (LIMIT + 1))[0] == 0


@pytest.mark.parametrize("reason", ["<!-- long page: -->", "<!-- long page:   -->", "<!-- long page -->"])
def test_the_reason_may_not_be_empty(check, reason):
    assert check(f"{reason}\n" + "word " * (LIMIT + 1))[0] == 1


def test_a_page_that_only_tells_how_to_give_a_reason_gives_none(check):
    assert check("Write `<!-- long page: the reason -->`.")[0] == 0


def test_a_reason_that_is_no_longer_needed_fails(check):
    assert check("<!-- long page: one table -->\nword") == (
        1,
        "docs/page.md: 1 words, so it needs no reason to be long. Remove it\n",
    )


@pytest.mark.parametrize(
    "name",
    [
        "packages/x/docs/commands.md",
        "packages/x/docs/tables.md",
        "packages/x/tests/a.md",
        "packages/x/src/a.md",
        "a.txt",
    ],
)
def test_pages_written_from_the_code_and_card_templates_are_left_out(check, name):
    assert check("word " * (LIMIT + 1), name) == (0, f"0 pages: none is over {LIMIT} words\n")
