import io

import pytest

from pampa_common.doc_names import Known, main, unknown

COMMANDS = """# Commands

* `--help`: Show this message and exit.

## `pampa-corpus rebuild`

* `--pr <int>`: The pull request.  [required]
* `--check / --no-check`: Compare only.
* `--help`: Show this message and exit.

## `pampa-corpus repair-open`

* `--help`: Show this message and exit.

## `pampa-corpus mosaic`

### `pampa-corpus mosaic publish`

* `--source <str>`: The platform.
"""
FILES = {
    "Makefile": "check: all  ## Everything\nNAME := x\n",
    "packages/package.mk": "docs:\n",
    "packages/corpus/Makefile": "lint type:\n\tuv run ruff\n",
    "packages/corpus/docs/commands.md": COMMANDS,
    "packages/corpus/scripts/g5k/start.sh": "",
    "packages/photos/scripts/g5k/cpu_job.sh": "",
    "packages/corpus/src/pampa_corpus/__init__.py": 'VERSION = "1"\n',
    "packages/corpus/src/pampa_corpus/hub.py": "LIMIT = 3\n\n\nclass Pacer:\n    def wait(self): ...\n",
    "packages/corpus/src/pampa_corpus/label/__init__.py": "def read(): ...\n",
    "packages/common/src/pampa_common/skeleton.py": "",
    "tools/build.py": "",
}


@pytest.fixture
def check_files(tmp_path, monkeypatch):
    """A small repository in the working directory: checks it with the files named, besides its own."""
    for name, text in FILES.items():
        write(tmp_path / name, text)
    monkeypatch.chdir(tmp_path)

    def run(*names):
        monkeypatch.setattr("sys.stdin", io.StringIO("\n".join([*FILES, *names]) + "\n"))
        return main()

    return run


@pytest.fixture
def repo(tmp_path, check_files):
    """Checks that repository with ``page`` as its README."""

    def run(page, name="README.md"):
        write(tmp_path / name, page)
        return check_files(name)

    return run


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def names(page):
    return [name for _, name in unknown(page, Known.read(FILES))]


@pytest.mark.parametrize(
    "code",
    [
        "pampa-corpus rebuild --pr 3 --no-check",
        "pampa-corpus rebuild [--pr <n>] | tee --append log",
        "pampa-corpus rebuild --help",
        "pampa-corpus --help",
        "pampa-corpus <command> --anything",
        "pampa-corpus mosaic publish --source x",
        "python -m pampa_corpus rebuild --pr 3",
        "python -m pampa_common.skeleton write",
        "repair-open --help",
        "a repair, a semi-open door",
        "scripts/g5k/start.sh",
        "~/pampa-repo/packages/corpus/scripts/g5k/start.sh",
        "~/gr-eval/code/scripts/g5k/start.sh",
        "<root>/code/scripts/g5k/start.sh",
        "scripts/g5k/<job>.sh",
        "tests/*.py",
        "packages/corpus/scripts/",
        "scripts/g5k/",
        "packages/<name>/",
        "data/website/",
        "manifest.parquet",
        "pampa_corpus.VERSION",
        "pampa_corpus.hub.Pacer",
        "pampa_corpus.hub.Pacer.wait",
        "pampa_corpus.hub.LIMIT",
        "pampa_corpus.label.read",
        "pampa_corpus.<module>",
        "pampa_common.skeleton",
        "make check",
        "make docs",
        "make -C packages/corpus lint",
        "cd x && make type",
        "what would make us revisit it",
    ],
)
def test_names_that_exist_pass(code):
    assert names(f"Run `{code}`.\n") == []
    assert names(f"```bash\n{code}\n```\n") == []


@pytest.mark.parametrize(
    ("code", "name"),
    [
        ("pampa-corpus run", "pampa-corpus run"),
        ("python3 -m pampa_corpus run", "pampa-corpus run"),
        ("pampa-corpus rebuild --prs 3", "pampa-corpus rebuild --prs"),
        ("pampa-corpus rebuild <dir> --prs 3", "pampa-corpus rebuild --prs"),
        ("pampa-corpus rebuild \\\n  --prs 3", "pampa-corpus rebuild --prs"),
        ("pampa-corpus \\\nrun", "pampa-corpus run"),
        ("cpu_job.sh card", "pampa-photos card"),
        ("repair-assemble", "repair-assemble"),
        ("repair-open --prs", "repair-open --prs"),
        ("scripts/g5k/stop.sh", "scripts/g5k/stop.sh"),
        ("other/start.sh", "other/start.sh"),
        ("scripts/oar/", "scripts/oar/"),
        ("pampa_corpus.bucket", "pampa_corpus.bucket"),
        ("pampa_corpus.hub.pace", "pampa_corpus.hub.pace"),
        ("pampa_photos.hub", "pampa_photos.hub"),
        ("make lints", "make lints"),
    ],
)
def test_names_that_do_not_exist_are_reported_once(code, name):
    assert names(f"Run `{code}`.\n") == [name]
    assert names(f"  ```bash\n  {code}\n  ```\n") == [name]


def test_a_name_quoted_inside_a_block_is_reported_once():
    assert names("```bash\necho `scripts/g5k/stop.sh`\n```\n") == ["scripts/g5k/stop.sh"]


def test_only_code_is_read():
    assert names("Go to scripts/g5k/stop.sh, make lints or repair-assemble.\n") == []


def test_code_does_not_cross_a_blank_line():
    assert names("A lone ` tick.\n\nrepair-assemble, then ` again.\n") == []


def test_the_line_is_the_one_of_the_code():
    page = "\nb `make a`\n```\nmake b\n```\n`make c` é\n"
    assert list(unknown(page, Known.read(FILES))) == [(2, "make a"), (3, "make b"), (6, "make c")]


def test_the_check_names_the_page_the_line_and_the_name(repo, capsys):
    assert repo("Text.\n`pampa-corpus run`\n") == 1
    assert capsys.readouterr().out == "README.md:2: pampa-corpus run does not exist\n"


def test_the_check_passes_and_says_so(repo, capsys):
    assert repo("`pampa-corpus rebuild`\n") == 0
    assert capsys.readouterr().out == "1 pages: every name in their code exists\n"


def test_each_problem_has_its_line(repo, capsys):
    assert repo("`make a`\n`make b`\n") == 1
    assert (
        capsys.readouterr().out == "README.md:1: make a does not exist\nREADME.md:2: make b does not exist\n"
    )


def test_a_picture_is_listed_but_not_read(check_files, tmp_path):
    (tmp_path / "map.png").write_bytes(b"\x89PNG\xff")
    assert check_files("map.png") == 0


def test_an_allowed_name_passes(repo):
    allowed = "<!-- allowed names: pampa-corpus run,\nrepair-assemble -->"
    assert repo(f"`pampa-corpus run` and `repair-assemble`\n{allowed}\n") == 0


def test_an_allowed_name_the_page_no_longer_needs_fails(repo, capsys):
    assert repo("`make check`\n<!-- allowed names: make check -->\n") == 1
    assert capsys.readouterr().out == "README.md: make check needs no exception, remove it\n"


def test_an_example_of_the_comment_allows_nothing(repo):
    assert repo("List it: `<!-- allowed names: old -->`.\n") == 0


@pytest.mark.parametrize(
    "name", ["tests/golden/card.md", "packages/corpus/src/card.md", "dataset/TEMPLATE.md"]
)
def test_templates_and_golden_copies_are_not_read(repo, name):
    assert repo("`make lints`\n", name) == 0


def test_a_link_to_a_page_is_not_read(check_files, tmp_path):
    (tmp_path / "shared.md").write_text("`make lints`\n", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(tmp_path / "shared.md")
    assert check_files("link.md") == 0
