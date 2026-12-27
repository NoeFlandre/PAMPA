import pytest

from pampa_common import steps
from pampa_common.doc_names import Known

PAGE = "One row per photo. Files: `data/*/*.parquet`, `scores/*.parquet`.\n"
COMMIT = "a" * 40
LIST = f"""
[photos]
repo = "org/photos"
tables = "docs/tables.md"
finally = ["pampa-photos verify"]

[[photos.steps]]
name = "the photos"
makes = ["data/{{source}}/*"]
reads = ["org/source@{COMMIT}"]
run = ["pampa-photos fetch --source <source>"]

[[photos.steps]]
name = "the scores"
makes = ["scores/*"]
uses = ["data/**"]
run = ["jobs/score.sh"]
"""
COMMANDS = """## `pampa-photos verify`

## `pampa-photos fetch`

* `--source`: the platform
"""
FILES = {
    "docs/commands.md": COMMANDS,
    "jobs/score.sh": "",
    "photos/src/pampa_photos/fetch/photos.py": f'REVISION = "{COMMIT}"\n',
}


def problems(tmp_path, text=LIST, files=FILES):
    (tmp_path / "steps.toml").write_text(text, encoding="utf-8")
    return steps.problems(steps.read(tmp_path), Known.read(files), {"docs/tables.md": PAGE})


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        pytest.param("data/*", "data/a.parquet", {}, id="a name"),
        pytest.param("data/*", "data/a/b.parquet", None, id="a name is not a path"),
        pytest.param("data/**", "data/a/b.parquet", {}, id="a path"),
        pytest.param("**/m.parquet", "m.parquet", {}, id="a path can be empty"),
        pytest.param("**/m.parquet", "am.parquet", None, id="a path ends with a slash"),
        pytest.param("a.png", "aXpng", None, id="a point is a point"),
        pytest.param("data/{source}/*", "data/flickr/a", {"source": "flickr"}, id="a part"),
        pytest.param("data/{source}/*", "data/a/b/c", None, id="a part is one name"),
        pytest.param("{pool}/knn/*", "eunis/yes/knn/m", {"pool": "eunis/yes"}, id="a pool is a path"),
    ],
)
def test_a_pattern_names_files_and_their_parts(pattern, path, expected):
    assert steps.parts(pattern, path) == expected


def test_a_part_that_is_known_is_filled_and_the_others_stay():
    assert steps.fill("captions/{model}/{source}/**", {"source": "flickr"}) == "captions/{model}/flickr/**"


def test_an_example_is_a_file_of_its_pattern():
    assert steps.example("a/**/{pool}/*.png") == "a/x/x/x.png"


def test_a_step_may_add_to_its_own_files(tmp_path):
    assert problems(tmp_path, LIST.replace('"data/**"', '"data/**", "scores/*"')) == []


def test_a_later_step_may_add_to_files_that_an_earlier_one_reads(tmp_path):
    added = """
[[photos.steps]]
name = "the scores, beside the photos"
makes = ["data/**"]
uses = ["data/**", "scores/*"]
"""
    assert problems(tmp_path, LIST + added) == []


def test_a_list_that_matches_the_repository_has_no_problem(tmp_path):
    assert problems(tmp_path) == []


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        pytest.param('"data/**"', '"index/*"', "the scores: no step makes index/*", id="made by none"),
        pytest.param(
            'reads = ["org',
            'uses = ["scores/*"]\nreads = ["org',
            "the photos: scores/* is made by a later step, the scores",
            id="the wrong order",
        ),
        pytest.param(
            'makes = ["scores/*"]',
            'makes = ["score/*"]',
            "no step makes scores/*.parquet, a table of docs/tables.md",
            id="a table left out",
        ),
        pytest.param(
            "pampa-photos verify",
            "pampa-photos check",
            "pampa-photos check: pampa-photos check does not exist",
            id="a command",
        ),
        pytest.param(
            "--source <source>",
            "--platform <source>",
            "pampa-photos fetch --platform <source>: pampa-photos fetch --platform does not exist",
            id="an option",
        ),
        pytest.param(
            "jobs/score.sh", "jobs/scores.sh", "jobs/scores.sh: jobs/scores.sh does not exist", id="a script"
        ),
        pytest.param(
            COMMIT, "b" * 40, f"org/source@{'b' * 40}: no code reads this version", id="a pinned version"
        ),
    ],
)
def test_each_disagreement_is_named(tmp_path, old, new, problem):
    assert problems(tmp_path, LIST.replace(old, new)) == [f"steps.toml: photos: {problem}"]


@pytest.mark.parametrize("wrong", [False, True])
def test_the_command_reads_the_repository_and_exits_1_on_a_problem(tmp_path, monkeypatch, capsys, wrong):
    text = LIST.replace("jobs/score.sh", "jobs/none.sh") if wrong else LIST
    for path, content in {**FILES, "docs/tables.md": PAGE, "steps.toml": text}.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(content, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert steps.main(FILES) == int(wrong)
    said = "steps.toml: photos: jobs/none.sh: jobs/none.sh does not exist"
    assert capsys.readouterr().out.strip() == (
        said if wrong else "steps.toml and the repository agree on 2 steps"
    )
