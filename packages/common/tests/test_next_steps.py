import io
import json
from typing import cast

import polars as pl
import pytest

from pampa_common import made_by, next_steps, parquet
from pampa_common.hub import Hub, RevisionNotFoundError
from pampa_common.steps import Plan, Step

REPO = "org/corpus"
OLD, NOW, GONE = "1" * 40, "2" * 40, "3" * 40
LIST = """
[corpus]
repo = "org/corpus"
tables = "tables.md"
finally = ["crosscheck --revision <revision>"]

[[corpus.steps]]
name = "the shapes"
makes = ["shapes/*"]
reads = ["org/maps@release-1.0"]

[[corpus.steps]]
name = "the rows"
makes = ["data/{source}/*"]
uses = ["shapes/*"]
run = ["PR=<n> rebuild.sh"]
on = "CPU job"
command = "rebuild"
note = "Move the release first."

[[corpus.steps]]
name = "the translations"
makes = ["data/{source}/*"]
uses = ["data/{source}/*"]
run = ["translate.sh"]
on = "GPU jobs"
command = "translate"
needs = "rows with no translation"

[[corpus.steps]]
name = "the vectors"
makes = ["vectors/{source}/*"]
uses = ["data/{source}/*"]
skips = ["copied"]
run = ["embed.sh"]
on = "GPU jobs"
command = "embed"

[[corpus.steps]]
name = "the card"
makes = ["README.md"]
uses = ["vectors/**"]
note = "By hand."

[[corpus.steps]]
name = "the explorer"
makes = ["explorer/*"]
uses = ["shapes/*"]
run = ["explore.sh"]
on = "any computer"
says = "explorer/meta.json#revision"

[scores]
repo = "org/scores"
tables = "tables.md"
finally = []

[[scores.steps]]
name = "the scores"
makes = ["scores/*"]
reads = ["org/corpus@1111111111111111111111111111111111111111"]
"""
FILES = {
    "shapes/a.parquet": "s1",
    "data/web/a.parquet": "d1",
    "data/wiki/a.parquet": "w1",
    "vectors/web/a.parquet": "v1",
    "README.md": "r1",
}


class FakeHub:
    """Versions of a dataset, and the footers of its new tables."""

    def __init__(self, versions, footers=None, meta=OLD):
        self.versions = versions
        self.footers = footers or {}
        self.meta = meta
        self.opened = []

    def contents(self, repo, revision):
        if revision == GONE:
            raise RevisionNotFoundError.__new__(RevisionNotFoundError)
        assert repo == REPO
        return dict(self.versions[revision])

    def releases(self, repo):
        return {"org/corpus": ["v2.0", "v10.0", "v9.1"]}[repo]

    def read(self, _repo, path, *, revision):
        assert (path, revision) == ("explorer/meta.json", "refs/pr/7")
        return json.dumps({"revision": self.meta}).encode()

    def open(self, path):
        self.opened.append(path)
        name = path.removeprefix(f"datasets/{REPO}@refs/pr/7/")
        buffer = io.BytesIO()
        pl.DataFrame({"a": [1]}).write_parquet(buffer, metadata=self.footers.get(name, {}))
        return io.BytesIO(buffer.getvalue())


def record(command, *commits, repo=REPO):
    return {made_by.COMMAND: command, made_by.INPUTS: json.dumps([f"{repo}@{commit}" for commit in commits])}


@pytest.fixture
def hubs():
    """The Hub of each run of the command."""
    return []


@pytest.fixture
def ask(tmp_path, monkeypatch, capsys, hubs):
    """Runs the command on a change of FILES, and returns what it says."""
    (tmp_path / "steps.toml").write_text(LIST, encoding="utf-8")

    def run(change, *options, footers=None, old=FILES, others=None, meta=OLD):
        new = {path: held for path, held in {**old, **change}.items() if held}
        hub = FakeHub({"v10.0": old, OLD: old, "refs/pr/7": new, NOW: new, **(others or {})}, footers, meta)
        monkeypatch.setattr(next_steps, "Hub", lambda: hub)
        assert next_steps.main([str(tmp_path), "corpus", "--revision", "refs/pr/7", *options]) == 0
        hubs.append(hub)
        return capsys.readouterr().out

    return run


def steps_of(said):
    """Each numbered step of a report, with its state."""
    return [line.split(". ", 1)[1] for line in said.splitlines() if line[:1].isdigit()]


def test_the_whole_report(ask):
    """Every word of it, for a change with a step to run, one to check, one done, and a file of no step."""
    change = {"data/web/a.parquet": "d2", "data/web/b.parquet": "b2", "vectors/web/a.parquet": "v2", "x": "1"}
    footers = {"data/web/b.parquet": record("translate", OLD)}
    old = {**FILES, "vectors/wiki/a.parquet": "w1"}
    assert ask(change, footers=footers, old=old) == (
        "org/corpus: refs/pr/7 compared with v10.0\n\n"
        "Changed files: data/web (2), vectors/web (1), x (1)\n\n"
        "Not shown: what was already out of date in v10.0.\n\n"
        "STEPS, in this order\n\n"
        "1. the vectors (to check)\n"
        "   web: changed too, but 1 of 1 tables read do not say from what\n"
        "   GPU jobs:\n"
        "     embed.sh\n\n"
        "2. the card (to run)\n"
        "   vectors/web (1) changed since v10.0, but this did not\n"
        "   Note: By hand.\n\n"
        "DONE\n\n"
        "- the translations\n"
        "   web: made from the files as they are now (1 of 2 new tables read)\n\n"
        "FILES THAT NO STEP MAKES (add them to steps.toml)\n\nx\n\n"
        "OTHER DATASETS\n\n"
        "- It reads org/maps at release-1.0, fixed in the code.\n"
        "- org/scores reads it at a version fixed in its code: nothing there changes by itself.\n\n"
        "LAST\n\ncrosscheck --revision refs/pr/7\n"
    )


def test_a_version_that_is_no_pull_request_leaves_its_number_to_fill():
    assert next_steps._filled("PR=<n> run --revision <revision>", "v2") == "PR=<n> run --revision v2"


def test_nothing_is_to_run_when_nothing_changed(ask):
    said = ask({})
    assert said.startswith("org/corpus: refs/pr/7 compared with v10.0\n\nChanged files: none\n")
    assert "\n\nSTEPS, in this order\n\nNothing to run.\n\nOTHER DATASETS\n" in said


def test_the_help_says_what_each_option_does_and_the_default_is_main(tmp_path, capsys):
    (tmp_path / "steps.toml").write_text(LIST, encoding="utf-8")
    options = next_steps._options(["corpus"], tmp_path)
    assert vars(options) == {"dataset": "corpus", "revision": "main", "since": None, "changed": []}
    with pytest.raises(SystemExit):
        next_steps._options(["--help"], tmp_path)
    said = " ".join(capsys.readouterr().out.split())
    assert said.startswith("usage: next_steps ")
    for text in (
        "What is out of date in a new version of a dataset, and the steps to run, in order. ",
        " the new version: refs/pr/N, a tag or a commit",
        " the version to compare with (default: the newest release)",
        " files to take as changed, as texts/osm/**",
    ):
        assert text in said


def test_a_dataset_that_does_not_exist_is_refused(tmp_path):
    (tmp_path / "steps.toml").write_text(LIST, encoding="utf-8")
    with pytest.raises(SystemExit):
        next_steps._options(["corpora"], tmp_path)


def test_a_table_left_behind_is_to_run_and_so_is_all_that_follows(ask):
    said = ask({"shapes/a.parquet": "s2"})
    assert steps_of(said) == [
        "the rows (to run)",
        "the translations (to run)",
        "the vectors (to run)",
        "the card (to run)",
    ]
    assert "web, wiki: shapes (1) changed since v10.0, but this did not" in said
    assert "web: made again after the rows, the translations" not in said
    assert "web: made again after the translations" in said
    assert "   Note: Move the release first.\n   CPU job:\n     PR=7 rebuild.sh" in said
    assert "Only for: rows with no translation." in said
    assert said.endswith("LAST\n\ncrosscheck --revision refs/pr/7\n")


def test_asking_what_a_change_would_need_changes_nothing_else(ask):
    assert steps_of(ask({}, "--changed", "shapes/*")) == steps_of(ask({"shapes/a.parquet": "s2"}))


def test_only_the_part_that_changed_is_to_run(ask):
    said = ask({"data/web/a.parquet": "d2"}, old={**FILES, "vectors/wiki/a.parquet": "v2"})
    vectors = said[said.index("the vectors (to run)") :]
    assert "   web: data/web (1) changed" in vectors
    assert "wiki" not in vectors.split("\n\n")[0]


def test_every_part_is_looked_at_when_one_has_nothing_to_do(ask):
    said = ask({"data/wiki/a.parquet": "d2"}, old={**FILES, "vectors/wiki/a.parquet": "v2"})
    assert "   wiki: data/wiki (1) changed" in said[said.index("the vectors (to run)") :]


def test_the_files_of_a_new_part_that_are_missing_are_to_run_and_what_follows_too(ask):
    said = ask({"data/new/a.parquet": "n1"})
    assert "   new: data/new (1) changed since v10.0, but this did not" in said
    assert "the card (to run)\n   made again after the vectors" in said


@pytest.mark.parametrize("source", ["wiki", "copied"])
def test_a_part_that_never_had_such_files_or_that_another_step_makes_is_left_out(ask, source):
    path = f"data/{source}/a.parquet"
    said = ask({path: "x2"}, old={**FILES, path: "x1"} if source == "wiki" else FILES)
    assert "the vectors" not in said


BOTH = {"data/web/a.parquet": "d2", "vectors/web/a.parquet": "v2"}
VECTORS = "vectors/web/a.parquet"


@pytest.mark.parametrize(
    ("footer", "state", "reason"),
    [
        pytest.param({}, "check", "1 of 1 tables read do not say from what", id="nothing said"),
        pytest.param(record("pampa embed", NOW), "done", "made from the files as they are now", id="now"),
        pytest.param(record("pampa embed", OLD), "run", "1 of 1 tables read were made from older", id="old"),
        pytest.param(record("pampa embed", GONE), "run", "were made from older files", id="gone"),
        pytest.param(record("pampa other", NOW), "check", "do not say from what", id="another command"),
        pytest.param(record("pampa embed", NOW, repo="org/x"), "check", "do not say", id="another dataset"),
        pytest.param(record("pampa embed", "main"), "check", "do not say from what", id="no commit"),
        pytest.param(
            {
                **record("pampa embed"),
                made_by.INPUTS: json.dumps(["https://a.org/x@y@z#1", "https://b.org#2", f"{REPO}@{NOW}"]),
            },
            "done",
            "made from the files as they are now",
            id="web addresses too",
        ),
        pytest.param({made_by.COMMAND: "embed"}, "check", "do not say from what", id="no inputs"),
        pytest.param(
            {**record("tag", OLD), made_by.EARLIER: json.dumps([record("pampa embed", NOW)])},
            "done",
            "made from the files as they are now",
            id="rewritten since",
        ),
    ],
)
def test_a_new_table_is_judged_by_what_its_footer_says(ask, footer, state, reason):
    said = ask(BOTH, footers={VECTORS: footer})
    assert ("the vectors (to run)" in said, "the vectors (to check)" in said) == (
        state == "run",
        state == "check",
    )
    assert ("- the vectors\n" in said) == (state == "done")
    assert reason in said


def test_one_silent_table_among_others_is_to_check(ask):
    more = {**BOTH, "vectors/web/b.parquet": "b2"}
    said = ask(more, footers={VECTORS: record("embed", NOW)})
    assert "changed too, but 1 of 2 tables read do not say from what" in said


def test_tables_that_all_name_the_same_version_are_done(ask):
    more = {**BOTH, "vectors/web/b.parquet": "b2"}
    said = ask(more, footers=dict.fromkeys((VECTORS, "vectors/web/b.parquet"), record("embed", NOW)))
    assert "- the vectors\n   web: made from the files as they are now (2 of 2 new tables read)" in said


def test_a_step_that_no_command_makes_says_only_what_to_know(ask):
    said = ask({VECTORS: "v2"})
    assert (
        "the card (to run)\n   vectors/web (1) changed since v10.0, but this did not\n   Note: By hand.\n\n"
        in said
    )


def test_a_step_that_fills_its_own_table_is_done_once_one_file_says_so(ask):
    change = {"data/web/a.parquet": "d2", "data/web/b.parquet": "b2"}
    said = ask(change, footers={"data/web/b.parquet": record("translate", OLD)})
    assert "- the translations\n   web: made from the files as they are now (1 of 2 new tables read)" in said


def test_a_page_that_changed_too_cannot_say(ask):
    said = ask({**BOTH, "README.md": "r2"}, footers={VECTORS: record("embed", NOW)})
    assert "the card (to check)\n   changed too, but its files cannot say what they were made from" in said


def test_a_few_tables_are_read_once_each_when_there_are_many(ask, hubs):
    many = {f"vectors/web/{n:03}.parquet": "n" for n in range(100)}
    said = ask({**BOTH, **many})
    assert "20 of 20 tables read do not say from what" in said
    vectors = [path for path in hubs[0].opened if "/vectors/" in path]
    assert len(set(vectors)) == len(vectors) == next_steps.FOOTERS


@pytest.mark.parametrize(
    ("meta", "said"),
    [
        (NOW, "- the explorer\n   made from 2222222, which has the same files"),
        (OLD, "the explorer (to run)\n   made from 1111111, and shapes (1) changed since"),
        (GONE, "the explorer (to check)\n   it names version 3333333, which the Hub no longer has"),
    ],
)
def test_files_that_name_their_version_are_compared_with_it(ask, meta, said):
    old = {**FILES, "shapes/a.parquet": "s2", "explorer/meta.json": "m"}
    assert said in ask({}, old=old, others={OLD: FILES}, meta=meta)


def test_files_added_since_the_version_that_a_file_names_count_too(ask):
    old = {**FILES, "shapes/b.parquet": "b1", "explorer/meta.json": "m"}
    assert "made from 1111111, and shapes (1) changed since" in ask({}, old=old, others={OLD: FILES})


def findings(old, new, *listed):
    """What the report says of the steps ``listed``, from the files of two versions."""
    plan = Plan(REPO, "tables.md", (), listed)
    versions = next_steps.Versions(REPO, "v1", "refs/pr/7", old, new, cast("Hub", FakeHub({})))
    found = next_steps._Report(plan, versions).findings
    return {step.name: said for step, said in found if said}


def test_what_a_step_makes_again_counts_for_every_later_step():
    a, b = Step("a", ("a",), ("raw",)), Step("b", ("b",), ("a",))
    old = dict.fromkeys(("raw", "a", "b", "c"), "1")
    said = findings(old, {**old, "raw": "2"}, a, b, Step("c", ("c",), ("a",)))
    assert said["c"] == [("to run", "", "made again after a")]


def test_a_part_is_new_when_only_the_files_shared_by_all_parts_were_there_before():
    step = Step("scores", ("scores/{model}/{pool}/x",), ("shared", "pools/{model}/{pool}/x"))
    said = findings({"shared": "1"}, {"shared": "1", "pools/m/p/x": "1"}, step)
    reason = "pools/m (1) changed since v1, but this did not"
    assert said == {"scores": [("to run", "m p", reason)]}


def test_a_step_that_fills_its_own_table_is_to_check_when_no_file_says_so(ask):
    said = ask({"data/web/a.parquet": "d2"})
    assert "the translations (to check)\n   web: changed too, but 1 of 1 tables read" in said


def test_files_that_no_step_makes_are_listed(ask):
    said = ask({"new/table.parquet": "x"})
    assert "FILES THAT NO STEP MAKES (add them to steps.toml)\n\nnew/table.parquet\n" in said


def test_the_other_datasets_are_named_with_their_version(ask):
    said = ask({})
    assert "- It reads org/maps at release-1.0, fixed in the code.\n" in said
    assert "- org/scores reads it at a version fixed in its code" in said


def test_a_dataset_made_from_one_of_ours_says_how_old_it_is(tmp_path):
    (tmp_path / "steps.toml").write_text(LIST, encoding="utf-8")
    plans = next_steps.steps.read(tmp_path)
    versions = next_steps.Versions("org/scores", "v1", "main", {}, {}, cast("Hub", FakeHub({})))
    said = next_steps.report(plans["scores"], plans, versions)
    assert "It reads org/corpus at 1111111, fixed in the code, its newest version is v10.0." in said


def test_long_lists_are_cut():
    assert next_steps._listed("abcdef") == "a, b, c, d, e, f"
    said = next_steps._count([f"f{n}/a/b.parquet" for n in range(8)])
    assert said == "f0/a (1), f1/a (1), f2/a (1), f3/a (1), f4/a (1), f5/a (1) and 2 more"


def test_a_footer_is_read_from_an_open_file():
    data = parquet.to_bytes(pl.DataFrame({"a": [1]}), facts={"x": "y"})
    assert parquet.footer(io.BytesIO(data))["x"] == "y"
