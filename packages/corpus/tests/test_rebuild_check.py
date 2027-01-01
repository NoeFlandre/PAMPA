"""What ``crosscheck.changed`` takes for a difference."""

import polars as pl
from pampa_common import parquet

from pampa_corpus import facts, hub, rebuild_check


def test_what_made_the_files_is_not_a_difference(tmp_path, monkeypatch):
    rows = pl.DataFrame({"polygon_id": ["way/1"], "region": ["andorra"], "geometry": [b"x"], "lat": [1.0]})
    path = "polygons/shapes/train-00000-of-00001.parquet"
    for side, commit in (("out", "0123abc"), ("release", "def5678")):
        monkeypatch.setenv("CODE_COMMIT", commit)
        parquet.save(tmp_path / side / path, rows)
    here, there = (tmp_path / side / path for side in ("out", "release"))
    assert here.read_bytes() != there.read_bytes()
    assert parquet.footer(here)["code_commit"] != parquet.footer(there)["code_commit"]
    assert rebuild_check.polygons_changed(tmp_path, ["andorra"]).is_empty()


def test_a_check_starts_from_the_revision_asked_for_and_clean_folders(tmp_path, monkeypatch):
    calls = []
    for side in ("out", "release", "stage"):
        (tmp_path / side).mkdir()
        (tmp_path / side / "left").write_bytes(b"")  # by another check

    def build(pr, work, texts, release):
        calls.append(("build", pr, work, texts, release))
        assert sorted(path.name for path in work.iterdir()) == ["stage"]

    monkeypatch.setattr(rebuild_check.rebuild, "stage_all", lambda *given: calls.append(("stage", *given)))
    monkeypatch.setattr(rebuild_check.rebuild, "build", build)
    monkeypatch.setattr(rebuild_check.hub, "revision_of", lambda repo, ref: f"{repo} at {ref}")
    monkeypatch.setattr(rebuild_check, "fetch", lambda *given: calls.append(("fetch", *given)))
    monkeypatch.setattr(rebuild_check, "run", lambda work, checks: len(checks))
    failed = rebuild_check.check("v9", tmp_path, 3, regions=["a"], neighbours=["b"], carried=0)
    release = tmp_path / "release"
    assert failed == 3
    assert calls == [
        ("stage", tmp_path, 3, ["a", "b"]),
        ("fetch", f"{rebuild_check.REPO} at v9", release, ["a"]),
        ("build", 0, tmp_path, release, release),
    ]


def test_every_file_of_the_release_is_read_at_the_same_commit(tmp_path, monkeypatch, steps):
    read = []
    files = [
        "texts/wikipedia/documents/0.parquet",
        "data/website/eng_Latn/0.parquet",
        "texts/wikidata/facts/0.parquet",
        "README.md",
    ]

    def read_table(repo, rev, path, *, columns, where):
        read.append((rev, path, columns))
        return pl.DataFrame({"region": ["a"]}).to_arrow()

    monkeypatch.setattr(rebuild_check.hub, "snapshot", lambda repo, rev, *rest: read.append((rev, *rest)))
    monkeypatch.setattr(rebuild_check.hub, "list_files", lambda repo, rev: read.append((rev,)) or files)
    monkeypatch.setattr(rebuild_check.remote, "read_table", read_table)
    commit = hub.Revision("c0")
    rebuild_check.fetch(commit, tmp_path, ["a"])
    assert read == [
        (commit, tmp_path, ["texts/osm/*"]),
        (commit,),
        (commit, files[1], None),
        (commit, files[0], rebuild_check.DOCUMENTS),
        (commit, files[2], facts.READ),
    ]
    assert steps() == {"tables read: started, 1 to do", "tables of articles read: started, 1 to do"}
    read.clear()
    rebuild_check.fetch(commit, tmp_path, [])
    whole = [*rebuild_check.rebuild.TEXTS, "data/*", "polygons/shapes/*"]
    assert read == [(commit, tmp_path, whole)]


def test_the_checks_say_what_must_hold():
    assert [check.promise for check in rebuild_check.checks([], 0)] == [
        "every text of the sentences finds its polygons in the raw extracts",
        "the rebuilt polygons are the published ones",
        "the rebuilt sentences are the published ones",
    ]
