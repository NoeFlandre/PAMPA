"""The commands that label a pull request's new sentences, up to the commit."""

from __future__ import annotations

import io
import json

import polars as pl
import pytest
import release
from pampa_common.digest import sha256_text
from pampa_common.failures import CannotRunError
from pampa_common.layout import read_provenance
from pyarrow import parquet as pq
from release import REPO, shard

from pampa_corpus.bucket import Bucket
from pampa_corpus.label import new

PULL = "refs/pr/2"
ENGLISH = shard("data/website/eng_Latn")
LABELS = ("yes", "no", "yes", "yes")


def table(hub, path: str, revision: str = PULL) -> pl.DataFrame:
    """A file of the pull request."""
    return pl.read_parquet(hub.read(REPO, path, revision))


@pytest.fixture
def proposed(published):
    """The fake Hub with a pull request whose last four sentences have no label."""
    release.propose_unlabelled(published)
    return published


def label(run, folder):
    """Every step, one after the other; returns what the last one says."""
    run("label-new-plan", "--pr", 2, "--work", folder / "plan")
    for offset in (0, 1):
        assert "1 shards labelled\n" in run("label-new-work", "--work", folder / "gpu", "--offset", offset)
    said = run("label-new-fill", "--pr", 2, "--work", folder / "fill")
    return json.loads(said[said.rindex("{") :])


def test_the_new_sentences_get_both_labels(proposed, run, tmp_path):
    before = {path: proposed.read(REPO, path, PULL) for path in proposed.files(REPO, PULL)}
    assert label(run, tmp_path) == {"lfm25": 4, "gemma4": 4}
    assert proposed.messages(REPO, PULL)[-1] == new.MESSAGE
    english = table(proposed, ENGLISH)
    for model in ("lfm25", "gemma4"):
        assert english[f"label_{model}"].to_list()[-4:] == list(LABELS)
        path = f"labels/{model}/decisions.parquet"
        old, made = pl.read_parquet(before[path]), table(proposed, path)
        assert made.head(old.height).equals(old)
        added = made.tail(4)
        assert added["id"].to_list() == english["id"].to_list()[-4:]
        assert added["decision"].to_list() == list(LABELS)
        assert added["failure"].null_count() == 4
        assert added["answer"].to_list() == ["reasoned"] * 4
    old = pl.read_parquet(before[ENGLISH])
    assert english.drop("label_lfm25", "label_gemma4").equals(old.drop("label_lfm25", "label_gemma4"))


def test_the_new_outputs_have_a_file_of_their_own(proposed, run, tmp_path):
    label(run, tmp_path)
    for model, rnd in new.ROUNDS.items():
        folder = f"labels/{model}/raw"
        names = [shard(folder, i, 3) for i in range(3)]
        assert sorted(f for f in proposed.files(REPO, PULL) if f.startswith(folder)) == names
        kept = [proposed.read(REPO, name, PULL) for name in names[:2]]
        assert kept == list(release.raw_answers(model).values())
        file = pq.ParquetFile(io.BytesIO(proposed.read(REPO, names[2], PULL)))
        made = pl.DataFrame(file.read())
        assert made.columns == new.RAW
        texts = ("A forest nobody labelled.", "A menu nobody labelled.", "Another forest, not labelled.")
        assert made["text_sha256"].to_list() == sorted(map(sha256_text, texts))
        assert made["truncated"].to_list() == [False] * 3
        assert read_provenance(file.schema_arrow.metadata)["model"] == rnd.model


def test_nothing_is_done_twice(proposed, run, tmp_path):
    label(run, tmp_path / "first")
    head = proposed.files(REPO, PULL)
    assert json.loads(run("label-new-pending"))[0]["remaining"] == 0
    again = run("label-new-plan", "--pr", 2, "--work", tmp_path / "again")
    assert json.loads(again[again.rindex("{") :]) == {"lfm25": 0, "gemma4": 0}
    assert new.work(tmp_path / "gpu", 0, 60, Bucket(new.BUCKET)) == 0
    said = run("label-new-fill", "--pr", 2, "--work", tmp_path / "fill")
    assert json.loads(said[said.rindex("{") :]) == {"lfm25": 0, "gemma4": 0}
    assert proposed.files(REPO, PULL) == head


def test_a_plan_made_again_does_not_queue_what_is_labelled(proposed, run, tmp_path):
    run("label-new-plan", "--pr", 2, "--work", tmp_path / "plan")
    run("label-new-work", "--work", tmp_path / "gpu")
    run("label-new-plan", "--pr", 2, "--work", tmp_path / "again")
    assert [path.split("/")[1] for path in Bucket(new.BUCKET).files("work/")] == ["gemma4"]


@pytest.mark.parametrize(("offset", "model", "left"), [(0, "lfm25", "gemma4"), (1, "gemma4", "lfm25")])
def test_jobs_start_with_different_models(proposed, run, tmp_path, offset, model, left):
    run("label-new-plan", "--pr", 2, "--work", tmp_path / "plan")
    said = run("label-new-work", "--work", tmp_path / "gpu", "--offset", offset)
    assert f"labelling with {model}\n" in said
    assert [path.split("/")[1] for path in Bucket(new.BUCKET).files("work/")] == [left]


def test_the_labels_wait_for_every_shard(proposed, run, tmp_path):
    run("label-new-plan", "--pr", 2, "--work", tmp_path / "plan")
    item = json.loads(run("label-new-pending"))[0]
    assert (item["remaining"], item["memory_gb"], item["fp16_ok"]) == (2, 24, False)
    with pytest.raises(CannotRunError, match=r"^Work shards are left"):
        run("label-new-fill", "--pr", 2, "--work", tmp_path / "fill")


def test_a_sentence_without_an_answer_stops_the_commit(proposed, run, tmp_path):
    Bucket(new.BUCKET).create()
    with pytest.raises(CannotRunError, match=r"^lfm25: 3 new sentences have no answer"):
        run("label-new-fill", "--pr", 2, "--work", tmp_path / "fill")
