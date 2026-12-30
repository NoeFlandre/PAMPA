"""The jobs of the places that the shared rule adds: their list, then the sentences of their texts."""

from __future__ import annotations

import hashlib

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd
from lines import cpu, dispatch, gpu
from release import REPO, close_editions, extract_files, fetched_texts, page, parquet, shard

from pampa_corpus import geofabrik
from pampa_corpus.grow import split, splitting

STEMS = ("a-latest", "b-latest", "c-latest")
SCAN = cpu("FIRST=0 WORKERS=2 SHARDS=2", "gained_scan_job.sh")
FREE_GPUS = """
state: Alive
properties: cluster=gres, gpu_model=L40S, drain=NO, maintenance=NO
"""
SECTION = {"section_index": 0, "heading": "", "level": 0, "text": "Un lac profond. Il est froid."}


def _relations(places: list[int]) -> bytes:
    """An extract whose places are relations of one outer ring."""
    return extract_files({"x": places})["x.osm.pbf"].replace(b"\tway\t", b"\trelation\t")


@pytest.fixture
def new_places(corpus):
    """Three extracts of relations, and a pull request with the texts that were read for them."""
    files = {
        f"{stem}.osm.pbf": _relations(places)
        for stem, places in zip(STEMS, ([0], [1, 2], [2, 3]), strict=True)
    }
    index = extract_files({})[geofabrik.INDEX].decode() + "".join(
        f"{name},{hashlib.sha256(content).hexdigest()}\n" for name, content in files.items()
    )
    corpus.hub.publish(
        geofabrik.EXTRACTS, {**files, geofabrik.INDEX: index.encode()}, tags=(geofabrik.EXTRACTS_REVISION,)
    )
    pages = {
        "url": [page(1)],
        "text_status": ["success"],
        "text": ["Une forêt."],
        "polygon_ids": [["relation/2"]],
    }
    article = {
        "url": ["https://fr.wikipedia.org/wiki/Lac"], "text_status": ["success"], "page_id": [77],
        "revision_id": [1077], "sections": [[SECTION]], "wikidata": ["Q9"], "project": ["wikipedia"],
        "language": ["fr"], "title": ["Lac"], "polygon_ids": [["relation/3", "relation/4"]],
    }  # fmt: skip
    added = {
        **fetched_texts(),
        **close_editions(),
        shard("texts/added/pages"): parquet(pl.DataFrame(pages)),
        shard("texts/added/articles"): parquet(pl.DataFrame(article)),
    }
    operations = [CommitOperationAdd(name, content) for name, content in added.items()]
    corpus.hub.commit(REPO, "dataset", "refs/pr/1", operations, "New texts")
    for repo, revision in (
        (split.SAT_REPO, split.SAT_REVISION),
        (split.TOKENIZER_REPO, split.TOKENIZER_REVISION),
    ):
        corpus.hub.publish(repo, {"config.json": b"{}"}, "model", tags=(revision,))
    return corpus


def test_the_new_texts_are_split_by_jobs_that_can_die(new_places):
    corpus = new_places
    assert "\n3\n" in corpus.job(SCAN).output()
    corpus.job(SCAN)  # submitted again, it reads nothing again
    corpus.survives(cpu("PR=1", "split_new_plan_job.sh"))
    corpus.cluster.run(corpus.cluster.submit(gpu("split_new_job.sh")), kill_after=2)
    corpus.cluster.sleep(2 * 3600)  # what the dead job had claimed is free again
    (corpus.cluster.root / "oarnodes-nancy").write_text(FREE_GPUS)
    corpus.job(dispatch("split.toml"))
    assert corpus.hub.bucket_files(splitting.BUCKET, "work/") == []
    corpus.job(cpu("PR=1", "split_new_fill_job.sh"))
    made = pl.read_parquet(corpus.hub.read(REPO, shard("data/wikipedia/fra_Latn"), "refs/pr/1"))
    new = made.filter(pl.col("url").str.ends_with("oldid=1077"))
    assert new["text"].to_list() == ["Un lac profond. ", "Il est froid."]
    assert new["polygon_ids"].to_list() == [["relation/3", "relation/4"]] * 2
    never_split = pl.read_parquet(corpus.hub.read(REPO, shard("data/wikipedia/arz_Arab"), "refs/pr/1"))
    assert never_split["text"].to_list() == ["Ghaba. ", "Bohayra."]
