import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from fakes import FakeHub
from pampa_common import harrier
from pampa_common.dispatch.worksite import WorkSite
from pampa_common.layout import read_provenance

from pampa_photos import shards
from pampa_photos.caption import caption_embed, worker

EXPLORER = Path(__file__).parents[1] / "space/photos_explorer/search.py"


class FakeEncoder:
    def __init__(self):
        self.texts: list[str] = []

    def __call__(self, texts):
        self.texts += texts
        return np.ones((len(texts), caption_embed.DIM), dtype=np.float32)


def test_instructed_puts_the_corpus_instruction_before_each_caption():
    assert caption_embed.instructed(["a field", "a lake"]) == [
        harrier.PROMPT + "a field",
        harrier.PROMPT + "a lake",
    ]


def test_embedding_table_stores_float16_vectors_of_1024_values(tmp_path):
    vectors = np.ones((2, caption_embed.DIM), dtype=np.float32) / np.sqrt(caption_embed.DIM)
    table = caption_embed.embedding_table(["flickr", "flickr"], ["1", "2"], vectors)
    path = tmp_path / "e.parquet"
    pq.write_table(table, path)
    read = pq.read_table(path)
    assert read.column("platform").to_pylist() == ["flickr", "flickr"]
    assert read.column("photo_id").to_pylist() == ["1", "2"]
    values = read.column("vector").combine_chunks().values.to_numpy()
    assert values.dtype == np.float16
    assert values.size == 2 * caption_embed.DIM
    assert read_provenance(read.schema.metadata) == {
        "model": harrier.MODEL,
        "model_revision": harrier.REVISION,
        "code_commit": "0123abc",
        "normalised": "true",
        "instruction": harrier.PROMPT,
    }


def test_embed_table_encodes_each_caption_with_the_instruction(write_table, tmp_path):
    captions = pq.read_table(
        write_table(
            tmp_path / "c.parquet", {"platform": ["flickr"], "photo_id": ["1"], "caption": ["a field"]}
        )
    )
    encoder = FakeEncoder()
    table = caption_embed.embed_table(captions, encoder)
    assert encoder.texts == [harrier.PROMPT + "a field"]
    assert table.column("photo_id").to_pylist() == ["1"]


def test_embed_table_of_no_captions_is_empty_and_calls_no_encoder(write_table, tmp_path):
    captions = pq.read_table(
        write_table(tmp_path / "c.parquet", {"platform": [], "photo_id": [], "caption": []})
    )
    encoder = FakeEncoder()
    assert caption_embed.embed_table(captions, encoder).num_rows == 0
    assert encoder.texts == []


def test_run_embeds_each_caption_shard_once_and_skips_the_done_ones(hub_root, write_table, tmp_path):
    captions = {"platform": ["flickr"], "photo_id": ["1"], "caption": ["a field"]}
    write_table(hub_root / "captions/gemma4/flickr/shard-00001.parquet", captions)
    write_table(
        hub_root / "captions/gemma4/flickr/shard-00002.parquet",
        {**captions, "photo_id": ["2"], "caption": ["a lake"]},
    )
    write_table(
        hub_root / "caption_embeddings/gemma4/flickr/shard-00002.parquet",
        {"platform": ["flickr"], "photo_id": ["2"]},
    )
    fake = FakeHub(hub_root)
    encoder = FakeEncoder()
    assert caption_embed.run(fake, fake, "flickr", encoder, tmp_path / "work") == 1
    assert encoder.texts == [harrier.PROMPT + "a field"]
    written = pq.read_table(hub_root / "caption_embeddings/gemma4/flickr/shard-00001.parquet")
    assert written.column("photo_id").to_pylist() == ["1"]


def test_the_queue_worker_embeds_each_claimed_caption_shard_into_its_outbox(tmp_path, hub_root, write_table):

    shard = write_table(
        tmp_path / "c.parquet", {"platform": ["flickr"], "photo_id": ["1"], "caption": ["a cat"]}
    )
    fake = FakeHub(hub_root, {"captions/lfm3_vl/flickr/shard-00000.parquet": shard})
    site = WorkSite(tmp_path / "work")
    site.enqueue(["flickr/shard-00000.parquet"])
    done = caption_embed.work_queue(
        worker.Shift(site, "7", idle_s=0, sleep=lambda s: None), FakeEncoder(), fake, model="lfm3_vl"
    )
    assert done == 1
    out = pq.read_table(site.outbox_file("flickr/shard-00000.parquet"))
    assert out.column("photo_id").to_pylist() == ["1"]
    assert out.schema.field("vector").type == caption_embed.SCHEMA.field("vector").type


def test_work_queue_waits_while_the_queue_is_empty_and_stops_after_idle_s(tmp_path, hub_root):

    waits = []
    site = WorkSite(tmp_path / "work")
    done = caption_embed.work_queue(
        worker.Shift(site, "7", idle_s=2, poll_s=1, sleep=waits.append), FakeEncoder(), FakeHub(hub_root)
    )
    assert done == 0
    assert waits == [1, 1]


def test_work_queue_stops_at_the_deadline_without_claiming(tmp_path, hub_root):

    site = WorkSite(tmp_path / "work")
    site.enqueue(["flickr/shard-00000.parquet"])
    assert (
        caption_embed.work_queue(worker.Shift(site, "7", deadline=0.0), FakeEncoder(), FakeHub(hub_root)) == 0
    )
    assert site.outbox_file("flickr/shard-00000.parquet").exists() is False


def test_the_command_embeds_one_part_of_a_source_within_its_budget(tmp_path, monkeypatch, capsys):
    asked = {}

    def run(*args, **settings):
        asked.update(args=args, **settings)
        return 3

    monkeypatch.setattr(caption_embed, "run", run)
    monkeypatch.setattr(caption_embed.hub, "connect", lambda: ("api", "fs"))
    monkeypatch.setattr(caption_embed, "HarrierEncoder", lambda: "encoder")
    monkeypatch.setattr(caption_embed, "work_root", lambda: tmp_path)
    caption_embed.main(source="flickr", model="lfm3_vl", share=shards.Share((1, 4), budget_minutes=2))
    assert asked == {
        "args": ("api", "fs", "flickr", "encoder", tmp_path),
        "model": "lfm3_vl",
        "share": shards.Share((1, 4), 2),
    }
    assert "flickr: 3 caption shards embedded" in capsys.readouterr().out
    caption_embed.main(source="flickr")
    assert asked["share"] == shards.WHOLE


def test_the_queue_command_gives_the_worker_its_model_and_its_deadline(tmp_path, monkeypatch, capsys):
    asked = {}

    def work_queue(shift, *args, **settings):
        asked.update(root=shift.site.root, job=shift.job, deadline=shift.deadline, args=args, **settings)
        return 3

    monkeypatch.setattr(caption_embed, "work_queue", work_queue)
    monkeypatch.setattr(caption_embed.hub, "connect", lambda: ("api", "fs"))
    monkeypatch.setattr(caption_embed, "HarrierEncoder", lambda name: f"encoder of {name}")
    monkeypatch.setattr(worker.time, "monotonic", lambda: 1000.0)
    model = tmp_path / "model"
    caption_embed.queue_main(work_dir=tmp_path, job="7", model="lfm3_vl", model_dir=model, budget_minutes=2)
    assert asked == {
        "root": tmp_path,
        "job": "7",
        "args": (f"encoder of {model}", "fs"),
        "model": "lfm3_vl",
        "deadline": 1120.0,
    }
    assert "3 caption shards embedded" in capsys.readouterr().out


def test_a_run_names_what_it_does_and_keeps_to_its_budget(tmp_path, monkeypatch):
    asked: list[Any] = []

    def run_shards(_api, _source, step, *_, share):
        asked.extend([step, share])

    monkeypatch.setattr(caption_embed.shards, "run_shards", run_shards)
    hub: Any = None
    caption_embed.run(hub, hub, "flickr", FakeEncoder(), tmp_path, share=shards.Share(budget_minutes=5))
    step, share = asked
    assert (step.label, step.verb) == ("caption embeddings flickr", "embedded")
    assert share.budget_minutes == 5


def test_the_explorer_searches_the_captions_behind_the_same_instruction():
    # It runs without pampa_common, so it holds a copy.
    assert f"INSTRUCTION = {json.dumps(harrier.PROMPT)}\n" in EXPLORER.read_text(encoding="utf-8")
