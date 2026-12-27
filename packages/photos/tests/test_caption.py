import hashlib
import io
import sys
import time
import types
from dataclasses import replace
from typing import Any

import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from pampa_common.digest import sha256_text
from pampa_common.dispatch.worksite import WorkSite
from PIL import Image
from tables import photo_table, put

from pampa_photos import shards
from pampa_photos.caption import worker
from pampa_photos.caption.worker import Completion, Settings
from pampa_photos.embed import images as embed
from pampa_photos.g5k import models

SETTINGS = Settings(prompt_version="caption-v1", prompt="P", code_commit="abc", max_new_tokens=2, cap=8)


def _decoded(photos):
    """The (platform, photo id, image) photos a caption call takes, from (platform, photo id, bytes)."""
    return [(p, i, embed.decode(data)) for p, i, data in photos]


def _jpeg(size=(8, 6), color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeCaptioner:
    """Answers with a text that names the photo, and cuts (finish "length") every try whose budget is below
    the photo's `need` (by seed), `default` for the others. Records each call as (budget, seeds)."""

    def __init__(self, need: dict[int, int] | None = None, default: int = 0) -> None:
        self.need = need or {}
        self.default = default
        self.calls: list[tuple[int, list[int]]] = []

    def __call__(self, images, seeds, max_new_tokens):
        self.calls.append((max_new_tokens, list(seeds)))
        return [
            Completion(
                f"  a photo of {image.size[0]}x{image.size[1]}  ",
                max_new_tokens,
                "length" if max_new_tokens < self.need.get(seed, self.default) else "stop",
            )
            for image, seed in zip(images, seeds, strict=True)
        ]


def test_the_type_of_a_caption_row_has_the_columns_of_the_schema() -> None:
    assert list(worker.CaptionRow.__annotations__) == worker.SCHEMA.names


@pytest.mark.parametrize("version", models.PROMPT_VERSIONS)
def test_each_prompt_version_has_its_file(version):
    text = worker.load_prompt(version)
    assert text.startswith("You are analyzing representative ground-level photography")
    assert "IMPORTANT CONSTRAINTS:" in text


def test_v2_asks_for_one_paragraph_without_labels():
    text = worker.load_prompt("caption-v2")
    assert "one detailed, cohesive paragraph of plain prose" in text
    assert text != worker.load_prompt("caption-v1")


def test_load_prompt_drops_the_newline_at_the_end(tmp_path):
    (tmp_path / "caption-test.md").write_text("  one\ntwo\n", encoding="utf-8")
    assert worker.load_prompt("caption-test", tmp_path) == "one\ntwo"


def test_seed_depends_on_the_photo_only():
    seed = worker.seed_for("flickr", "1")
    assert seed == worker.seed_for("flickr", "1")
    assert seed != worker.seed_for("flickr", "2")
    assert seed != worker.seed_for("mapillary", "1")
    assert 0 <= seed < 2**31
    # Pinned: another seed would give a photo another caption.
    assert seed == int(hashlib.sha256(b"flickr\x1f1").hexdigest()[:8], 16) % 2**31


def test_no_photo_means_no_call():
    captioner = FakeCaptioner()
    assert worker.caption_images(captioner, [], SETTINGS) == []
    assert captioner.calls == []


def test_a_caption_that_stops_keeps_the_first_budget():
    captioner = FakeCaptioner()
    (row,) = worker.caption_images(captioner, _decoded([("flickr", "1", _jpeg())]), SETTINGS)
    assert captioner.calls == [(2, [worker.seed_for("flickr", "1")])]
    assert (row["platform"], row["photo_id"]) == ("flickr", "1")
    assert row["caption"] == "a photo of 8x6"
    assert row["max_new_tokens"] == 2
    assert row["n_new_tokens"] == 2
    assert row["finish_reason"] == "stop"
    assert row["seed"] == worker.seed_for("flickr", "1")
    assert row["prompt_version"] == "caption-v1"
    assert row["prompt_sha256"] == sha256_text("P")
    assert row["model"] == worker.MODEL
    assert row["model_revision"] == worker.MODEL_REVISION
    assert row["code_commit"] == "abc"
    assert (row["temperature"], row["top_p"], row["top_k"]) == (1.0, 0.95, 64)
    assert row["image_budget"] == worker.IMAGE_BUDGET
    assert row["generated_at"].endswith("+00:00")


def test_only_the_cut_captions_are_generated_again_with_twice_the_budget():
    cut = worker.seed_for("flickr", "1")
    captioner = FakeCaptioner(need={cut: 4})
    rows = worker.caption_images(
        captioner, _decoded([("flickr", "1", _jpeg()), ("flickr", "2", _jpeg())]), SETTINGS
    )
    assert captioner.calls[0][0] == 2
    assert captioner.calls[1] == (4, [cut])
    assert [row["max_new_tokens"] for row in rows] == [4, 2]
    assert {row["finish_reason"] for row in rows} == {"stop"}


def test_a_caption_still_cut_at_the_cap_is_kept_with_its_reason():
    captioner = FakeCaptioner(default=100)
    (row,) = worker.caption_images(captioner, _decoded([("flickr", "1", _jpeg())]), SETTINGS)
    assert [budget for budget, _ in captioner.calls] == [2, 4, 8]
    assert row["max_new_tokens"] == 8
    assert row["finish_reason"] == "length"


def test_caption_batch_has_one_row_per_photo_with_an_image():
    table = photo_table(
        [("flickr", "1", "ok", _jpeg()), ("flickr", "2", "ok", None), ("flickr", "3", "http_404", None)]
    )
    out = worker.caption_batch(
        FakeCaptioner(), [("flickr/shard-00000.parquet", worker.prepare(table))], SETTINGS
    )[0]
    assert out.schema == worker.SCHEMA
    assert out.column("photo_id").to_pylist() == ["1"]


@pytest.mark.parametrize(
    ("memory_gb", "seqs"),
    [(40, 256), (44, 256), (64, 512), (94, 512), (120, 768), (140, 768)],
)
def test_tuning_grows_with_the_memory_of_the_gpu(memory_gb, seqs):
    tuning = worker.tuning(memory_gb)
    assert tuning.max_num_seqs == seqs
    assert tuning.photos_per_batch == 2 * seqs
    assert tuning.max_num_batched_tokens >= 8192


def test_the_model_comes_from_its_file():
    assert (worker.MODEL, worker.MODEL_REVISION) == ("google/gemma-4-E4B-it", worker.MODEL_REVISION)
    assert len(worker.MODEL_REVISION) == 40


def test_caption_batch_makes_one_call_for_all_its_shards_and_splits_the_rows_back():
    captioner = FakeCaptioner()
    batch = [
        ("flickr/shard-00000.parquet", worker.prepare(photo_table([("flickr", "1", "ok", _jpeg())]))),
        ("flickr/shard-00001.parquet", worker.prepare(photo_table([("flickr", "2", "ok", _jpeg())] * 2))),
        ("flickr/shard-00002.parquet", worker.prepare(photo_table([("flickr", "3", "ok", _jpeg())]))),
    ]
    tables = worker.caption_batch(captioner, batch, SETTINGS)
    assert len(captioner.calls) == 1
    assert [t.column("photo_id").to_pylist() for t in tables] == [["1"], ["2", "2"], ["3"]]


def _hub_with_shards(tmp_path, count, photos=1):
    for n in range(count):
        rows = [("flickr", f"{n}-{k}", "ok", _jpeg()) for k in range(photos)]
        put(tmp_path / "hub" / f"data/flickr/shard-{n:05d}.parquet", photo_table(rows))
    return FakeHub(tmp_path / "hub")


def _items(count):
    return [f"flickr/shard-{n:05d}.parquet" for n in range(count)]


def shift(site: WorkSite, **changes: Any) -> worker.Shift:
    """A worker's shift that never really waits."""
    return replace(worker.Shift(site, "7", sleep=lambda _seconds: None), **changes)


def test_work_captions_every_queued_shard_into_the_outbox(tmp_path):
    hub = _hub_with_shards(tmp_path, 3, photos=2)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    done = worker.work(shift(site, idle_s=0), FakeCaptioner(), hub, SETTINGS)
    assert done == 3
    snap = site.snapshot()
    assert snap["outbox"] == _items(3)
    assert snap["queue"] == []
    assert snap["claimed"] == {}
    assert snap["stats"] == {"7": 3}
    table = pq.read_table(site.outbox_file(_items(3)[1]))
    assert table.schema == worker.SCHEMA
    assert table.column("photo_id").to_pylist() == ["1-0", "1-1"]


def test_work_takes_shards_until_the_batch_has_its_photos(tmp_path):
    hub = _hub_with_shards(tmp_path, 5, photos=2)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(5))
    captioner = FakeCaptioner()
    worker.work(shift(site, idle_s=0), captioner, hub, SETTINGS, photos_per_batch=3)
    assert [len(seeds) for _, seeds in captioner.calls] == [4, 4, 2]


def test_a_batch_has_at_most_its_number_of_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "MAX_SHARDS_PER_BATCH", 2)
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    captioner = FakeCaptioner()
    worker.work(shift(site, idle_s=0), captioner, hub, SETTINGS, photos_per_batch=100)
    assert [len(seeds) for _, seeds in captioner.calls] == [2, 1]


def test_work_waits_for_more_shards_before_it_stops(tmp_path):
    hub = _hub_with_shards(tmp_path, 2)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(1))
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            site.enqueue(_items(2)[1:])

    done = worker.work(shift(site, idle_s=30, poll_s=10, sleep=sleep), FakeCaptioner(), hub, SETTINGS)
    assert done == 2
    assert sleeps == [10, 10, 10, 10]


def test_work_starts_no_batch_once_the_budget_is_spent(tmp_path):
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    assert worker.work(shift(site, deadline=0.0), FakeCaptioner(), hub, SETTINGS) == 0
    assert site.snapshot()["queue"] == _items(3)


def test_work_gives_a_prefetched_batch_back_when_the_budget_ends(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    ticks, asked = iter([True, True, False]), []
    monkeypatch.setattr(shards, "budget_left", lambda deadline: asked.append(deadline) or next(ticks, False))
    assert worker.work(shift(site, deadline=1.0), FakeCaptioner(), hub, SETTINGS) == 1
    snap = site.snapshot()
    assert set(asked) == {1.0}
    assert len(snap["outbox"]) == 1
    assert len(snap["queue"]) == 2
    assert snap["claimed"] == {}


def test_a_shard_that_cannot_be_read_is_the_only_one_its_worker_still_holds(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    read, seen = worker.read_shard, []

    def fail_on_the_second(fs, item):
        seen.append(item)
        return read(fs, item if len(seen) == 1 else "flickr/gone.parquet")

    monkeypatch.setattr(worker, "read_shard", fail_on_the_second)
    with pytest.raises(FileNotFoundError):
        worker.work(shift(site), FakeCaptioner(), hub, SETTINGS, photos_per_batch=9)
    snap = site.snapshot()
    assert snap["claimed"] == {"7": [seen[1]]}
    assert len(snap["queue"]) == 2


@pytest.mark.parametrize("ticks", [[True, True], [True, False]], ids=["next batch claimed", "budget over"])
def test_a_captioner_that_fails_holds_its_own_batch_and_not_the_next_one(tmp_path, monkeypatch, ticks):
    def fail(*_):
        raise MemoryError

    left = iter(ticks)
    monkeypatch.setattr(shards, "budget_left", lambda _: next(left))
    monkeypatch.setattr(worker, "caption_batch", fail)
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    with pytest.raises(MemoryError):
        worker.work(shift(site), FakeCaptioner(), hub, SETTINGS)
    snap = site.snapshot()
    assert len(snap["claimed"]["7"]) == 1
    assert len(snap["queue"]) == 2


def test_a_read_that_fails_once_is_tried_again(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 1)
    real = worker.hub.read_columns
    calls = []

    def flaky(fs, path, columns):
        calls.append(path)
        if len(calls) == 1:
            raise OSError("reset")
        return real(fs, path, columns)

    waits = []
    monkeypatch.setattr(worker.hub, "read_columns", flaky)
    monkeypatch.setattr(worker.time, "sleep", waits.append)
    assert worker.read_shard(hub, "flickr/shard-00000.parquet").num_rows == 1
    assert len(calls) == 2
    assert waits == [worker.READ_FIRST_WAIT_S]


def test_a_missing_shard_is_not_read_again(tmp_path, monkeypatch):
    calls = []

    def missing(fs, path, columns):
        calls.append(path)
        raise FileNotFoundError(path)

    monkeypatch.setattr(worker.hub, "read_columns", missing)
    with pytest.raises(FileNotFoundError):
        worker.read_shard(FakeHub(tmp_path / "empty"), "flickr/shard-00000.parquet")
    assert len(calls) == 1


def test_main_runs_a_worker_and_drops_the_model_weights(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 2)
    work = tmp_path / "work"
    WorkSite(work).enqueue(_items(2))
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_text("w")
    (model / "processor_config.json").write_text("{}")
    made = {}

    def fake_captioner(prompt, model_dir, tuning):
        made.update(prompt=prompt, model_dir=model_dir, tuning=tuning)
        return FakeCaptioner()

    monkeypatch.setattr(worker, "VllmCaptioner", fake_captioner)
    monkeypatch.setattr(worker.hub, "connect", lambda: (None, hub))
    monkeypatch.setattr(worker, "IDLE_S", 0)
    options = worker.Options(
        model="gemma",
        work_dir=work,
        job="9",
        model_dir=model,
        gpu_memory_gb=96,
        budget_minutes=30,
        code_commit="c0ffee",
    )
    worker.main(options=options)
    assert made["tuning"] == worker.tuning(96)
    assert made["prompt"] == worker.load_prompt(worker.PROMPT_VERSION)
    assert sorted(p.name for p in model.iterdir()) == ["processor_config.json"]
    out = pq.read_table(WorkSite(work).outbox_file(_items(2)[0]))
    assert out.column("code_commit").to_pylist() == ["c0ffee"]
    assert out.column("prompt_version").to_pylist() == [worker.PROMPT_VERSION]


def test_work_claims_nothing_ahead_once_the_budget_ends_during_a_batch(tmp_path, monkeypatch):
    hub = _hub_with_shards(tmp_path, 3)
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(3))
    ticks = iter([True, False])
    monkeypatch.setattr(shards, "budget_left", lambda deadline: next(ticks, False))
    claims, claim = [], WorkSite.claim
    monkeypatch.setattr(WorkSite, "claim", lambda self, job: claims.append(job) or claim(self, job))
    assert worker.work(shift(site, deadline=1.0), FakeCaptioner(), hub, SETTINGS) == 1
    assert len(site.snapshot()["queue"]) == 2
    assert claims == ["7"]


def test_generate_completions_sends_one_sampling_setting_per_seed_and_reads_each_output(monkeypatch):

    class SamplingParams:
        def __init__(self, **settings):
            self.settings = settings

    class Output:
        def __init__(self, text, token_ids, finish_reason):
            self.text, self.token_ids, self.finish_reason = text, token_ids, finish_reason

    class Result:
        def __init__(self, *outputs):
            self.outputs = list(outputs)

    class Llm:
        def generate(self, inputs, params, use_tqdm):
            self.seen = (inputs, params, use_tqdm)
            return [Result(Output("a", [1, 2, 3], "stop")), Result(Output("b", [1, 2], "length"))]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=SamplingParams))
    llm = Llm()
    completions = worker.generate_completions(llm, ["in1", "in2"], [7, 8], 64)
    assert completions == [Completion("a", 3, "stop"), Completion("b", 2, "length")]
    inputs, params, use_tqdm = llm.seen
    assert inputs == ["in1", "in2"]
    assert use_tqdm is False
    assert [p.settings["seed"] for p in params] == [7, 8]
    assert all(p.settings["max_tokens"] == 64 and p.settings["top_k"] == worker.TOP_K for p in params)


def test_settings_for_gemma_name_the_gemma_model():
    settings = worker.settings_for("gemma", "caption-v2", "abc")
    assert (settings.model, settings.model_revision) == (worker.MODEL, worker.MODEL_REVISION)


def test_fit_to_budget_caps_a_photo_at_the_visual_tokens_of_its_block_size():
    photo = Image.new("RGB", (1024, 576))
    fitted = worker.fit_to_budget(photo, tokens=280, pixels_per_token=32)
    assert (fitted.size[0] // 32) * (fitted.size[1] // 32) <= 280
    assert abs(fitted.size[0] / fitted.size[1] - 1024 / 576) < 0.1


def test_fit_to_budget_leaves_a_photo_within_budget_as_it_is():
    photo = Image.new("RGB", (256, 256))
    assert worker.fit_to_budget(photo, tokens=280, pixels_per_token=32) is photo
    # 9 x 9 whole blocks, and a part of one more on each side that is not a token.
    just = Image.new("RGB", (300, 300))
    assert worker.fit_to_budget(just, tokens=81, pixels_per_token=32) is just


def test_settings_for_lfm_name_the_lfm_model():
    settings = worker.settings_for("lfm", "caption-v2", "abc")
    assert (settings.model, settings.model_revision) == (worker.LFM_MODEL, worker.LFM_REVISION)


def test_both_captioners_are_registered_under_their_model_names():
    assert set(worker.captioner_classes()) == {"gemma", "lfm"}


def test_generate_completions_uses_the_sampling_given_by_the_captioner(monkeypatch):

    class SamplingParams:
        def __init__(self, **settings):
            self.settings = settings

    class Output:
        text, token_ids, finish_reason = "a", [1], "stop"

    class Llm:
        def generate(self, inputs, params, use_tqdm):
            self.params = params
            return [types.SimpleNamespace(outputs=[Output])]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=SamplingParams))
    llm = Llm()
    worker.generate_completions(llm, ["in"], [3], 8, sampling=worker.LFM_SAMPLING)
    assert llm.params[0].settings["temperature"] == 0.1
    assert llm.params[0].settings["repetition_penalty"] == 1.1


def _row_of(model: str) -> worker.CaptionRow:
    settings = worker.settings_for(model, "caption-v1", "abc")
    return settings.row("flickr", "1", 7, 8, worker.Completion(text="x", n_tokens=1, finish_reason="stop"))


def test_gemma_rows_record_the_gemma_sampling_they_ran_with():
    row = _row_of("gemma")
    assert (row["temperature"], row["top_p"], row["top_k"]) == (1.0, 0.95, 64)


def test_lfm_rows_record_the_lfm_sampling_they_ran_with():
    row = _row_of("lfm")
    assert (row["temperature"], row["top_p"], row["top_k"]) == (0.1, 1.0, 50)


def test_work_waits_the_whole_idle_time(tmp_path):
    sleeps = []
    site, hub = WorkSite(tmp_path / "work"), _hub_with_shards(tmp_path, 0)
    worker.work(shift(site, idle_s=1, poll_s=1, sleep=sleeps.append), FakeCaptioner(), hub, SETTINGS)
    assert sleeps == [1]


def test_a_read_gives_up_after_its_attempts(tmp_path, monkeypatch):
    calls = []

    def broken(fs, path, columns):
        calls.append(columns)
        raise OSError("reset")

    monkeypatch.setattr(worker.hub, "read_columns", broken)
    monkeypatch.setattr(worker.time, "sleep", lambda _seconds: None)
    with pytest.raises(OSError, match="reset"):
        worker.read_shard(FakeHub(tmp_path), "flickr/shard-00000.parquet")
    assert calls == [worker.IMAGE_COLUMNS] * worker.READ_ATTEMPTS


def test_a_finished_batch_reports_its_photos_a_second(tmp_path, monkeypatch, capsys):
    batch = [
        (item, _decoded([("flickr", str(k), _jpeg()) for k in range(photos)]))
        for item, photos in zip(_items(2), (1, 2), strict=True)
    ]
    site = WorkSite(tmp_path / "work")
    site.enqueue(_items(2))
    for _ in batch:
        site.claim("7")
    ticks = iter([100.0, 104.0])
    monkeypatch.setattr(worker.time, "monotonic", lambda: next(ticks))
    assert worker._finish(shift(site), FakeCaptioner(), batch, SETTINGS) == 2
    assert "2 shards, 3 photos in 4 s (0.8/s)" in capsys.readouterr().out


def test_main_gives_the_worker_its_settings_its_batch_size_and_its_deadline(tmp_path, monkeypatch, capsys):
    ran, made = [], []
    monkeypatch.setattr(worker.hub, "connect", lambda: (None, "fs"))
    monkeypatch.setattr(worker, "captioner_for", lambda *args: made.append(args) or "captioner")
    monkeypatch.setattr(worker, "work", lambda *args, **options: ran.append((args, options)) or 5)
    options = worker.Options(
        work_dir=tmp_path,
        job="9",
        model_dir=tmp_path / "model",
        gpu_memory_gb=48,
        budget_minutes=30,
        max_new_tokens=99,
    )
    worker.main(options=options)
    [((shift, captioner, fs, settings), options)] = ran
    assert (shift.job, captioner, fs) == ("9", "captioner", "fs")
    assert settings == worker.settings_for("gemma", worker.PROMPT_VERSION, "unknown", 99)
    assert settings.max_new_tokens == 99
    assert options == {"photos_per_batch": 512}
    assert shift.deadline == pytest.approx(time.monotonic() + 30 * 60, abs=10)
    assert made == [("gemma", settings.prompt, tmp_path / "model", worker.tuning(48))]
    out = capsys.readouterr().out
    assert "GPU 48 GB: Tuning(max_num_seqs=256" in out
    assert "job 9: 5 shards captioned" in out


def test_a_completion_without_a_reason_has_an_empty_one(monkeypatch):
    output = types.SimpleNamespace(text="a", token_ids=[1], finish_reason=None)
    llm: Any = types.SimpleNamespace(generate=lambda *_, **__: [types.SimpleNamespace(outputs=[output])])
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=dict))
    assert worker.generate_completions(llm, ["in"], [3], 8) == [Completion("a", 1, "")]
