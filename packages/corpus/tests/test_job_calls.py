"""What each job asks of the Hub, the models and the GPU, with stand-ins that only note it.

The rehearsal runs the job scripts from start to finish. These tests hold each argument in place: a revision,
a folder, a setting of a model.
"""

import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pampa_common.digest import sha256_text
from pampa_common.failures import CannotRunError

from pampa_corpus import leftovers, pca, rebuild
from pampa_corpus.label import attach, repair
from pampa_corpus.label import config as label_config
from pampa_corpus.label import jobs as label_jobs
from pampa_corpus.publish import report, themes
from pampa_corpus.translate import recheck
from pampa_corpus.translation_benchmark import config, generate, jobs

MAIN = "commit of main"
RELEASE = f"commit of {repair.RELEASE}"
TEXTS = pl.DataFrame({"text_sha256": [sha256_text("a"), sha256_text("b")], "text": ["a", "b"]})


class Hub:
    """The Hub of one module: every call is noted, and a download gives the folder it asks for."""

    ROOT_FILES = ("README.md",)

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.listed: frozenset[str] = frozenset()

    def _note(self, *call: Any) -> None:
        self.calls.append(call)

    def named(self, name: str) -> list[tuple[Any, ...]]:
        """The arguments of each call of ``name``."""
        return [call[1:] for call in self.calls if call[0] == name]

    def Revision(self, name: str) -> str:  # noqa: N802 (the name of the type it stands for)
        return name

    def revision(self, repo: str) -> str:
        self._note("revision", repo)
        return MAIN

    def revision_of(self, repo: str, name: str) -> str:
        self._note("revision_of", repo, name)
        return f"commit of {name}"

    def pull_request_revision(self, repo: str, pr: int) -> str:
        return f"head of {pr} in {repo}"

    def list_files(self, repo: str, rev: str) -> frozenset[str]:
        self._note("list_files", repo, rev)
        return self.listed

    def snapshot(self, repo: str, rev: str, folder: Path | None, patterns: Any, **how: Any) -> Any:
        self._note("snapshot", repo, rev, folder, list(patterns), *([how] if how else []))
        return folder or Path("cached")

    def open_pull_request(self, repo: str, title: str) -> int:
        self._note("open_pull_request", repo, title)
        return 9

    def add_to_pr(self, repo: str, pr: int, files: dict[str, Path], message: str) -> None:
        self._note("add_to_pr", repo, pr, files, message)

    def operations(self, adds: dict[str, Path], stale: list[str]) -> tuple[Any, ...]:
        return sorted(adds), stale

    def commit_to_pr(self, repo: str, pr: int, operations: Any, message: str) -> None:
        self._note("commit_to_pr", repo, pr, operations, message)

    def propose(self, *args: Any) -> str:
        self._note("propose", *args)
        return "the pull request"

    def publish_snapshot(self, *args: Any, **how: Any) -> str:
        self._note("publish_snapshot", args, how)
        return "the pull request"


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Hub:
    fake = Hub()
    for module in (leftovers, pca, rebuild, repair, label_jobs, recheck, jobs):
        monkeypatch.setattr(module, "hub", fake)
    return fake


class Bucket:
    """An open bucket: what is put in it, and the names it already holds."""

    def __init__(self, *names: str) -> None:
        self.names, self.asked, self.sent = names, [], []  # type: ignore[var-annotated]
        self.created = False

    def create(self) -> None:
        self.created = True

    def files(self, prefix: str) -> list[str]:
        self.asked.append(prefix)
        return [name for name in self.names if name.startswith(prefix)]

    def put(self, pairs: list[tuple[Path, str]]) -> None:
        self.sent += pairs


def _module(monkeypatch: pytest.MonkeyPatch, name: str, **attributes: Any) -> None:
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attributes))


def _write(path: Path, table: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)


# --- The translation benchmark -----------------------------------------------------------------------------

QWEN = config.model("qwen3.8-27b")


def test_a_model_runs_with_its_own_settings_split_over_the_gpus(monkeypatch):
    _module(monkeypatch, "vllm", LLM=dict)
    fixed = {
        "model": QWEN.hub_id,
        "revision": QWEN.revision,
        "dtype": "bfloat16",
        "trust_remote_code": QWEN.trust_remote_code,
        "seed": generate.SEED,
        "max_model_len": generate.MAX_MODEL_LEN,
    }
    sized: Any = types.SimpleNamespace(**{**vars_of(QWEN), "max_num_seqs": 64, "gpu_memory_utilization": 0.8})
    asked = {**fixed, "tensor_parallel_size": 2, "max_num_seqs": 64, "gpu_memory_utilization": 0.8}
    assert generate.engine(sized, 2) == asked
    # A setting that a model does not give is left to vLLM.
    free: Any = types.SimpleNamespace(
        **{**vars_of(QWEN), "max_num_seqs": None, "gpu_memory_utilization": None}
    )
    assert generate.engine(free) == {**fixed, "tensor_parallel_size": 1}


def vars_of(model: config.Model) -> dict[str, Any]:
    """The fields of ``model``, and its dtype."""
    fields = {name: getattr(model, name) for name in model.__dataclass_fields__}
    return {**fields, "dtype": model.dtype}


def test_a_translation_is_greedy_and_ends_at_its_budget_or_a_stop(monkeypatch):
    _module(monkeypatch, "vllm", SamplingParams=dict)
    assert generate._greedy(40, ("</s>",)) == {"temperature": 0.0, "max_tokens": 40, "stop": ["</s>"]}
    assert generate._greedy(40, ())["stop"] is None


def _translate(monkeypatch, tmp_path: Path, name: str, gpus: int, nllb: Path | None = None) -> dict[str, Any]:
    """What ``jobs.translate`` gives its worker and its model."""
    seen: dict[str, Any] = {}
    cuda = types.SimpleNamespace(device_count=lambda: gpus, get_device_name=lambda: "A100")
    _module(monkeypatch, "torch", cuda=cuda)

    class Worker:
        def __init__(self, bucket, transform, scratch, offset, budget_s, *, folder):
            seen.update(bucket=bucket, scratch=scratch, offset=offset, budget_s=budget_s, folder=folder)
            seen["rows"] = transform(pl.DataFrame({"n": [1]}))

        def run(self):
            return 3

    def provenance(model, gpu, software):
        return {"made_by": f"{model.model} on {gpu} with {'+'.join(software)}"}

    def translated(*given, codes=None):
        seen.update(translator=given[0], codes=codes)
        return given[-1]

    monkeypatch.setattr(jobs, "Bucket", lambda name: f"bucket {name}")
    monkeypatch.setattr(jobs.workqueue, "Worker", Worker)
    monkeypatch.setattr(generate, "provenance", provenance)
    monkeypatch.setattr(generate, "engine", lambda model, gpus: (model.model, gpus))
    monkeypatch.setattr(generate, "with_vllm", translated)
    monkeypatch.setattr(generate, "with_nllb", translated)
    monkeypatch.setattr(jobs.corpus_models, "Nllb", lambda folder: f"NLLB of {folder}")
    assert jobs.translate(name, tmp_path, 4, 60.0, nllb) == 3
    return seen


@pytest.mark.parametrize(("gpus", "gpu"), [(1, "A100"), (2, "2 x A100")])
def test_a_translation_job_splits_its_model_over_its_gpus_and_says_so_in_each_row(
    tmp_path, monkeypatch, gpus, gpu
):
    seen = _translate(monkeypatch, tmp_path, QWEN.model, gpus)
    assert seen["translator"] == (QWEN.model, gpus)
    assert seen["codes"]["fra_Latn"]
    assert None not in seen["codes"].values()
    assert seen["rows"].to_dicts() == [
        {"n": 1, "made_by": f"{QWEN.model} on {gpu} with {'+'.join(jobs.VLLM_SOFTWARE)}"}
    ]
    assert (seen["bucket"], seen["scratch"]) == (f"bucket {jobs.BUCKET}", tmp_path)
    assert (seen["offset"], seen["budget_s"], seen["folder"]) == (4, 60.0, f"{QWEN.model}/")


def test_nllb_runs_from_its_converted_folder(tmp_path, monkeypatch):
    seen = _translate(monkeypatch, tmp_path, config.NLLB, 1, Path("nllb"))
    assert seen["translator"] == "NLLB of nllb"
    assert seen["rows"]["made_by"].item().endswith("+".join(jobs.NLLB_SOFTWARE))
    with pytest.raises(CannotRunError, match=r"^NLLB runs from its CTranslate2 conversion\.$"):
        _translate(monkeypatch, tmp_path, config.NLLB, 1)


def test_the_benchmark_reads_its_published_scores_at_one_commit(tmp_path, hub, monkeypatch):
    monkeypatch.setattr(jobs.results, "read_scores", lambda folder, columns: (folder, columns))
    assert jobs._published(tmp_path) == (tmp_path / "hub" / jobs.FOLDER / "scores", None)
    assert hub.calls == [
        ("revision", jobs.REPO),
        ("snapshot", jobs.REPO, MAIN, tmp_path / "hub", [f"{jobs.FOLDER}/scores/**"]),
    ]


def test_a_plan_leaves_out_the_shards_already_to_do_or_done(tmp_path, monkeypatch, capsys):
    scratch, given = tmp_path / "scratch", {}
    scratch.mkdir()
    keys = {name: ["x"] for name in jobs.SEGMENT_KEY}
    segments = pl.DataFrame({"corpus_lang": ["fra_Latn"]})

    def mismatches(found, published):
        given["neural"] = found["neural_covered"].to_list()
        return pl.DataFrame()

    def shards(left, folder, existing, where):
        given.update(existing=existing, where=where)
        return [(where / "a", f"{folder}/a")]

    monkeypatch.setattr(jobs.testsets, "download", lambda folder: given.update(testsets=folder))
    monkeypatch.setattr(jobs.testsets, "segments", lambda folder: segments)
    monkeypatch.setattr(jobs, "_published", lambda _: "published")
    monkeypatch.setattr(jobs, "mismatches", mismatches)
    monkeypatch.setattr(jobs, "kept", lambda published, models: pl.LazyFrame(keys))
    monkeypatch.setattr(jobs.config, "read_models", lambda: pl.DataFrame({"model": [QWEN.model]}))
    monkeypatch.setattr(jobs, "todo", lambda *_: segments)
    monkeypatch.setattr(jobs, "shards", shards)
    bucket: Any = Bucket("work/m/1", "results/m/2", "scored/m/3")
    assert jobs.plan(scratch, bucket) == {QWEN.model: 1}
    assert bucket.created
    assert given == {
        "testsets": scratch / "testsets",
        "neural": [True],
        "existing": {"work/m/1", "results/m/2"},
        "where": scratch,
    }
    assert bucket.sent == [(scratch / "a", f"work/{QWEN.model}/a")]
    assert f"{QWEN.model}: 1 segments to translate" in capsys.readouterr().out
    assert not scratch.exists()


def test_the_benchmark_replaces_its_whole_folder_file_by_file(tmp_path, hub, monkeypatch):
    scratch, out, given = tmp_path / "scratch", tmp_path / "out", {}
    scratch.mkdir()
    old, new = pl.DataFrame({"n": [1]}), pl.DataFrame({"more": [0], "n": [2]})

    def fetch(kind, names, folder):
        given["fetched"] = (kind, names, folder)
        return "scored"

    monkeypatch.setattr(jobs, "_published", lambda _: "published")
    monkeypatch.setattr(jobs, "kept", lambda published, models: old.lazy())
    monkeypatch.setattr(jobs, "fetch", fetch)
    monkeypatch.setattr(jobs, "new_rows", lambda _: new)
    monkeypatch.setattr(jobs, "write_scores", lambda rows, where: given.update(rows=rows["n"].to_list()))
    monkeypatch.setattr(jobs.results, "read_scores", lambda folder: folder)
    monkeypatch.setattr(jobs.card, "write", lambda scores, models, where: given.update(card=(scores, where)))
    assert jobs.assemble(scratch, out) == "the pull request"
    assert given == {
        "fetched": ("scored", [], scratch / "bucket"),
        "rows": [1, 2],
        "card": (out / "scores", out),
    }
    title = "Translation benchmark: rerun and rescored, every model on the same sentences"
    how = {"replaces": ["**"], "path_in_repo": jobs.FOLDER, "per_file": True}
    assert hub.named("publish_snapshot") == [((out, jobs.REPO, title), how)]


# --- The leftovers -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("cuda", "places"), [(True, ["cuda"]), (False, [])])
def test_the_sentence_splitter_is_pinned_and_goes_to_the_gpu_when_there_is_one(
    hub, monkeypatch, cuda, places
):
    made: dict[str, Any] = {}
    moved: list[str] = []

    class SaT:
        def __init__(self, name, **settings):
            made.update(name=name, **settings)

        def half(self):
            return types.SimpleNamespace(to=moved.append)

        def split(self, pages):
            return ([page, "."] for page in pages)

    _module(monkeypatch, "torch", cuda=types.SimpleNamespace(is_available=lambda: cuda))
    _module(monkeypatch, "wtpsplit", SaT=SaT)
    assert leftovers._sat()(["a", "b"]) == [["a", "."], ["b", "."]]
    assert made == {
        "name": leftovers.SAT,
        "tokenizer_name_or_path": Path("cached"),
        "hub_prefix": None,
        "from_pretrained_kwargs": {"revision": leftovers.SAT_REVISION},
    }
    assert moved == places
    files = list(leftovers.XLMR_FILES)
    kind = {"repo_type": "model"}
    assert hub.calls == [("snapshot", leftovers.XLMR, leftovers.XLMR_REVISION, None, files, kind)]


def test_the_leftovers_are_planned_from_the_release_and_staged_in_the_pull_request(
    tmp_path, hub, monkeypatch
):
    given: dict[str, Any] = {}
    unlabelled = pl.DataFrame(
        {"text": ["x", "y"], "status": ["unsplit", "failed"], "failure_reason": ["", ""]}
    )
    _write(tmp_path / "corpus/unlabelled/a.parquet", unlabelled)
    source = leftovers.WIKI[0]
    kept = pl.DataFrame({"id": ["1"], "source": [source], "text": ["old"]})
    _write(tmp_path / f"corpus/data/{source}/fra_Latn/a.parquet", kept)
    hub.listed = frozenset({f"data/{source}/fra_Latn/a.parquet"})

    def rows(unsplit, split, predict, known):
        given.update(unsplit=unsplit.to_dicts(), split=split, predict=predict, known=known)
        return pl.DataFrame({"text": ["new"]})

    monkeypatch.setattr(leftovers, "_sat", lambda: "splitter")
    monkeypatch.setattr(leftovers.models, "GlotLid", lambda: types.SimpleNamespace(predict="predict"))
    monkeypatch.setattr(leftovers, "rows", rows)
    monkeypatch.setattr(leftovers, "edited", lambda table: table)
    monkeypatch.setattr(leftovers, "texts", lambda new, edits: pl.concat([new, edits.select("text")]))
    for _ in range(2):  # a job that starts again writes over its files
        leftovers.plan(5, tmp_path)
    assert given == {
        "unsplit": [{"text": "x"}],
        "split": "splitter",
        "predict": "predict",
        "known": leftovers.known_languages(hub.listed),
    }
    patterns = ["unlabelled/*", *(f"data/{name}/*" for name in leftovers.WIKI)]
    assert hub.named("snapshot")[0] == (leftovers.REPO, RELEASE, tmp_path / "corpus", patterns)
    assert hub.named("list_files")[0] == (leftovers.REPO, RELEASE)
    out = tmp_path / "out"
    files = {
        f"{repair.LEFTOVERS}/{name}.parquet": out / f"{name}.parquet" for name in ("rows", "edits", "texts")
    }
    message = "Leftovers: new rows, edit links stripped, texts to label"
    assert hub.named("add_to_pr")[0] == (leftovers.REPO, 5, files, message)
    assert pl.read_parquet(out / "texts.parquet")["text"].to_list() == ["new", "old"]


# --- The labels --------------------------------------------------------------------------------------------


def _on_gpu(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """``repair.work_on_gpu`` without a GPU: every call, with the texts it was given."""
    asked: list[tuple[Any, ...]] = []

    def work_on_gpu(rnd, todo, out):
        asked.append((rnd, sorted(pl.read_parquet(todo)["text"].to_list()), out))
        _write(out, pl.DataFrame({"generated_tokens": [4]}))
        return 0

    monkeypatch.setattr(repair, "work_on_gpu", work_on_gpu)
    return asked


def test_a_repair_shard_labels_the_failed_texts_and_reads_gemma_s_outputs_again(tmp_path, hub, monkeypatch):
    asked, given = _on_gpu(monkeypatch), {}
    _write(tmp_path / "corpus/unlabelled/a.parquet", TEXTS)

    def again(corpus, index, count, scratch, out):
        given["again"] = (corpus, index, count, scratch, out)
        return out

    monkeypatch.setattr(repair, "_reread_gemma", again)
    monkeypatch.setattr(repair, "failed_texts", lambda table: table)
    repair.shard("gemma4", 0, 1, 5, tmp_path)
    out = tmp_path / "out"
    assert asked == [(repair.ROUNDS["gemma4"], ["a", "b"], out / "gemma4.parquet")]
    assert given["again"] == (RELEASE, 0, 1, tmp_path, out / "reread.parquet")
    names = {kind: repair.staged_name(kind, 0, 1) for kind in ("gemma4", "gemma4-reread")}
    files = {names["gemma4"]: out / "gemma4.parquet", names["gemma4-reread"]: out / "reread.parquet"}
    assert hub.named("add_to_pr") == [(repair.REPO, 5, files, "Repair gemma4 shard 0")]
    assert hub.named("snapshot") == [(repair.REPO, RELEASE, tmp_path / "corpus", ["unlabelled/*"])]

    hub.listed = frozenset(names.values())  # already staged: nothing is labelled twice
    repair.shard("gemma4", 0, 1, 5, tmp_path)
    assert len(asked) == 1


def test_gemma_s_raw_files_of_a_shard_are_read_again_one_at_a_time(tmp_path, hub, monkeypatch):
    names = [f"raw/{n}.parquet" for n in range(4)]
    given: list[Any] = []

    def download(repo, name, revision, folder):
        given.append((repo, name, revision, folder))
        path = folder / name
        outputs = {"text_sha256": [name], "raw_output": ["yes"], "truncated": [False], "more": [0]}
        _write(path, pl.DataFrame(outputs))
        return path

    def reread(raw, parser):
        given.append((raw.columns, parser))
        answer = "reasoned" if raw["text_sha256"].item() == names[1] else None
        row = {"text_sha256": raw["text_sha256"], "decision": "no", "failure": None, "answer": answer}
        return pl.DataFrame(row, schema=repair.REREAD)

    monkeypatch.setattr(hub, "download", download, raising=False)
    monkeypatch.setattr(repair, "PACER", types.SimpleNamespace(wait=lambda: given.append("paced")))
    monkeypatch.setattr(repair, "parquet_files", lambda repo, revision, folder: names)
    monkeypatch.setattr(repair, "reread", reread)
    out = tmp_path / "again.parquet"
    assert repair._reread_gemma(RELEASE, 1, 2, tmp_path, out) == out
    columns = (["text_sha256", "raw_output", "truncated"], repair.GEMMA)
    asked = [
        call
        for name in (names[1], names[3])
        for call in ("paced", (repair.REPO, name, RELEASE, tmp_path / "raw"), columns)
    ]
    assert given == asked
    assert not list((tmp_path / "raw").rglob("*.parquet"))
    left = pl.read_parquet(out)
    assert (left.schema, left["text_sha256"].to_list()) == (repair.REREAD, [names[3]])


def test_the_residual_labels_what_no_staged_verdict_decides(tmp_path, hub, monkeypatch):
    """``read`` is a text of the data whose stored output Gemma's new reading does not decide."""
    asked = _on_gpu(monkeypatch)
    _write(tmp_path / "corpus/unlabelled/a.parquet", TEXTS)
    _write(tmp_path / "corpus/data/s/l/a.parquet", pl.DataFrame({"text": ["read", "decided", "other"]}))
    added = pl.DataFrame({"text_sha256": [sha256_text("new")], "text": ["new"]})
    _write(tmp_path / "staged" / repair.LEFTOVERS / "texts.parquet", added)
    verdicts = {
        "text_sha256": [sha256_text("read"), sha256_text("decided")],
        "decision": ["failed", "yes"],
        "failure": ["truncated", None],
        "answer": [None, "reasoned"],
    }
    staged = pl.DataFrame(verdicts, schema=repair.REREAD)
    _write(tmp_path / "staged" / repair.STAGING / "gemma4-reread" / "a.parquet", staged)
    monkeypatch.setattr(repair, "failed_texts", lambda table: table)
    repair.residual(5, ("lfm25", "gemma4"), 0, 1, tmp_path)
    out = tmp_path / "out"
    assert asked == [
        (repair.ROUNDS["lfm25"], ["a", "b", "new"], out / "lfm25.parquet"),
        (repair.ROUNDS["gemma4"], ["a", "b", "new", "read"], out / "gemma4.parquet"),
    ]
    files = {
        repair.staged_name(f"{key}-residual", 0, 1): out / f"{key}.parquet" for key in ("lfm25", "gemma4")
    }
    assert hub.named("add_to_pr") == [(repair.REPO, 5, files, "Repair residual 0")]
    assert hub.named("snapshot") == [
        (repair.REPO, "refs/pr/5", tmp_path / "staged", [f"{repair.STAGING}/*"]),
        (repair.REPO, RELEASE, tmp_path / "corpus", ["unlabelled/*", "data/*"]),
    ]
    hub.listed = frozenset(files)
    repair.residual(5, ("lfm25", "gemma4"), 0, 1, tmp_path)
    assert len(asked) == 2


def test_a_round_s_mode_is_run_on_the_benchmark_and_reported_with_its_speed(tmp_path, hub, monkeypatch):
    asked, given = _on_gpu(monkeypatch), []
    folder = tmp_path / "benchmark" / repair.BENCHMARK
    _write(folder / "items.parquet", pl.DataFrame({"item_id": ["1"], "sentence": ["a"], "label": ["yes"]}))
    said = pl.DataFrame({"run": ["m"], "item_id": ["1"], "truncated": [False]})
    _write(folder / "predictions.parquet", said)

    def variant(rnd, *, running, draft):
        given.append((rnd, running, draft))
        return "round"

    monkeypatch.setattr(repair, "benchmark_rows", lambda *_: TEXTS.with_columns(cut=False))
    monkeypatch.setattr(
        repair, "benchmark_report", lambda rows, results: {"items": (len(rows), len(results))}
    )
    monkeypatch.setattr(repair, "variant", variant)
    reports = repair.benchmark(["gemma4"], tmp_path, cut_only=False)
    assert given == [(repair.MODES["gemma4"], label_config.MAX_RUNNING_REQUESTS, False)]
    assert asked == [("round", ["a", "b"], tmp_path / "gemma4.parquet")]
    assert reports["gemma4"]["items"] == (2, 1)
    assert reports["gemma4"]["speed"]["seconds"] > 0
    patterns = [f"{repair.BENCHMARK}/*.parquet"]
    where = tmp_path / "benchmark"
    assert hub.calls == [("snapshot", repair.REPO, repair.BENCHMARK_REVISION, where, patterns)]


def test_the_gpu_s_engine_gets_the_round_s_template_and_is_always_shut_down(monkeypatch):
    events: list[Any] = []

    class Engine:
        def __init__(self, *settings):
            events.append(settings)

        def shutdown(self):
            events.append("shut down")

    def work(*args):
        events.append((args[0], args[1], args[3], args[4]))
        raise KeyboardInterrupt

    monkeypatch.setattr(repair.tokenizer, "chat_encoder", lambda *template: template)
    monkeypatch.setattr(repair, "SGLangEngine", Engine)
    monkeypatch.setattr(repair, "work", work)
    rnd = repair.ROUNDS["gemma4"]
    with pytest.raises(KeyboardInterrupt):
        repair.work_on_gpu(rnd, Path("todo"), Path("out"))
    template = (rnd.model, rnd.revision, rnd.template)
    assert events == [
        (rnd.engine, rnd.sampling),
        (Path("todo"), Path("out"), rnd, template),
        "shut down",
    ]


def test_a_sample_of_the_corpus_is_taken_at_one_commit(tmp_path, hub, monkeypatch):
    names = [f"data/s/l/{n}.parquet" for n in range(9)]
    hub.listed = frozenset({*names, "data/readme.md", "polygons/a.parquet"})
    rows = pl.DataFrame({"id": ["1"], "text": ["a"], "landuse": [True], "more": [0]})
    given: list[Any] = []

    def corpus(folder, scratch):
        given.append((folder, scratch))
        return rows.lazy()

    def balanced(found, count, seed):
        given.append((found.columns, count, seed))
        return found

    monkeypatch.setattr(label_jobs.attach, "corpus", corpus)
    monkeypatch.setattr(label_jobs, "balanced", balanced)
    label_jobs._corpus_sample(10, 3, tmp_path)
    assert given == [(tmp_path, tmp_path / "scratch"), (["id", "text", "landuse"], 10, 3)]
    decisions = f"{attach.folder(attach.CURRENT)}/decisions.parquet"
    assert hub.calls == [
        ("revision", label_jobs.REPO),
        ("list_files", label_jobs.REPO, MAIN),
        ("snapshot", label_jobs.REPO, MAIN, tmp_path, [*label_jobs.spread(names, 4), decisions]),
    ]


def test_the_corpus_plan_uses_the_benchmark_s_chat_template(tmp_path, monkeypatch):
    given: list[Any] = []
    monkeypatch.setattr(label_jobs.tokenizer, "chat_encoder", lambda *template: template)
    monkeypatch.setattr(label_jobs, "_corpus_sample", lambda *sample: sample)
    monkeypatch.setattr(label_jobs, "plan", lambda *args: given.append(args))
    bucket: Any = Bucket()
    label_jobs.plan_corpus(bucket, tmp_path, 10, 3)
    template = (label_config.MODEL_ID, label_config.MODEL_REVISION)
    assert given == [((10, 3, tmp_path / "corpus"), bucket, tmp_path, template)]
    assert bucket.created


# --- The maps of the embeddings ----------------------------------------------------------------------------


def test_the_maps_are_computed_from_the_pull_request_and_put_in_the_bucket(tmp_path, hub, monkeypatch):
    given: dict[str, Any] = {}
    name = themes.LANDUSE.name

    def compute(sentences, vectors, work, corpus, *, languages):
        given["computed"] = (sentences, vectors, work, corpus, languages)
        (work / "themes" / name).mkdir(parents=True)
        (work / "themes" / name / "map.json").touch()

    monkeypatch.setattr(pca.attach, "corpus", lambda folder, scratch: (folder, scratch))
    monkeypatch.setattr(pca, "sentence_shards", lambda data, folder, scratch: ((data, folder), scratch))
    monkeypatch.setattr(pca, "pools", lambda *shards: [(name, shards, "vectors", ["fra_Latn"])])
    monkeypatch.setattr(pca.themes, "compute", compute)
    scratch, work, bucket = tmp_path / "scratch", tmp_path / "work", Bucket()
    opened: Any = bucket
    pca.compute(5, scratch, work, opened)
    folder = scratch / "release"
    shards = (((folder, scratch), folder), scratch, folder)
    assert given["computed"] == (shards, "vectors", work, themes.CORPORA[name], ["fra_Latn"])
    decisions = f"{attach.folder(attach.CURRENT)}/decisions.parquet"
    patterns = ["data/*", decisions, "embeddings/*", "embeddings_en/*"]
    assert hub.calls == [("snapshot", pca.REPO, f"head of 5 in {pca.REPO}", folder, patterns)]
    assert bucket.created
    assert bucket.sent == [(work / "themes" / name / "map.json", f"themes/{name}/map.json")]


@pytest.fixture
def card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The making of the card, noted, with two files in the folder of the release."""
    given: dict[str, Any] = {}
    (tmp_path / "out" / "assets").mkdir(parents=True)
    for file in ("README.md", "extra.txt", "assets/map.png"):
        (tmp_path / "out" / file).touch()
    monkeypatch.setattr(pca, "_fetch_counted", lambda *args: given.update(fetched=args))
    monkeypatch.setattr(pca, "fetch_themes", lambda *args: given.update(themes=args))
    monkeypatch.setattr(report, "build_card", lambda layout, repo: given.update(card=(layout, repo)))
    return given


def test_the_maps_of_a_release_are_proposed_with_the_figures_and_the_card_only(tmp_path, hub, card):
    out, work = tmp_path / "out", tmp_path / "work"
    bucket: Any = "bucket"
    assert pca.propose("v5", out, work, bucket) == "the pull request"
    assert card["fetched"] == ("v5", out, work)
    assert card["themes"] == (work, "bucket")
    [(folder, repo, title, drop)] = hub.named("propose")
    assert (folder, repo, title) == (out, pca.REPO, pca.PR_TITLE)
    assert sorted(drop) == sorted({"README.md", "extra.txt", "assets"} - set(pca.KEPT_ON_PR))


def test_the_card_of_a_pull_request_is_committed_to_it_with_its_figures(tmp_path, hub, card):
    out, work = tmp_path / "out", tmp_path / "work"
    bucket: Any = "bucket"
    pca.render(5, out, work, bucket)
    assert card["fetched"] == ("refs/pr/5", out, work)
    files = {"README.md": out / "README.md", "assets/map.png": out / "assets/map.png"}
    assert hub.calls == [("add_to_pr", pca.REPO, 5, files, pca.CARD_MESSAGE)]


# --- The rebuild and the recheck ---------------------------------------------------------------------------


def test_an_extract_is_downloaded_at_its_commit_checked_then_staged(tmp_path, monkeypatch, capsys):
    given: dict[str, Any] = {}
    pbf = tmp_path / "x.osm.pbf"
    pbf.touch()

    def download(*args):
        given["asked"] = args
        return pbf

    def stage(extracted, stem):
        given["staged"] = (extracted, stem)
        return pl.DataFrame({"a": [1, 2]}), pl.DataFrame({"b": [1]})

    monkeypatch.setattr(rebuild.hub, "download", download)
    monkeypatch.setattr(rebuild.geofabrik, "check", lambda paths, index: given.update(checked=(paths, index)))
    monkeypatch.setattr(rebuild.extract, "extract_all", lambda path: f"polygons of {path.name}")
    monkeypatch.setattr(rebuild, "stage", stage)
    work, index = tmp_path / "new" / "work", tmp_path / "index.csv"
    rebuild._stage_extract("x", work, index)
    revision = rebuild.geofabrik.EXTRACTS_REVISION
    assert given == {
        "asked": (rebuild.geofabrik.EXTRACTS, "x.osm.pbf", revision, work / "pbf" / "x"),
        "checked": ([pbf], index),
        "staged": ("polygons of x.osm.pbf", "x"),
    }
    assert "x: 2 candidate polygons, 1 website links" in capsys.readouterr().out


def test_the_rebuild_goes_to_its_pull_request_and_deletes_the_shards_it_replaces(tmp_path, hub, monkeypatch):
    given: dict[str, Any] = {}
    (tmp_path / "out" / "data").mkdir(parents=True)
    (tmp_path / "out" / "data" / "new.parquet").touch()
    hub.listed = frozenset({"data/old.parquet", "README.md"})
    monkeypatch.setattr(rebuild, "stage_all", lambda *args: given.update(staged=args))

    def build(*args):
        given["built"] = args
        return {"problems": given.get("problems", [])}

    monkeypatch.setattr(rebuild, "build", build)
    rebuild.run(5, tmp_path, 2)
    head = f"head of 5 in {rebuild.REPO}"
    assert given["staged"] == (tmp_path, 2)
    assert given["built"] == (5, tmp_path, tmp_path / "texts", tmp_path / "release")
    assert hub.named("snapshot") == [
        (rebuild.REPO, head, tmp_path / "texts", list(rebuild.TEXTS)),
        (rebuild.REPO, f"commit of {rebuild.RELEASE}", tmp_path / "release", ["data/*", "polygons/shapes/*"]),
    ]
    assert hub.named("revision_of") == [(rebuild.REPO, rebuild.RELEASE)]
    assert hub.named("list_files") == [(rebuild.REPO, head)]
    message = "v5.0: data/ and polygons/shapes/ from the extracts"
    operations = (["data/new.parquet"], ["data/old.parquet"])
    assert hub.named("commit_to_pr") == [(rebuild.REPO, 5, operations, message)]

    given["problems"] = ["one", "two"]
    with pytest.raises(SystemExit, match=r"^v5\.0 rebuild: one; two$"):
        rebuild.run(5, tmp_path, 2)
    assert len(hub.named("commit_to_pr")) == 1


def test_a_recheck_commits_the_files_that_changed_and_opens_nothing_when_none_did(
    tmp_path, hub, monkeypatch, capsys
):
    given: list[Any] = []
    names = ["data/s/l/a.parquet", "data/s/l/b.parquet"]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    changed = {"a.parquet": 2, "b.parquet": 0}

    def pool(workers, *, mp_context, initializer):
        given.append((workers, mp_context, initializer))
        return nullcontext(types.SimpleNamespace(map=map))

    monkeypatch.setattr(recheck, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(recheck, "get_context", lambda method: method)
    monkeypatch.setattr(recheck, "_recheck_in_process", lambda path: {"changed": changed[path.name]})
    monkeypatch.setattr(recheck, "totals", lambda counts: {"changed": sum(c["changed"] for c in counts)})
    url = f"https://huggingface.co/datasets/{recheck.REPO}/discussions/9"
    assert recheck.recheck_all(tmp_path, 3) == url
    assert given == [(3, "spawn", recheck._load)]
    assert json.dumps({"changed": 2}) in capsys.readouterr().out
    assert hub.calls == [
        ("revision", recheck.REPO),
        ("snapshot", recheck.REPO, MAIN, tmp_path, ["data/*"]),
        ("open_pull_request", recheck.REPO, recheck.TITLE),
        ("add_to_pr", recheck.REPO, 9, {names[0]: tmp_path / names[0]}, recheck.TITLE),
    ]
    changed["a.parquet"] = 0
    assert recheck.recheck_all(tmp_path, 3) == "no flag changed: nothing to commit"
    assert len(hub.named("open_pull_request")) == 1
