import json
from pathlib import Path

import polars as pl
from typer.testing import CliRunner

from pampa_corpus import cli, hub
from pampa_corpus.publish import report

runner = CliRunner()


def test_translate_commands_call_their_jobs(tmp_path, monkeypatch, capsys):

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda: "bucket")
    monkeypatch.setattr(
        cli.translation,
        "plan_all",
        lambda scratch, workers, unit, rev: calls.append(("plan", scratch, workers, unit, rev)),
    )
    monkeypatch.setattr(cli.hub, "pull_request_revision", lambda repo, pr: f"{repo}#{pr}")
    monkeypatch.setattr(cli.fill, "fill_all", lambda pr, b, o, s: calls.append(("fill", pr, b, o, s)) or 4)
    monkeypatch.setattr(cli.recheck, "recheck_all", lambda s, w: calls.append(("recheck", s, w)) or "url")
    monkeypatch.setattr(cli.translation, "pending", lambda bucket: f"pending {bucket}")
    monkeypatch.setattr(cli.translation, "translate", lambda s, o, b: calls.append(("work", s, o, b)) or 3)
    monkeypatch.setattr(cli.translation, "assemble_all", lambda o, w, s: calls.append(("assemble", o, w, s)))
    monkeypatch.setattr(
        report, "build_card", lambda layout, repo: calls.append(("card", repo)) or "README.md"
    )
    monkeypatch.setattr(cli.translation, "upload_model", lambda f, b: calls.append(("model", f, b)))
    monkeypatch.setattr(cli.translation, "propose", lambda o: f"pr {o}")
    runner = CliRunner()
    assert (
        runner.invoke(
            cli.app, ["translate-plan", "--scratch", "s", "--workers", "2", "--unit", "a"]
        ).exit_code
        == 0
    )
    assert runner.invoke(cli.app, ["translate-plan", "--pr", "8"]).exit_code == 0
    assert runner.invoke(cli.app, ["translate-fill", "--pr", "8"]).output == "4 files filled\n"
    assert runner.invoke(cli.app, ["translate-recheck", "--scratch", "s", "--workers", "3"]).output == "url\n"
    assert runner.invoke(cli.app, ["translate-pending"]).output == "pending bucket\n"
    work = runner.invoke(cli.app, ["translate-work", "--scratch", "s", "--offset", "7", "--minutes", "2"])
    assert work.output == "3 shards translated\n"
    assert (
        runner.invoke(cli.app, ["translate-assemble", "--work", "w", "--out", "o", "--scratch", "s"]).output
        == "README.md\npr o\n"
    )
    assert runner.invoke(cli.app, ["translate-upload-model", "m"]).exit_code == 0
    assert calls == [
        ("plan", Path("s"), 2, ["a"], None),
        ("plan", Path("/tmp/pampa-plan"), 8, None, f"{cli.REPO}#8"),
        ("fill", 8, "bucket", Path("/tmp/pampa-out"), Path("/tmp/pampa-assemble")),
        ("recheck", Path("s"), 3),
        ("work", Path("s"), 7, 120.0),
        ("assemble", Path("o"), Path("w"), Path("s")),
        ("card", cli.REPO),
        ("model", Path("m"), "bucket"),
    ]


def test_embed_commands_call_their_jobs(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(
        cli.embedding, "plan", lambda pr, s, b, f: calls.append(("plan", pr, s, b, f)) or {"n": 5}
    )
    monkeypatch.setattr(cli.embedding, "pending", lambda bucket: f"pending {bucket}")
    monkeypatch.setattr(cli.embedding, "work", lambda s, o, b: calls.append(("work", s, o, b)) or 3)
    monkeypatch.setattr(cli.embedding, "fill", lambda pr, s, b, f: calls.append(("fill", pr, s, b, f)))
    runner = CliRunner()
    bucket = f"bucket {cli.embedding.BUCKET}"
    assert runner.invoke(cli.app, ["embed-plan", "--pr", "4"]).output == '{\n  "n": 5\n}\n'
    assert runner.invoke(cli.app, ["embed-pending"]).output == f"pending {bucket}\n"
    work = runner.invoke(cli.app, ["embed-work", "--scratch", "s", "--offset", "7", "--minutes", "2"])
    assert work.output == "3 shards embedded\n"
    assert runner.invoke(cli.app, ["embed-work"]).exit_code == 0
    assert runner.invoke(cli.app, ["embed-fill", "--pr", "4", "--folder", "embeddings"]).exit_code == 0
    assert runner.invoke(cli.app, ["embed-fill", "--pr", "4", "--folder", "other"]).exit_code == 2
    assert calls == [
        ("plan", 4, Path("/tmp/pampa-embed-plan"), bucket, cli.embedding.FOLDERS),
        ("work", Path("s"), 7, 120.0),
        ("work", Path("/tmp/pampa-embed"), 0, 3000.0),
        ("fill", 4, Path("/tmp/pampa-embed-fill"), bucket, ("embeddings",)),
    ]


def test_pca_commands_call_their_jobs(monkeypatch):

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(cli.pca, "compute", lambda n, s, w, b: calls.append(("compute", n, s, w, b)))
    monkeypatch.setattr(cli.pca, "propose", lambda o, w, b: calls.append(("propose", o, w, b)) or "pr")
    monkeypatch.setattr(cli.pca, "render", lambda n, o, w, b: calls.append(("render", n, o, w, b)))
    runner = CliRunner()
    bucket = f"bucket {cli.pca.BUCKET}"
    assert (
        runner.invoke(cli.app, ["pca-compute", "--pr", "31", "--scratch", "s", "--work", "w"]).exit_code == 0
    )
    assert runner.invoke(cli.app, ["pca-propose", "--out", "o", "--work", "w"]).output == "pr\n"
    assert runner.invoke(cli.app, ["card-render", "--pr", "27", "--out", "o", "--work", "w"]).exit_code == 0
    assert calls == [
        ("compute", 31, Path("s"), Path("w"), bucket),
        ("propose", Path("o"), Path("w"), bucket),
        ("render", 27, Path("o"), Path("w"), bucket),
    ]


def test_repair_commands_call_their_jobs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "open_pull_request", lambda repo, title: calls.append(("open", repo)) or 9)
    monkeypatch.setattr(cli.repair, "shard", lambda *a: calls.append(("shard", *a)))
    monkeypatch.setattr(
        cli.repair,
        "benchmark",
        lambda modes, scratch, cut_only, limit, running, draft: {
            "modes": modes,
            "cut": cut_only,
            "limit": limit,
            "running": running,
            "draft": draft,
        },
    )
    assert runner.invoke(cli.app, ["repair-open"]).output == "9\n"
    args = [
        "repair-shard",
        "--pr",
        "9",
        "--index",
        "1",
        "--count",
        "4",
        "--round",
        "gemma4",
        "--scratch",
        str(tmp_path),
    ]
    assert runner.invoke(cli.app, args).exit_code == 0
    assert calls == [("open", cli.REPO), ("shard", "gemma4", 1, 4, 9, tmp_path)]
    scored = runner.invoke(
        cli.app, ["repair-benchmark", "--mode", "gemma4", "--mode", "gemma4-direct", "--cut-only"]
    )
    assert json.loads(scored.output) == {
        "modes": ["gemma4", "gemma4-direct"],
        "cut": True,
        "limit": None,
        "running": 64,
        "draft": False,
    }
    canary = ["repair-benchmark", "--mode", "gemma4", "--limit", "2000", "--draft"]
    canary += ["--max-running-requests", "0"]
    scored = runner.invoke(cli.app, canary)
    assert json.loads(scored.output) == {
        "modes": ["gemma4"],
        "cut": False,
        "limit": 2000,
        "running": None,  # 0: the engine's own
        "draft": True,
    }


def test_repair_residual_calls_its_job(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.repair, "residual", lambda *a: calls.append(("residual", *a)))
    residual = [
        "repair-residual",
        "--pr",
        "9",
        "--round",
        "gemma4",
        "--round",
        "lfm25",
        "--scratch",
        str(tmp_path),
    ]
    assert runner.invoke(cli.app, residual).exit_code == 0
    assert calls == [("residual", 9, ["gemma4", "lfm25"], 0, 1, tmp_path)]


def test_leftovers_commands_call_their_jobs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.leftovers, "plan", lambda *a: calls.append(("plan", *a)))
    monkeypatch.setattr(cli.leftovers, "shard", lambda *a: calls.append(("shard", *a)))
    assert runner.invoke(cli.app, ["leftovers-plan", "--pr", "9", "--scratch", str(tmp_path)]).exit_code == 0
    args = ["leftovers-shard", "--round", "gemma4", "--pr", "9", "--index", "1", "--count", "4"]
    assert runner.invoke(cli.app, [*args, "--scratch", str(tmp_path)]).exit_code == 0
    assert calls == [("plan", 9, tmp_path), ("shard", "gemma4", 1, 4, 9, tmp_path)]


def test_text_lengths_reads_texts_at_the_revision_and_writes_the_json(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.lengths, "main", lambda *a: calls.append(a) or a[1])
    out = tmp_path / "lengths.json"
    result = runner.invoke(cli.app, ["text-lengths", "--revision", "refs/pr/31", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert calls == [("refs/pr/31", out, Path("/tmp/pampa-text-lengths"))]


def test_relevance_pareto_draws_the_hub_runs(tmp_path, monkeypatch):
    results = tmp_path / "runs.parquet"
    pl.DataFrame(
        {
            "run": ["Qwen/Qwen3.5-9B", "Qwen/Qwen3-0.6B"],
            "model_id": ["Qwen/Qwen3.5-9B", "Qwen/Qwen3-0.6B"],
            "language_count": [85, 85],
            "balanced_accuracy_macro": [0.78, 0.5],
        }
    ).write_parquet(results)
    monkeypatch.setattr(cli.hub, "revision", lambda repo: "abc")
    monkeypatch.setattr(
        cli.hub, "download", lambda repo, path, rev: results if path == cli.pareto.RUNS else None
    )
    out = tmp_path / "pareto.png"
    result = runner.invoke(cli.app, ["relevance-pareto", "--out", str(out)])
    assert result.output == f"{out}\n"
    assert out.read_bytes().startswith(b"\x89PNG")


def test_benchmark_commands_call_their_jobs(tmp_path, monkeypatch):
    calls = []
    benchmark = cli.benchmark
    monkeypatch.setattr(benchmark, "plan", lambda scratch: {"m": 3})
    monkeypatch.setattr(benchmark, "translate", lambda *a: calls.append(("translate", *a)) or 2)
    monkeypatch.setattr(benchmark, "fetch", lambda prefix, models, dest: [dest / prefix / m for m in models])
    monkeypatch.setattr(benchmark, "put", lambda folder, prefix: calls.append(("put", folder, prefix)))
    monkeypatch.setattr(benchmark, "assemble", lambda scratch, out: "https://pr")
    assert runner.invoke(cli.app, ["benchmark-plan"]).output == "m: 3\n"
    result = runner.invoke(cli.app, ["benchmark-translate", "--model", "m", "--minutes", "1", "--nllb", "x"])
    assert result.output == "2 shards translated\n"
    assert calls[0] == ("translate", "m", Path("/tmp/pampa-benchmark"), 0, 60.0, Path("x"))
    result = runner.invoke(cli.app, ["benchmark-fetch", "results", str(tmp_path), "--model", "a"])
    assert result.output == f"{tmp_path / 'results' / 'a'}\n"
    runner.invoke(cli.app, ["benchmark-put", str(tmp_path), "scored"])
    assert calls[1] == ("put", tmp_path, "scored")
    assert runner.invoke(cli.app, ["benchmark-assemble"]).output == "https://pr\n"


def test_relevance_fold_lists_the_files_and_the_readme_then_fails_on_a_lost_value(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.relevance, "fold", lambda old, new: [new / "runs.parquet"])
    monkeypatch.setattr(cli.relevance_card, "write", lambda new: new / "README.md")
    monkeypatch.setattr(cli.relevance, "lost", lambda old, new: [])
    result = runner.invoke(cli.app, ["relevance-fold", "old", str(tmp_path)])
    assert (result.exit_code, result.output) == (
        0,
        f"{tmp_path / 'runs.parquet'}\n{tmp_path / 'README.md'}\n",
    )
    monkeypatch.setattr(cli.relevance, "lost", lambda old, new: ["items.parquet changed"])
    result = runner.invoke(cli.app, ["relevance-fold", "old", str(tmp_path)])
    assert result.exit_code == 1
    assert "lost: items.parquet changed" in result.output
