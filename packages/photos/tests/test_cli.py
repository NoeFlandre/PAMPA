import importlib
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest
from pampa_common.cli import Part
from typer.main import get_command
from typer.testing import CliRunner

from pampa_photos import cli, hub
from pampa_photos.caption import worker
from pampa_photos.g5k import dispatch
from pampa_photos.publish import explorer
from pampa_photos.shards import Share

RUNNER = CliRunner()


def invoke(*args: str):
    return RUNNER.invoke(cli.app, list(args))


def command_names() -> list[str]:
    group = get_command(cli.app)
    return [
        f"{name} {sub}" if hasattr(command, "commands") else name
        for name, command in group.commands.items()  # ty: ignore[missing-attribute]
        for sub in (getattr(command, "commands", None) or [""])
    ]


def spy(monkeypatch, module: str, attr: str = "main") -> list[dict[str, Any]]:
    """Replace a step's function with one that records its keyword arguments."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        importlib.import_module(f"pampa_photos.{module}"), attr, lambda **kwargs: calls.append(kwargs)
    )
    return calls


# --- Discovery ---------------------------------------------------------------------------------------


def test_help_lists_every_command():
    result = invoke("--help")
    assert result.exit_code == 0
    for name in command_names():
        assert name.split()[0] in result.output


def test_no_arguments_shows_the_help():
    result = invoke()
    assert "Usage:" in result.output
    assert "manifest" in result.output


def test_every_command_has_a_summary():
    group = get_command(cli.app)
    for name, command in group.commands.items():  # ty: ignore[missing-attribute]
        assert command.help, name


def test_the_pipeline_page_lists_every_command_and_no_other():
    page = (Path(__file__).parents[1] / "docs" / "pipeline.md").read_text()
    block = page.split("```", 2)[1]
    named = [line.split("  ")[0] for line in block.splitlines() if line and not line.startswith((" ", "#"))]
    assert sorted(named) == sorted(get_command(cli.app).commands)  # ty: ignore[missing-attribute]


def test_python_m_pampa_photos_runs_the_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pampa_photos", "--help"])
    with pytest.raises(SystemExit) as exit_:
        runpy.run_module("pampa_photos", run_name="__main__", alter_sys=True)
    assert exit_.value.code == 0
    assert "manifest" in capsys.readouterr().out


# --- Each command passes its options to its step ------------------------------------------------------

NO_OPTIONS = [
    ("manifest", "fetch.manifest", "main"),
    ("landscape", "fetch.landscape", "main"),
    ("landscape-embeddings", "embed.landscape_embeddings", "main"),
    ("index", "fetch.index", "main"),
    ("verify", "publish.verify", "main"),
]


@pytest.mark.parametrize(("command", "module", "attr"), NO_OPTIONS)
def test_a_command_without_options_runs_its_step(monkeypatch, command, module, attr):
    calls = spy(monkeypatch, module, attr)
    assert invoke(command).exit_code == 0
    assert calls == [{}]


@pytest.mark.parametrize(("command", "module", "attr"), NO_OPTIONS)
def test_a_command_without_options_refuses_them(monkeypatch, command, module, attr):
    spy(monkeypatch, module, attr)
    assert invoke(command, "--source", "flickr").exit_code == 2


WORK = Path("w")
WITH_OPTIONS = [
    (["fetch", "--source", "flickr"], "fetch.photos", "main", {"source": "flickr", "workers": 8}),
    (
        ["fetch", "--source", "flickr", "--workers", "2"],
        "fetch.photos",
        "main",
        {"source": "flickr", "workers": 2},
    ),
    (
        ["caption-pca", "--source", "flickr"],
        "publish.caption_pca",
        "main",
        {"source": "flickr", "model": "gemma4"},
    ),
    (
        [
            "caption-embed",
            "--source",
            "flickr",
            "--model",
            "lfm3_vl",
            "--part",
            "1/4",
            "--budget-minutes",
            "5",
        ],
        "caption.caption_embed",
        "main",
        {"source": "flickr", "model": "lfm3_vl", "share": Share(Part(1, 4), 5.0)},
    ),
    (
        ["embed", "--source", "mapillary", "--part", "0/8", "--budget-minutes", "200", "--reverse"],
        "embed.images",
        "main",
        {"source": "mapillary", "share": Share(Part(0, 8), 200.0, reverse=True)},
    ),
    (
        ["embed", "--source", "mapillary"],
        "embed.images",
        "main",
        {"source": "mapillary", "share": Share(Part(0, 1))},
    ),
    (["cap"], "curate.cap", "main", {"out": Path("work/cap")}),
    (["cap", "--out", "x"], "curate.cap", "main", {"out": Path("x")}),
    (["rewrite-cap", "--part", "2/3"], "curate.rewrite", "main", {"part": Part(2, 3), "only_index": False}),
    (["rewrite-cap", "--only-index"], "curate.rewrite", "main", {"part": Part(0, 1), "only_index": True}),
    (["private", "--part", "1/4"], "curate.private", "main", {"part": Part(1, 4), "check_only": False}),
    (["private", "--check"], "curate.private", "main", {"part": Part(0, 1), "check_only": True}),
    (
        [
            "caption-embed-queue",
            "--work",
            "w",
            "--job",
            "7",
            "--model",
            "gemma4",
            "--model-dir",
            "m",
            "--budget-minutes",
            "30",
        ],
        "caption.caption_embed",
        "queue_main",
        {
            "work_dir": WORK,
            "job": "7",
            "model": "gemma4",
            "model_dir": Path("m"),
            "budget_minutes": 30.0,
        },
    ),
    (
        [
            "caption",
            "--work",
            "w",
            "--job",
            "7",
            "--model-dir",
            "m",
            "--gpu-memory-gb",
            "80",
            "--budget-minutes",
            "60",
            "--model",
            "lfm",
            "--code-commit",
            "abc",
        ],
        "caption.worker",
        "main",
        {
            "options": worker.Options(
                work_dir=WORK,
                job="7",
                model_dir=Path("m"),
                gpu_memory_gb=80.0,
                budget_minutes=60.0,
                model="lfm",
                prompt_version="caption-v2",
                max_new_tokens=1024,
                code_commit="abc",
            )
        },
    ),
    (["shape"], "curate.shape", "main", {}),
    (["location"], "curate.shape", "locate", {}),
    (["polygons"], "curate.polygons", "main", {}),
    (["caption-similarity"], "curate.shape", "compare_captions", {}),
    (["caption-agreement"], "publish.caption_agreement", "main", {}),
    (["caption-counts"], "publish.caption_counts", "main", {}),
    (["mapillary-fetch", "--limit", "5"], "fetch.mapillary_fetch", "main", {"limit": 5}),
    (
        ["landscape-score", "--source", "flickr"],
        "embed.landscape_score",
        "main",
        {"source": "flickr", "thresholds": False, "calibrate": False},
    ),
    (
        ["landscape-mosaic", "preview"],
        "publish.landscape_mosaic",
        "preview_main",
        {"out": Path("work/preview")},
    ),
    (
        ["landscape-mosaic", "publish", "--source", "flickr"],
        "publish.landscape_mosaic",
        "publish_main",
        {"source": "flickr"},
    ),
    (["maps"], "publish.maps", "main", {"source": None}),
    (["maps", "--source", "inaturalist"], "publish.maps", "main", {"source": "inaturalist"}),
    (["card", "--no-publish"], "publish.card", "main", {"publish": False}),
    (["card"], "publish.card", "main", {"publish": True}),
]


@pytest.mark.parametrize(("argv", "module", "attr", "expected"), WITH_OPTIONS)
def test_a_command_passes_its_options_to_its_step(monkeypatch, argv, module, attr, expected):
    calls = spy(monkeypatch, module, attr)
    result = invoke(*argv)
    assert result.exit_code == 0, result.output
    assert calls == [expected]


def test_explorer_passes_its_step_and_options(monkeypatch):
    calls = spy(monkeypatch, "publish.explorer")
    result = invoke("explorer", "plan", "--revision", "abc", "--part", "1/2", "--code-only")
    assert result.exit_code == 0, result.output
    [call] = calls
    assert call["step"] == "plan"
    options = call["options"]
    assert (options.revision, options.part, options.code_only, options.parts) == ("abc", Part(1, 2), True, 8)


def test_open_pr_prints_only_the_name_of_the_pull_request(monkeypatch):
    monkeypatch.setattr(hub, "open_pull_request", lambda title: f"refs/pr/{len(title)}")
    assert invoke("open-pr", "Captions").output == "refs/pr/8\n"  # dispatch.sh keeps it in a file


def test_dispatch_passes_its_options_and_exits_with_the_launchers_status(monkeypatch):
    calls = []
    monkeypatch.setattr("pampa_photos.g5k.dispatch.main", lambda **options: calls.append(options) or 3)
    monkeypatch.setenv("CODE_COMMIT", "abc")
    result = invoke("dispatch", "--site", "nancy", "--budget-minutes", "700", "--work", "s")
    assert result.exit_code == 3, result.output
    assert calls == [
        {
            "options": dispatch.Options(
                site="nancy",
                budget_minutes=700.0,
                stage=Path("s"),
                model="lfm",
                poll_seconds=60.0,
                code_dir=Path.home() / "pampa",
                home=Path.home(),
                code_commit="abc",
                trial="",
            )
        }
    ]


# --- Usage errors exit 2 ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["nope"],
        ["fetch"],  # --source is required
        ["fetch", "--source", "nowhere"],
        ["embed", "--source", "flickr", "--part", "4/4"],
        ["embed", "--source", "flickr", "--part", "x"],
        ["explorer", "nope", "--revision", "abc"],
    ],
)
def test_a_usage_error_exits_2(monkeypatch, argv):
    for module in ("fetch.photos", "embed.images", "curate.shape", "publish.explorer"):
        spy(monkeypatch, module)
    result = invoke(*argv)
    assert result.exit_code == 2, result.output


def test_a_bad_part_says_what_is_expected(monkeypatch):
    spy(monkeypatch, "embed.images")
    assert "expected K/N with 0 <= K < N" in invoke("embed", "--source", "flickr", "--part", "4/4").output


# --- Exit status of the steps -------------------------------------------------------------------------


@pytest.mark.parametrize("code", [1, 3, 4])
def test_a_step_exit_status_is_the_command_exit_status(monkeypatch, code):
    def stop(**_kwargs):
        raise SystemExit(code)

    monkeypatch.setattr(importlib.import_module("pampa_photos.publish.verify"), "main", stop)
    assert invoke("verify").exit_code == code


def test_a_failing_step_exits_1(monkeypatch):
    def fail(**_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(importlib.import_module("pampa_photos.fetch.index"), "main", fail)
    assert invoke("index").exit_code == 1


def test_help_never_reaches_the_hub(monkeypatch):
    monkeypatch.setattr(hub, "connect", lambda: pytest.fail("--help reached the Hub"))
    for name in command_names():
        assert invoke(*name.split(), "--help").exit_code == 0, name


def test_the_explorer_names_match_the_explorer():
    assert (*explorer.STEPS, "all") == cli.EXPLORER_STEPS
    assert (cli.EXPLORER_SPACE, cli.EXPLORER_SAMPLE_REPO) == (explorer.SPACE, explorer.SAMPLE_REPO)


@pytest.mark.parametrize(
    ("argv", "module", "ok"),
    [
        (
            ["embed", "--source", "inaturalist"],
            "embed.images",
            False,
        ),  # the landscape subset has its own embeddings
        *[
            (["embed", "--source", s], "embed.images", True)
            for s in ("wikimedia", "iwildcam", "snapshotusa", "wildobs")
        ],
        (["caption-embed", "--source", "inaturalist"], "caption.caption_embed", True),
        (["landscape-score", "--source", "inaturalist"], "embed.landscape_score", True),
        (["landscape-score", "--source", "kartaview"], "embed.landscape_score", False),
        (["maps", "--source", "wildobs"], "publish.maps", True),
        (["maps", "--source", "unknown"], "publish.maps", False),
    ],
)
def test_the_sources_each_command_takes(monkeypatch, argv, module, ok):
    spy(monkeypatch, module)
    assert invoke(*argv).exit_code == (0 if ok else 2)


def test_mapillary_fetch_asks_for_2000_photos_by_default(monkeypatch):
    calls = spy(monkeypatch, "fetch.mapillary_fetch")
    invoke("mapillary-fetch")
    assert calls == [{"limit": 2000}]


def test_landscape_mosaic_needs_a_mode():
    assert "preview" in invoke("landscape-mosaic").output
