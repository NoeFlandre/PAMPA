"""The jobs around a run: its preparation, its nearest neighbours, its card, and the checks of the code."""

from __future__ import annotations

import shutil
import signal

import polars as pl
from corpus import LIMIT
from lines import cpu, gpu, launcher
from pampa_common.dispatch.launcher import GAPS

from pampa_assessment import settings

GEMMA = "GR_ROOT=gr-eval-gemma ROUND=gemma4-e4b-p2fb4856"


def answer(grid, name):
    """Answer every sentence of a root, with the launcher: scored, not published (HOLD)."""
    (grid.cluster.home() / name / "HOLD").touch()
    grid.job(launcher(name))
    assert (grid.cluster.home() / name / "COLLECTED").exists()


def files(grid, pull):
    """The paths of a pull request on the results."""
    return set(grid.hub.files(settings.RESULTS_DATASET, pull))


def test_a_preparation_killed_halfway_is_done_again(deployed):
    root = deployed.cluster.home() / "gr-eval"
    held = deployed.cluster.serve("eunis_legend_detailed.csv")
    away = held.rename(held.with_suffix(".away"))  # the legend is the last thing it asks for
    failed = deployed.cluster.run(deployed.cluster.submit(cpu("prepare.sh")))
    assert failed.status == 1
    away.rename(held)
    deployed.job(cpu("prepare.sh"))
    assert {path.name for path in root.glob("*.*")} == {
        "pool.parquet", "order.parquet", "legend.parquet", "variant.json",
    }  # fmt: skip
    assert pl.read_parquet(root / "order.parquet").height == LIMIT


def test_a_model_whose_download_was_cut_is_downloaded_again(deployed):
    line = cpu("prepare.sh llm")
    killed = deployed.cluster.run(deployed.cluster.submit(line), kill_at='rm -rf "$BASE/model/.cache"')
    assert killed.status == -signal.SIGKILL
    deployed.job(line)
    for site in ("nancy", "grenoble", "rennes", "sophia"):
        assert (deployed.cluster.home(site) / "gr-eval" / "model" / "model.safetensors").exists()


def test_the_three_eunis_runs_are_published_together(deployed):
    deployed.job(cpu("prepare.sh llm"))
    deployed.job(cpu("prepare.sh llm", GEMMA))
    no = deployed.cluster.home() / "gr-eval-no"
    no.mkdir()
    for name in ("code", "model"):
        (no / name).symlink_to(f"../gr-eval/{name}")
    deployed.job(cpu("run.sh prepare --landuse no", "GR_ROOT=gr-eval-no"))
    deployed.job(cpu("prepare.sh llm", "GR_ROOT=gr-eval-no"))  # its order to every site
    for name in ("gr-eval", "gr-eval-no", "gr-eval-gemma"):
        answer(deployed, name)
    assert deployed.hub.pull_requests(settings.RESULTS_DATASET) == []
    deployed.job(cpu("publish_eunis.sh"))
    assert deployed.hub.pull_requests(settings.RESULTS_DATASET) == ["refs/pr/1"]
    for folder in ("yes/lfm25", "yes/gemma4", "no/lfm25"):
        assert f"eunis/sentences/{folder}/llm/predictions.parquet" in files(deployed, "refs/pr/1")


CHECK = "GR_ROOT=gr-eval-check"
ANSWERS_CHECK = cpu("run.sh answers-check --pool eunis/sentences/yes/lfm25", CHECK)


def test_a_short_run_is_compared_with_the_published_answers(deployed):
    deployed.job(cpu("prepare.sh llm"))
    deployed.job(launcher())
    deployed.hub.merge(settings.RESULTS_DATASET, 1)
    short = f"{CHECK} POOL=eunis/sentences/yes/lfm25 LIMIT={LIMIT // 2}"
    deployed.job(cpu("prepare.sh llm", short))
    deployed.job(launcher("gr-eval-check"))
    root = deployed.cluster.home() / "gr-eval-check"
    assert pl.read_parquet(root / "results" / "*.parquet").height == LIMIT // 2
    assert (root / "COLLECTED").exists()
    assert "PASS: answers with the published classes: 1.0000" in deployed.job(ANSWERS_CHECK).output()
    next((root / "results").iterdir()).unlink()
    missed = deployed.cluster.run(deployed.cluster.submit(ANSWERS_CHECK))
    assert missed.status == 1
    assert "FAIL: texts answered: 0.5000" in missed.output()
    assert deployed.hub.pull_requests(settings.RESULTS_DATASET) == ["refs/pr/1"]


def test_a_short_run_gives_its_broken_item_up_until_it_is_repaired(deployed):
    deployed.job(cpu("prepare.sh llm"))
    deployed.job(launcher())
    deployed.hub.merge(settings.RESULTS_DATASET, 1)
    short = f"{CHECK} POOL=eunis/sentences/yes/lfm25 LIMIT={LIMIT // 2}"
    deployed.job(cpu("prepare.sh llm", f"{short} BROKEN=1"))
    root = deployed.cluster.home() / "gr-eval-check"
    first = deployed.cluster.run(deployed.cluster.submit(launcher(root.name)))
    assert first.status == GAPS, first.output()
    assert "given up, tried again by the next start: item-00001.parquet\n" in first.output()
    assert not (root / "COLLECTED").exists()

    deployed.cluster.run(deployed.cluster.submit(cpu("prepare.sh llm", short)))
    again = deployed.cluster.run(deployed.cluster.submit(launcher(root.name)))
    assert again.status == 0, again.output()
    assert deployed.cluster.run(deployed.cluster.submit(ANSWERS_CHECK)).status == 0
    assert deployed.hub.pull_requests(settings.RESULTS_DATASET) == ["refs/pr/1"]


def test_a_short_run_never_replaces_the_sample_of_another(deployed):
    deployed.job(cpu("prepare.sh"))
    line = cpu("prepare.sh", "POOL=eunis/sentences/yes/lfm25")
    refused = deployed.cluster.run(deployed.cluster.submit(line))
    assert refused.status == 2
    assert not (deployed.cluster.home() / "gr-eval" / "HOLD").exists()


def test_the_nearest_neighbours_come_home_and_are_published(deployed):
    home = deployed.cluster.home() / "gr-eval"
    deployed.job(cpu("prepare.sh"))
    deployed.job(gpu("knn.sh"))
    assert (home / "knn" / "neighbours.parquet").exists()
    assert (home / "knn_places" / "metrics.parquet").exists()
    deployed.job(cpu("knn_geo.sh --pool eunis/sentences/yes/lfm25"))
    assert "eunis/sentences/yes/lfm25/location/metrics.parquet" in files(deployed, "refs/pr/1")


def test_the_checks_run_on_a_copy_of_the_repository(deployed):
    ran = deployed.job(cpu("check.sh"))
    assert f"make check in /tmp/gr-check-{ran.id}/repo/packages/assessment\nALL CHECKS PASSED" in ran.output()


def test_a_site_that_cannot_be_deployed_is_named(deployed):
    shutil.rmtree(deployed.cluster.home("rennes") / "gr-eval" / "repo" / ".git" / "refs")
    script = deployed.code / "packages" / "assessment" / "scripts" / "g5k" / "deploy.sh"
    done = deployed.cluster.shell(f"bash {script} login main")
    assert "NOT deployed to rennes" in done.stdout, done.stdout


def test_two_runs_at_once_keep_to_their_own_workers(deployed):
    deployed.job(cpu("prepare.sh llm"))
    deployed.job(cpu("prepare.sh llm", GEMMA))
    homes = {name: deployed.cluster.home() / name for name in ("gr-eval", "gr-eval-gemma")}
    for name, home in homes.items():
        (home / "HOLD").touch()
        deployed.cluster.submit(launcher(name))
    deployed.cluster.run_queue()
    for name, home in homes.items():
        assert (home / "COLLECTED").exists()
        assert pl.read_parquet(home / "results" / "*.parquet")["id"].n_unique() == LIMIT
        own = [job for job in deployed.cluster.jobs() if job.name.startswith(f"pampa-assessment-{name}.")]
        workers = [job for job in own if not job.name.endswith(".launcher")]
        assert workers
        assert all(f"{name}/code/scripts/g5k/worker.sh" in job.command for job in workers)
