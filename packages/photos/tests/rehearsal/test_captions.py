"""The caption run: the launcher, the workers it submits to every site, and the card at the end."""

import re
import signal

import photos
import pyarrow.parquet as pq
import pytest
from pampa_common.dispatch.launcher import GAPS
from pampa_common.dispatch.worksite import MAX_CRASHES, WorkSite

from pampa_photos import layout
from pampa_photos.caption import worker as caption
from pampa_photos.g5k import models
from pampa_photos.hub import REPO

START = "bash pampa/scripts/g5k/dispatch.sh start"
LOGS = "-O pampa-logs/PAMPA-Photos/%jobid%.out -E pampa-logs/PAMPA-Photos/%jobid%.err"
VECTORS = f"caption_embeddings/{layout.LFM}"


def launcher(dataset):
    """Start the run from the frontend, and return the first launcher job."""
    return dataset.cluster.submit(START)


def assert_complete(dataset):
    """One pull request holds the vectors of every caption, each committed once, and the card made last."""
    hub = dataset.hub
    assert hub.pull_requests(REPO) == ["refs/pr/1"]
    files = hub.files(REPO, "refs/pr/1")
    assert {path for path in files if path.startswith(VECTORS)} == {f"{VECTORS}/{s}" for s in photos.PHOTOS}
    for shard, names in photos.PHOTOS.items():
        found = photos.rows(hub.read(REPO, f"{VECTORS}/{shard}", "refs/pr/1"))
        assert [row["photo_id"] for row in found] == names
    *vectors, card = hub.messages(REPO, "refs/pr/1")
    assert sum(int(re.findall(r"\d+", message)[0]) for message in vectors) == len(photos.PHOTOS)
    assert card == "Update the dataset card"
    assert dataset.cluster.jobs("Waiting", "Running") == []


def workers(dataset):
    """The jobs on GPUs."""
    return [job for job in dataset.cluster.jobs() if job.gpu]


def outputs(jobs):
    """What failed jobs printed."""
    return "\n".join(f"{job.site} {job.name}: {job.output()}" for job in jobs)


def test_one_command_embeds_every_caption_on_every_site(dataset):
    launcher(dataset)
    ran = dataset.cluster.run_queue()
    assert [job for job in dataset.cluster.jobs("Terminated") if job.status] == [], outputs(ran)
    assert_complete(dataset)
    assert all(re.search(r" [0-9a-f]{40} lfm-embed$", job.command) for job in workers(dataset))


def test_start_leaves_a_running_launcher_alone(dataset):
    first = launcher(dataset)
    again = dataset.cluster.shell(START)
    assert "is already waiting" in again.stdout
    assert str(first.id) in again.stdout
    assert len(dataset.cluster.jobs()) == 1


def test_no_job_is_queued_when_the_commit_of_the_code_is_unknown(dataset):
    (dataset.cluster.home() / "pampa-repo" / ".git").rename(dataset.cluster.home() / "gone")
    assert dataset.cluster.shell(START).returncode != 0
    assert dataset.cluster.jobs() == []


def test_the_next_launcher_takes_over_from_one_killed_once_its_vectors_are_on_the_hub(dataset):
    killed = dataset.cluster.run(launcher(dataset), kill_after=2)  # the pull request, then the vectors
    assert killed.status == -signal.SIGKILL, killed.output()
    dataset.cluster.run_queue()
    assert_complete(dataset)


def test_the_run_survives_a_lost_worker_and_the_end_of_the_walltime(dataset):
    dataset.cluster.lose_next_gpu_job()
    killed = dataset.cluster.run(launcher(dataset), walltime=200)
    assert killed.status == -signal.SIGKILL, killed.output()
    dataset.cluster.run_queue()
    assert_complete(dataset)
    assert -signal.SIGKILL in {job.status for job in workers(dataset)}


def test_a_shard_that_crashes_its_workers_is_given_up_until_the_next_start(dataset):
    dataset.cluster.crash_gpu_jobs("photo m2.")
    first = dataset.cluster.run(launcher(dataset))
    assert first.status == GAPS, first.output()
    assert "given up, tried again by the next start: mapillary/shard-00000.parquet\n" in first.output()
    assert sum(job.status != 0 for job in workers(dataset) if job.state == "Terminated") == MAX_CRASHES
    files = dataset.hub.files(REPO, "refs/pr/1")
    assert len([path for path in files if path.startswith(VECTORS)]) == len(photos.PHOTOS) - 1
    assert not [job for job in dataset.cluster.jobs() if job.name == "pampa-photos-card"]

    dataset.cluster.crash_gpu_jobs("")
    launcher(dataset)
    dataset.cluster.run_queue()
    assert_complete(dataset)


def test_a_trial_captions_published_shards_and_writes_nothing_to_the_hub(dataset):
    work = dataset.cluster.home() / "pampa-work"
    work.mkdir()
    (work / "TRIAL").write_text("lfm flickr/shard-00000.parquet flickr/no-such-shard.parquet")
    first = dataset.cluster.run(launcher(dataset))
    assert first.status == GAPS, first.output()
    assert "given up, tried again by the next start: flickr/no-such-shard.parquet\n" in first.output()
    assert sum(job.status != 0 for job in workers(dataset) if job.state == "Terminated") == MAX_CRASHES
    kept = [str(path.relative_to(work)) for path in (work / "trial").rglob("*.parquet")]
    assert kept == ["trial/lfm/flickr/shard-00000.parquet"]
    assert dataset.hub.pull_requests(REPO) == []
    assert not [job for job in dataset.cluster.jobs() if job.name == "pampa-photos-card"]


def test_a_trial_that_names_no_shard_stops(dataset):
    (dataset.cluster.home() / "pampa-work").mkdir()
    (dataset.cluster.home() / "pampa-work" / "TRIAL").write_text("lfm\n")
    run = dataset.cluster.run(launcher(dataset))
    assert run.status == 1
    assert "must hold: MODEL SHARD SHARD..." in run.output()


def test_a_site_whose_home_is_full_is_left_alone(dataset):
    dataset.cluster.fill_home("rennes", 24)
    launcher(dataset)
    dataset.cluster.run_queue()
    assert_complete(dataset)
    assert not [job for job in dataset.cluster.jobs() if job.site == "rennes"]


@pytest.mark.parametrize("name", models.CAPTIONERS)
def test_a_worker_captions_the_photos_of_its_queue(dataset, name):
    commit = dataset.cluster.shell("git -C pampa-repo rev-parse HEAD").stdout.strip()
    work = WorkSite(dataset.cluster.home() / "pampa-work")
    work.enqueue(photos.PHOTOS)
    command = f"bash pampa/scripts/g5k/caption_worker.sh 220 {commit} {name}"
    worker = dataset.cluster.run(dataset.cluster.submit(f'oarsub -l gpu=1,walltime=4:00 {LOGS} "{command}"'))
    assert worker.status == 0, worker.output()
    site = work.snapshot()
    assert (site["queue"], site["claimed"], site["outbox"]) == ([], {}, sorted(photos.PHOTOS))
    for shard, names in photos.PHOTOS.items():
        found = photos.rows((dataset.cluster.home() / "pampa-work/outbox" / shard).read_bytes())
        assert [row["photo_id"] for row in found] == names
        assert {(row["code_commit"], row["model"]) for row in found} == {
            (commit, caption.MODEL_SOURCES[name][0])
        }


def test_what_a_trial_wrote_is_compared_with_the_dataset(dataset):
    """The dataset holds what the trial wrote. Then its last caption is lost."""
    item = "mapillary/shard-00000.parquet"
    work = dataset.cluster.home() / "pampa-work"
    work.mkdir()
    (work / "TRIAL").write_text(f"lfm {item}")
    assert dataset.cluster.run(launcher(dataset)).status == 0
    written = work / "trial/lfm" / item
    dataset.hub.publish(REPO, {f"captions/{layout.LFM}/{item}": written.read_bytes()})
    check = f"caption-check {item} --results ~/pampa-work/trial/lfm --model lfm"
    line = f'oarsub -l host=1,walltime=1:00 {LOGS} "bash pampa/scripts/g5k/cpu_job.sh {check}"'
    assert "PASS: photos captioned: 1.0000" in dataset.cluster.run(dataset.cluster.submit(line)).output()
    pq.write_table(pq.read_table(written).slice(1), written)
    missed = dataset.cluster.run(dataset.cluster.submit(line))
    assert missed.status == 1
    assert "FAIL: photos captioned: 0.6667" in missed.output()
