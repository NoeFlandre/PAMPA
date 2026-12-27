"""The caption run: the dispatcher, the workers it submits to every site, and the card at the end."""

import json
import re
import signal

import photos
import pyarrow.parquet as pq
import pytest

from pampa_photos import caption, layout
from pampa_photos.g5k import models
from pampa_photos.hub import REPO

START = "bash pampa/scripts/g5k/start.sh"
LOGS = "-O pampa-logs/PAMPA-Photos/%jobid%.out -E pampa-logs/PAMPA-Photos/%jobid%.err"
VECTORS = f"caption_embeddings/{layout.LFM}"


def dispatcher(dataset):
    """Start the run from the frontend, and return the first dispatcher job."""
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


def outputs(jobs):
    """What failed jobs printed."""
    return "\n".join(f"{job.site} {job.name}: {job.output()}" for job in jobs)


def test_one_command_embeds_every_caption_on_every_site(dataset):
    dispatcher(dataset)
    ran = dataset.cluster.run_queue()
    assert [job for job in dataset.cluster.jobs("Terminated") if job.status] == [], outputs(ran)
    assert_complete(dataset)
    for site in ("nancy", "grenoble", "rennes", "sophia"):
        assert (dataset.cluster.home(site) / "pampa-work" / "READY").exists()
    workers = [job for job in dataset.cluster.jobs() if job.name.startswith("gcap-")]
    assert all(re.search(r" [0-9a-f]{40} lfm-embed$", job.command) for job in workers), workers[0].command


def test_start_leaves_a_running_dispatcher_alone(dataset):
    first = dispatcher(dataset)
    again = dataset.cluster.shell(START)
    assert "already running or waiting" in again.stdout
    assert str(first.id) in again.stdout
    assert len(dataset.cluster.jobs()) == 1


def test_start_fails_when_it_starts_nothing(dataset):
    (dataset.cluster.home() / "pampa/src/pampa_photos/g5k/policy.py").unlink()
    assert dataset.cluster.shell(START).returncode != 0


def test_the_next_dispatcher_takes_over_from_one_killed_once_its_vectors_are_on_the_hub(dataset):
    killed = dataset.cluster.run(dispatcher(dataset), kill_after=2)  # the pull request, then the vectors
    assert killed.status == -signal.SIGKILL, killed.output()
    dataset.cluster.run_queue()
    assert_complete(dataset)


def test_the_run_survives_a_lost_worker_and_the_end_of_the_walltime(dataset):
    dataset.cluster.lose_next_gpu_job()
    killed = dataset.cluster.run(dispatcher(dataset), walltime=200)
    assert killed.status == -signal.SIGKILL, killed.output()
    dataset.cluster.run_queue()
    assert_complete(dataset)
    assert -signal.SIGKILL in {job.status for job in dataset.cluster.jobs() if job.name.startswith("gcap-")}


def prepare(dataset, name, **options):
    line = f'oarsub -l host=1,walltime=1:00 {LOGS} "bash pampa/scripts/g5k/prepare.sh fingerprint {name}"'
    return dataset.cluster.run(dataset.cluster.submit(line), **options)


def test_a_killed_preparation_can_run_again(dataset):
    home = dataset.cluster.home()
    for moment in ('rm -rf "$ENV"', 'mv "$NEW" "$ENV"'):
        assert prepare(dataset, "lfm").status == 0
        (home / "pampa-work/READY").unlink()
        assert prepare(dataset, "lfm", kill_at=moment).status == -signal.SIGKILL
        assert not (home / "pampa-work/READY").exists()
        again = prepare(dataset, "lfm")
        assert again.status == 0, again.output()
        assert (home / models.PROFILES["lfm"].model / "model.safetensors").exists()


@pytest.mark.parametrize("name", models.CAPTIONERS)
def test_a_worker_captions_the_photos_of_its_queue(dataset, name):
    ready = prepare(dataset, name)
    assert ready.status == 0, ready.output()
    queue = "python3 pampa/src/pampa_photos/g5k/worksite.py pampa-work"
    dataset.cluster.shell(f"echo '{json.dumps(list(photos.PHOTOS))}' | {queue} enqueue")
    command = f"bash pampa/scripts/g5k/caption_worker.sh 220 {'a' * 40} {name}"
    worker = dataset.cluster.run(dataset.cluster.submit(f'oarsub -l gpu=1,walltime=4:00 {LOGS} "{command}"'))
    assert worker.status == 0, worker.output()
    site = json.loads(dataset.cluster.shell(f"{queue} snapshot").stdout)
    assert (site["queue"], site["claimed"], site["outbox"]) == ([], {}, sorted(photos.PHOTOS))
    for shard, names in photos.PHOTOS.items():
        found = photos.rows((dataset.cluster.home() / "pampa-work/outbox" / shard).read_bytes())
        assert [row["photo_id"] for row in found] == names
        assert {(row["code_commit"], row["model"]) for row in found} == {
            ("a" * 40, caption.MODEL_SOURCES[name][0])
        }


def test_what_a_worker_wrote_is_compared_with_the_dataset(dataset):
    """The dataset holds what a first worker wrote. Then its last caption is lost."""
    test_a_worker_captions_the_photos_of_its_queue(dataset, "lfm")
    item = "mapillary/shard-00000.parquet"
    written = dataset.cluster.home() / "pampa-work/outbox" / item
    dataset.hub.publish(REPO, {f"captions/{layout.LFM}/{item}": written.read_bytes()})
    check = f"caption-check {item} --results ~/pampa-work/outbox --model lfm"
    line = f'oarsub -l host=1,walltime=1:00 {LOGS} "bash pampa/scripts/g5k/cpu_job.sh {check}"'
    assert "PASS: photos captioned: 1.0000" in dataset.job(line).output()
    pq.write_table(pq.read_table(written).slice(1), written)
    missed = dataset.cluster.run(dataset.cluster.submit(line))
    assert missed.status == 1
    assert "FAIL: photos captioned: 0.6667" in missed.output()
