import json
from dataclasses import replace
from datetime import timedelta

import pytest

from pampa_common.dispatch.oar import Job, Request, parse_jobs, submitted_id


def test_jobs_are_read_with_their_queue_and_walltime_and_ended_ones_are_left_out():
    text = json.dumps(
        {
            "7": {"name": "photos.gres", "state": "Running", "queue": "p2", "walltime": 3600},
            "8": {"name": None, "state": "Waiting", "types": ["besteffort"], "queue": "default"},
            "9": {"name": "a", "state": "Hold", "queue": "default", "walltime": None},
            "10": {"name": "b", "state": "Error"},
            "11": {"name": "c", "state": "Launching", "queue": "besteffort"},
            "12": {"name": "d", "state": "Finishing"},
        }
    )
    assert parse_jobs(text) == [
        Job(7, "photos.gres", "Running", "abaca", 3600),
        Job(8, "", "Waiting", "besteffort", 0),
        Job(9, "a", "Hold", "default", 0),
        Job(11, "c", "Launching", "besteffort", 0),
        Job(12, "d", "Finishing", "default", 0),
    ]


def test_no_output_means_no_job():
    assert parse_jobs("\n") == []


@pytest.mark.parametrize(
    ("name", "role"),
    [("eval-no.gres", "gres"), ("eval.gres", None), ("eval-no", None), ("x.eval-no.prepare", None)],
)
def test_the_name_of_a_job_tells_whose_it_is_and_what_it_does(name, role):
    assert Job(1, name, "Running", "abaca").role("eval-no") == role


@pytest.mark.parametrize(("state", "waiting"), [("Waiting", True), ("Hold", True), ("Running", False)])
def test_a_job_waits_until_oar_starts_it(state, waiting):
    assert Job(1, "a", state, "abaca").waiting is waiting


REQUEST = Request(
    name="p.gres",
    command="bash job.sh 220",
    queue="abaca",
    resources="gpu=1",
    where="cluster='gres'",
    walltime=timedelta(hours=4, minutes=5),
    logs="pampa-logs/P",
)


def test_a_request_becomes_an_oarsub_line():
    assert REQUEST.argv() == [
        *("oarsub", "-q", "abaca", "-n", "p.gres", "-p", "cluster='gres'", "-l", "gpu=1,walltime=4:05"),
        *("-O", "pampa-logs/P/%jobid%.out", "-E", "pampa-logs/P/%jobid%.err", "bash job.sh 220"),
    ]


def test_an_exotic_cluster_and_a_predecessor_add_their_options():
    assert replace(REQUEST, exotic=True, after=0).argv()[1:7] == ["-q", "abaca", "-t", "exotic", "-a", "0"]


def test_the_id_of_a_submitted_job_is_read_and_a_refusal_has_none():
    assert submitted_id("[ADMISSION RULE] ok\nOAR_JOB_ID=42\n") == 42
    assert submitted_id("There are not enough resources") is None
