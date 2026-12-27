from datetime import UTC, datetime, timedelta

import pytest

from pampa_common.dispatch import policy
from pampa_common.dispatch.policy import PARIS

HOUR = timedelta(hours=1)
FOUR = timedelta(hours=4)


def at(day, hour, minute=0, second=0):
    return datetime(2026, 11, day, hour, minute, second, tzinfo=PARIS)  # 13 is a Friday, 14 a Saturday


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (at(13, 11, 30), False),
        (at(13, 18, 30), True),
        (at(13, 8, 30), True),
        (at(13, 8, 0, 30), True),
        (at(13, 8), False),
        (at(13, 9), False),
        (at(13, 18), False),
        (at(13, 19, 30), False),
        (at(13, 23, 30), False),
        (at(14, 8, 30), True),
        (datetime(2026, 11, 13, 7, 30, tzinfo=UTC), True),
        (datetime(2026, 11, 13, 8, 30, tzinfo=UTC), False),
    ],
)
def test_a_one_hour_job_crosses_a_boundary(start, expected):
    assert policy.crosses_boundary(start, HOUR) is expected


def test_a_long_job_crosses_the_next_mornings_boundary():
    assert policy.crosses_boundary(at(13, 23, 30), timedelta(hours=10))


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (at(13, 9), True),
        (at(13, 18, 59), True),
        (at(13, 19), False),
        (at(13, 8, 59), False),
        (at(14, 12), False),
    ],
)
def test_working_days_are_restricted_from_nine_to_seven(now, expected):
    assert policy.restricted(now) is expected


@pytest.mark.parametrize(
    ("now", "expected"),
    [(at(12, 8), at(12, 9)), (at(12, 9), at(13, 9)), (at(13, 20), at(16, 9)), (at(15, 3), at(16, 9))],
)
def test_the_next_restricted_time_skips_the_weekend(now, expected):
    assert policy.next_restricted_start(now) == expected


@pytest.mark.parametrize(
    ("queue", "now", "walltime", "expected"),
    [
        ("abaca", at(13, 10), FOUR, ("abaca", FOUR)),
        ("besteffort", at(13, 22), FOUR, ("besteffort", FOUR)),
        ("default", at(12, 22), FOUR, ("default", FOUR)),
        ("default", at(12, 10), FOUR, ("besteffort", FOUR)),
        ("default", at(12, 6), FOUR, ("default", timedelta(hours=2, minutes=30))),
        ("default", at(12, 7, 30), FOUR, ("default", HOUR)),
        ("default", at(12, 7, 31), FOUR, ("besteffort", FOUR)),
        ("default", at(12, 8, 10), timedelta(minutes=20), ("default", timedelta(minutes=20))),
    ],
)
def test_the_queue_and_the_walltime_of_a_job_submitted_now(queue, now, walltime, expected):
    assert policy.slot(queue, now, walltime) == expected


@pytest.mark.parametrize(
    ("queue", "now", "expected"),
    [
        ("abaca", at(12, 10), False),
        ("besteffort", at(12, 10), False),
        ("default", at(12, 10), True),
        ("default", at(12, 4, 50), False),
        ("default", at(12, 4, 51), True),
    ],
)
def test_a_waiting_default_job_that_could_cross_nine_is_cancelled(queue, now, expected):
    assert policy.must_cancel(queue, FOUR, now) is expected


def test_the_clock_is_the_one_of_paris():
    assert policy.paris_now().tzinfo is PARIS


def test_the_walltime_before_nine_is_the_same_from_another_time_zone():
    paris = at(13, 6, 15, 40)
    assert policy.slot("default", paris.astimezone(UTC), FOUR) == policy.slot("default", paris, FOUR)
    assert policy.slot("default", paris, FOUR) == ("default", timedelta(hours=2, minutes=14))
