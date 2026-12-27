from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from pampa_common import clock

PARIS = ZoneInfo("Europe/Paris")


def test_the_time_is_that_of_the_machine_in_utc():
    before = datetime.now(UTC)
    assert before <= clock.now() <= datetime.now(UTC)
    assert clock.now().tzinfo is UTC


def test_a_difference_is_right_on_the_night_the_clocks_change(monkeypatch):
    evening, morning = datetime(2027, 10, 30, 23, tzinfo=PARIS), datetime(2027, 10, 31, 5, tzinfo=PARIS)
    readings = iter([evening.timestamp(), morning.timestamp()])
    monkeypatch.setattr(clock.time, "time", lambda: next(readings))
    start = clock.now()
    assert clock.now() - start == timedelta(hours=7)
    assert morning - evening == timedelta(hours=6)  # what two readings in Paris time would give
