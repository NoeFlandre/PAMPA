import json

from dispatch_fakes import NIGHT, minutes

from pampa_common.dispatch import status
from pampa_common.dispatch.health import Health
from pampa_common.dispatch.state import State, Tracked

NOW = NIGHT.timestamp()


def job(number, role, *, started):
    return Tracked(number, "nancy", role, "abaca", 3600, NOW, NOW, started=started)


def test_the_report_counts_units_jobs_speed_and_end():
    jobs = [job(1, "gruss", started=False), job(2, "gres", started=True), job(3, "gres", started=False)]
    state = State(jobs, Health(blocked={"nancy/grat": NOW + 1}), [(NOW - 1800, 2)])
    report = status.summary(
        "p", {"a": (3, 5), "b": (2, 4)}, state, NIGHT, silent=["sophia"], full=["nancy"], given_up=["a/1"]
    )
    assert report == {
        "name": "p",
        "updated": "2026-11-17 22:00",
        "done": 5,
        "total": 9,
        "groups": {"a": (3, 5), "b": (2, 4)},
        "jobs": {"nancy/gres": [1, 1], "nancy/gruss": [0, 1]},
        "left_alone": ["nancy/grat"],
        "silent": ["sophia"],
        "full": ["nancy"],
        "given_up": ["a/1"],
        "rate_per_hour": 6.0,
        "end": "2026-11-17 22:40",
    }


def test_there_is_no_speed_before_a_second_sample_and_no_end_without_speed():
    fresh = status.summary("p", {}, State(), NIGHT, silent=[])
    assert (fresh["rate_per_hour"], fresh["end"]) == (None, None)
    same = status.summary("p", {}, State(history=[(NOW, 0)]), NIGHT, silent=[])
    assert same["rate_per_hour"] is None
    stuck = status.summary("p", {"": (2, 3)}, State(history=[(NOW - 60, 2)]), NIGHT, silent=[])
    assert (stuck["rate_per_hour"], stuck["end"]) == (0.0, None)


def test_the_history_keeps_one_hour():
    later = (NIGHT + minutes(60)).timestamp()
    assert status.record([(NOW - 1, 1), (NOW, 2)], later, 3) == [(NOW, 2), (later, 3)]


def test_the_report_is_printed_for_a_person(tmp_path, capsys):
    state = State([job(2, "gres", started=True)], Health(blocked={"nancy/grat": NOW + 1}), [(NOW - 3600, 1)])
    report = status.summary(
        "p",
        {"a": (3, 5), "": (0, 1)},
        state,
        NIGHT,
        silent=["sophia"],
        full=["nancy"],
        given_up=["a/1", "a/2"],
    )
    path = tmp_path / "status.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    status.main([str(path)])
    assert capsys.readouterr().out.splitlines() == [
        "p, at 2026-11-17 22:00 (Paris)",
        "[###############...............]  50.0%  3/6",
        "  a              [##################............]  60.0%  3/5",
        "",
        "jobs running 1, waiting 0",
        "  nancy/gres              1 running   0 waiting",
        "",
        "speed: 2 per hour, done around 2026-11-17 23:30 (Paris)",
        "left alone after failures: nancy/grat",
        "no answer from: sophia",
        "nothing new there, storage nearly full: nancy",
        "given up, tried again by the next start: a/1, a/2",
    ]


def test_an_empty_report_and_a_stuck_one_are_printed_too():
    empty = status.summary("p", {}, State(), NIGHT, silent=[])
    assert "speed: measuring..." in status.render(empty)
    assert "  0.0%  0/0" in status.render(empty)
    stuck = status.summary("p", {"": (0, 1)}, State(history=[(NOW - 60, 0)]), NIGHT, silent=[])
    assert "speed: 0 per hour, done around - (Paris)" in status.render(stuck)


def test_a_launcher_that_has_not_reported_yet_is_said_so(tmp_path, capsys):
    status.main([str(tmp_path / "status.json")])
    assert capsys.readouterr().out.startswith("no status yet")


def test_the_jobs_of_a_cluster_are_added_up():
    jobs = [job(number, "gres", started=number > 2) for number in range(5)]
    report = status.summary("p", {}, State(jobs), NIGHT, silent=[])
    assert report["jobs"] == {"nancy/gres": [2, 3]}
    assert status.render(report).splitlines()[-1] == "speed: measuring..."
