import json
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

from pampa_assessment.controller import (
    DEPTH_PER_WORKER,
    MAX_JOBS,
    Job,
    Memory,
    SiteView,
    complete_items,
    dump_memory,
    load_memory,
    observe,
    parse_jobs,
    plan,
    rate_per_hour,
    record_failure,
)

NOW = datetime(2026, 11, 17, 12, 0, tzinfo=UTC)


def view(
    queue: Iterable[int] = (),
    claimed: dict[str, frozenset[int]] | None = None,
    outbox: Iterable[int] = (),
    jobs: tuple[Job, ...] = (),
) -> SiteView:
    return SiteView(frozenset(queue), claimed or {}, frozenset(outbox), jobs)


def running(job_id: int, cluster: str = "gres") -> Job:
    return Job(job_id, cluster, "Running")


def waiting(job_id: int, cluster: str = "gres") -> Job:
    return Job(job_id, cluster, "Waiting")


def test_parse_jobs_keeps_workers_and_tolerates_missing_fields() -> None:
    parsed = parse_jobs(
        {
            "9": {"name": "gr-w-gres.tr", "state": "Waiting"},
            "8": {"name": "gr-w-musa.tr", "state": None},
            "7": {"name": "gr-ctl", "state": "Running"},
            "6": {"name": None},
            "5": "garbage",
            "4": {"name": "gr-w-gres.other-root", "state": "Running"},
        },
        "tr",
    )
    assert parsed == (Job(8, "musa", ""), Job(9, "gres", "Waiting"))


def test_complete_items_include_site_outboxes() -> None:
    assert complete_items({1}, {"a": view(outbox={2})}) == {1, 2}


def test_plan_feeds_running_sites_and_submits_new_workers() -> None:
    sites = {"nancy": view(jobs=(running(1),)), "rennes": view()}
    actions = plan(20, set(), sites, {"nancy": ("gres",), "rennes": ("abacus27",)}, [])
    assert actions.enqueue == {
        "nancy": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        "rennes": [],
    }
    assert actions.submit == {"nancy": ["gres"], "rennes": ["abacus27"]}
    assert actions.release == {"nancy": [], "rennes": []}
    assert actions.cancel == {"nancy": [], "rennes": []}


def test_plan_requeues_dead_claims_and_pulls_back_idle_queues() -> None:
    sites = {
        "nancy": view(
            queue={5},
            claimed={"1": frozenset({3}), "2": frozenset({4})},
            jobs=(running(1),),
        ),
        "rennes": view(queue={6, 7}),
    }
    actions = plan(8, {5}, sites, {"nancy": (), "rennes": ()}, [])
    assert actions.release == {"nancy": ["2"], "rennes": []}
    assert actions.dequeue == {"nancy": [5], "rennes": [6, 7]}
    assert actions.enqueue["nancy"] == [0, 1, 2, 6, 7]


def test_plan_skips_blocked_and_full_clusters_and_respects_the_need() -> None:
    sites = {"nancy": view(jobs=(waiting(1), waiting(2)))}
    clusters = {"nancy": ("gres", "grat", "gruss")}
    actions = plan(40, set(), sites, clusters, ["grat"])
    assert actions.submit == {"nancy": ["gruss"]}
    few = plan(4, set(), sites, clusters, [])
    assert few.submit == {"nancy": []}
    assert few.cancel == {"nancy": [2]}


def test_plan_never_exceeds_the_job_cap() -> None:
    clusters = {"s": tuple(f"c{i}" for i in range(MAX_JOBS + 5))}
    actions = plan(10_000, set(), {"s": view()}, clusters, [])
    assert len(actions.submit["s"]) == MAX_JOBS


def test_plan_ignores_cluster_lists_of_unreachable_sites() -> None:
    actions = plan(40, set(), {"a": view()}, {"a": ("x",), "b": ("y",)}, [])
    assert actions.submit == {"a": ["x"]}


def test_observe_scores_ended_jobs() -> None:
    memory = Memory()
    sites = {
        "s": view(
            queue={9},
            claimed={"1": frozenset({1}), "2": frozenset({2})},
            jobs=(running(1, "good"), running(2, "bad"), running(3, "bad"), waiting(4)),
        )
    }
    observe(memory, sites, set(), NOW)
    assert set(memory.jobs) == {1, 2, 3, 4}
    observe(memory, {"s": view()}, {1}, NOW + timedelta(minutes=1))
    assert memory.jobs == {}
    assert memory.strikes == {"good": 0, "bad": 0}
    assert "bad" in memory.blocked


def test_jobs_that_never_had_work_are_not_failures() -> None:
    memory = Memory()
    observe(memory, {"s": view(jobs=(running(1),))}, set(), NOW)
    observe(memory, {"s": view()}, set(), NOW)
    assert memory.strikes == {}


def test_blocks_expire() -> None:
    memory = Memory()
    record_failure(memory, "c", NOW)
    record_failure(memory, "c", NOW)
    observe(memory, {}, set(), NOW + timedelta(hours=1))
    assert "c" in memory.blocked
    observe(memory, {}, set(), NOW + timedelta(hours=3))
    assert memory.blocked == {}


def test_rate_uses_the_last_hour_of_history() -> None:
    memory = Memory()
    assert rate_per_hour(memory, NOW) == 0.0
    observe(memory, {}, set(), NOW - timedelta(hours=2))
    observe(memory, {}, {1, 2}, NOW - timedelta(minutes=30))
    observe(memory, {}, {1, 2, 3, 4}, NOW)
    assert rate_per_hour(memory, NOW) == 4.0
    same_time = Memory(history=[(NOW.isoformat(), 1), (NOW.isoformat(), 2)])
    assert rate_per_hour(same_time, NOW) == 0.0


def test_history_older_than_three_hours_is_dropped() -> None:
    memory = Memory()
    observe(memory, {}, set(), NOW - timedelta(hours=4))
    observe(memory, {}, set(), NOW)
    assert len(memory.history) == 1


def test_memory_round_trips() -> None:
    memory = Memory()
    observe(
        memory,
        {"s": view(claimed={"1": frozenset({3})}, jobs=(running(1),))},
        set(),
        NOW,
    )
    record_failure(memory, "c", NOW)
    restored = load_memory(dump_memory(memory))
    assert restored == memory
    assert load_memory(" ") == Memory()


def test_a_running_site_is_topped_up_to_its_depth_not_beyond() -> None:
    sites = {"a": view(queue={0, 1}, jobs=(running(1),))}
    enqueue = plan(100, set(), sites, {"a": ()}, []).enqueue["a"]
    assert len(enqueue) == DEPTH_PER_WORKER - 2
    assert not {0, 1} & set(enqueue)


def test_a_job_remembers_its_site_and_every_item_it_ever_held() -> None:
    memory = Memory()
    for item in (3, 4):
        held = {"1": frozenset({item})}
        observe(memory, {"nancy": view(claimed=held, jobs=(running(1),))}, set(), NOW)
    assert memory.jobs[1].site == "nancy"
    assert memory.jobs[1].claimed == {3, 4}


def test_a_sample_at_the_edge_of_a_window_still_counts() -> None:
    memory = Memory()
    observe(memory, {}, set(), NOW - timedelta(hours=3))
    observe(memory, {}, {1}, NOW - timedelta(hours=1))
    observe(memory, {}, {1, 2, 3}, NOW)
    assert len(memory.history) == 3
    assert rate_per_hour(memory, NOW) == 2.0


def test_the_rate_goes_from_the_first_to_the_last_sample() -> None:
    history = [((NOW - timedelta(minutes=m)).isoformat(), done) for m, done in ((30, 0), (20, 9), (0, 10))]
    assert rate_per_hour(Memory(history=history), NOW) == 20.0


def test_a_block_ends_at_its_time() -> None:
    memory = Memory(blocked={"c": NOW.isoformat()})
    observe(memory, {}, set(), NOW)
    assert memory.blocked == {}


def test_memory_keeps_whether_a_job_saw_a_queue_and_sorts_its_keys() -> None:
    memory = Memory()
    observe(memory, {"s": view(queue={1}, jobs=(running(1),))}, set(), NOW)
    text = dump_memory(memory)
    assert load_memory(text).jobs[1].saw_queue
    assert list(json.loads(text)) == ["blocked", "history", "jobs", "strikes"]
