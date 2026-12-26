import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pampa_assessment.control import Setup, collected, cycle
from pampa_assessment.controller import Memory
from pampa_assessment.g5k import CommandError, Grid
from pampa_assessment.status import bar, eta_text, render

NOW = datetime(2026, 11, 17, 12, 0, tzinfo=UTC)


class SiteRunner:
    """Answer snapshots per site, fail some calls, and record every command."""

    def __init__(self, snapshots: dict[str, dict[str, Any]], *, refuse: bool = False) -> None:
        self.snapshots = snapshots
        self.refuse = refuse
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str]) -> str:
        self.commands.append(command)
        if command[0] == "rsync":
            if "sophia" in command[-2]:
                msg = "down"
                raise CommandError(msg)
            return ""
        return self._remote(command[1].split(".")[0], command[2])

    def _remote(self, site: str, remote: str) -> str:
        if "snapshot" in remote:
            if site not in self.snapshots:
                msg = "unreachable"
                raise CommandError(msg)
            return json.dumps(self.snapshots[site])
        if "oarsub" not in remote:
            return "{}"
        if self.refuse:
            msg = "refused"
            raise CommandError(msg)
        return "OAR_JOB_ID=99"


def snap(
    queue: tuple[int, ...] | list[int] = (),
    claimed: dict[str, list[int]] | None = None,
    jobs: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "queue": list(queue),
        "claimed": claimed or {},
        "outbox": [],
        "jobs": jobs or {},
    }


def setup(tmp_path: Path, items: int = 10) -> Setup:
    return Setup(
        items=items,
        item_size=5,
        results=tmp_path,
        clusters={"nancy": ("gres",), "rennes": ("abacus27",), "sophia": ("musa",)},
    )


def test_collected_reads_item_files(tmp_path: Path) -> None:
    assert collected(tmp_path / "missing") == set()
    (tmp_path / "item-00003.parquet").write_text("")
    (tmp_path / "notes.txt").write_text("")
    assert collected(tmp_path) == {3}


def test_cycle_acts_on_every_site_and_reports(tmp_path: Path) -> None:
    runner = SiteRunner(
        {
            "nancy": snap(
                queue=[1],
                claimed={"5": [2], "6": [3]},
                jobs={
                    "5": {"name": "gr-w-gres.gr-eval", "state": "Running"},
                    "8": {"name": "gr-w-gres.gr-eval", "state": "Waiting"},
                },
            ),
            "sophia": snap(queue=[4]),
        },
        refuse=True,
    )
    memory = Memory()
    report = cycle(Grid(runner), setup(tmp_path), memory, NOW)
    remote = [command[2] for command in runner.commands if command[0] == "ssh"]
    assert any(line.endswith("release 6") for line in remote)
    assert any(line.endswith("dequeue 4") for line in remote)
    assert any("enqueue" in line for line in remote)
    assert not any("oardel" in line for line in remote)
    assert memory.strikes == {"gres": 1}
    sites = report["sites"]
    assert isinstance(sites, dict)
    assert sites["nancy"] == {
        "running": 1,
        "waiting": 1,
        "queue": 1,
        "claimed": 2,
    }
    assert report["clusters"] == {"gres": [1, 1]}
    assert report["unreachable"] == ["rennes", "sophia"]
    assert report["done"] == 0
    assert report["total"] == 50
    assert report["eta_hours"] is None
    assert not report["finished"]


def test_cycle_cancels_spare_jobs(tmp_path: Path) -> None:
    for index in range(9):
        (tmp_path / f"item-{index:05d}.parquet").write_text("")
    runner = SiteRunner(
        {
            "nancy": snap(
                jobs={
                    "5": {"name": "gr-w-gres.gr-eval", "state": "Running"},
                    "8": {"name": "gr-w-gres.gr-eval", "state": "Waiting"},
                }
            )
        }
    )
    cycle(Grid(runner), setup(tmp_path), Memory(), NOW)
    assert any(command[-1] == "oardel 8" for command in runner.commands)


def test_cycle_stops_acting_once_everything_is_collected(tmp_path: Path) -> None:
    for index in range(2):
        (tmp_path / f"item-{index:05d}.parquet").write_text("")
    runner = SiteRunner({"nancy": snap()})
    memory = Memory(history=[((NOW - timedelta(minutes=30)).isoformat(), 0)])
    report = cycle(Grid(runner), setup(tmp_path, items=2), memory, NOW)
    assert report["finished"]
    assert report["rate_per_hour"] == 20
    assert report["eta_hours"] == 0.0
    assert not any("oarsub" in command[-1] for command in runner.commands)


def test_status_renders_progress_sites_and_notes() -> None:
    status = {
        "updated": "2026-11-17T12:00:00",
        "done": 25,
        "total": 100,
        "rate_per_hour": 50,
        "eta_hours": 1.5,
        "finished": True,
        "sites": {"nancy": {"running": 2, "waiting": 1, "queue": 6, "claimed": 4}},
        "clusters": {"gres": [2, 1], "grat": [0, 1]},
        "blocked": ["grat", "musa"],
        "unreachable": ["sophia", "rennes"],
    }
    assert render(status) == "\n".join(
        [
            "PAMPA 100k eval   updated 2026-11-17T12:00:00",
            f"[{'#' * 10}{'.' * 30}] 25 / 100 (25.0%)",
            "rate 50 sentences/h   ETA Tue 13:30 (in 1.5 h)",
            "GPUs running 2, waiting 1",
            "",
            "site       running waiting  queue claimed",
            "nancy            2       1      6       4",
            "",
            "clusters (running/waiting): gres 2/1, grat 0/1",
            "blocked: grat, musa",
            "unreachable: sophia, rennes",
            "FINISHED: scoring and publishing",
        ]
    )
    quiet = render(status | {"clusters": {}, "blocked": [], "unreachable": [], "finished": False})
    assert "clusters (running/waiting): none" in quiet
    assert "blocked" not in quiet


def test_bar_and_eta_handle_empty_values() -> None:
    assert bar(0, 4) == "." * 40
    assert eta_text("2026-11-17T12:00:00", None) == "-"


def test_accepted_submissions_are_not_failures(tmp_path: Path) -> None:
    runner = SiteRunner({"nancy": snap()})
    memory = Memory()
    cycle(Grid(runner), setup(tmp_path), memory, NOW)
    submitted = [command for command in runner.commands if "oarsub" in command[-1]]
    assert submitted
    assert all(site == "nancy.grid5000.fr" and "cluster=" in line for _, site, line in submitted)
    assert all("gr-w-gres.gr-eval" in line for *_, line in submitted)
    assert memory.strikes == {}


def test_the_report_gives_the_time_the_count_and_the_hours_left(tmp_path: Path) -> None:
    for index in range(2):
        (tmp_path / f"item-{index:05d}.parquet").write_text("")
    memory = Memory(
        history=[((NOW - timedelta(minutes=30)).isoformat(), 0)],
        blocked={"musa": (NOW + timedelta(hours=1)).isoformat()},
    )
    report = cycle(Grid(SiteRunner({"nancy": snap()})), setup(tmp_path, items=9), memory, NOW)
    assert report["updated"] == "2026-11-17T12:00:00+00:00"
    assert (report["done"], report["total"]) == (10, 45)
    assert report["rate_per_hour"] == 20
    assert report["eta_hours"] == 1.75
    assert report["blocked"] == ["musa"]


def test_each_order_goes_to_the_site_it_is_for(tmp_path: Path) -> None:
    waiting = {str(job): {"name": "gr-w-gres.gr-eval", "state": "Waiting"} for job in (8, 9)}
    runner = SiteRunner(
        {
            "nancy": snap(
                claimed={"5": [2], "6": [3], "7": [1]},
                jobs={"5": {"name": "gr-w-gres.gr-eval", "state": "Running"}, **waiting},
            ),
            "rennes": snap(queue=[4, 5]),
        }
    )
    cycle(Grid(runner), setup(tmp_path), Memory(), NOW)
    orders = [(command[1].split(".")[0], command[2]) for command in runner.commands if command[0] == "ssh"]
    assert ("nancy", "release 6,7") in [(site, line[-11:]) for site, line in orders]
    assert ("rennes", "dequeue 4,5") in [(site, line[-11:]) for site, line in orders]
    assert "nancy" in {site for site, line in orders if " enqueue " in line}
    assert {site for site, _ in orders} == {"nancy", "rennes", "sophia"}
    copies = [command[-2:] for command in runner.commands if command[0] == "rsync"]
    assert copies == [[f"{site}.grid5000.fr:gr-eval/outbox/", f"{tmp_path}/"] for site in ("nancy", "rennes")]
