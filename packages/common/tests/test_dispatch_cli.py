import runpy

import pytest

from pampa_common.dispatch import cli
from pampa_common.dispatch.launcher import Launcher

CONFIG = """
name = "toy"
pending = "echo '[]'"
job = "bash job.sh"
ready = "true"
logs = "logs"
sites = [{ site = "nancy", cluster = "gres", gpu_model = "L40S", memory_gb = 48 }]
"""


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "toy.toml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def test_the_launcher_of_a_project_runs_and_its_status_is_the_exit_status(config, tmp_path, monkeypatch):
    seen = {}

    def run(self, **options):
        seen.update(options, name=self.name, sites=self.sites, state=self.state_file, status=self.status_file)
        return 3

    monkeypatch.setattr(Launcher, "run", run)
    assert cli.main([str(config), "--hours", "2"]) == 3
    folder = tmp_path / ".cache/pampa-dispatch"
    assert seen == {
        "budget_s": 7200.0,
        "poll_s": cli.POLL_S,
        "name": "toy",
        "sites": ["nancy"],
        "state": folder / "toy.json",
        "status": folder / "toy.status.json",
    }


def test_a_dry_run_prints_what_it_would_submit(config, monkeypatch, capsys):
    monkeypatch.setattr(Launcher, "preview", lambda _self, _now: ["nancy/gres"])
    assert cli.main([str(config), "--dry-run"]) == 0
    assert capsys.readouterr().out == "nancy/gres\n"


def test_the_package_runs_as_a_module(config, monkeypatch):
    monkeypatch.setattr("sys.argv", ["dispatch", str(config), "--dry-run"])
    monkeypatch.setattr(Launcher, "preview", lambda _self, _now: [])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("pampa_common.dispatch", run_name="__main__")
    assert stop.value.code == 0
