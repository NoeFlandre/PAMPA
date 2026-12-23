from pathlib import Path

from pampa_photos import config


def test_inputs_root_defaults_to_current_folder(monkeypatch):
    monkeypatch.delenv("PHOTOS_INPUTS", raising=False)
    assert config.inputs_root() == Path()


def test_inputs_root_reads_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTOS_INPUTS", str(tmp_path))
    assert config.inputs_root() == tmp_path


def test_work_root_defaults_and_reads_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("PHOTOS_WORK", raising=False)
    assert config.work_root() == Path("work")
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    assert config.work_root() == tmp_path


def test_hf_token_is_read_from_environment_only(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert config.hf_token() is None
    monkeypatch.setenv("HF_TOKEN", "hf_example")
    assert config.hf_token() == "hf_example"


def test_job_work_is_a_folder_per_step_and_grid_job(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    monkeypatch.setenv("OAR_JOB_ID", "7076")
    assert config.job_work("rename") == tmp_path / "rename" / "7076"
    monkeypatch.delenv("OAR_JOB_ID", raising=False)
    assert config.job_work("rename") == tmp_path / "rename" / "local"


def test_the_pull_request_is_read_from_the_environment_and_empty_means_none(monkeypatch):
    monkeypatch.delenv("PHOTOS_PR", raising=False)
    assert config.pull_request() is None
    monkeypatch.setenv("PHOTOS_PR", "")
    assert config.pull_request() is None
    monkeypatch.setenv("PHOTOS_PR", "refs/pr/7")
    assert config.pull_request() == "refs/pr/7"
