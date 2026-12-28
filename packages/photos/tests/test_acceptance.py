import pytest
from fakes import FakeHub
from tables import manifest
from typer.testing import CliRunner, Result

from pampa_photos import cli
from pampa_photos.fetch import photos
from pampa_photos.publish import verify


def _download(item, tmp_dir):
    if item["photo_id"] == "bad":
        return {**item, "status": "http_404", "content": None, "ext": None}
    return {**item, "status": "ok", "content": f"IMG-{item['photo_id']}".encode(), "ext": "jpg"}


@pytest.fixture
def dataset(tmp_path, monkeypatch, hub_root):
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    manifest(tmp_path, ["flickr", "flickr", "flickr"], ["1", "2", "bad"])
    hub = FakeHub(hub_root)
    monkeypatch.setattr("pampa_photos.hub.connect", lambda: (hub, hub))
    monkeypatch.setattr(photos, "download_one", _download)
    return hub


def _run(*args: str) -> Result:
    return CliRunner().invoke(cli.app, list(args), catch_exceptions=False)


def _fetch() -> None:
    assert _run("fetch", "--source", "flickr", "--workers", "2").exit_code == 0


def _verify() -> tuple[int, str]:
    result = _run("verify")
    return result.exit_code, result.output


def test_fetch_then_verify_passes(dataset):
    _fetch()
    code, out = _verify()
    assert code == 0
    assert "photos stored: 2, stored more than once: 0" in out
    assert out.endswith("OK\n")


def test_fetching_again_does_not_retry_photos_stored_or_refused_for_good(dataset, monkeypatch):
    attempts: list[str] = []

    def download(item, tmp_dir):
        attempts.append(item["photo_id"])
        return _download(item, tmp_dir)

    monkeypatch.setattr(photos, "download_one", download)
    _fetch()
    assert sorted(attempts) == ["1", "2", "bad"]
    attempts.clear()
    _fetch()
    assert attempts == []


def test_verify_fails_when_a_file_is_over_the_limit(dataset, monkeypatch):
    _fetch()
    monkeypatch.setattr(verify, "MAX_FILE_BYTES", 10)
    code, out = _verify()
    assert code == 1
    assert "TOO BIG: data/flickr/shard-00000.parquet" in out
    assert out.endswith("FAILED\n")


def test_an_unknown_source_is_refused_by_the_command_line(dataset):
    assert _run("fetch", "--source", "nope").exit_code == 2
