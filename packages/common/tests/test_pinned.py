import hashlib

import pytest

from pampa_common import pinned


def _serve(content: bytes, calls: list[str]):
    def get(url, path):
        calls.append(url)
        path.write_bytes(content)

    return get


def test_a_file_with_the_pinned_hash_is_kept_and_not_downloaded_again(tmp_path, monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(pinned, "_get", _serve(b"data", calls))
    digest = hashlib.sha256(b"data").hexdigest()
    first = pinned.fetch("https://example.org/a/file.csv", digest, tmp_path)
    again = pinned.fetch("https://example.org/a/file.csv", digest, tmp_path)
    assert first == again == tmp_path / "file.csv"
    assert first.read_bytes() == b"data"
    assert calls == ["https://example.org/a/file.csv"]


def test_a_file_with_another_hash_is_refused_and_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(pinned, "_get", _serve(b"changed", []))
    with pytest.raises(ValueError, match="SHA-256"):
        pinned.fetch("https://example.org/file.csv", "0" * 64, tmp_path)
    assert not (tmp_path / "file.csv").exists()


def test_the_folder_is_made_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(pinned, "_get", _serve(b"data", []))
    folder = tmp_path / "new" / "cache"
    path = pinned.fetch("https://example.org/file.csv", hashlib.sha256(b"data").hexdigest(), folder)
    assert path == folder / "file.csv"
