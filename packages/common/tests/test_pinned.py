import hashlib
import io
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from pampa_common import made_by, pinned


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
    with pytest.raises(ValueError, match="checksum"):
        pinned.fetch("https://example.org/file.csv", "0" * 64, tmp_path)
    assert not (tmp_path / "file.csv").exists()


def test_a_download_waits_for_its_check_in_the_folder_it_is_for(tmp_path, monkeypatch):
    """The last step is then a rename on one disk, which cannot stop halfway."""
    seen = []

    def get(_url, path):
        seen.append(path)
        path.write_bytes(b"data")

    monkeypatch.setattr(pinned, "_get", get)
    pinned.fetch("https://example.org/file.csv", hashlib.sha256(b"data").hexdigest(), tmp_path)
    assert seen[0].parent.parent == tmp_path


def test_two_jobs_that_download_the_same_file_at_once_both_get_it(tmp_path, monkeypatch):
    both_started = threading.Barrier(2)

    def get(_url, path):
        path.write_bytes(b"da")
        both_started.wait(10)
        with path.open("ab") as file:
            file.write(b"ta")
        both_started.wait(10)

    monkeypatch.setattr(pinned, "_get", get)
    digest = hashlib.sha256(b"data").hexdigest()
    with ThreadPoolExecutor(2) as jobs:
        found = [jobs.submit(pinned.fetch, "https://example.org/file.csv", digest, tmp_path) for _ in "ab"]
        assert [job.result().read_bytes() for job in found] == [b"data", b"data"]
    assert [path.name for path in tmp_path.iterdir()] == ["file.csv"]


def test_a_file_already_there_with_another_hash_is_refused_and_removed(tmp_path):
    (tmp_path / "file.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"https://example.org/file.csv: checksum .*, expected 000"):
        pinned.fetch("https://example.org/file.csv", "0" * 64, tmp_path)
    assert not (tmp_path / "file.csv").exists()


def test_a_download_that_is_refused_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(pinned, "_get", _serve(b"changed", []))
    with pytest.raises(ValueError, match="checksum"):
        pinned.fetch("https://example.org/file.csv", "0" * 64, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_the_folder_is_made_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(pinned, "_get", _serve(b"data", []))
    folder = tmp_path / "new" / "cache"
    path = pinned.fetch("https://example.org/file.csv", hashlib.sha256(b"data").hexdigest(), folder)
    assert path == folder / "file.csv"


def test_a_file_can_be_pinned_by_the_checksum_its_host_publishes(tmp_path, monkeypatch):
    monkeypatch.setattr(pinned, "_get", _serve(b"data", []))
    published = "md5:" + hashlib.md5(b"data", usedforsecurity=False).hexdigest()
    assert pinned.fetch("https://example.org/map.zip", published, tmp_path).read_bytes() == b"data"
    monkeypatch.setattr(pinned, "_get", _serve(b"changed", []))
    with pytest.raises(ValueError, match=f"expected {published}"):
        pinned.fetch("https://example.org/other.zip", published, tmp_path)


def _object(key: str, etag: str, size: int) -> str:
    when = "2022-10-26T12:36:37.000Z"
    return (
        f"<Contents><Key>{key}</Key><LastModified>{when}</LastModified>"
        f"<ETag>&quot;{etag}&quot;</ETag><Size>{size}</Size></Contents>"
    )


BUCKET, PREFIX = "https://bucket.example.org", "maps/"
FIRST, SECOND = _object("maps/a.tif", "e1", 10), _object("maps/b.tif", "e2-2", 20)
LISTING = hashlib.sha256(b"maps/a.tif e1 10\nmaps/b.tif e2-2 20\n").hexdigest()


def _bucket(*pages: str):
    """A bucket whose listing takes ``pages`` answers, each naming the next."""

    def read(url):
        page = 0 if "continuation-token" not in url else int(url.split("continuation-token=page%2F")[1])
        assert url.startswith(f"{BUCKET}/?list-type=2&prefix=maps%2F")
        token = f"page/{page + 1}"
        after = f"<NextContinuationToken>{token}</NextContinuationToken>" if page + 1 < len(pages) else ""
        return pages[page] + after

    return read


def test_the_files_of_a_bucket_are_listed_over_every_page(monkeypatch):
    monkeypatch.setattr(pinned, "read", _bucket(FIRST, SECOND))
    assert pinned.objects(BUCKET, PREFIX, LISTING) == ["maps/a.tif", "maps/b.tif"]


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param((FIRST,), id="a file is gone"),
        pytest.param((FIRST, _object("maps/b.tif", "e3", 20)), id="a file has other content"),
        pytest.param((FIRST, SECOND, _object("maps/c.tif", "e4", 1)), id="a file was added"),
    ],
)
def test_a_bucket_whose_files_changed_is_refused(monkeypatch, changed):
    monkeypatch.setattr(pinned, "read", _bucket(*changed))
    with pytest.raises(ValueError, match=rf"{BUCKET}/{PREFIX}: SHA-256 .* of its list of files"):
        pinned.objects(BUCKET, PREFIX, LISTING)


@pytest.fixture
def web(monkeypatch):
    """Serves these pages, by address, to a caller that sets a time limit."""

    def serve(pages: dict[str, bytes]) -> None:
        def urlopen(url, timeout):
            assert timeout == pinned.TIMEOUT_S
            return io.BytesIO(pages[url])

        monkeypatch.setattr(pinned.urllib.request, "urlopen", urlopen)

    return serve


def test_a_file_is_downloaded_from_its_url(tmp_path, web):
    web({"https://example.org/file.csv": b"data"})
    path = pinned.fetch("https://example.org/file.csv", hashlib.sha256(b"data").hexdigest(), tmp_path)
    assert path.read_bytes() == b"data"
    assert pinned.checksum(path) == hashlib.sha256(b"data").hexdigest()


def test_a_page_is_read_as_text(web):
    web({"https://example.org/list": b"<Key>\xc3\xa9"})
    assert pinned.read("https://example.org/list") == "<Key>é"


def test_what_is_read_is_noted_with_its_checksum(tmp_path, monkeypatch, web):
    made_by.forget()
    digest = hashlib.sha256(b"data").hexdigest()
    web({"https://example.org/file.csv": b"data"})
    pinned.fetch("https://example.org/file.csv", digest, tmp_path)
    monkeypatch.setattr(pinned, "read", _bucket(FIRST, SECOND))
    pinned.objects(BUCKET, PREFIX, LISTING)
    assert made_by.inputs() == [f"{BUCKET}/{PREFIX}#{LISTING}", f"https://example.org/file.csv#{digest}"]
