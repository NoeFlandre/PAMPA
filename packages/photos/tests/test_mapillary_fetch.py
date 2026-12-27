import io
import json
import urllib.error
from email.message import Message
from http.client import BadStatusLine, IncompleteRead
from urllib.parse import parse_qsl

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from pampa_common import countries
from pampa_common.retry import Pacer

from pampa_photos.fetch import mapillary_fetch as fetch
from pampa_photos.schema import SCHEMA

UNPACED = Pacer(1e9)


def _no_wait(seconds):
    """A sleep that does not wait."""


def _source(rows):
    """A source table with the columns the fetch reads. rows: (platform, Image_URL)."""
    return pa.table(
        {
            "Platform": [p for p, _ in rows],
            "Image_URL": [u for _, u in rows],
            "Latitude": [1.0] * len(rows),
            "Longitude": [2.0] * len(rows),
            "Captured_At": ["2024-01-01"] * len(rows),
            "License": ["CC-BY-SA"] * len(rows),
            "country": ["FR"] * len(rows),
            "continent": ["EU"] * len(rows),
        }
    )


def _http(code, body=None):
    return urllib.error.HTTPError("https://graph.mapillary.com", code, "x", Message(), body)


def test_candidates_keep_mapillary_links_once_and_sorted():
    table = _source(
        [
            ("mapillary", "mapillary://200"),
            ("mapillary", "mapillary://100"),
            ("mapillary", "mapillary://100"),
            ("flickr", "mapillary://300"),
            ("mapillary", "https://example.org/x.jpg"),
        ]
    )
    table = table.set_column(2, "Latitude", pa.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    frame = fetch.candidates(table)
    assert frame.select("photo_id", "Latitude").rows() == [("100", 1.0), ("200", 0.0)]  # the first row wins


def test_choose_skips_stored_photos_and_takes_the_limit_at_random_but_fixed():
    frame = pl.DataFrame({"photo_id": [str(i) for i in range(100)]})
    stored = {"5", "6"}
    first = fetch.choose(frame, stored, 10)
    again = fetch.choose(frame, stored, 10)
    assert first.height == 10
    assert set(first["photo_id"].to_list()).isdisjoint(stored)
    assert first["photo_id"].to_list() == again["photo_id"].to_list()


def test_choose_takes_everything_when_fewer_than_the_limit():
    frame = pl.DataFrame({"photo_id": ["1", "2", "3"]})
    assert fetch.choose(frame, {"2"}, 10)["photo_id"].to_list() == ["1", "3"]


def test_the_fetch_paces_its_requests_at_two_a_second():
    sleeps = []
    now = [0.0]
    pacer = Pacer(fetch.REQUESTS_PER_SECOND, clock=lambda: now[0], sleep=sleeps.append)
    for _ in range(3):
        pacer.wait()
    assert sleeps == [0.5, 1.0]


def test_fetch_photo_returns_the_bytes_and_the_thumbnail_url(monkeypatch):
    asked = []
    monkeypatch.setattr(
        fetch, "graph_thumb_url", lambda token, pid: asked.append((token, pid)) or "https://cdn/x.jpg"
    )
    monkeypatch.setattr(fetch, "image_bytes", lambda url: asked.append(url) or b"jpeg")
    result = fetch.fetch_photo("tok", "1", UNPACED, sleep=_no_wait)
    assert asked == [("tok", "1"), "https://cdn/x.jpg"]
    assert result == {"status": "ok", "data": b"jpeg", "fetch_url": "https://cdn/x.jpg"}


def test_fetch_photo_records_a_refusal_for_good(monkeypatch):
    def refused(token, pid):
        raise _http(404)

    monkeypatch.setattr(fetch, "graph_thumb_url", refused)
    result = fetch.fetch_photo("tok", "1", UNPACED, sleep=_no_wait)
    assert result == {"status": "http_404", "data": None, "fetch_url": None}


def test_fetch_photo_retries_a_rate_limit_then_succeeds(monkeypatch):
    calls = []

    def flaky(token, pid):
        calls.append(pid)
        if len(calls) == 1:
            raise _http(429)
        return "https://cdn/x.jpg"

    monkeypatch.setattr(fetch, "graph_thumb_url", flaky)
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    result = fetch.fetch_photo("tok", "1", UNPACED, sleep=_no_wait)
    assert result is not None
    assert result["status"] == "ok"
    assert len(calls) == 2


def test_fetch_photo_leaves_a_persistent_server_error_for_later(monkeypatch):

    def broken(token, pid):
        raise _http(500)

    monkeypatch.setattr(fetch, "graph_thumb_url", broken)
    assert fetch.fetch_photo("tok", "1", UNPACED, sleep=_no_wait) is None


def test_row_of_matches_the_dataset_schema():
    source: fetch.Source = {
        "photo_id": "7",
        "Platform": "mapillary",
        "Image_URL": "mapillary://7",
        "Latitude": 1.0,
        "Longitude": 2.0,
        "Captured_At": "2024",
        "License": "CC-BY-SA",
    }
    row = fetch.row_of(source, "7", {"status": "ok", "data": b"jpeg", "fetch_url": "https://cdn/x.jpg"})
    table = pa.Table.from_pylist([row], schema=SCHEMA)
    assert table.column("url").to_pylist() == ["https://www.mapillary.com/app/?pKey=7"]
    assert table.column("bytes").to_pylist() == [4]
    assert table.to_pylist() == [
        {
            "image": {"bytes": b"jpeg", "path": "mapillary__7.jpg"},
            "platform": "mapillary",
            "photo_id": "7",
            "status": "ok",
            "url": "https://www.mapillary.com/app/?pKey=7",
            "fetch_url": "https://cdn/x.jpg",
            "bytes": 4,
            "lat": 1.0,
            "lon": 2.0,
            "captured_at": "2024",
            "license": "CC-BY-SA",
            "country": None,  # both are filled by `countries`
            "continent": None,
        }
    ]
    assert set(row) == set(SCHEMA.names)
    refused = fetch.row_of(source, "7", {"status": "http_404", "data": None, "fetch_url": None})
    assert (refused["image"], refused["bytes"], refused["status"]) == (None, None, "http_404")


def test_run_stores_the_ok_and_refused_photos_as_one_shard(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(fetch, "PHOTOS_PER_SHARD", 400)
    monkeypatch.setattr(fetch, "REQUESTS_PER_SECOND", 1e9)
    monkeypatch.setattr(
        fetch,
        "graph_thumb_url",
        lambda token, pid: (_ for _ in ()).throw(_http(404)) if pid == "2" else "https://cdn/x",
    )
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    table = _source([("mapillary", "mapillary://1"), ("mapillary", "mapillary://2")])
    hub = FakeHub(hub_root)
    counts = fetch.run(hub, hub, "tok", limit=10, work=tmp_path / "work", table=table)
    assert counts == {
        "chosen": 2,
        "stored_ok": 1,
        "refused_for_good": 1,
        "not_stored_retry_later": 0,
        "shards_written": 1,
    }
    stored = pq.read_table(hub_root / "data/mapillary/shard-00000.parquet")
    assert sorted(stored.column("status").to_pylist()) == ["http_404", "ok"]


def test_run_skips_photos_already_stored(tmp_path, hub_root, monkeypatch):
    monkeypatch.setattr(fetch, "REQUESTS_PER_SECOND", 1e9)
    asked = []
    monkeypatch.setattr(fetch, "graph_thumb_url", lambda token, pid: asked.append(pid) or "https://cdn/x")
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    monkeypatch.setattr(fetch.hub, "stored_photos", lambda api, fs, source: ({("mapillary", "1")}, []))
    table = _source([("mapillary", "mapillary://1"), ("mapillary", "mapillary://2")])
    hub = FakeHub(hub_root)
    counts = fetch.run(hub, hub, "tok", limit=10, work=tmp_path / "work", table=table)
    assert asked == ["2"]
    assert counts["chosen"] == 1


def test_graph_thumb_url_asks_the_graph_api_for_the_thumbnail(monkeypatch):
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        assert timeout == fetch.TIMEOUT_S
        return io.BytesIO(json.dumps({"id": "7", "thumb_1024_url": "https://cdn/x.jpg"}).encode())

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    assert fetch.graph_thumb_url("tok", "7") == "https://cdn/x.jpg"
    page, query = asked[0].split("?")
    assert page == "https://graph.mapillary.com/7"
    assert dict(parse_qsl(query)) == {"fields": "id,thumb_1024_url", "access_token": "tok"}


def test_image_bytes_reads_the_thumbnail(monkeypatch):
    asked = []
    monkeypatch.setattr(
        fetch.urllib.request,
        "urlopen",
        lambda url, timeout: asked.append((url, timeout)) or io.BytesIO(b"jpeg"),
    )
    assert fetch.image_bytes("https://cdn/x.jpg") == b"jpeg"
    assert asked == [("https://cdn/x.jpg", fetch.TIMEOUT_S)]


def test_fetch_photo_leaves_a_persistent_network_error_for_later(monkeypatch):
    calls = []

    def offline(token, pid):
        calls.append(pid)
        raise urllib.error.URLError("down")

    monkeypatch.setattr(fetch, "graph_thumb_url", offline)
    assert fetch.fetch_photo("tok", "1", UNPACED, sleep=_no_wait) is None
    assert len(calls) == fetch.RETRIES


def test_call_waits_once_after_a_rate_limit_then_returns_the_body():
    body = io.BytesIO(b"slow down")
    sleeps, answers = [], [_http(429, body), b"body"]

    def flaky():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert fetch._call(flaky, sleep=sleeps.append) == b"body"
    assert sleeps == [fetch.RETRY_FIRST_WAIT_S]
    assert body.closed  # the 429's body is freed before the wait


def test_call_raises_a_refusal_at_once_without_waiting():
    sleeps, calls = [], []

    def refused():
        calls.append(1)
        raise _http(404)

    with pytest.raises(urllib.error.HTTPError) as raised:
        fetch._call(refused, sleep=sleeps.append)
    raised.value.close()  # the caller frees the body of a raised answer, as fetch_photo does
    assert sleeps == []
    assert calls == [1]


def test_call_doubles_its_wait_and_gives_up_after_the_last_attempt():
    sleeps, calls = [], []

    def busy():
        calls.append(1)
        raise _http(503)

    with pytest.raises(urllib.error.HTTPError) as raised:
        fetch._call(busy, sleep=sleeps.append)
    raised.value.close()  # the caller frees the body of a raised answer, as fetch_photo does
    assert len(calls) == fetch.RETRIES
    assert sleeps == [fetch.RETRY_FIRST_WAIT_S, 2 * fetch.RETRY_FIRST_WAIT_S]


def test_call_retries_a_network_error_and_passes_the_arguments():
    sleeps, calls = [], []

    def offline_once(a, b):
        calls.append((a, b))
        if len(calls) == 1:
            raise TimeoutError
        return a + b

    assert fetch._call(offline_once, 1, 2, sleep=sleeps.append) == 3
    assert calls == [(1, 2), (1, 2)]
    assert len(sleeps) == 1


@pytest.mark.parametrize("error", [_http(501), ValueError("not json"), OSError("disk")])
def test_call_raises_other_errors_at_once(error):
    sleeps = []

    def failing():
        raise error

    with pytest.raises(type(error)):
        fetch._call(failing, sleep=sleeps.append)
    assert sleeps == []
    if isinstance(error, urllib.error.HTTPError):
        error.close()


def test_read_source_reads_the_columns_of_the_bucket_file(tmp_path, steps):
    local = tmp_path / "source.parquet"
    table = _source([("mapillary", "mapillary://1")]).append_column("extra", pa.array([0]))
    pq.write_table(table, local)

    class Bucket:
        def open(self, path, mode="rb"):
            assert path == fetch.BUCKET_FILE
            return local.open(mode)

        def info(self, path):
            return {"size": local.stat().st_size}

    assert fetch.read_source(Bucket()).column_names == fetch.SOURCE_COLUMNS
    assert "source table read: started" in steps()


def test_a_thumbnail_is_tried_again_after_the_wait_given(monkeypatch):
    answers, sleeps = [_http(503), b"jpeg"], []

    def flaky(url):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fetch, "graph_thumb_url", lambda token, pid: "https://cdn/x.jpg")
    monkeypatch.setattr(fetch, "image_bytes", flaky)
    result = fetch.fetch_photo("tok", "1", UNPACED, sleep=sleeps.append)
    assert result is not None
    assert result["data"] == b"jpeg"
    assert sleeps == [fetch.RETRY_FIRST_WAIT_S]


def test_run_numbers_its_shards_after_the_stored_ones_and_places_each_photo(
    tmp_path, hub_root, monkeypatch, steps
):
    monkeypatch.setattr(fetch, "PHOTOS_PER_SHARD", 2)
    monkeypatch.setattr(fetch, "REQUESTS_PER_SECOND", 1e9)
    asked = []
    monkeypatch.setattr(fetch, "graph_thumb_url", lambda token, pid: asked.append(token) or "https://cdn/x")
    monkeypatch.setattr(fetch, "image_bytes", lambda url: b"jpeg")
    monkeypatch.setattr(fetch.hub, "stored_photos", lambda *args: asked.append(args) or (set(), []))
    for name in ("mapillary/shard-00003.parquet", "flickr/shard-00009.parquet"):
        (hub_root / "data" / name).parent.mkdir(parents=True)
        (hub_root / "data" / name).write_text("stored before")
    square = {"type": "Polygon", "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]]}
    borders = countries.borders_from(
        [{"properties": {"ADMIN": "Squareland", "CONTINENT": "Asia"}, "geometry": square}]
    )
    fake = FakeHub(hub_root)
    table = _source([("mapillary", f"mapillary://{n}") for n in range(5)])

    counts = fetch.run(fake, fake, "tok", limit=10, work=tmp_path / "work", table=table, borders=borders)

    assert counts["shards_written"] == 3
    assert asked == [(fake, fake, "mapillary"), *["tok"] * 5]
    shards = [f"data/mapillary/shard-{n:05d}.parquet" for n in (4, 5, 6)]
    assert [path for path, _ in fake.uploads] == shards
    assert all(str(message).startswith("mapillary photos, capped fetch") for _, message in fake.uploads)
    tables = [pq.read_table(hub_root / path) for path in shards]
    assert [t.column("photo_id").to_pylist() for t in tables] == [["0", "1"], ["2", "3"], ["4"]]
    assert tables[2].schema.equals(SCHEMA)
    assert tables[2].select(["country", "continent"]).to_pylist() == [
        {"country": "Squareland", "continent": "Asia"}
    ]
    assert "photos fetched: started, 5 to do" in steps()


@pytest.mark.parametrize("error", [IncompleteRead(b"half", 10), ConnectionResetError(), BadStatusLine("x")])
def test_fetch_photo_retries_a_dropped_or_cut_answer_then_leaves_it_for_later(monkeypatch, error):
    calls = []

    def dropped(url):
        calls.append(url)
        raise error

    monkeypatch.setattr(fetch, "graph_thumb_url", lambda token, pid: "https://cdn/x.jpg")
    monkeypatch.setattr(fetch, "image_bytes", dropped)
    assert fetch.fetch_photo("tok", "1", UNPACED, sleep=_no_wait) is None
    assert len(calls) == fetch.RETRIES


@pytest.mark.parametrize("answer", [b"null", b"[]", b"{}", b"{", b"\xff"])
def test_fetch_photo_leaves_a_broken_graph_answer_for_later(monkeypatch, answer):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(answer))
    assert fetch.fetch_photo("tok", "1", UNPACED, sleep=_no_wait) is None
