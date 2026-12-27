"""Capped fetch of Mapillary photos that the source table lists only as mapillary://<id>.

Each photo is asked for through the official Graph API with the app's access token: its 1024 px thumbnail
URL first, then the image. At most REQUESTS_PER_SECOND requests start each second, across all threads.
A 429, a 5xx or a network error waits and tries again (`pampa_common.retry`: 30 s, then 60 s).
The photos are a fixed random sample (SEED) of those not stored yet.

Photos that come back ok, and photos refused for good (403, 404, 410), are stored in data/mapillary/ as
Parquet shards in the dataset schema. Other failures are not stored, so a later run can try them again.

Run:  MLY_TOKEN_FILE=... HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos mapillary-fetch --limit 2000
"""

from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common import countries, parquet, retry
from pampa_common.log import counted, say, stage
from pampa_common.retry import Pacer
from pampa_common.rows import rows as typed_rows

from pampa_photos import hub
from pampa_photos.config import work_root
from pampa_photos.fetch import links
from pampa_photos.hub import CommitBuffer, HubApi, HubFs
from pampa_photos.schema import SCHEMA

if TYPE_CHECKING:
    from collections.abc import Callable

    from pampa_photos.schema import PhotoRow

SOURCE = "mapillary"
MLY_PREFIX = "mapillary://"
GRAPH = "https://graph.mapillary.com"
BUCKET_FILE = (
    "buckets/NoeFlandre/ananthu-data/ananthu-neptune/online/full_pipeline_output/geo_space_cleaned.parquet"
)
SOURCE_COLUMNS = [
    "Platform",
    "Image_URL",
    "Latitude",
    "Longitude",
    "Captured_At",
    "License",
]
TOKEN_FILE = Path("~/.config/pampa/mapillary_token")
SEED = 0
LIMIT = 2000
PHOTOS_PER_SHARD = 400
WORKERS = 4
REQUESTS_PER_SECOND = 2.0  # across all threads
RETRY_FIRST_WAIT_S = 30.0  # then doubled: the Graph API counts its rate limits per minute
RETRIES = 3
TIMEOUT_S = 60
RETRY_CODES = frozenset({429, 500, 502, 503, 504})
# No answer, or one cut short
NO_ANSWER = (urllib.error.URLError, TimeoutError, ConnectionError, HTTPException)
REFUSED = frozenset({403, 404, 410})


class Source(TypedDict):
    """One photo to fetch: its id, and what the source table says of it."""

    photo_id: str
    Platform: str
    Image_URL: str
    Latitude: float | None
    Longitude: float | None
    Captured_At: str | None
    License: str | None


class Answer(TypedDict):
    """How the fetch of a photo ended: its bytes and their address when it worked."""

    status: str
    data: bytes | None
    fetch_url: str | None


def candidates(table: pa.Table) -> pl.DataFrame:
    """The Mapillary rows listed as mapillary://<id>: one per photo id, the id as `photo_id`, sorted."""
    frame = pl.DataFrame(table).filter(
        (pl.col("Platform") == SOURCE) & pl.col("Image_URL").str.starts_with(MLY_PREFIX)
    )
    frame = frame.with_columns(photo_id=pl.col("Image_URL").str.strip_prefix(MLY_PREFIX))
    return frame.unique("photo_id", keep="first", maintain_order=True).sort("photo_id")


def choose(frame: pl.DataFrame, stored: set[str], limit: int) -> pl.DataFrame:
    """Up to `limit` photos not stored yet: a fixed random sample, in id order."""
    fresh = frame.filter(~pl.col("photo_id").is_in(sorted(stored)))
    if fresh.height <= limit:
        return fresh
    picked = sorted(random.Random(SEED).sample(range(fresh.height), limit))  # noqa: S311 - a fixed sample, not security
    return fresh.with_row_index("row").filter(pl.col("row").is_in(picked)).drop("row")


def graph_thumb_url(token: str, photo_id: str) -> str:
    """The 1024 px thumbnail URL of one image, from the Graph API."""
    query = urllib.parse.urlencode({"fields": "id,thumb_1024_url", "access_token": token})
    with urllib.request.urlopen(f"{GRAPH}/{photo_id}?{query}", timeout=TIMEOUT_S) as response:  # noqa: S310
        return str(json.loads(response.read())["thumb_1024_url"])


def image_bytes(url: str) -> bytes:
    """The bytes of a thumbnail URL returned by the Graph API."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:  # noqa: S310
        return bytes(response.read())


def _retryable(error: BaseException) -> bool:
    """True when a failed request may be tried again: a 429 or 5xx in RETRY_CODES, or a network error.

    The body of an HTTP error answer, which holds an open file, is freed before the wait.
    """
    if not isinstance(error, NO_ANSWER):
        return False
    if isinstance(error, urllib.error.HTTPError):
        if error.code not in RETRY_CODES:
            return False
        error.close()
    return True


def _call[T](function: Callable[..., T], *args: object, sleep: Callable[[float], None] | None = None) -> T:
    """Run one request, at most RETRIES times while it fails with an error `_retryable` accepts.

    The wait doubles from RETRY_FIRST_WAIT_S. `sleep` defaults to a real wait.
    """
    return retry.retry(
        lambda: function(*args),
        attempts=RETRIES,
        first_s=RETRY_FIRST_WAIT_S,
        sleep=sleep,
        again=_retryable,
    )


def fetch_photo(
    token: str, photo_id: str, pacer: Pacer, *, sleep: Callable[[float], None] | None = None
) -> Answer | None:
    """The result of one photo: status ok with its bytes, or a refusal for good. None: failed for now.

    `sleep` is the wait between retries, a real wait by default.
    """
    try:
        pacer.wait()
        url = _call(graph_thumb_url, token, photo_id, sleep=sleep)
        pacer.wait()
        return {"status": "ok", "data": _call(image_bytes, url, sleep=sleep), "fetch_url": url}
    except urllib.error.HTTPError as error:
        error.close()  # the answer's body is not read: free it now
        if error.code in REFUSED:
            return {"status": f"http_{error.code}", "data": None, "fetch_url": None}
        return None
    except (*NO_ANSWER, KeyError, TypeError, ValueError):  # or an answer that is not the photo's
        return None


def row_of(source: Source, photo_id: str, result: Answer) -> PhotoRow:
    """One row of a shard in the dataset schema, from the source row and the fetch result."""
    data = result["data"]
    return {
        "image": None if data is None else {"bytes": data, "path": f"{SOURCE}__{photo_id}.jpg"},
        "platform": SOURCE,
        "photo_id": photo_id,
        "status": result["status"],
        "url": f"{links.MAPILLARY_PAGE}{photo_id}",
        "fetch_url": result["fetch_url"],
        "bytes": None if data is None else len(data),
        "lat": source["Latitude"],
        "lon": source["Longitude"],
        "captured_at": source["Captured_At"],
        "license": source["License"],
        "country": None,
        "continent": None,
    }


def read_source(fs: HubFs) -> pa.Table:
    """The source-table columns this fetch needs, read from the ananthu-data bucket."""
    with stage("source table read"), fs.open(BUCKET_FILE, "rb") as handle:
        return pq.read_table(handle, columns=SOURCE_COLUMNS)


def run(
    api: HubApi,
    fs: HubFs,
    token: str,
    *,
    limit: int,
    work: Path,
    table: pa.Table,
    borders: countries.Borders | None = None,
) -> dict[str, int]:
    """Fetch the chosen photos and store them as shards, each placed by `countries`. Returns the counts."""
    stored, _ = hub.stored_photos(api, fs, SOURCE)
    stored_ids = {photo_id for platform, photo_id in stored if platform == SOURCE}
    chosen = choose(candidates(table), stored_ids, limit)
    sources = typed_rows(chosen, Source)
    pacer = Pacer(REQUESTS_PER_SECOND)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        fetched = pool.map(lambda s: fetch_photo(token, s["photo_id"], pacer), sources)
        results = list(counted(fetched, "photos fetched", total=len(sources)))

    rows = [
        row_of(source, source["photo_id"], result)
        for source, result in zip(sources, results, strict=True)
        if result is not None
    ]
    placed = countries.place(pl.DataFrame(pa.Table.from_pylist(rows, schema=SCHEMA)), borders)
    stored_rows = cast("list[PhotoRow]", placed.to_arrow().cast(SCHEMA).to_pylist())
    _store(api, work, stored_rows)
    return _counts(sources, stored_rows)


def _store(api: HubApi, work: Path, rows: list[PhotoRow]) -> None:
    """Write the rows as new shards of PHOTOS_PER_SHARD photos and commit them."""
    number = hub.next_shard_number(hub.list_shards(api, SOURCE))
    buffer = CommitBuffer(api, f"{SOURCE} photos, capped fetch", limit=hub.COMMIT_BYTES)
    for start in range(0, len(rows), PHOTOS_PER_SHARD):
        local = work / hub.repo_path(SOURCE, number)
        parquet.save(
            local,
            pa.Table.from_pylist(rows[start : start + PHOTOS_PER_SHARD], schema=SCHEMA),
            compression="zstd",
        )
        buffer.add(local, hub.repo_path(SOURCE, number))
        number += 1
    buffer.flush()


def _counts(sources: list[Source], rows: list[PhotoRow]) -> dict[str, int]:
    """The counts of a run: photos chosen, stored ok, refused for good, left for later, and shards written."""
    statuses = [r["status"] for r in rows]
    return {
        "chosen": len(sources),
        "stored_ok": statuses.count("ok"),
        "refused_for_good": len(statuses) - statuses.count("ok"),
        "not_stored_retry_later": len(sources) - len(rows),
        "shards_written": -(-len(rows) // PHOTOS_PER_SHARD),
    }


def main(*, limit: int = LIMIT) -> None:
    """Download the Mapillary sample through the Graph API."""
    token_path = Path(os.environ.get("MLY_TOKEN_FILE", TOKEN_FILE)).expanduser()
    token = token_path.read_text(encoding="utf-8").strip()
    api, fs = hub.connect()
    table = read_source(fs)
    say(json.dumps(run(api, fs, token, limit=limit, work=work_root(), table=table)))
