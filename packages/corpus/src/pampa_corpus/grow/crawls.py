"""Find the copies of lost web pages in Common Crawl, a public archive of the web.

Each crawl has an index of its copies, sorted by address and cut into compressed blocks, in 300 files of about
1 GB. ``cluster.idx`` says which address starts each block, so only the blocks that can hold an address are
looked at. When a file has ``WHOLE_FROM`` such blocks, it is read whole, as it arrives, and not kept.
Otherwise each block is a small read. Common Crawl refuses many small reads of its indexes, not whole files.

One request at a time, ``PER_SECOND``. Common Crawl refuses a faster reader for a while, with a 403.

The crawls below hold 84% of the copies that 13 crawls of 2017 to 2026 have for a sample of 400 lost pages.
"""

import gzip
import json
import re
import threading
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from functools import partial
from http import HTTPStatus
from http.client import HTTPException
from itertools import chain, islice
from mmap import ACCESS_READ, mmap
from pathlib import Path
from typing import BinaryIO, NamedTuple
from urllib.parse import quote, unquote_to_bytes, urlsplit

import polars as pl
from pampa_common import parquet, pinned, retry
from pampa_common.log import counted

from pampa_corpus.grow import web

HOST = "https://data.commoncrawl.org"
# The newest first: its copy is the closest to the place of today. Each with the checksum of its cluster.idx.
CRAWLS = {
    "CC-MAIN-2023-50": "5920b6c08c9e1f30a36a26b54c6ce9e2f22e83fa658b33865a7e0117b74b8d57",
    "CC-MAIN-2021-31": "b23d03bd9f9fa7ab38b9b8760ff5675cbee97f99eacba4fa58bc04b5b5864222",
    "CC-MAIN-2019-35": "2db94c5b09ff4459d7919d8c18c2639f5b5bce931c2766ac5a0a585538218a8b",
    "CC-MAIN-2018-34": "d702fcc12f98b9ba3f1ab7a70afc65a1630707beb363285db9a980d3fbc3b9d2",
    "CC-MAIN-2017-34": "4a461ba874b8959ef44e82690be0831d741ba915cc0464236a9c951cf9ee7501",
}
PER_SECOND = 1.0
WHOLE_FROM = 25  # blocks: a whole file takes about as many seconds
_ATTEMPTS, _FIRST_WAIT_S = 10, 5.0  # half an hour in all, when it refuses
_BLOCKS = 3  # the most read for one address: a home page can have many copies
_COPIES = 2  # the newest that are kept, of one address in one crawl
_CHUNK = 1 << 20
_USUAL_PORTS = (None, 80, 443)
_AS_THEY_ARE = "!\"$&'()*+,-./:;<=>?@[\\]^_`{|}~"
_LISTED = {
    "key": pl.String,
    "captured": pl.String,  # when, as 20231204153000. Null in the only row of an address without a copy
    "filename": pl.String,
    "offset": pl.Int64,
    "length": pl.Int64,
}


class Block(NamedTuple):
    """A compressed part of a file of the archive."""

    file: str
    start: int
    length: int


class Listed(NamedTuple):
    """A copy that an index lists."""

    captured: str
    block: Block
    crawl: str


def _same(part: str) -> str:
    """``part`` of an address, written the one way that the index writes it."""
    return quote(unquote_to_bytes(part), safe=_AS_THEY_ARE).lower()


def key(url: str) -> str:
    """The name of ``url`` in an index: ``fr,lac)/plan?a=1`` for ``https://www.lac.fr/Plan/?a=1``."""
    parts = urlsplit(url)
    host = re.sub(r"^www\d*\.", "", (parts.hostname or "").rstrip("."))
    port = "" if parts.port in _USUAL_PORTS else f":{parts.port}"
    path = re.sub("/+", "/", _same(parts.path)).rstrip("/") or "/"
    query = "&".join(sorted(_same(parts.query).split("&"), key=lambda pair: pair.partition("=")[::2]))
    return f"{','.join(reversed(host.split('.')))}{port}){path}{query and f'?{query}'}"


class Files:
    """The files of the archive, read one request at a time."""

    def __init__(
        self,
        *,
        ask: Callable[[str, Mapping[str, str]], web.Answer] = web.ask,
        stream: Callable[[str], AbstractContextManager[BinaryIO]] = web.stream,
    ) -> None:
        self._ask, self._stream = ask, stream
        self._lock, self._pacer = threading.Lock(), retry.Pacer(PER_SECOND)

    def read(self, block: Block) -> bytes:
        """The content of ``block``, asked on its own."""
        return self._patiently(lambda: gzip.decompress(self._part(block)))

    def search[T](self, blocks: Sequence[Block], use: Callable[[bytes], Iterable[T]]) -> list[T]:
        """What ``use`` finds in ``blocks`` of one file, in their order. Many are read with the whole file."""
        if len(blocks) < WHOLE_FROM:
            return list(chain.from_iterable(use(self.read(block)) for block in blocks))
        return self._patiently(lambda: list(chain.from_iterable(map(use, self._whole(blocks)))))

    def _patiently[T](self, ask: Callable[[], T]) -> T:
        """What ``ask`` gives. It is asked again, later and later, while the archive says to slow down."""

        def paced() -> T:
            self._pacer.wait()
            return ask()

        def again(error: BaseException) -> bool:  # it slows a reader down with a 403 too
            return isinstance(error, OSError | HTTPException)

        with self._lock:
            return retry.retry(paced, attempts=_ATTEMPTS, first_s=_FIRST_WAIT_S, again=again)

    def _part(self, block: Block) -> bytes:
        last = block.start + block.length - 1
        answer = self._ask(f"{HOST}/{block.file}", {"Range": f"bytes={block.start}-{last}"})
        if answer.status != HTTPStatus.PARTIAL_CONTENT:
            raise ConnectionError(f"{block.file}: http_{answer.status}")
        return answer.content

    def _whole(self, blocks: Iterable[Block]) -> Iterator[bytes]:
        """The content of each of ``blocks``, while their file arrives. The rest of the file is dropped."""
        position = 0
        with self._stream(f"{HOST}/{next(iter(blocks)).file}") as file:
            for block in blocks:
                while position < block.start:
                    position += len(_some(file, min(_CHUNK, block.start - position)))
                yield gzip.decompress(_some(file, block.length))
                position += block.length


def _some(file: BinaryIO, length: int) -> bytes:
    """The next ``length`` bytes of ``file``."""
    data = file.read(length)
    if len(data) < length:
        raise ConnectionError("a file of the archive arrived cut")
    return data


def _blocks(clusters: mmap, wanted: bytes, folder: str) -> Iterator[Block]:
    """The blocks that can hold the lines that start with ``wanted``."""

    def line_at(position: int) -> bytes:
        end = clusters.find(b"\n", position)
        return clusters[clusters.rfind(b"\n", 0, position) + 1 : end if end >= 0 else None]

    position = bisect_left(range(len(clusters)), wanted, key=line_at)
    line = line_at(max(position - 1, 0))  # the lines may start inside the block before
    while True:
        _, file, start, length, *_ = line.decode().split("\t")
        yield Block(f"{folder}/{file}", int(start), int(length))
        line = line_at(position) if position < len(clusters) else b""
        position += len(line) + 1
        if not line.startswith(wanted):
            return


def _is_page(copy: Mapping[str, str]) -> bool:
    return copy.get("status") == "200" and "html" in copy.get("mime-detected", copy.get("mime", ""))


def _pages(wanted: Collection[bytes], lines: bytes) -> Iterator[tuple[str, str, str, int, int]]:
    """The rows (``_LISTED``) of the copies of ``wanted`` pages in ``lines`` of an index."""
    for line in lines.splitlines():
        name, _, about = line.partition(b" ")
        if name in wanted:
            captured, _, told = about.decode().partition(" ")
            copy = json.loads(told)
            if _is_page(copy):
                yield name.decode(), captured, str(copy["filename"]), int(copy["offset"]), int(copy["length"])


class Index:
    """The index of ``crawl``, whose ``cluster.idx`` and answers are kept in ``folder``."""

    def __init__(self, crawl: str, folder: Path, files: Files) -> None:
        self.crawl, self._kept, self._files = crawl, folder / crawl, files
        self._folder = f"cc-index/collections/{crawl}/indexes"
        clusters = pinned.fetch(f"{HOST}/{self._folder}/cluster.idx", CRAWLS[crawl], self._kept)
        with clusters.open("rb") as file:
            self._clusters = mmap(file.fileno(), 0, access=ACCESS_READ)

    def copies(self, keys: Iterable[str]) -> pl.DataFrame:
        """The copies (``_LISTED``) of the pages named ``keys``: the newest of each, first."""
        wanted = self._wanted(keys)
        tables = [
            self._of_file(file, wanted[file])
            for file in counted(sorted(wanted), f"files of the index of {self.crawl} read")
        ]
        found = pl.concat([pl.DataFrame(schema=_LISTED), *tables]).drop_nulls("captured")
        return found.sort("key", "captured", descending=[False, True]).group_by("key").head(_COPIES)

    def _wanted(self, keys: Iterable[str]) -> dict[str, dict[str, list[Block]]]:
        """The blocks to look at, for each file and then for each of ``keys``."""
        wanted: defaultdict[str, defaultdict[str, list[Block]]] = defaultdict(partial(defaultdict, list))
        for name in keys:
            for block in islice(_blocks(self._clusters, f"{name} ".encode(), self._folder), _BLOCKS):
                wanted[block.file][name].append(block)
        return {file: dict(blocks) for file, blocks in wanted.items()}

    def _of_file(self, file: str, wanted: Mapping[str, Sequence[Block]]) -> pl.DataFrame:
        """What ``file`` says of the ``wanted`` keys. They are kept, and only new keys are asked."""
        kept = self._kept / f"{Path(file).stem}.parquet"
        known = pl.read_parquet(kept) if kept.exists() else pl.DataFrame(schema=_LISTED)
        old = set(known["key"])
        if new := {name: blocks for name, blocks in wanted.items() if name not in old}:
            known = pl.concat([known, self._asked(new)])
            parquet.save(kept, known)
        return known.filter(pl.col("key").is_in(list(wanted)))

    def _asked(self, wanted: Mapping[str, Sequence[Block]]) -> pl.DataFrame:
        """The rows of the ``wanted`` keys, whose blocks are all in one file."""
        blocks = sorted(set(chain.from_iterable(wanted.values())))
        found = self._files.search(blocks, partial(_pages, {name.encode() for name in wanted}))
        without = sorted(wanted.keys() - {row[0] for row in found})
        rows = [*found, *((name, None, None, None, None) for name in without)]
        return pl.DataFrame(rows, schema=_LISTED, orient="row")


def listed(keys: Collection[str], folder: Path, files: Files) -> dict[str, list[Listed]]:
    """The copies of the pages named ``keys`` in ``CRAWLS``, the newest first."""
    copies: dict[str, list[Listed]] = {name: [] for name in keys}
    for crawl in CRAWLS:
        for name, captured, file, start, length in Index(crawl, folder, files).copies(keys).iter_rows():
            copies[name].append(Listed(captured, Block(file, start, length), crawl))
    return copies
