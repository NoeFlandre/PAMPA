import gzip
import zlib
from http.client import IncompleteRead

import pytest

from pampa_corpus.grow.packed import unpacked

PAGE = "<p>Un grand lac entouré de forêts.</p>".encode() * 9
GZIP = gzip.compress(PAGE, mtime=0)  # without the time, so that each test keeps its name
PARTS = gzip.compress(PAGE[:50], mtime=0) + gzip.compress(PAGE[50:], mtime=0)
BARE = zlib.compress(PAGE, wbits=-zlib.MAX_WBITS)  # how some sites understand "deflate"


@pytest.mark.parametrize(
    ("content", "encoding"),
    [
        (GZIP, "gzip"),
        (GZIP, "x-gzip"),
        (GZIP, ""),  # a site that forgets to say it
        (PARTS, "gzip"),
        (zlib.compress(PAGE), "deflate"),
        (zlib.compress(PAGE), " Deflate "),
        (BARE, "deflate"),
        (PAGE, "gzip"),  # a site that says it and does not do it
        (PAGE, "utf-8"),
        (PAGE, ""),
    ],
)
def test_a_page_is_unpacked_when_it_is_packed(content, encoding):
    assert unpacked(content, encoding, 1000) == PAGE


@pytest.mark.parametrize("encoding", ["gzip", "deflate", ""])
def test_an_empty_answer_stays_empty(encoding):
    assert unpacked(b"", encoding, 1000) == b""


@pytest.mark.parametrize(
    ("content", "encoding"),
    [(GZIP, "gzip"), (zlib.compress(PAGE), "deflate"), (BARE, "deflate")],
)
def test_a_packed_page_that_is_cut_is_an_error(content, encoding):
    with pytest.raises(IncompleteRead):
        unpacked(content[:-9], encoding, 1000)


def test_a_broken_packed_page_is_an_error():
    with pytest.raises(ValueError, match="invalid"):
        unpacked(GZIP[:10] + b"\xff" * 20, "gzip", 1000)


def test_a_small_answer_cannot_fill_the_memory():
    assert len(unpacked(gzip.compress(bytes(10_000_000)), "gzip", 1000)) == 1000
    assert len(unpacked(GZIP * 99, "gzip", 1000)) == 1000
