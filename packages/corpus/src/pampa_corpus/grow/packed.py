"""Unpack a page that its site sends packed (``Content-Encoding``), which some do without being asked."""

import zlib
from http.client import IncompleteRead

_GZIP = b"\x1f\x8b"  # how each gzip file starts, and no text does
_ZLIB = 8  # the low half of the first byte of zlib (RFC 1950). Deflate alone does not start so.


def _window(content: bytes, encoding: str) -> int | None:
    """What ``zlib`` needs to know to unpack ``content``. None for a page that is not packed."""
    if content.startswith(_GZIP):
        return zlib.MAX_WBITS | 16
    if encoding.strip().lower() != "deflate":
        return None
    # The standard means zlib by "deflate", but some sites leave out its header.
    return zlib.MAX_WBITS if content[0] & 15 == _ZLIB else -zlib.MAX_WBITS


def _part(content: bytes, window: int, most: int) -> tuple[bytes, bytes]:
    """The first part of ``content`` unpacked, up to ``most`` bytes, and what comes after it."""
    unpack = zlib.decompressobj(window)
    try:
        page = unpack.decompress(content, most)
    except zlib.error as error:
        raise ValueError(str(error)) from error
    if not unpack.eof and len(page) < most:
        raise IncompleteRead(page)
    return page, unpack.unused_data


def unpacked(content: bytes, encoding: str, most: int) -> bytes:
    """The page in ``content``, up to ``most`` bytes. One that is broken or not whole is an error.

    The first bytes tell gzip, because sites forget to name it, or name it and do not use it.
    """
    window = _window(content, encoding) if content else None
    if window is None:
        return content
    page, rest = _part(content, window, most)
    while rest.startswith(_GZIP) and len(page) < most:  # a gzip file can have several parts
        part, rest = _part(rest, window, most - len(page))
        page += part
    return page
