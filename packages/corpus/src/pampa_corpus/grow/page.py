"""The main text of a web page, from the bytes that a site or an archive gave.

``w3lib`` finds the encoding (the byte order mark, the header, the page's own declaration, its bytes) and
Trafilatura the main text, with its tables and without the comments: the settings of the published pages.
Both are in the ``grow`` extra only, so they are imported when a page is read.
"""

import logging

_ONE_BYTE = ("cp12", "cp874", "iso8859", "koi8", "latin", "mac")
_UTF8 = "utf-8"
logging.getLogger("trafilatura").setLevel(logging.CRITICAL)  # an empty page is no news


def decoded(content: bytes, content_type: str, url: str) -> str:
    """The characters of the page at ``url``, whose header ``Content-Type`` was ``content_type`` or empty.

    Many pages in UTF-8 declare an older encoding of one byte per character. Text in such an encoding is
    almost never valid UTF-8, so valid UTF-8 wins over it.
    """
    from w3lib.encoding import html_to_unicode  # the `grow` extra

    encoding, text = html_to_unicode(content_type or None, content, url=url)
    if encoding.startswith(_ONE_BYTE):
        try:
            return content.decode(_UTF8)
        except UnicodeDecodeError:
            pass
    return text


def main_text(content: bytes, *, url: str, content_type: str = "") -> str:
    """The main text of the page at ``url``, empty when it has none."""
    import trafilatura  # the `grow` extra

    found = trafilatura.extract(
        decoded(content, content_type, url),
        url=url,
        output_format="txt",
        include_comments=False,
        include_tables=True,
    )
    return (found or "").strip()
