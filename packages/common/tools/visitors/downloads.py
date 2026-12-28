"""What the browser tests need from other sites: axe-core, and the libraries of an explorer's map.

The Spaces' environments hold no pampa_common, so that a Space cannot count on it. The tests that import this
module put its folder on their path.
"""

import functools
import urllib.request

from pampa_common.retry import retry


@functools.cache
def download(url: str) -> tuple[str, bytes]:
    """The content type and the content at ``url``, downloaded once. A site that is down is asked again."""

    def ask() -> tuple[str, bytes]:
        with urllib.request.urlopen(url, timeout=60) as answer:  # noqa: S310  addresses of our own
            return answer.headers["content-type"], answer.read()

    return retry(ask)
