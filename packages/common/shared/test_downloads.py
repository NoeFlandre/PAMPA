"""What the browser tests download from other sites (``tools/visitors/downloads.py``)."""

import io
import urllib.request
from email.message import Message
from urllib.error import HTTPError
from urllib.response import addinfourl

import pytest
from downloads import download


@pytest.fixture
def statuses(monkeypatch):
    """The statuses that a site answers with, one for each time it is asked."""
    left: list[int] = []
    headers = Message()
    headers["content-type"] = "text/javascript"

    def urlopen(url, timeout):
        assert timeout
        if (status := left.pop(0)) != 200:
            raise HTTPError(url, status, "no", Message(), io.BytesIO())
        return addinfourl(io.BytesIO(b"axe"), headers, url, status)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda _: None)
    return left


def test_a_site_that_is_down_for_a_moment_is_asked_again(statuses):
    statuses += [503, 503, 200]
    assert download("https://site.test/axe") == ("text/javascript", b"axe")
    assert download("https://site.test/axe")[1] == b"axe"  # kept: the site has no answer left


def test_a_file_that_is_gone_fails_at_once(statuses):
    statuses += [404, 200]
    with pytest.raises(HTTPError, match="404"):
        download("https://site.test/gone")
    assert statuses == [200]
