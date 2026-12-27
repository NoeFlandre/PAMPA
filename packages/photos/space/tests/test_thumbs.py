"""Each thumbnail at its own address, and no photo at a wrong one."""

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from photos_explorer import thumbs
from photos_explorer.corpus import Corpus


@pytest.fixture
def corpus(sample):
    return Corpus(sample)


@pytest.fixture
def client(corpus):
    return TestClient(Starlette(routes=[thumbs.route(corpus)]))


def test_every_photo_has_its_thumbnail_at_its_address(corpus, client):
    for row in range(corpus.sampled):
        answer = client.get(thumbs.address(corpus, row))
        assert answer.content == corpus.thumb(row)
        assert answer.headers["content-type"] == "image/webp"
        assert "immutable" in answer.headers["cache-control"]


@pytest.mark.parametrize("wrong", ["abc/4", "abc/-1", "abc/one", "older/0"])
def test_a_photo_that_is_not_there_or_of_another_sample_is_not_found(client, wrong):
    assert client.get(f"{thumbs.FOLDER}/{wrong}").status_code == 404
