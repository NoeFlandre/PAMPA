import hashlib

from hypothesis import given
from hypothesis import strategies as st

from pampa_common.digest import sha256_text


def test_sha256_text_does_not_normalise():
    assert sha256_text("é") != sha256_text("e\u0301")  # composed and decomposed é are two texts


@given(st.text())
def test_sha256_text_matches_hashlib_on_any_text(text):
    assert sha256_text(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()
