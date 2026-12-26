"""The test suite never reaches the Hub, whatever the environment it runs in holds."""

from huggingface_hub import constants, get_token
from pampa_common import hub


def test_the_tests_run_offline_and_without_a_token():
    # A test whose fake misses a call would otherwise publish to the real repos with the runner's token, as
    # a fixture once emptied the Corpus Explorer Space and its data.
    assert constants.HF_HUB_OFFLINE
    assert get_token() is None
    assert not hub.token()
