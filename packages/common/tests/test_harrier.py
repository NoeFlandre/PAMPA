import re

from pampa_common import harrier


def test_the_text_model_and_its_instruction_are_those_of_the_published_vectors():
    assert harrier.MODEL == "microsoft/harrier-oss-v1-0.6b"
    assert re.fullmatch(r"[0-9a-f]{40}", harrier.REVISION)
    assert harrier.PROMPT == "Instruct: Identify the land use or land cover described\nQuery: "
    assert harrier.MAX_TOKENS == 512
