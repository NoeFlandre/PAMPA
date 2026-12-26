"""``pampa_common.layout``: the file names and footer metadata every published table shares."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pampa_common import layout

COMMIT = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"


def test_shard_file_is_the_hub_naming():
    assert layout.shard_file(0, 1) == "train-00000-of-00001.parquet"
    assert layout.shard_file(41, 198) == "train-00041-of-00198.parquet"


@given(st.integers(0, 99_998), st.integers(1, 99_999))
def test_shard_file_numbers_round_trip(index, count):
    if index >= count:
        with pytest.raises(ValueError, match="index"):
            layout.shard_file(index, count)
        return
    assert layout.shard_index(layout.shard_file(index, count)) == (index, count)


def test_shard_file_says_which_indexes_exist():
    with pytest.raises(ValueError, match=r"^shard index 3 is outside 0\.\.2$"):
        layout.shard_file(3, 3)


def test_shard_index_rejects_other_names():
    with pytest.raises(ValueError, match=r"shard-00007\.parquet"):
        layout.shard_index("shard-00007.parquet")


def test_provenance_is_parquet_footer_metadata():
    footer = layout.provenance(model="google/gemma-4-E4B-it", model_revision=COMMIT, code_commit="30271d9")
    assert footer == {
        b"model": b"google/gemma-4-E4B-it",
        b"model_revision": COMMIT.encode(),
        b"code_commit": b"30271d9",
    }


def test_provenance_keeps_extra_keys_after_the_shared_ones():
    footer = layout.provenance(model="m/m", model_revision=COMMIT, code_commit="30271d9", normalised="true")
    assert list(footer) == [b"model", b"model_revision", b"code_commit", b"normalised"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("model_revision", "main"), ("model_revision", "v2.3"), ("code_commit", "abc"), ("code_commit", "")],
)
def test_provenance_needs_commits_not_branches_or_tags(field, value):
    fields = {"model": "m/m", "model_revision": COMMIT, "code_commit": "30271d9", field: value}
    with pytest.raises(ValueError, match=f"^{field} must be a commit hash"):
        layout.provenance(**fields)


def test_provenance_needs_a_hub_model_id():
    with pytest.raises(ValueError, match="model"):
        layout.provenance(model="gemma", model_revision=COMMIT, code_commit="30271d9")


def test_read_provenance_is_the_inverse():
    footer = layout.provenance(model="m/m", model_revision=COMMIT, code_commit="30271d9", prompt_sha256="ab")
    assert layout.read_provenance(footer) == {
        "model": "m/m",
        "model_revision": COMMIT,
        "code_commit": "30271d9",
        "prompt_sha256": "ab",
    }


def test_read_provenance_drops_other_writers_keys():
    assert layout.read_provenance({b"geo": b"{}", b"ARROW:schema": b"x", b"model": b"m/m"}) == {
        "model": "m/m"
    }


def test_every_alias_names_a_hub_model():
    assert set(layout.MODEL_ALIASES) == {"gemma4", "lfm25", "lfm3_vl"}
    for model in layout.MODEL_ALIASES.values():
        assert layout.provenance(model=model, model_revision=COMMIT, code_commit="30271d9")


def test_glossary_line_names_each_alias_and_its_model():
    line = layout.glossary(["lfm3_vl", "gemma4"])
    assert line == (
        "`lfm3_vl` is [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B) and "
        "`gemma4` is [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)"
    )


def test_glossary_line_of_one_alias_and_of_three():
    gemma, lfm, vision = (layout.glossary([alias]) for alias in ("gemma4", "lfm25", "lfm3_vl"))
    assert gemma == "`gemma4` is [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)"
    assert layout.glossary(["gemma4", "lfm25", "lfm3_vl"]) == f"{gemma}, {lfm} and {vision}"


def test_code_commit_is_the_one_the_job_exports():
    assert layout.code_commit({"CODE_COMMIT": COMMIT}) == COMMIT


@pytest.mark.parametrize("environ", [{}, {"CODE_COMMIT": "unknown"}])
def test_code_commit_must_be_known(environ):
    with pytest.raises(ValueError, match="CODE_COMMIT"):
        layout.code_commit(environ)
