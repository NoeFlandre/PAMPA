"""``pampa_common.front_matter``: a card's YAML header in block style, without a YAML dependency."""

import yaml
from hypothesis import given
from hypothesis import strategies as st

from pampa_common import front_matter


def test_block_style_with_plain_and_quoted_scalars():
    meta = {
        "license": ["odbl", "cc-by-sa-4.0"],
        "pretty_name": "PAMPA Corpus",
        "configs": [
            {
                "config_name": "sentences",
                "data_files": [{"split": "train", "path": "data/*/*/*.parquet"}],
                "default": True,
            }
        ],
        "size_categories": ["10M<n<100M"],
    }
    assert front_matter.dump(meta) == (
        "license:\n"
        "- odbl\n"
        "- cc-by-sa-4.0\n"
        "pretty_name: PAMPA Corpus\n"
        "configs:\n"
        "- config_name: sentences\n"
        "  data_files:\n"
        "  - split: train\n"
        '    path: "data/*/*/*.parquet"\n'
        "  default: true\n"
        "size_categories:\n"
        '- "10M<n<100M"'
    )


def test_text_that_yaml_would_read_otherwise_is_quoted():
    assert front_matter.dump({"a": "yes", "b": "1.0", "c": "x: y", "d": "", "e": "-x"}) == (
        'a: "yes"\nb: "1.0"\nc: "x: y"\nd: ""\ne: "-x"'
    )


def test_numbers_and_empty_lists():
    assert front_matter.dump({"rows": 3, "f": False, "tags": []}) == "rows: 3\nf: false\ntags: []"


def test_nested_mapping():
    assert front_matter.dump({"dataset_info": {"splits": 1}}) == "dataset_info:\n  splits: 1"


def test_a_list_keeps_every_mapping():
    assert front_matter.dump({"configs": [{"a": 1, "b": 2}, {"a": 3}]}) == (
        "configs:\n- a: 1\n  b: 2\n- a: 3"
    )


def test_quoted_text_keeps_its_accents_and_its_last_space():
    assert front_matter.dump({"a": "été: chaud", "b": "word "}) == 'a: "été: chaud"\nb: "word "'


_TEXT = st.text(max_size=12) | st.sampled_from(["no", "a\n", "x: y", "- a", "<<", "\x85", "\u2028", "\ufeff"])
_VALUES = st.recursive(
    _TEXT | st.booleans() | st.integers(),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_TEXT, inner, max_size=3),
    max_leaves=6,
).filter(lambda value: not _nested_lists(value))


def _nested_lists(value: object) -> bool:
    """A list directly in a list: no card has one."""
    children = list(value.values()) if isinstance(value, dict) else value if isinstance(value, list) else []
    in_list = isinstance(value, list) and any(isinstance(child, list) for child in children)
    return in_list or any(map(_nested_lists, children))


@given(st.dictionaries(_TEXT, _VALUES, min_size=1, max_size=3))
def test_yaml_reads_back_any_keys_and_values(meta):
    assert yaml.safe_load(front_matter.dump(meta)) == meta
