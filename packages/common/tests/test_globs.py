import re

import pytest

from pampa_common import globs


@pytest.mark.parametrize(
    ("pattern", "path", "named"),
    [
        pytest.param("data/*", "data/a.parquet", True, id="a name"),
        pytest.param("data/*", "data/a/b.parquet", False, id="a name is not a path"),
        pytest.param("a?.png", "ab.png", True, id="one character"),
        pytest.param("a?b", "a/b", False, id="one character is not a slash"),
        pytest.param("data/**", "data/a/b.parquet", True, id="a path"),
        pytest.param("**/m.parquet", "m.parquet", True, id="a path can be empty"),
        pytest.param("**/m.parquet", "am.parquet", False, id="a path ends with a slash"),
        pytest.param("a.png", "aXpng", False, id="a point is a point"),
    ],
)
def test_a_glob_names_files(pattern, path, named):
    assert bool(re.fullmatch(globs.expression(pattern), path)) is named


def test_an_example_is_a_file_of_its_glob():
    assert globs.example("a/**/b?/**/*.png") == "a/x/bx/x/x.png"
