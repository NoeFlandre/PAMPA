"""The file patterns of the dataset cards and of ``steps.toml``, as regular expressions.

``*`` is any name, ``?`` one character of it, and ``**`` any path. ``**/`` may also be no folder at all.
Standard library only.
"""

import re

_WILDCARDS = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
_WILDCARD = re.compile(r"(\*\*/|\*\*|\*|\?)")


def expression(pattern: str) -> str:
    """The regular expression of the glob ``pattern``."""
    return "".join(_WILDCARDS.get(part, re.escape(part)) for part in _WILDCARD.split(pattern))


def example(pattern: str) -> str:
    """A made-up file that the glob ``pattern`` names."""
    return _WILDCARD.sub(lambda part: "x/" if part[0] == "**/" else "x", pattern)
