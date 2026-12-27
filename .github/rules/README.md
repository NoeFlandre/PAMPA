# Lint rules from past bugs

474 of the commits up to December 2026 fixed a bug. These rules refuse the code behind the ones that a rule can see.
`make rules` runs them, in CI and before each commit. They are [ast-grep](https://ast-grep.github.io) rules: a pattern of
code, a message, and what to write in its place.

| Rule | What broke |
|---|---|
| `whole-files` | a killed job left half a file, and the next run took it for a finished one |
| `one-way-to-write-parquet` | nobody could tell which code had made a published table |
| `one-temporary-name` | two jobs wrote in the same temporary file |
| `timeouts` | a server that did not answer held a job until its time was up |
| `one-way-to-the-network` | each script had its own download, and its own missing retry |
| `clean-workers` | a copied process waited forever for a lock of Polars |
| `named-release` | a table was built from an old release that a default still named |
| `pinned-models` | the results followed the newest version of a model |
| `named-encoding` | a machine without a locale stopped at the first accent |
| `dates-with-a-format` | a guessed format turned dates into nulls |
| `no-division-by-a-norm` | a vector of zeros became NaN |
| `middle-of-two-longitudes` | a polygon across the 180th meridian landed in Africa |
| `one-clock` | a test failed for one hour, twice a day, and a difference of two times is wrong on the night the clocks change |
| `one-photo-reader` | one damaged photo stopped a job |
| `ties-are-settled`, `rows-in-order` | a card or a map changed at each run |
| `no-markup-by-regex` | eighteen fixes to one expression that read the charset of web pages |
| `strict-shell` | a script went on after a failed download |
| `reasons-for-exceptions` | asks for a reason above each exception |

## When a rule is in the way

Write the reason in a comment, then the exception. One that is no longer needed fails.

```python
# The header is enough, and quicker than embed.decode on millions of photos.
# ast-grep-ignore: one-photo-reader
```

## When you fix a bug

Ask which check would have refused it, and add the simplest one: a type, a rule of Ruff, a rule here, a test that does
not depend on the bug. A rule here is one file in `python/` or `shell/`, and one in `tests/` with the code that broke. `make
rules` fails when one of the two is missing.

`test_kept_rules.py` holds one line of code for each rule of Ruff and ty that past bugs asked for, and checks that every
package still refuses it. So a changed setting or a renamed rule cannot switch one off without a word.
