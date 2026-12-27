# pampa-common

[![CI](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml/badge.svg)](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://noeflandre.github.io/PAMPA/common/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The code and tooling that the PAMPA packages share, written once:
[`packages/corpus`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus),
[`packages/assessment`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/assessment) and
[`packages/photos`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos).
It supports Python 3.11 and later.

| Module | What it does | Dependencies |
|---|---|---|
| `pampa_common.hub` | The one door to the Hugging Face Hub: reads that are paced and retried, writes that go to a pull request and land once ([decision](docs/adr/0001-one-door-to-the-hub.md)) | `[hub]` extra |
| `pampa_common.retry` | Retry a Hub or HTTP call while its failure is transient (no answer, 429, 5xx), the wait the server asks for first | stdlib |
| `pampa_common.files` | `save(path, write)`, `save_text(path, text)` and `replacing(path)`: write a file or a folder beside it, then swap it in whole, or drop it if the write fails. Safe with several processes, and clears what killed ones left | stdlib |
| `pampa_common.clock` | `now()`: the time of day in UTC, read in this one place | stdlib |
| `pampa_common.dispatch` | Keep GPU jobs going on Grid'5000, within the usage policy, until a project has nothing left ([docs](docs/dispatch.md)) | stdlib |
| `pampa_common.marks` | The pass marks of a run compared with the published results: one line each, status 1 when one fails ([checks of the real models](docs/real-check.md)) | stdlib |
| `pampa_common.log` | `say()`: one UTC-timestamped progress line per job step; `stage()` and `counted()`: when a long step starts, how many items are done and how long it takes; one OAR log folder per package, `~/pampa-logs/<name>/`, pruned after 30 days by `python -m pampa_common.log prune` | stdlib |
| `pampa_common.layout` | The shard file names and Parquet footer metadata of every published table ([vocabulary](docs/vocabulary.md)) | stdlib |
| `pampa_common.digest` | The SHA-256 of a text, the key of texts, prompts and vectors | stdlib |
| `pampa_common.text_keys` | The same key for a whole column, as a polars expression | polars, which the packages bring |
| `pampa_common.rows` | The rows of a table as typed dictionaries, once the table has every column that the type names | polars, which the packages bring |
| `pampa_common.front_matter`, `card`, `citation`, `stac` | A dataset card's YAML header, its link to the code and image, the `CITATION.cff` and the STAC Collection | stdlib |
| `pampa_common.cli` | The option parsers the command lines share | stdlib |
| `pampa_common.crap` | Fail when a function's CRAP score reaches a threshold, except the functions frozen when a package adopted the gate | `[tools]` extra |
| `pampa_common.mutation` | Fail when the mutation score falls below a floor that only goes up | `[tools]` extra |
| `pampa_common.made_by` | The commit of the code, the command and the inputs of what a process writes, and whether that is enough to publish it | stdlib |
| `pampa_common.parquet` | The one way to write a Parquet file: `save(path, table)` and `writer(path, schema)` write it whole, with what made it in its footer. `footer(file)` reads it back | `[parquet]` extra |
| `pampa_common.card_check` | Check that a dataset card on the Hub, its code snippets included, matches the dataset's files and the description of its tables and, with `--skeleton`, its frozen structure | `[tools]` extra |
| `pampa_common.crosscheck` | Download a version of a dataset, check that its tables and its card agree with each other, and show the rows that do not | `[tools]` extra |
| `pampa_common.tables` | The one description of a dataset's tables: columns, types, meaning, allowed values. The card check, the card's column tables and the docs page of the tables read it | stdlib |
| `pampa_common.links` | Open every link of the website, the READMEs and the dataset cards, and name the broken ones (`make links` at the root) | `[tools]` extra |
| `pampa_common.examples` | Run the Python and SQL examples of the same pages, reading only first rows, and name those that fail (`make examples` at the root) | `[examples]` extra |
| `pampa_common.pages` | The pages that `links` and `examples` read: those of this repository and of the Hugging Face repositories | `[tools]` extra |
| `pampa_common.columns` | Fail when the code reads a column or a key that no `tables.py` describes, that its file does not make and that its `pyproject.toml` does not list (`make columns` at the root) | stdlib |
| `pampa_common.doc_names` | Fail when the documentation names a command, an option, a file or a `make` target that does not exist (`make doc-names` at the root) | stdlib |
| `pampa_common.card` | What the three dataset cards share: their tables, the version they describe, and the image the job ran from | stdlib |
| `pampa_common.skeleton` | Lock a dataset card's structure (headings, table columns) in a snapshot, and check that every table and figure has an intro and a `*Table:*`/`*Figure:*` caption. `require` refuses a card that breaks either rule | stdlib |
| `pampa_common.steps` | The list of how each file of the datasets is made, `steps.toml`, and the check that it agrees with the repository (`make workflows` at the root) | stdlib |
| `pampa_common.next_steps` | What is out of date in a new version of a dataset, and the steps to run, in order (`make next-steps`) | `[tools]` extra |
| `pampa_common.inputs` | Check that each outside input of `inputs.csv` is locked in the code (`make workflows` at the root), still online and unchanged (`make inputs`) | `[tools]` extra |
| `pampa_common.page_flaws` | Known security flaws in the libraries that a web page loads by link, which no lock file lists (`make audit` at the root) | `[tools]` extra |
| `pampa_common.pinned` | Download a file from outside the Hub once, or list the files of a public S3 folder, and refuse them if they changed | stdlib |
| `pampa_common.countries` | The country and continent of a point, from its coordinates and the pinned Natural Earth borders | `[places]` extra |
| `pampa_common.cells` | The H3 cell of each row of a table, every distinct place looked up once | polars and h3, which the packages bring |
| `pampa_common.world` | The geometry of the world maps: Natural Earth land (shipped) and its H3 cells, the Equal Earth projection, H3 cell outlines split at ±180° | `[maps]` extra |
| `pampa_common.worldmap` | The one look of every static map of the datasets: paper, grey land, one green ramp (counts in log bins), a quiet key and caption | `[maps]` extra |
| `pampa_common.vectors` | `unit_rows(matrix)`: each row scaled to length one, and a row of zeros left at zero. `Sums`: averages by group of more vectors than the memory holds. `prefetched`: load the next piece in the background | numpy, which the packages bring |

## Use

Each package of the monorepo depends on it by path, and takes the `[tools]` extra in its dev group:

```toml
[project]
dependencies = ["pampa-common"]

[dependency-groups]
dev = ["pampa-common[tools]"]

[tool.uv.sources]
pampa-common = { path = "../common", editable = true }
```

The files every package holds the same (`image.sh`, the Spaces' `explorer_base/`, the tests'
`fake_hub.py`, `killed.py` and `test_startup.py`) are kept once, in `shared/`, and each package links to them; each `mkdocs.yml` starts with
`INHERIT: ../common/mkdocs.base.yml`. A change to common lands in the same pull request as the changes it
needs in the packages, and CI then checks every package.

## Development

```bash
uv sync
make check   # ruff, typos, ty, vulture, pylint duplicates, deptry, pytest at 100% coverage, CRAP < 6, docs
make mutate  # mutation testing, run every night by the Mutation workflow
```

See [CONTRIBUTING.md](../../CONTRIBUTING.md) and the [development notes](docs/development.md).

## License

MIT, see [LICENSE](LICENSE).
