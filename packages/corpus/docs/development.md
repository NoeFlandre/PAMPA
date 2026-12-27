# Development

```bash
make check    # every check below, on the package and on the Space, as CI runs it
make mutate   # mutation testing with mutmut, and its floor
make docs     # this site
```

What `make check` enforces, and where each rule is set (`pyproject.toml` unless named):

| Check | Tool | Rule |
| --- | --- | --- |
| Format and lint | ruff | every rule (`select = ["ALL"]`); the few ignored ones are listed with their reason |
| Hub access | `.github/scripts/one-door.sh` | `huggingface_hub` only in `pampa_common.hub`: every write goes to a pull request |
| Complexity | ruff `C901` | at most 5 per function, so CRAP stays under 6 even where tests cannot reach (GPU code) |
| Types | ty | `--error-on-warning`, tests included, with no rule turned off |
| Import boundaries | import-linter | layers from `cli` down to `hub`/`bucket`, no cycle between sibling modules, no GPU library outside the workers |
| Dependencies | deptry | every import declared, every dependency used |
| Dead code | vulture | on src and tests; then on src alone, which finds code only tests use |
| Duplicate code | pylint | 4 similar lines or more |
| Spelling | typos | no typo in code, docs or comments; language codes and foreign words listed in `pyproject.toml` |
| Workflows | zizmor (`make workflows` at the root) | least-privilege permissions, no persisted checkout credentials, pinned actions |
| Shell scripts | ShellCheck (`make workflows` at the root) | every `.sh` of the repository, following the files it sources |
| Tests | pytest | 100% branch coverage; any warning fails |
| Job scripts | `make rehearse` | every script of `scripts/g5k/` runs on a [fake Grid'5000](https://github.com/NoeFlandre/PAMPA/blob/main/packages/common/docs/development.md#rehearsing-the-grid5000-jobs), and a killed job loses nothing |
| CRAP | `pampa_common.crap` | every function under 6 |
| Docs | mkdocs | `--strict` |
| Fast start | `tests/test_startup.py` | the command line loads no library but Typer until a command needs one, so `--help` answers at once |
| Commands page | `make commands-current` | `docs/commands.md` lists the commands as the code has them. `make commands` writes it |

Every upload of a whole folder (`hub.propose` for a release, `hub.publish_snapshot` for the explorer's data and the
translation benchmark) first runs `pampa_corpus.contracts.enforce` on that folder: each folder of Parquet files must have all its
`train-XXXXX-of-YYYYY` shards and one schema, and its `id`, `polygon_id`, `text`, `lat`, `lon` and `license`
columns, where present, must be non-null, unique (ids), on the globe (coordinates) and known (licences). A
broken release raises `ContractError` and nothing is sent. A table that `pampa_corpus.tables` describes must also
keep its allowed values, and its columns that are never empty.

`pampa_corpus.tables` is the one description of the tables. The nightly card check, these contracts, the card's
column tables and the [Tables](tables.md) page read it. To add or change a column, edit it first, then run
`make tables`.

The contracts read one table at a time. `pampa-corpus crosscheck` compares the tables of a whole version with each
other and with the card: sentences, labels, polygons, places, texts, Explorer files and counts
(`pampa_corpus.crosscheck`). Run it before each new version, as [CONTRIBUTING.md](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md#releases) says.

`pampa-corpus rebuild-check` rebuilds a region from its raw inputs and compares it with a release
(`pampa_corpus.rebuild_check`). It uploads nothing. The Rebuild workflow runs it on Andorra every week, and on pull
requests that change the rebuild. `make rebuild-check` runs it by hand, in about four minutes. See
[Checking a rebuild](pipeline.md#checking-a-rebuild).

* **Tests** are written first and run on small synthetic tables shaped like the upstream files; no network.
* **The two explorers share code**: `space/explorer_base/` holds links to `packages/common/shared/explorer_base/`
  (the layout, the events, the map, the style). A change there changes both Spaces, and needs one pull request
  on each. A new shared file needs a link in each Space.
* **Commands** (`tests/commands/`): the commands run from start to finish on a tiny
  Corpus, with a fake Hugging Face on disk (`common/shared/rehearsal/in_process.py`) and stand-ins for the model
  libraries: translate, embed, label, benchmark, maps, card and explorer. A command that can be long must
  [say where it is](https://github.com/NoeFlandre/PAMPA/blob/main/packages/common/docs/development.md#saying-where-a-long-step-is).
* **Smoke test** (`space/tests/test_smoke.py`): the Space serves the page on a local port and answers a click on
  a map cell.
* **Browser tests** (`space/tests/test_browser.py`): a robot visitor uses the whole explorer in Chromium, at
  computer and phone sizes, and any error in the browser fails it. `space/tests/test_crowd.py` sends five
  visitors at once. Both are shared with the Photos Explorer. Bigger crowds on the real data are sent by hand
  (`packages/common/tools/visitors/`).
* **Differential tests** (`space/tests/test_differential.py`): code rewritten for speed is checked against the
  code it replaced, kept in the test as the reference, on the same random inputs (the explorer's pooling and
  PCA colours, #61).
* **Identifiers** have types of their own where they cross functions: `hub.Revision` (a pinned commit, never a
  branch or tag) and the Space's `Cell` (an H3 cell's hex string), so ty catches one passed for another.
* **Property tests** (`tests/test_properties.py`, Hypothesis) state rules that must hold for any input: every
  row binned to the H3 cell of its place, every cell with a text to sample kept in the explorer's sample, no
  group over the cap, one row per polygon from its best region, one id per (source, document, position),
  every row written to complete shards that keep the data contracts.
* **Mutation testing** (`make mutate`, mutmut in fork-server mode because polars' thread pool does not
  survive `fork()`): the aim is every mutant killed; equivalent ones are marked
  `# pragma: no mutate (<reason>)` (speed-only settings, idempotent setup, scratch names).
  `publish/figures.py` holds only matplotlib styling and is excluded; its maths lives in `publish/geo.py`.
  It is too slow for every pull request, so the Mutation workflow runs it on `main`: every night on what changed since
  the last run, and on Sundays on everything. A mutant whose tests hang runs a second time before it counts as caught,
  because a busy machine can also make tests hang. `pampa_common.mutation`
  fails the run when the score (mutants caught over mutants run) falls below `MUTATION_FLOOR` in the Makefile.
  The floor only goes up: the gate asks to raise it once the score is a point above it.
* **Dataset card** (`make card`, `pampa_common.card_check`): the card on the Hub must keep its promises about the
  dataset's files. Every config's `data_files` pattern matches a file, the files hold the columns and types
  that `tables.py` describes, no more and no less (one footer read per folder), and the card's column tables are
  those made from it. The Card workflow runs it every night.
* **Card structure and legends** (`pampa_common.skeleton`): `src/pampa_corpus/publish/templates/card.skeleton`
  freezes the full card's headings and table columns. A test renders the full card against it, and `make card`
  compares the live card with it. Only generated numbers change between releases. A new section, heading or
  column rewrites the skeleton in the same pull request, with the reason. `card.render` also refuses a table or
  figure without an intro paragraph before it and a `*Table: …*` or `*Figure: …*` caption after it.
* **CRAP** (`pampa_common.crap`) combines radon complexity and per-function coverage: `cc² × (1 − cov)³ + cc`.
  Every function must stay under 6.
* **Speed**: polars throughout, list columns exploded before joins, streaming scans for large text columns,
  parallel downloads with a cap on concurrent conversions.

## Grid'5000 settings

Job scripts (`scripts/g5k/`) name no machine path. The Hub token comes from `HF_TOKEN`, else the file
`HF_TOKEN_PATH` (see [Grid'5000 jobs](https://noeflandre.github.io/PAMPA/common/abaca/#container-images)). The rest:

| Variable | Default | Used by |
| --- | --- | --- |
| `PAMPA_REPO` | `~/pampa-repo` | `site_setup.sh`: the clone of the PAMPA repository a site runs |
| `PAMPA_SRC` | `~/pampa-src` | `site_setup.sh`: a link to the clone's `packages/corpus` |
| `BRANCH`, `REPO_URL` | `main`, this repository | `site_setup.sh` |

Every job writes its scratch files to node-local `/tmp/pampa-<job id>`, deleted when the job ends.
