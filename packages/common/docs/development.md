# Development

The checks that every change passes, and what to do when one fails. They are the same in every package, unless a
line says otherwise. How to set up and send a change: [CONTRIBUTING.md](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md).

## In a package

`make check` runs everything CI runs. Each line also has its own target.

| Check | Command | It fails on |
|---|---|---|
| Format, lint | `make lint` | any rule of [Ruff](https://docs.astral.sh/ruff/) (all are on, exceptions have a reason), a function with a complexity over 5, a typo, dead code (also code that only tests use), 4 similar lines, a dependency not declared or not used, an import across the layers of `pyproject.toml` |
| Types | `make type` | any warning of [ty](https://docs.astral.sh/ty/), tests included |
| Tests | `make test` | a warning, or a line or branch without a test |
| Risk | `make crap` | a function with a CRAP score of 6 or more: `complexity² × (1 − coverage)³ + complexity` |
| Job scripts | `make rehearse` | a script of `scripts/g5k/` that does not run on the [fake Grid'5000](#rehearsing-the-grid5000-jobs), or that loses work when it is killed |
| Commands page | `make commands-current` | `docs/commands.md` out of date. `make commands` writes it from the code |
| Docs | `make docs` | a broken link inside the site |
| Explorers | `make space` (Corpus, Photos) | the same checks on the Space, a click or a search that breaks in a real browser on a computer or a phone, or a part that a keyboard or a screen reader cannot use |

## At the root

`make check` at the root runs these, and every package.

| Check | Command | It fails on |
|---|---|---|
| Workflows, scripts, locks | `make workflows` | an invalid or too powerful GitHub workflow, a shell script that ShellCheck refuses, two locks with different versions of a library, an outside input missing from `inputs.csv`, a step of `steps.toml` that does not exist, Hub code outside `pampa_common.hub` |
| Rules from past bugs | `make rules` | code that a rule of [`.github/rules/`](https://github.com/NoeFlandre/PAMPA/tree/main/.github/rules) refuses |
| Names in the docs | `make doc-names` | a page that names a command, option, file or `make` target that does not exist |
| Length of the docs | `make doc-length` | a page of more than 1,500 words that does not say why |
| Names of the options | `make option-names` | an option whose name is not in the list of `pampa_common.option_names`, or an old name that no longer works |
| Columns | `make columns` | a column that no `tables.py` describes, that its file does not make and that `pyproject.toml` does not list |
| JavaScript | `make javascript` | format, lint and types, with [Biome](https://biomejs.dev) and TypeScript |
| Figures | `make figures` | a committed figure that is out of date |
| Website | `make website` | a part that a keyboard or a screen reader cannot use |

## On a schedule

They need the network or a lot of time, so they do not run on every pull request.

| When | Workflow, command | It fails on |
|---|---|---|
| Night | Mutation, `make mutate` in a package | a share of caught mutants under `MUTATION_FLOOR` (Makefile). On Sundays it runs on all the code |
| Night | Card, `make card` in a package | a published card whose files, columns, types or headings are not those of `tables.py` and `card.skeleton` |
| Night | Audit, `make audit` | a known security flaw in a locked library, in one a web page loads by link, or in the system packages of a job image |
| Day | Live, `make live` | an explorer, its tools for AI assistants or the website that does not answer. It opens an issue, and closes it once a visit works |
| Week | Readers, `make links` and `make examples` | a dead link or a broken code example in the website, the READMEs and the cards |
| Week | Inputs, `make inputs` | an outside model, map or file that changed or disappeared |
| Week | Limits, `make limits` in a package | a heavy step over its [memory or time](#limits-on-memory-and-time) |
| Week | Setups, `make oldest`, `make newest`, `make other-times` in a package | tests that fail with the oldest or newest accepted libraries, in other time zones and languages, or on a Mac |
| Week | Rebuild, `make rebuild-check` in Corpus | polygons or sentences of Andorra that differ from the published ones |
| Week | Rebuild samples, `make rebuild-check` in Photos and the Assessment | columns of eight shards of photos, or answers and scores of three pools, that differ from the published ones |
| Week | Grow, `make grow-check` in Corpus | sentences of Andorra that its stored texts do not give again |

## When one fails

- **A library has a flaw.** `uv lock --upgrade-package <name>` in every folder that has it. If no fix exists, list it under
  `[tool.uv.audit]` with the reason. For a system package, move `APT_DAY` in the `Dockerfile` to a later day. For a map
  library, change its address and hash in `packages/common/shared/explorer_base/page.py` and in `inputs.csv`.
- **Two locks differ.** Use `uv lock --upgrade-package <name>==<version>` in each folder. An engine that refuses the common
  version is listed with its reason in `.github/scripts/library-versions.txt`.
- **`oldest` fails.** Raise the lower bound to the first version that works. **`newest` fails.** Adapt the code, or refuse
  that version with the reason.
- **A name is gone from the code but a page tells its history.** List it in the page:
  `<!-- allowed names: old-name, old_file.py -->`.
- **A page is too long.** Remove what is said elsewhere or finished, or split it. If neither helps, say why in the page:
  `<!-- long page: the reason -->`.
- **A mutant survives.** `uv run mutmut results` names it. Add the test that catches it. One that changes nothing gets
  `# pragma: no mutate (<reason>)`. The floor only goes up.
- **A rule is in the way.** See [its page](https://github.com/NoeFlandre/PAMPA/tree/main/.github/rules).

## Tests

- They are written first, on small made-up tables, with no network. Every bug gets one that stays.
- `tests/commands/` runs each command from start to finish on a tiny dataset, with a fake Hugging Face on disk
  (`shared/rehearsal/in_process.py`) and stand-ins for the models.
- `tests/test_startup.py` fails when the command line loads a library other than Typer before a command needs it, so
  `--help` answers at once.
- `tests/test_properties.py` states rules that hold for any input ([Hypothesis](https://hypothesis.readthedocs.io)).
- Code rewritten for speed is compared with the code it replaced, kept in the test (`test_differential.py`).
- The code of the GPU jobs runs on tiny models in [engines](https://github.com/NoeFlandre/PAMPA/tree/main/engines).

## Tables and cards

`tables.py` in each package is the one description of its published tables. The nightly card check, the contracts, the
card's column tables and the Tables page read it. To add or change a column, edit it first, then run `make tables`.
When the Hub already has a change whose pull request is still open here, the card check passes with a warning that names
the pull request.

- **Contracts** (`contracts.py`) read each table before it is sent to the Hub: keys unique, places on the globe, scores
  between 0 and 1, allowed values. A broken table raises `ContractError` and nothing is sent.
- **`crosscheck`**, a command of each package, compares the tables of a whole version with each other and with its card. Run it
  [before a new version](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md#a-new-version-of-a-dataset).
- **`card.skeleton`** freezes the headings and table columns of the card. Only numbers change between versions. A new section
  or column rewrites it in the same pull request, with the reason: `python -m pampa_common.skeleton write <card> <skeleton>`.
  Every table and figure has an introduction before it and a `*Table: …*` or `*Figure: …*` caption after it.

## Rehearsing the Grid'5000 jobs

`make rehearse` runs every script of `scripts/g5k/`, unchanged, from its `oarsub` line to its last write on the Hub,
in one to three minutes and with no GPU. The fake Grid'5000 is in `packages/common/shared/rehearsal/`:

| File | What it stands for |
|---|---|
| `cluster.py` | the sites, their homes, the queue of OAR, and a clock that jumps to the next event |
| `command.py`, `commands.py` | `oarsub`, `ssh`, `rsync`, `apptainer`, `curl`, `nvidia-smi` and others |
| `hub.py` | the Hub, behind the real `huggingface_hub`. It refuses a commit to `main` |
| `inside/` | the GPU libraries. One text always gives one answer |
| `fixtures.py` | the pytest fixtures, and what a test calls |

`survives(line)` kills the job after each of its writes to the Hub, submits it again, and compares the Hub with that of
a job that was not killed.

A new script needs a rehearsal, or `test_every_script.py` fails: add its tiny data and a test to `tests/rehearsal/`. A
rehearsal says nothing about GPU memory, speed or the quality of the answers. The
[checks of the real models](real-check.md) do.

## Limits on memory and time

`make limits` runs the heaviest steps on made-up tables of millions of rows. The steps, their sizes and their limits are in
`tests/limits/steps.py` of each package. Memory is what the process and its children hold.

Run it after a change to one of these steps, with about 40 GB free on the disk. To measure one step at another size, or
any command:

```bash
uv run python -m pampa_common.limits tests/limits/steps.py --size 3000000 --step explorer-build
uv run python -m pampa_common.watch -- <command>
```

## Saying where a long step is

A step that can take more than a minute says where it is, with `pampa_common.log`:

- `stage("search index")`, around a block or above a function, says when the work starts and how long it took.
- `counted(files, "files read")`, around what a loop goes through, says once a minute how many are done. Give it `total=`
  for a stream. `Count` does the same for items that finish in several threads.

Downloads of many files and commits to the Hub do it by themselves. The tests of the commands fail when a command is
silent, unless `QUICK` names it. A command whose output a script reads stays in `QUICK`.
