# Development

The same toolchain and gates as the other PAMPA packages: [uv](https://docs.astral.sh/uv/),
[ruff](https://docs.astral.sh/ruff/) with every rule, [ty](https://docs.astral.sh/ty/), and tests first.

| Gate | Command | Bar |
|---|---|---|
| Format and lint | `make lint` | ruff clean; no typo (typos); no dead code (vulture), no duplicates (pylint), every import declared (deptry) |
| Types | `make type` | ty, warnings as errors |
| Tests | `make test` | 100 % line and branch coverage |
| Job scripts | `make rehearse` | `dispatch_job.sh` runs on a fake Grid'5000, and a killed job loses nothing (below) |
| Function risk | `make crap` | every function CRAP < 6 |
| Mutation | `make mutate`, nightly | score at or above `MUTATION_FLOOR` (Makefile), which only goes up |
| The mutation check itself | `make mutation-gate` at the root | on a tiny package, `make mutate` finds the known score |
| Rules from past bugs | `make rules` at the root | no code that a rule of `.github/rules/` refuses, and the rules of Ruff and ty that past bugs asked for are on in every package |
| Links and examples | `make links` and `make examples` at the root, weekly (`.github/workflows/readers.yml`) | every link of the website, the READMEs and the dataset cards opens, and their code examples run |
| Cost of a read | by hand, `packages/common/tools/read-cost/` | what typical questions to the datasets download, before and after a change of the card examples |
| Live pages | `make live` at the root, daily (`.github/workflows/live.yml`) | both live explorers answer a click on the map and a search, and the website opens. A page that fails gets a GitHub issue |
| Memory and time | `make limits` in the other packages, weekly (`.github/workflows/limits.yml`) | the heaviest steps without a GPU stay within the limits of `tests/limits/steps.py`, on large made-up data (below) |
| Accessibility | `make website` at the root, and `make check` in each `space/` | axe-core finds no problem on the website and at each step of a visit of the explorers, on a computer and a phone, and the Tab key reaches every control and shows where it is |
| Steps of the datasets | `make workflows` at the root | each command, option and script of `steps.toml` exists, its steps are in order, and each table of the dataset cards is made by one |
| Outside inputs | `make workflows` and, weekly, `make inputs` at the root (`.github/workflows/inputs.yml`) | each row of `inputs.csv` is locked in the code, still online and unchanged |
| Columns | `make columns` at the root | each column or key that the code reads is described in a `tables.py`, made in the same file, or listed under `[tool.columns.others]` in the package's `pyproject.toml` |
| Libraries loaded by link | `make audit` at the root, nightly (`.github/workflows/audit.yml`) | no known security flaw in the versions that the explorers' page names |
| Library versions | `make workflows` at the root | the eight `uv.lock` files give each library in one version, except those of `.github/scripts/library-versions.txt` |
| Other setups | `make oldest`, `make newest` and `make other-times`, weekly (`.github/workflows/setups.yml`) | the tests pass with both ends of the accepted libraries, at difficult moments in other time zones and languages, and on a Mac |
| Docs | `make docs` | `mkdocs build --strict` |

## Rehearsing the Grid'5000 jobs

`make rehearse` runs every script of `scripts/g5k/`, unchanged, from the `oarsub` line that the documentation gives
to the last write on the Hub. It needs no GPU and no network, and takes one to three minutes per package. The fake
Grid'5000 is in `packages/common/shared/rehearsal/`, linked from each package's `tests/rehearsal/`:

| File | What it stands for |
|---|---|
| `cluster.py` | the sites and their homes, the queue of OAR, and a clock that jumps to the next event instead of waiting |
| `commands.py` | the commands a script calls: `oarsub`, `ssh`, `rsync`, `apptainer`, `curl`, `nvidia-smi` and others |
| `hub.py` | the Hugging Face Hub, behind the real `huggingface_hub`. It refuses a commit to `main` |
| `inside/` | the GPU libraries. One text always gives one answer |
| `fixtures.py` | the pytest fixtures, and what a test calls |

`survives(line)` kills the job after each of its writes to the Hub, submits it again, and checks that the Hub ends as
after a job that was not killed. `run(job, kill_at=...)` kills it just before a command of its script.

A new job script needs a rehearsal, or `test_every_script.py` fails. Add its tiny data and a test to
`tests/rehearsal/` of its package. A rehearsal says nothing about GPU memory, speed or the quality of a model's
answers: these still need a short real job.

## Limits on memory and time

A step can pass its tests and still need more memory than a computer has, because the need grows with the data. So
`make limits` runs the heaviest steps on tables of millions of rows, in Corpus, Photos and Assessment.

| Module | What it does |
|---|---|
| `pampa_common.watch` | runs a command, measures its memory and time, and stops it over a limit |
| `pampa_common.limits` | makes the data of each step, runs the step, and prints the table |
| `pampa_common.made_up` | writes large tables that take little room on the disk |
| `tests/limits/steps.py` of a package | the steps, how their data are made, their sizes and their limits |

Memory is what the process and its children hold, without the files that the system keeps in its cache. The limits
leave room above what was measured: about a third for the memory, and several times the measured time, because GitHub's
computers are not all as fast.

To measure one step at another size, give both:

```bash
cd packages/corpus
uv run python -m pampa_common.limits tests/limits/steps.py --size 3000000 --step explorer-build
```

To add a step, write in `steps.py` a function that makes its data in a folder and one that runs it there and returns
how many rows it gave. The package's `tests/test_limits.py` then runs it on tiny data too.

## Saying where a long step is

A step that can take more than a minute says where it is, so that nobody takes a slow step for a stuck one. In
`pampa_common.log`:

- `stage("search index")`, around a block or above a function, says when the work starts and how long it took.
- `counted(files, "files read")`, around what a loop goes through, says how many items there are, then once a minute
  how many are done and for how long. Give it `total=` for a stream such as `pool.map(...)`.
- `Count` does the same for items that finish in a callback or in several threads.

```text
2026-12-27T10:02:11Z vector files averaged per place: started, 131 to do
2026-12-27T10:03:12Z vector files averaged per place: 24 of 131 in 1 min
2026-12-27T10:07:40Z vector files averaged per place: 131 done in 5 min
```

Downloads of many files and commits to the Hub do it by themselves. The tests of the commands (`tests/commands/`) fail
when a command says nothing of the kind, unless `QUICK` names it there. The lines go to standard output: a command
whose output a script reads must stay in `QUICK`.

## Releasing

As for every package: [Releases](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md#releases) in
`CONTRIBUTING.md`. The other packages lock this one by path, so the pull request that changes its version also runs
`uv lock` in each of them.
