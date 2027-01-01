# Contributing to PAMPA

Thanks for your interest. Bug reports, fixes and ideas are welcome.

## Reporting a problem

- **Code**: open an [issue](https://github.com/NoeFlandre/PAMPA/issues/new/choose) with the bug or feature form.
- **Data** (a wrong row, a missing file, a card error): open a discussion on the dataset's page:
  [Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/discussions),
  [Assessment](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment/discussions) or
  [geotagged photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos/discussions).
  In the two explorers, *This is wrong* on a card opens one that already names the row.
- **Security**: do not open a public issue. Follow [SECURITY.md](SECURITY.md).

## Setting up

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NoeFlandre/PAMPA.git
cd PAMPA/packages/corpus   # or assessment, photos, common
uv sync
make check
```

- The checks of `corpus` and `photos` open their explorer in a real browser. Install it once, from the package's `space/`
  folder, with `uv run playwright install chromium`.
- The JavaScript (figures, card drawings, maps) needs Node 22. `make javascript` checks it and `npm run fix` formats it.

## Finding your way

| To know | Read |
|---|---|
| How a dataset is made | [Corpus](packages/corpus/docs/pipeline.md), [Photos](packages/photos/docs/pipeline.md), [Assessment](packages/assessment/docs/evaluation.md) |
| What the packages share | [Common](packages/common/docs/index.md) |
| What each check wants, and what to do when it fails | [Development](packages/common/docs/development.md) |
| How jobs run on Grid'5000 | [Jobs](packages/common/docs/abaca.md), [launcher](packages/common/docs/dispatch.md) |
| Why the code is as it is | [Decisions](packages/common/docs/adr/index.md), [known weaknesses](packages/common/docs/tech-debt.md) |
| Where the older code and the outside inputs come from | [PROVENANCE.md](PROVENANCE.md) |

## Making a change

1. Branch from `main` with a short-lived branch.
2. Write a failing test first, then the code that makes it pass. Every bug gets a test that stays, and when a type or a
   lint rule would have refused the code, [that rule](.github/rules/README.md) too.
3. Give every public module, class and function a docstring.
4. Record a decision that shapes the code in `docs/adr/`, and a known weakness in
   [the shared list](packages/common/docs/tech-debt.md).
5. Run `make check` in the package, and at the root if you changed something outside it. Then open a pull request and
   fill in the template.

Some places have one way in, which the checks enforce:

- Code reaches the Hugging Face Hub only through `pampa_common.hub`, whose writes all go to a pull request.
- A Parquet file is written with `pampa_common.parquet`, and the time is read with `pampa_common.clock`.
- A new column of a published table is described in the package's `tables.py`. One of another table is listed under
  `[tool.columns.others]` in its `pyproject.toml`.
- An option that means the same thing has the same name in the three command lines. Take it from the list in
  `packages/common/src/pampa_common/option_names.py`, or add yours with its meaning. When you rename one, list the old name
  there: it then still works, with a message.
- A model, map or file from outside has its row in [`inputs.csv`](inputs.csv), with its version or checksum and licence.
- A step that refuses to run for a reason that the user can fix raises `CannotRunError` (`pampa_common.failures`), with
  the reason and what to do. Any other error is a bug and keeps its full details.
- A file outside a package that its checks read is listed in `.github/scripts/packages-of.sh`, so that CI runs them.
- A library that only a job imports is loaded in the `test` stage of its `Dockerfile`, before the image is published.
- The code that the coverage skips is listed with its reasons in `.github/scripts/not-covered.txt`.

A change to `packages/common` lands in the same pull request as its users. CI runs the packages that a change can affect, and
its `check` job must pass. Pull requests are merged by rebase, so each commit lands on `main` as you wrote it: make
commits that can be reviewed one by one, and say in simple words what each does and why. The title becomes the line in the
release notes. Write it as "Retry the legend download on server errors".

Heavy jobs (GPU, large downloads, publishing) run on Grid'5000, never in CI and never on a laptop. `make rehearse`
runs a script of `scripts/g5k/` on a fake one first.

## Releases

Versions follow [Semantic Versioning](https://semver.org): a major version for a change that breaks the
command line or the dataset layout, a minor one for a new feature, a patch for a fix. Each package has its own.

1. In a pull request, set the new version in the package's `pyproject.toml`, in `__version__` in its `__init__.py` and in
   its `CITATION.cff`, then run `uv lock` in the package. For `common`, run it in every package.
2. Once it is merged, run the Release workflow on `main` from the Actions tab and pick the package. It tags the commit
   `<package>-vX.Y.Z`, publishes the release with its notes, and gives its tag to the container images of that commit.
3. Add a few lines of highlights to the notes, and name the dataset revision that this code produced.

A release of the whole repository (tag `vX.Y.Z`) is published by hand. It also sets the version and the date in the
root `CITATION.cff`.

### A new version of a dataset

A dataset changes in a pull request on the Hub (`refs/pr/N`). [`steps.toml`](steps.toml) lists what each of its files
is made from, and the commands that make it again. At the root of the repository, ask what is out of date:

```bash
make next-steps DATASET=corpus REVISION=refs/pr/N       # or photos, assessment
make next-steps DATASET=corpus CHANGED='texts/osm/**'   # what a change would need, before you make it
```

It prints the steps to run, in order, and starts nothing. Run it again after each step. A step is:

- **to run** when a file it uses changed and the files it makes did not, or come from older files.
- **to check** when both changed and the new files do not say what they were made from. An image never does, and tables
  only do [since 2027](packages/common/docs/vocabulary.md#what-made-a-table).

It compares files, not rows, and does not see that the code of a step changed. When you add a file to a dataset, or change the
command that makes one, update `steps.toml` in the same pull request.

Before the pull request is merged and tagged, check that its tables agree with each other and with its card, from the
package's folder:

```bash
uv run pampa-corpus crosscheck --folder <empty folder> --revision refs/pr/N  # or pampa-photos, pampa-assessment
```

It reports each check with a few of the rows at fault, and exits with status 1 if one fails. Allow 16 GB of memory and
an hour. When the vectors change, add `--embeddings` (Corpus and Photos), on Grid'5000: they are large. Name any
check that still fails in the pull request, with the reason.

For the Corpus it also reads the texts, and looks for the errors that they are known to have: web pages that show gambling or
a domain for sale, translations that invent or change a fact. It fails in two cases:

- **An error has no mark.** Run `pampa-corpus check-translations` and `pampa-corpus text-issues` on the version again.
- **An error is more common than accepted**, by a tenth and by 20 rows. Read some of the new texts first. When they are
  acceptable, write the new counts in `packages/corpus/src/pampa_corpus/known_errors.py` (`SIZES` and `ACCEPTED`), in a pull request that says why.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
