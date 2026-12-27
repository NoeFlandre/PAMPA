# Contributing to PAMPA

Thanks for your interest. Bug reports, fixes and ideas are welcome.

## Reporting a problem

- **Code**: open an [issue](https://github.com/NoeFlandre/PAMPA/issues/new/choose) with the bug or feature form.
- **Data** (a wrong row, a missing file, a card error): open a discussion on the dataset's page:
  [Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/discussions),
  [Assessment](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment/discussions) or
  [geotagged photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos/discussions).
- **Security**: do not open a public issue; follow [SECURITY.md](SECURITY.md).

## Setting up

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NoeFlandre/PAMPA.git
cd PAMPA/packages/corpus   # or assessment, photos, common
uv sync
make check
```

The checks of `corpus` and `photos` open their explorer in a real browser, and `make website` opens the website.
Install it once, from the package's `space/` folder, with `uv run playwright install chromium`.

Each package under `packages/` has its own `pyproject.toml`, `uv.lock` and `Makefile`, and depends on
`packages/common` by path, so a change to common lands in the same pull request as its users. `make check` in a
package runs everything CI runs for it; `make check` at the root runs every package and the workflow checks.
On a pull request, CI runs the packages that the change can affect (a change to the code of common runs all of them),
unless their checks already passed on the same files. After each merge, it runs everything on `main`. Its `check` job
must pass before a pull request is merged. When a package starts to read a file outside its folder, add that file to
`.github/scripts/packages-of.sh`.

The documentation names only what exists. `make commands` in a package writes its `docs/commands.md` from the code, and
`make check` fails when that page is out of date. `make doc-names` at the root fails when a page names a command, an
option, a file or a `make` target that does not exist. When a page tells the history of a removed name, list it in the
page: `<!-- allowed names: old-name, old_file.py -->`.

An option that means the same thing has the same name in the three command lines. `make option-names` at the root checks
it against the list in `packages/common/src/pampa_common/option_names.py`. Use a name of that list for a new option, or
add yours with its meaning. When you rename an option, list the old name there: it then still works, with a message.

A column's name is plain text, so `make columns` at the root checks that each one the code reads exists. Describe a
new column of a published table in the package's `tables.py`. List one of another table under `[tool.columns.others]`
in its `pyproject.toml`, when a file other than the one that makes it reads it.

The JavaScript (the figures, the card drawings and the explorers' maps) has one configuration at the root, for the
formatter and linter [Biome](https://biomejs.dev) and for TypeScript. It stays plain JavaScript: the types are in
comments, such as `/** @type {(n: number) => string} */` before a function. `make javascript` checks it and
`npm run fix` formats it. Both need Node 22. When a map uses something new of its libraries, describe it in
`packages/common/tools/explorer-types/page.d.ts`.

Code reaches the Hugging Face Hub only through `pampa_common.hub`, whose writes all go to a pull request.
`.github/scripts/one-door.sh` checks it, and `one-door.txt` beside it lists the exceptions.

When a command fails, it says what failed, why and what to do next, in four lines (`pampa_common.failures`). When a
step refuses to run for a reason that the user can fix, raise `CannotRunError` with the reason and the next step. Any
other error is a bug and keeps its full details. `--details`, before the command, shows them for every failure, and
the log of a Grid'5000 job or of a GitHub workflow always has them.

Each package and Space has its own `uv.lock`, and they all give a library in the same version, so the
shared code runs with the versions it was tested with. `make workflows` fails when two locks differ. To move a library,
run `uv lock --upgrade-package <name>==<version>` in every folder that has it. When an engine of the GPU jobs refuses
the common version, list the exception and its reason in `.github/scripts/library-versions.txt`. The check compares the
libraries that a `pyproject.toml` names, not those that only come with them.

`make audit` compares the locked libraries with the public list of known security flaws. The Audit workflow runs it
every night, and on pull requests that change a lock. Update the library it names with
`uv lock --upgrade-package <name>`. If that is not possible, list the flaw under `[tool.uv.audit]` in the package's
`pyproject.toml` with the reason.

The explorers load their map libraries by link, so no lock file lists them. `make audit` reads their versions from
`inputs.csv` and asks the same public list. To update one, change its address and its hash in
`packages/common/shared/explorer_base/page.py` and in `inputs.csv`. The check does not see a library that is bundled
inside another one.

Every week, the Setups workflow runs the tests on other setups: the oldest and the newest libraries that each
`pyproject.toml` accepts, difficult moments with other time zones and languages, and a Mac. By hand, in a package:
`make oldest`, `make newest` and `make other-times` (Linux). When `oldest` fails, raise the lower bound of the library
to the first version that works, then run `uv lock` in every folder. When `newest` fails, a new version changed
something: adapt the code, or refuse that version with the reason.

Every week, the Readers workflow opens the links and runs the code examples of the website, the READMEs and the
dataset cards. When it fails, its summary names the broken link or example and its page. To run it by hand, use
`make links` or `make examples` at the root. Sites that refuse robots are listed as not checked.

Every week, the Rebuild workflow makes one small country of the Corpus again from its raw inputs, Andorra, and compares
it with the published rows. It also runs on pull requests that change the rebuild. When it fails, its summary names a
few of the polygons and sentences that differ, and the columns. To run it by hand, use `make rebuild-check` in
`packages/corpus` (it needs `osmium-tool`).

Every day, the Live workflow visits both live explorers and the website in a real browser: it clicks the map of each
explorer and searches once. A page that still fails after 35 minutes gets an issue, which closes by itself once a visit
works. To make the same visit by hand, use `make live` at the root.

Every week, the Limits workflow runs the heaviest steps that need no GPU on large made-up data. It fails when a step
needs more memory or time than its limit, which small tests cannot show. The steps, the size of their data and their
limits are in `tests/limits/steps.py` of each package. Run `make limits` in the package after a change to one of these
steps, with about 40 GB free on the disk. When a new limit is right, change it in the same pull request and say why. To
measure any other command, use `python -m pampa_common.watch -- <command>`.

The Audit workflow also scans the system packages of the container images that the jobs run in. It fails on a serious
flaw that has a fix. To install the fix, move `APT_DAY` to a later day in the `Dockerfile` of the image it names:
the system packages are those of that day, so every build of a commit installs the same ones. Dependabot proposes new
versions of the starting images, which are locked by digest. An image is published only after everything its jobs need
has loaded in it (the `test` stage of its `Dockerfile`). A library that only a job imports goes in that stage.

[`inputs.csv`](inputs.csv) lists each model, map and file that PAMPA reads from outside, with its version or checksum,
its size, its licence and where we hold a copy. Code that reads a new one, or another version, needs its row there:
`make workflows` fails when the list and the code differ. Every week the Inputs workflow checks that each input is still
online and unchanged. To run it by hand, use `make inputs` at the root.

## Making a change

1. Branch from `main` with a short-lived branch.
2. Write a failing test first, then the code that makes it pass.
3. Keep functions small: ruff, ty, 100% branch coverage and a CRAP score below 6 are enforced. The code that the
   coverage skips is listed with its reasons in `.github/scripts/not-covered.txt`, which a check compares with it.
4. Document every public module, class and function with a docstring.
5. Every bug gets a permanent test: first a test that fails because of the bug, then the fix. The test
   stays, so the bug cannot come back. When a type or a lint rule would have refused the code, add it too: it
   also stops the next bug of the same kind ([.github/rules](.github/rules/README.md)).
6. Record a decision that shapes the code as a short record in the package's `docs/adr/`, and a known
   weakness, with its cause and cleanup, in `packages/common/docs/tech-debt.md`.
7. Run `make check`, then open a pull request against `main`. Fill in the template.

Pull requests are merged by rebase, so each commit lands on `main` as you wrote it. Split the work into commits that
can be reviewed one by one, and say in simple words what each one does and why. The pull request's title becomes the
line in the release notes. Write it in the imperative, as a sentence: "Retry the legend download on server errors".

Before a script of `scripts/g5k/` runs on Grid'5000, `make rehearse` runs it on a fake one, with a fake Hub and tiny
data. A new script needs a rehearsal: `packages/common/docs/development.md` says how to write one.

Heavy jobs (GPU inference, large downloads, publishing to the Hub) run on Grid'5000, never in CI
and never on a laptop.

The code that captions, embeds, translates and labels runs in CI on tiny models with random weights,
without a GPU and in the locked versions of the job environments. This shows that a library update did
not break it, not that its results are good. [engines/README.md](engines/README.md) says what is
checked and what still needs a GPU.

## Releases

Versions follow [Semantic Versioning](https://semver.org): a major version for a change that breaks the
command line or the dataset layout, a minor one for a new feature, a patch for a fix.

Each package has its own version. A release of the whole repository (tag `vX.Y.Z`) also sets the version and the
date in the root `CITATION.cff`.

1. In a pull request, set the package's new version in its `pyproject.toml`, in `__version__` in its
   `__init__.py` and in its `CITATION.cff` (a test keeps the three equal), then run `uv lock` in the package.
2. Once it is merged, run the Release workflow on `main` from the Actions tab and pick the package. It tags the
   commit `<package>-vX.Y.Z`, builds the sdist and the wheel, and publishes a GitHub release with notes generated
   from the merged pull requests. It fails if that version is already released. The workflow then gives the
   container images of that commit the release's tag. It does the same for a release of the whole repository,
   published by hand.
3. Edit the release notes: add a few lines of highlights, and name the dataset revision on the Hub that this
   code produced (for example `NoeFlandre/<dataset>@v2.5`).

### A new version of a dataset

A dataset changes in a pull request on the Hub (`refs/pr/N`). [`steps.toml`](steps.toml) lists what each of its files
is made from, and the commands that make it again. At the root of the repository, ask what is out of date:

```bash
make next-steps DATASET=corpus REVISION=refs/pr/N       # or photos, assessment
make next-steps DATASET=corpus CHANGED='texts/osm/**'   # what a change would need, before you make it
```

It compares the pull request with the newest release and prints the steps to run, in order. It only reads: it starts
no job and publishes nothing. Run it again after each step. A step is:

- **to run** when a file it uses changed and the files it makes did not, or come from older files.
- **to check** when both changed and the new files do not say what they were made from. Tables say it in their footer
  ([vocabulary](packages/common/docs/vocabulary.md)), but those published before this rule do not, and an image never does.

It compares files, not rows, so a step can be asked for a change that does not matter to it: "Only for" says what
does. It does not see that two tables hold different values, nor that the code of a step changed. When you add a file to a
dataset, or change the command that makes one, update `steps.toml` in the same pull request.

Before the pull request is merged and tagged, check that its tables agree with each other and with its card, from the package's folder:

```bash
uv run pampa-corpus crosscheck --folder <empty folder> --revision refs/pr/N  # or pampa-photos, pampa-assessment
```

It downloads the tables of that revision (no image and no vector), reports each check with a few of the rows
at fault, and exits with status 1 if one fails. Allow 16 GB of memory and an hour. When the vectors
change, add `--embeddings` (Corpus and Photos), on Grid'5000: they are large. Name any check that still fails
in the pull request, with the reason.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
