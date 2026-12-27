# Development

Every change must pass `make check`. The tools and thresholds below are the
project requirements.

## Requirements

| Requirement | Tool | Gate |
|---|---|---|
| Formatting and lint | [Ruff](https://docs.astral.sh/ruff/) (`select = ["ALL"]`, shared by every PAMPA package) | Zero violations |
| Hub access | `.github/scripts/one-door.sh` | `huggingface_hub` only in `pampa_common.hub`: every write goes to a pull request |
| Maximum function complexity | Ruff `mccabe` | Complexity ≤ 5 |
| Static types | [ty](https://docs.astral.sh/ty/) | Every rule an error, zero diagnostics |
| Import boundaries | [import-linter](https://import-linter.readthedocs.io/) | No cycle; nothing imports the CLI; scores and cards make no Hub call; GPU libraries only in the GPU workers |
| Dependencies | [deptry](https://deptry.com/) | Every import declared, every dependency used |
| No dead code (YAGNI) | [Vulture](https://github.com/jendrikseipp/vulture) | Zero findings at 60% confidence, then zero on `src` alone (code only tests use) |
| No warnings | pytest `filterwarnings = ["error"]` | A warning fails the tests |
| No duplicated code (DRY) | Pylint `duplicate-code` | Zero duplicates of 4+ similar lines |
| Spelling | [typos](https://github.com/crate-ci/typos) | Zero typos in code, docs and comments; real words it does not know listed in `pyproject.toml` |
| Workflows | [zizmor](https://docs.zizmor.sh) (`make workflows` at the root) | Least-privilege permissions, no persisted checkout credentials, pinned actions |
| Shell scripts | [ShellCheck](https://www.shellcheck.net) (`make workflows` at the root) | Every `.sh` of the repository, following the files it sources |
| Test coverage | Coverage.py, branch coverage | 100% |
| Job scripts | `make rehearse` | Every script of `scripts/g5k/` runs on a [fake Grid'5000](https://github.com/NoeFlandre/PAMPA/blob/main/packages/common/docs/development.md#rehearsing-the-grid5000-jobs), and a killed job loses nothing |
| Function risk (CRAP) | `pampa_common.crap` ([`packages/common`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/common)) | Every function CRAP < 6 |
| Test strength | [mutmut](https://mutmut.readthedocs.io/) | Run and review surviving mutants |
| Fast start | `tests/test_startup.py` | The command line loads no library but Typer until a command needs one, so `--help` answers at once |
| Commands page | `make commands-current` | `docs/commands.md` lists the commands as the code has them. `make commands` writes it |
| Documentation builds | MkDocs Material | `mkdocs build --strict` passes |

## Data contracts

Before the publish commit is made, `publish.operations` runs `contracts.enforce` on the run's `final`
folder and its experiment folders. Every Parquet file must keep the rules of the columns it has: one row per
`id` (and per `k` for the KNN); `id`, `position`, `cell`, `lat` and `lon` never null; coordinates on the
globe; every share and F1 score between 0 and 1, with the ends of its bootstrap interval in order. Broken
results raise `ContractError` and nothing is pushed.

The contracts read one table at a time. `pampa-assessment crosscheck` compares the tables of a whole version with
each other and with the root card: answers, true classes, test regions, scores and results
(`pampa_assessment.publish.crosscheck`). Run it before each new version, as [CONTRIBUTING.md](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md#releases) says.

## Tests beyond examples

- **Property tests** (`tests/test_properties.py`, Hypothesis) state rules that must hold for any input: the
  round-robin order is one position per sentence whatever the input order, and every prefix is balanced
  across cells; F1 scores are shares, symmetric in gold and prediction, 1 for perfect answers; bootstrap
  intervals are in order; the parser keeps the last `FINAL:` line's valid labels once, in order; the KNN
  vote and the test area follow their definitions.
- **Differential tests**: the vectorised scores, of all texts and of each resample, against F1 counted text by
  text (`counted_scores` in `tests/support.py`).
- **End to end** (`tests/test_end_to_end.py`): a run of 300 sentences from the pool to the publish commit,
  with only the model replaced, and the same run with an item delivered twice, which the contracts refuse.
- **Commands** (`tests/commands/`): every command runs from start to finish on a tiny
  Corpus, with a fake Hugging Face on disk (`common/shared/rehearsal/in_process.py`) and stand-ins for the model
  libraries. The commands themselves make the 20 pools of the root card, publish them and rework them.
  A command that can be long must
  [say where it is](https://github.com/NoeFlandre/PAMPA/blob/main/packages/common/docs/development.md#saying-where-a-long-step-is).
- **Identifiers** have types of their own (`identifiers.Revision`, `identifiers.Cell`), so ty catches a
  branch name passed for a pinned commit, or a place passed for an H3 cell.

## CRAP score

For each function, `CRAP = complexity² × (1 − coverage)³ + complexity`, where
complexity is the cyclomatic complexity from Radon and coverage is the fraction
of the function's statements executed by the tests.

A function must stay below 6. With full coverage, that means complexity ≤ 5,
which is why Ruff's `mccabe` limit is also 5. Uncovered complexity is punished
quadratically, so a function with complexity 3 needs at least about 31% of its
statements covered.

## Commands

```bash
make lint        # format, lint, spelling, dead code, duplicates, imports, dependencies
make type        # ty
make test        # pytest with coverage (fails under 100%)
make crap        # CRAP gate, depends on test
make rehearse    # every job script on a fake Grid'5000
make docs        # strict MkDocs build
make mutate      # mutation testing and its floor (slow: nightly, not in make check)
make check       # lint, type, test, crap, rehearse, docs
```

## Mutation testing

`make mutate` runs mutmut over `src/`. Surviving mutants mean the tests do not
pin down the behaviour. Review them (`mutmut results`) and add tests that kill them.
It is too slow for every pull request, so the Mutation workflow runs it on `main`:
every night on what changed since the last run, and on Sundays on everything. A
mutant whose tests hang runs a second time before it counts as caught, because a
busy machine can also make tests hang. `pampa_common.mutation` fails the run when
the score (mutants caught over mutants run) falls below `MUTATION_FLOOR` in the
Makefile. The floor only goes up: the gate asks to raise it once the score is a
point above it. Protocol classes are marked `# pragma: no mutate block`: they hold
signatures only.

## Dataset card

`make card` checks that the card on the Hub keeps its promises about the dataset's
files: every config's `data_files` pattern matches a file, the files hold
the columns and types that `tables.py` describes, no more and no less (one footer
read per folder), and the card's column table is the one made from it.
`pampa_common.card_check` does it. The Card workflow runs it every night.

`pampa_assessment.tables` is the one description of the tables. The card check, the
card's column table and the [Tables](tables.md) page read it. To add or change a
column, edit it first, then run `make tables`.

The card is written by hand, in a pull request on the Hub: no command sends its text. Its structure is
frozen too. `src/pampa_assessment/assets/card.skeleton` holds its headings in order and each table's header
row, with digits as `N`, and `make card` compares the live card with it. A new section, heading or column
rewrites the skeleton in a pull request here, with the reason in its description:

```bash
uv run python -m pampa_common.skeleton write README.md src/pampa_assessment/assets/card.skeleton
```
