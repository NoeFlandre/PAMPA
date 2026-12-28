# The targets every PAMPA package shares. A package's Makefile sets its variables, then includes this file:
#   MUTATION_FLOOR  the mutation score the nightly gate keeps (it only goes up)
#   TABLES          the module that describes the dataset's tables (`card`, `tables`), and SKELETON its card's
#                   frozen structure (`card`)
#   HERO, HERO_OUT  its scene in common/tools/hero, and the SVG `hero` writes
#   HAS_SPACE       1 when space/ holds a Hugging Face Space with its own environment and checks
#   TEST_PROCESSES  how many processes share the tests. Unset for one: `check` runs other targets beside the tests, so
#                   GitHub's 4 processors are already busy, and only a long suite finishes sooner
#   EXTRAS          the extras whose code the tests run (`oldest`, `newest`): GPU jobs' are for engines/
#   CLI             the package whose command line docs/commands.md lists (`commands`)
#   LIBRARY         1 for common: no import contracts, and its API counts the tests as users (`dead-code`)
# and adds the targets that are its own.

.PHONY: sync format check lint spelling imports deps audit dead-code duplicates type test rehearse test-all oldest newest \
  other-times crap mutate limits docs

CHECK := lint type test crap rehearse $(if $(CLI),commands-current) $(if $(HAS_SPACE),space) docs
LINT := spelling dead-code duplicates $(if $(LIBRARY),,imports) deps

sync:
	uv sync

format:
	uv run ruff format .
	uv run ruff check --fix .

check: $(CHECK)  ## Everything CI runs

lint: $(LINT)
	uv run ruff format --check .
	uv run ruff check .

spelling:  ## Typos in code, docs and comments
	uv run typos

imports:  ## Import boundaries: the contracts in pyproject.toml
	uv run lint-imports

deps:  ## Every import declared, every declared dependency used
	uv run deptry src

# Not part of `check`: a flaw published today must not fail a pull request that has nothing to do with it. The
# Audit workflow runs it every night. Each accepted flaw is listed with its reason in [tool.uv.audit].
audit:  ## Known security flaws in the locked libraries, the Space's included (needs the network)
	uv audit --locked --preview-features audit
	$(if $(HAS_SPACE),cd space && uv audit --locked --preview-features audit)

dead-code:  ## Unused code, then (except in a library) code only the tests use
	uv run vulture
	$(if $(LIBRARY),,uv run vulture src)

# Four processes find the same duplicates in about half the time (GitHub's runners have 4 vCPUs; -j 0 did not
# parallelise in a container).
duplicates:
	uv run pylint --disable=all --enable=duplicate-code --jobs=4 src tests

type:
	uv run ty check --error-on-warning src tests

# Each test process keeps to one maths thread: a pool of threads per process would fight over the cores. Hypothesis
# has its settings of GitHub (`ci`) everywhere: a slow example on a busy machine is not a failure.
PYTEST = $(PYTHON) -m pytest -q --hypothesis-profile=ci
PYTHON := uv run python
LINUX := $(filter Linux,$(shell uname))
test rehearse test-all space: export OPENBLAS_NUM_THREADS := 1
test rehearse test-all space: export OMP_NUM_THREADS := 1

# On an odd machine on purpose: a narrow terminal, a clock far from UTC, a job's number and a wrong token. A test
# that only passes on a usual machine fails here first.
test: export COLUMNS := 40
test: export TZ := Pacific/Kiritimati
test: export OAR_JOB_ID := 1
test: export HF_TOKEN := not-a-token
test:
	$(PYTEST) $(if $(TEST_PROCESSES),-n $(TEST_PROCESSES)) --ignore=tests/rehearsal --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json

# Apart from `test`: the jobs run in processes of their own, where no coverage is measured.
rehearse:  ## Every Grid'5000 job script, on a fake Grid'5000 with a fake Hub (common/shared/rehearsal)
	$(if $(LINUX),$(PYTEST) -n 4 tests/rehearsal,@echo 'The job scripts are for Linux: not rehearsed here.')

# Not part of `check`: the Setups workflow runs these every week, and test-all alone on a Mac.
test-all:  ## The tests and, on Linux, the rehearsals, without coverage (OPTIONS="..." for pytest)
	$(PYTEST) -n 4 $(if $(LINUX),,--ignore=tests/rehearsal) $(OPTIONS)

oldest newest:  ## The same tests with the oldest or the newest libraries that pyproject.toml accepts (needs the network)
	bash ../../.github/scripts/library-range.sh $@ $(EXTRAS)

other-times:  ## The same tests at night, at New Year, when the clocks change, in other time zones and languages (needs libfaketime)
	bash ../../.github/scripts/other-times.sh

crap: test
	uv run python -m pampa_common.crap coverage.json 6

# Mutation testing: too slow for every pull request, so the Mutation workflow runs it every night. It keeps the
# results in mutants/ and tests only what changed since. Delete that folder for a full run.
# One thread per process: four test processes with a pool of maths threads each fight over the cores until the
# tests run out of time. A timeout or a crash then looks like a caught mutant, so those run again, two at a time.
# The mutated sources of the last run go first: mutmut would read from them which lines the tests cover.
mutate: export OPENBLAS_NUM_THREADS := 1
mutate: export OMP_NUM_THREADS := 1
mutate:
	[ ! -d mutants/src ] || find mutants/src -name '*.py' -delete
	OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES uv run mutmut run --max-children 4  # macOS: forked children may touch Objective-C
	uv run mutmut results | sed -nE 's/^ *(.*): (timeout|segfault)$$/\1/p' | xargs -r uv run mutmut run --max-children 2
	uv run mutmut results
	uv run mutmut export-cicd-stats
	uv run python -m pampa_common.mutation mutants/mutmut-cicd-stats.json $(MUTATION_FLOOR)

# Not part of `check`: the data are large and the steps take minutes. The Limits workflow runs it every week.
limits:  ## The heaviest steps without a GPU stay within their memory and time, on large made-up data (tests/limits)
	uv run python -m pampa_common.limits tests/limits/steps.py

ifdef CLI
.PHONY: commands commands-current
# The page is Typer's own Markdown of the command line, so it lists every command and option as the code has them.
COMMANDS := { echo '<!-- Written by "make commands" from the code. Do not edit. -->'; \
  uv run python -m typer $(CLI).cli utils docs --name $(subst _,-,$(CLI)) --title Commands; }

commands:  ## Write docs/commands.md, the list of the commands and their options, from the code
	$(COMMANDS) > docs/commands.md

commands-current:  ## docs/commands.md says what the code says
	@$(COMMANDS) | diff -u docs/commands.md - || { echo 'docs/commands.md is out of date: run "make commands"' >&2; exit 1; }
endif

ifdef TABLES
.PHONY: card tables hero
# The dataset card's promises about the Hub files (configs, columns and their types) and its frozen structure;
# the Card workflow runs it every night.
card:
	uv run python -m pampa_common.card_check $(TABLES) --skeleton $(SKELETON)

tables:  ## Write the docs page of the dataset's tables, after a change of the package's tables.py
	uv run python -m pampa_common.tables $(TABLES) docs/tables.md

# The pipeline drawing at the top of the dataset card (Node, SVG): test the drawings and write this
# package's, scene $(HERO) of common/tools/hero, to $(HERO_OUT).
hero:
	cd ../common/tools/hero && npm ci && npm test && node hero.mjs $(HERO) $(CURDIR)/$(HERO_OUT)
endif

ifdef HAS_SPACE
.PHONY: space
# The Space in space/ has its own environment (space/.venv: Python 3.12, Gradio) and the same checks.
space:
	env -u UV_PROJECT_ENVIRONMENT -u UV_PYTHON $(MAKE) -C space check
endif

docs:
	uv run mkdocs build --strict
