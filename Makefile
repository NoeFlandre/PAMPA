# The PAMPA monorepo: each package under packages/ has its own Makefile, lock and checks. These targets run
# them all; CI runs only the packages a change touches (.github/scripts/changed-packages.sh).
PACKAGES := assessment common corpus photos

.PHONY: check audit links examples live website inputs next-steps workflows mutation-gate rules doc-names doc-length option-names columns javascript figures engines docs $(PACKAGES)

check: workflows mutation-gate rules doc-names doc-length option-names columns javascript website figures $(PACKAGES)  ## Everything CI runs, for every package

$(PACKAGES):
	$(MAKE) -C packages/$@ check

audit:  ## Known security flaws in every package's locked libraries, and in those that a web page loads by link (needs the network)
	failed=0; for package in $(PACKAGES); do $(MAKE) -C packages/$$package audit || failed=1; done; \
	(cd packages/common && uv run python -m pampa_common.page_flaws ../..) || failed=1; exit $$failed

# Not part of `check`: a site that is down must not fail a pull request. The Readers workflow runs both every week.
links:  ## Open every link of the website, the READMEs and the dataset cards (needs the network)
	cd packages/common && uv run python -m pampa_common.links ../..

examples:  ## Run the code examples of the same pages, reading only first rows (needs the network)
	cd packages/common && uv run python -m pampa_common.examples ../..

# The Space's environment holds Playwright. Only its development tools are installed, not PyTorch.
REPORTS ?= live-reports
live:  ## Visit both live explorers, their tools for AI assistants and the website in a real browser, and write what fails to REPORTS (needs the network)
	cd packages/corpus/space && uv run --locked --isolated --only-group dev \
	  python ../../common/tools/visitors/live.py $(abspath $(REPORTS))

# In the Space's environment too. The explorers' own browser tests are in their packages.
website:  ## Everyone can use the website: keyboard, screen readers and contrast (needs Chrome, and the network for axe-core)
	cd packages/corpus/space && PYTHONPATH=../../common/src uv run --locked --isolated --only-group dev \
	  pytest -q -p no:cacheprovider ../../common/tools/visitors/test_website.py

workflows:  ## The CI scripts' tests; the Hub is reached only through pampa_common.hub; the packages' versions and job scripts agree, the outside inputs are listed and locked, the steps of the datasets are in order, the lock files give each library in one version; no committed file is one that git ignores; the workflows: valid (actionlint), least privilege, no persisted credentials (zizmor); every shell script (ShellCheck)
	bash .github/scripts/test-changed-packages.sh
	bash .github/scripts/test-not-yet-passed.sh
	bash .github/scripts/test-changed-images.sh
	bash .github/scripts/test-image-files.sh
	bash .github/scripts/test-changed-engines.sh
	bash .github/scripts/test-package-files.sh
	bash .github/scripts/test-name-images.sh
	bash .github/scripts/test-one-door.sh
	bash .github/scripts/test-live-issues.sh
	bash .github/scripts/test-passes-or-waits.sh
	bash .github/scripts/one-door.sh
	! git ls-files --cached --ignored --exclude-standard | grep .
	cd packages/common && uv run python -m pampa_common.inputs ../..
	git ls-files | uv run --project packages/common python -m pampa_common.steps
	git ls-files '*uv.lock' | uv run --project packages/common python -m pampa_common.versions .github/scripts/library-versions.txt
	git ls-files -z '.github/workflows/*.yml' | xargs -0 uv run --project packages/common actionlint
	cd packages/common && uv run zizmor --offline --quiet ../../.github/workflows
	git ls-files -z '*.sh' | xargs -0 uv run --project packages/common shellcheck

mutation-gate:  ## The nightly mutation check counts what it should, on a tiny package (half a minute)
	bash .github/scripts/test-mutation-gate.sh

rules:  ## The project's own lint rules, from past bugs, and the Ruff and ty rules it counts on (.github/rules/README.md)
	bash .github/scripts/rules.sh

doc-names:  ## The docs name only commands, options, files and make targets that exist
	git ls-files | uv run --project packages/common python -m pampa_common.doc_names

option-names:  ## An option that means the same thing has the same name in the three command lines, and the older names still work
	uv run --project packages/common python -m pampa_common.option_names packages/*/docs/commands.md

doc-length:  ## No page of the docs is too long, unless it says why
	git ls-files | uv run --project packages/common python -m pampa_common.doc_length

columns:  ## The code reads only columns and keys that exist: those of each tables.py, and those that pyproject.toml lists
	uv run --project packages/common python -m pampa_common.columns $(addprefix packages/,$(PACKAGES))

javascript:  ## All the JavaScript: format and lint (Biome), and the types written in its comments (TypeScript). `npm run fix` formats it (needs Node)
	npm ci --silent
	cd figures && npm ci --silent  # the types of what render.mjs imports
	npm run check --silent

# Not part of `check`: it downloads several gigabytes. CI runs the environments a
# change touches (.github/scripts/changed-engines.sh).
ENGINES ?= $(shell jq -r '.[].name' engines/environments.json)
engines:  ## The captioning, embedding and labelling code on tiny models, without a GPU (ENGINES="corpus-jobs" for one)
	cd packages/common && uv run ruff check ../../engines && uv run ruff format --check ../../engines
	failed=0; for engine in $(ENGINES); do bash engines/check.sh $$engine $(VERSIONS) || failed=1; done; exit $$failed

inputs:  ## Each model, map and file that PAMPA reads from outside (inputs.csv) is still online and unchanged (needs the network)
	cd packages/common && uv run python -m pampa_common.inputs ../.. --online

# DATASET is corpus, photos or assessment. Without SINCE, the newest release. CHANGED asks what a change would need.
next-steps:  ## What is out of date in a new version of a dataset, and the steps to run, in order (DATASET=corpus REVISION=refs/pr/N, needs the network)
	@cd packages/common && uv run python -m pampa_common.next_steps ../.. $(DATASET) --revision $(or $(REVISION),main) \
	  $(if $(SINCE),--since $(SINCE)) $(if $(CHANGED),--changed $(foreach files,$(CHANGED),'$(files)'))

figures:  ## The report's figures: lint and tests of their scripts, and every committed figure is up to date (needs Node and Chrome)
	cd packages/common && uv run ruff check ../../figures && uv run ruff format --check ../../figures
	cd figures && uv run --project ../packages/assessment --with ../packages/photos --with pytest pytest -q -p no:cacheprovider test_figures.py
	cd figures/preprint && uv run --project ../../packages/corpus --with pytest pytest -q -p no:cacheprovider
	cd figures/caption-example && uv run --project ../../packages/corpus --with pytest pytest -q -p no:cacheprovider
	cd figures && npm ci --silent && npm test --silent && npm run check --silent

docs:  ## The documentation site: docs/ (the landing page and its assets), and each package's docs under site/<package>/
	rm -rf site && mkdir site && cp -R docs/. site/
	set -e; for package in $(PACKAGES); do \
	  (cd packages/$$package && uv run mkdocs build --strict --site-dir ../../site/$$package); \
	done
