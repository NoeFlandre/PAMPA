# The PAMPA monorepo: each package under packages/ has its own Makefile, lock and checks. These targets run
# them all; CI runs only the packages a change touches (.github/scripts/changed-packages.sh).
PACKAGES := assessment common corpus photos

.PHONY: check workflows docs $(PACKAGES)

check: workflows $(PACKAGES)  ## Everything CI runs, for every package

$(PACKAGES):
	$(MAKE) -C packages/$@ check

workflows:  ## The CI scripts' tests; the packages' versions and job scripts agree; the workflows: least privilege, no persisted credentials (zizmor); every shell script (ShellCheck)
	bash .github/scripts/test-changed-packages.sh
	bash .github/scripts/test-package-files.sh
	cd packages/common && uv run zizmor --offline --quiet ../../.github/workflows
	git ls-files -z '*.sh' | xargs -0 uv run --project packages/common shellcheck

docs:  ## The documentation site: docs/ (the landing page and its assets), and each package's docs under site/<package>/
	rm -rf site && mkdir site && cp -R docs/. site/
	set -e; for package in $(PACKAGES); do \
	  (cd packages/$$package && uv run mkdocs build --strict --site-dir ../../site/$$package); \
	done
