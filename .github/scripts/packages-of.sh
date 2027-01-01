#!/usr/bin/env bash
# packages-of.sh, to be sourced: `packages_of FILE` sets PACKAGES_OF to the packages whose checks depend on FILE.
# changed-packages.sh and package-key.sh share it, so both follow the same rules. A file that no rule names runs
# every package.
ALL_PACKAGES=(assessment common corpus photos)

# shellcheck disable=SC2034  # read by the scripts that source this one
packages_of() {
  case "$1" in
    # The other packages install common, inherit its files and link to them (shared/), but none
    # reads these.
    packages/common/scripts/*) PACKAGES_OF=(common corpus) ;;  # corpus rehearses its jobs with the launcher
    packages/common/tools/visitors/*) PACKAGES_OF=(common corpus photos) ;;  # the explorers' tests send its crowd
    packages/common/docs/* | packages/common/tests/* | packages/common/tools/* | packages/common/uv.lock)
      PACKAGES_OF=(common) ;;
    packages/common/*) PACKAGES_OF=("${ALL_PACKAGES[@]}") ;;
    packages/*/*) PACKAGES_OF=("${1#packages/}"); PACKAGES_OF=("${PACKAGES_OF[0]%%/*}") ;;
    # No package reads these: the `repository` job of ci.yml checks them on every change,
    # and its `engines` jobs run engines/.
    docs/* | figures/* | .github/rules/* | .github/scripts/rules.sh | .github/scripts/library-range.sh | \
      .github/scripts/other-times.sh | sgconfig.yml | engines/* | .github/ISSUE_TEMPLATE/* | .github/dependabot.yml | \
      .github/workflows/audit.yml | .github/workflows/card.yml | .github/workflows/docs.yml | \
      .github/workflows/inputs.yml | .github/workflows/limits.yml | .github/workflows/live.yml | \
      .github/workflows/mutation.yml | .github/workflows/readers.yml | .github/workflows/rebuild.yml | \
      .github/workflows/rebuild-samples.yml | .github/workflows/release.yml | .github/workflows/setups.yml | inputs.csv | steps.toml | biome.json | package.json | package-lock.json | \
      tsconfig.json | Makefile | CITATION.cff | LICENSE | CODE_OF_CONDUCT.md | CONTRIBUTING.md | \
      PROVENANCE.md | README.md | SECURITY.md) PACKAGES_OF=() ;;
    .github/workflows/image.yml) PACKAGES_OF=(corpus) ;;  # tests/test_image.py reads it
    *) PACKAGES_OF=("${ALL_PACKAGES[@]}") ;;
  esac
}
