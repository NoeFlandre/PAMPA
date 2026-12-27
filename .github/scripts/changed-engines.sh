#!/usr/bin/env bash
# changed-engines.sh FILE... | --all: print, as a JSON list, the environments of engines/environments.json that a
# change to FILE... must check, grouped by package: [{"package": "photos", "engines": "photos-gemma photos-lfm"}].
# An environment is checked when its lock file, its pyproject.toml, its tests or the code that calls its libraries
# (`code`) changes. Main checks them all (--all), so that a file missing from `code` cannot hide a failure for long.
set -euo pipefail
jq -c '$ARGS.positional as $files
  | def changed($names): any($files[]; IN($names[]));
  changed(["--all", ".github/workflows/ci.yml", ".github/scripts/changed-engines.sh"]) as $all
  | ($all or any($files[]; startswith("engines/") and (test("^engines/(test_.*|README\\.md|\\.gitignore)$") | not))) as $all
  | map(select($all or changed(
      [.folder + "/uv.lock", .folder + "/pyproject.toml"]
      + [.package as $package | .code | split(" ")[] | "packages/\($package)/src/pampa_\($package)/\(.)"]
      + [.tests | split(" ")[] | "engines/\(.)"])))
  | group_by(.package) | map({package: .[0].package, engines: map(.name) | join(" ")})' \
  "$(dirname "$0")/../../engines/environments.json" --args -- "$@"
