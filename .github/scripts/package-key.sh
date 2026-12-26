#!/usr/bin/env bash
# package-key.sh PACKAGE: print a key of the content of every file that the checks of PACKAGE depend on, at the
# checked-out commit (packages-of.sh has the rules). Two commits with the same key give the same checks.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR
source "$(dirname "$0")/packages-of.sh"
package="$1"
hash="$(
  git ls-tree -r --full-tree HEAD | while IFS= read -r entry; do
    packages_of "${entry#*$'\t'}"
    case " ${PACKAGES_OF[*]} " in *" $package "*) printf '%s\n' "$entry" ;; esac
  done | sha256sum
)"
echo "passed-$package-${hash%% *}"
