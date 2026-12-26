#!/usr/bin/env bash
# Run on the laptop: check out BRANCH (default main) of the PAMPA repository as ~/gr-eval/repo on every site;
# ~/gr-eval/code links to its packages/assessment, the folder the job lines run from.
# Jobs run from the image CI built for that commit (image.sh), so the checkout only provides the job scripts
# and names the image; push the branch first, and wait for its image (merged to main, or "Run workflow").
# Usage: scripts/g5k/deploy.sh <g5k_login> [branch]
set -euo pipefail
LOGIN="${1:?usage: deploy.sh <g5k_login> [branch]}"
BRANCH="${2:-main}"
REPO_URL=https://github.com/NoeFlandre/PAMPA.git
source "$(dirname "$0")/sites.sh"

# A code folder that is not the link (a checkout of the old GeoReSeT-Corpus-Assessment repository, or the rsync
# of earlier versions) holds only code, and is replaced by the link.
update="mkdir -p $REMOTE_DIRS && cd gr-eval \
  && { [ -d repo/.git ] || git clone -q $REPO_URL repo; } \
  && { [ -L code ] || { rm -rf code && ln -s repo/packages/assessment code; }; } \
  && git -C repo fetch -q origin $BRANCH && git -C repo checkout -q --detach FETCH_HEAD \
  && git -C repo log -1 --format=%h"
ssh -J "$LOGIN@access.grid5000.fr" "$LOGIN@$HOME_SITE.grid5000.fr" "
  set -o pipefail
  for site in $SITES; do
    ssh -o ConnectTimeout=20 \$site.grid5000.fr '$update' | sed \"s/^/deployed to \$site at /\" \
      || echo \"NOT deployed to \$site\"
  done"
