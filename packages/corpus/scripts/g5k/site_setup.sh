#!/usr/bin/env bash
# Run on a Grid'5000 abaca frontend: clone the code of BRANCH, or bring the clone up to date, and link this package
# to the folder the job lines run from. Jobs run from the image of the checked-out commit (image.sh) and take
# their work from the Hub, so a site needs nothing else but the Hub token. Writes nothing to the Hub.
#   ssh grenoble 'bash -s' < scripts/g5k/site_setup.sh
set -euo pipefail
BRANCH="${BRANCH:-main}"
REPO_URL="${REPO_URL:-https://github.com/NoeFlandre/PAMPA.git}"
REPO="${PAMPA_REPO:-$HOME/pampa-repo}"  # the clone this site runs
SRC="${PAMPA_SRC:-$HOME/pampa-src}"     # a link to its packages/corpus, the folder the job lines run from
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" fetch -q origin "$BRANCH"
  git -C "$REPO" checkout -q "$BRANCH"
  git -C "$REPO" reset -q --hard "origin/$BRANCH"
else
  git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
# An old checkout of GeoReSeT-Corpus holds only code: it is replaced by the link.
[ -L "$SRC" ] || { rm -rf "$SRC" && ln -s "$REPO/packages/corpus" "$SRC"; }
mkdir -p "$HOME/pampa-logs/PAMPA-Corpus"  # where the job lines send their logs
echo "site ready: $(hostname -s), code $(git -C "$REPO" rev-parse --short HEAD)"
