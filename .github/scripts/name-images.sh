#!/usr/bin/env bash
# name-images.sh TAG: give the container images of the checked-out commit the name of a release. `corpus-v5.3`
# names the images of the Corpus, `v3.1.0` (the whole repository) those of every package, each with its own
# prefix: `v3.1.0`, `label-v3.1.0`, `vllm-v3.1.0`. The images are those of .github/images.json, beside this script,
# without those published only by hand.
#
# The Image workflow tags each image with the last commit that touched its package or common (before the
# monorepo, with the commit it built, when its files changed), so this takes the newest such commit with an image.
set -euo pipefail

tag="$1"
images="$(dirname "$0")/../images.json"
package="$(sed -nE 's/^(assessment|common|corpus|photos)-v.*/\1/p' <<< "$tag")"  # empty: every package
summary="${GITHUB_STEP_SUMMARY:-/dev/stdout}"

while IFS=$'\t' read -r of flavour name prefix; do
  image="cr.hf.co/noeflandre/$name"
  paths=()
  [ ! -d "packages/$of" ] || paths=("packages/$of" packages/common)
  mapfile -t candidates < <(git rev-list -n 50 HEAD -- "${paths[@]}")
  built=""
  for commit in "${candidates[@]}"; do
    if docker buildx imagetools inspect "$image:$prefix$commit" > /dev/null 2>&1; then
      built="$commit"
      break
    fi
  done
  if [ -z "$built" ]; then
    # A flavour that this commit does not build yet has no image to name.
    if ! git grep -qw "$flavour" HEAD -- .github/images.json .github/workflows/image.yml; then
      echo "No \`$flavour\` image of $of at this commit" >> "$summary"
      continue
    fi
    echo "no $flavour image of $of for $(git rev-parse HEAD)" >&2
    exit 1
  fi
  [ "$built" = "${candidates[0]}" ] ||
    echo "::warning::$prefix$tag names the image of $built: the newer ${candidates[0]} has none"
  bash "$(dirname "$0")/hub-login.sh" "$name"
  docker buildx imagetools create --tag "$image:$prefix$tag" "$image:$prefix$built"
  echo "Tagged \`$image:$prefix$built\` as \`$prefix$tag\`" >> "$summary"
done < <(jq -r --arg package "$package" \
  '.[] | select(.only_by_hand | not) | select($package == "" or .package == $package) | [.package, .flavour, .image, .prefix] | @tsv' "$images")
