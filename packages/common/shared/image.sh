# shellcheck shell=bash
# Sourced by the Grid'5000 job scripts: run the repository's commands from its container image on the
# Hugging Face registry (cr.hf.co) instead of building an environment in each job. One copy, here:
# each package's scripts/g5k/image.sh is a link to it.
#
# Set before sourcing:
#   IMAGE_REPO     the image's name, cr.hf.co/<owner>/<repo>
#   CODE           the git checkout the job runs; its commit names the image (CI tags each image with the
#                  full SHA of the main commit it was built from)
#   IMAGE_PATHS    optional, for a repository holding several packages: the paths (space-separated, relative
#                  to CODE) whose last commit names the image, as CI tags it; the whole checkout by default
#   IMAGE_FLAVOUR  optional, for a repository with more than one image: the tag prefix
#                  (`label` -> label-<sha>)
#   IMAGE_TAG      optional, a tag to run instead of the checkout's commit
#   IMAGE_COMMIT   optional, the commit that names the image, for a copy of the code without its git history
#   IMAGE_CACHE    optional, the node's folder of pulled images (default /tmp/pampa-images)
#
# After sourcing:
#   IMAGE          the image pinned to its digest, cr.hf.co/<owner>/<repo>@sha256:<hex>; it is exported
#                  to the container as PAMPA_IMAGE, which the dataset cards record
#   CODE_COMMIT    the commit the image was built from, exported for the tables' footers
#                  (pampa_common.layout.code_commit)
#   in_image CMD   run CMD in the image with Apptainer: the GPU when the node has one, the home and /tmp
#                  mounted as they are outside, and the site's ssh configuration (known hosts) for the
#                  commands that reach other frontends
#
# The image is pulled once per node into $IMAGE_CACHE, never into the home (25 GB quota), with the
# Hub token (hub_token, below) so that pulls count against the account rather than the site's
# address. Jobs on the same node share the pull, and the image layers in $IMAGE_CACHE/cache: a new image
# downloads only the layers that changed (a code-only commit changes one small layer).
IMAGE_REGISTRY="https://cr.hf.co"
IMAGE_TOKEN_URL="https://huggingface.co/api/registry/token"
IMAGE_CACHE="${IMAGE_CACHE:-/tmp/pampa-images}"
IMAGE_MEDIA_TYPES="application/vnd.oci.image.index.v1+json,application/vnd.oci.image.manifest.v1+json"
IMAGE_MEDIA_TYPES+=",application/vnd.docker.distribution.manifest.list.v2+json"
IMAGE_MEDIA_TYPES+=",application/vnd.docker.distribution.manifest.v2+json"

# The Hub token: $HF_TOKEN, else the file $HF_TOKEN_PATH (default ~/.hf_token, mode 600), else the Hub's own
# cache (~/.cache/huggingface/token). Job scripts export it as HF_TOKEN for the commands they run.
hub_token() {
  local file="${HF_TOKEN_PATH:-$HOME/.hf_token}"
  if [ -n "${HF_TOKEN:-}" ]; then echo "$HF_TOKEN"; return; fi
  [ -r "$file" ] || file="$HOME/.cache/huggingface/token"
  [ -s "$file" ] || { echo "no Hub token: put one in ${HF_TOKEN_PATH:-$HOME/.hf_token}" >&2; return 1; }
  cat "$file"
}

# image_digest NAME TAG: print the sha256:<hex> digest that TAG of NAME (<owner>/<repo>) points to.
image_digest() {
  local token
  token="$(curl -fsS -u "oauth2:$(hub_token)" \
    "$IMAGE_TOKEN_URL?service=$IMAGE_REGISTRY&scope=repository:$1:pull" \
    | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')"
  curl -fsSI -H "Authorization: Bearer $token" -H "Accept: $IMAGE_MEDIA_TYPES" \
    "$IMAGE_REGISTRY/v2/$1/manifests/$2" | tr -d '\r' | sed -n 's/^docker-content-digest: *//Ip'
}

# image_pull IMAGE: pull IMAGE into the node's cache once (other jobs wait for it) and print the SIF's path.
# A failed pull leaves nothing behind and fails the call.
image_pull() {
  local sif="$IMAGE_CACHE/${1##*@sha256:}.sif"
  mkdir -p "$IMAGE_CACHE"
  (
    flock 9
    if [ ! -s "$sif" ]; then
      rm -f "$sif" "$sif.partial"
      APPTAINER_CACHEDIR="$IMAGE_CACHE/cache" APPTAINER_TMPDIR="$IMAGE_CACHE" \
        APPTAINER_DOCKER_USERNAME=oauth2 APPTAINER_DOCKER_PASSWORD="$(hub_token)" \
        apptainer --quiet pull "$sif.partial" "docker://$1" >&2 || status=$?
      [ "${status:-0}" -eq 0 ] && [ -s "$sif.partial" ] || { rm -f "$sif.partial"; exit 1; }
      mv "$sif.partial" "$sif"
    fi
    # Images no job has started from for a day go; a job still running keeps its open file. Layers not
    # downloaded for a day go too.
    touch "$sif"
    find "$IMAGE_CACHE" -maxdepth 1 -name '*.sif' -mmin +1440 -delete
    APPTAINER_CACHEDIR="$IMAGE_CACHE/cache" apptainer cache clean --force --days 1 > /dev/null 2>&1 || true
  ) 9> "$IMAGE_CACHE/lock" || { echo "could not pull $1" >&2; return 1; }
  echo "$sif"
}

# image_commit CODE [PATH...]: the full SHA of the last commit of the checkout CODE that touched a PATH (any
# path by default, which is its HEAD). A commit elsewhere in the checkout then needs no new image.
image_commit() {
  git -C "$1" log -1 --format=%H -- "${@:2}"
}

in_image() {
  local options=(--bind /etc/ssh:/etc/ssh:ro)
  if command -v nvidia-smi > /dev/null; then options+=(--nv); fi
  apptainer exec "${options[@]}" "$IMAGE_SIF" "$@"
}

# The images' Polars needs AVX2: stop at once on an older CPU (abaca's mercantour1 and mercantour2 at Sophia,
# roazhon11 and roazhon12 at Rennes)
# rather than die later on an illegal instruction.
if ! grep -qw avx2 /proc/cpuinfo; then
  echo "$(hostname): no AVX2, which the image needs; submit with -p \"cluster NOT IN ('mercantour1', 'mercantour2', 'roazhon11', 'roazhon12')\"" >&2
  exit 7
fi
image_name="${IMAGE_REPO:?set IMAGE_REPO before sourcing image.sh}"
image_name="${image_name#cr.hf.co/}"
# shellcheck disable=SC2086  # IMAGE_PATHS is a list of paths
image_commit="${IMAGE_COMMIT:-$(image_commit "${CODE:?set CODE before sourcing image.sh}" ${IMAGE_PATHS:-})}"
image_tag="${IMAGE_TAG:-${IMAGE_FLAVOUR:+$IMAGE_FLAVOUR-}$image_commit}"
image_hex="$(image_digest "$image_name" "$image_tag")" || true
if [ -z "$image_hex" ]; then
  echo "no image cr.hf.co/$image_name:$image_tag: has CI pushed this commit's image?" >&2
  exit 5
fi
IMAGE="cr.hf.co/$image_name@$image_hex"
IMAGE_SIF="$(image_pull "$IMAGE")" || exit 6
export PAMPA_IMAGE="$IMAGE"
export CODE_COMMIT="$image_commit"
echo "image: $IMAGE (tag $image_tag)"
