# Runtime images of the Grid'5000 jobs, pushed by CI (.github/workflows/image.yml) to
# cr.hf.co/noeflandre/pampa-photos, tagged with the commit they were built from. Three flavours, as each captioner
# needs its own vLLM (see the conflicts in pyproject.toml):
#   FLAVOUR=jobs   (tag <sha>)        CPU jobs (scripts/g5k/cpu_job.sh): the embed group (SigLIP2 on CPU torch)
#   FLAVOUR=gemma  (tag gemma-<sha>)  GPU jobs (scripts/g5k/caption_worker.sh): the Gemma captions
#   FLAVOUR=lfm    (tag lfm-<sha>)    GPU jobs (the same script): the LFM captions, and the caption embeddings
# All three also hold the figures extra, for the maps.
# Model weights are not included: jobs download them at the revisions pinned in the code.
#   docker build -t pampa-photos -f packages/photos/Dockerfile packages   # from the repository root
#   docker build --build-arg FLAVOUR=lfm --build-arg EXTRAS="--extra figures --group lfm" -t pampa-photos:lfm -f packages/photos/Dockerfile packages
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS system
# The system packages as they were on one day (Debian and Ubuntu keep every past day), so two builds install the
# same versions. When the nightly Audit workflow reports a flaw with a fix, move the day forward.
# The list of a past day says it expires after a week: apt must accept it, or no new build works after that.
# gcc (gemma, lfm): vLLM's Triton compiles its CUDA driver module when an engine starts.
ARG APT_DAY=20261226T000000Z
ARG FLAVOUR=jobs
RUN echo "APT::Snapshot \"$APT_DAY\"; Acquire::Check-Valid-Until \"false\";" > /etc/apt/apt.conf.d/50snapshot \
    && apt-get update && apt-get upgrade -y \
    && { [ "$FLAVOUR" = jobs ] || apt-get install -y --no-install-recommends gcc libc6-dev; } \
    && rm -rf /var/lib/apt/lists/*

FROM system AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies of the image, as a pylock.toml (which keeps each package's index). This stage
# runs again whenever pyproject.toml changes (a lint setting, the version), but its output changes only with
# the dependencies.
FROM base AS lock
ARG EXTRAS="--extra figures --group embed"
RUN --mount=type=bind,source=photos/pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=photos/uv.lock,target=uv.lock \
    uv export --frozen --no-dev --no-emit-project --no-emit-local --no-header $EXTRAS -o /pylock.toml

# The dependencies installed from that file, a layer that BuildKit keys on its content: it is rebuilt only
# when a dependency changes.
FROM base AS deps
COPY --from=lock /pylock.toml /pylock.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv && uv pip install --python /opt/venv -r /pylock.toml

# The package and packages/common, as wheels: a small layer of their own on each commit.
FROM base AS wheel
WORKDIR /src
COPY common/pyproject.toml common/README.md common/LICENSE common/
COPY common/src common/src
COPY photos/pyproject.toml photos/README.md photos/LICENSE photos/
COPY photos/src photos/src
RUN uv build --wheel --out-dir /dist common && uv build --wheel --out-dir /dist photos

FROM base AS runtime
COPY --from=deps /opt/venv /opt/venv
RUN --mount=from=wheel,source=/dist,target=/dist uv pip install --python /opt/venv --no-deps /dist/*.whl
CMD ["python", "-m", "pampa_photos"]

# CI builds this stage before it publishes the image: everything the jobs load must load, without the network and as
# an ordinary user, as on Grid'5000. `docker build --target test` runs it by hand.
FROM runtime AS test
COPY common/shared/check_image.py /check_image.py
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
USER nobody
ARG FLAVOUR=jobs
RUN --network=none set -e; \
    [ "$FLAVOUR" = jobs ] || set -- vllm:LLM vllm.v1.engine.core vllm.v1.worker.gpu_worker Python.h; \
    python /check_image.py pampa_photos torch transformers:AutoModel transformers:AutoProcessor "$@"; \
    python -m pampa_photos --help > /dev/null; hf --help > /dev/null

# The published image: the last stage, which a build makes by default.
FROM runtime
