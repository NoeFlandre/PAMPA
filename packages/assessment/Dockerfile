# Runtime image of the Grid'5000 jobs (scripts/g5k), pushed by CI (.github/workflows/image.yml) to
# cr.hf.co/noeflandre/pampa-assessment, tagged with the commit it was built from: the package with
# all its extras: figures, location, gpu (vLLM) and labelling. Model weights are not included: jobs download them at the
# revisions pinned in settings.py.
#   docker build -t pampa-assessment -f packages/assessment/Dockerfile packages   # from the repository root
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS system
# The controller reaches the other sites' frontends over ssh and gathers their results with rsync. Rasterio's
# GDAL needs libexpat, and vLLM's Triton compiles its CUDA driver module with gcc when an engine starts.
# The system packages as they were on one day (Debian and Ubuntu keep every past day), so two builds install the
# same versions. When the nightly Audit workflow reports a flaw with a fix, move the day forward.
# The list of a past day says it expires after a week: apt must accept it, or no new build works after that.
ARG APT_DAY=20261226T000000Z
RUN echo "APT::Snapshot \"$APT_DAY\"; Acquire::Check-Valid-Until \"false\";" > /etc/apt/apt.conf.d/50snapshot \
    && apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends openssh-client rsync libexpat1 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

FROM system AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies of the image, as a pylock.toml (which keeps each package's index). This stage
# runs again whenever pyproject.toml changes (a lint setting, the version), but its output changes only with
# the dependencies.
FROM base AS lock
ARG EXTRAS="--extra figures --extra location --extra gpu --extra labelling"
RUN --mount=type=bind,source=assessment/pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=assessment/uv.lock,target=uv.lock \
    uv export --frozen --no-dev --no-emit-project --no-emit-local --no-header $EXTRAS -o /pylock.toml

# The dependencies installed from that file, a layer that BuildKit keys on its content: it is rebuilt only
# when a dependency changes. A
# compiler builds fasttext-wheel, which has no Python 3.13 wheel and whose sdist misses <cstdint> on recent GCC.
FROM base AS deps
ENV CXXFLAGS="-include cstdint"
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
COPY --from=lock /pylock.toml /pylock.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv && uv pip install --python /opt/venv -r /pylock.toml

# The package and packages/common, as wheels: a small layer of their own on each commit.
FROM base AS wheel
WORKDIR /src
COPY common/pyproject.toml common/README.md common/LICENSE common/
COPY common/src common/src
COPY assessment/pyproject.toml assessment/README.md assessment/LICENSE assessment/
COPY assessment/src assessment/src
RUN uv build --wheel --out-dir /dist common && uv build --wheel --out-dir /dist assessment

FROM base AS runtime
COPY --from=deps /opt/venv /opt/venv
RUN --mount=from=wheel,source=/dist,target=/dist uv pip install --python /opt/venv --no-deps /dist/*.whl
CMD ["pampa-assessment", "--help"]

# CI builds this stage before it publishes the image: everything the jobs load must load, without the network and as
# an ordinary user, as on Grid'5000. `docker build --target test` runs it by hand.
FROM runtime AS test
COPY common/shared/check_image.py /check_image.py
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
USER nobody
RUN --network=none python /check_image.py pampa_assessment affine rasterio.features rasterio.warp shapely torch \
      transformers:AutoModel vllm:LLM vllm.v1.engine.core vllm.v1.worker.gpu_worker Python.h \
    && ssh -V && rsync --version > /dev/null \
    && pampa-assessment --help > /dev/null && hf --help > /dev/null

# The published image: the last stage, which a build makes by default.
FROM runtime
