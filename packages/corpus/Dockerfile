# Runtime images of the Grid'5000 jobs (scripts/g5k), pushed by CI (.github/workflows/image.yml) to
# cr.hf.co/noeflandre/pampa-corpus, tagged with the commit they were built from. Three flavours, as the
# label and vllm extras cannot share an environment with the others (see the conflicts in pyproject.toml). All three
# also hold the figures and benchmark extras, for the cards:
#   FLAVOUR=jobs   (tag <sha>)        the translate, embed, split, tokenize and explorer extras
#   FLAVOUR=label  (tag label-<sha>)  the label extra (SGLang), on the CUDA toolkit that its kernels compile
#                                     against at run time
#   FLAVOUR=vllm   (tag vllm-<sha>)   the vllm extra (the translation benchmark's LLMs), on the same CUDA toolkit
# Model weights are not included: jobs download them at the revisions pinned in the code.
#   docker build --build-arg FLAVOUR=jobs --build-arg EXTRAS="--extra embed" -t pampa-corpus -f packages/corpus/Dockerfile packages   # from the repository root
ARG FLAVOUR=jobs

FROM rust:1.100.1-slim-bookworm@sha256:47145dcd375f5f2a29b245a79009b5a341c6001cf42e9bff5f5e5ab9f4abf16a AS rust

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS jobs-base

FROM nvidia/cuda:12.9.2-devel-ubuntu24.04@sha256:16656a1ef115bca9e1f820c6349876f1486d2b3c9a0e615773799fe402960dc5 AS label-base
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_PREFERENCE=only-managed CUDA_HOME=/usr/local/cuda \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv uv python install 3.13

FROM label-base AS vllm-base

# The system packages as they were on one day (Debian and Ubuntu keep every past day), so two builds install the
# same versions. When the nightly Audit workflow reports a flaw with a fix, move the day forward.
# Debian says that the list of a past day expires after a week: apt must accept it, or no new build works after that.
# The CUDA image's own list of NVIDIA packages keeps no past days: without it, the toolkit stays as it came.
# osmium-tool (jobs): the polygons and headers of the Geofabrik extracts (pampa-corpus geofabrik-count, geofabrik-index).
FROM ${FLAVOUR}-base AS system
ARG FLAVOUR
ARG APT_DAY=20261226T000000Z
RUN rm -f /etc/apt/sources.list.d/cuda.list \
    && echo "APT::Snapshot \"$APT_DAY\"; Acquire::Check-Valid-Until \"false\";" > /etc/apt/apt.conf.d/50snapshot \
    && apt-get update && apt-get upgrade -y \
    && { [ "$FLAVOUR" != jobs ] || apt-get install -y --no-install-recommends osmium-tool; } \
    && rm -rf /var/lib/apt/lists/*

FROM system AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies of the flavour's extras, as a pylock.toml (which keeps each package's index). This stage
# runs again whenever pyproject.toml changes (a lint setting, the version), but its output changes only with
# the dependencies.
FROM base AS lock
ARG EXTRAS="--extra figures --extra benchmark --extra translate --extra embed --extra split --extra tokenize --extra explorer"
RUN --mount=type=bind,source=corpus/pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=corpus/uv.lock,target=uv.lock \
    uv export --frozen --no-dev --no-emit-project --no-emit-local --no-header $EXTRAS -o /pylock.toml

# The dependencies installed from that file, a layer that BuildKit keys on its content: it is rebuilt only
# when a dependency changes. A compiler and Rust (with OpenSSL, found by
# pkg-config) build the packages that have no wheel (outlines-core, cuda-tile).
FROM base AS deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates libssl-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*
COPY --from=lock /pylock.toml /pylock.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=from=rust,source=/usr/local/rustup,target=/usr/local/rustup \
    --mount=from=rust,source=/usr/local/cargo,target=/usr/local/cargo,rw \
    export RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH="/usr/local/cargo/bin:$PATH" \
    && uv venv /opt/venv \
    && uv pip install --python /opt/venv -r /pylock.toml

# The package and packages/common, as wheels: a small layer of their own on each commit.
FROM base AS wheel
WORKDIR /src
COPY common/pyproject.toml common/README.md common/LICENSE common/
COPY common/src common/src
COPY corpus/pyproject.toml corpus/README.md corpus/LICENSE corpus/
COPY corpus/src corpus/src
RUN uv build --wheel --out-dir /dist common && uv build --wheel --out-dir /dist corpus

FROM base AS runtime
ARG FLAVOUR
COPY --from=deps /opt/venv /opt/venv
RUN --mount=from=wheel,source=/dist,target=/dist uv pip install --python /opt/venv --no-deps /dist/*.whl
# CTranslate2 (jobs) loads cuBLAS and cuDNN from the nvidia-* wheels.
RUN [ "$FLAVOUR" != jobs ] \
    || { find /opt/venv -path '*/nvidia/*/lib' -type d > /etc/ld.so.conf.d/nvidia.conf && ldconfig; }
CMD ["pampa-corpus", "--help"]

# CI builds this stage before it publishes the image: everything the jobs load must load, without the network and as
# an ordinary user, as on Grid'5000. `docker build --target test` runs it by hand.
FROM runtime AS test
COPY common/shared/check_image.py /check_image.py
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
USER nobody
ARG FLAVOUR
RUN --network=none set -e; case "$FLAVOUR" in \
      jobs) \
        python /check_image.py pampa_corpus ctranslate2 faiss fasttext jinja2 sentencepiece torch \
          sentence_transformers:SentenceTransformer transformers:AutoTokenizer wtpsplit:SaT \
          libcublas.so.12 libcudnn.so.9; \
        osmium --version; ct2-transformers-converter --help > /dev/null ;; \
      label) \
        python /check_image.py pampa_corpus sglang.srt.entrypoints.engine:Engine sglang.srt.managers.scheduler \
          cuda.tile flash_attn.cute Python.h; \
        nvcc --version ;; \
      vllm) \
        python /check_image.py pampa_corpus vllm:LLM vllm.v1.engine.core vllm.v1.worker.gpu_worker \
          transformers:AutoProcessor Python.h; \
        nvcc --version ;; \
    esac; \
    pampa-corpus --help > /dev/null; hf --help > /dev/null; uv --version

# The published image: the last stage, which a build makes by default.
FROM runtime
