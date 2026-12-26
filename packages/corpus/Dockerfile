# syntax=docker/dockerfile:1
# Runtime images of the Grid'5000 jobs (scripts/g5k), pushed by CI (.github/workflows/image.yml) to
# cr.hf.co/noeflandre/pampa-corpus, tagged with the commit they were built from. Three flavours, as the
# label and vllm extras cannot share an environment with the others (see the conflicts in pyproject.toml):
#   FLAVOUR=jobs   (tag <sha>)        the translate, embed, split, tokenize and explorer extras
#   FLAVOUR=label  (tag label-<sha>)  the label extra (SGLang), on the CUDA toolkit that its kernels compile
#                                     against at run time
#   FLAVOUR=vllm   (tag vllm-<sha>)   the vllm extra (the translation benchmark's LLMs), on the same CUDA toolkit
# Model weights are not included: jobs download them at the revisions pinned in the code.
#   docker build --build-arg FLAVOUR=jobs --build-arg EXTRAS="--extra embed" -t pampa-corpus -f packages/corpus/Dockerfile packages   # from the repository root
ARG FLAVOUR=jobs

FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.13-slim-trixie AS jobs-base

FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS label-base
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_PREFERENCE=only-managed CUDA_HOME=/usr/local/cuda \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv uv python install 3.13

FROM label-base AS vllm-base

FROM ${FLAVOUR}-base AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies of the flavour's extras, as a pylock.toml (which keeps each package's index). This stage
# runs again whenever pyproject.toml changes (a lint setting, the version), but its output changes only with
# the dependencies.
FROM base AS lock
ARG EXTRAS="--extra translate --extra embed --extra split --extra tokenize --extra explorer"
RUN --mount=type=bind,source=corpus/pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=corpus/uv.lock,target=uv.lock \
    uv export --frozen --no-dev --no-emit-project --no-emit-local --no-header $EXTRAS -o /pylock.toml

# The dependencies installed from that file, a layer that BuildKit keys on its content: it is rebuilt only
# when a dependency changes. A compiler and Rust (with OpenSSL, found by
# pkg-config) build the packages that have no wheel (outlines-core, cuda-tile).
FROM base AS deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl libssl-dev pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
COPY --from=lock /pylock.toml /pylock.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
    && PATH="/root/.cargo/bin:$PATH" uv pip install --python /opt/venv -r /pylock.toml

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
# osmium-tool (jobs): the polygons and headers of the Geofabrik extracts (pampa-corpus geofabrik-count, geofabrik-index).
RUN [ "$FLAVOUR" != jobs ] || { apt-get update && apt-get install -y --no-install-recommends osmium-tool \
    && rm -rf /var/lib/apt/lists/*; }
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
