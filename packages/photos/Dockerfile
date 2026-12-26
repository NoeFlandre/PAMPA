# syntax=docker/dockerfile:1
# Runtime image of the Grid'5000 CPU jobs (scripts/g5k/cpu_job.sh), pushed by CI (.github/workflows/image.yml)
# to cr.hf.co/noeflandre/pampa-photos, tagged with the commit it was built from: the package with
# the embed (SigLIP2 on CPU torch), maps, card, explorer and location groups. The caption GPU jobs keep their own
# environments (scripts/g5k/caption-env, lfm-env). Model weights are not included: jobs download them at the
# revisions pinned in the code.
#   docker build -t pampa-photos -f packages/photos/Dockerfile packages   # from the repository root
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.13-slim-trixie AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies of the image, as a pylock.toml (which keeps each package's index). This stage
# runs again whenever pyproject.toml changes (a lint setting, the version), but its output changes only with
# the dependencies.
FROM base AS lock
ARG GROUPS="--group embed --group maps --group card --group explorer --group location"
RUN --mount=type=bind,source=photos/pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=photos/uv.lock,target=uv.lock \
    uv export --frozen --no-dev --no-emit-project --no-emit-local --no-header $GROUPS -o /pylock.toml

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
RUN --network=none python /check_image.py pampa_photos torch transformers:AutoModel transformers:AutoProcessor \
    && python -m pampa_photos --help > /dev/null

# The published image: the last stage, which a build makes by default.
FROM runtime
