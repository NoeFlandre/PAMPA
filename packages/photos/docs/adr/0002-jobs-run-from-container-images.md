# 0002. Grid'5000 jobs run from container images on the Hugging Face registry

Status: Accepted (2026-12-08), extended to the caption workers (2026-12-26)

## Context

CPU jobs (embeddings on CPU torch, maps, card, explorer) need a large environment. Building it per job cost
minutes and home quota, and a job could run older code than the one checked out.

## Decision

- CI (`.github/workflows/image.yml`) builds the `Dockerfile` on every merge to `main` and pushes it to
  `cr.hf.co/noeflandre/pampa-photos`, tagged with the commit SHA.
- `scripts/g5k/image.sh` pins the tag of the checked-out commit to its digest, pulls it once per node into
  `/tmp` and runs the command in it. It is a link to the one copy in
  `packages/common/shared/`.
- Each captioner needs its own vLLM, so the caption workers have two images of their own: `gemma-<sha>` and `lfm-<sha>`.
  Their dependency groups in `pyproject.toml` pin the versions that wrote the published captions.
- A worker downloads its model from the Hub to the node, at the pinned revision. Nothing is prepared on a site.

## Consequences

- CPU jobs start in seconds, and the code and environment of every job always match.
- The first caption worker on a node waits for its image (about 5 GB to download) and every worker for its model (up to 16 GB).
  In exchange, the homes hold no environment and no model.
