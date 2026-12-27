# 0002. Grid'5000 jobs run from container images on the Hugging Face registry

Status: Accepted (2026-12-08)

## Context

GPU workers need vLLM and its CUDA libraries. Building that environment in each job cost minutes, used
several GB of the 25 GB home quota, and a job could run with an environment older than its code.

## Decision

- CI (`.github/workflows/image.yml`) builds the `Dockerfile` on every merge to `main` and pushes it to
  `cr.hf.co/noeflandre/pampa-assessment`, tagged with the commit SHA. The image holds the locked
  environment with the `gpu` and `labelling` extras.
- `scripts/g5k/image.sh` pins the tag of the deployed commit to its digest, pulls it once per node into `/tmp`
  with Apptainer and runs the command in it.
- Model weights stay out of the image: they are downloaded once, at the revision pinned in
  `settings.py`, and copied to each site.
- `image.sh` is a link to the one copy in `packages/common/shared/`.

## Consequences

- A worker starts in seconds and installs nothing.
- Code and environment always match: the tag is the commit.
- A branch runs on Grid'5000 only after its image is built (the Image workflow, "Run workflow").
