# 0002. Grid'5000 jobs run from container images on the Hugging Face registry

Status: Accepted (2026-12-08), extended to the caption workers (2026-12-26)

## Context

Jobs used to build their Python environment, or share a packed one in the home folder. That cost minutes per job and
several GB of a 25 GB quota, and a job could run with an environment older than its code.

## Decision

- CI builds each package's `Dockerfile` on every merge to `main` and pushes it to `cr.hf.co/noeflandre/`, tagged with
  the commit. Engines that cannot share an environment have an image each (`label-`, `vllm-`, `gemma-`, `lfm-`).
- `image.sh` finds the tag of the commit checked out on the frontend, pins it to its digest, pulls it once per node
  into `/tmp` and runs the command in it. There is one copy, in `packages/common/shared/`.
- Images hold no model weights. These stay on the Hub, at revisions pinned in the code.

## Consequences

- A job starts in seconds, installs nothing, and its environment uses no home quota.
- Code and environment always match: the tag is the commit.
- A branch runs on Grid'5000 only after its image is built (the Image workflow, "Run workflow").
- The first caption worker on a node waits for an image of about 5 GB, and every worker for its model, up to 16 GB.
