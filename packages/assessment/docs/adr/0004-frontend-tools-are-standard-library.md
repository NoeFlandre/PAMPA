# 0004. Frontend tools use the standard library only

Status: Accepted (2026-12-08), revised (2026-12-26) when the launcher moved to `pampa_common`

## Context

The launcher drives the queue of every site over ssh, through the frontends. Frontends have the system Python, with
no project environment and no container runtime. Everything else in the package is a `pampa-assessment` command run
inside the container image.

## Decision

- What runs on a frontend is in `pampa_common.dispatch`, which imports the standard library only: the chain of
  launcher jobs, the site's folder of work and the progress report. An import contract of `pampa_common` checks it.
- This package has no frontend tool of its own.

## Consequences

- The launcher reaches any site with no install there.
- The tools of a frontend are the same for every PAMPA project.
