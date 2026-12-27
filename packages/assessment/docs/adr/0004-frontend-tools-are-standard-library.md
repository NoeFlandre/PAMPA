# 0004. Frontend tools use the standard library only

Status: Accepted (2026-12-08)

## Context

The controller is a CPU job that drives the queue of every site over ssh, through its frontend. Frontends have
the system Python, with no project environment and no container runtime. Everything else in the package is a
`pampa-assessment` command run inside the container image.

## Decision

- `siteops` (the queue operations the controller runs over ssh) and `status` (the progress dashboard) import
  the standard library only, with `workqueue`, and run as `python3 -m pampa_assessment.<module>`
  with `PYTHONPATH=<code>/src`.
- They stay out of the `pampa-assessment` command line, which needs third-party packages.
- An import contract keeps third-party packages out of these modules.

## Consequences

- The controller reaches any frontend with no install there.
- There are two entry styles: the command line in the image, and these two modules on frontends. Each module's
  docstring gives its usage.
